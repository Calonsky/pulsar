"""Model downloader for Pulsar.

Downloads model files with HTTP streaming, resumable transfers
(``Range`` / ``Content-Range``), automatic retries, a tqdm progress bar and
optional SHA-256 verification.

Partial data is written to ``<file>.part``; the file is renamed only once
complete (and verified), so an interrupted download can always resume.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

import requests

try:
    from tqdm import tqdm  # type: ignore
except ImportError:  # pragma: no cover
    tqdm = None  # type: ignore

from .config import get_logger, register_model

log = get_logger("downloader")

ProgressCallback = Callable[[int, Optional[int], float], None]
"""``callback(downloaded_bytes, total_bytes_or_None, speed_bytes_per_s)``"""

CHUNK = 1024 * 1024
MAX_RETRIES = 8
USER_AGENT = "pulsar-downloader/0.1"


class DownloadError(Exception):
    """Raised when a download fails permanently."""


class DownloadCancelled(DownloadError):
    """Raised when the progress callback requests cancellation."""


def resolve_url(model_info: dict[str, Any]) -> str:
    """Return the direct download URL for a catalog entry.

    Supports ``download_url`` directly, or a Hugging Face repo URL plus
    ``filename`` (converted to ``.../resolve/main/<filename>``).
    """
    if model_info.get("download_url"):
        return str(model_info["download_url"])
    url = str(model_info.get("url") or "").rstrip("/")
    filename = model_info.get("filename")
    if not url:
        raise DownloadError(f"Model {model_info.get('id')} has no URL")
    if "huggingface.co" in url and "/resolve/" not in url and filename:
        url = re.sub(r"/(tree|blob)/[^/]+.*$", "", url)
        return f"{url}/resolve/main/{filename}?download=true"
    if filename and not url.endswith(filename):
        return f"{url}/{filename}"
    return url


def sha256_file(path: str | os.PathLike, progress: bool = False) -> str:
    """Compute the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    p = Path(path)
    total = p.stat().st_size
    bar = tqdm(total=total, unit="B", unit_scale=True, desc="Verifying") if (progress and tqdm) else None
    with open(p, "rb") as fh:
        while True:
            block = fh.read(8 * CHUNK)
            if not block:
                break
            h.update(block)
            if bar:
                bar.update(len(block))
    if bar:
        bar.close()
    return h.hexdigest()


def _hf_headers() -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _parse_total(resp: requests.Response, offset: int) -> Optional[int]:
    cr = resp.headers.get("Content-Range")
    if cr:
        m = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", cr)
        if m and m.group(3) != "*":
            return int(m.group(3))
    cl = resp.headers.get("Content-Length")
    if cl and cl.isdigit():
        return int(cl) + (offset if resp.status_code == 206 else 0)
    return None


def download_model(model_info: dict[str, Any], target_dir: str | os.PathLike,
                   progress_callback: Optional[ProgressCallback] = None,
                   show_progress: bool = True, verify: bool = True,
                   timeout: float = 30.0) -> Path:
    """Download a model, resuming partial downloads.

    Args:
        model_info: catalog entry (needs ``url``/``download_url``, ideally
            ``filename`` and optionally ``sha256``).
        target_dir: destination directory (created if missing).
        progress_callback: called as ``cb(done, total, speed)``. If it
            returns ``False`` the download is cancelled (partial kept).
        show_progress: show a tqdm bar on the terminal.
        verify: verify SHA-256 when the catalog provides it.
        timeout: socket timeout in seconds.

    Returns:
        Path of the downloaded file.

    Raises:
        DownloadError: on permanent failure or hash mismatch.
    """
    url = resolve_url(model_info)
    filename = model_info.get("filename") or url.split("?")[0].rsplit("/", 1)[-1] or f"{model_info.get('id')}.bin"
    target = Path(target_dir).expanduser()
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DownloadError(f"Cannot create {target}: {exc}") from exc

    final_path = target / filename
    part_path = target / (filename + ".part")
    expected_sha = (model_info.get("sha256") or "").lower() or None

    if final_path.exists():
        if verify and expected_sha:
            if sha256_file(final_path, progress=show_progress) == expected_sha:
                log.info("Already downloaded and verified: %s", final_path)
                register_model(model_info.get("id", filename), final_path, sha256=expected_sha)
                return final_path
            log.warning("Existing file hash mismatch, re-downloading: %s", final_path)
            final_path.rename(part_path.with_suffix(".bad"))
        else:
            log.info("Already downloaded: %s", final_path)
            register_model(model_info.get("id", filename), final_path)
            return final_path

    log.info("Downloading %s -> %s", url, final_path)
    session = requests.Session()
    headers = _hf_headers()
    attempt = 0
    total: Optional[int] = None
    bar = None

    try:
        while True:
            offset = part_path.stat().st_size if part_path.exists() else 0
            req_headers = dict(headers)
            if offset:
                req_headers["Range"] = f"bytes={offset}-"
            try:
                with session.get(url, headers=req_headers, stream=True, timeout=timeout,
                                 allow_redirects=True) as resp:
                    if resp.status_code == 416:
                        # Range not satisfiable: file is probably already complete.
                        if total is None or offset >= total:
                            log.info("Server reports range complete at %d bytes", offset)
                            break
                        part_path.unlink(missing_ok=True)
                        continue
                    if resp.status_code in (401, 403):
                        raise DownloadError(
                            f"Access denied ({resp.status_code}) for {url}. "
                            "The model may be gated: set HF_TOKEN and accept its license on huggingface.co."
                        )
                    if resp.status_code == 404:
                        raise DownloadError(f"File not found (404): {url}")
                    resp.raise_for_status()

                    if offset and resp.status_code == 200:
                        log.info("Server does not support resume; restarting from 0")
                        offset = 0
                        mode = "wb"
                    else:
                        mode = "ab" if offset else "wb"
                    total = _parse_total(resp, offset) or total

                    if show_progress and tqdm and bar is None:
                        bar = tqdm(total=total, initial=offset, unit="B", unit_scale=True,
                                   unit_divisor=1024, desc=filename[:40])
                    elif bar is not None:
                        bar.reset(total=total)
                        bar.update(offset)

                    done = offset
                    t0 = time.monotonic()
                    window_bytes, window_t = 0, t0
                    speed = 0.0
                    with open(part_path, mode) as fh:
                        for chunk in resp.iter_content(chunk_size=CHUNK):
                            if not chunk:
                                continue
                            fh.write(chunk)
                            done += len(chunk)
                            window_bytes += len(chunk)
                            if bar:
                                bar.update(len(chunk))
                            now = time.monotonic()
                            if now - window_t >= 0.5:
                                speed = window_bytes / (now - window_t)
                                window_bytes, window_t = 0, now
                            if progress_callback is not None:
                                if progress_callback(done, total, speed) is False:
                                    raise DownloadCancelled("Download cancelled by user")
                    attempt = 0  # successful stream resets retry counter
                if total is None or done >= total:
                    break
                log.warning("Stream ended early at %d/%s bytes, resuming", done, total)
            except DownloadError:
                raise
            except (requests.ConnectionError, requests.Timeout,
                    requests.exceptions.ChunkedEncodingError, OSError) as exc:
                attempt += 1
                if attempt > MAX_RETRIES:
                    raise DownloadError(f"Download failed after {MAX_RETRIES} retries: {exc}") from exc
                wait = min(60, 2 ** attempt)
                log.warning("Network error (%s); retry %d/%d in %ds", exc, attempt, MAX_RETRIES, wait)
                if bar:
                    bar.write(f"Connection problem, retrying in {wait}s ({attempt}/{MAX_RETRIES})...")
                time.sleep(wait)
            except requests.HTTPError as exc:
                code = exc.response.status_code if exc.response is not None else 0
                attempt += 1
                if code < 500 or attempt > MAX_RETRIES:
                    raise DownloadError(f"HTTP error: {exc}") from exc
                time.sleep(min(60, 2 ** attempt))
    except KeyboardInterrupt:
        log.info("Download interrupted by user; partial file kept at %s", part_path)
        raise DownloadCancelled(f"Interrupted. Run again to resume ({part_path.name}).")
    finally:
        if bar:
            bar.close()
        session.close()

    if not part_path.exists():
        raise DownloadError("Download produced no data")

    if verify and expected_sha:
        actual = sha256_file(part_path, progress=show_progress)
        if actual != expected_sha:
            bad = part_path.with_suffix(".bad")
            part_path.replace(bad)
            raise DownloadError(f"SHA-256 mismatch: expected {expected_sha}, got {actual}. Corrupt file moved to {bad}")
        log.info("SHA-256 verified for %s", filename)

    os.replace(part_path, final_path)
    register_model(model_info.get("id", filename), final_path, sha256=expected_sha, url=url)
    log.info("Download complete: %s", final_path)
    return final_path


def partial_size(model_info: dict[str, Any], target_dir: str | os.PathLike) -> int:
    """Return bytes already downloaded for a model (0 if none)."""
    try:
        url = resolve_url(model_info)
    except DownloadError:
        return 0
    filename = model_info.get("filename") or url.split("?")[0].rsplit("/", 1)[-1]
    part = Path(target_dir).expanduser() / (filename + ".part")
    return part.stat().st_size if part.exists() else 0
