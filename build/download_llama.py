#!/usr/bin/env python3
"""Download the latest llama.cpp binary for the current platform into core/."""
import json
import os
import platform
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "pulsar-build"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def get_release() -> dict:
    return _get("https://api.github.com/repos/ggerganov/llama.cpp/releases/latest")


def pick_asset(assets: list[dict]) -> dict:
    """Pick the best asset for the current platform."""
    system = platform.system()
    machine = platform.machine().lower()
    names = [a["name"] for a in assets]

    if system == "Darwin":
        arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64"
        # Try exact arch match first
        for a in assets:
            if f"macos-{arch}" in a["name"] and a["name"].endswith(".zip"):
                return a
        # Fallback: any macos zip
        for a in assets:
            if "macos" in a["name"] and a["name"].endswith(".zip"):
                return a

    if system == "Windows":
        # Priority: vulkan > cuda > noavx (all work without drivers, vulkan is broadest)
        for pattern in ("win-vulkan", "win-cuda-cu12.4", "win-cuda-cu11", "win-noavx2", "win-avx2", "win-avx"):
            for a in assets:
                if pattern in a["name"] and a["name"].endswith(".zip"):
                    return a
        # Last resort: any win zip
        for a in assets:
            if ("win" in a["name"] or "windows" in a["name"]) and a["name"].endswith(".zip"):
                return a

    # Linux
    for a in assets:
        if "ubuntu" in a["name"] and "x64" in a["name"] and a["name"].endswith(".zip"):
            return a

    raise ValueError(f"No suitable asset found for {system}/{machine}.\nAvailable: {names}")


def download(release: dict, dest_dir: Path) -> Path:
    asset = pick_asset(release["assets"])
    tag = release["tag_name"]
    url = asset["browser_download_url"]
    zip_path = dest_dir / "llama.zip"
    tmp_dir = dest_dir / "_llama_tmp"

    print(f"Tag   : {tag}")
    print(f"Asset : {asset['name']}")
    print(f"URL   : {url}")
    print("Downloading…")

    def _reporthook(block, block_size, total):
        done = block * block_size
        if total > 0:
            pct = min(done / total * 100, 100)
            print(f"\r  {pct:.1f}%  ({done // 1_048_576} / {total // 1_048_576} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, zip_path, reporthook=_reporthook)
    print("\nExtracting…")

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(tmp_dir)
    zip_path.unlink(missing_ok=True)

    # Find llama-server binary anywhere in the extracted tree
    for root, _dirs, files in os.walk(tmp_dir):
        for f in files:
            if f in ("llama-server", "llama-server.exe"):
                src = Path(root) / f
                dst_name = "pulsar-server.exe" if f.endswith(".exe") else "pulsar-server"
                dst = dest_dir / dst_name
                shutil.copy2(src, dst)
                if platform.system() != "Windows":
                    os.chmod(dst, 0o755)
                shutil.rmtree(tmp_dir, ignore_errors=True)
                print(f"Binary : {dst}")
                return dst

    shutil.rmtree(tmp_dir, ignore_errors=True)
    raise FileNotFoundError(f"llama-server not found in {asset['name']}")


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "core"
    dest.mkdir(parents=True, exist_ok=True)

    release = get_release()
    download(release, dest)
    print("Done ✓")
