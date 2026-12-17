"""Inference engine process management for Pulsar.

Starts llama-server (bundled as ``core/pulsar-server``) as a background
process that exposes an OpenAI-compatible API on ``http://127.0.0.1:PORT/v1``,
tracks it via ``~/.pulsar/server.pid``, checks its health and stops it.

Engine discovery order:
    1. ``PULSAR_ENGINE`` environment variable
    2. ``engine_path`` in the config
    3. ``core/pulsar-server[.exe]`` and other llama.cpp binary names inside
       ``core/`` and its build sub-directories
    4. ``pulsar-server`` on ``PATH`` (only this name, to avoid picking up
       unrelated system binaries)

Command line: llama.cpp style ``-m MODEL --host H --port P -c CTX -ngl N``
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Union

import requests

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore

from .config import DEFAULT_PORT, get_logger, load as load_config, pulsar_home

log = get_logger("server")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = PROJECT_ROOT / "core"
# Only llama.cpp-style binaries — colibri/coli are intentionally excluded to
# prevent accidentally picking up unrelated system binaries on PATH.
ENGINE_NAMES = ("pulsar-server", "llama-server")
SEARCH_DIRS = (
    CORE_DIR,
    CORE_DIR / "build" / "bin" / "Release",
    CORE_DIR / "build" / "bin",
    CORE_DIR / "build" / "Release",
    CORE_DIR / "build",
    CORE_DIR / "bin",
)


class ServerError(Exception):
    """Generic server management error."""


class EngineNotFoundError(ServerError):
    """Raised when the native engine binary has not been built."""


def pid_file() -> Path:
    """Path of the PID file (``~/.pulsar/server.pid``)."""
    return pulsar_home() / "server.pid"


def engine_log_file() -> Path:
    """Path of the engine stdout/stderr log."""
    return pulsar_home() / "server.log"


def _cfg(config: Optional[dict[str, Any]]) -> dict[str, Any]:
    return config if config is not None else load_config()


def _port(cfg: dict[str, Any]) -> int:
    try:
        return int(cfg.get("port") or DEFAULT_PORT)
    except (TypeError, ValueError):
        return DEFAULT_PORT


def _host(cfg: dict[str, Any]) -> str:
    return str(cfg.get("host") or "127.0.0.1")


def base_url(config: Optional[dict[str, Any]] = None) -> str:
    """Return the OpenAI-compatible base URL (``http://host:port/v1``)."""
    cfg = _cfg(config)
    return f"http://{_host(cfg)}:{_port(cfg)}/v1"


# --------------------------------------------------------------------------
# engine discovery
# --------------------------------------------------------------------------

def _executable(p: Path) -> bool:
    return p.is_file() and (os.name == "nt" or os.access(p, os.X_OK))


def find_engine(config: Optional[dict[str, Any]] = None) -> Optional[Path]:
    """Locate the engine executable, or return None if not found.

    Searches core/ directories first, then only ``pulsar-server`` on PATH
    (never generic names that could match unrelated system binaries).
    """
    cfg = config or {}
    exe_suffix = ".exe" if os.name == "nt" else ""
    explicit = os.environ.get("PULSAR_ENGINE") or cfg.get("engine_path")
    if explicit:
        p = Path(explicit).expanduser()
        if _executable(p):
            return p
        log.warning("Configured engine not executable: %s", p)
    for d in SEARCH_DIRS:
        for name in ENGINE_NAMES:
            p = d / f"{name}{exe_suffix}"
            if _executable(p):
                return p
    # Only look for our own branded binary on PATH, not generic llama-server.
    found = shutil.which(f"pulsar-server{exe_suffix}")
    if found:
        return Path(found)
    return None


def engine_missing_message() -> str:
    """Human-readable explanation of what to do when the engine is missing."""
    exe = "pulsar-server.exe" if os.name == "nt" else "pulsar-server"
    return (
        f"Il motore di inferenza non è installato (nessun binario trovato in core/).\n"
        f"  Pulsar ha bisogno di '{exe}' (llama.cpp).\n"
        f"  Scarica la versione corretta da: https://github.com/Calonsky/pulsar/releases\n"
        f"  ed estrai '{exe}' nella cartella core/ accanto all'applicazione.\n"
        f"  In alternativa, imposta la variabile d'ambiente PULSAR_ENGINE con il percorso\n"
        f"  di un binario llama-server compatibile."
    )


def build_command(engine: Path, config: dict[str, Any]) -> list[str]:
    """Build the llama-server command line from the config."""
    model_path = config.get("model_path")
    if not model_path:
        raise ServerError(
            "Nessun modello selezionato.\n"
            "Vai su 'Models', scarica un modello e clicca 'Select'.")
    if not Path(model_path).exists():
        raise ServerError(
            f"File modello non trovato: {model_path}\n"
            "Vai su 'Models' e scarica di nuovo il modello.")

    backend = config.get("backend") or "auto"
    port = str(_port(config))

    cmd = [str(engine), "-m", str(model_path),
           "--host", _host(config),
           "--port", port,
           "-c", str(int(config.get("context_size") or 4096))]

    if config.get("threads"):
        cmd += ["-t", str(int(config["threads"]))]

    gpu_layers = config.get("gpu_layers")
    if backend == "cpu":
        cmd += ["-ngl", "0"]
    elif gpu_layers is not None:
        cmd += ["-ngl", str(int(gpu_layers))]
    elif backend in ("cuda", "vulkan", "metal"):
        cmd += ["-ngl", "999"]
    # backend == "auto" → omit -ngl and let llama-server decide

    extra = config.get("extra_args") or []
    if isinstance(extra, str):
        extra = extra.split()
    cmd += [str(a) for a in extra]
    return cmd


# --------------------------------------------------------------------------
# pid tracking
# --------------------------------------------------------------------------

def _read_pid_info() -> Optional[dict[str, Any]]:
    p = pid_file()
    if not p.exists():
        return None
    try:
        text = p.read_text().strip()
        if text.startswith("{"):
            return json.loads(text)
        return {"pid": int(text)}
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _clear_pid() -> None:
    try:
        pid_file().unlink()
    except OSError:
        pass


def _pid_alive(pid: int) -> bool:
    if psutil is not None:
        try:
            proc = psutil.Process(pid)
            return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def running_pid() -> Optional[int]:
    """Return the PID of the running engine, cleaning stale PID files."""
    info = _read_pid_info()
    if not info or not info.get("pid"):
        return None
    pid = int(info["pid"])
    if _pid_alive(pid):
        return pid
    _clear_pid()
    return None


def is_running() -> bool:
    """True if the engine process tracked in the PID file is alive."""
    return running_pid() is not None


def _port_in_use(host: str, port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex((host, port)) == 0
    except OSError:
        return False


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------

def get_status(config: Optional[dict[str, Any]] = None, timeout: float = 2.0) -> dict[str, Any]:
    """Check whether the engine is running and answering on the API.

    Returns a dict with keys ``running, ready, api_responsive, pid, port,
    url, api_url, browser_url, models, engine, error``.
    """
    cfg = _cfg(config)
    url = base_url(cfg)
    pid = running_pid()
    engine = find_engine(cfg)
    status: dict[str, Any] = {
        "running": pid is not None, "ready": False, "api_responsive": False,
        "pid": pid, "port": _port(cfg), "url": url, "api_url": url,
        "browser_url": url[:-3], "models": [], "engine": str(engine) if engine else None,
        "error": None,
    }
    try:
        resp = requests.get(f"{url}/models", timeout=timeout)
        if resp.status_code == 200:
            status.update(ready=True, api_responsive=True, running=True)
            try:
                data = resp.json()
                status["models"] = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
            except ValueError:
                pass
        elif resp.status_code == 503:
            status["running"] = True
            status["error"] = "engine is loading the model"
        else:
            status["error"] = f"HTTP {resp.status_code}"
    except requests.ConnectionError:
        status["error"] = "not reachable"
    except requests.Timeout:
        status["error"] = "timeout"
    except requests.RequestException as exc:
        status["error"] = str(exc)
    return status


def start_server(config: Union[dict[str, Any], str, None] = None, backend: Optional[str] = None,
                 port: Optional[int] = None) -> dict[str, Any]:
    """Start the engine in the background.

    Args:
        config: config dict (see :mod:`config`), or a model path string for
            convenience (other settings are taken from the saved config).
        backend, port: optional overrides.

    Returns:
        ``{"success": True, "pid", "port", "api_url"}`` or
        ``{"success": False, "error": str, "engine_missing": bool}``.
    """
    if isinstance(config, (str, os.PathLike)):
        cfg = dict(load_config())
        cfg["model_path"] = str(config)
    else:
        cfg = dict(_cfg(config))
    if backend:
        cfg["backend"] = backend
    if port:
        cfg["port"] = int(port)
    port_n = _port(cfg)

    existing = running_pid()
    if existing:
        log.info("Engine already running (pid %s)", existing)
        return {"success": True, "pid": existing, "port": port_n, "api_url": base_url(cfg),
                "already_running": True}

    engine = find_engine(cfg)
    if engine is None:
        log.warning("Engine not found")
        return {"success": False, "error": engine_missing_message(), "engine_missing": True}

    if _port_in_use(_host(cfg), port_n):
        st = get_status(cfg)
        msg = (f"Port {port_n} already serves an API (another server?). Stop it or change 'port'."
               if st["ready"] else f"Port {port_n} is already in use. Change 'port' in ~/.pulsar/config.json.")
        return {"success": False, "error": msg, "engine_missing": False}

    try:
        cmd = build_command(engine, cfg)
    except ServerError as exc:
        return {"success": False, "error": str(exc), "engine_missing": False}

    env = os.environ.copy()
    if cfg.get("backend") == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    log.info("Starting engine: %s", " ".join(cmd))

    try:
        logf = open(engine_log_file(), "ab")
    except OSError as exc:
        return {"success": False, "error": f"Cannot open log file: {exc}", "engine_missing": False}
    proc = None
    try:
        logf.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n".encode())
        logf.flush()
        kwargs: dict[str, Any] = {"stdout": logf, "stderr": subprocess.STDOUT,
                                  "stdin": subprocess.DEVNULL, "env": env,
                                  "cwd": str(engine.parent)}
        if os.name == "nt":
            kwargs["creationflags"] = (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                                       | getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, **kwargs)
    except OSError as exc:
        log.error("Cannot start engine: %s", exc)
        return {"success": False, "error": f"Cannot start engine {engine}: {exc}", "engine_missing": False}
    finally:
        logf.close()

    try:
        pid_file().write_text(json.dumps({"pid": proc.pid, "port": port_n, "cmd": cmd,
                                          "started": time.time()}))
    except OSError as exc:
        log.warning("Cannot write pid file: %s", exc)

    time.sleep(0.5)
    if proc.poll() is not None:
        _clear_pid()
        return {"success": False, "engine_missing": False,
                "error": (f"Engine exited immediately (code {proc.returncode}). "
                          f"See {engine_log_file()}:\n{tail_log(15)}")}
    log.info("Engine started with pid %s", proc.pid)
    return {"success": True, "pid": proc.pid, "port": port_n, "api_url": base_url(cfg)}


def stop_server(timeout: float = 10.0) -> dict[str, Any]:
    """Stop the engine.

    Returns ``{"success": bool, "stopped": bool, "message"|"error": str}``.
    """
    pid = running_pid()
    if pid is None:
        _clear_pid()
        return {"success": True, "stopped": False, "message": "Engine was not running"}
    log.info("Stopping engine pid %s", pid)
    try:
        if psutil is not None:
            proc = psutil.Process(pid)
            children = proc.children(recursive=True)
            proc.terminate()
            _, alive = psutil.wait_procs([proc, *children], timeout=timeout)
            for p in alive:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
        elif os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
        else:
            os.kill(pid, signal.SIGTERM)
            deadline = time.time() + timeout
            while time.time() < deadline and _pid_alive(pid):
                time.sleep(0.2)
            if _pid_alive(pid):
                os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception as exc:  # noqa: BLE001
        if psutil is None or not isinstance(exc, psutil.NoSuchProcess):
            log.error("Error stopping engine: %s", exc)
            return {"success": False, "stopped": False, "error": f"Cannot stop engine (pid {pid}): {exc}"}
    finally:
        _clear_pid()
    return {"success": True, "stopped": True, "message": f"Engine (pid {pid}) stopped"}


def wait_ready(timeout: float = 120, config: Optional[dict[str, Any]] = None,
               poll: float = 1.0, progress: Optional[Callable[[float, dict], Any]] = None,
               port: Optional[int] = None) -> bool:
    """Wait until the API answers. Returns True if ready before ``timeout``.

    ``progress(elapsed_seconds, status_dict)`` is called on each poll.
    Returns False early if the tracked engine process dies.
    ``port`` overrides the configured port.
    """
    cfg = dict(_cfg(config))
    if port:
        cfg["port"] = int(port)
    t0 = time.monotonic()
    had_pid = running_pid() is not None
    while True:
        st = get_status(cfg, timeout=min(2.0, max(0.5, poll * 2)))
        elapsed = time.monotonic() - t0
        if progress:
            try:
                progress(elapsed, st)
            except Exception:  # noqa: BLE001
                pass
        if st["ready"]:
            return True
        if had_pid and st["pid"] is None:
            log.error("Engine died while loading. Log tail:\n%s", tail_log(20))
            return False
        if elapsed >= timeout:
            return False
        time.sleep(poll)


def tail_log(lines: int = 20) -> str:
    """Return the last lines of the engine log."""
    p = engine_log_file()
    if not p.exists():
        return ""
    try:
        with open(p, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 64 * 1024))
            data = fh.read().decode("utf-8", errors="replace")
        return "\n".join(data.splitlines()[-lines:])
    except OSError:
        return ""


# --------------------------------------------------------------------------
# OpenAI-compatible client helpers (shared by CLI chat and TUI)
# --------------------------------------------------------------------------

def chat_stream(messages: list[dict[str, str]], config: Optional[dict[str, Any]] = None,
                temperature: float = 0.7, max_tokens: int = 2048,
                timeout: float = 300) -> Iterator[str]:
    """Yield content deltas from ``/v1/chat/completions`` (streaming SSE).

    Raises :class:`ServerError` on connection/API errors.
    """
    cfg = _cfg(config)
    payload = {
        "model": cfg.get("model_id") or "pulsar",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    try:
        resp = requests.post(f"{base_url(cfg)}/chat/completions", json=payload,
                             stream=True, timeout=(5, timeout))
    except requests.ConnectionError as exc:
        raise ServerError("Cannot connect to the engine. Is it running? Try 'pulsar status'.") from exc
    except requests.RequestException as exc:
        raise ServerError(f"Request failed: {exc}") from exc
    with resp:
        if resp.status_code != 200:
            raise ServerError(f"API error {resp.status_code}: {resp.text[:300]}")
        try:
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                data = raw[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or choices[0].get("message") or {}
                text = delta.get("content")
                if text:
                    yield text
        except requests.RequestException as exc:
            raise ServerError(f"Stream interrupted: {exc}") from exc


def chat_completion(messages: list[dict[str, str]], model: Optional[str] = None,
                    port: Optional[int] = None, max_tokens: int = 2048,
                    temperature: float = 0.7, config: Optional[dict[str, Any]] = None,
                    timeout: float = 300) -> Optional[str]:
    """Non-streaming chat completion. Returns the reply text or None on error."""
    cfg = dict(_cfg(config))
    if port:
        cfg["port"] = port
    try:
        resp = requests.post(
            f"{base_url(cfg)}/chat/completions",
            json={"model": model or cfg.get("model_id") or "pulsar", "messages": messages,
                  "max_tokens": max_tokens, "temperature": temperature, "stream": False},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
        log.error("chat_completion error: %s", exc)
        return None


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(get_status(), indent=2))
