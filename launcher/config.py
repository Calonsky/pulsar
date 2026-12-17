"""Configuration management for Pulsar.

Stores user configuration in ``~/.pulsar/config.json`` and the registry of
downloaded models in ``~/.pulsar/models.json``. Also provides a shared
logging setup that writes to ``~/.pulsar/pulsar.log``.

The base directory can be overridden with the ``PULSAR_HOME`` environment
variable (useful for tests and portable installs).
"""

from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

DEFAULT_PORT = 8000


def pulsar_home() -> Path:
    """Return the Pulsar data directory (created if missing)."""
    home = Path(os.environ.get("PULSAR_HOME", Path.home() / ".pulsar")).expanduser()
    try:
        home.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Fall back to a temp dir if the home dir is not writable.
        home = Path(tempfile.gettempdir()) / "pulsar"
        home.mkdir(parents=True, exist_ok=True)
    return home


def config_path() -> Path:
    """Path of the main configuration file."""
    return pulsar_home() / "config.json"


def models_registry_path() -> Path:
    """Path of the downloaded-models registry."""
    return pulsar_home() / "models.json"


def log_path() -> Path:
    """Path of the log file."""
    return pulsar_home() / "pulsar.log"


_LOGGING_READY = False


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the ``pulsar`` logger to write to ``~/.pulsar/pulsar.log``.

    Safe to call multiple times; handlers are installed only once.
    """
    global _LOGGING_READY
    logger = logging.getLogger("pulsar")
    if _LOGGING_READY:
        return logger
    logger.setLevel(level)
    logger.propagate = False
    try:
        handler: logging.Handler = RotatingFileHandler(
            log_path(), maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
    except OSError:
        handler = logging.NullHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    )
    logger.addHandler(handler)
    _LOGGING_READY = True
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger of ``pulsar`` with file logging enabled."""
    setup_logging()
    return logging.getLogger(f"pulsar.{name}")


log = get_logger("config")


def get_default() -> dict[str, Any]:
    """Return the default configuration dictionary."""
    return {
        "version": 1,
        "model_id": None,          # id from catalog.json
        "model_path": None,        # absolute path of the GGUF/model file
        "backend": "auto",         # auto | cuda | vulkan | cpu
        "host": "127.0.0.1",
        "port": DEFAULT_PORT,
        "model_dir": str(pulsar_home() / "models"),
        "context_size": 4096,
        "threads": None,           # None -> engine decides
        "gpu_layers": None,        # None -> auto
        "engine_path": None,       # override engine binary
        "extra_args": [],          # extra CLI args for the engine
        "last_scan": None,         # cached summary of last hardware scan
    }


def _atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically (write temp file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False, default=str)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_json(path: Path, fallback: Any) -> Any:
    """Read a JSON file, returning ``fallback`` on any error."""
    if not path.exists():
        return copy.deepcopy(fallback)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("Cannot read %s (%s); using defaults", path, exc)
        try:
            path.rename(path.with_suffix(path.suffix + ".corrupt"))
        except OSError:
            pass
        return copy.deepcopy(fallback)


def load() -> dict[str, Any]:
    """Load the configuration, merged over defaults."""
    cfg = get_default()
    data = _read_json(config_path(), {})
    if isinstance(data, dict):
        cfg.update({k: v for k, v in data.items()})
    try:
        cfg["port"] = int(cfg.get("port") or DEFAULT_PORT)
    except (TypeError, ValueError):
        cfg["port"] = DEFAULT_PORT
    return cfg


def save(config: dict[str, Any]) -> bool:
    """Save the configuration. Returns True on success."""
    try:
        _atomic_write_json(config_path(), config)
        log.info("Config saved to %s", config_path())
        return True
    except (OSError, TypeError, ValueError) as exc:
        log.error("Failed to save config: %s", exc)
        return False


def update(**changes: Any) -> dict[str, Any]:
    """Load config, apply ``changes``, save and return it."""
    cfg = load()
    cfg.update(changes)
    save(cfg)
    return cfg


# --------------------------------------------------------------------------
# Downloaded models registry
# --------------------------------------------------------------------------

def load_models() -> dict[str, dict[str, Any]]:
    """Return the registry ``{model_id: {path, size, downloaded_at, ...}}``.

    Entries whose files no longer exist are dropped.
    """
    data = _read_json(models_registry_path(), {})
    if not isinstance(data, dict):
        return {}
    valid = {}
    for mid, info in data.items():
        if isinstance(info, dict) and info.get("path") and Path(info["path"]).exists():
            valid[mid] = info
    return valid


def register_model(model_id: str, path: str | os.PathLike, **extra: Any) -> None:
    """Record a downloaded model in the registry."""
    data = _read_json(models_registry_path(), {})
    if not isinstance(data, dict):
        data = {}
    p = Path(path)
    entry = {
        "path": str(p.resolve()),
        "size_bytes": p.stat().st_size if p.exists() else None,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    entry.update(extra)
    data[model_id] = entry
    try:
        _atomic_write_json(models_registry_path(), data)
    except OSError as exc:
        log.error("Failed to update models registry: %s", exc)


def unregister_model(model_id: str) -> None:
    """Remove a model from the registry (the file is not deleted)."""
    data = _read_json(models_registry_path(), {})
    if isinstance(data, dict) and model_id in data:
        data.pop(model_id)
        try:
            _atomic_write_json(models_registry_path(), data)
        except OSError as exc:
            log.error("Failed to update models registry: %s", exc)


def is_downloaded(model_id: str) -> bool:
    """True if ``model_id`` is in the registry and its file exists."""
    return model_id in load_models()
