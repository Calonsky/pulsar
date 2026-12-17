"""Model catalog management for Pulsar.

Loads ``models/catalog.json`` (shipped with the repository), filters models
that fit the detected hardware, recommends one and formats lists with an
estimated tokens/sec for each model.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional

from .config import get_logger
from . import scanner

log = get_logger("catalog")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = Path(os.environ.get("PULSAR_CATALOG", PROJECT_ROOT / "models" / "catalog.json"))


class CatalogError(Exception):
    """Raised when the catalog cannot be loaded."""


def load_catalog_data(path: Optional[str | os.PathLike] = None) -> dict[str, Any]:
    """Load the full catalog JSON (``{"version", "models", ...}``).

    Returns an empty catalog (``{"models": []}``) and logs a warning if the
    file is missing or malformed.
    """
    p = Path(path) if path else CATALOG_PATH
    if not p.exists():
        log.warning("Catalog not found at %s", p)
        return {"version": None, "models": [], "error": f"Catalog file not found: {p}"}
    try:
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        log.error("Cannot read catalog %s: %s", p, exc)
        return {"version": None, "models": [], "error": f"Invalid catalog: {exc}"}
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        return {"version": None, "models": [], "error": "Catalog has no 'models' list"}
    data["models"] = [m for m in data["models"] if isinstance(m, dict) and m.get("id")]
    return data


def load_catalog(path: Optional[str | os.PathLike] = None) -> list[dict[str, Any]]:
    """Load the catalog and return the list of models (empty if missing).

    Use :func:`load_catalog_data` for the full document including errors.
    """
    return load_catalog_data(path).get("models", [])


def catalog_error(path: Optional[str | os.PathLike] = None) -> Optional[str]:
    """Return a message if the catalog is missing/invalid, else None."""
    return load_catalog_data(path).get("error")


def get_models(path: Optional[str | os.PathLike] = None) -> list[dict[str, Any]]:
    """Return all models from the catalog."""
    return load_catalog(path)


def get_model(model_id: str, path: Optional[str | os.PathLike] = None) -> Optional[dict[str, Any]]:
    """Return a model by id, or None."""
    for m in get_models(path):
        if m.get("id") == model_id:
            return m
    return None


def active_ratio(model: dict[str, Any]) -> float:
    """Fraction of weights read per token (1.0 for dense, <1 for MoE)."""
    if model.get("active_ratio"):
        try:
            return float(model["active_ratio"])
        except (TypeError, ValueError):
            pass
    if model.get("active_params_b") and model.get("total_params_b"):
        try:
            return float(model["active_params_b"]) / float(model["total_params_b"])
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    if str(model.get("type", "")).lower() != "moe":
        return 1.0
    # Try "30B-A3B" / "1B-7B" style names.
    text = f"{model.get('id', '')} {model.get('name', '')}"
    m = re.search(r"(\d+(?:\.\d+)?)b-a(\d+(?:\.\d+)?)b", text, re.I)
    if m:
        return float(m.group(2)) / float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)b-(\d+(?:\.\d+)?)b", text, re.I)
    if m:
        a, b = sorted((float(m.group(1)), float(m.group(2))))
        return a / b
    return 0.15


def _hw_amount(scan_result: dict[str, Any], backend: str) -> float:
    if backend in ("cuda", "vulkan"):
        g = scan_result.get("gpu") or {}
        return float(g.get("vram_gb") or 0)
    return float(scan_result.get("ram", {}).get("total_gb") or 0)


def estimate_tps(model: dict[str, Any], scan_result: dict[str, Any]) -> float:
    """Estimate tokens/sec of ``model`` on the scanned hardware.

    Uses the catalog's measured table (``tokens_per_sec_estimate`` with keys
    like ``cuda_8gb``) scaled to the actual VRAM/RAM, falling back to the
    bandwidth model in :mod:`scanner`.
    """
    backend = scan_result.get("backend", "cpu")
    if backend not in model.get("backends", [backend]):
        backend = "cpu"
    heuristic = scanner.estimate_tokens_per_sec(
        scan_result, float(model.get("size_gb") or 0), active_ratio(model), backend
    )
    table = model.get("tokens_per_sec_estimate") or {}
    best = None
    for key, val in table.items():
        m = re.match(r"([a-z]+)_(\d+(?:\.\d+)?)gb", str(key))
        if not m or m.group(1) != backend:
            continue
        try:
            tier, tps = float(m.group(2)), float(val)
        except (TypeError, ValueError):
            continue
        have = _hw_amount(scan_result, backend)
        scaled = tps if have >= tier else tps * max(0.25, have / tier if tier else 0)
        best = scaled if best is None else max(best, scaled)
    if best is None:
        return heuristic
    # Blend: catalog numbers are measured on reference hardware, heuristic reflects this PC.
    if heuristic > 0:
        return round((best + heuristic) / 2, 1)
    return round(best, 1)


def check_compatibility(model: dict[str, Any], scan_result: dict[str, Any]) -> dict[str, Any]:
    """Return ``{"compatible": bool, "level": "good"|"ok"|"no", "reasons": [...]}``."""
    reasons: list[str] = []
    ram = scan_result.get("ram", {})
    total_ram = float(ram.get("total_gb") or 0)
    vram = float((scan_result.get("gpu") or {}).get("vram_gb") or 0)
    backend = scan_result.get("backend", "cpu")
    disk_free = scan_result.get("disk", {}).get("free_gb")

    ram_min = float(model.get("ram_min_gb") or 0)
    ram_good = float(model.get("ram_good_gb") or ram_min)
    vram_min = float(model.get("vram_min_gb") or 0)
    vram_good = float(model.get("vram_good_gb") or vram_min)
    disk_min = float(model.get("disk_min_gb") or model.get("size_gb") or 0)

    ok = True
    if total_ram and total_ram + 0.5 < ram_min:
        ok = False
        reasons.append(f"needs {ram_min:g} GB RAM (have {total_ram:g})")
    if vram_min and vram + 0.25 < vram_min:
        ok = False
        reasons.append(f"needs {vram_min:g} GB VRAM (have {vram:g})")
    if disk_free is not None and disk_free < disk_min and not _is_downloaded(model):
        ok = False
        reasons.append(f"needs {disk_min:g} GB free disk (have {disk_free:g})")
    if backend not in model.get("backends", ["cpu"]) and "cpu" not in model.get("backends", []):
        ok = False
        reasons.append(f"backend {backend} not supported")

    if not ok:
        level = "no"
    elif total_ram >= ram_good or (backend != "cpu" and vram >= vram_good):
        level = "good"
    else:
        level = "ok"
        reasons.append("runs, but below recommended specs")
    return {"compatible": ok, "level": level, "reasons": reasons}


def _is_downloaded(model: dict[str, Any]) -> bool:
    try:
        from .config import is_downloaded
        return is_downloaded(model["id"])
    except Exception:  # noqa: BLE001
        return False


def get_compatible_models(scan_result: dict[str, Any],
                          models: Optional[list[dict[str, Any]]] = None) -> list[dict[str, Any]]:
    """Return compatible models, annotated with ``_compat`` and ``_tps``,
    sorted by quality (size) then speed."""
    models = get_models() if models is None else models
    out = []
    for m in models:
        compat = check_compatibility(m, scan_result)
        if not compat["compatible"]:
            continue
        mm = dict(m)
        mm["_compat"] = compat
        mm["_tps"] = estimate_tps(m, scan_result)
        out.append(mm)
    out.sort(key=lambda x: (x["_compat"]["level"] == "good", x.get("size_gb", 0)), reverse=True)
    return out


def recommend_model(scan_result: dict[str, Any],
                    models: Optional[list[dict[str, Any]]] = None,
                    min_tps: float = 5.0) -> Optional[dict[str, Any]]:
    """Return the recommended model: the largest compatible model that still
    reaches ``min_tps`` (falls back to the fastest compatible one)."""
    compatible = get_compatible_models(scan_result, models)
    if not compatible:
        return None
    usable = [m for m in compatible if m["_tps"] >= min_tps]
    if usable:
        # Prefer "good" level, then bigger (smarter) models.
        usable.sort(key=lambda m: (m["_compat"]["level"] == "good", m.get("size_gb", 0)), reverse=True)
        return usable[0]
    return max(compatible, key=lambda m: m["_tps"])


def format_model_list(models: list[dict[str, Any]], scan_result: Optional[dict[str, Any]] = None,
                      recommended_id: Optional[str] = None) -> str:
    """Return a numbered, human-readable list with estimated tok/s per model."""
    if not models:
        return "  (no models available)"
    try:
        from .config import load_models
        downloaded = load_models()
    except Exception:  # noqa: BLE001
        downloaded = {}
    lines = [f"  {'#':>2}  {'Model':<28} {'Type':<6} {'Size':>8} {'RAM min':>8} {'tok/s':>7}  Status"]
    lines.append("  " + "-" * 78)
    for i, m in enumerate(models, 1):
        tps = m.get("_tps")
        if tps is None and scan_result:
            tps = estimate_tps(m, scan_result)
        compat = m.get("_compat") or (check_compatibility(m, scan_result) if scan_result else None)
        status = []
        if m.get("id") == recommended_id:
            status.append("* recommended")
        if m.get("id") in downloaded:
            status.append("downloaded")
        if compat and compat["level"] == "no":
            status.append("NOT compatible: " + "; ".join(compat["reasons"]))
        elif compat and compat["level"] == "ok":
            status.append("tight fit")
        tps_s = f"~{tps:g}" if tps else "?"
        lines.append(
            f"  {i:>2}  {str(m.get('name', m['id']))[:28]:<28} {str(m.get('type', ''))[:6]:<6} "
            f"{m.get('size_gb', 0):>6.1f}GB {m.get('ram_min_gb', 0):>6g}GB {tps_s:>7}  {', '.join(status)}"
        )
        desc = m.get("description")
        if desc:
            lines.append(f"      {desc}")
    return "\n".join(lines)
