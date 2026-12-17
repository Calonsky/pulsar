"""Hardware scanner for Pulsar.

Detects GPUs (NVIDIA via ``nvidia-smi``, AMD/Intel/others via ``vulkaninfo``,
``/sys`` on Linux, WMI on Windows, ``system_profiler`` on macOS), RAM, CPU
features (AVX/AVX2/AVX-512/NEON), disk write speed and chooses the best
inference backend: ``cuda`` > ``vulkan`` > ``cpu``.

Token generation for quantized LLMs is memory-bandwidth bound, so the
throughput estimate is computed as::

    t_token = bytes_in_vram / gpu_bw + bytes_in_ram / ram_bw + bytes_on_disk / disk_bw
    tok/s   = 1 / t_token

Main entry points: :func:`scan` and :func:`format_report`.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover - psutil is in requirements
    psutil = None  # type: ignore

from .config import get_logger

log = get_logger("scanner")

ProgressCallback = Callable[[int, int, str, dict], None]

# Approximate effective bandwidths (GB/s) used when a measurement is missing.
DEFAULT_GPU_BW = {"nvidia": 300.0, "amd": 250.0, "intel": 60.0, "apple": 100.0, "other": 50.0}
DEFAULT_RAM_BW = 20.0
DEFAULT_DISK_BW = 1.5
# Fraction of theoretical bandwidth achieved by each backend in practice.
BACKEND_EFFICIENCY = {"cuda": 0.70, "vulkan": 0.50, "cpu": 0.60}
# Reference model for the summary estimate: Qwen3-30B-A3B int4 (~15.2 GB, 3B/30B active).
REFERENCE_MODEL = {"name": "Qwen3 30B-A3B int4", "size_gb": 15.2, "active_ratio": 0.1}

_VENDOR_IDS = {"10de": "nvidia", "1002": "amd", "1022": "amd", "8086": "intel", "106b": "apple"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _run(cmd: list[str], timeout: float = 10.0) -> Optional[str]:
    """Run a command and return stdout, or None if missing/failing."""
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            [exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout,
            errors="replace", **kwargs,
        )
        if proc.returncode != 0:
            log.debug("%s exited %s: %s", cmd[0], proc.returncode, proc.stderr.strip()[:300])
            return None
        return proc.stdout
    except (OSError, subprocess.SubprocessError) as exc:
        log.debug("Command %s failed: %s", cmd, exc)
        return None


def _gb(nbytes: float) -> float:
    return round(nbytes / (1024 ** 3), 2)


def _vendor_from_name(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("nvidia", "geforce", "quadro", "rtx", "gtx", "tesla")):
        return "nvidia"
    if any(k in n for k in ("amd", "radeon", "ati ")):
        return "amd"
    if any(k in n for k in ("intel", "iris", "uhd", "arc")):
        return "intel"
    if "apple" in n:
        return "apple"
    return "other"


def _is_integrated(vendor: str, name: str) -> bool:
    n = name.lower()
    if vendor == "intel":
        # Discrete Arc cards are named "Arc A770", "Arc B580"...; "Arc Graphics" is the iGPU.
        return not re.search(r"arc\(tm\)?\s*[ab]\d{3}|arc [ab]\d{3}", n)
    if vendor == "amd":
        return any(k in n for k in ("vega 8", "vega 7", "radeon graphics", "780m", "760m", "680m", "660m", "610m"))
    return vendor == "apple"


# --------------------------------------------------------------------------
# OS
# --------------------------------------------------------------------------

def detect_os() -> dict[str, Any]:
    """Return basic OS information."""
    return {
        "system": platform.system() or sys.platform,
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


# --------------------------------------------------------------------------
# CPU
# --------------------------------------------------------------------------

def _cpu_name_windows() -> Optional[str]:
    try:
        import winreg  # type: ignore

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        )
        value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        return str(value).strip()
    except Exception:  # noqa: BLE001
        return None


def _cpu_features_windows() -> set[str]:
    feats: set[str] = set()
    try:
        fn = ctypes.windll.kernel32.IsProcessorFeaturePresent  # type: ignore[attr-defined]
        # PF_AVX=39, PF_AVX2=40, PF_AVX512F=41, PF_SSE3=13
        for flag, name in ((13, "sse3"), (39, "avx"), (40, "avx2"), (41, "avx512f")):
            if fn(flag):
                feats.add(name)
    except Exception:  # noqa: BLE001
        pass
    return feats


def detect_cpu() -> dict[str, Any]:
    """Detect CPU model, core count and SIMD features."""
    system = platform.system()
    machine = platform.machine().lower()
    name: Optional[str] = None
    flags: set[str] = set()

    try:
        if system == "Linux" and Path("/proc/cpuinfo").exists():
            text = Path("/proc/cpuinfo").read_text(errors="replace")
            for line in text.splitlines():
                key, _, val = line.partition(":")
                key = key.strip().lower()
                if name is None and key in ("model name", "hardware", "processor") and not val.strip().isdigit():
                    if val.strip():
                        name = val.strip()
                if key in ("flags", "features") and not flags:
                    flags = set(val.lower().split())
        elif system == "Darwin":
            name = (_run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "").strip() or None
            feat = " ".join(
                (_run(["sysctl", "-n", k]) or "")
                for k in ("machdep.cpu.features", "machdep.cpu.leaf7_features")
            )
            flags = set(feat.lower().replace(".", "_").split())
            if "avx2_0" in flags:
                flags.add("avx2")
            if "avx1_0" in flags:
                flags.add("avx")
        elif system == "Windows":
            name = _cpu_name_windows()
            flags = _cpu_features_windows()
    except OSError as exc:
        log.warning("CPU detection error: %s", exc)

    if not name:
        name = platform.processor() or platform.machine() or "Unknown CPU"

    is_arm = machine in ("arm64", "aarch64") or machine.startswith("arm")
    features = {
        "sse3": "sse3" in flags or "pni" in flags,
        "avx": "avx" in flags,
        "avx2": "avx2" in flags,
        "fma": "fma" in flags,
        "f16c": "f16c" in flags,
        "avx512": any(f.startswith("avx512f") for f in flags),
        "avx512_vnni": "avx512_vnni" in flags or "avx512vnni" in flags,
        "avx_vnni": "avx_vnni" in flags,
        "neon": is_arm and ("asimd" in flags or "neon" in flags or system == "Darwin"),
    }

    logical = os.cpu_count() or 1
    physical = None
    if psutil is not None:
        try:
            physical = psutil.cpu_count(logical=False)
        except Exception:  # noqa: BLE001
            physical = None
    freq = None
    if psutil is not None:
        try:
            f = psutil.cpu_freq()
            freq = round(f.max or f.current) if f else None
        except Exception:  # noqa: BLE001
            freq = None

    if features["avx512"]:
        simd = "AVX-512"
    elif features["avx2"]:
        simd = "AVX2"
    elif features["avx"]:
        simd = "AVX"
    elif features["neon"]:
        simd = "NEON"
    else:
        simd = "baseline"

    return {
        "name": name,
        "arch": platform.machine(),
        "cores_physical": physical or logical,
        "cores_logical": logical,
        "max_freq_mhz": freq,
        "features": features,
        "best_simd": simd,
    }


# --------------------------------------------------------------------------
# RAM
# --------------------------------------------------------------------------

def measure_ram_bandwidth(size_mb: int = 256) -> Optional[float]:
    """Rough memory copy bandwidth in GB/s (read + write).

    Both buffers are pre-touched so page faults do not distort the timing.
    """
    try:
        n = size_mb * 1024 * 1024
        src = bytearray(os.urandom(1024 * 1024)) * size_mb
        dst = bytearray(n)
        dst[:] = src  # warm up / fault in pages
        best = None
        for _ in range(4):
            t0 = time.perf_counter()
            dst[:] = src
            dt = time.perf_counter() - t0
            if dt > 0:
                bw = (2 * n) / dt / 1e9
                best = bw if best is None else max(best, bw)
        del src, dst
        return round(best, 1) if best else None
    except MemoryError:
        return None


def detect_ram(measure_bandwidth: bool = True) -> dict[str, Any]:
    """Detect total/available RAM and swap."""
    total = avail = swap = None
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            total, avail = vm.total, vm.available
            swap = psutil.swap_memory().total
        except Exception as exc:  # noqa: BLE001
            log.warning("psutil memory error: %s", exc)
    if total is None and Path("/proc/meminfo").exists():
        try:
            info = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                k, _, v = line.partition(":")
                info[k] = int(v.strip().split()[0]) * 1024
            total = info.get("MemTotal")
            avail = info.get("MemAvailable", info.get("MemFree"))
            swap = info.get("SwapTotal")
        except (OSError, ValueError, IndexError):
            pass
    bw = measure_ram_bandwidth() if measure_bandwidth else None
    return {
        "total_gb": _gb(total) if total else 0.0,
        "available_gb": _gb(avail) if avail else 0.0,
        "swap_gb": _gb(swap) if swap else 0.0,
        "bandwidth_gb_s": bw,
    }


# --------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------

def detect_nvidia() -> list[dict[str, Any]]:
    """Detect NVIDIA GPUs via nvidia-smi."""
    gpus: list[dict[str, Any]] = []
    fields = "name,memory.total,memory.free,driver_version,compute_cap"
    out = _run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    has_cc = True
    if out is None:
        has_cc = False
        out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                    "--format=csv,noheader,nounits"])
    if not out:
        return gpus
    cuda_version = None
    header = _run(["nvidia-smi"])
    if header:
        m = re.search(r"CUDA Version:\s*([\d.]+)", header)
        if m:
            cuda_version = m.group(1)
    for idx, line in enumerate(out.strip().splitlines()):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            vram_total = float(parts[1]) / 1024
            vram_free = float(parts[2]) / 1024
        except ValueError:
            vram_total = vram_free = 0.0
        gpus.append({
            "index": idx,
            "vendor": "nvidia",
            "name": parts[0],
            "vram_gb": round(vram_total, 2),
            "vram_free_gb": round(vram_free, 2),
            "driver": parts[3],
            "cuda_version": cuda_version,
            "compute_capability": parts[4] if has_cc and len(parts) > 4 else None,
            "integrated": False,
            "apis": ["cuda"],
            "source": "nvidia-smi",
        })
    return gpus


def vulkan_runtime_available() -> bool:
    """True if a Vulkan loader library is installed."""
    if os.name == "nt":
        sysroot = os.environ.get("SystemRoot", r"C:\Windows")
        return Path(sysroot, "System32", "vulkan-1.dll").exists()
    for name in ("vulkan", "vulkan.1", "MoltenVK"):
        if ctypes.util.find_library(name):
            return True
    for p in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib/libvulkan.so.1",
              "/usr/lib64/libvulkan.so.1", "/usr/local/lib/libvulkan.dylib"):
        if Path(p).exists():
            return True
    return False


def detect_vulkan() -> list[dict[str, Any]]:
    """Detect Vulkan devices via ``vulkaninfo --summary``."""
    out = _run(["vulkaninfo", "--summary"], timeout=15)
    if not out:
        return []
    devices: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("GPU") and line.rstrip(":").replace("GPU", "").isdigit():
            if current:
                devices.append(current)
            current = {}
            continue
        key, sep, val = line.partition("=")
        if not sep:
            continue
        key, val = key.strip(), val.strip()
        if key in ("deviceName", "deviceType", "vendorID", "driverName", "driverInfo", "apiVersion"):
            current[key] = val
    if current:
        devices.append(current)

    gpus = []
    for i, d in enumerate(devices):
        dtype = d.get("deviceType", "")
        if "CPU" in dtype:  # llvmpipe / software renderer
            continue
        vid = d.get("vendorID", "").lower().replace("0x", "")
        vendor = _VENDOR_IDS.get(vid, _vendor_from_name(d.get("deviceName", "")))
        gpus.append({
            "index": i,
            "vendor": vendor,
            "name": d.get("deviceName", "Unknown Vulkan device"),
            "vram_gb": None,
            "vram_free_gb": None,
            "driver": d.get("driverInfo") or d.get("driverName"),
            "vulkan_api": d.get("apiVersion"),
            "integrated": "INTEGRATED" in dtype,
            "apis": ["vulkan"],
            "source": "vulkaninfo",
        })
    return gpus


def _detect_gpus_linux_sysfs() -> list[dict[str, Any]]:
    """Detect GPUs from /sys/class/drm (Linux, no external tools)."""
    gpus = []
    drm = Path("/sys/class/drm")
    if not drm.exists():
        return gpus
    seen = set()
    for card in sorted(drm.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        try:
            vid = (dev / "vendor").read_text().strip().lower().replace("0x", "")
        except OSError:
            continue
        real = os.path.realpath(dev)
        if real in seen:
            continue
        seen.add(real)
        vendor = _VENDOR_IDS.get(vid, "other")
        vram = None
        try:
            vram = _gb(int((dev / "mem_info_vram_total").read_text().strip()))
        except (OSError, ValueError):
            pass
        name = f"{vendor.upper()} GPU"
        out = _run(["lspci", "-s", os.path.basename(real)])
        if out:
            name = out.split(":", 2)[-1].strip() or name
        gpus.append({
            "index": len(gpus),
            "vendor": vendor,
            "name": name,
            "vram_gb": vram,
            "vram_free_gb": None,
            "driver": os.path.basename(os.path.realpath(dev / "driver")) if (dev / "driver").exists() else None,
            "integrated": vram is not None and vram < 1.0 or _is_integrated(vendor, name),
            "apis": [],
            "source": "sysfs",
        })
    return gpus


def _detect_gpus_windows() -> list[dict[str, Any]]:
    """Detect GPUs on Windows via PowerShell/CIM."""
    cmd = ["powershell", "-NoProfile", "-Command",
           "Get-CimInstance Win32_VideoController | "
           "Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json"]
    out = _run(cmd, timeout=20)
    if not out:
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        data = [data]
    gpus = []
    for i, d in enumerate(data or []):
        name = str(d.get("Name") or "Unknown GPU")
        vendor = _vendor_from_name(name)
        ram = d.get("AdapterRAM")
        # AdapterRAM is a uint32 and saturates at 4 GB.
        vram = _gb(ram) if isinstance(ram, (int, float)) and ram > 0 else None
        gpus.append({
            "index": i, "vendor": vendor, "name": name, "vram_gb": vram,
            "vram_free_gb": None, "driver": d.get("DriverVersion"),
            "integrated": _is_integrated(vendor, name), "apis": [], "source": "wmi",
            "vram_note": "AdapterRAM capped at 4GB" if vram and vram >= 3.9 else None,
        })
    return gpus


def _detect_gpus_macos() -> list[dict[str, Any]]:
    """Detect GPUs on macOS via system_profiler."""
    out = _run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=20)
    if not out:
        return []
    try:
        items = json.loads(out).get("SPDisplaysDataType", [])
    except json.JSONDecodeError:
        return []
    gpus = []
    for i, d in enumerate(items):
        name = d.get("sppci_model") or d.get("_name") or "Unknown GPU"
        vendor = _vendor_from_name(name + " " + str(d.get("spdisplays_vendor", "")))
        vram = None
        vstr = d.get("spdisplays_vram") or d.get("spdisplays_vram_shared") or ""
        m = re.search(r"(\d+)\s*(GB|MB)", str(vstr))
        if m:
            vram = float(m.group(1)) / (1 if m.group(2) == "GB" else 1024)
        gpus.append({
            "index": i, "vendor": vendor, "name": name, "vram_gb": vram,
            "vram_free_gb": None, "driver": d.get("spdisplays_mtlgpufamilysupport"),
            "integrated": vendor in ("apple", "intel"), "apis": ["metal"],
            "source": "system_profiler",
        })
    return gpus


def detect_gpus() -> dict[str, Any]:
    """Detect all GPUs and which compute APIs are available."""
    nvidia = detect_nvidia()
    vulkan = detect_vulkan()
    system = platform.system()
    if system == "Linux":
        generic = _detect_gpus_linux_sysfs()
    elif system == "Windows":
        generic = _detect_gpus_windows()
    elif system == "Darwin":
        generic = _detect_gpus_macos()
    else:
        generic = []

    merged: list[dict[str, Any]] = [dict(g) for g in nvidia]

    def _find(vendor: str, name: str) -> Optional[dict[str, Any]]:
        for g in merged:
            if g["vendor"] == vendor and (
                g["name"].lower() in name.lower() or name.lower() in g["name"].lower()
                or vendor == "nvidia"
            ):
                return g
        return None

    for v in vulkan:
        existing = _find(v["vendor"], v["name"])
        if existing:
            if "vulkan" not in existing["apis"]:
                existing["apis"].append("vulkan")
            existing.setdefault("vulkan_api", v.get("vulkan_api"))
        else:
            merged.append(dict(v))

    for g in generic:
        existing = None
        for m in merged:
            if m["vendor"] == g["vendor"]:
                existing = m
                break
        if existing:
            if existing.get("vram_gb") is None and g.get("vram_gb"):
                existing["vram_gb"] = g["vram_gb"]
            for api in g["apis"]:
                if api not in existing["apis"]:
                    existing["apis"].append(api)
        else:
            merged.append(dict(g))

    vk_runtime = bool(vulkan) or vulkan_runtime_available()
    if vk_runtime:
        for g in merged:
            if g["vendor"] in ("amd", "intel", "nvidia") and "vulkan" not in g["apis"] and g["source"] != "vulkaninfo":
                g["apis"].append("vulkan?")  # loader present, device not verified

    for i, g in enumerate(merged):
        g["index"] = i
    return {
        "devices": merged,
        "cuda_available": bool(nvidia),
        "vulkan_available": bool(vulkan),
        "vulkan_runtime": vk_runtime,
        "vulkaninfo_found": shutil.which("vulkaninfo") is not None,
    }


# --------------------------------------------------------------------------
# Disk
# --------------------------------------------------------------------------

def _disk_type_linux(path: Path) -> Optional[str]:
    try:
        st = os.stat(path)
        major, minor = os.major(st.st_dev), os.minor(st.st_dev)
        sys_dev = Path(f"/sys/dev/block/{major}:{minor}")
        if not sys_dev.exists():
            return None
        real = Path(os.path.realpath(sys_dev))
        # Partition -> parent device
        dev = real if (real / "queue").exists() else real.parent
        name = dev.name
        rot = (dev / "queue" / "rotational").read_text().strip()
        if name.startswith("nvme"):
            return "NVMe"
        return "HDD" if rot == "1" else "SSD"
    except (OSError, ValueError):
        return None


def measure_disk(path: Optional[str | os.PathLike] = None, size_mb: int = 100) -> dict[str, Any]:
    """Measure sequential write speed by writing a temporary file of ``size_mb``."""
    target = Path(path or Path.home()).expanduser()
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        target = Path(tempfile.gettempdir())
    result: dict[str, Any] = {"path": str(target), "free_gb": None, "total_gb": None,
                              "write_mb_s": None, "type": None, "error": None}
    try:
        usage = shutil.disk_usage(target)
        result["free_gb"] = _gb(usage.free)
        result["total_gb"] = _gb(usage.total)
    except OSError as exc:
        result["error"] = str(exc)
        return result

    if platform.system() == "Linux":
        result["type"] = _disk_type_linux(target)

    if size_mb <= 0:
        return result
    if result["free_gb"] is not None and result["free_gb"] * 1024 < size_mb * 2:
        result["error"] = "not enough free space for the test"
        return result

    chunk = os.urandom(4 * 1024 * 1024)
    n_chunks = max(1, size_mb // 4)
    tmp_name = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=".pulsar_disktest_", dir=str(target))
        t0 = time.perf_counter()
        with os.fdopen(fd, "wb", buffering=0) as fh:
            for _ in range(n_chunks):
                fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())
        dt = time.perf_counter() - t0
        if dt > 0:
            result["write_mb_s"] = round(n_chunks * 4 / dt, 1)
    except OSError as exc:
        result["error"] = str(exc)
        log.warning("Disk test failed: %s", exc)
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass

    w = result["write_mb_s"]
    if w:
        if result["type"] is None:
            result["type"] = "NVMe?" if w > 1200 else "SSD?" if w > 250 else "HDD?"
        elif result["type"] == "HDD" and w > 300:
            # Virtual disks often report rotational=1; trust the measurement.
            result["type"] = "SSD (virtual)"
    return result


# --------------------------------------------------------------------------
# Backend decision & estimates
# --------------------------------------------------------------------------

def _best_gpu(gpus: list[dict[str, Any]], api: str) -> Optional[dict[str, Any]]:
    cands = [g for g in gpus if api in g.get("apis", [])]
    if not cands:
        return None
    return max(cands, key=lambda g: ((not g.get("integrated")), g.get("vram_gb") or 0))


def choose_backend(gpu_info: dict[str, Any], ram: dict[str, Any]) -> dict[str, Any]:
    """Pick the best backend: cuda > vulkan > cpu."""
    devices = gpu_info.get("devices", [])
    nv = _best_gpu(devices, "cuda")
    if nv and (nv.get("vram_gb") or 0) >= 2:
        return {"backend": "cuda", "gpu": nv,
                "reason": f"NVIDIA {nv['name']} with {nv.get('vram_gb')} GB VRAM (CUDA {nv.get('cuda_version') or '?'})"}

    vk = _best_gpu(devices, "vulkan") or _best_gpu(devices, "vulkan?")
    if vk:
        verified = "vulkan" in vk.get("apis", [])
        vram = vk.get("vram_gb") or 0
        if vk.get("integrated") and vk["vendor"] == "intel" and vram < 2:
            return {"backend": "cpu", "gpu": None,
                    "reason": f"Only integrated GPU ({vk['name']}): CPU is usually faster"}
        note = "" if verified else " (Vulkan loader found, device not verified: install vulkan-tools to confirm)"
        return {"backend": "vulkan", "gpu": vk,
                "reason": f"{vk['vendor'].upper()} {vk['name']} via Vulkan{note}"}

    if nv:  # NVIDIA with tiny VRAM
        return {"backend": "cpu", "gpu": None, "reason": f"{nv['name']} has too little VRAM; using CPU"}

    gpus_no_api = [g for g in devices if g["vendor"] in ("amd", "intel", "nvidia") and not g.get("integrated")]
    if gpus_no_api:
        return {"backend": "cpu", "gpu": None,
                "reason": f"GPU {gpus_no_api[0]['name']} found but no CUDA/Vulkan runtime: install drivers for GPU acceleration"}
    return {"backend": "cpu", "gpu": None, "reason": "No usable GPU detected"}


def estimate_tokens_per_sec(scan_result: dict[str, Any], size_gb: float,
                            active_ratio: float = 1.0, backend: Optional[str] = None) -> float:
    """Estimate decode tokens/sec for a model of ``size_gb`` on this hardware.

    ``active_ratio`` is the fraction of weights read per token (MoE < 1).
    Weights are placed in VRAM first, then RAM, then streamed from disk.
    """
    backend = backend or scan_result.get("backend", "cpu")
    ram = scan_result.get("ram", {})
    gpu = scan_result.get("gpu") or {}
    disk = scan_result.get("disk", {})

    eff = BACKEND_EFFICIENCY.get(backend, 0.5)
    ram_bw = (ram.get("bandwidth_gb_s") or DEFAULT_RAM_BW)
    ram_bw = max(5.0, min(ram_bw, 120.0)) * BACKEND_EFFICIENCY["cpu"]
    disk_bw = ((disk.get("write_mb_s") or DEFAULT_DISK_BW * 1000) / 1000.0) * 0.8
    disk_bw = max(0.1, disk_bw)

    vram_avail = 0.0
    gpu_bw = 0.0
    if backend in ("cuda", "vulkan") and gpu:
        vram_avail = max(0.0, (gpu.get("vram_free_gb") or gpu.get("vram_gb") or 0) - 1.0)
        gpu_bw = DEFAULT_GPU_BW.get(gpu.get("vendor", "other"), 50.0) * eff
        if gpu.get("integrated"):
            gpu_bw = min(gpu_bw, ram_bw * 1.2)

    ram_avail = max(0.0, (ram.get("available_gb") or ram.get("total_gb", 0) * 0.7) - 2.0)

    in_vram = min(size_gb, vram_avail)
    in_ram = min(size_gb - in_vram, ram_avail)
    on_disk = max(0.0, size_gb - in_vram - in_ram)

    ar = max(0.01, min(1.0, active_ratio))
    t = 0.0
    if in_vram:
        t += in_vram * ar / gpu_bw
    if in_ram:
        t += in_ram * ar / ram_bw
    if on_disk:
        # MoE expert streaming with cache: assume ~30% of disk-resident active weights miss the cache.
        miss = 0.3 if ar < 1.0 else 1.0
        t += on_disk * ar * miss / disk_bw
    if t <= 0:
        return 0.0
    return round(1.0 / t, 1)


# --------------------------------------------------------------------------
# main scan
# --------------------------------------------------------------------------

def _print_progress(step: int, total: int, message: str, partial: dict) -> None:
    print(f"  [{step}/{total}] {message}", flush=True)


def scan(progress: Optional[ProgressCallback] = _print_progress,
         disk_test: bool = True, disk_test_mb: int = 100,
         disk_path: Optional[str | os.PathLike] = None,
         measure_ram_bw: bool = True,
         progress_cb: Optional[Callable[[str], Any]] = None) -> dict[str, Any]:
    """Run the full hardware scan.

    Args:
        progress: callback ``(step, total, message, partial_result)``; pass
            ``None`` to silence. Defaults to printing to stdout.
        disk_test: run the sequential write benchmark.
        disk_test_mb: size of the benchmark file.
        disk_path: where to test (defaults to the configured model dir).
        measure_ram_bw: run a quick RAM bandwidth probe.
        progress_cb: simpler alternative callback receiving only the message.

    Returns:
        dict with keys ``os, cpu, ram, gpus, disk, backend, backend_reason,
        gpu, estimate, warnings, scan_time_s``.
    """
    if progress_cb is not None:
        _simple = progress_cb
        progress = lambda i, n, msg, partial: _simple(f"[{i}/{n}] {msg}")  # noqa: E731
    t_start = time.perf_counter()
    result: dict[str, Any] = {"warnings": []}
    total = 6

    def step(i: int, msg: str) -> None:
        log.info("scan %d/%d: %s", i, total, msg)
        if progress:
            try:
                progress(i, total, msg, result)
            except Exception as exc:  # noqa: BLE001 - never let UI break the scan
                log.debug("progress callback error: %s", exc)

    step(1, "Detecting operating system...")
    result["os"] = detect_os()

    step(2, "Detecting CPU...")
    try:
        result["cpu"] = detect_cpu()
    except Exception as exc:  # noqa: BLE001
        log.exception("CPU detection failed")
        result["cpu"] = {"name": "Unknown", "cores_physical": os.cpu_count() or 1,
                         "cores_logical": os.cpu_count() or 1, "features": {}, "best_simd": "?"}
        result["warnings"].append(f"CPU detection failed: {exc}")

    step(3, "Measuring RAM...")
    try:
        result["ram"] = detect_ram(measure_bandwidth=measure_ram_bw)
    except Exception as exc:  # noqa: BLE001
        log.exception("RAM detection failed")
        result["ram"] = {"total_gb": 0.0, "available_gb": 0.0, "swap_gb": 0.0, "bandwidth_gb_s": None}
        result["warnings"].append(f"RAM detection failed: {exc}")

    step(4, "Detecting GPUs (CUDA / Vulkan)...")
    try:
        gpu_info = detect_gpus()
    except Exception as exc:  # noqa: BLE001
        log.exception("GPU detection failed")
        gpu_info = {"devices": [], "cuda_available": False, "vulkan_available": False,
                    "vulkan_runtime": False, "vulkaninfo_found": False}
        result["warnings"].append(f"GPU detection failed: {exc}")
    result["gpus"] = gpu_info

    step(5, f"Testing disk speed ({disk_test_mb} MB write)..." if disk_test else "Checking disk...")
    if disk_path is None:
        try:
            from .config import load as _load_cfg
            disk_path = _load_cfg().get("model_dir")
        except Exception:  # noqa: BLE001
            disk_path = None
    result["disk"] = measure_disk(disk_path, disk_test_mb if disk_test else 0)

    step(6, "Choosing backend...")
    decision = choose_backend(gpu_info, result["ram"])
    result["backend"] = decision["backend"]
    result["recommended_backend"] = decision["backend"]  # alias used by the CLI
    result["backend_reason"] = decision["reason"]
    result["gpu"] = decision["gpu"]

    cpu_feats = result["cpu"].get("features", {})
    if result["backend"] == "cpu" and not (cpu_feats.get("avx2") or cpu_feats.get("neon")):
        result["warnings"].append("CPU without AVX2/NEON: inference will be very slow")
    if result["ram"].get("total_gb", 0) and result["ram"]["total_gb"] < 8:
        result["warnings"].append("Less than 8 GB RAM: only small models will run")
    if gpu_info.get("devices") and not gpu_info.get("vulkaninfo_found") and result["backend"] != "cuda":
        result["warnings"].append("'vulkaninfo' not found: install vulkan-tools for accurate GPU detection")
    dtype = (result["disk"].get("type") or "")
    if dtype.startswith("HDD"):
        result["warnings"].append("Model directory is on a slow disk: use an SSD/NVMe for large models")

    ref = REFERENCE_MODEL
    result["estimate"] = {
        "reference_model": ref["name"],
        "tokens_per_sec": estimate_tokens_per_sec(result, ref["size_gb"], ref["active_ratio"]),
        "dense_8b_tokens_per_sec": estimate_tokens_per_sec(result, 5.0, 1.0),
    }
    result["scan_time_s"] = round(time.perf_counter() - t_start, 2)
    log.info("Scan done: backend=%s reason=%s", result["backend"], result["backend_reason"])
    if progress:
        try:
            progress(total, total, "Scan complete", result)
        except Exception:  # noqa: BLE001
            pass
    return result


def format_report(scan_result: dict[str, Any]) -> str:
    """Return a human-readable multi-line report of a scan result."""
    r = scan_result
    lines = []
    osi = r.get("os", {})
    cpu = r.get("cpu", {})
    ram = r.get("ram", {})
    disk = r.get("disk", {})
    gpus = r.get("gpus", {}).get("devices", [])

    lines.append("=" * 60)
    lines.append(" PULSAR - Hardware report")
    lines.append("=" * 60)
    lines.append(f" OS       : {osi.get('system')} {osi.get('release')} ({osi.get('machine')})")
    feats = [k.upper() for k, v in (cpu.get("features") or {}).items() if v]
    lines.append(f" CPU      : {cpu.get('name')}")
    lines.append(f"            {cpu.get('cores_physical')} cores / {cpu.get('cores_logical')} threads"
                 f" - SIMD: {cpu.get('best_simd')}")
    if feats:
        lines.append(f"            features: {', '.join(feats)}")
    bw = ram.get("bandwidth_gb_s")
    lines.append(f" RAM      : {ram.get('total_gb')} GB total, {ram.get('available_gb')} GB free"
                 + (f", ~{bw} GB/s" if bw else ""))
    if gpus:
        for g in gpus:
            vram = f"{g['vram_gb']} GB" if g.get("vram_gb") else "VRAM ?"
            apis = ", ".join(g.get("apis") or []) or "no compute API"
            kind = "iGPU" if g.get("integrated") else "GPU"
            lines.append(f" {kind:<9}: {g['name']} ({vram}) [{apis}]")
            if g.get("cuda_version"):
                lines.append(f"            driver {g.get('driver')} - CUDA {g['cuda_version']}")
    else:
        lines.append(" GPU      : none detected")
    speed = f"{disk.get('write_mb_s')} MB/s write" if disk.get("write_mb_s") else "speed n/a"
    lines.append(f" Disk     : {disk.get('type') or '?'} - {speed} - {disk.get('free_gb')} GB free ({disk.get('path')})")
    lines.append("-" * 60)
    lines.append(f" Backend  : {str(r.get('backend', '?')).upper()}")
    lines.append(f"            {r.get('backend_reason', '')}")
    est = r.get("estimate", {})
    if est:
        lines.append(f" Estimate : ~{est.get('tokens_per_sec')} tok/s on {est.get('reference_model')}")
        lines.append(f"            ~{est.get('dense_8b_tokens_per_sec')} tok/s on a dense 8B int4")
    for w in r.get("warnings", []):
        lines.append(f" ! {w}")
    if r.get("scan_time_s") is not None:
        lines.append(f" (scan took {r['scan_time_s']} s)")
    lines.append("=" * 60)
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(format_report(scan()))
