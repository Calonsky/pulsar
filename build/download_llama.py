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


def get_latest_tag() -> str:
    url = "https://api.github.com/repos/ggerganov/llama.cpp/releases/latest"
    req = urllib.request.Request(url, headers={"User-Agent": "pulsar-build"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())["tag_name"]


def asset_name(tag: str) -> str:
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin":
        arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64"
        return f"llama-{tag}-bin-macos-{arch}.zip"
    if system == "Windows":
        return f"llama-{tag}-bin-win-cuda-cu12.4-x64.zip"
    # Linux
    return f"llama-{tag}-bin-ubuntu-x64.zip"


def download(tag: str, dest_dir: Path) -> Path:
    asset = asset_name(tag)
    url = f"https://github.com/ggerganov/llama.cpp/releases/download/{tag}/{asset}"
    zip_path = dest_dir / "llama.zip"
    tmp_dir = dest_dir / "_llama_tmp"

    print(f"Tag   : {tag}")
    print(f"Asset : {asset}")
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
    raise FileNotFoundError(f"llama-server not found in {asset}")


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "core"
    dest.mkdir(parents=True, exist_ok=True)

    # Allow pinning a specific tag via argv or env
    tag = (len(sys.argv) > 2 and sys.argv[2]) or os.environ.get("LLAMA_TAG") or get_latest_tag()
    download(tag, dest)
    print("Done ✓")
