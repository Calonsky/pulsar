# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Pulsar macOS .app bundle."""
import os
from pathlib import Path

block_cipher = None

# Include core/pulsar-server if it was downloaded by build/download_llama.py
_binaries = []
_core_bin = Path("core/pulsar-server")
if _core_bin.exists():
    _binaries.append((str(_core_bin), "core"))

a = Analysis(
    ["launcher/main_gui.py"],
    pathex=[str(Path(".").absolute())],
    binaries=_binaries,
    datas=[
        ("models/catalog.json", "models"),
        ("ui/gui", "ui/gui"),
        ("launcher", "launcher"),
    ],
    hiddenimports=[
        "customtkinter",
        "PIL",
        "PIL.Image",
        "PIL.ImageTk",
        "requests",
        "tqdm",
        "psutil",
        "huggingface_hub",
        "huggingface_hub.file_download",
        "launcher",
        "launcher.scanner",
        "launcher.catalog",
        "launcher.downloader",
        "launcher.server",
        "launcher.config",
        "launcher.main_gui",
        "ui",
        "ui.gui",
        "ui.gui.app",
        "winreg",          # noqa: safe to list even on non-Windows
        "ctypes.wintypes",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "numpy", "scipy", "pandas"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Pulsar",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Pulsar",
)

app = BUNDLE(
    coll,
    name="Pulsar.app",
    bundle_identifier="com.calonsky.pulsar",
    info_plist={
        "NSHighResolutionCapable": True,
        "CFBundleShortVersionString": "0.1.0",
        "CFBundleVersion": "0.1.0",
        "CFBundleName": "Pulsar",
        "CFBundleDisplayName": "Pulsar",
        "LSMinimumSystemVersion": "12.0",
        "NSAppleEventsUsageDescription": "Pulsar uses this to manage the inference engine process.",
    },
)
