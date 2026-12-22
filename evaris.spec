# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build spec for packaged EVARIS Windows application (.exe)."""

from pathlib import Path

block_cipher = None
ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "assets"), "assets"),
    (str(ROOT / "config" / "evaris.ico"), "config"),
    (str(ROOT / "core" / "prompt.txt"), "core"),
    (str(ROOT / "core" / "prompt_vision.txt"), "core"),
    (str(ROOT / "core" / "face_model.obj"), "core"),
    (str(ROOT / "dashboard" / "static"), "dashboard/static"),
    # New logo and avatar assets
    (str(ROOT / "assets" / "evaris_logo_new_transparent.png"), "assets"),
    (str(ROOT / "assets" / "evaris_logo_full.png"), "assets"),
    # Floating avatars
    (str(ROOT / "assets" / "evaris_floating_avatar.png"), "assets"),
    (str(ROOT / "assets" / "vision_floating_avatar.png"), "assets"),
]
for optional in (
    ROOT / "core" / "vision_bust.npz",
    ROOT / "core" / "vision_tex.png",
    ROOT / "core" / "vision_detail.png",
):
    if optional.is_file():
        datas.append((str(optional), "core"))

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "core.branding",
        "actions._local_worker",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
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
    name="EVARIS",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "config" / "evaris.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="EVARIS",
)
