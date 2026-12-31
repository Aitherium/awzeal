#!/usr/bin/env python3
"""Offline verification suite for awzeal host tools, HolyC lint, Bonsai C parity, and leak hygiene."""
from __future__ import annotations

import importlib.util
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
AIPACK_DIR = REPO_ROOT / "aipack"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _iso_dir_record(name: bytes, extent_lba: int, size: int, *, is_dir: bool) -> bytes:
    rec_len = 33 + len(name)
    if rec_len % 2 == 1:
        rec_len += 1
    buf = bytearray(rec_len)
    buf[0] = rec_len
    struct.pack_into("<I", buf, 2, extent_lba)
    struct.pack_into(">I", buf, 6, extent_lba)
    struct.pack_into("<I", buf, 10, size)
    struct.pack_into(">I", buf, 14, size)
    buf[25] = 0x02 if is_dir else 0x00
    buf[32] = len(name)
    buf[33 : 33 + len(name)] = name
    return bytes(buf)


def _build_minimal_iso(kernel_bytes: bytes, *, boot_dir_name: bytes = b"BOOT", kernel_name: bytes = b"KERNEL.ZXE;1") -> bytes:
    # Sector 16: PVD, Sector 18: root dir, Sector 19: /Boot dir, Sector 20+: Kernel.ZXE
    iso = bytearray(22 * 2048)

    # /Boot directory at sector 19: includes a distractor ending in '1' to verify removesuffix(';1')
    boot_entries = (
        _iso_dir_record(b"\x00", 19, 2048, is_dir=True)
        + _iso_dir_record(b"\x01", 18, 2048, is_dir=True)
        + _iso_dir_record(b"KERNEL1;1", 21, 16, is_dir=False)
        + _iso_dir_record(kernel_name, 20, len(kernel_bytes), is_dir=False)
    )
    iso[19 * 2048 : 19 * 2048 + len(boot_entries)] = boot_entries

    # Root directory at sector 18
    root_entries = (
        _iso_dir_record(b"\x00", 18, 2048, is_dir=True)
        + _iso_dir_record(b"\x01", 18, 2048, is_dir=True)
        + _iso_dir_record(boot_dir_name, 19, len(boot_entries), is_dir=True)
    )
    iso[18 * 2048 : 18 * 2048 + len(root_entries)] = root_entries

    # Primary Volume Descriptor at sector 16
    pvd = bytearray(2048)
    pvd[0:6] = b"\x01CD001"
    pvd[6] = 1
    root_rec = _iso_dir_record(b"\x00", 18, len(root_entries), is_dir=True)
    assert len(root_rec) == 34
    pvd[156 : 156 + 34] = root_rec
    iso[16 * 2048 : 17 * 2048] = pvd

    # Kernel payload at sector 20
    iso[20 * 2048 : 20 * 2048 + len(kernel_bytes)] = kernel_bytes
    return bytes(iso)


def test_check_iso_kernel_detects_fork_and_stock_images(tmp_path: Path) -> None:
    mod = _load_module("awzeal_check_iso_kernel", REPO_ROOT / "tools" / "check_iso_kernel.py")

    fork_payload = b"\x00" * 64 + b"FluxDump: invalid vector\x00SyscallInit: INT 0x80\x00"
    fork_iso = tmp_path / "fork.iso"
    fork_iso.write_bytes(_build_minimal_iso(fork_payload))
    with fork_iso.open("rb") as fh:
        assert mod.find_kernel(fh) == (20, len(fork_payload))
    assert mod.main([str(fork_iso)]) == 0

    stock_payload = b"\x00" * 64 + b"plain stock kernel bytes"
    stock_iso = tmp_path / "stock.iso"
    stock_iso.write_bytes(_build_minimal_iso(stock_payload, boot_dir_name=b"Boot", kernel_name=b"Kernel.ZXE;1"))
    assert mod.main([str(stock_iso)]) == 1


def test_patch_once_roundtrip_and_missing_nul_guard(tmp_path: Path) -> None:
    mod = _load_module("awzeal_patch_once", AIPACK_DIR / "host" / "patch_once.py")

    body1 = b"//Place this file in /Home\nInstall onto hard drive? (slot 1 padding................)"
    body2 = b"//Place this file in /Home\nInstall onto hard drive? (slot 2 padding................)"
    src_iso = tmp_path / "in.iso"
    dst_iso = tmp_path / "out.iso"
    once_zc = tmp_path / "ONCE.ZC"
    once_zc.write_bytes(b"//ZAI autostart\r\nExeFile(\"RUN.ZC\");\r\n")
    src_iso.write_bytes(b"HEAD" + body1 + b"\x00MID" + body2 + b"\x00TAIL")

    assert mod.main(str(src_iso), str(dst_iso), str(once_zc)) == 0
    patched = dst_iso.read_bytes()
    assert len(patched) == len(src_iso.read_bytes())
    assert patched.count(b"//ZAI autostart\n") == 2
    assert b"\r\n" not in patched

    # Unterminated body without NUL byte fails closed cleanly with rc=1
    bad_iso = tmp_path / "bad.iso"
    bad_iso.write_bytes(b"//Place this file in /Home\nInstall onto hard drive without NUL")
    assert mod.main(str(bad_iso), str(dst_iso), str(once_zc)) == 1


def test_pack_engine_relocation_diff(tmp_path: Path) -> None:
    mod = _load_module("awzeal_pack_engine", AIPACK_DIR / "engine" / "pack_engine.py")

    img0 = bytearray(b"ZLE1" + b"\x00" * 60)
    imgd = bytearray(img0)
    delta = 0x10000000
    struct.pack_into("<Q", img0, 16, 0x0000000000001234)
    struct.pack_into("<Q", imgd, 16, 0x0000000000001234 + delta)
    struct.pack_into("<I", img0, 60, 0x00000400)
    struct.pack_into("<I", imgd, 60, 0x00000400 + delta)

    p0 = tmp_path / "base0.bin"
    pd = tmp_path / "baseD.bin"
    out = tmp_path / "ENGINE.BIN"
    p0.write_bytes(img0)
    pd.write_bytes(imgd)

    assert mod.main(str(p0), str(pd), "0x10000000", str(out)) == 0
    blob = out.read_bytes()
    magic, img_sz, n64, n32 = struct.unpack_from("<4sIII", blob, 0)
    assert magic == b"ZENG"
    assert img_sz == 64
    assert (n64, n32) == (1, 1)
    r64, r32 = struct.unpack_from("<II", blob, 16)
    assert (r64, r32) == (16, 60)
    assert blob[64:] == bytes(img0)


def test_mkaikernel_and_holyc_lint(tmp_path: Path) -> None:
    mkaikernel = _load_module("awzeal_mkaikernel", AIPACK_DIR / "host" / "mkaikernel.py")
    holyc_lint = _load_module("awzeal_holyc_lint", AIPACK_DIR / "host" / "holyc_lint.py")

    out_zc = tmp_path / "AIKERNEL.ZC"
    assert mkaikernel.main(str(REPO_ROOT / "src"), str(out_zc)) == 0
    text = out_zc.read_bytes()
    assert b"CKernelState kernel_state;" in text
    assert b"FluxIDT.ZC" in text

    zc_files = [
        *sorted((AIPACK_DIR / "zealos").glob("*.ZC")),
        *sorted((AIPACK_DIR / "bonsai" / "zealos").glob("*.ZC")),
        *(REPO_ROOT / "src" / "Kernel" / name for name in ("FluxIDT.ZC", "CapEngine.ZC", "AgentForge.ZC", "Syscall.ZC")),
        out_zc,
    ]
    assert holyc_lint.main([str(p) for p in zc_files]) == 0
    assert holyc_lint.main([str(AIPACK_DIR / "host" / "selftest" / "bad_continue.ZC")]) == 1


def test_bonsai_c_kernel_parity(tmp_path: Path) -> None:
    gcc = shutil.which("gcc") or shutil.which("cc")
    if not gcc:
        pytest.skip("C compiler unavailable")
    binary = tmp_path / "kernel_test"
    src = AIPACK_DIR / "bonsai" / "tests" / "kernel_test.c"
    compile_res = subprocess.run(
        [
            gcc, "-O2", "-mavx2", "-mfma", "-mf16c", "-fno-math-errno",
            "-Wall", "-Wextra", "-Wno-unused-parameter", "-Wno-unused-function",
            str(src), "-o", str(binary), "-lm",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_res.returncode == 0, compile_res.stderr
    run_res = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run_res.returncode == 0, run_res.stdout + run_res.stderr
    assert "KERNEL-PARITY PASS: 241 checks, 0 failed" in run_res.stdout


def test_no_hardcoded_owner_paths_in_scripts() -> None:
    leak_re = re.compile(r"AitherOS-Fresh|AitherOS-Worktrees|/var/home/wzns|/mnt/[cd]/AitherOS")
    scan_roots = [AIPACK_DIR, REPO_ROOT / "build", REPO_ROOT / "tools", REPO_ROOT / "image"]
    hits: list[str] = []
    for root in scan_roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if "__pycache__" in p.parts:
                continue
            if not p.is_file() or p.suffix.lower() in {".png", ".ppm", ".iso", ".bin", ".raw", ".o", ".pyc"}:
                continue
            if p.resolve() == Path(__file__).resolve():
                continue
            data = p.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(data.splitlines(), 1):
                if leak_re.search(line):
                    hits.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not hits, "Hardcoded owner paths found:\n" + "\n".join(hits)
