# SPDX-License-Identifier: MIT
"""Regression tests for GitHub issue #2537:
1. Host GPU pack auto-detection excludes unsupported legacy/non-Arc Intel iGPUs
   (e.g. Intel UHD Graphics 770 / Iris Xe) when an NVIDIA or AMD dGPU is present,
   while preserving Intel Arc/XMX auto-detection and explicit --packs sycl.
2. Offline bundle N19 stream-verification of unselected archived members does not
   charge the extraction _ArchiveBudget, and multi-pack extraction is sized with a
   bundle-level budget while keeping per-archive zip-bomb limits intact.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

from maya_app.install import crypto, manager as inst_mgr, release_index as ri, repo_identity


def _make_zip_bytes(path: Path, entries: Dict[str, bytes], *, compress: int = zipfile.ZIP_DEFLATED) -> Tuple[Path, str, int]:
    with zipfile.ZipFile(path, "w", compression=compress) as zf:
        for name, body in entries.items():
            zf.writestr(name, body)
    raw = path.read_bytes()
    return path, hashlib.sha256(raw).hexdigest(), len(raw)


def _zip_inner_bytes(path: Path) -> int:
    with zipfile.ZipFile(path, "r") as zf:
        return sum(int(zi.file_size) for zi in zf.infolist() if not (zi.is_dir() or zi.filename.endswith("/")))


def _build_multipack_bundle(
    root: Path,
    *,
    core_payload_size: int = 32 * 1024,
    cuda12_inner_size: int = 300 * 1024,
    cuda13_inner_size: int = 180 * 1024,
    sycl_inner_size: int = 240 * 1024,
    store_uncompressed: bool = True,
) -> Dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    seed, pub = crypto.generate_ed25519_keypair(force_pure_python=True)
    plat = ri.current_platform_id()
    version = "2.0.4"
    ext = ".dll" if plat.startswith("windows-") else ".so"
    exe = "maya-core.exe" if plat.startswith("windows-") else "maya-core"
    comp = zipfile.ZIP_STORED if store_uncompressed else zipfile.ZIP_DEFLATED

    # Use deterministic non-zero pseudo-random-like bytes when stored uncompressed,
    # or compressible bytes when testing decompression caps.
    def _blob(tag: bytes, size: int) -> bytes:
        if not store_uncompressed:
            return (tag * ((size // len(tag)) + 1))[:size]
        # Simple fast deterministic pattern with tag prefix
        block = (tag + bytes(range(256))) * 4
        return (block * ((size // len(block)) + 1))[:size]

    core_z, core_sha, core_sz = _make_zip_bytes(
        root / "core.zip",
        {exe: _blob(b"CORE", core_payload_size)},
        compress=comp,
    )
    cuda12_z, c12_sha, c12_sz = _make_zip_bytes(
        root / "cuda12.zip",
        {f"packs/cuda12/maya-backend-cuda12{ext}": _blob(b"CU12", cuda12_inner_size)},
        compress=comp,
    )
    cuda13_z, c13_sha, c13_sz = _make_zip_bytes(
        root / "cuda13.zip",
        {f"packs/cuda13/maya-backend-cuda13{ext}": _blob(b"CU13", cuda13_inner_size)},
        compress=comp,
    )
    sycl_z, sycl_sha, sycl_sz = _make_zip_bytes(
        root / "sycl.zip",
        {f"packs/sycl/maya-backend-sycl{ext}": _blob(b"SYCL", sycl_inner_size)},
        compress=comp,
    )

    idx_unsigned: Dict[str, Any] = {
        "schema": ri.RELEASE_INDEX_SCHEMA_VERSION,
        "platform": plat,
        "repo": repo_identity.CANONICAL_REPO_SLUG,
        "public_key": pub.hex(),
        "core": {
            "latest": version,
            version: {
                "filename": f"maya-core-{version}.zip",
                "sha256": core_sha,
                "size": core_sz,
                "entrypoint": exe,
                "core_build_mode": ri.CORE_BUILD_MODE_BUILTIN,
                "builtin_models": list(ri.IN_SCOPE_MODELS),
            },
        },
        "packs": {
            "cuda12": {
                "latest": version,
                version: {"filename": f"maya-pack-cuda12-{version}.zip", "sha256": c12_sha, "size": c12_sz},
            },
            "cuda13": {
                "latest": version,
                version: {"filename": f"maya-pack-cuda13-{version}.zip", "sha256": c13_sha, "size": c13_sz},
            },
            "sycl": {
                "latest": version,
                version: {"filename": f"maya-pack-sycl-{version}.zip", "sha256": sycl_sha, "size": sycl_sz},
            },
        },
        "modules": {},
        "releases": {
            version: {
                "core": version,
                "core_build_mode": ri.CORE_BUILD_MODE_BUILTIN,
                "builtin_models": list(ri.IN_SCOPE_MODELS),
                "packs": ["cuda12", "cuda13", "sycl"],
                "modules": {},
            }
        },
    }
    idx_signed = crypto.sign_index(idx_unsigned, seed, force_pure_python=True)
    creator = inst_mgr.InstallManager(root / "creator", public_key=pub, production=False)
    bundle_path = creator.create_bundle(
        root / "multipack-bundle.zip",
        idx_signed,
        {
            ("core", "core", version): core_z,
            ("pack", "cuda12", version): cuda12_z,
            ("pack", "cuda13", version): cuda13_z,
            ("pack", "sycl", version): sycl_z,
        },
        public_key=pub,
        core_versions=[version],
        pack_versions={"cuda12": [version], "cuda13": [version], "sycl": [version]},
    )
    return {
        "pub": pub,
        "version": version,
        "bundle": bundle_path,
        "core_z": core_z,
        "cuda12_z": cuda12_z,
        "cuda13_z": cuda13_z,
        "sycl_z": sycl_z,
    }


class HostGpuPackAutodetectTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(prefix="maya-2537-gpu-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manager = inst_mgr.InstallManager(self.root)

    def test_windows_nvidia_plus_uhd770_excludes_sycl_and_keeps_explicit_sycl(self) -> None:
        ps_stdout = (
            "PCI\\VEN_10DE&DEV_2BB1&SUBSYS_204B10DE&REV_A1\\4&1234567&0&0008\t"
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition\n"
            "PCI\\VEN_8086&DEV_A780&SUBSYS_88821043&REV_04\\3&11583659&0&10\t"
            "Intel(R) UHD Graphics 770\n"
        )
        with (
            mock.patch.object(Path, "exists", lambda p: str(p) == "/dev/dxg"),
            mock.patch.object(inst_mgr.sys, "platform", "win32"),
            mock.patch.object(inst_mgr.subprocess, "run", return_value=mock.Mock(stdout=ps_stdout)),
            mock.patch.object(self.manager, "_detect_cuda_pack", return_value="cuda13"),
        ):
            adapters = self.manager._detect_gpu_adapters()
            self.assertEqual(adapters, ["cuda"])
            selected = self.manager._select_target_packs(
                ["cuda12", "cuda13", "sycl"],
                "windows-x86_64",
                packs=None,
                preferred=None,
                select_for_host=True,
            )
            self.assertEqual(selected, ["cuda13"])

            # Explicit --packs sycl and --backend sycl continue to work.
            self.assertEqual(
                self.manager._select_target_packs(
                    ["cuda12", "cuda13", "sycl"],
                    "windows-x86_64",
                    packs=["sycl"],
                    preferred=None,
                    select_for_host=True,
                ),
                ["sycl"],
            )
            self.assertEqual(
                self.manager._select_target_packs(
                    ["cuda12", "cuda13", "sycl"],
                    "windows-x86_64",
                    packs=None,
                    preferred="sycl",
                    select_for_host=True,
                ),
                ["sycl"],
            )
            self.assertEqual(
                self.manager._select_target_packs(
                    ["cuda12", "cuda13", "sycl"],
                    "windows-x86_64",
                    packs=["cuda13", "sycl"],
                    preferred=None,
                    select_for_host=True,
                ),
                ["cuda13", "sycl"],
            )

    def test_windows_amd_plus_iris_xe_and_non_xmx_mtl_excludes_sycl(self) -> None:
        ps_stdout = (
            "PCI\\VEN_1002&DEV_744C&SUBSYS_0E3A1002&REV_C8\\6&1234&0&00000008\t"
            "AMD Radeon RX 7900 XTX\n"
            "PCI\\VEN_8086&DEV_9A49&SUBSYS_12341028&REV_01\\3&11583659&0&10\t"
            "Intel(R) Iris(R) Xe Graphics\n"
            "PCI\\VEN_8086&DEV_7D55&SUBSYS_12341028&REV_08\\3&11583659&0&11\t"
            "Intel(R) Arc(TM) Graphics\n"
        )
        with (
            mock.patch.object(Path, "exists", lambda p: str(p) == "/dev/dxg"),
            mock.patch.object(inst_mgr.sys, "platform", "win32"),
            mock.patch.object(inst_mgr.subprocess, "run", return_value=mock.Mock(stdout=ps_stdout)),
            mock.patch.object(self.manager, "_detect_cuda_pack", return_value=None),
        ):
            adapters = self.manager._detect_gpu_adapters()
            self.assertEqual(adapters, ["hip"])
            selected = self.manager._select_target_packs(
                ["cuda12", "cuda13", "hip-win", "sycl"],
                "windows-x86_64",
                packs=None,
                preferred=None,
                select_for_host=True,
            )
            self.assertEqual(selected, ["hip-win"])

    def test_windows_arc_xmx_gpus_still_autoselect_sycl(self) -> None:
        cases = [
            (
                "arc_b580_plus_uhd770",
                "PCI\\VEN_8086&DEV_E20B&SUBSYS_12348086\\4&1&0&0\tIntel(R) Arc(TM) B580 Graphics\n"
                "PCI\\VEN_8086&DEV_A780&SUBSYS_12348086\\3&1&0&10\tIntel(R) UHD Graphics 770\n",
                ["sycl"],
                ["sycl"],
            ),
            (
                "arc_a770_solo",
                "PCI\\VEN_8086&DEV_56A0&SUBSYS_12348086\\4&1&0&0\tIntel(R) Arc(TM) A770 Graphics\n",
                ["sycl"],
                ["sycl"],
            ),
            (
                "nvidia_plus_arc_b580",
                "PCI\\VEN_10DE&DEV_2684&SUBSYS_123410DE\\4&1&0&0\tNVIDIA GeForce RTX 4090\n"
                "PCI\\VEN_8086&DEV_E20B&SUBSYS_12348086\\4&2&0&0\tIntel(R) Arc(TM) B580 Graphics\n",
                ["cuda", "sycl"],
                ["cuda13", "sycl"],
            ),
            (
                "lunar_lake_xmx_140v",
                "PCI\\VEN_8086&DEV_64A0&SUBSYS_12348086\\3&1&0&10\tIntel(R) Arc(TM) 140V GPU\n",
                ["sycl"],
                ["sycl"],
            ),
            (
                "future_arc_name_fallback",
                "PCI\\VEN_8086&DEV_E305&SUBSYS_12348086\\4&1&0&0\tIntel(R) Arc(TM) C770 Graphics\n",
                ["sycl"],
                ["sycl"],
            ),
        ]
        for label, ps_stdout, want_adapters, want_packs in cases:
            with (
                self.subTest(case=label),
                mock.patch.object(Path, "exists", lambda p: str(p) == "/dev/dxg"),
                mock.patch.object(inst_mgr.sys, "platform", "win32"),
                mock.patch.object(inst_mgr.subprocess, "run", return_value=mock.Mock(stdout=ps_stdout)),
                mock.patch.object(self.manager, "_detect_cuda_pack", return_value="cuda13"),
            ):
                self.assertEqual(self.manager._detect_gpu_adapters(), want_adapters)
                self.assertEqual(
                    self.manager._select_target_packs(
                        ["cuda12", "cuda13", "sycl"],
                        "windows-x86_64",
                        packs=None,
                        preferred=None,
                        select_for_host=True,
                    ),
                    want_packs,
                )

    def test_intel_sycl_classifier_edge_cases(self) -> None:
        self.assertFalse(inst_mgr.InstallManager._is_supported_intel_sycl_gpu("a780", "Intel(R) UHD Graphics 770"))
        self.assertFalse(inst_mgr.InstallManager._is_supported_intel_sycl_gpu("4680", "Intel(R) UHD Graphics 770"))
        self.assertFalse(inst_mgr.InstallManager._is_supported_intel_sycl_gpu("9a49", "Intel(R) Iris(R) Xe Graphics"))
        self.assertFalse(inst_mgr.InstallManager._is_supported_intel_sycl_gpu("7d55", "Intel(R) Arc(TM) Graphics"))
        self.assertFalse(inst_mgr.InstallManager._is_supported_intel_sycl_gpu("7d67", "Intel(R) Graphics"))
        self.assertFalse(inst_mgr.InstallManager._is_supported_intel_sycl_gpu("c123", "Intel(R) UHD Graphics 870"))
        self.assertFalse(inst_mgr.InstallManager._is_supported_intel_sycl_gpu(None, ""))
        self.assertTrue(inst_mgr.InstallManager._is_supported_intel_sycl_gpu("e20b", "Microsoft Basic Display Adapter"))
        self.assertTrue(inst_mgr.InstallManager._is_supported_intel_sycl_gpu("56a0", ""))
        self.assertTrue(inst_mgr.InstallManager._is_supported_intel_sycl_gpu("7d51", "Intel(R) Arc(TM) 140T GPU"))
        self.assertTrue(inst_mgr.InstallManager._is_supported_intel_sycl_gpu("0bd5", "Intel Data Center GPU Max"))

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux sysfs PCI detection")
    def test_linux_sysfs_nvidia_plus_uhd770_excludes_sycl_and_allows_arc(self) -> None:
        def _mk_pci(name: str, vendor: str, device: str, with_render: bool = False) -> Path:
            d = self.root / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "class").write_text("0x030000\n", encoding="ascii")
            (d / "vendor").write_text(vendor + "\n", encoding="ascii")
            (d / "device").write_text(device + "\n", encoding="ascii")
            if with_render:
                drm = d / "drm" / "renderD128"
                drm.mkdir(parents=True, exist_ok=True)
            return d

        nv = _mk_pci("pci_nv", "0x10de", "0x2bb1")
        uhd = _mk_pci("pci_uhd", "0x8086", "0xa780", with_render=True)
        arc = _mk_pci("pci_arc", "0x8086", "0xe20b", with_render=True)

        with (
            mock.patch.object(Path, "iterdir", return_value=[nv, uhd]),
            mock.patch.object(inst_mgr.os, "access", side_effect=lambda p, m: "renderD128" in str(p)),
            mock.patch.object(shutil, "which", return_value="nvidia-smi"),
            mock.patch.object(subprocess, "run", return_value=mock.Mock(stdout="12.0, 580.1\n")),
        ):
            self.assertEqual(self.manager._detect_gpu_adapters(), ["cuda"])
            self.assertEqual(
                self.manager._select_target_packs(
                    ["cuda12", "cuda13", "hip-rocm7", "sycl"],
                    "linux-x86_64",
                    packs=None,
                    preferred=None,
                    select_for_host=True,
                ),
                ["cuda13"],
            )

        with (
            mock.patch.object(Path, "iterdir", return_value=[uhd, arc]),
            mock.patch.object(inst_mgr.os, "access", side_effect=lambda p, m: "renderD128" in str(p)),
            mock.patch.object(self.manager, "_detect_cuda_pack", return_value=None),
        ):
            self.assertEqual(self.manager._detect_gpu_adapters(), ["sycl"])
            self.assertEqual(
                self.manager._select_target_packs(
                    ["cuda12", "cuda13", "hip-rocm7", "sycl"],
                    "linux-x86_64",
                    packs=None,
                    preferred=None,
                    select_for_host=True,
                ),
                ["sycl"],
            )


class BundleArchiveBudgetAccountingTests(unittest.TestCase):
    def test_default_bundle_budget_exceeds_per_archive_budget(self) -> None:
        self.assertEqual(inst_mgr.MAX_ARCHIVE_UNCOMPRESSED_BYTES, 2 * 1024 * 1024 * 1024)
        self.assertGreaterEqual(inst_mgr.MAX_BUNDLE_UNCOMPRESSED_BYTES, 8 * 1024 * 1024 * 1024)

    def test_n19_unselected_packs_do_not_charge_extraction_budget(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2537-n19-") as td:
            root = Path(td)
            # Make unselected cuda12 much larger than the selected extraction budget.
            fix = _build_multipack_bundle(
                root,
                core_payload_size=32 * 1024,
                cuda12_inner_size=600 * 1024,
                cuda13_inner_size=160 * 1024,
                sycl_inner_size=220 * 1024,
                store_uncompressed=True,
            )

            # Case 1: Multi-pack install (cuda13 + sycl) with unselected cuda12 (600 KiB).
            selected_outer = (
                fix["core_z"].stat().st_size
                + fix["cuda13_z"].stat().st_size
                + fix["sycl_z"].stat().st_size
            )
            selected_inner = (
                _zip_inner_bytes(fix["core_z"])
                + _zip_inner_bytes(fix["cuda13_z"])
                + _zip_inner_bytes(fix["sycl_z"])
            )
            exact_selected_budget = selected_outer + selected_inner
            # Confirm old behavior (charging unselected cuda12) would have exceeded this budget.
            self.assertGreater(exact_selected_budget + fix["cuda12_z"].stat().st_size, exact_selected_budget)

            created_budgets: List[inst_mgr._ArchiveBudget] = []
            real_budget_cls = inst_mgr._ArchiveBudget

            def _tight_budget(*args: Any, **kwargs: Any) -> inst_mgr._ArchiveBudget:
                b = real_budget_cls(max_bytes=exact_selected_budget)
                created_budgets.append(b)
                return b

            opened_artifacts: List[str] = []
            real_zf_open = zipfile.ZipFile.open

            def _spy_open(self_zf: zipfile.ZipFile, name: Any, mode: str = "r", *a: Any, **kw: Any) -> Any:
                fname = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
                if fname.startswith("artifacts/"):
                    opened_artifacts.append(fname)
                return real_zf_open(self_zf, name, mode, *a, **kw)

            mgr = inst_mgr.InstallManager(root / "inst_multi", public_key=fix["pub"], production=False)
            with (
                mock.patch.object(inst_mgr, "_ArchiveBudget", side_effect=_tight_budget),
                mock.patch.object(zipfile.ZipFile, "open", _spy_open),
            ):
                bres = mgr.install_from_bundle(
                    fix["bundle"],
                    public_key=fix["pub"],
                    packs=["cuda13", "sycl"],
                    probe_binary=False,
                )

            self.assertEqual(sorted(p.item_id for p in bres.packs), ["cuda13", "sycl"])
            self.assertEqual(len(created_budgets), 1)
            self.assertEqual(created_budgets[0].used_bytes, exact_selected_budget)
            # All 4 archived items (core + cuda12 + cuda13 + sycl) read exactly once (N19 intact).
            self.assertEqual(len(opened_artifacts), 4, opened_artifacts)
            self.assertEqual(len(set(opened_artifacts)), 4, opened_artifacts)

            # Case 2: Arc-only install (packs=["sycl"]) with BOTH cuda12 and cuda13 unselected.
            sycl_only_budget = (
                fix["core_z"].stat().st_size
                + fix["sycl_z"].stat().st_size
                + _zip_inner_bytes(fix["core_z"])
                + _zip_inner_bytes(fix["sycl_z"])
            )
            created_budgets_sycl: List[inst_mgr._ArchiveBudget] = []

            def _tight_sycl_budget(*args: Any, **kwargs: Any) -> inst_mgr._ArchiveBudget:
                b = real_budget_cls(max_bytes=sycl_only_budget)
                created_budgets_sycl.append(b)
                return b

            mgr_arc = inst_mgr.InstallManager(root / "inst_arc", public_key=fix["pub"], production=False)
            with mock.patch.object(inst_mgr, "_ArchiveBudget", side_effect=_tight_sycl_budget):
                bres_arc = mgr_arc.install_from_bundle(
                    fix["bundle"],
                    public_key=fix["pub"],
                    packs=["sycl"],
                    probe_binary=False,
                )
            self.assertEqual([p.item_id for p in bres_arc.packs], ["sycl"])
            self.assertEqual(len(created_budgets_sycl), 1)
            self.assertEqual(created_budgets_sycl[0].used_bytes, sycl_only_budget)

    def test_n19_damaged_unselected_pack_still_rejected_before_staging(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2537-n19-dmg-") as td:
            root = Path(td)
            fix = _build_multipack_bundle(root, store_uncompressed=True)
            damaged_bundle = root / "damaged-bundle.zip"
            with zipfile.ZipFile(fix["bundle"], "r") as zin, zipfile.ZipFile(damaged_bundle, "w") as zout:
                for info in zin.infolist():
                    raw = zin.read(info.filename)
                    if "cuda12" in info.filename and info.filename.startswith("artifacts/"):
                        raw = bytes([raw[0] ^ 0xFF]) + raw[1:]
                    zout.writestr(info, raw)

            data_dir = root / "inst_dmg"
            mgr = inst_mgr.InstallManager(data_dir, public_key=fix["pub"], production=False)
            with self.assertRaisesRegex(inst_mgr.BundleError, "SHA-256 mismatch"):
                mgr.install_from_bundle(
                    damaged_bundle,
                    public_key=fix["pub"],
                    packs=["cuda13"],
                    probe_binary=False,
                )
            self.assertFalse((data_dir / "active_release.json").exists())

    def test_multipack_bundle_exceeds_single_archive_cap_but_enforces_per_archive_and_bundle_caps(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-2537-caps-") as td:
            root = Path(td)
            # Compressible payloads: outer zips are tiny, inner extracted files are larger.
            fix = _build_multipack_bundle(
                root,
                core_payload_size=64 * 1024,
                cuda12_inner_size=200 * 1024,
                cuda13_inner_size=220 * 1024,
                sycl_inner_size=260 * 1024,
                store_uncompressed=False,
            )
            # Total inner extracted for core + cuda13 + sycl = 544 KiB,
            # which EXCEEDS a 320 KiB per-archive cap while every single archive is <= 260 KiB.
            per_archive_cap = 320 * 1024
            bundle_cap = 4 * per_archive_cap  # 1280 KiB (same 4x scaling as 2 GiB -> 8 GiB)

            # (a) Both verify_bundle and multi-pack install_from_bundle succeed when
            #     each archive <= per_archive_cap and aggregate <= bundle_cap.
            mgr_ok = inst_mgr.InstallManager(root / "inst_ok", public_key=fix["pub"], production=False)
            with (
                mock.patch.object(inst_mgr, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", per_archive_cap),
                mock.patch.object(inst_mgr, "MAX_BUNDLE_UNCOMPRESSED_BYTES", bundle_cap),
            ):
                ver = mgr_ok.verify_bundle(fix["bundle"], public_key=fix["pub"])
                self.assertTrue(ver["ok"])
                bres = mgr_ok.install_from_bundle(
                    fix["bundle"],
                    public_key=fix["pub"],
                    packs=["cuda13", "sycl"],
                    probe_binary=False,
                )
            self.assertEqual(sorted(p.item_id for p in bres.packs), ["cuda13", "sycl"])

            # (b) Per-archive zip-bomb protection: a single archive exceeding
            #     MAX_ARCHIVE_UNCOMPRESSED_BYTES (200 KiB < sycl 260 KiB) MUST abort
            #     even when MAX_BUNDLE_UNCOMPRESSED_BYTES is much larger!
            data_bomb = root / "inst_per_archive_bomb"
            mgr_bomb = inst_mgr.InstallManager(data_bomb, public_key=fix["pub"], production=False)
            with (
                mock.patch.object(inst_mgr, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", 200 * 1024),
                mock.patch.object(inst_mgr, "MAX_BUNDLE_UNCOMPRESSED_BYTES", 4 * 1024 * 1024),
            ):
                with self.assertRaises(inst_mgr.InstallError):
                    mgr_bomb.install_from_bundle(
                        fix["bundle"],
                        public_key=fix["pub"],
                        packs=["cuda13", "sycl"],
                        probe_binary=False,
                    )
            self.assertFalse((data_bomb / "active_release.json").exists())

            # (c) Aggregate bundle extraction cap: exceeding MAX_BUNDLE_UNCOMPRESSED_BYTES
            #     across multiple archives MUST abort cleanly with no active release promoted.
            data_agg = root / "inst_bundle_cap"
            mgr_agg = inst_mgr.InstallManager(data_agg, public_key=fix["pub"], production=False)
            with (
                mock.patch.object(inst_mgr, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", 320 * 1024),
                mock.patch.object(inst_mgr, "MAX_BUNDLE_UNCOMPRESSED_BYTES", 400 * 1024),
            ):
                with self.assertRaises(inst_mgr.InstallError):
                    mgr_agg.install_from_bundle(
                        fix["bundle"],
                        public_key=fix["pub"],
                        packs=["cuda13", "sycl"],
                        probe_binary=False,
                    )
            self.assertFalse((data_agg / "active_release.json").exists())

            # (d) Unselected N19 member exceeding MAX_ARCHIVE_UNCOMPRESSED_BYTES
            #     still aborts verification cleanly.
            fix_big_unsel = _build_multipack_bundle(
                root / "unsel_cap",
                core_payload_size=16 * 1024,
                cuda12_inner_size=300 * 1024,
                cuda13_inner_size=32 * 1024,
                sycl_inner_size=32 * 1024,
                store_uncompressed=True,
            )
            data_unsel = root / "inst_unsel_cap"
            mgr_unsel = inst_mgr.InstallManager(data_unsel, public_key=fix_big_unsel["pub"], production=False)
            with (
                mock.patch.object(inst_mgr, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", 200 * 1024),
                mock.patch.object(inst_mgr, "MAX_BUNDLE_UNCOMPRESSED_BYTES", 2 * 1024 * 1024),
            ):
                with self.assertRaisesRegex(inst_mgr.BundleError, "verification budget"):
                    mgr_unsel.install_from_bundle(
                        fix_big_unsel["bundle"],
                        public_key=fix_big_unsel["pub"],
                        packs=["cuda13"],
                        probe_binary=False,
                    )
            self.assertFalse((data_unsel / "active_release.json").exists())


if __name__ == "__main__":
    unittest.main()
