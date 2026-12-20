"""
Unit & portability tests for Strata / Strata-X.
Pure stdlib — runs cleanly on Windows, Linux, and macOS without GPUs or .gguf models.
"""

from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import strata_core as core


def _write_synthetic_gguf_v3(path: str, kv_pairs: list[tuple[str, int, object]], tensors: list[str]):
    """Write a minimal valid GGUF v3 file for header-parser testing."""
    def _str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kv_pairs)))
        for k, vt, v in kv_pairs:
            f.write(_str(k))
            f.write(struct.pack("<I", vt))
            if vt == 4:  # uint32
                f.write(struct.pack("<I", int(v)))
            elif vt == 8:  # string
                f.write(_str(str(v)))
            else:
                raise ValueError(f"Unsupported test vt: {vt}")
        for tname in tensors:
            f.write(_str(tname))
            # nd=1, dim=64, type=0 (F32), offset=0
            f.write(struct.pack("<IQIQ", 1, 64, 0, 0))


class TestCpuTopologyMasks(unittest.TestCase):
    def test_homogeneous_4c_8t(self):
        groups = [(0x3, 0), (0xC, 0), (0x30, 0), (0xC0, 0)]
        p_masks, dec_hex, batch_hex, p_cores, phys = core.build_core_affinity_masks(groups, 8)
        self.assertEqual(phys, 4)
        self.assertEqual(p_cores, 4)
        self.assertEqual(len(p_masks), 4)
        self.assertEqual(dec_hex, "0x55")
        self.assertEqual(batch_hex, "0xff")

    def test_hybrid_p_and_e_cores(self):
        # 2 P-cores (eff=1, 2T each: 0x3, 0xC) + 4 E-cores (eff=0, 1T each: 0x10..0x80)
        groups = [(0x3, 1), (0xC, 1), (0x10, 0), (0x20, 0), (0x40, 0), (0x80, 0)]
        p_masks, dec_hex, batch_hex, p_cores, phys = core.build_core_affinity_masks(groups, 8)
        self.assertEqual(phys, 6)
        self.assertEqual(p_cores, 2)
        self.assertEqual(len(p_masks), 2)
        self.assertEqual(dec_hex, "0x5")
        self.assertEqual(batch_hex, "0xf")

    def test_submask_prioritizes_physical_cores_first(self):
        groups = [(0x3, 0), (0xC, 0), (0x30, 0), (0xC0, 0)]
        # 4 threads -> 1 thread per physical core (bits 0,2,4,6 = 0x55)
        self.assertEqual(core.build_submask_hex(groups, 4, 8), "0x55")
        # 6 threads -> all 4 physical cores (0,2,4,6) + 2 SMT siblings (1,3) = 0x5f
        self.assertEqual(core.build_submask_hex(groups, 6, 8), "0x5f")

    def test_over_64_logical_cpus_skips_mask(self):
        groups = [(1 << i, 0) for i in range(64)]
        _, dec_hex, batch_hex, p_cores, phys = core.build_core_affinity_masks(groups, 128)
        self.assertEqual(p_cores, 64)
        self.assertEqual(phys, 64)
        self.assertEqual(dec_hex, "")
        self.assertEqual(batch_hex, "")


class TestGgufInspector(unittest.TestCase):
    def test_split_shard_ple_mtp_ssm_detection(self):
        with tempfile.TemporaryDirectory() as td:
            s1 = os.path.join(td, "TestMoE-00001-of-00002.gguf")
            s2 = os.path.join(td, "TestMoE-00002-of-00002.gguf")
            _write_synthetic_gguf_v3(
                s1,
                [
                    ("general.architecture", 8, "qwen4exp"),
                    ("general.name", 8, "TestMoE 35B"),
                    ("qwen4exp.expert_count", 4, 256),
                    ("qwen4exp.block_count", 4, 41),
                    ("qwen4exp.ssm.conv_kernel", 4, 4),
                ],
                ["token_embd.weight", "blk.0.ffn_gate_exps.weight", "blk.40.nextn.weight"],
            )
            _write_synthetic_gguf_v3(
                s2,
                [],
                ["per_layer_token_embd.weight"],
            )
            models = core.discover_models(td)
            self.assertEqual(len(models), 1)
            m = models[0]
            self.assertEqual(m["arch"], "qwen4exp")
            self.assertEqual(m["experts"], 256)
            self.assertTrue(m["has_ple"])
            self.assertTrue(m["has_mtp"])
            self.assertTrue(m["has_ssm"])
            self.assertEqual(m["shards"], 2)
            self.assertEqual(len(m["active_shards"]), 1)
            self.assertEqual(m["active_shards"][0], os.path.abspath(s1))
            self.assertEqual(core.derive_model_alias(m), "testmoe-35b")


class TestAutoModeAndFlags(unittest.TestCase):
    def _make_engine(self, tmpdir: str, hw: core.HardwareProfile, model_info: dict | None = None):
        eng = core.EngineController(
            models_dir=os.path.join(tmpdir, "models"),
            config_path=os.path.join(tmpdir, "config.json"),
            api_key="test-key",
            alias="test-alias",
        )
        eng.hw = hw
        eng.thread_options = core.build_thread_options(hw)
        eng.thread_idx = eng.thread_options.index(hw.decode_threads)
        if model_info is not None:
            eng.model_info = model_info
        return eng

    def test_uma_igpu_bypassed_on_auto_max(self):
        with tempfile.TemporaryDirectory() as td:
            hw = core.HardwareProfile(
                os_name="Windows",
                cpu_name="Test 4C/8T",
                logical_cpus=8,
                physical_cores=4,
                p_cores=4,
                core_groups=[(0x3, 0), (0xC, 0), (0x30, 0), (0xC0, 0)],
                decode_threads=4,
                batch_threads=6,
                decode_mask_hex="0x55",
                batch_mask_hex="0xff",
                simd_badge="AVX-512",
                ram_total_gb=15.7,
                gpus=[core.GpuDevice(id="Vulkan0", name="Intel(R) Iris(R) Xe Graphics", total_mib=8039, free_mib=7381, is_uma=True, backend="Vulkan")],
            )
            mi = {"path": "m.gguf", "name": "m.gguf", "has_ple": True, "total_gb": 21.5, "active_shard_gb": 10.8, "experts": 256}
            eng = self._make_engine(td, hw, mi)
            self.assertEqual(eng.resolve_effective_mode(), "cpu_turbo")
            flags = eng.build_flags()
            self.assertIn("--device", flags)
            self.assertEqual(flags[flags.index("--device") + 1], "none")
            self.assertIn("--no-op-offload", flags)
            self.assertEqual(flags[flags.index("-C") + 1], "0x55")
            self.assertEqual(flags[flags.index("-Cb") + 1], "0xff")
            self.assertEqual(flags[flags.index("-lzm") + 1], "on")
            self.assertEqual(flags[flags.index("--ctx-checkpoints") + 1], "4")
            self.assertEqual(flags[flags.index("--cache-reuse") + 1], "256")
            self.assertEqual(flags[flags.index("--poll") + 1], "100")

    def test_discrete_gpu_full_and_hybrid_moe(self):
        with tempfile.TemporaryDirectory() as td:
            hw = core.HardwareProfile(
                os_name="Linux",
                cpu_name="Test 8C/16T",
                logical_cpus=16,
                physical_cores=8,
                p_cores=8,
                core_groups=[(0x3 << (2 * i), 0) for i in range(8)],
                decode_threads=8,
                batch_threads=12,
                decode_mask_hex="0x5555",
                batch_mask_hex="0xffff",
                simd_badge="AVX-512",
                ram_total_gb=64.0,
                gpus=[core.GpuDevice(id="CUDA0", name="NVIDIA RTX 4090", total_mib=24576, free_mib=23000, is_uma=False, backend="CUDA")],
            )
            # Fits fully in VRAM -> dense_fit
            small_m = {"path": "s.gguf", "name": "s.gguf", "has_ple": False, "total_gb": 8.0, "active_shard_gb": 8.0, "experts": 0}
            eng = self._make_engine(td, hw, small_m)
            self.assertEqual(eng.resolve_effective_mode(), "dense_fit")
            flags = eng.build_flags()
            self.assertEqual(flags[flags.index("--device") + 1], "CUDA0")
            self.assertIn("-fit", flags)

            # Large MoE exceeds 24GB VRAM -> moe_4tier
            big_moe = {"path": "b.gguf", "name": "b.gguf", "has_ple": True, "total_gb": 48.0, "active_shard_gb": 36.0, "experts": 256}
            eng.model_info = big_moe
            self.assertEqual(eng.resolve_effective_mode(), "moe_4tier")
            flags = eng.build_flags()
            self.assertIn("--cpu-moe", flags)
            self.assertEqual(flags[flags.index("--device") + 1], "CUDA0")


class TestRepoPrivacyAndPortability(unittest.TestCase):
    def test_no_hardcoded_user_paths_or_secrets(self):
        import re

        patterns = [
            re.compile(r"(?i)[a-z]:[\\/]+users[\\/]+[a-z0-9._-]+"),
            re.compile(r"(?i)\b[d-z]:[\\/]+llm\b"),
            re.compile(r"(?i)my-local-" + r"secret-key"),
        ]
        files_to_scan = [
            "strata_core.py",
            "strata-ui.py",
            os.path.join("strata-x", "strata-x.py"),
            os.path.join("strata-x", "dashboard.html"),
            "start-ui.bat",
            "start-ui-x.bat",
            "start-server.bat",
            "start-ui.sh",
            "start-ui-x.sh",
            "config.example.json",
            "README.md",
        ]
        for rel in files_to_scan:
            full = os.path.join(PROJECT_ROOT, rel)
            if not os.path.isfile(full):
                continue
            with open(full, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            for pat in patterns:
                m = pat.search(text)
                self.assertIsNone(m, f"Found hardcoded path/secret {m.group(0)!r} in {rel}" if m else "")


if __name__ == "__main__":
    unittest.main()
