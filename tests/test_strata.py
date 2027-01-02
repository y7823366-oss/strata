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

import strata_agent as agent_mod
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

    def test_single_file_gguf_tensor_ranges_and_ple_exclusion(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "SingleFileMoE.gguf")
            def _str(s: str) -> bytes:
                b = s.encode("utf-8")
                return struct.pack("<Q", len(b)) + b

            kv_pairs = [
                ("general.architecture", 8, "qwen4exp"),
                ("general.name", 8, "Single File MoE"),
                ("qwen4exp.expert_count", 4, 256),
            ]
            # (name, rel_off, size_bytes) — contiguous non-overlapping payload
            tensor_specs = [
                ("token_embd.weight", 0, 1024),
                ("blk.0.ffn_gate_exps.weight", 1024, 4096),
                ("blk.1.attn_q.weight", 5120, 2048),
                ("per_layer_token_embd.weight", 7168, 8192),
            ]
            with open(p, "wb") as f:
                f.write(b"GGUF")
                f.write(struct.pack("<IQQ", 3, len(tensor_specs), len(kv_pairs)))
                for k, vt, v in kv_pairs:
                    f.write(_str(k))
                    f.write(struct.pack("<I", vt))
                    if vt == 4:
                        f.write(struct.pack("<I", int(v)))
                    else:
                        f.write(_str(str(v)))
                for tname, rel_off, _sz in tensor_specs:
                    f.write(_str(tname))
                    f.write(struct.pack("<IQIQ", 1, 64, 0, rel_off))
                header_end = f.tell()
                data_start = ((header_end + 31) // 32) * 32
                f.write(b"\x00" * (data_start - header_end))
                f.write(b"\x01" * (1024 + 4096 + 2048 + 8192))

            m = core.inspect_gguf_header(p)
            self.assertTrue(m["has_ple"])
            self.assertFalse(m["has_mtp"])
            self.assertAlmostEqual(m["ple_gb"] * (1024**3), 8192, delta=1)
            self.assertAlmostEqual(m["dense_gb"] * (1024**3), data_start + 1024 + 2048, delta=1)
            self.assertAlmostEqual(m["active_shard_gb"] * (1024**3), data_start + 1024 + 4096 + 2048, delta=1)
            ranges = m["prewarm_ranges"]
            # Dense ranges (header+token_embd, blk.1.attn_q) must come before routed expert range, and PLE must be excluded
            ple_start = data_start + 7168
            for _sp, s, ln in ranges:
                self.assertLessEqual(s + ln, ple_start)
            total_warm = sum(ln for _sp, _s, ln in ranges)
            self.assertEqual(total_warm, data_start + 1024 + 4096 + 2048)
            # First range starts at 0 (header + token_embd), last range is the routed expert tensor
            self.assertEqual(ranges[0][1], 0)
            self.assertEqual(ranges[-1][1], data_start + 1024)
            self.assertEqual(ranges[-1][2], 4096)

    def test_lfm2moe_shortconv_detection(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "LFM25-24B-A2B.gguf")
            _write_synthetic_gguf_v3(
                p,
                [
                    ("general.architecture", 8, "lfm2moe"),
                    ("general.name", 8, "LFM2.5-24B-A2B"),
                    ("lfm2moe.expert_count", 4, 64),
                    ("lfm2moe.shortconv.l_cache", 4, 3),
                ],
                ["token_embd.weight", "blk.0.shortconv.conv.weight", "blk.2.ffn_gate_exps.weight"],
            )
            m = core.inspect_gguf_header(p)
            self.assertEqual(m["arch"], "lfm2moe")
            self.assertEqual(m["experts"], 64)
            self.assertTrue(m["has_ssm"])
            self.assertFalse(m["has_ple"])
            self.assertFalse(m["has_mtp"])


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

    def test_multi_alias_and_non_mtp_guard(self):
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
            )
            mi = {"path": "m.gguf", "name": "m.gguf", "has_ple": True, "has_mtp": False, "total_gb": 20.4, "active_shard_gb": 16.2, "experts": 256}
            eng = self._make_engine(td, hw, mi)
            eng.alias_cfg = "pack-of-pups-heretic, qwen4-35b-uncensored"
            self.assertEqual(eng.server_aliases, "pack-of-pups-heretic,qwen4-35b-uncensored")
            self.assertEqual(eng.active_alias, "pack-of-pups-heretic")
            eng.spec_idx = core.SPEC_OPTIONS.index("draft-mtp")
            flags = eng.build_flags()
            self.assertNotIn("--spec-type", flags)

    def test_basalt_runner_selection_and_llama_repack_load_mode(self):
        with tempfile.TemporaryDirectory() as td:
            fake_basalt = os.path.join(td, "strata-basalt.exe")
            with open(fake_basalt, "wb") as f:
                f.write(b"MZ")

            hw = core.HardwareProfile(
                os_name="Windows",
                cpu_name="Test 4C/8T AVX-512",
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
            )
            lfm_mi = {
                "path": "lfm.gguf",
                "name": "lfm.gguf",
                "arch": "lfm2moe",
                "has_ple": False,
                "has_mtp": False,
                "total_gb": 8.88,
                "active_shard_gb": 8.88,
                "experts": 64,
            }
            eng = self._make_engine(td, hw, lfm_mi)
            eng.basalt_exe = fake_basalt

            # 1. auto_basalt selects basalt_cpu on AVX-512 CPU for lfm2moe fitting in RAM
            self.assertEqual(eng.resolve_active_runner(), "basalt_cpu")
            bflags = eng.preview_flags()
            self.assertEqual(bflags[bflags.index("-t") + 1], "6")
            self.assertEqual(bflags[bflags.index("--spec-draft") + 1], "1")

            # 2. Switching backend to llama_cpp falls back to llama-server AND enables `-lm none` CPU_REPACK when RAM headroom allows!
            eng.hw.ram_total_gb = 32.0
            eng.set_setting("backend", 2)  # llama_cpp
            self.assertEqual(eng.resolve_active_runner(), "llama_cpp")
            lflags = eng.build_flags()
            self.assertEqual(lflags[lflags.index("-lm") + 1], "none")

            # 3. Non-lfm2moe architecture automatically falls back to llama_cpp even in auto_basalt
            eng.set_setting("backend", 0)  # auto_basalt
            eng.model_info = {**lfm_mi, "arch": "qwen3moe"}
            self.assertEqual(eng.resolve_active_runner(), "llama_cpp")

    def test_dory2_k2_inspection_and_repack_flags(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "Dory2-4B.gguf")
            _write_synthetic_gguf_v3(
                p,
                [
                    ("general.architecture", 8, "dory2"),
                    ("general.name", 8, "Dory2 4B"),
                    ("dory2.block_count", 4, 52),
                    ("dory2.num_loops", 4, 4),
                    ("dory2.ssm.conv_kernel", 4, 4),
                ],
                ["token_embd.weight", "blk.0.ssm_in.weight"],
            )
            m = core.inspect_gguf_header(p)
            self.assertEqual(m["arch"], "dory2")
            self.assertEqual(m["dory2_loops"], 4)
            self.assertTrue(m["has_ssm"])
            self.assertFalse(m["has_ple"])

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
            )
            mi = {**m, "path": p, "name": "Dory2-4B.gguf", "total_gb": 2.51, "active_shard_gb": 2.51}
            eng = self._make_engine(td, hw, mi)
            flags = eng.build_flags()
            self.assertEqual(flags[flags.index("-lm") + 1], "none")
            self.assertIn("--override-kv", flags)
            self.assertEqual(flags[flags.index("--override-kv") + 1], "dory2.num_loops=int:2")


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
            "strata_agent.py",
            "strata-agent.py",
            "strata-ui.py",
            os.path.join("strata-x", "strata-x.py"),
            os.path.join("strata-x", "dashboard.html"),
            "start-ui.bat",
            "start-ui-x.bat",
            "start-server.bat",
            "start-agent.bat",
            "start-ui.sh",
            "start-ui-x.sh",
            "start-agent.sh",
            "build-basalt.bat",
            "build-basalt.sh",
            os.path.join("basalt_cpu", "gguf_loader.hpp"),
            os.path.join("basalt_cpu", "bpe_tokenizer.hpp"),
            os.path.join("basalt_cpu", "vnni_kernels.hpp"),
            os.path.join("basalt_cpu", "lfm2_model.hpp"),
            os.path.join("basalt_cpu", "basalt_server.cpp"),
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


class TestNightAgentAntiStuck(unittest.TestCase):
    def test_universal_4_layer_tool_parser(self):
        # 1. OpenAI tool_calls
        a1 = agent_mod.parse_agent_actions({
            "tool_calls": [{"id": "1", "function": {"name": "write_file", "arguments": '{"path":"a.py","content":"x=1\\n"}'}}]
        })
        self.assertEqual(a1, [("write_file", {"path": "a.py", "content": "x=1\n"})])

        # 2. LFM2 native <|tool_call_start|>[...]<|tool_call_end|>
        a2 = agent_mod.parse_agent_actions({
            "content": "<|tool_call_start|>[write_file(path='b.py', code='print(42)\\n')]<|tool_call_end|>"
        })
        self.assertEqual(a2, [("write_file", {"path": "b.py", "content": "print(42)\n"})])

        # 3. XML <action tool="patch_file" path="...">SEARCH/REPLACE</action>
        a3 = agent_mod.parse_agent_actions({
            "content": '<action tool="patch_file" path="a.py">\n<<<<<<< SEARCH\nx=1\n=======\nx=2\n>>>>>>> REPLACE\n</action>'
        })
        self.assertEqual(a3, [("patch_file", {"path": "a.py", "search": "x=1", "replace": "x=2"})])

        # 4. Fenced JSON
        a4 = agent_mod.parse_agent_actions({
            "content": '```json\n{"tool": "run_cmd", "cmd": "python -m unittest"}\n```'
        })
        self.assertEqual(a4, [("run_cmd", {"command": "python -m unittest"})])

    def test_fuzzy_patch_syntax_warning_and_path_sandbox(self):
        with tempfile.TemporaryDirectory() as td:
            res = agent_mod.tool_write_file(td, "mod.py", "def add(a, b):\n    return a + b\n")
            self.assertIn("Syntax OK", res)

            # Fuzzy patch with mismatched 2-space indentation vs 4-space file indentation
            pres = agent_mod.tool_patch_file(
                td, "mod.py", "def add(a, b):\n  return a + b", "def add(a, b):\n  return a + b + 1"
            )
            self.assertIn("fuzzy-indent", pres)
            self.assertIn("Syntax OK", pres)
            with open(os.path.join(td, "mod.py"), "r", encoding="utf-8") as f:
                self.assertIn("return a + b + 1", f.read())

            # Syntax warning on broken Python
            bad = agent_mod.tool_write_file(td, "bad.py", "def broken(:\n    pass\n")
            self.assertIn("SYNTAX WARNING", bad)

            # Path traversal rejected
            with self.assertRaises(ValueError):
                agent_mod.resolve_safe_path(td, "../outside.py")

    def test_kill_tree_command_timeout(self):
        with tempfile.TemporaryDirectory() as td:
            t0 = __import__("time").time()
            rc, out = agent_mod.tool_run_cmd(td, f'"{sys.executable}" -c "import time; time.sleep(30)"', timeout=2)
            elapsed = __import__("time").time() - t0
            self.assertEqual(rc, 124)
            self.assertIn("[TIMEOUT", out)
            self.assertLess(elapsed, 8.0)

    def test_loop_fingerprint_and_context_compactor(self):
        fp1 = agent_mod.fingerprint_action("read_file", {"path": "a.py", "start_line": 1})
        fp2 = agent_mod.fingerprint_action("read_file", {"start_line": 1, "path": "a.py"})
        self.assertEqual(fp1, fp2)

        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "tool", "content": "X" * 600},
            {"role": "assistant", "content": "step1"},
            {"role": "tool", "content": "Y" * 600},
            {"role": "assistant", "content": "step2"},
            {"role": "tool", "content": "Z" * 600},
            {"role": "assistant", "content": "step3"},
        ]
        comp = agent_mod.compact_messages(msgs, keep_recent=4)
        self.assertIn("[compacted earlier step]", comp[2]["content"])
        self.assertEqual(comp[-2]["content"], "Z" * 600)

    def test_reasoning_budget_flag_generation(self):
        with tempfile.TemporaryDirectory() as td:
            eng = core.EngineController(
                models_dir=os.path.join(td, "models"),
                config_path=os.path.join(td, "config.json"),
                api_key="test-key",
                alias="test-alias",
            )
            eng.reasoning_idx = core.REASONING_OPTIONS.index("off")
            f_off = eng.build_flags()
            self.assertEqual(f_off[f_off.index("--reasoning-budget") + 1], "0")

            eng.reasoning_idx = core.REASONING_OPTIONS.index("auto")
            eng.think_budget_idx = core.THINK_BUDGET_OPTIONS.index(192)
            f_auto = eng.build_flags()
            self.assertEqual(f_auto[f_auto.index("--reasoning-budget") + 1], "192")
            self.assertIn("--no-reasoning-preserve", f_auto)

    def test_desktop_goal_workspace_resolution_and_path_self_heal(self):
        with tempfile.TemporaryDirectory() as td:
            fake_desk = os.path.join(td, "Desktop")
            os.makedirs(fake_desk, exist_ok=True)
            resolved = agent_mod.resolve_requested_workspace(
                "./projects/night-app",
                "i want new folder in the desctop name demo_site and make 3 files html,javascript and css",
                base_root=td,
                desktop_dir=fake_desk,
            )
            self.assertEqual(resolved, os.path.abspath(os.path.join(fake_desk, "demo_site")))
            os.makedirs(resolved, exist_ok=True)
            # Self-heal external Unix/Windows Desktop path referencing the same folder name
            healed = agent_mod.resolve_safe_path(resolved, "/home/dev/Desktop/demo_site/index.html")
            self.assertEqual(healed, os.path.abspath(os.path.join(resolved, "index.html")))

    def test_empty_workspace_never_passes_verification(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, ".gitignore"), "w", encoding="utf-8") as f:
                f.write(".strata-agent/\n")
            with open(os.path.join(td, "MORNING_REPORT.md"), "w", encoding="utf-8") as f:
                f.write("# Report\n")
            ctrl = agent_mod.NightAgentController()
            ctrl.workspace = td
            ctrl.test_cmd = ""
            ctrl.tasks = [{"id": 1, "title": "Build files", "verify_cmd": ""}]
            ctrl.current_task_idx = 0
            ok, msg = ctrl._verify_task(ctrl.tasks[0], set())
            self.assertFalse(ok)
            self.assertIn("0 project files", msg)


if __name__ == "__main__":
    unittest.main()
