"""
strata-ui.py — Universal Multi-Tab Terminal UI & Headless Server Launcher
for Strata (powered by strata_core).

Works on Windows, Linux, and macOS. Automatically profiles CPU P/E-core
topology, SIMD ISA, RAM budget, and discrete vs UMA GPUs for max performance.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
import webbrowser

# Ensure project root is importable even when invoked from another cwd
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import strata_core as core

DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.json")
DEFAULT_BENCH_PATH = os.path.join(PROJECT_ROOT, "bench-history.json")
DEFAULT_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

TAB_NAMES = ("Overview", "Controls", "Bench & Tune", "Logs")
SPARK_CHARS = "▁▂▃▄▅▆▇█"

_DIGITS = {
    "0": (" ███ ", "█   █", "█   █", "█   █", " ███ "),
    "1": ("  █  ", " ██  ", "  █  ", "  █  ", " ███ "),
    "2": (" ███ ", "█   █", "   █ ", "  █  ", "█████"),
    "3": ("████ ", "    █", " ███ ", "    █", "████ "),
    "4": ("█   █", "█   █", "█████", "    █", "    █"),
    "5": ("█████", "█    ", "████ ", "    █", "████ "),
    "6": (" ███ ", "█    ", "████ ", "█   █", " ███ "),
    "7": ("█████", "    █", "   █ ", "  █  ", " █   "),
    "8": (" ███ ", "█   █", " ███ ", "█   █", " ███ "),
    "9": (" ███ ", "█   █", " ████", "    █", " ███ "),
    ".": ("  ", "  ", "  ", "██", "██"),
    "-": ("     ", "     ", "█████", "     ", "     "),
}


# ---------------------------------------------------------------------------
# Cross-Platform Non-Blocking Key Reader
# ---------------------------------------------------------------------------
class KeyReader:
    """Non-blocking key reader mapping arrows & F1-F3 across Windows, Linux, and macOS."""

    def __init__(self):
        self._posix_fd = None
        self._old_settings = None

    def __enter__(self):
        if not core.IS_WINDOWS:
            try:
                import termios
                import tty

                self._posix_fd = sys.stdin.fileno()
                self._old_settings = termios.tcgetattr(self._posix_fd)
                tty.setcbreak(self._posix_fd)
            except Exception:
                self._posix_fd = None
        return self

    def __exit__(self, *exc):
        if not core.IS_WINDOWS and self._posix_fd is not None and self._old_settings is not None:
            try:
                import termios

                termios.tcsetattr(self._posix_fd, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass

    def read_key(self) -> str | None:
        if core.IS_WINDOWS:
            import msvcrt

            if not msvcrt.kbhit():
                return None
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                code = msvcrt.getwch()
                return {
                    ";": "F1",
                    "<": "F2",
                    "=": "F3",
                    "H": "UP",
                    "P": "DOWN",
                    "K": "LEFT",
                    "M": "RIGHT",
                }.get(code)
            return ch
        else:
            import select

            if self._posix_fd is None:
                return None
            r, _, _ = select.select([self._posix_fd], [], [], 0)
            if not r:
                return None
            ch = os.read(self._posix_fd, 1).decode("utf-8", "replace")
            if ch == "\x1b":
                # Read escape sequence if present
                buf = ""
                while select.select([self._posix_fd], [], [], 0.01)[0]:
                    buf += os.read(self._posix_fd, 1).decode("utf-8", "replace")
                    if len(buf) >= 6:
                        break
                seq_map = {
                    "[A": "UP",
                    "[B": "DOWN",
                    "[D": "LEFT",
                    "[C": "RIGHT",
                    "OP": "F1",
                    "OQ": "F2",
                    "OR": "F3",
                    "[11~": "F1",
                    "[12~": "F2",
                    "[13~": "F3",
                }
                return seq_map.get(buf)
            return ch


# ---------------------------------------------------------------------------
# Headless Mode (used by start-server.bat, scripts, Docker, SSH)
# ---------------------------------------------------------------------------
def run_headless(eng: core.EngineController, autotune: bool = False):
    runner_bin = eng.basalt_exe if eng.resolve_active_runner() == "basalt_cpu" else eng.llama_exe
    print(f"[STRATA] CPU      : {eng.hw.cpu_name} ({eng.hw.summary_badge()})")
    print(f"[STRATA] RAM      : {eng.hw.ram_total_gb:.1f} GB")
    print(f"[STRATA] Runner   : {eng.resolve_active_runner()} ({runner_bin or 'NOT FOUND (' + core.llama_install_hint() + ')'})")
    print(f"[STRATA] Model    : {eng.model_info['name'] if eng.model_info else 'None found in ' + eng.models_dir}")
    print(f"[STRATA] API URL  : {eng.engine_base_url}/v1")
    print(f"[STRATA] Model ID : {eng.active_alias}")
    print(f"[STRATA] API Key  : {eng.api_key}")
    print(flush=True)

    stop_evt = threading.Event()
    last_printed = 0

    def _stream_logs():
        nonlocal last_printed
        prev_len = 0
        while not stop_evt.is_set():
            snap = list(eng.logs)
            if len(snap) < prev_len:
                prev_len = 0
            for line in snap[prev_len:]:
                print(line, flush=True)
            prev_len = len(snap)
            eng.poll_once()
            time.sleep(0.75)

    if autotune and eng.model_info:
        eng.autotune_async()
    else:
        eng.start(save=False)

    poller = threading.Thread(target=_stream_logs, daemon=True)
    poller.start()
    try:
        while not stop_evt.is_set():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[STRATA] Shutting down...", flush=True)
    finally:
        stop_evt.set()
        eng.shutdown_all()


# ---------------------------------------------------------------------------
# Rich Multi-Tab TUI Dashboard
# ---------------------------------------------------------------------------
def run_tui(eng: core.EngineController, autotune: bool = False):
    try:
        from rich import box
        from rich.align import Align
        from rich.console import Console, Group
        from rich.layout import Layout
        from rich.live import Live
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
    except ImportError:
        print("[ERROR] The 'rich' package is required for the Terminal UI.")
        print("        Install it with:  python -m pip install rich")
        print("        Or run zero-dependency Web UI:  python strata-x/strata-x.py")
        sys.exit(1)

    console = Console()

    def make_bar(pct: float, width: int = 14, color_override: str | None = None) -> str:
        pct = max(0.0, min(100.0, pct))
        filled = int(round((pct / 100.0) * width))
        color = color_override or ("#34d399" if pct < 75 else ("#fbbf24" if pct < 90 else "#f28b82"))
        return f"[{color}]{'█' * filled}[/{color}][dim]{'░' * (width - filled)}[/dim]"

    def make_sparkline(values, width: int = 16, color: str = "cyan") -> str:
        vals = list(values)[-width:]
        if not vals:
            return f"[dim]{'·' * width}[/dim]"
        peak = max(max(vals), 1.0)
        pad = " " * max(0, width - len(vals))
        chars = "".join(SPARK_CHARS[min(7, max(0, int((v / peak) * 7.999)))] for v in vals)
        return f"[{color}]{pad}{chars}[/{color}]"

    def big_rate_lines(value: float, suffix: str, color: str = "#34d399") -> list[Text]:
        label = f"{value:.1f}" if value > 0 else "--"
        rows = []
        for r in range(5):
            line = " ".join(_DIGITS.get(ch, ("     ",) * 5)[r] for ch in label)
            t = Text(line, style=f"bold {color}", no_wrap=True)
            if r == 4:
                t.append(f"  {suffix}", style="dim")
            rows.append(t)
        return rows

    def choose_model_interactive() -> dict | None:
        models = eng.models(force=True)
        if not models:
            return None
        if len(models) == 1:
            return models[0]
        console.print(f"\n[bold cyan]Available Models in {eng.models_dir}:[/bold cyan]")
        for idx, m in enumerate(models, 1):
            tags = f"{m['arch']}"
            if m.get("experts"):
                tags += f" · {m['experts']} experts"
            if m.get("has_ple"):
                tags += f" · PLE {m['ple_gb']:.1f}G" if m.get("ple_gb", 0) > 0 else " · PLE"
            if m.get("has_mtp"):
                tags += " · MTP"
            if m.get("shards", 1) > 1:
                tags += f" · {m['shards']} shards"
            console.print(f"  [bold]{idx}.[/bold] {m['name']} [dim]({m['total_gb']:.2f} GB | {tags})[/dim]")
        try:
            choice = input(f"\nSelect model [1-{len(models)}] (default 1): ").strip()
            i = int(choice) - 1 if choice else 0
            if 0 <= i < len(models):
                return models[i]
        except Exception:
            pass
        return models[0]

    CONTROL_ITEMS = [
        ("Runner Backend", "backend"),
        ("Compute Mode", "mode"),
        ("Perf Profile", "perf"),
        ("Context Size (-c)", "ctx"),
        ("Decode Threads (-t)", "threads"),
        ("Physical Core Pinning", "cpu_strict"),
        ("Auto Pre-Warm", "auto_prewarm"),
        ("KV Cache Quant", "kv"),
        ("FlashAttention", "flash_attn"),
        ("Speculative Draft", "spec"),
        ("Thinking / Reason", "reasoning"),
        ("Think Budget", "think_budget"),
        ("Disk KV Cache", "disk_cache"),
        ("Parallel Slots (-np)", "slots"),
        ("GPU Layers (-ngl)", "ngl"),
        ("MoE GPU Cache", "moe_cache"),
    ]

    def control_value_str(key: str) -> str:
        if key == "backend":
            b_lbl = core.BACKENDS[eng.backend_idx]["label"]
            act = eng.resolve_active_runner()
            col = "#34d399" if act == "basalt_cpu" else "cyan"
            return f"[bold {col}]{b_lbl}[/bold {col}] [dim]-> {act}[/dim]"
        if key == "mode":
            m_lbl = core.MODES[eng.mode_idx]["label"]
            if core.MODES[eng.mode_idx]["id"] == "auto_max":
                return f"[bold #34d399]{m_lbl}[/bold #34d399] [dim]-> {eng.resolve_effective_mode()}[/dim]"
            return f"[bold]{m_lbl}[/bold]"
        if key == "perf":
            lbl = core.PERF_PROFILES[eng.perf_idx]["label"]
            col = "#34d399" if eng.perf_idx == 0 else ("cyan" if eng.perf_idx == 1 else "yellow")
            return f"[bold {col}]{lbl}[/bold {col}]"
        if key == "ctx":
            return f"{core.CTX_OPTIONS[eng.ctx_idx]:,} tokens"
        if key == "threads":
            eff_t = eng.effective_threads()
            eff_tb = eng.effective_batch_threads()
            pin = f" · {eng.hw.decode_mask_hex}" if (eng.cpu_strict and eff_t == eng.hw.decode_threads and eng.hw.decode_mask_hex) else ""
            return f"{eff_t} decode / {eff_tb} batch (of {eng.hw.logical_cpus}T{pin})"
        if key == "cpu_strict":
            return "[#34d399]ON (P-Core First)[/#34d399]" if eng.cpu_strict else "[yellow]OFF (OS Flex)[/yellow]"
        if key == "auto_prewarm":
            return "[#34d399]ON (Yields to Chat)[/#34d399]" if eng.auto_prewarm else "[dim]OFF[/dim]"
        if key == "kv":
            return f"[cyan]{core.KV_OPTIONS[eng.kv_idx]}[/cyan]"
        if key == "flash_attn":
            return "[#34d399]ON[/#34d399]" if eng.flash_attn else "[red]OFF[/red]"
        if key == "spec":
            s = core.SPEC_OPTIONS[eng.spec_idx]
            return f"[cyan]{s} (max=1)[/cyan]" if s == "draft-mtp" else s
        if key == "reasoning":
            return core.REASONING_OPTIONS[eng.reasoning_idx].upper()
        if key == "think_budget":
            tb = core.THINK_BUDGET_OPTIONS[eng.think_budget_idx]
            return "Unlimited" if tb < 0 else ("0 (Instant)" if tb == 0 else f"{tb} tok")
        if key == "disk_cache":
            return "[#34d399]ON (NVMe KV)[/#34d399]" if eng.disk_cache else "[dim]OFF[/dim]"
        if key == "slots":
            return f"{core.SLOTS_OPTIONS[eng.slots_idx]} slot(s)"
        if key == "ngl":
            return str(core.NGL_OPTIONS[eng.ngl_idx])
        if key == "moe_cache":
            return f"{core.MOE_CACHE_OPTIONS[eng.moe_cache_idx]} MiB"
        return "—"

    def adjust_control(key: str, delta: int = 1):
        with eng.lock:
            if key == "backend":
                eng.backend_idx = (eng.backend_idx + delta) % len(core.BACKENDS)
            elif key == "mode":
                eng.mode_idx = (eng.mode_idx + delta) % len(core.MODES)
            elif key == "perf":
                eng.perf_idx = (eng.perf_idx + delta) % len(core.PERF_PROFILES)
            elif key == "ctx":
                eng.ctx_idx = (eng.ctx_idx + delta) % len(core.CTX_OPTIONS)
            elif key == "threads":
                eng.thread_idx = (eng.thread_idx + delta) % len(eng.thread_options)
            elif key == "cpu_strict":
                eng.cpu_strict = not eng.cpu_strict
            elif key == "auto_prewarm":
                eng.auto_prewarm = not eng.auto_prewarm
            elif key == "kv":
                eng.kv_idx = (eng.kv_idx + delta) % len(core.KV_OPTIONS)
            elif key == "flash_attn":
                eng.flash_attn = not eng.flash_attn
            elif key == "spec":
                eng.spec_idx = (eng.spec_idx + delta) % len(core.SPEC_OPTIONS)
            elif key == "reasoning":
                eng.reasoning_idx = (eng.reasoning_idx + delta) % len(core.REASONING_OPTIONS)
            elif key == "think_budget":
                eng.think_budget_idx = (eng.think_budget_idx + delta) % len(core.THINK_BUDGET_OPTIONS)
            elif key == "disk_cache":
                eng.disk_cache = not eng.disk_cache
            elif key == "slots":
                eng.slots_idx = (eng.slots_idx + delta) % len(core.SLOTS_OPTIONS)
            elif key == "ngl":
                eng.ngl_idx = (eng.ngl_idx + delta) % len(core.NGL_OPTIONS)
            elif key == "moe_cache":
                eng.moe_cache_idx = (eng.moe_cache_idx + delta) % len(core.MOE_CACHE_OPTIONS)
            eng.dirty = True

    def render_dashboard(state: dict) -> Layout:
        now = time.time()
        tel = eng.tel
        st = eng.status()
        base_url = eng.engine_base_url

        color_map = {
            "ready": "#34d399",
            "generating": "#34d399",
            "prefill": "yellow",
            "loading": "cyan",
            "tuning": "magenta",
            "standby": "yellow",
            "exited": "red",
        }
        bcol = color_map.get(st["code"], "yellow")
        status_text = f"[bold {bcol}]● {st['text']}[/bold {bcol}]"

        layout = Layout(name="root")
        layout.split(
            Layout(name="header", size=6),
            Layout(name="body", ratio=1),
            Layout(name="footer", size=4),
        )

        m = eng.model_info or {}
        model_label = m.get("name", "None (drop .gguf in models/)")
        arch_tag = f"{m.get('arch', '?')} · {m.get('experts', 0)} exp" if m.get("experts") else m.get("arch", "—")
        if m.get("has_ple"):
            arch_tag += f" · PLE {m['ple_gb']:.1f}G" if m.get("ple_gb", 0) > 0 else " · PLE"
        if m.get("has_mtp"):
            arch_tag += " · MTP"
        if m.get("has_ssm"):
            arch_tag += " · SSM"

        tab_line = Text()
        for i, name in enumerate(TAB_NAMES):
            if i:
                tab_line.append("   ")
            if i == state["view"]:
                tab_line.append(f"[{i+1} {name}]", style="bold #34d399")
            else:
                tab_line.append(f"{i+1} {name}", style="dim")
        if eng.dirty:
            tab_line.append("     ★ Unsaved — press [R] to Apply", style="bold yellow")

        ctx_max = core.CTX_OPTIONS[eng.ctx_idx]
        hdr = Table.grid(expand=True)
        hdr.add_column(ratio=1)
        hdr.add_column(ratio=1)
        hdr.add_row(
            f"[bold #34d399]STRATA ENGINE[/bold #34d399]  {status_text}  [dim]({arch_tag})[/dim]",
            Align.right(f"[bold]{model_label}[/bold]  |  Up {int(now - eng.start_time)}s"),
        )
        hdr.add_row(
            f"[bold]URL:[/bold] [cyan]{base_url}/v1[/cyan]   [bold]Model:[/bold] [cyan]{eng.active_alias}[/cyan]",
            Align.right(f"[bold]Key:[/bold] [yellow]{eng.api_key}[/yellow]  [dim]| {eng.hw.summary_badge()}[/dim]"),
        )
        hdr.add_row(
            tab_line,
            Align.right(
                f"[dim]{core.PERF_PROFILES[eng.perf_idx]['label']} · Ctx {ctx_max:,} · "
                f"{eng.effective_threads()}T/{eng.effective_batch_threads()}Tb[/dim]"
            ),
        )
        layout["header"].update(Panel(hdr, border_style=bcol, box=box.ROUNDED))

        view = state["view"]
        if view == 0:
            layout["body"].split_row(Layout(name="left", ratio=13), Layout(name="right", ratio=17))
            layout["left"].split(Layout(name="hero", ratio=12), Layout(name="hw", ratio=10))

            reading = st["code"] == "prefill"
            hero_val = tel["prompt_tps"] if reading else tel["pred_tps"]
            hero_unit = "tok/s PREFILL" if reading else "tok/s DECODE"
            hero_col = "#fbbf24" if reading else "#34d399"
            hero_lines = big_rate_lines(hero_val, hero_unit, hero_col)
            hero_lines.append(Text(""))
            ctx_used = int(tel["ctx_used"])
            ctx_pct = min(100.0, (ctx_used / ctx_max) * 100.0) if ctx_max else 0.0
            if reading and eng.prompt_progress:
                p_tok, p_pct = eng.prompt_progress
                hero_lines.append(Text.from_markup(f"[bold yellow]Prompt Read[/bold yellow]  {make_bar(p_pct, 14, 'yellow')} {p_pct:.0f}% ({p_tok:,} tok)"))
            else:
                hero_lines.append(Text.from_markup(f"[bold magenta]Context Fill[/bold magenta] {make_bar(ctx_pct, 14, 'magenta')} {ctx_used:,}/{ctx_max:,} ({ctx_pct:.0f}%)"))
            hero_lines.append(Text.from_markup(f"[dim]Speed Trend[/dim]  {make_sparkline(eng.tps_h, 16, '#34d399')}   [dim]Prefill:[/dim] {tel['prompt_tps']:.1f} t/s"))
            draft_tot, draft_acc = int(tel["draft_tot"]), int(tel["draft_acc"])
            draft_pct = (draft_acc / draft_tot * 100.0) if draft_tot else 0.0
            hero_lines.append(Text.from_markup(f"[dim]Requests[/dim]     Active: [bold]{tel['active_slots']}[/bold]  |  In: {tel['tokens_in']:,}  Out: {tel['tokens_out']:,}  |  Draft: {draft_acc}/{draft_tot} ({draft_pct:.0f}%)"))
            layout["hero"].update(Panel(Group(*hero_lines), title="[bold]Live Speedometer[/bold]", border_style="#34d399", box=box.ROUNDED))

            disk_stream_pct = min(100.0, (eng.disk_read_mbs / 500.0) * 100.0)
            hw_tbl = Table(box=None, expand=True, show_header=False, pad_edge=False)
            hw_tbl.add_column("Tier", style="bold cyan", width=13)
            hw_tbl.add_column("Bar")
            hw_tbl.add_row("Compute", f"[#34d399]{eng.compute_status_str}[/#34d399]")
            hw_tbl.add_row("CPU Load", f"{make_bar(tel['cpu_pct'], 12)} {tel['cpu_pct']:4.0f}% {make_sparkline(eng.cpu_h, 10, '#5aa9ff')}")
            hw_tbl.add_row("System RAM", f"{make_bar(tel['ram_pct'], 12)} {tel['ram_used_gb']:.1f}/{tel['ram_total_gb']:.1f} GB (Eng: {tel['ws_gb']:.1f}G)")
            hw_tbl.add_row("NVMe Stream", f"{make_bar(disk_stream_pct, 12, 'cyan')} {eng.disk_read_mbs:5.1f} MB/s")
            hw_tbl.add_row(f"Disk ({tel['disk_label']})", f"{make_bar(tel['disk_pct'], 12)} {tel['disk_free_gb']:.1f} GB free / {tel['disk_total_gb']:.0f} GB")
            if eng.prewarm_running:
                hw_tbl.add_row("Pre-Warm", f"{make_bar(eng.prewarm_pct, 12, 'yellow')} {eng.prewarm_pct:.0f}% [dim]{eng.prewarm_status}[/dim]")
            elif eng.autotune_running:
                hw_tbl.add_row("Auto-Tune", f"[bold magenta]{eng.autotune_status}[/bold magenta]")
            layout["hw"].update(Panel(hw_tbl, title="[bold]Live Hardware Telemetry[/bold]", border_style="blue", box=box.ROUNDED))

            layout["right"].split(Layout(name="quick", size=5), Layout(name="logs", ratio=1))
            q_text = Text.from_markup(
                f"[bold #34d399]Runner:[/bold #34d399] {eng.resolve_active_runner()}   "
                f"[bold cyan]Mode:[/bold cyan] {eng.resolve_effective_mode()}   "
                f"[bold cyan]KV:[/bold cyan] {'fp16-vnni' if eng.resolve_active_runner() == 'basalt_cpu' else core.KV_OPTIONS[eng.kv_idx]}   "
                f"[bold cyan]Spec:[/bold cyan] {'lossless-ngram' if eng.resolve_active_runner() == 'basalt_cpu' else core.SPEC_OPTIONS[eng.spec_idx]}\n"
                f"[bold cyan]CPU:[/bold cyan] {eng.hw.cpu_name[:42]}   "
                f"[dim][2] Settings · [3] Bench/Tune · [T] Auto-Tune[/dim]"
            )
            layout["quick"].update(Panel(q_text, title="[bold]Active Profile & Host Hardware[/bold]", border_style="cyan", box=box.ROUNDED))

            log_text = Text()
            for line in list(eng.logs)[-22:]:
                low = line.lower()
                style = (
                    "bold red" if ("[error]" in low or "error:" in low or "failed" in low) else
                    "bold #34d399" if ("listening" in low or "model loaded" in low) else
                    "cyan" if ("mtp" in low or "speculative" in low or "vulkan" in low or "cuda" in low) else
                    "bold magenta" if ("[engine]" in low or "[flags]" in low or "[hw]" in low or "[standby]" in low) else
                    "yellow" if " W " in line else "dim"
                )
                log_text.append(line + "\n", style=style)
            layout["logs"].update(Panel(log_text, title="[bold]Engine Logs[/bold]", border_style="white", box=box.ROUNDED))

        elif view == 1:
            layout["body"].split_row(Layout(name="ctrl_left", ratio=14), Layout(name="ctrl_right", ratio=16))
            tbl = Table(box=None, expand=True, show_header=True, header_style="dim")
            tbl.add_column(" ", width=2)
            tbl.add_column("Parameter", width=23)
            tbl.add_column("Value")
            sel = state["sel_ctrl"]
            for idx, (label, key) in enumerate(CONTROL_ITEMS):
                ptr = "[bold #34d399]▶[/bold #34d399]" if idx == sel else " "
                lbl_s = f"[bold white]{label}[/bold white]" if idx == sel else label
                tbl.add_row(ptr, lbl_s, control_value_str(key))
            ctrl_title = "[bold]Engine Controls[/bold] [dim](↑/↓ select · ←/→ change · [R] Apply)[/dim]"
            layout["ctrl_left"].update(Panel(tbl, title=ctrl_title, border_style="yellow" if eng.dirty else "cyan", box=box.ROUNDED))

            layout["ctrl_right"].split(Layout(name="presets", ratio=10), Layout(name="flag_preview", ratio=10))
            pr = Table(box=None, expand=True, show_header=False)
            pr.add_column("Key", style="bold yellow", width=8)
            pr.add_column("Preset")
            pr.add_row("[F1]", f"[bold]Auto Max Speed[/bold] — {eng.hw.decode_threads}P/{eng.hw.batch_threads}Tb split, MAX BEAST, 20K ctx, q4_0 KV")
            pr.add_row("[F2]", "[bold]Smooth Multitask[/bold] — BelowNormal, 16K ctx, low CPU poll")
            pr.add_row("[F3]", "[bold]High-Quality Long Ctx[/bold] — 32K ctx, iq4_nl KV, auto reasoning")
            pr.add_row("[T]", "[bold magenta]Auto-Tune This PC[/bold magenta] — Empirically benchmarks fastest flags & saves")
            pr.add_row("Config", f"[dim]{eng.config_path}[/dim]")
            layout["presets"].update(Panel(pr, title="[bold]Universal Presets[/bold]", border_style="#34d399", box=box.ROUNDED))

            preview = Text(" ".join(eng.preview_flags()), style="cyan")
            layout["flag_preview"].update(Panel(preview, title=f"[bold]Effective {eng.resolve_active_runner()} Flags[/bold]", border_style="dim", box=box.ROUNDED))

        elif view == 2:
            layout["body"].split(Layout(name="actions", size=11), Layout(name="results", ratio=1))
            act = Table(box=None, expand=True, show_header=False)
            act.add_column("Key", style="bold yellow", width=18)
            act.add_column("Action / Status")
            act.add_row("[T] Auto-Tune PC", f"[bold magenta]{eng.autotune_status}[/bold magenta]" if eng.autotune_status else "Benchmark top hardware profiles & auto-save the fastest winner")
            act.add_row("[B] Live Bench", "[bold cyan]Running...[/bold cyan]" if eng.bench_running else "Run standardized speed test (Prefill + Decode tok/s + RAM)")
            act.add_row("[W] Pre-Warm", f"{make_bar(eng.prewarm_pct, 14, 'yellow')} {eng.prewarm_status}")
            vs = eng.verify_status
            vs_txt = (
                f"[bold #34d399]OK[/bold #34d399] · {vs['text']}" if (vs and vs.get("ok"))
                else (f"[bold red]FAIL[/bold red] · {vs['text']}" if vs else "Not checked yet (press [V])")
            )
            act.add_row("[V] Verify API", vs_txt)
            act.add_row("[O] Web UI", "Open Strata-X browser control room (charts + streaming chat)")
            act.add_row("OpenAI / Cherry", f"URL: [cyan]{base_url}/v1[/cyan]  |  Key: [yellow]{eng.api_key}[/yellow]  |  Model: [cyan]{eng.active_alias}[/cyan]")
            layout["actions"].update(Panel(act, title="[bold]Auto-Tune, Benchmark, Pre-Warm & API Diagnostics[/bold]", border_style="#34d399", box=box.ROUNDED))

            btbl = Table(box=box.SIMPLE, expand=True, header_style="bold cyan")
            btbl.add_column("Time", width=14)
            btbl.add_column("Config")
            btbl.add_column("Prefill t/s", justify="right", width=11)
            btbl.add_column("Decode t/s", justify="right", width=11)
            btbl.add_column("TTFT", justify="right", width=8)
            btbl.add_column("Tokens", justify="right", width=7)
            btbl.add_column("RAM GB", justify="right", width=8)
            if not eng.bench_results:
                btbl.add_row("—", "Press [B] while ONLINE or [T] to Auto-Tune this PC", "—", "—", "—", "—", "—")
            else:
                best = max((r["tg"] for r in eng.bench_results), default=0.0)
                for r in eng.bench_results[-12:]:
                    tg_s = f"[bold #34d399]{r['tg']:.2f}[/bold #34d399]" if (r["tg"] == best and best > 0) else f"{r['tg']:.2f}"
                    btbl.add_row(r["time"], r["cfg"], f"{r['pp']:.1f}", tg_s, f"{r['ttft']:.1f}s", str(r["toks"]), f"{r['ws_gb']:.2f}")
            layout["results"].update(Panel(btbl, title="[bold]Benchmark History[/bold]", border_style="blue", box=box.ROUNDED))

        else:
            paused_tag = " [bold yellow][PAUSED — press Space to resume][/bold yellow]" if state["logs_paused"] else ""
            snapshot = state["paused_logs"] if state["logs_paused"] else list(eng.logs)
            log_text = Text()
            for line in snapshot[-38:]:
                low = line.lower()
                style = (
                    "bold red" if ("[error]" in low or "error:" in low or "failed" in low) else
                    "bold #34d399" if ("listening" in low or "model loaded" in low) else
                    "cyan" if ("mtp" in low or "speculative" in low or "vulkan" in low or "cuda" in low) else
                    "bold magenta" if ("[engine]" in low or "[flags]" in low or "[hw]" in low or "[standby]" in low) else
                    "yellow" if " W " in line else "dim"
                )
                log_text.append(line + "\n", style=style)
            layout["body"].update(Panel(log_text, title=f"[bold]Full Engine Logs[/bold]{paused_tag}", border_style="white", box=box.ROUNDED))

        if eng.toast and now < eng.toast_until:
            footer_msg = f"[bold #34d399]{eng.toast}[/bold #34d399]\n[dim][1-4/Tab] Views   [T] Auto-Tune   [R] Apply/Restart   [X] Free RAM   [Q] Quit[/dim]"
        else:
            footer_msg = (
                "[bold][1-4/Tab][/bold] Views   [bold][R][/bold] Apply&Save   [bold][T][/bold] Auto-Tune   "
                "[bold][M][/bold] Model   [bold][W][/bold] Pre-Warm   [bold][B][/bold] Bench\n"
                "[bold][X][/bold] Stop/FreeRAM   [bold][O][/bold] WebUI   [bold][C][/bold] CopyURL   "
                "[bold][A][/bold] CopyKey   [bold][F1-F3][/bold] Presets   [bold][Q][/bold] Quit"
            )
        layout["footer"].update(Panel(Align.center(footer_msg), border_style="dim", box=box.ROUNDED))
        return layout

    def launch_web_ui():
        web_script = os.path.join(PROJECT_ROOT, "strata-x", "strata-x.py")
        if os.path.isfile(web_script):
            subprocess.Popen(
                [sys.executable, web_script, "--no-engine", "--engine-port", str(eng.port)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            eng.set_toast("Launched Strata-X Web UI at http://127.0.0.1:8090", 4.0)
        else:
            webbrowser.open(eng.engine_base_url)

    # Background telemetry poller so UI stays snappy
    stop_poll = threading.Event()

    def _poll_bg():
        while not stop_poll.is_set():
            try:
                eng.poll_once()
            except Exception:
                pass
            time.sleep(0.8)

    if autotune and eng.model_info:
        eng.autotune_async()
    else:
        eng.start(save=False)

    threading.Thread(target=_poll_bg, daemon=True).start()
    state = {"view": 0, "sel_ctrl": 0, "logs_paused": False, "paused_logs": []}

    try:
        with KeyReader() as keys, Live(render_dashboard(state), refresh_per_second=2, screen=True) as live:
            while True:
                k = keys.read_key()
                if k:
                    if k == "F1":
                        eng.apply_preset(1)
                    elif k == "F2":
                        eng.apply_preset(2)
                    elif k == "F3":
                        eng.apply_preset(3)
                    elif state["view"] == 1 and k in ("UP", "DOWN", "LEFT", "RIGHT"):
                        if k == "UP":
                            state["sel_ctrl"] = (state["sel_ctrl"] - 1) % len(CONTROL_ITEMS)
                        elif k == "DOWN":
                            state["sel_ctrl"] = (state["sel_ctrl"] + 1) % len(CONTROL_ITEMS)
                        elif k == "LEFT":
                            adjust_control(CONTROL_ITEMS[state["sel_ctrl"]][1], -1)
                        elif k == "RIGHT":
                            adjust_control(CONTROL_ITEMS[state["sel_ctrl"]][1], 1)
                    else:
                        low = k.lower()
                        if low == "q":
                            break
                        elif low == "\t":
                            state["view"] = (state["view"] + 1) % len(TAB_NAMES)
                        elif low in ("1", "2", "3", "4"):
                            state["view"] = int(low) - 1
                        elif low == "r":
                            eng.set_toast("Saving config.json & restarting engine...")
                            eng.start(save=True)
                        elif low == "x":
                            eng.stop()
                            eng.logs.append("[STANDBY] Server stopped & RAM freed. Press [R] to reload.")
                            eng.set_toast("Engine stopped & RAM freed!")
                        elif low == "w":
                            eng.prewarm_async(auto=False)
                            eng.set_toast("Pre-warming active weights into RAM cache...")
                        elif low == "b":
                            state["view"] = 2
                            eng.bench_async()
                        elif low == "t":
                            state["view"] = 2
                            eng.autotune_async()
                        elif low == "v":
                            state["view"] = 2
                            eng.verify_async()
                        elif low == "o":
                            launch_web_ui()
                        elif low == "c":
                            ok = core.copy_to_clipboard(f"{eng.engine_base_url}/v1")
                            eng.set_toast(f"Copied {eng.engine_base_url}/v1" if ok else "Clipboard tool not found")
                        elif low == "a":
                            ok = core.copy_to_clipboard(eng.api_key)
                            eng.set_toast("Copied API key!" if ok else "Clipboard tool not found")
                        elif low == "m":
                            live.stop()
                            picked = choose_model_interactive()
                            if picked:
                                eng.model_info = picked
                                eng.set_toast(f"Selected {picked['name']}")
                                eng.start(save=True)
                            else:
                                eng.set_toast(f"No .gguf found in {eng.models_dir}")
                            live.start()
                        elif state["view"] == 1:
                            if low == "j":
                                state["sel_ctrl"] = (state["sel_ctrl"] + 1) % len(CONTROL_ITEMS)
                            elif low == "k":
                                state["sel_ctrl"] = (state["sel_ctrl"] - 1) % len(CONTROL_ITEMS)
                            elif low in ("\r", "\n", " "):
                                adjust_control(CONTROL_ITEMS[state["sel_ctrl"]][1], 1)
                        elif state["view"] == 3 and low == " ":
                            state["logs_paused"] = not state["logs_paused"]
                            if state["logs_paused"]:
                                state["paused_logs"] = list(eng.logs)
                time.sleep(0.2)
                live.update(render_dashboard(state))
    except KeyboardInterrupt:
        pass
    finally:
        stop_poll.set()
        eng.shutdown_all()


def main():
    parser = argparse.ArgumentParser(description="Strata — Universal Max-Performance Local LLM Engine & Terminal UI")
    parser.add_argument("-m", "--model", help="Path to .gguf model (auto-discovers from models/ if omitted)")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR, help="Directory to scan for .gguf models")
    parser.add_argument("--llama-exe", help="Explicit path to llama-server binary")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for llama-server (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port for llama-server API (default: 8080)")
    parser.add_argument("--api-key", help="API key (defaults to config.json or 'strata-local')")
    parser.add_argument("--alias", help="Model alias exposed via /v1/models (or 'auto')")
    parser.add_argument("--ctx", type=int, help="Override context size")
    parser.add_argument("--threads", type=int, help="Override decode thread count")
    parser.add_argument("--headless", action="store_true", help="Run server without Terminal UI")
    parser.add_argument("--autotune", action="store_true", help="Auto-tune fastest config on this PC at launch")
    parser.add_argument("--web", action="store_true", help="Launch Strata-X browser control room instead of TUI")
    args = parser.parse_args()

    if args.web:
        web_script = os.path.join(PROJECT_ROOT, "strata-x", "strata-x.py")
        cmd = [sys.executable, web_script, "--models-dir", args.models_dir, "--engine-port", str(args.port)]
        if args.model:
            cmd += ["-m", args.model]
        if args.llama_exe:
            cmd += ["--llama-exe", args.llama_exe]
        if args.api_key:
            cmd += ["--api-key", args.api_key]
        if args.alias:
            cmd += ["--alias", args.alias]
        raise SystemExit(subprocess.call(cmd))

    core.enable_high_res_timer()
    eng = core.EngineController(
        models_dir=args.models_dir,
        config_path=DEFAULT_CONFIG_PATH,
        bench_path=DEFAULT_BENCH_PATH,
        llama_exe=args.llama_exe,
        model_path=args.model,
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        alias=args.alias,
        ctx=args.ctx,
        threads=args.threads,
    )
    _handler_ref = core.register_exit_cleanup(eng)
    try:
        if args.headless:
            run_headless(eng, autotune=args.autotune)
        else:
            run_tui(eng, autotune=args.autotune)
    finally:
        core.disable_high_res_timer()


if __name__ == "__main__":
    main()
