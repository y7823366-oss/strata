"""
strata_mouse.py — Ultra-fast (<0.2s perception) Windows Desktop & Game Mouse Agent
powered by native C++20 UI Automation (bin/strata-vision.dll), native Windows WinRT
OCR (bin/strata-ocr.exe), Win32 SendInput, human takeover auto-pause, global
Ctrl+Shift+X emergency stop, and a zero-bloat floating mini-bar + click highlight.

Pure Python stdlib + ctypes + tkinter (zero Electron, zero browser overhead).
"""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import ctypes
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

try:
    import tkinter as tk
except Exception:
    tk = None

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import strata_core as core

IS_WINDOWS = os.name == "nt"

# Virtual-Key map for Win32 SendInput key combos
VK_MAP: dict[str, int] = {
    "backspace": 0x08, "bs": 0x08, "back": 0x08,
    "tab": 0x09,
    "enter": 0x0D, "return": 0x0D, "ret": 0x0D,
    "shift": 0x10, "ctrl": 0x11, "control": 0x11, "alt": 0x12, "menu": 0x12,
    "pause": 0x13, "capslock": 0x14,
    "esc": 0x1B, "escape": 0x1B,
    "space": 0x20, "spc": 0x20,
    "pageup": 0x21, "pgup": 0x21, "pagedown": 0x22, "pgdn": 0x22,
    "end": 0x23, "home": 0x24,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "printscreen": 0x2C, "prtsc": 0x2C, "insert": 0x2D, "ins": 0x2D,
    "delete": 0x2E, "del": 0x2E,
    "win": 0x5B, "lwin": 0x5B, "super": 0x5B, "meta": 0x5B, "cmd": 0x5B,
    "rwin": 0x5C, "apps": 0x5D,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73, "f5": 0x74, "f6": 0x75,
    "f7": 0x76, "f8": 0x77, "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
    "volup": 0xAF, "voldown": 0xAE, "mute": 0xAD, "playpause": 0xB3,
    ";": 0xBA, "=": 0xBB, ",": 0xBC, "-": 0xBD, ".": 0xBE, "/": 0xBF, "`": 0xC0,
    "[": 0xDB, "\\": 0xDC, "]": 0xDD, "'": 0xDE,
}
for _ch in "abcdefghijklmnopqrstuvwxyz":
    VK_MAP[_ch] = ord(_ch.upper())
for _d in "0123456789":
    VK_MAP[_d] = ord(_d)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------
@dataclass
class ScreenElement:
    eid: int
    tag: str       # BTN, TXT, LNK, TAB, MNU, OCR, ...
    label: str
    value: str
    cx: int
    cy: int
    w: int
    h: int
    source: str    # "uia" | "ocr"

    @property
    def signature(self) -> tuple[str, str, str, int, int]:
        # Quantized 12px grid avoids noisy 1-2px jitter in delta diffs
        return (self.tag, self.label, self.value, self.cx // 12, self.cy // 12)

    def compact_line(self) -> str:
        lbl = self.label or self.value or ""
        if len(lbl) > 48:
            lbl = lbl[:47] + "…"
        extra = ""
        if self.value and self.value != self.label:
            v = self.value if len(self.value) <= 28 else (self.value[:27] + "…")
            extra = f' val="{v}"'
        return f'#{self.eid} {self.tag} "{lbl}"{extra} ({self.cx},{self.cy})'


@dataclass
class ScreenState:
    proc: str = ""
    title: str = ""
    win_rect: tuple[int, int, int, int] = (0, 0, 1920, 1080)
    cursor: tuple[int, int] = (0, 0)
    elements: list[ScreenElement] = field(default_factory=list)
    read_ms: float = 0.0
    uia_ms: float = 0.0
    ocr_ms: float = 0.0

    def by_id(self, eid: int) -> ScreenElement | None:
        if 1 <= eid <= len(self.elements):
            el = self.elements[eid - 1]
            if el.eid == eid:
                return el
        for el in self.elements:
            if el.eid == eid:
                return el
        return None


@dataclass
class ParsedAction:
    kind: str  # C, DC, RC, XY, RXY, T, T+, TYPE, K, S, DRAG, W, DONE, INVALID
    args: dict = field(default_factory=dict)
    raw: str = ""

    def short_label(self) -> str:
        k = self.kind
        if k in ("C", "DC", "RC"):
            return f"{k} #{self.args.get('id')}"
        if k in ("XY", "RXY"):
            return f"{k} ({self.args.get('x')},{self.args.get('y')})"
        if k in ("T", "T+"):
            txt = str(self.args.get("text", ""))
            return f'{k} #{self.args.get("id")} "{txt[:18]}"'
        if k == "TYPE":
            return f'TYPE "{str(self.args.get("text", ""))[:18]}"'
        if k == "K":
            return f"KEY {self.args.get('combo', '')}"
        if k == "S":
            return f"SCROLL {self.args.get('dir', 'down')} {self.args.get('amount', 3)}"
        if k == "DRAG":
            return f"DRAG ({self.args.get('x1')},{self.args.get('y1')})->({self.args.get('x2')},{self.args.get('y2')})"
        if k == "W":
            return f"WAIT {self.args.get('sec', 0.5):.1f}s"
        if k == "DONE":
            return f"DONE: {str(self.args.get('msg', ''))[:40]}"
        return f"? {self.raw[:24]}"


# ---------------------------------------------------------------------------
# Pure Helpers (Unit-Testable on Any OS)
# ---------------------------------------------------------------------------
def merge_uia_and_ocr(
    uia_elems: list[list],
    ocr_lines: list[list],
    max_total: int = 48,
) -> list[ScreenElement]:
    """Merge UIA controls and WinRT OCR lines, deduplicating overlapping boxes."""
    merged: list[ScreenElement] = []
    # 1. Add UIA elements first (highest accuracy & exact control types)
    for row in uia_elems:
        if len(row) < 7:
            continue
        tag, name, val, cx, cy, w, h = (
            str(row[0]), str(row[1]).strip(), str(row[2]).strip(),
            int(row[3]), int(row[4]), int(row[5]), int(row[6]),
        )
        if not name and not val and tag != "TXT":
            continue
        merged.append(ScreenElement(0, tag, name, val, cx, cy, w, h, "uia"))
        if len(merged) >= max_total:
            break

    # 2. Add OCR lines not already covered by a UIA element nearby
    if len(merged) < max_total:
        for row in ocr_lines:
            if len(row) < 5:
                continue
            txt, cx, cy, w, h = str(row[0]).strip(), int(row[1]), int(row[2]), int(row[3]), int(row[4])
            if not txt:
                continue
            low_t = txt.lower()
            dup = False
            for ex in merged:
                if abs(ex.cx - cx) <= max(28, ex.w // 2) and abs(ex.cy - cy) <= max(18, ex.h // 2):
                    ex_low = (ex.label or ex.value).lower()
                    if not ex_low or low_t in ex_low or ex_low in low_t:
                        dup = True
                        break
            if dup:
                continue
            merged.append(ScreenElement(0, "OCR", txt, "", cx, cy, w, h, "ocr"))
            if len(merged) >= max_total:
                break

    for idx, el in enumerate(merged, 1):
        el.eid = idx
    return merged


def format_screen_delta(
    prev: ScreenState | None,
    cur: ScreenState,
    force_full: bool = False,
) -> tuple[str, bool]:
    """
    Build an ultra-compact screen description for the LLM.
    Returns (text, is_changed).
    When the foreground window is unchanged, emits only a tiny delta to minimize prefill time.
    """
    header = (
        f"WIN: {cur.proc or 'desktop'} | {cur.title[:64]} | "
        f"CUR: ({cur.cursor[0]},{cur.cursor[1]})"
    )
    same_win = (
        prev is not None
        and not force_full
        and prev.proc == cur.proc
        and prev.title == cur.title
        and len(prev.elements) > 0
    )
    if not same_win:
        lines = [header, "ELEMENTS:"]
        for el in cur.elements:
            lines.append(el.compact_line())
        if not cur.elements:
            lines.append("(none detected — use XY x y or K shortcut)")
        return "\n".join(lines), True

    prev_sigs = {el.signature for el in prev.elements}
    cur_sigs = {el.signature for el in cur.elements}
    added = [el for el in cur.elements if el.signature not in prev_sigs]
    removed_n = len(prev_sigs - cur_sigs)

    # If >45% of screen changed, a clean full refresh is shorter and clearer than a messy diff
    if len(added) > max(12, len(cur.elements) * 0.45):
        lines = [header, "ELEMENTS (updated):"]
        for el in cur.elements:
            lines.append(el.compact_line())
        return "\n".join(lines), True

    if not added and removed_n == 0:
        return f"{header}\nDELTA: UNCHANGED (same {len(cur.elements)} elements)", False

    lines = [header, f"DELTA (+{len(added)} / -{removed_n}, IDs refreshed):"]
    # Always list current IDs for added elements and up to 16 key interactive controls if IDs shifted
    id_map_changed = (
        len(prev.elements) != len(cur.elements)
        or any(a.signature != b.signature for a, b in zip(prev.elements, cur.elements))
    )
    if id_map_changed:
        # Compact full ID table only when IDs shifted so element numbers are always 100% accurate
        for el in cur.elements:
            prefix = "+ " if el.signature not in prev_sigs else ""
            lines.append(prefix + el.compact_line())
    else:
        for el in added:
            lines.append("+ " + el.compact_line())
    return "\n".join(lines), True


def parse_mouse_action(raw_text: str) -> ParsedAction:
    """Parse ultra-compact single-line mouse agent commands cleanly and forgivingly."""
    if not raw_text:
        return ParsedAction("INVALID", {}, "")
    text = raw_text.strip()
    # Strip markdown fences and LFM2 <|tool_call_start|>[...]<|tool_call_end|> wrappers if emitted
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.replace("<|tool_call_start|>", "").replace("<|tool_call_end|>", "").strip()
    # Take first non-empty line
    first = ""
    for ln in text.splitlines():
        s = ln.strip().lstrip("-*> ").strip()
        if s:
            first = s
            break
    if not first:
        return ParsedAction("INVALID", {}, raw_text)

    if first.startswith("[") and first.endswith("]"):
        first = first[1:-1].strip()
    # Clean stray trailing quote/paren artifacts from tool-call wrappers
    first = re.sub(r"['\"]?\)\s*$", "", first).strip()
    first = re.sub(r"^(?:ACTION|CMD|NEXT)\s*:\s*", "", first, flags=re.IGNORECASE).strip()

    # Match commands in priority order
    m = re.match(r"^DONE(?:\s+(.*))?$", first, re.IGNORECASE)
    if m:
        return ParsedAction("DONE", {"msg": (m.group(1) or "Task completed.").strip()}, first)

    m = re.match(r"^(DC|RC|C)\s+#?(\d+)\b", first, re.IGNORECASE)
    if m:
        return ParsedAction(m.group(1).upper(), {"id": int(m.group(2))}, first)

    m = re.match(r"^(RXY|XY)\s+(\d+)\s*[, ]\s*(\d+)\b", first, re.IGNORECASE)
    if m:
        return ParsedAction(m.group(1).upper(), {"x": int(m.group(2)), "y": int(m.group(3))}, first)

    m = re.match(r"^(T\+|T)\s+#?(\d+)\s+(.+)$", first, re.IGNORECASE)
    if m:
        txt = m.group(3).strip()
        if len(txt) >= 2 and ((txt[0] == '"' and txt[-1] == '"') or (txt[0] == "'" and txt[-1] == "'")):
            txt = txt[1:-1]
        return ParsedAction(m.group(1).upper(), {"id": int(m.group(2)), "text": txt}, first)

    m = re.match(r"^TYPE\s+(.+)$", first, re.IGNORECASE)
    if m:
        txt = m.group(1).strip()
        if len(txt) >= 2 and ((txt[0] == '"' and txt[-1] == '"') or (txt[0] == "'" and txt[-1] == "'")):
            txt = txt[1:-1]
        return ParsedAction("TYPE", {"text": txt}, first)

    m = re.match(r"^K\s+([a-zA-Z0-9_+,\-./\[\]\\;='` ]+)$", first, re.IGNORECASE)
    if m:
        combo = m.group(1).strip().lower().replace(" ", "")
        return ParsedAction("K", {"combo": combo}, first)

    m = re.match(r"^S\s+(up|down)(?:\s+(\d+))?\b", first, re.IGNORECASE)
    if m:
        amt = max(1, min(15, int(m.group(2) or 4)))
        return ParsedAction("S", {"dir": m.group(1).lower(), "amount": amt}, first)

    m = re.match(r"^DRAG\s+(\d+)\s*[, ]\s*(\d+)\s*[, ]\s*(\d+)\s*[, ]\s*(\d+)\b", first, re.IGNORECASE)
    if m:
        return ParsedAction(
            "DRAG",
            {"x1": int(m.group(1)), "y1": int(m.group(2)), "x2": int(m.group(3)), "y2": int(m.group(4))},
            first,
        )

    m = re.match(r"^W(?:\s+([0-9.]+))?\b", first, re.IGNORECASE)
    if m:
        sec = max(0.1, min(3.0, float(m.group(1) or 0.5)))
        return ParsedAction("W", {"sec": sec}, first)

    return ParsedAction("INVALID", {}, first)


def parse_key_combo_vks(combo: str) -> list[int]:
    """Translate 'ctrl+shift+t' or 'enter' into Windows virtual-key codes."""
    parts = [p.strip().lower() for p in combo.split("+") if p.strip()]
    vks: list[int] = []
    for p in parts:
        if p in VK_MAP:
            vks.append(VK_MAP[p])
    return vks


# ---------------------------------------------------------------------------
# Native Windows Vision + Input Engine (<0.2s Parallel UIA + WinRT OCR)
# ---------------------------------------------------------------------------
class NativeDesktopBridge:
    def __init__(self, project_root: str = PROJECT_ROOT):
        self.project_root = project_root
        self.dll_path = os.path.join(project_root, "bin", "strata-vision.dll")
        self.ocr_path = os.path.join(project_root, "bin", "strata-ocr.exe")
        self.dll = None
        self.ocr_proc = None
        self.ocr_lang = ""
        self._ocr_lock = threading.Lock()
        self._uia_buf = ctypes.create_string_buffer(262144)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self.self_pid = os.getpid()

        if IS_WINDOWS:
            self._load_dll()
            self._start_ocr_worker()
            atexit.register(self.close)

    def _load_dll(self):
        if not os.path.isfile(self.dll_path):
            return
        d = ctypes.CDLL(self.dll_path)
        d.sv_init.restype = ctypes.c_int
        d.sv_get_screen_size.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        d.sv_get_cursor.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        d.sv_get_foreground_rect.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_int)]
        d.sv_read_uia.argtypes = [
            ctypes.c_uint32, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)
        ]
        d.sv_read_uia.restype = ctypes.c_int
        d.sv_move_smooth.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        d.sv_move_smooth.restype = ctypes.c_int
        d.sv_click.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        d.sv_click.restype = ctypes.c_int
        d.sv_drag.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        d.sv_drag.restype = ctypes.c_int
        d.sv_scroll.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        d.sv_scroll.restype = ctypes.c_int
        d.sv_type_unicode.argtypes = [ctypes.c_wchar_p]
        d.sv_type_unicode.restype = ctypes.c_int
        d.sv_key_combo.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        d.sv_key_combo.restype = ctypes.c_int
        d.sv_exclude_from_capture.argtypes = [ctypes.c_void_p, ctypes.c_int]
        d.sv_exclude_from_capture.restype = ctypes.c_int
        d.sv_init()
        self.dll = d

    def _start_ocr_worker(self):
        if not os.path.isfile(self.ocr_path):
            return
        try:
            creationflags = 0x08000000  # CREATE_NO_WINDOW
            p = subprocess.Popen(
                [self.ocr_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            line = p.stdout.readline() if p.stdout else ""
            if line:
                meta = json.loads(line)
                if meta.get("ready"):
                    self.ocr_proc = p
                    self.ocr_lang = str(meta.get("lang") or "")
                    return
            p.terminate()
        except Exception:
            self.ocr_proc = None

    def close(self):
        p = self.ocr_proc
        self.ocr_proc = None
        if p:
            try:
                if p.stdin:
                    p.stdin.write("QUIT\n")
                    p.stdin.flush()
                p.wait(timeout=1.5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        try:
            self._pool.shutdown(wait=False)
        except Exception:
            pass

    def get_cursor(self) -> tuple[int, int]:
        if not self.dll:
            return (0, 0)
        x, y = ctypes.c_int(0), ctypes.c_int(0)
        self.dll.sv_get_cursor(ctypes.byref(x), ctypes.byref(y))
        return (x.value, y.value)

    def get_screen_size(self) -> tuple[int, int]:
        if not self.dll:
            return (1920, 1080)
        w, h = ctypes.c_int(1920), ctypes.c_int(1080)
        self.dll.sv_get_screen_size(ctypes.byref(w), ctypes.byref(h))
        return (w.value, h.value)

    def exclude_hwnd_from_capture(self, hwnd: int, clickthrough: bool = False):
        if self.dll and hwnd:
            self.dll.sv_exclude_from_capture(ctypes.c_void_p(hwnd), 1 if clickthrough else 0)

    def _run_uia(self, max_elems: int = 44) -> tuple[float, dict]:
        if not self.dll:
            return 0.0, {"ok": False, "elems": []}
        t0 = time.perf_counter()
        ms_c = ctypes.c_int(0)
        self.dll.sv_read_uia(self.self_pid, self._uia_buf, len(self._uia_buf), max_elems, ctypes.byref(ms_c))
        dt = (time.perf_counter() - t0) * 1000.0
        try:
            return dt, json.loads(self._uia_buf.value.decode("utf-8", "replace"))
        except Exception:
            return dt, {"ok": False, "elems": []}

    def _run_ocr(self, rect: tuple[int, int, int, int] | None = None) -> tuple[float, dict]:
        with self._ocr_lock:
            if not self.ocr_proc or self.ocr_proc.poll() is not None:
                self._start_ocr_worker()
            if not self.ocr_proc or not self.ocr_proc.stdin or not self.ocr_proc.stdout:
                return 0.0, {"ok": False, "lines": []}
            t0 = time.perf_counter()
            try:
                cmd = f"RECT {rect[0]} {rect[1]} {rect[2]} {rect[3]}\n" if rect else "FULL\n"
                self.ocr_proc.stdin.write(cmd)
                self.ocr_proc.stdin.flush()
                raw = self.ocr_proc.stdout.readline()
                dt = (time.perf_counter() - t0) * 1000.0
                return dt, json.loads(raw) if raw else {"ok": False, "lines": []}
            except Exception:
                return (time.perf_counter() - t0) * 1000.0, {"ok": False, "lines": []}

    def perceive(self, use_ocr: bool = True, full_screen_ocr: bool = False) -> ScreenState:
        """Read foreground UIA + WinRT OCR in parallel (typically 30-95ms total!)."""
        t0 = time.perf_counter()
        cur_pt = self.get_cursor()
        fg_rect = None
        if self.dll and use_ocr and not full_screen_ocr:
            arr = (ctypes.c_int * 4)()
            if self.dll.sv_get_foreground_rect(self.self_pid, arr):
                fg_rect = (arr[0], arr[1], arr[2], arr[3])

        f_uia = self._pool.submit(self._run_uia, 44)
        f_ocr = self._pool.submit(self._run_ocr, fg_rect) if use_ocr else None

        uia_ms, ud = f_uia.result()
        ocr_ms, od = f_ocr.result() if f_ocr else (0.0, {"lines": []})
        total_ms = (time.perf_counter() - t0) * 1000.0

        elems = merge_uia_and_ocr(ud.get("elems") or [], od.get("lines") or [], max_total=48)
        w = ud.get("win") or [0, 0, 1920, 1080]
        return ScreenState(
            proc=str(ud.get("proc") or ""),
            title=str(ud.get("title") or ""),
            win_rect=(int(w[0]), int(w[1]), int(w[2]), int(w[3])),
            cursor=cur_pt,
            elements=elems,
            read_ms=total_ms,
            uia_ms=uia_ms,
            ocr_ms=ocr_ms,
        )

    # ---- Native Win32 Action Execution (<2ms) -----------------------------
    def click(self, x: int, y: int, button: int = 0, clicks: int = 1, glide_ms: int = 55) -> bool:
        if not self.dll:
            return False
        return self.dll.sv_click(int(x), int(y), int(button), int(clicks), int(glide_ms)) >= 0

    def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 140) -> bool:
        if not self.dll:
            return False
        return self.dll.sv_drag(int(x1), int(y1), int(x2), int(y2), int(duration_ms)) >= 0

    def scroll(self, direction: str = "down", amount: int = 4) -> bool:
        if not self.dll:
            return False
        delta = amount if direction == "up" else -amount
        return self.dll.sv_scroll(-1, -1, int(delta)) >= 0

    def type_text(self, text: str) -> bool:
        if not self.dll:
            return False
        return self.dll.sv_type_unicode(str(text)) > 0

    def press_combo(self, combo: str) -> bool:
        if not self.dll:
            return False
        vks = parse_key_combo_vks(combo)
        if not vks:
            return False
        arr = (ctypes.c_int * len(vks))(*vks)
        return self.dll.sv_key_combo(arr, len(vks)) > 0


# ---------------------------------------------------------------------------
# Global Windows Emergency Stop Hotkey (Ctrl+Shift+X)
# ---------------------------------------------------------------------------
class GlobalStopHotkey:
    """Listens globally for Ctrl+Shift+X from any app or fullscreen game."""
    def __init__(self, on_trigger):
        self.on_trigger = on_trigger
        self._stop_ev = threading.Event()
        self._tid = 0
        self._thread = None

    def start(self):
        if not IS_WINDOWS:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        from ctypes import wintypes
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._tid = k32.GetCurrentThreadId()
        # MOD_CONTROL (0x2) | MOD_SHIFT (0x4) | MOD_NOREPEAT (0x4000)
        u32.RegisterHotKey(None, 1, 0x0002 | 0x0004 | 0x4000, ord("X"))
        msg = wintypes.MSG()
        try:
            while not self._stop_ev.is_set():
                r = u32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if r <= 0:
                    break
                if msg.message == 0x0312 and msg.wParam == 1:  # WM_HOTKEY
                    try:
                        self.on_trigger()
                    except Exception:
                        pass
        finally:
            u32.UnregisterHotKey(None, 1)

    def stop(self):
        self._stop_ev.set()
        if IS_WINDOWS and self._tid:
            try:
                ctypes.WinDLL("user32").PostThreadMessageW(self._tid, 0x0012, 0, 0)  # WM_QUIT
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Fast LLM Mouse Brain (Zero-Think + KV Prefix Cache + Compact Protocol)
# ---------------------------------------------------------------------------
MOUSE_SYSTEM_PROMPT = (
    "You control a Windows PC mouse and keyboard. "
    "Output ONLY ONE command on a single line (no explanation, no pipes, no brackets):\n"
    "C <id> = click element #id\n"
    "DC <id> = double-click #id\n"
    "RC <id> = right-click #id\n"
    "T+ <id> <text> = click #id, type text, press Enter\n"
    "T <id> <text> = click #id and type text\n"
    "TYPE <text> = type into focused field\n"
    "XY <x> <y> = click pixel (x,y)\n"
    "K <key> = press key/hotkey (win, enter, esc, ctrl+l, alt+tab, space)\n"
    "S down <n> or S up <n> = scroll\n"
    "W <sec> = wait\n"
    "DONE <msg> = task finished"
)

MOUSE_FEWSHOT_PREFIX: list[dict] = [
    {"role": "system", "content": MOUSE_SYSTEM_PROMPT},
    {"role": "user", "content": 'GOAL: Open wikipedia.org\nSTEP 1\nWIN: chrome.exe | New Tab\nELEMENTS:\n#1 TXT "Address and search bar" (450,52)\n#2 BTN "New Tab" (240,18)'},
    {"role": "assistant", "content": "T+ 1 https://wikipedia.org"},
    {"role": "user", "content": 'STEP 2\nWIN: chrome.exe | Wikipedia - Chrome\nELEMENTS:\n#1 TXT "Search Wikipedia" (960,420)'},
    {"role": "assistant", "content": "DONE Opened wikipedia.org"},
    {"role": "user", "content": 'GOAL: Pause video\nSTEP 1\nWIN: chrome.exe | Video\nELEMENTS:\n#1 BTN "Pause" (960,540)\n#2 BTN "Fullscreen" (1860,1050)'},
    {"role": "assistant", "content": "C 1"},
]


class FastMouseAgent:
    def __init__(
        self,
        bridge: NativeDesktopBridge,
        *,
        base_url: str = "http://127.0.0.1:8080",
        api_key: str = "strata-local",
        model_alias: str = "lfm2.5-24b-a2b-heretic",
        use_ocr: bool = True,
        on_status=None,
        on_click_fx=None,
        on_pill=None,
    ):
        self.bridge = bridge
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_alias = model_alias
        self.use_ocr = use_ocr
        self.on_status = on_status or (lambda *a, **kw: None)
        self.on_click_fx = on_click_fx or (lambda x, y, btn=0: None)
        self.on_pill = on_pill or (lambda text, x=None, y=None, visible=True: None)

        self.running = False
        self.paused = False
        self.stop_ev = threading.Event()
        self.pause_ev = threading.Event()  # set = running, clear = paused
        self.pause_ev.set()

        self._acting = False
        self._expected_cursor: tuple[int, int] | None = None
        self._worker: threading.Thread | None = None
        self._takeover_thread: threading.Thread | None = None

    def prewarm_system_cache(self):
        """Warm the static system + few-shot prefix into Basalt's KV prefix cache asynchronously."""
        def _w():
            try:
                self._call_llm(
                    [*MOUSE_FEWSHOT_PREFIX, {"role": "user", "content": "GOAL: Ready\nSTEP 1\nWIN: desktop"}],
                    max_tokens=1,
                )
            except Exception:
                pass
        threading.Thread(target=_w, daemon=True).start()

    def _call_llm(self, messages: list[dict], max_tokens: int = 36) -> tuple[str, float]:
        payload = {
            "model": self.model_alias,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stop": ["\n"],
            "reasoning_budget": 0,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        content = (msg.get("content") or "").strip()
        return content, dt_ms

    def start_task(self, goal: str, max_steps: int = 24):
        goal = goal.strip()
        if not goal:
            return
        self.stop()
        self.stop_ev.clear()
        self.pause_ev.set()
        self.paused = False
        self.running = True
        self._expected_cursor = self.bridge.get_cursor()
        self._worker = threading.Thread(target=self._run_loop, args=(goal, max_steps), daemon=True)
        self._worker.start()
        self._takeover_thread = threading.Thread(target=self._watch_human_takeover, daemon=True)
        self._takeover_thread.start()

    def pause(self, reason: str = "Paused"):
        if not self.running:
            return
        self.paused = True
        self.pause_ev.clear()
        self.on_status(reason, state="paused")
        cx, cy = self.bridge.get_cursor()
        self.on_pill(f"⏸ {reason}", cx, cy, True)

    def resume(self):
        if not self.running:
            return
        self._expected_cursor = self.bridge.get_cursor()
        self.paused = False
        self.pause_ev.set()
        self.on_status("Resumed", state="running")

    def stop(self, reason: str = "Stopped"):
        self.stop_ev.set()
        self.pause_ev.set()
        self.running = False
        self.paused = False
        self.on_pill("", None, None, False)
        self.on_status(reason, state="idle")

    def _watch_human_takeover(self):
        """Auto-pauses immediately whenever the user physically grabs/moves the real mouse."""
        while self.running and not self.stop_ev.is_set():
            time.sleep(0.04)
            if self.paused or self._acting or self._expected_cursor is None:
                continue
            cx, cy = self.bridge.get_cursor()
            ex, ey = self._expected_cursor
            if abs(cx - ex) > 35 or abs(cy - ey) > 35:
                self.pause("You moved mouse — auto-paused")

    def _execute(self, act: ParsedAction, state: ScreenState) -> tuple[bool, str]:
        self._acting = True
        try:
            k = act.kind
            if k in ("C", "DC", "RC"):
                el = state.by_id(act.args["id"])
                if not el:
                    return False, f"Element #{act.args['id']} not found"
                btn = 1 if k == "RC" else 0
                clicks = 2 if k == "DC" else 1
                self.on_pill(f"⚡ {k} #{el.eid} {el.label[:16]}", el.cx, el.cy, True)
                ok = self.bridge.click(el.cx, el.cy, button=btn, clicks=clicks, glide_ms=55)
                self._expected_cursor = self.bridge.get_cursor()
                if not ok:
                    self.pause("You grabbed mouse")
                    return False, "Human takeover"
                self.on_click_fx(el.cx, el.cy, btn)
                return True, f"Clicked #{el.eid} ({el.cx},{el.cy})"

            if k in ("XY", "RXY"):
                x, y = act.args["x"], act.args["y"]
                btn = 1 if k == "RXY" else 0
                self.on_pill(f"⚡ {k} ({x},{y})", x, y, True)
                ok = self.bridge.click(x, y, button=btn, clicks=1, glide_ms=55)
                self._expected_cursor = self.bridge.get_cursor()
                if not ok:
                    self.pause("You grabbed mouse")
                    return False, "Human takeover"
                self.on_click_fx(x, y, btn)
                return True, f"Clicked ({x},{y})"

            if k in ("T", "T+"):
                el = state.by_id(act.args["id"])
                if not el:
                    return False, f"Element #{act.args['id']} not found"
                txt = act.args["text"]
                self.on_pill(f"⌨ {txt[:18]}", el.cx, el.cy, True)
                ok = self.bridge.click(el.cx, el.cy, button=0, clicks=1, glide_ms=50)
                self._expected_cursor = self.bridge.get_cursor()
                if not ok:
                    self.pause("You grabbed mouse")
                    return False, "Human takeover"
                self.on_click_fx(el.cx, el.cy, 0)
                time.sleep(0.05)
                self.bridge.press_combo("ctrl+a")
                time.sleep(0.02)
                self.bridge.type_text(txt)
                if k == "T+":
                    time.sleep(0.03)
                    self.bridge.press_combo("enter")
                return True, f"Typed into #{el.eid}"

            if k == "TYPE":
                txt = act.args["text"]
                cx, cy = self.bridge.get_cursor()
                self.on_pill(f"⌨ {txt[:18]}", cx, cy, True)
                self.bridge.type_text(txt)
                return True, "Typed text"

            if k == "K":
                combo = act.args["combo"]
                cx, cy = self.bridge.get_cursor()
                self.on_pill(f"⌨ {combo}", cx, cy, True)
                if not self.bridge.press_combo(combo):
                    return False, f"Unknown key combo: {combo}"
                return True, f"Pressed {combo}"

            if k == "S":
                cx, cy = self.bridge.get_cursor()
                self.on_pill(f"↕ Scroll {act.args['dir']}", cx, cy, True)
                self.bridge.scroll(act.args["dir"], act.args["amount"])
                return True, f"Scrolled {act.args['dir']}"

            if k == "DRAG":
                x1, y1, x2, y2 = act.args["x1"], act.args["y1"], act.args["x2"], act.args["y2"]
                self.on_pill(f"✋ Drag", x2, y2, True)
                ok = self.bridge.drag(x1, y1, x2, y2, duration_ms=140)
                self._expected_cursor = self.bridge.get_cursor()
                if not ok:
                    self.pause("You grabbed mouse")
                    return False, "Human takeover"
                self.on_click_fx(x2, y2, 0)
                return True, "Dragged"

            if k == "W":
                time.sleep(act.args["sec"])
                return True, f"Waited {act.args['sec']:.1f}s"

            return False, f"Invalid command: {act.raw}"
        finally:
            self._acting = False

    def _run_loop(self, goal: str, max_steps: int):
        # Give user/UI 150ms to settle focus back to target window
        time.sleep(0.15)
        self._expected_cursor = self.bridge.get_cursor()

        messages: list[dict] = list(MOUSE_FEWSHOT_PREFIX)
        prev_state: ScreenState | None = None
        last_action_sig = ""
        repeat_count = 0
        force_full = True

        for step in range(1, max_steps + 1):
            if self.stop_ev.is_set():
                break
            while self.paused and not self.stop_ev.is_set():
                self.pause_ev.wait(timeout=0.1)
            if self.stop_ev.is_set():
                break

            # 1. Sub-0.2s parallel UIA + WinRT OCR screen read
            state = self.bridge.perceive(use_ocr=self.use_ocr)
            delta_txt, changed = format_screen_delta(prev_state, state, force_full=force_full)
            force_full = False

            cx, cy = state.cursor
            self.on_pill(f"👁 {state.read_ms:.0f}ms · thinking…", cx, cy, True)
            self.on_status(
                f"Step {step} | Read {state.read_ms:.0f}ms (UIA {state.uia_ms:.0f} + OCR {state.ocr_ms:.0f}) | Thinking…",
                state="running",
            )

            prefix = f"GOAL: {goal}\n" if step == 1 else ""
            nudge = ""
            if not changed and repeat_count >= 1:
                nudge = "\n[NOTE] Screen did not change after your last command. Try a different element, shortcut, or scroll."
                force_full = True
            user_msg = f"{prefix}STEP {step}\n{delta_txt}{nudge}"
            messages.append({"role": "user", "content": user_msg})

            # Keep static few-shot prefix + first task turn intact while bounding history
            if len(messages) > len(MOUSE_FEWSHOT_PREFIX) + 16:
                messages = list(MOUSE_FEWSHOT_PREFIX) + messages[-14:]

            try:
                raw_reply, ai_ms = self._call_llm(messages)
            except Exception as e:
                self.on_status(f"LLM Error: {e}", state="error")
                break

            if self.stop_ev.is_set() or self.paused:
                continue

            act = parse_mouse_action(raw_reply)
            messages.append({"role": "assistant", "content": act.raw or raw_reply})

            self.on_status(
                f"Step {step} | Read {state.read_ms:.0f}ms · AI {ai_ms/1000:.2f}s | {act.short_label()}",
                state="running",
            )

            if act.kind == "DONE":
                self.running = False
                self.on_pill("", None, None, False)
                self.on_status(f"Done ({step} steps): {act.args.get('msg', '')}", state="done")
                return

            sig = f"{act.kind}:{act.args}"
            repeat_count = (repeat_count + 1) if sig == last_action_sig else 0
            last_action_sig = sig

            ok, note = self._execute(act, state)
            if not ok and note == "Human takeover":
                continue
            if not ok:
                messages.append({"role": "user", "content": f"[ERROR] {note}. Pick a valid #id or command."})
                force_full = True
            prev_state = state

            # Brief UI settle wait before next read
            time.sleep(0.18)

        if self.running and not self.stop_ev.is_set():
            self.running = False
            self.on_pill("", None, None, False)
            self.on_status(f"Reached max steps ({max_steps})", state="idle")


# ---------------------------------------------------------------------------
# Lightweight Native Floating Mini-Bar + Click Highlight Ring (<25 MB RAM)
# ---------------------------------------------------------------------------
class MouseAgentHUD:
    BG = "#0f172a"
    SURFACE = "#1e293b"
    BORDER = "#334155"
    TEXT = "#f8fafc"
    MUTED = "#94a3b8"
    ACCENT = "#22d3ee"
    GREEN = "#22c55e"
    AMBER = "#f59e0b"
    RED = "#ef4444"
    KEY_COLOR = "#010203"

    def __init__(self, agent: FastMouseAgent, bridge: NativeDesktopBridge, owns_engine=None):
        self.agent = agent
        self.bridge = bridge
        self.owns_engine = owns_engine
        self.root = tk.Tk()
        self.root.title("Strata Mouse Agent")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.94)
        self.root.configure(bg=self.BORDER)

        sw, _sh = bridge.get_screen_size()
        w, h = 700, 68
        x = max(20, (sw - w) // 2)
        y = 14
        self.root.geometry(f"{w}x{h}+{x}+{y}")

        self._drag_off = (0, 0)
        self._build_bar()
        self._build_overlays()

        self.root.update_idletasks()
        # Exclude HUD & overlays from Windows screen capture / OCR (WDA_EXCLUDEFROMCAPTURE)!
        self._apply_capture_exclusion()

        self.hotkey = GlobalStopHotkey(self._on_global_stop)
        self.hotkey.start()
        # Pre-warm static system prompt into KV cache while user types their first goal!
        self.agent.prewarm_system_cache()

    def _apply_capture_exclusion(self):
        try:
            self.bridge.exclude_hwnd_from_capture(self.root.winfo_id(), clickthrough=False)
            self.bridge.exclude_hwnd_from_capture(self.ring_win.winfo_id(), clickthrough=True)
            self.bridge.exclude_hwnd_from_capture(self.pill_win.winfo_id(), clickthrough=True)
        except Exception:
            pass

    def _build_bar(self):
        inner = tk.Frame(self.root, bg=self.BG, padx=8, pady=5)
        inner.pack(fill="both", expand=True, padx=1, pady=1)

        top = tk.Frame(inner, bg=self.BG)
        top.pack(fill="x")

        grip = tk.Label(top, text="⚡ STRATA", bg=self.BG, fg=self.ACCENT, font=("Segoe UI", 9, "bold"), cursor="fleur")
        grip.pack(side="left", padx=(0, 8))
        grip.bind("<Button-1>", self._start_drag)
        grip.bind("<B1-Motion>", self._do_drag)

        self.entry = tk.Entry(
            top,
            bg=self.SURFACE,
            fg=self.TEXT,
            insertbackground=self.ACCENT,
            relief="flat",
            font=("Segoe UI", 10),
            width=42,
        )
        self.entry.pack(side="left", fill="x", expand=True, ipady=3, padx=(0, 6))
        self.entry.insert(0, "")
        self.entry.bind("<Return>", lambda _e: self._on_run())

        self.run_btn = tk.Button(
            top, text="▶ Run", command=self._on_run, bg=self.GREEN, fg="#052e16",
            activebackground="#4ade80", relief="flat", font=("Segoe UI", 9, "bold"), padx=9, pady=1, cursor="hand2"
        )
        self.run_btn.pack(side="left", padx=2)

        self.pause_btn = tk.Button(
            top, text="⏸", command=self._on_pause_toggle, bg=self.SURFACE, fg=self.AMBER,
            activebackground="#334155", relief="flat", font=("Segoe UI", 9, "bold"), padx=7, pady=1, cursor="hand2"
        )
        self.pause_btn.pack(side="left", padx=2)

        self.stop_btn = tk.Button(
            top, text="■", command=self._on_stop, bg=self.SURFACE, fg=self.RED,
            activebackground="#334155", relief="flat", font=("Segoe UI", 9, "bold"), padx=7, pady=1, cursor="hand2"
        )
        self.stop_btn.pack(side="left", padx=2)

        self.ocr_var = tk.BooleanVar(value=self.agent.use_ocr)
        self.ocr_btn = tk.Button(
            top, text="UIA+OCR", command=self._toggle_ocr, bg=self.SURFACE, fg=self.ACCENT,
            activebackground="#334155", relief="flat", font=("Segoe UI", 8, "bold"), padx=6, pady=2, cursor="hand2"
        )
        self.ocr_btn.pack(side="left", padx=2)

        close_btn = tk.Button(
            top, text="✕", command=self._on_quit, bg=self.BG, fg=self.MUTED,
            activebackground=self.RED, activeforeground=self.TEXT, relief="flat", font=("Segoe UI", 9), padx=5, cursor="hand2"
        )
        close_btn.pack(side="right", padx=(4, 0))

        bottom = tk.Frame(inner, bg=self.BG)
        bottom.pack(fill="x", pady=(3, 0))
        self.status_lbl = tk.Label(
            bottom,
            text="Ready · Move mouse to auto-pause · Ctrl+Shift+X emergency stop",
            bg=self.BG, fg=self.MUTED, font=("Segoe UI", 8), anchor="w"
        )
        self.status_lbl.pack(side="left", fill="x", expand=True)

    def _build_overlays(self):
        # 1. Click highlight ripple ring (click-through, invisible to capture)
        self.ring_win = tk.Toplevel(self.root)
        self.ring_win.overrideredirect(True)
        self.ring_win.attributes("-topmost", True)
        self.ring_win.attributes("-transparentcolor", self.KEY_COLOR)
        self.ring_win.configure(bg=self.KEY_COLOR)
        self.ring_canvas = tk.Canvas(self.ring_win, width=64, height=64, bg=self.KEY_COLOR, highlightthickness=0)
        self.ring_canvas.pack()
        self.ring_win.withdraw()

        # 2. Tiny floating cursor status pill (click-through, invisible to capture)
        self.pill_win = tk.Toplevel(self.root)
        self.pill_win.overrideredirect(True)
        self.pill_win.attributes("-topmost", True)
        self.pill_win.attributes("-alpha", 0.88)
        self.pill_win.configure(bg=self.ACCENT)
        self.pill_lbl = tk.Label(
            self.pill_win, text="", bg=self.BG, fg=self.TEXT,
            font=("Segoe UI", 8, "bold"), padx=6, pady=2
        )
        self.pill_lbl.pack(padx=1, pady=1)
        self.pill_win.withdraw()

    def _start_drag(self, ev):
        self._drag_off = (ev.x, ev.y)

    def _do_drag(self, ev):
        nx = self.root.winfo_x() + ev.x - self._drag_off[0]
        ny = self.root.winfo_y() + ev.y - self._drag_off[1]
        self.root.geometry(f"+{nx}+{ny}")

    def _toggle_ocr(self):
        self.agent.use_ocr = not self.agent.use_ocr
        self.ocr_btn.configure(
            text="UIA+OCR" if self.agent.use_ocr else "UIA Fast",
            fg=self.ACCENT if self.agent.use_ocr else self.GREEN,
        )

    def _on_run(self):
        goal = self.entry.get().strip()
        if not goal:
            return
        # Return focus cleanly to the underlying window before acting
        self.root.lower()
        self.root.after(40, lambda: self.root.attributes("-topmost", True))
        self.agent.start_task(goal)

    def _on_pause_toggle(self):
        if not self.agent.running:
            return
        if self.agent.paused:
            self.agent.resume()
            self.pause_btn.configure(text="⏸")
        else:
            self.agent.pause("Paused by user")
            self.pause_btn.configure(text="▶")

    def _on_stop(self):
        self.agent.stop("Stopped")
        self.pause_btn.configure(text="⏸")

    def _on_global_stop(self):
        self.root.after(0, lambda: self.agent.stop("Emergency stop (Ctrl+Shift+X)"))

    def _on_quit(self):
        self.agent.stop("Closing…")
        self.hotkey.stop()
        self.bridge.close()
        if self.owns_engine is not None:
            try:
                self.owns_engine.shutdown_all()
            except Exception:
                pass
        self.root.destroy()

    # Thread-safe UI callbacks
    def set_status(self, text: str, state: str = "idle"):
        color = {
            "running": self.ACCENT,
            "paused": self.AMBER,
            "done": self.GREEN,
            "error": self.RED,
        }.get(state, self.MUTED)

        def _u():
            self.status_lbl.configure(text=text, fg=color)
            self.pause_btn.configure(text="▶" if state == "paused" else "⏸")

        try:
            self.root.after(0, _u)
        except Exception:
            pass

    def show_click_fx(self, x: int, y: int, button: int = 0):
        color = self.AMBER if button == 1 else self.ACCENT

        def _animate(step: int = 0):
            if step == 0:
                self.ring_win.geometry(f"64x64+{x - 32}+{y - 32}")
                self.ring_win.deiconify()
                self._apply_capture_exclusion()
            self.ring_canvas.delete("all")
            if step >= 6:
                self.ring_win.withdraw()
                return
            r = 8 + step * 4
            w = max(1, 4 - step // 2)
            self.ring_canvas.create_oval(32 - r, 32 - r, 32 + r, 32 + r, outline=color, width=w)
            self.root.after(35, lambda: _animate(step + 1))

        try:
            self.root.after(0, _animate)
        except Exception:
            pass

    def show_pill(self, text: str, x: int | None = None, y: int | None = None, visible: bool = True):
        def _u():
            if not visible or not text:
                self.pill_win.withdraw()
                return
            self.pill_lbl.configure(text=text)
            if x is not None and y is not None:
                self.pill_win.geometry(f"+{x + 22}+{y + 22}")
            self.pill_win.deiconify()
            self._apply_capture_exclusion()

        try:
            self.root.after(0, _u)
        except Exception:
            pass

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_quit)
        self.root.mainloop()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def load_engine_connection(config_path: str = core.DEFAULT_CONFIG_PATH) -> tuple[str, str, str]:
    api_key = "strata-local"
    alias = "lfm2.5-24b-a2b-heretic"
    if os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            api_key = str(cfg.get("api_key") or api_key)
            raw_alias = str(cfg.get("alias") or alias)
            if raw_alias and raw_alias.lower() != "auto":
                alias = raw_alias.split(",", 1)[0].strip()
        except Exception:
            pass
    return "http://127.0.0.1:8080", api_key, alias


def main():
    ap = argparse.ArgumentParser(description="Strata Fast Mouse Agent (<0.2s UIA + WinRT OCR)")
    ap.add_argument("--url", default="", help="Engine base URL (default: http://127.0.0.1:8080)")
    ap.add_argument("--api-key", default="", help="Engine API key")
    ap.add_argument("--model", default="", help="Model alias")
    ap.add_argument("--no-ocr", action="store_true", help="UIA-only mode (~25ms)")
    ap.add_argument("--auto-start", action="store_true", help="Auto-start local Basalt/llama engine if offline")
    ap.add_argument("--task", default="", help="Run a single task headlessly in CLI mode")
    args = ap.parse_args()

    def_url, def_key, def_alias = load_engine_connection()
    base_url = (args.url or def_url).rstrip("/")
    api_key = args.api_key or def_key
    alias = args.model or def_alias

    owned_engine = None
    if args.auto_start:
        h = core.fetch_json(f"{base_url}/health", api_key, timeout=0.6)
        if not (h and h.get("status") == "ok"):
            print("[MouseAgent] Engine offline — starting local Strata engine...", flush=True)
            eng = core.EngineController()
            eng.start(save=False)
            if eng.wait_healthy(timeout_s=45):
                owned_engine = eng
                alias = eng.active_alias
                api_key = eng.api_key
                print(f"[MouseAgent] Engine online ({alias}).", flush=True)
            else:
                eng.shutdown_all()
                print("[MouseAgent] Warning: local engine did not start; continuing anyway.", flush=True)

    bridge = NativeDesktopBridge()
    if args.task:
        # Headless CLI mode
        agent = FastMouseAgent(
            bridge,
            base_url=base_url,
            api_key=api_key,
            model_alias=alias,
            use_ocr=not args.no_ocr,
            on_status=lambda txt, state="": print(f"[{state or 'info'}] {txt}", flush=True),
        )
        hk = GlobalStopHotkey(lambda: agent.stop("Emergency stop (Ctrl+Shift+X)"))
        hk.start()
        try:
            agent.start_task(args.task)
            while agent.running:
                time.sleep(0.1)
        finally:
            hk.stop()
            bridge.close()
            if owned_engine:
                owned_engine.shutdown_all()
        return

    if tk is None:
        print("tkinter is required for the floating mini-bar. Use --task '...' for CLI mode.")
        sys.exit(1)

    hud_holder: list[MouseAgentHUD] = []
    agent = FastMouseAgent(
        bridge,
        base_url=base_url,
        api_key=api_key,
        model_alias=alias,
        use_ocr=not args.no_ocr,
        on_status=lambda t, state="idle": hud_holder[0].set_status(t, state) if hud_holder else None,
        on_click_fx=lambda x, y, b=0: hud_holder[0].show_click_fx(x, y, b) if hud_holder else None,
        on_pill=lambda t, x=None, y=None, v=True: hud_holder[0].show_pill(t, x, y, v) if hud_holder else None,
    )
    hud = MouseAgentHUD(agent, bridge, owns_engine=owned_engine)
    hud_holder.append(hud)
    hud.run()


if __name__ == "__main__":
    main()
