"""
Unit & portability tests for Strata Fast Mouse Agent (strata_mouse.py).
Pure stdlib — runs cleanly on Windows, Linux, and macOS.
"""

from __future__ import annotations

import os
import re
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import strata_mouse as sm


class TestMouseActionParser(unittest.TestCase):
    def test_click_variants(self):
        a1 = sm.parse_mouse_action("C 12")
        self.assertEqual((a1.kind, a1.args), ("C", {"id": 12}))
        a2 = sm.parse_mouse_action("DC #7")
        self.assertEqual((a2.kind, a2.args), ("DC", {"id": 7}))
        a3 = sm.parse_mouse_action("RC 3")
        self.assertEqual((a3.kind, a3.args), ("RC", {"id": 3}))
        a4 = sm.parse_mouse_action("XY 640, 420")
        self.assertEqual((a4.kind, a4.args), ("XY", {"x": 640, "y": 420}))
        a5 = sm.parse_mouse_action("RXY 100 200")
        self.assertEqual((a5.kind, a5.args), ("RXY", {"x": 100, "y": 200}))

    def test_type_keys_scroll_drag_wait_done(self):
        t1 = sm.parse_mouse_action('T+ #4 "youtube.com"')
        self.assertEqual((t1.kind, t1.args), ("T+", {"id": 4, "text": "youtube.com"}))
        t2 = sm.parse_mouse_action("T 9 مرحبا بالعالم")
        self.assertEqual((t2.kind, t2.args), ("T", {"id": 9, "text": "مرحبا بالعالم"}))
        t3 = sm.parse_mouse_action("TYPE hello world")
        self.assertEqual((t3.kind, t3.args), ("TYPE", {"text": "hello world"}))
        k1 = sm.parse_mouse_action("ACTION: K ctrl+shift+t")
        self.assertEqual((k1.kind, k1.args), ("K", {"combo": "ctrl+shift+t"}))
        self.assertEqual(sm.parse_key_combo_vks("ctrl+shift+t"), [0x11, 0x10, ord("T")])
        s1 = sm.parse_mouse_action("S down 6")
        self.assertEqual((s1.kind, s1.args), ("S", {"dir": "down", "amount": 6}))
        d1 = sm.parse_mouse_action("DRAG 10 20 300 400")
        self.assertEqual((d1.kind, d1.args), ("DRAG", {"x1": 10, "y1": 20, "x2": 300, "y2": 400}))
        w1 = sm.parse_mouse_action("W 1.2")
        self.assertEqual((w1.kind, w1.args), ("W", {"sec": 1.2}))
        dn = sm.parse_mouse_action("DONE Opened YouTube")
        self.assertEqual((dn.kind, dn.args), ("DONE", {"msg": "Opened YouTube"}))
        lfm = sm.parse_mouse_action("<|tool_call_start|>[T+ 1 github.com']<|tool_call_end|>")
        self.assertEqual((lfm.kind, lfm.args), ("T+", {"id": 1, "text": "github.com'"}))
        lfm2 = sm.parse_mouse_action("<|tool_call_start|>[C 4]<|tool_call_end|>")
        self.assertEqual((lfm2.kind, lfm2.args), ("C", {"id": 4}))


class TestMergeAndDelta(unittest.TestCase):
    def test_merge_deduplicates_overlapping_ocr(self):
        uia = [
            ["BTN", "Play", "", 500, 300, 80, 30],
            ["TXT", "Search", "", 400, 60, 240, 28],
        ]
        ocr = [
            ["Play", 504, 302, 42, 20],       # overlaps UIA #1 -> deduplicated
            ["Settings", 900, 120, 70, 20],   # unique -> kept as OCR
        ]
        elems = sm.merge_uia_and_ocr(uia, ocr)
        self.assertEqual(len(elems), 3)
        self.assertEqual([e.eid for e in elems], [1, 2, 3])
        self.assertEqual([e.tag for e in elems], ["BTN", "TXT", "OCR"])
        self.assertEqual(elems[2].label, "Settings")

    def test_delta_detects_unchanged_and_window_switch(self):
        e1 = sm.merge_uia_and_ocr([["BTN", "Play", "", 500, 300, 80, 30]], [])
        s1 = sm.ScreenState(proc="app.exe", title="Main", cursor=(100, 100), elements=e1)
        s2 = sm.ScreenState(proc="app.exe", title="Main", cursor=(500, 300), elements=e1)
        txt1, chg1 = sm.format_screen_delta(None, s1)
        self.assertTrue(chg1)
        self.assertIn('#1 BTN "Play"', txt1)

        txt2, chg2 = sm.format_screen_delta(s1, s2)
        self.assertFalse(chg2)
        self.assertIn("UNCHANGED", txt2)


class TestMouseAgentPortability(unittest.TestCase):
    def test_no_hardcoded_user_paths_or_secrets(self):
        patterns = [
            re.compile(r"(?i)[a-z]:[\\/]+users[\\/]+[a-z0-9._-]+"),
            re.compile(r"(?i)\b[d-z]:[\\/]+llm\b"),
            re.compile(r"(?i)my-local-" + r"secret-key"),
        ]
        for rel in (
            "strata_mouse.py",
            "start-mouse-agent.bat",
            "build-vision.bat",
            os.path.join("mouse_agent", "vision_native.cpp"),
            os.path.join("mouse_agent", "ocr_worker.cs"),
        ):
            full = os.path.join(PROJECT_ROOT, rel)
            self.assertTrue(os.path.isfile(full), f"Missing {rel}")
            with open(full, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            for pat in patterns:
                m = pat.search(content)
                self.assertIsNone(m, f"Found hardcoded path/secret {m.group(0)!r} in {rel}" if m else "")


if __name__ == "__main__":
    unittest.main()
