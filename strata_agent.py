"""
strata_agent.py — Strata Night-Builder: Autonomous, Low-Context, Anti-Stuck
Overnight Coding Agent for local llama.cpp / OpenAI-compatible servers.

Pure Python stdlib (zero external pip dependencies).

Key Anti-Stuck Mechanisms:
1. Atomic Task-Queue + Fresh Context Reset per Task (flat ~1.5K-5K token footprint).
2. Universal 4-Layer Tool Parser (OpenAI tool_calls, LFM2 <|tool_call_start|>,
   XML <tool_call>/<action>, and fenced JSON) + argument alias normalization.
3. Fuzzy Indentation-Tolerant patch_file + immediate Python/JSON syntax checks.
4. Fingerprinted Loop & Repetition Breaker (blocks consecutive identical calls).
5. Non-Interactive Sandboxed run_cmd with Kill-Tree Timeouts (never hangs on servers).
6. 3-Stage Escalation Ladder (Retry -> Diagnostic Post-Mortem -> Pivot -> Safe Skip).
7. Automatic Git Checkpoints & Safe Rollback to last passing task.
8. Engine Watchdog + Atomic Disk State Resume + MORNING_REPORT.md.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
from collections import deque

IS_WINDOWS = os.name == "nt"
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WORKSPACE_REL = "./projects/night-app"
LAST_WORKSPACE_PTR = os.path.join(PROJECT_ROOT, ".strata-cache", "last-agent-workspace.txt")

SKIP_DIRS = {
    ".git",
    ".strata-agent",
    ".strata-cache",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".pytest_cache",
    "dist",
    "build",
}
SKIP_EXTS = {".gguf", ".bin", ".safetensors", ".pyc", ".pyo", ".exe", ".dll", ".so", ".dylib", ".zip", ".rar", ".7z"}

# Static system prompt (~340 tokens) kept byte-identical across every worker call
# so llama-server's KV prefix cache + -cdisk hits at ~0s prefill.
WORKER_SYSTEM_PROMPT = (
    "You are Strata Night-Builder, a fast autonomous coding agent working inside a local project workspace.\n"
    "Rules:\n"
    "1. Call ONE or MORE tools each turn to inspect, write, patch, or verify code.\n"
    "2. Prefer patch_file for small edits and write_file for new or rewritten files.\n"
    "3. Keep code clean, self-contained, and prefer standard library when possible.\n"
    "4. Never run blocking long-lived servers (like `python app.py` or `npm start`) directly in run_cmd; "
    "test them with short scripts or unit tests instead.\n"
    "5. After implementing the current task and verifying with run_cmd (or if existing files already satisfy the task and pass verification), call task_done(summary=...).\n"
    "6. Never repeat the exact same failing action twice; read the error and change approach."
)

ARCHITECT_SYSTEM_PROMPT = (
    "You are a concise software architect. Break the user's goal into an ordered list of "
    "small, atomic, verifiable coding tasks (between 1 and the requested max_tasks). "
    "Group cohesive functions in the same file into one task rather than splitting every single function. "
    "Respond ONLY with a valid JSON array of objects, each having keys: "
    '"title" (short string), "description" (clear actionable details & filenames), '
    'and "verify_cmd" (short shell command to verify that task, or "" if none yet).'
)

AGENT_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"subdir": {"type": "string", "description": "Relative subdirectory (default '.')"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read numbered lines of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with UTF-8 content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "patch_file",
            "description": "Replace a target snippet in an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "search": {"type": "string"},
                    "replace": {"type": "string"},
                },
                "required": ["path", "search", "replace"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cmd",
            "description": "Run a non-interactive shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task_done",
            "description": "Mark the current task finished and trigger verification.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]

TOOL_PARAM_ORDER = {
    "list_files": ["subdir"],
    "read_file": ["path", "start_line", "end_line"],
    "write_file": ["path", "content"],
    "patch_file": ["path", "search", "replace"],
    "run_cmd": ["command", "timeout"],
    "task_done": ["summary"],
}

ARG_ALIASES = {
    "file": "path",
    "filename": "path",
    "file_path": "path",
    "filepath": "path",
    "code": "content",
    "text": "content",
    "body": "content",
    "cmd": "command",
    "shell": "command",
    "old": "search",
    "old_text": "search",
    "target": "search",
    "find": "search",
    "new": "replace",
    "new_text": "replace",
    "replacement": "replace",
    "dir": "subdir",
    "directory": "subdir",
    "folder": "subdir",
    "msg": "summary",
    "message": "summary",
    "result": "summary",
}


# ---------------------------------------------------------------------------
# Workspace Safety, Desktop Auto-Resolution, Syntax Validation & Git Checkpoints
# ---------------------------------------------------------------------------
def get_user_desktop_dir() -> str:
    home = os.path.expanduser("~")
    for cand in (
        os.path.join(home, "Desktop"),
        os.path.join(home, "OneDrive", "Desktop"),
    ):
        if os.path.isdir(cand):
            return os.path.abspath(cand)
    return os.path.abspath(os.path.join(home, "Desktop"))


def resolve_requested_workspace(
    workspace: str,
    goal: str = "",
    base_root: str = PROJECT_ROOT,
    desktop_dir: str | None = None,
) -> str:
    """Resolve target workspace relative to PROJECT_ROOT and honor explicit Desktop goals when default is untouched."""
    raw_ws = str(workspace or "").strip()
    norm_ws = raw_ws.replace("\\", "/").rstrip("/")
    is_default = norm_ws in ("", ".", "./projects/night-app", "projects/night-app")

    if is_default and goal:
        desk = os.path.abspath(desktop_dir) if desktop_dir else get_user_desktop_dir()
        m_after = re.search(
            r"\bdes[ck]top\b[^.\n]{0,50}?\b(?:name|named|called)\s+['\"]?([a-zA-Z0-9._-]+)",
            goal,
            re.IGNORECASE,
        )
        m_before = re.search(
            r"\b(?:folder|directory|dir|project)\s+(?:name|named|called\s+)?['\"]?([a-zA-Z0-9._-]+)['\"]?\s+(?:in|on|at|to)\s+(?:the\s+|my\s+)?des[ck]top\b",
            goal,
            re.IGNORECASE,
        )
        folder_name = (m_after.group(1) if m_after else (m_before.group(1) if m_before else "")).strip("._- ")
        if folder_name:
            return os.path.abspath(os.path.join(desk, folder_name))
        if re.search(r"\b(?:in|on|to)\s+(?:the\s+|my\s+)?des[ck]top\b", goal, re.IGNORECASE):
            return os.path.abspath(os.path.join(desk, "night-app"))

    if not raw_ws:
        raw_ws = DEFAULT_WORKSPACE_REL
    expanded = os.path.expandvars(os.path.expanduser(raw_ws))
    if os.path.isabs(expanded):
        return os.path.abspath(expanded)
    return os.path.abspath(os.path.join(base_root or PROJECT_ROOT, expanded))


def resolve_safe_path(workspace: str, rel_path: str) -> str:
    ws = os.path.abspath(workspace)
    cleaned = str(rel_path or "").strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("Empty path")

    expanded = os.path.expandvars(os.path.expanduser(cleaned))
    candidate = ""

    # Case A: Absolute path (after ~ / %VAR% expansion)
    if os.path.isabs(expanded) or re.match(r"^[a-zA-Z]:/", cleaned) or cleaned.startswith("/"):
        cand_abs = os.path.abspath(expanded)
        if cand_abs == ws or cand_abs.startswith(ws + os.sep):
            candidate = cand_abs
        else:
            # Self-heal model paths like /home/user/Desktop/<ws_name>/index.html -> <ws>/index.html
            ws_name = os.path.basename(ws).lower()
            parts = [p for p in cleaned.split("/") if p]
            low_parts = [p.lower() for p in parts]
            if ws_name and ws_name in low_parts:
                idx = len(low_parts) - 1 - low_parts[::-1].index(ws_name)
                tail = "/".join(parts[idx + 1 :])
                candidate = os.path.abspath(os.path.join(ws, tail)) if tail else ws
            else:
                suggested = os.path.basename(cleaned.rstrip("/")) or "index.html"
                raise ValueError(
                    f"Path {rel_path!r} is outside the active workspace ({ws}). "
                    f"This workspace IS already your target project folder — write using a relative path like {suggested!r}."
                )
    else:
        # Case B: Relative path (also strip leading 'Desktop/<ws_name>/' if model echoed it)
        ws_name = os.path.basename(ws).lower()
        parts = [p for p in cleaned.split("/") if p]
        if len(parts) >= 2 and parts[0].lower() in ("desktop", "desctop") and parts[1].lower() == ws_name:
            cleaned = "/".join(parts[2:]) or "."
        candidate = os.path.abspath(os.path.join(ws, cleaned))

    if candidate != ws and not candidate.startswith(ws + os.sep):
        suggested = os.path.basename(cleaned.rstrip("/")) or "index.html"
        raise ValueError(
            f"Path {rel_path!r} is outside the active workspace ({ws}). "
            f"This workspace IS already your target project folder — write using a relative path like {suggested!r}."
        )
    rel = os.path.relpath(candidate, ws).replace("\\", "/")
    if ".git" in rel.split("/"):
        raise ValueError("Refusing to modify .git internals")
    return candidate


def list_user_files(workspace: str) -> list[str]:
    """Return sorted relative paths of actual user project files (excluding agent/git bookkeeping)."""
    ws = os.path.abspath(workspace)
    if not os.path.isdir(ws):
        return []
    out: list[str] = []
    for cur, dirs, files in os.walk(ws):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for fn in sorted(files):
            if fn in (".gitignore", "MORNING_REPORT.md"):
                continue
            if os.path.splitext(fn)[1].lower() in SKIP_EXTS:
                continue
            rel = os.path.relpath(os.path.join(cur, fn), ws).replace("\\", "/")
            out.append(rel)
            if len(out) >= 200:
                return out
    return out


def validate_file_syntax(full_path: str) -> str | None:
    """Return error string if .py/.json has syntax error or web/code file is empty, else None."""
    ext = os.path.splitext(full_path)[1].lower()
    try:
        with open(full_path, "r", encoding="utf-8", errors="replace") as f:
            src = f.read()
    except Exception as e:
        return f"Unreadable file: {e}"
    if ext in (".py", ".json", ".html", ".htm", ".css", ".js", ".ts") and not src.strip():
        return f"File {os.path.basename(full_path)} is empty"
    if ext == ".py":
        try:
            ast.parse(src, filename=os.path.basename(full_path))
        except SyntaxError as e:
            return f"Python SyntaxError at line {e.lineno}: {e.msg}"
    elif ext == ".json":
        try:
            json.loads(src)
        except Exception as e:
            return f"JSON parse error: {e}"
    return None


def _run_git(workspace: str, args: list[str], timeout: int = 15) -> tuple[int, str]:
    if not shutil.which("git"):
        return 127, "git not found"
    try:
        r = subprocess.run(
            ["git", *args],
            cwd=workspace,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return r.returncode, (r.stdout or "").strip()
    except Exception as e:
        return 1, str(e)


def ensure_git_repo(workspace: str) -> bool:
    if not shutil.which("git"):
        return False
    os.makedirs(workspace, exist_ok=True)
    if not os.path.isdir(os.path.join(workspace, ".git")):
        rc, _ = _run_git(workspace, ["init"])
        if rc != 0:
            return False
    # Ensure local git user identity exists so commits never fail
    rc_n, out_n = _run_git(workspace, ["config", "user.name"])
    if rc_n != 0 or not out_n:
        _run_git(workspace, ["config", "user.name", "Strata Night-Builder"])
    rc_e, out_e = _run_git(workspace, ["config", "user.email"])
    if rc_e != 0 or not out_e:
        _run_git(workspace, ["config", "user.email", "strata-agent@localhost"])

    gi = os.path.join(workspace, ".gitignore")
    if not os.path.isfile(gi):
        try:
            with open(gi, "w", encoding="utf-8") as f:
                f.write("__pycache__/\n*.py[cod]\n.venv/\nvenv/\nnode_modules/\n.strata-agent/\nMORNING_REPORT.md\n")
        except Exception:
            pass
    # Create initial commit if repo has no HEAD yet
    rc_h, _ = _run_git(workspace, ["rev-parse", "--verify", "HEAD"])
    if rc_h != 0:
        _run_git(workspace, ["add", "-A"])
        _run_git(workspace, ["commit", "--allow-empty", "-m", "strata-agent: initial workspace checkpoint"])
    return True


def git_commit_checkpoint(workspace: str, message: str) -> str | None:
    if not os.path.isdir(os.path.join(workspace, ".git")):
        return None
    _run_git(workspace, ["add", "-A"])
    rc_s, status = _run_git(workspace, ["status", "--porcelain"])
    if rc_s != 0 or not status:
        return None
    safe_msg = re.sub(r"[\r\n]+", " ", message).strip()[:120]
    rc_c, _ = _run_git(workspace, ["commit", "-m", f"strata-agent: {safe_msg}"])
    if rc_c != 0:
        return None
    rc_h, h = _run_git(workspace, ["rev-parse", "--short", "HEAD"])
    return h.strip() if rc_h == 0 else "committed"


def git_rollback_to_head(workspace: str) -> bool:
    if not os.path.isdir(os.path.join(workspace, ".git")):
        return False
    rc1, _ = _run_git(workspace, ["checkout", "--", "."])
    rc2, _ = _run_git(workspace, ["clean", "-fd", "-e", ".strata-agent", "-e", "MORNING_REPORT.md"])
    return rc1 == 0 and rc2 == 0


# ---------------------------------------------------------------------------
# Surgical Workspace Tools
# ---------------------------------------------------------------------------
def tool_list_files(workspace: str, subdir: str = ".") -> str:
    root = resolve_safe_path(workspace, subdir or ".")
    if not os.path.isdir(root):
        return f"[ERROR] Directory not found: {subdir}"
    ws = os.path.abspath(workspace)
    entries: list[str] = []
    for cur, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() in SKIP_EXTS:
                continue
            full = os.path.join(cur, fn)
            rel = os.path.relpath(full, ws).replace("\\", "/")
            try:
                sz = os.path.getsize(full)
                entries.append(f"{rel} ({sz} B)")
            except OSError:
                entries.append(rel)
            if len(entries) >= 200:
                entries.append("... (truncated at 200 files)")
                return "\n".join(entries)
    return "\n".join(entries) if entries else "(empty workspace)"


def tool_read_file(workspace: str, path: str, start_line: int = 1, end_line: int = 200) -> str:
    full = resolve_safe_path(workspace, path)
    if not os.path.isfile(full):
        return f"[ERROR] File not found: {path}"
    try:
        with open(full, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except Exception as e:
        return f"[ERROR] Cannot read {path}: {e}"
    total = len(lines)
    s = max(1, int(start_line or 1))
    e = min(total, max(s, int(end_line or (s + 199))))
    if (e - s + 1) > 250:
        e = s + 249
    out = [f"File: {path} (lines {s}-{e} of {total})"]
    for idx in range(s, e + 1):
        out.append(f"{idx}: {lines[idx - 1].rstrip()}")
    return "\n".join(out)


def tool_write_file(workspace: str, path: str, content: str) -> str:
    full = resolve_safe_path(workspace, path)
    parent = os.path.dirname(full)
    if parent:
        os.makedirs(parent, exist_ok=True)
    text = str(content if content is not None else "")
    with open(full, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    n_lines = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
    syn_err = validate_file_syntax(full)
    if syn_err:
        return f"Wrote {path} ({n_lines} lines). [SYNTAX WARNING] {syn_err} — fix this before finishing."
    return f"Wrote {path} ({n_lines} lines). Syntax OK."


def _fuzzy_patch_lines(orig: str, search: str, replace: str) -> str | None:
    """Whitespace-trailing and relative-indentation tolerant line block replacement."""
    orig_lines = orig.splitlines(keepends=True)
    search_lines = search.splitlines()
    if not search_lines:
        return None

    # Strip leading/trailing blank lines from search for matching
    norm_search = [ln.strip() for ln in search_lines]
    n = len(norm_search)
    if n > len(orig_lines):
        return None

    for i in range(len(orig_lines) - n + 1):
        window = [orig_lines[i + j].strip() for j in range(n)]
        if window == norm_search:
            # Preserve base indentation delta from the first non-empty line
            orig_indent = ""
            search_indent = ""
            for j in range(n):
                if orig_lines[i + j].strip():
                    orig_indent = orig_lines[i + j][: len(orig_lines[i + j]) - len(orig_lines[i + j].lstrip())]
                    search_indent = search_lines[j][: len(search_lines[j]) - len(search_lines[j].lstrip())]
                    break
            rep_lines = replace.splitlines(keepends=True)
            if replace and not replace.endswith("\n") and orig_lines[i + n - 1].endswith("\n"):
                rep_lines[-1] = rep_lines[-1] + "\n"
            adjusted: list[str] = []
            for rl in rep_lines:
                if rl.strip() and search_indent != orig_indent:
                    if search_indent and rl.startswith(search_indent):
                        rl = orig_indent + rl[len(search_indent):]
                    elif not search_indent and orig_indent:
                        rl = orig_indent + rl
                adjusted.append(rl)
            return "".join(orig_lines[:i]) + "".join(adjusted) + "".join(orig_lines[i + n:])
    return None


def tool_patch_file(workspace: str, path: str, search: str, replace: str) -> str:
    full = resolve_safe_path(workspace, path)
    if not os.path.isfile(full):
        return f"[ERROR] File not found: {path}. Use write_file to create it."
    with open(full, "r", encoding="utf-8", errors="replace") as f:
        orig = f.read()

    if not search:
        return "[ERROR] Empty search string. Provide exact lines to replace or use write_file."

    updated: str | None = None
    mode = "exact"
    if search in orig:
        updated = orig.replace(search, replace, 1)
    else:
        updated = _fuzzy_patch_lines(orig, search, replace)
        mode = "fuzzy-indent"

    if updated is None:
        # Return the closest 20 numbered lines so the model fixes it immediately without guessing
        lines = orig.splitlines()
        s_lines = search.splitlines()
        win = max(1, min(len(lines), max(len(s_lines), 8)))
        best_i, best_ratio = 0, -1.0
        target_joined = "\n".join(ln.strip() for ln in s_lines)
        for i in range(max(1, len(lines) - win + 1)):
            cand = "\n".join(ln.strip() for ln in lines[i : i + win])
            r = difflib.SequenceMatcher(None, target_joined, cand).ratio()
            if r > best_ratio:
                best_ratio, best_i = r, i
        start_show = max(0, best_i - 3)
        end_show = min(len(lines), best_i + win + 5)
        snippet = "\n".join(f"{idx + 1}: {lines[idx]}" for idx in range(start_show, end_show))
        return (
            f"[ERROR] SEARCH block not found in {path}. Closest lines in file:\n{snippet}\n"
            "Retry patch_file with exact lines from above, or use write_file."
        )

    with open(full, "w", encoding="utf-8", newline="\n") as f:
        f.write(updated)
    syn_err = validate_file_syntax(full)
    if syn_err:
        return f"Patched {path} ({mode}). [SYNTAX WARNING] {syn_err} — fix this before finishing."
    return f"Patched {path} ({mode}). Syntax OK."


def _truncate_output(text: str, max_chars: int = 2800) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2 - 200
    tail = max_chars - head - 60
    return f"{text[:head]}\n... [truncated {len(text) - head - tail} chars] ...\n{text[-tail:]}"


def _kill_process_tree(proc: subprocess.Popen):
    pid = proc.pid
    if IS_WINDOWS:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            return
        except Exception:
            pass
    else:
        try:
            os.killpg(os.getpgid(pid), 9)
            return
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


def tool_run_cmd(workspace: str, command: str, timeout: int = 45) -> tuple[int, str]:
    ws = os.path.abspath(workspace)
    os.makedirs(ws, exist_ok=True)
    eff_timeout = max(1, min(180, int(timeout or 45)))
    env = os.environ.copy()
    env.update({
        "CI": "true",
        "PIP_NO_INPUT": "1",
        "NPM_CONFIG_YES": "true",
        "PYTHONUNBUFFERED": "1",
        "GIT_TERMINAL_PROMPT": "0",
    })
    kwargs: dict = {
        "shell": True,
        "cwd": ws,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": env,
    }
    if IS_WINDOWS:
        kwargs["creationflags"] = 0x00000200  # CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True

    proc = subprocess.Popen(command, **kwargs)
    try:
        out, _ = proc.communicate(timeout=eff_timeout)
        rc = proc.returncode if proc.returncode is not None else 0
        out_s = _truncate_output((out or "").strip())
        return rc, f"Exit code: {rc}\n{out_s}" if out_s else f"Exit code: {rc} (no output)"
    except subprocess.TimeoutExpired as te:
        _kill_process_tree(proc)
        partial = te.output if isinstance(te.output, str) else ""
        try:
            rem, _ = proc.communicate(timeout=2)
            partial += rem or ""
        except Exception:
            pass
        part_s = _truncate_output(partial.strip(), 1200)
        return 124, (
            f"[TIMEOUT after {eff_timeout}s — process tree killed. "
            f"Do not run blocking servers or interactive prompts.]\n{part_s}"
        ).strip()


# ---------------------------------------------------------------------------
# Universal 4-Layer Tool Call Parser + Argument Normalizer
# ---------------------------------------------------------------------------
def _normalize_tool_call(name: str, args: dict) -> tuple[str, dict]:
    tname = str(name or "").strip().lower()
    # Map common model tool-name synonyms
    name_map = {
        "ls": "list_files",
        "list": "list_files",
        "tree": "list_files",
        "read": "read_file",
        "cat": "read_file",
        "write": "write_file",
        "create_file": "write_file",
        "edit": "patch_file",
        "edit_file": "patch_file",
        "replace": "patch_file",
        "bash": "run_cmd",
        "shell": "run_cmd",
        "exec": "run_cmd",
        "run": "run_cmd",
        "run_command": "run_cmd",
        "done": "task_done",
        "finish": "task_done",
        "complete": "task_done",
    }
    tname = name_map.get(tname, tname)
    norm: dict = {}
    for k, v in (args or {}).items():
        lk = str(k).strip().lower()
        # Handle LFM2 wrapping action='write_file' inside action(...)
        if tname == "action" and lk in ("action", "tool", "name"):
            tname = name_map.get(str(v).strip().lower(), str(v).strip().lower())
            continue
        nk = ARG_ALIASES.get(lk, lk)
        norm[nk] = v
    return tname, norm


def _lenient_json_loads(raw: str) -> dict:
    if isinstance(raw, dict):
        return raw
    s = str(raw or "").strip()
    if not s:
        return {}
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else {}
    except Exception:
        pass
    # Repair trailing commas
    s2 = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        v = json.loads(s2)
        return v if isinstance(v, dict) else {}
    except Exception:
        pass
    try:
        v = ast.literal_eval(s2)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def _parse_lfm2_python_calls(expr: str) -> list[tuple[str, dict]]:
    """Safely parse LFM2 Pythonic calls like [write_file(path='a.py', content='x=1\\n')]."""
    out: list[tuple[str, dict]] = []
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except Exception:
        return out
    body = tree.body
    nodes = body.elts if isinstance(body, (ast.List, ast.Tuple)) else [body]
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            fname = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fname = node.func.attr
        else:
            continue
        raw_args: dict = {}
        order = TOOL_PARAM_ORDER.get(fname, [])
        for idx, arg_node in enumerate(node.args):
            try:
                val = ast.literal_eval(arg_node)
                key = order[idx] if idx < len(order) else f"arg{idx}"
                raw_args[key] = val
            except Exception:
                pass
        for kw in node.keywords:
            if kw.arg is None:
                continue
            try:
                raw_args[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                pass
        out.append(_normalize_tool_call(fname, raw_args))
    return out


def parse_agent_actions(message: dict) -> list[tuple[str, dict]]:
    """Extract tool calls from OpenAI tool_calls, LFM2 tags, XML tags, or fenced JSON."""
    actions: list[tuple[str, dict]] = []

    # Layer 1: Standard OpenAI tool_calls
    tcalls = message.get("tool_calls") or []
    if isinstance(tcalls, list) and tcalls:
        for tc in tcalls:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict):
                continue
            name = fn.get("name", "")
            args = _lenient_json_loads(fn.get("arguments", "{}"))
            if name:
                actions.append(_normalize_tool_call(name, args))
        if actions:
            return actions

    content = str(message.get("content") or "")
    if not content.strip():
        return actions

    # Layer 2: LFM2 native <|tool_call_start|>[...]<|tool_call_end|>
    for m in re.finditer(r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>", content, re.DOTALL):
        actions.extend(_parse_lfm2_python_calls(m.group(1)))
    if actions:
        return actions

    # Layer 3a: Qwen / XML <tool_call>{...}</tool_call>
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", content, re.DOTALL):
        obj = _lenient_json_loads(m.group(1))
        name = obj.get("name") or obj.get("tool")
        args = obj.get("arguments") or obj.get("args") or {k: v for k, v in obj.items() if k not in ("name", "tool")}
        if isinstance(args, str):
            args = _lenient_json_loads(args)
        if name:
            actions.append(_normalize_tool_call(name, args))
    if actions:
        return actions

    # Layer 3b: Raw <action tool="..." path="...">body</action>
    for m in re.finditer(r"<action\s+([^>]+)>(.*?)</action>", content, re.DOTALL):
        attrs = dict(re.findall(r'([a-zA-Z0-9_]+)\s*=\s*"([^"]*)"', m.group(1)))
        body = m.group(2)
        if body.startswith("\n"):
            body = body[1:]
        tname = attrs.pop("tool", attrs.pop("name", ""))
        if not tname:
            continue
        if tname == "patch_file" and "<<<<<<< SEARCH" in body and "=======" in body:
            pm = re.search(r"<<<<<<< SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>> REPLACE", body, re.DOTALL)
            if pm:
                attrs["search"] = pm.group(1)
                attrs["replace"] = pm.group(2)
        elif tname in ("write_file", "write"):
            attrs.setdefault("content", body)
        elif tname in ("run_cmd", "bash", "shell"):
            attrs.setdefault("command", body.strip())
        elif tname in ("task_done", "done"):
            attrs.setdefault("summary", body.strip())
        actions.append(_normalize_tool_call(tname, attrs))
    if actions:
        return actions

    # Layer 4: Fenced JSON tool blocks
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL):
        obj = _lenient_json_loads(m.group(1))
        name = obj.get("tool") or obj.get("name")
        if name and name in (
            "list_files", "read_file", "write_file", "patch_file", "run_cmd", "task_done",
            "read", "write", "edit", "bash", "done",
        ):
            args = obj.get("arguments") or obj.get("args") or {k: v for k, v in obj.items() if k not in ("tool", "name")}
            if isinstance(args, str):
                args = _lenient_json_loads(args)
            actions.append(_normalize_tool_call(name, args))
    return actions


# ---------------------------------------------------------------------------
# Sliding Context Compactor & Fingerprinted Loop Breaker
# ---------------------------------------------------------------------------
def compact_messages(messages: list[dict], keep_recent: int = 4) -> list[dict]:
    """Keep system + initial task prompt + most recent turns verbatim; shrink old tool outputs."""
    if len(messages) <= keep_recent + 2:
        return messages
    cutoff = len(messages) - keep_recent
    out: list[dict] = []
    for idx, msg in enumerate(messages):
        if idx < 2 or idx >= cutoff:
            out.append(msg)
            continue
        role = msg.get("role")
        content = str(msg.get("content") or "")
        if role in ("tool", "user") and len(content) > 260:
            first_line = content.splitlines()[0][:180]
            compacted = dict(msg)
            compacted["content"] = f"[compacted earlier step] {first_line} ... ({len(content)} chars)"
            out.append(compacted)
        else:
            out.append(msg)
    return out


def fingerprint_action(tool_name: str, args: dict) -> str:
    payload = json.dumps({"t": tool_name, "a": args}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(payload.encode("utf-8", errors="replace")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# NightAgentController — Autonomous Overnight Orchestrator
# ---------------------------------------------------------------------------
class NightAgentController:
    def __init__(
        self,
        *,
        engine_getter=None,
        engine_url: str = "http://127.0.0.1:8080",
        api_key: str = "strata-local",
        model_alias: str = "local-model",
    ):
        self._engine_getter = engine_getter
        self._fallback_url = engine_url.rstrip("/")
        self._fallback_key = api_key
        self._fallback_alias = model_alias

        self.lock = threading.Lock()
        self.running = False
        self.stop_event = threading.Event()
        self.status = "idle"  # idle | planning | working | verifying | done | stopped | error
        self.workspace = ""
        self.goal = ""
        self.test_cmd = ""
        self.max_tasks = 8
        self.max_steps_per_task = 16
        self.git_enabled = True
        self.tasks: list[dict] = []
        self.current_task_idx = -1
        self.current_attempt = 0
        self.started_at = 0.0
        self.finished_at = 0.0
        self.last_error = ""
        self.report_path = ""
        self.stats = {
            "context_resets": 0,
            "loop_breaks": 0,
            "pivots": 0,
            "rollbacks": 0,
            "commits": 0,
            "tool_calls": 0,
            "engine_recoveries": 0,
        }
        self.events: deque[str] = deque(maxlen=400)
        self._autoload_last_state()

    def _autoload_last_state(self):
        try:
            if not os.path.isfile(LAST_WORKSPACE_PTR):
                return
            with open(LAST_WORKSPACE_PTR, "r", encoding="utf-8") as f:
                ws = f.read().strip()
            if not ws or not os.path.isdir(ws):
                return
            sf = self._state_file(ws)
            if not os.path.isfile(sf):
                return
            with open(sf, "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.workspace = ws
            self.goal = str(saved.get("goal") or "")
            self.test_cmd = str(saved.get("test_cmd") or "")
            self.max_tasks = int(saved.get("max_tasks") or 8)
            self.max_steps_per_task = int(saved.get("max_steps_per_task") or 16)
            self.tasks = list(saved.get("tasks") or [])
            self.stats.update(saved.get("stats") or {})
            st = str(saved.get("status") or "idle")
            if st in ("planning", "working", "verifying"):
                st = "stopped"
            self.status = st
            self.report_path = os.path.join(ws, "MORNING_REPORT.md") if os.path.isfile(os.path.join(ws, "MORNING_REPORT.md")) else ""
            for line in (saved.get("events") or [])[-250:]:
                self.events.append(str(line))
        except Exception:
            pass

    def _log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with self.lock:
            self.events.append(line)

    def _conn_params(self) -> tuple[str, str, str]:
        eng = self._engine_getter() if self._engine_getter else None
        if eng is not None:
            return eng.engine_base_url, eng.api_key, eng.active_alias
        return self._fallback_url, self._fallback_key, self._fallback_alias

    def _check_engine_health(self) -> bool:
        base_url, api_key, _ = self._conn_params()
        parsed = urllib.parse.urlparse(base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8080
        try:
            conn = http.client.HTTPConnection(host, port, timeout=3.0)
            conn.request("GET", "/health", headers={"Authorization": f"Bearer {api_key}"})
            r = conn.getresponse()
            data = json.loads(r.read().decode("utf-8", errors="replace") or "{}")
            conn.close()
            return r.status == 200 and data.get("status") == "ok"
        except Exception:
            return False

    def _ensure_engine_alive(self) -> bool:
        if self._check_engine_health():
            return True
        eng = self._engine_getter() if self._engine_getter else None
        if eng is None:
            return False
        self._log("[WATCHDOG] Local llama-server is offline — auto-restarting engine...")
        with self.lock:
            self.stats["engine_recoveries"] += 1
        eng.start(save=False)
        ok = eng.wait_healthy(timeout_s=90.0)
        self._log("[WATCHDOG] Engine recovered OK." if ok else "[WATCHDOG] Engine failed to recover.")
        return ok

    def _llm_chat(
        self,
        messages: list[dict],
        *,
        use_tools: bool = True,
        max_tokens: int = 1536,
        temperature: float = 0.15,
    ) -> dict:
        if not self._ensure_engine_alive():
            raise RuntimeError("Local LLM engine is not reachable on /health")
        base_url, api_key, model_alias = self._conn_params()
        parsed = urllib.parse.urlparse(base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8080
        payload: dict = {
            "model": model_alias,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if use_tools:
            payload["tools"] = AGENT_TOOLS_SCHEMA
            payload["tool_choice"] = "auto"

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_err: Exception | None = None
        for retry in range(2):
            try:
                conn = http.client.HTTPConnection(host, port, timeout=240)
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body,
                    {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                )
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
                conn.close()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {raw[:300]}")
                data = json.loads(raw)
                return data["choices"][0]["message"]
            except Exception as e:
                last_err = e
                if retry == 0 and not self.stop_event.is_set():
                    self._log(f"[WATCHDOG] LLM call error ({e}) — checking engine & retrying...")
                    self._ensure_engine_alive()
                    time.sleep(1.5)
        raise RuntimeError(f"LLM request failed: {last_err}")

    # ---- Persistence & Morning Report -------------------------------------
    def _state_file(self, workspace: str) -> str:
        return os.path.join(os.path.abspath(workspace), ".strata-agent", "state.json")

    def _save_state_disk(self):
        if not self.workspace:
            return
        sf = self._state_file(self.workspace)
        try:
            os.makedirs(os.path.dirname(sf), exist_ok=True)
            tmp = sf + ".tmp"
            data = {
                "workspace": self.workspace,
                "workspace_files": list_user_files(self.workspace) if (self.workspace and os.path.isdir(self.workspace)) else [],
                "desktop_dir": get_user_desktop_dir(),
                "goal": self.goal,
                "test_cmd": self.test_cmd,
                "max_tasks": self.max_tasks,
                "max_steps_per_task": self.max_steps_per_task,
                "status": self.status,
                "tasks": self.tasks,
                "stats": self.stats,
                "events": list(self.events)[-250:],
                "started_at": self.started_at,
                "updated_at": time.time(),
            }
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, sf)
            os.makedirs(os.path.dirname(LAST_WORKSPACE_PTR), exist_ok=True)
            with open(LAST_WORKSPACE_PTR, "w", encoding="utf-8") as pf:
                pf.write(self.workspace)
        except Exception:
            pass

    def _write_morning_report(self):
        if not self.workspace:
            return
        rp = os.path.join(os.path.abspath(self.workspace), "MORNING_REPORT.md")
        self.report_path = rp
        elapsed_m = (time.time() - self.started_at) / 60.0 if self.started_at else 0.0
        done_n = sum(1 for t in self.tasks if t.get("status") == "done")
        blocked_n = sum(1 for t in self.tasks if t.get("status") == "blocked")
        lines = [
            "# Strata Night-Builder — Morning Report",
            "",
            f"- **Status:** `{self.status}`",
            f"- **Goal:** {self.goal}",
            f"- **Tasks Completed:** `{done_n}/{len(self.tasks)}` (Blocked: `{blocked_n}`)",
            f"- **Duration:** `{elapsed_m:.1f} min`",
            f"- **Anti-Stuck Telemetry:** Context Resets `{self.stats['context_resets']}` | "
            f"Loop Breaks `{self.stats['loop_breaks']}` | Pivots `{self.stats['pivots']}` | "
            f"Rollbacks `{self.stats['rollbacks']}` | Git Commits `{self.stats['commits']}`",
            "",
            "## Task Breakdown",
            "",
            "| # | Task | Status | Attempts | Commit | Notes |",
            "| :---: | :--- | :---: | :---: | :---: | :--- |",
        ]
        for idx, t in enumerate(self.tasks, 1):
            notes = str(t.get("notes") or "").replace("\n", " ").replace("|", "/")[:140]
            commit = t.get("commit") or "—"
            lines.append(
                f"| {idx} | {t.get('title','')} | `{t.get('status','pending')}` | "
                f"{t.get('attempts',0)} | `{commit}` | {notes} |"
            )
        lines += ["", "## Workspace Files", "", "```", tool_list_files(self.workspace, "."), "```", ""]
        try:
            with open(rp, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
        except Exception:
            pass

    # ---- Phase 1: Architect Task Decomposition ----------------------------
    def _plan_tasks(self) -> list[dict]:
        tree = tool_list_files(self.workspace, ".")
        user_msg = (
            f"Goal:\n{self.goal}\n\n"
            f"Current workspace files:\n{tree}\n\n"
            f"Global test command (if any): {self.test_cmd or '(none)'}\n"
            f"Create at most {self.max_tasks} concise, ordered, atomic tasks as a JSON array."
        )
        msg = self._llm_chat(
            [
                {"role": "system", "content": ARCHITECT_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            use_tools=False,
            max_tokens=1024,
            temperature=0.1,
        )
        raw = str(msg.get("content") or "").strip()
        cleaned_raw = re.sub(r",\s*([}\]])", r"\1", raw)
        decoder = json.JSONDecoder()
        parsed: list[dict] = []
        for idx_ch, ch in enumerate(cleaned_raw):
            if ch != "[":
                continue
            try:
                arr, _end = decoder.raw_decode(cleaned_raw, idx_ch)
            except Exception:
                continue
            if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                for idx, item in enumerate(arr[: self.max_tasks], 1):
                    if not isinstance(item, dict):
                        continue
                    title = str(item.get("title") or f"Task {idx}").strip()
                    desc = str(item.get("description") or title).strip()
                    vcmd = str(item.get("verify_cmd") or "").strip()
                    parsed.append({
                        "id": idx,
                        "title": title,
                        "description": desc,
                        "verify_cmd": vcmd,
                        "status": "pending",
                        "attempts": 0,
                        "commit": "",
                        "notes": "",
                    })
                if parsed:
                    break

        if not parsed:
            parsed = [{
                "id": 1,
                "title": "Implement & verify goal",
                "description": self.goal,
                "verify_cmd": self.test_cmd,
                "status": "pending",
                "attempts": 0,
                "commit": "",
                "notes": "",
            }]
        return parsed

    # ---- Phase 2: Fresh-Context Anti-Stuck Task Execution -----------------
    def _verify_task(self, task: dict, touched_files: set[str]) -> tuple[bool, str]:
        # 1. Syntax-check every modified .py / .json file
        for rel in sorted(touched_files):
            try:
                full = resolve_safe_path(self.workspace, rel)
            except Exception:
                continue
            if os.path.isfile(full):
                err = validate_file_syntax(full)
                if err:
                    return False, f"Syntax check failed on {rel}: {err}"

        # 2. Run task-specific verify_cmd and/or global test_cmd (deduplicated)
        cmds: list[str] = []
        vcmd = str(task.get("verify_cmd") or "").strip()
        if vcmd:
            cmds.append(vcmd)
        if self.test_cmd and self.test_cmd not in cmds:
            # Only run global test_cmd once tests exist or on final task
            is_last = (self.current_task_idx == len(self.tasks) - 1)
            has_tests = any("test" in f.lower() for f in tool_list_files(self.workspace, ".").splitlines())
            if is_last or has_tests:
                cmds.append(self.test_cmd)

        for cmd in cmds:
            self._log(f"  [VERIFY] Running: {cmd}")
            rc, out = tool_run_cmd(self.workspace, cmd, timeout=60)
            if rc != 0:
                return False, f"Command `{cmd}` failed (rc={rc}):\n{out}"

        # 3. Never mark a task passed on an empty workspace when no verify_cmd/test_cmd ran
        if not cmds and len(list_user_files(self.workspace)) == 0:
            return (
                False,
                "Verification failed: workspace contains 0 project files. "
                "Write files using relative paths inside the workspace (e.g. 'index.html') before calling task_done.",
            )
        return True, "All syntax & verification checks passed."

    def _run_single_attempt(self, task: dict, attempt: int, prev_error: str) -> tuple[bool, str, set[str]]:
        tree = tool_list_files(self.workspace, ".")
        done_summary = "\n".join(
            f"- [DONE] {t['title']}: {t.get('notes', '')[:100]}"
            for t in self.tasks
            if t.get("status") == "done"
        ) or "(none yet)"

        escalation_note = ""
        if attempt == 2 and prev_error:
            escalation_note = (
                f"\n\n[ATTEMPT 2 — DIAGNOSTIC FIX]\nPrevious attempt failed verification with:\n{prev_error}\n"
                "Inspect the failing file lines first and fix the exact root cause cleanly."
            )
        elif attempt >= 3 and prev_error:
            escalation_note = (
                f"\n\n[ATTEMPT {attempt} — SIMPLIFY / PIVOT STRATEGY]\nPrevious attempts failed with:\n{prev_error}\n"
                "Simplify the design, avoid fragile external packages, and rewrite cleanly with standard library so tests pass."
            )

        task_prompt = (
            f"Overall Goal: {self.goal}\n\n"
            f"Active Target Folder: {self.workspace}\n"
            "IMPORTANT: This folder IS already created and selected as your output directory. "
            "Write all files using simple relative paths inside it (e.g. 'index.html', 'style.css', 'script.js'), "
            "NEVER external 'Desktop/...' or 'C:/...' paths.\n\n"
            f"Completed Tasks:\n{done_summary}\n\n"
            f"Workspace Files:\n{tree}\n\n"
            f"CURRENT TASK ({task['id']}/{len(self.tasks)}): {task['title']}\n"
            f"Details: {task['description']}\n"
            f"Verification command: {task.get('verify_cmd') or self.test_cmd or '(syntax & file check)'}"
            f"{escalation_note}"
        )

        messages: list[dict] = [
            {"role": "system", "content": WORKER_SYSTEM_PROMPT},
            {"role": "user", "content": task_prompt},
        ]
        files_before = set(list_user_files(self.workspace))
        touched_files: set[str] = set()
        last_fp = ""
        repeat_count = 0
        no_tool_streak = 0
        done_summary_txt = ""
        finished_signal = False
        last_tool_error = ""

        for step in range(1, self.max_steps_per_task + 1):
            if self.stop_event.is_set():
                return False, "Stopped by user", touched_files

            compact_msgs = compact_messages(messages, keep_recent=4)
            msg = self._llm_chat(compact_msgs, use_tools=True, max_tokens=1536, temperature=0.15)
            actions = parse_agent_actions(msg)

            assistant_rec: dict = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("tool_calls"):
                assistant_rec["tool_calls"] = msg["tool_calls"]
            messages.append(assistant_rec)

            if not actions:
                no_tool_streak += 1
                self._log(f"  [Step {step}] Text-only reply (no tool call, streak={no_tool_streak})")
                if touched_files and no_tool_streak >= 2:
                    break  # Proceed to verification gate
                if no_tool_streak >= 3:
                    return False, "Model produced 3 consecutive text replies without tool calls.", touched_files
                messages.append({
                    "role": "user",
                    "content": "Call a tool (`write_file`, `patch_file`, `read_file`, `run_cmd`) to make progress, or call `task_done(summary=...)` if finished.",
                })
                continue

            no_tool_streak = 0
            tool_results_text: list[str] = []

            for idx_a, (tname, targs) in enumerate(actions):
                if self.stop_event.is_set():
                    return False, "Stopped by user", touched_files
                with self.lock:
                    self.stats["tool_calls"] += 1

                fp = fingerprint_action(tname, targs)
                if fp == last_fp:
                    repeat_count += 1
                    with self.lock:
                        self.stats["loop_breaks"] += 1
                    self._log(f"  [ANTI-STUCK] Blocked duplicate call: {tname}")
                    res_str = (
                        f"[ANTI-STUCK NUDGE] You just called `{tname}` with identical arguments. "
                        "Do NOT repeat it. Read the relevant lines, try a different fix, or rewrite the file cleanly."
                    )
                else:
                    last_fp = fp
                    repeat_count = 0
                    res_str = self._exec_tool(tname, targs, touched_files)
                    if res_str.startswith("[ERROR]"):
                        last_tool_error = res_str
                    if tname == "task_done":
                        finished_signal = True
                        done_summary_txt = str(targs.get("summary") or "Completed")

                # Match OpenAI tool_call_id if native tool_calls were used
                tcalls = msg.get("tool_calls") or []
                if idx_a < len(tcalls) and isinstance(tcalls[idx_a], dict) and tcalls[idx_a].get("id"):
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tcalls[idx_a]["id"],
                        "name": tname,
                        "content": res_str,
                    })
                else:
                    tool_results_text.append(f"[Tool `{tname}` result]\n{res_str}")

            if tool_results_text:
                messages.append({"role": "user", "content": "\n\n".join(tool_results_text)})

            if finished_signal:
                break

        files_after = set(list_user_files(self.workspace))
        if not finished_signal and not touched_files and files_after == files_before:
            return (
                False,
                f"Exhausted {self.max_steps_per_task} steps without calling task_done and created 0 files. "
                f"Last tool error: {last_tool_error or 'none'}",
                touched_files,
            )

        with self.lock:
            self.status = "verifying"
        ok, vmsg = self._verify_task(task, touched_files)
        return ok, (done_summary_txt if ok and done_summary_txt else vmsg), touched_files

    def _exec_tool(self, tname: str, targs: dict, touched_files: set[str]) -> str:
        try:
            if tname == "list_files":
                sub = str(targs.get("subdir") or ".")
                self._log(f"  [TOOL] list_files({sub!r})")
                return tool_list_files(self.workspace, sub)
            if tname == "read_file":
                p = str(targs.get("path") or "")
                s = int(targs.get("start_line") or 1)
                e = int(targs.get("end_line") or 200)
                self._log(f"  [TOOL] read_file({p!r}, {s}-{e})")
                return tool_read_file(self.workspace, p, s, e)
            if tname == "write_file":
                p = str(targs.get("path") or "")
                c = str(targs.get("content") if targs.get("content") is not None else "")
                self._log(f"  [TOOL] write_file({p!r}, {len(c)} chars)")
                out = tool_write_file(self.workspace, p, c)
                touched_files.add(p)
                return out
            if tname == "patch_file":
                p = str(targs.get("path") or "")
                s = str(targs.get("search") or "")
                r = str(targs.get("replace") or "")
                self._log(f"  [TOOL] patch_file({p!r})")
                out = tool_patch_file(self.workspace, p, s, r)
                if not out.startswith("[ERROR]"):
                    touched_files.add(p)
                return out
            if tname == "run_cmd":
                cmd = str(targs.get("command") or "")
                to = int(targs.get("timeout") or 45)
                self._log(f"  [TOOL] run_cmd({cmd!r})")
                _rc, out = tool_run_cmd(self.workspace, cmd, to)
                return out
            if tname == "task_done":
                summ = str(targs.get("summary") or "Done")
                self._log(f"  [TOOL] task_done: {summ[:100]}")
                return f"Marked ready for verification: {summ}"
            return f"[ERROR] Unknown tool `{tname}`. Valid tools: list_files, read_file, write_file, patch_file, run_cmd, task_done."
        except Exception as e:
            return f"[ERROR] {tname} failed: {e}"

    # ---- Public Control API -----------------------------------------------
    def start_run(
        self,
        *,
        workspace: str,
        goal: str = "",
        test_cmd: str = "",
        max_tasks: int = 8,
        max_steps_per_task: int = 16,
        git_checkpoint: bool = True,
        resume: bool = False,
        desktop_dir: str | None = None,
    ) -> tuple[bool, str]:
        with self.lock:
            if self.running:
                return False, "Night Agent is already running."
            ws = resolve_requested_workspace(
                workspace or DEFAULT_WORKSPACE_REL,
                goal="" if resume else goal,
                base_root=PROJECT_ROOT,
                desktop_dir=desktop_dir,
            )
            os.makedirs(ws, exist_ok=True)
            self.workspace = ws
            self.stop_event.clear()
            self.last_error = ""
            self.git_enabled = bool(git_checkpoint)

            if resume:
                sf = self._state_file(ws)
                if not os.path.isfile(sf):
                    return False, f"No saved run found in {ws}"
                with open(sf, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                self.goal = str(saved.get("goal") or goal)
                self.test_cmd = str(saved.get("test_cmd") or test_cmd)
                self.max_tasks = int(saved.get("max_tasks") or max_tasks)
                self.max_steps_per_task = int(saved.get("max_steps_per_task") or max_steps_per_task)
                self.tasks = list(saved.get("tasks") or [])
                self.stats.update(saved.get("stats") or {})
            else:
                if not goal.strip():
                    return False, "Please provide a project goal."
                self.goal = goal.strip()
                self.test_cmd = test_cmd.strip()
                self.max_tasks = max(1, min(15, int(max_tasks or 8)))
                self.max_steps_per_task = max(4, min(25, int(max_steps_per_task or 16)))
                self.tasks = []
                self.stats = {k: 0 for k in self.stats}
                self.events.clear()

            self.running = True
            self.started_at = time.time()
            self.finished_at = 0.0
            self.status = "planning" if not self.tasks else "working"

        threading.Thread(target=self._run_loop, daemon=True).start()
        return True, f"Night Agent started in {ws}"

    def stop_run(self):
        self.stop_event.set()
        self._log("[STOP] Graceful stop requested...")

    def _run_loop(self):
        try:
            self._log(f"[NIGHT AGENT] Workspace: {self.workspace}")
            if self.git_enabled:
                ok_git = ensure_git_repo(self.workspace)
                self._log("[GIT] Checkpoint repo ready." if ok_git else "[GIT] git unavailable — running without checkpoints.")

            if not self.tasks:
                self._log("[ARCHITECT] Breaking goal into atomic verifiable tasks...")
                self.tasks = self._plan_tasks()
                self._log(f"[ARCHITECT] Planned {len(self.tasks)} task(s).")
                self._save_state_disk()
                self._write_morning_report()

            for idx, task in enumerate(self.tasks):
                if self.stop_event.is_set():
                    self.status = "stopped"
                    break
                if task.get("status") in ("done", "skipped"):
                    continue

                self.current_task_idx = idx
                task["status"] = "in_progress"
                prev_error = ""
                succeeded = False

                for attempt in range(1, 4):
                    if self.stop_event.is_set():
                        self.status = "stopped"
                        break
                    self.current_attempt = attempt
                    task["attempts"] = attempt
                    with self.lock:
                        self.status = "working"
                        if attempt > 1 or idx > 0:
                            self.stats["context_resets"] += 1
                        if attempt == 3:
                            self.stats["pivots"] += 1
                    self._save_state_disk()
                    self._log(f"[TASK {idx + 1}/{len(self.tasks)} | Attempt {attempt}/3] {task['title']}")

                    try:
                        ok, note, _touched = self._run_single_attempt(task, attempt, prev_error)
                    except Exception as e:
                        ok, note = False, f"Exception: {e}"

                    if ok:
                        commit_h = git_commit_checkpoint(self.workspace, task["title"]) if self.git_enabled else None
                        if commit_h:
                            with self.lock:
                                self.stats["commits"] += 1
                            task["commit"] = commit_h
                        task["status"] = "done"
                        task["notes"] = note[:240]
                        self._log(f"[PASS] Task {idx + 1} done ({commit_h or 'no-git'}): {note[:100]}")
                        succeeded = True
                        self._save_state_disk()
                        self._write_morning_report()
                        break
                    else:
                        prev_error = note
                        self._log(f"[RETRY] Task {idx + 1} attempt {attempt} failed: {note[:160]}")

                if not succeeded and not self.stop_event.is_set():
                    if self.git_enabled and git_rollback_to_head(self.workspace):
                        with self.lock:
                            self.stats["rollbacks"] += 1
                        self._log(f"[ROLLBACK] Reverted dirty edits for blocked task {idx + 1} to last clean checkpoint.")
                    task["status"] = "blocked"
                    task["notes"] = f"Blocked after 3 attempts: {prev_error[:200]}"
                    self._save_state_disk()
                    self._write_morning_report()

            if not self.stop_event.is_set():
                self.status = "done"
                self._log(f"[DONE] Overnight run finished. Report saved to {os.path.join(self.workspace, 'MORNING_REPORT.md')}")
        except Exception as e:
            self.status = "error"
            self.last_error = str(e)
            self._log(f"[ERROR] Night Agent stopped with error: {e}")
        finally:
            self.finished_at = time.time()
            self._save_state_disk()
            self._write_morning_report()
            with self.lock:
                self.running = False

    def state_dict(self, compact: bool = False) -> dict:
        with self.lock:
            done_n = sum(1 for t in self.tasks if t.get("status") == "done")
            blocked_n = sum(1 for t in self.tasks if t.get("status") == "blocked")
            total_n = len(self.tasks)
            pct = round((done_n / total_n) * 100.0, 1) if total_n else 0.0
            out = {
                "running": self.running,
                "status": self.status,
                "workspace": self.workspace,
                "workspace_files": list_user_files(self.workspace) if (self.workspace and os.path.isdir(self.workspace)) else [],
                "desktop_dir": get_user_desktop_dir(),
                "goal": self.goal,
                "test_cmd": self.test_cmd,
                "current_task_idx": self.current_task_idx,
                "current_attempt": self.current_attempt,
                "done_count": done_n,
                "blocked_count": blocked_n,
                "total_count": total_n,
                "progress_pct": pct,
                "report_path": self.report_path,
                "last_error": self.last_error,
                "stats": dict(self.stats),
                "tasks": [dict(t) for t in self.tasks],
                "events": list(self.events)[-(80 if compact else 300):],
            }
            return out
