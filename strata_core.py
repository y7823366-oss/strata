"""
strata_core.py — Unified engine controller, universal hardware auto-profiler,
cross-platform process acceleration, GGUF inspector, auto-prewarmer, and
empirical auto-tuner for Strata / Strata-X.

Pure Python stdlib (optional psutil enhancement if installed).
"""

from __future__ import annotations

import atexit
import ctypes
import glob
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass, field

try:
    import psutil  # type: ignore
except Exception:
    psutil = None

IS_WINDOWS = os.name == "nt"
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.json")

SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

# Windows process / job constants
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
NORMAL_PRIORITY_CLASS = 0x00000020
ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
HIGH_PRIORITY_CLASS = 0x00000080
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_SUSPENDED = 0x00000004
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JobObjectExtendedLimitInformation = 9
ProcessMemoryPriority = 1
ProcessPowerThrottling = 4
MEMORY_PRIORITY_NORMAL = 5

MODES = [
    {
        "id": "auto_max",
        "label": "Auto Max (Hardware-Tuned)",
        "desc": "Auto-selects best path: CPU Split-Core on UMA/CPU, Full dGPU, or Hybrid dGPU+MoE",
    },
    {
        "id": "cpu_turbo",
        "label": "CPU Native SIMD Turbo",
        "desc": "Pure CPU (--device none --no-op-offload -ngl 0) + P-core split affinity",
    },
    {
        "id": "moe_4tier",
        "label": "MoE Hybrid (GPU + CPU Experts)",
        "desc": "Best GPU runs attention/KV while CPU handles MoE experts",
    },
    {
        "id": "dense_fit",
        "label": "GPU Auto-Fit / Full Offload",
        "desc": "Detected GPU device(s) with automatic VRAM fit",
    },
]

PERF_PROFILES = [
    {
        "id": "max_beast",
        "label": "MAX BEAST",
        "win_prio_class": HIGH_PRIORITY_CLASS,
        "nice": -5,
        "prio": "2",
        "prio_batch": "2",
        "poll": "100",
        "poll_batch": "0",
        "b": "2048",
        "ub": "512",
        "cap_frac": None,
    },
    {
        "id": "turbo",
        "label": "TURBO",
        "win_prio_class": ABOVE_NORMAL_PRIORITY_CLASS,
        "nice": 0,
        "prio": "1",
        "prio_batch": "1",
        "poll": "50",
        "poll_batch": "0",
        "b": "2048",
        "ub": "512",
        "cap_frac": None,
    },
    {
        "id": "smooth_80",
        "label": "SMOOTH 80%",
        "win_prio_class": BELOW_NORMAL_PRIORITY_CLASS,
        "nice": 5,
        "prio": "-1",
        "prio_batch": "0",
        "poll": "0",
        "poll_batch": "0",
        "b": "512",
        "ub": "256",
        "cap_frac": 0.5,
    },
]

CTX_OPTIONS = [4096, 8192, 16384, 20480, 32768, 65536, 131072]
NGL_OPTIONS = [99, 48, 32, 24, 12, 0]
MOE_CACHE_OPTIONS = [0, 512, 768, 1024, 2048, 4096, 8192]
KV_OPTIONS = ["q4_0", "iq4_nl", "q8_0", "f16"]
SPEC_OPTIONS = ["none", "draft-mtp", "ngram-cache", "ngram-simple", "ngram-mod"]
REASONING_OPTIONS = ["off", "auto", "on"]
THINK_BUDGET_OPTIONS = [0, 64, 128, 192, 256, 512, -1]
DORY_LOOP_OPTIONS = [1, 2, 3, 4]
SLOTS_OPTIONS = [1, 2, 4]

BACKENDS = [
    {
        "id": "auto_basalt",
        "label": "Auto (Basalt AVX-512 Native)",
        "desc": "Auto-selects native C++20 Basalt AVX-512 VNNI runner when supported, else llama-server",
    },
    {
        "id": "basalt_cpu",
        "label": "Basalt-CPU AVX-512 VNNI",
        "desc": "Standalone zero-overhead C++20 AVX-512 VNNI repacked MoE runner (lfm2moe)",
    },
    {
        "id": "llama_cpp",
        "label": "llama.cpp Server",
        "desc": "Universal llama-server backend (CPU Repack / Vulkan / CUDA / Metal)",
    },
]


# ---------------------------------------------------------------------------
# Cross-Platform Native Acceleration & Telemetry Helpers
# ---------------------------------------------------------------------------
if IS_WINDOWS:
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    try:
        _winmm = ctypes.WinDLL("winmm")
    except Exception:
        _winmm = None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class THREADENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ThreadID", wintypes.DWORD),
            ("th32OwnerProcessID", wintypes.DWORD),
            ("tpBasePri", wintypes.LONG),
            ("tpDeltaPri", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
        ]

    class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
        _fields_ = [
            ("Version", wintypes.ULONG),
            ("ControlMask", wintypes.ULONG),
            ("StateMask", wintypes.ULONG),
        ]

    class MEMORY_PRIORITY_INFORMATION(ctypes.Structure):
        _fields_ = [("MemoryPriority", wintypes.ULONG)]

    _k32.CreateJobObjectW.restype = wintypes.HANDLE
    _k32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _k32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    _k32.Thread32First.argtypes = (wintypes.HANDLE, ctypes.POINTER(THREADENTRY32))
    _k32.Thread32Next.argtypes = (wintypes.HANDLE, ctypes.POINTER(THREADENTRY32))
    _k32.OpenThread.restype = wintypes.HANDLE
    _k32.OpenThread.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.ResumeThread.restype = wintypes.DWORD
    _k32.ResumeThread.argtypes = (wintypes.HANDLE,)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _k32.SetProcessInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _k32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _k32.GetCurrentProcess.restype = wintypes.HANDLE
    _k32.GetLogicalProcessorInformationEx.argtypes = (ctypes.c_int, wintypes.LPVOID, ctypes.POINTER(wintypes.DWORD))
    _k32.GetLogicalProcessorInformation.argtypes = (wintypes.LPVOID, ctypes.POINTER(wintypes.DWORD))

    def no_throttle(handle) -> bool:
        """Opt out of Windows 11 EcoQoS power throttling."""
        if not handle:
            return False
        for mask in (0x1 | 0x4, 0x1):
            try:
                info = PROCESS_POWER_THROTTLING_STATE(1, mask, 0)
                if _k32.SetProcessInformation(handle, ProcessPowerThrottling, ctypes.byref(info), ctypes.sizeof(info)):
                    return True
            except Exception:
                pass
        return False

    def set_memory_priority(handle, priority: int = MEMORY_PRIORITY_NORMAL) -> bool:
        """Prevent Windows Memory Manager from prematurely trimming mmap pages."""
        if not handle:
            return False
        try:
            mpi = MEMORY_PRIORITY_INFORMATION(priority)
            return bool(_k32.SetProcessInformation(handle, ProcessMemoryPriority, ctypes.byref(mpi), ctypes.sizeof(mpi)))
        except Exception:
            return False

    no_throttle(_k32.GetCurrentProcess())

    def enable_high_res_timer():
        if _winmm:
            try:
                _winmm.timeBeginPeriod(1)
            except Exception:
                pass

    def disable_high_res_timer():
        if _winmm:
            try:
                _winmm.timeEndPeriod(1)
            except Exception:
                pass

    def create_kill_on_close_job():
        try:
            job = _k32.CreateJobObjectW(None, None)
            if not job:
                return None
            info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not _k32.SetInformationJobObject(
                job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
            ):
                _k32.CloseHandle(job)
                return None
            return job
        except Exception:
            return None

    def _resume_process_threads(pid: int) -> bool:
        snap = _k32.CreateToolhelp32Snapshot(0x00000004, 0)
        if not snap or snap == wintypes.HANDLE(-1).value:
            return False
        resumed = False
        try:
            entry = THREADENTRY32(dwSize=ctypes.sizeof(THREADENTRY32))
            if _k32.Thread32First(snap, ctypes.byref(entry)):
                while True:
                    if entry.th32OwnerProcessID == pid:
                        th = _k32.OpenThread(0x0002, False, entry.th32ThreadID)
                        if th:
                            try:
                                if _k32.ResumeThread(th) != 0xFFFFFFFF:
                                    resumed = True
                            finally:
                                _k32.CloseHandle(th)
                    if not _k32.Thread32Next(snap, ctypes.byref(entry)):
                        break
        finally:
            _k32.CloseHandle(snap)
        return resumed

    def start_contained_process(cmd: list[str], perf: dict, job):
        """Spawn suspended -> assign kill-on-close Job -> disable EcoQoS -> set memory & CPU priority -> resume."""
        prio_class = perf.get("win_prio_class", NORMAL_PRIORITY_CLASS)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=prio_class | CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED,
        )
        h = _k32.OpenProcess(0x1F0FFF, False, proc.pid)
        if h:
            try:
                if job:
                    _k32.AssignProcessToJobObject(job, h)
                no_throttle(h)
                set_memory_priority(h, MEMORY_PRIORITY_NORMAL)
                try:
                    _k32.SetPriorityClass(h, prio_class)
                except Exception:
                    pass
            finally:
                _k32.CloseHandle(h)
        if not _resume_process_threads(proc.pid):
            proc.kill()
            raise OSError("Failed to resume llama-server main thread.")
        return proc

    def terminate_job(job):
        if job:
            try:
                _k32.TerminateJobObject(job, 1)
                _k32.CloseHandle(job)
            except Exception:
                pass

    def get_ram_stats() -> tuple[float, float, float, int]:
        stat = MEMORYSTATUSEX(dwLength=ctypes.sizeof(MEMORYSTATUSEX))
        _k32.GlobalMemoryStatusEx(ctypes.byref(stat))
        total_gb = stat.ullTotalPhys / (1024**3)
        avail_gb = stat.ullAvailPhys / (1024**3)
        return total_gb - avail_gb, total_gb, float(stat.dwMemoryLoad), int(stat.ullTotalPhys)

    def get_proc_stats(pid: int) -> tuple[float, float, int]:
        if not pid:
            return 0.0, 0.0, 0
        h = _k32.OpenProcess(0x0400 | 0x0010, False, pid)
        if not h:
            return 0.0, 0.0, 0
        ws_gb = priv_gb = 0.0
        read_b = 0
        try:
            pmc = PROCESS_MEMORY_COUNTERS_EX(cb=ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX))
            if _psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), ctypes.sizeof(pmc)):
                ws_gb = pmc.WorkingSetSize / (1024**3)
                priv_gb = pmc.PrivateUsage / (1024**3)
            ioc = IO_COUNTERS()
            if _k32.GetProcessIoCounters(h, ctypes.byref(ioc)):
                read_b = int(ioc.ReadTransferCount)
        finally:
            _k32.CloseHandle(h)
        return ws_gb, priv_gb, read_b

    def get_disk_root(path: str) -> str:
        drive, _ = os.path.splitdrive(os.path.abspath(path or PROJECT_ROOT))
        return (drive + "\\") if drive else os.path.abspath(path or PROJECT_ROOT)

    def get_disk_stats(path: str | None = None) -> tuple[float, float, float, float]:
        root = get_disk_root(path or PROJECT_ROOT)
        avail = ctypes.c_ulonglong(0)
        total = ctypes.c_ulonglong(0)
        free = ctypes.c_ulonglong(0)
        _k32.GetDiskFreeSpaceExW(
            ctypes.c_wchar_p(root), ctypes.byref(avail), ctypes.byref(total), ctypes.byref(free)
        )
        total_gb = total.value / (1024**3)
        free_gb = free.value / (1024**3)
        used_gb = max(0.0, total_gb - free_gb)
        pct = (used_gb / total_gb * 100.0) if total_gb > 0 else 0.0
        return used_gb, free_gb, total_gb, pct

    class CpuSampler:
        def __init__(self):
            self.prev = self._times()

        @staticmethod
        def _times():
            idle, kern, user = (ctypes.c_ulonglong() for _ in range(3))
            if _k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return idle.value, kern.value + user.value
            return None

        def read_pct(self) -> float:
            cur = self._times()
            prev, self.prev = self.prev, cur
            if not cur or not prev or cur[1] == prev[1]:
                return 0.0
            return max(0.0, min(100.0, 100.0 * (1.0 - (cur[0] - prev[0]) / (cur[1] - prev[1]))))

else:
    # POSIX (Linux / macOS) implementations
    def no_throttle(handle) -> bool:
        return False

    def set_memory_priority(handle, priority: int = MEMORY_PRIORITY_NORMAL) -> bool:
        return False

    def enable_high_res_timer():
        pass

    def disable_high_res_timer():
        pass

    def create_kill_on_close_job():
        return None

    def terminate_job(job):
        pass

    def start_contained_process(cmd: list[str], perf: dict, job):
        nice_val = int(perf.get("nice", 0))

        def _preexec():
            os.setsid()
            if nice_val:
                try:
                    os.nice(nice_val)
                except Exception:
                    pass

        return subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            preexec_fn=_preexec,
        )

    def get_ram_stats() -> tuple[float, float, float, int]:
        if psutil is not None:
            vm = psutil.virtual_memory()
            total_gb = vm.total / (1024**3)
            used_gb = (vm.total - vm.available) / (1024**3)
            return used_gb, total_gb, float(vm.percent), int(vm.total)
        if os.path.isfile("/proc/meminfo"):
            try:
                vals = {}
                with open("/proc/meminfo", "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) >= 2:
                            vals[parts[0].rstrip(":")] = int(parts[1]) * 1024
                tot = vals.get("MemTotal", 0)
                avail = vals.get("MemAvailable", vals.get("MemFree", 0))
                used = max(0, tot - avail)
                pct = (used / tot * 100.0) if tot else 0.0
                return used / (1024**3), tot / (1024**3), pct, tot
            except Exception:
                pass
        if IS_MACOS:
            try:
                tot = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip())
                vm_out = subprocess.check_output(["vm_stat"], text=True, timeout=2)
                ps = 16384
                m_ps = re.search(r"page size of (\d+) bytes", vm_out)
                if m_ps:
                    ps = int(m_ps.group(1))
                free_pages = 0
                for key in ("Pages free", "Pages inactive", "Pages speculative"):
                    m = re.search(rf"{key}:\s+(\d+)", vm_out)
                    if m:
                        free_pages += int(m.group(1))
                avail = min(tot, free_pages * ps)
                used = max(0, tot - avail)
                pct = (used / tot * 100.0) if tot else 0.0
                return used / (1024**3), tot / (1024**3), pct, tot
            except Exception:
                pass
        return 0.0, 0.0, 0.0, 0

    def get_proc_stats(pid: int) -> tuple[float, float, int]:
        if not pid:
            return 0.0, 0.0, 0
        if psutil is not None:
            try:
                p = psutil.Process(pid)
                mi = p.memory_info()
                ws_gb = mi.rss / (1024**3)
                priv_gb = getattr(mi, "vms", mi.rss) / (1024**3)
                read_b = 0
                try:
                    io = p.io_counters()
                    read_b = int(getattr(io, "read_bytes", 0))
                except Exception:
                    pass
                return ws_gb, priv_gb, read_b
            except Exception:
                return 0.0, 0.0, 0
        ws_gb = priv_gb = 0.0
        read_b = 0
        try:
            with open(f"/proc/{pid}/statm", "r", encoding="utf-8") as f:
                parts = f.read().split()
                page = os.sysconf("SC_PAGE_SIZE")
                priv_gb = (int(parts[0]) * page) / (1024**3)
                ws_gb = (int(parts[1]) * page) / (1024**3)
        except Exception:
            pass
        try:
            with open(f"/proc/{pid}/io", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("read_bytes:"):
                        read_b = int(line.split()[1])
                        break
        except Exception:
            pass
        return ws_gb, priv_gb, read_b

    def get_disk_root(path: str) -> str:
        p = os.path.abspath(path or PROJECT_ROOT)
        if not os.path.exists(p):
            p = os.path.dirname(p) or "/"
        while not os.path.ismount(p) and os.path.dirname(p) != p:
            p = os.path.dirname(p)
        return p

    def get_disk_stats(path: str | None = None) -> tuple[float, float, float, float]:
        target = os.path.abspath(path or PROJECT_ROOT)
        if not os.path.exists(target):
            target = PROJECT_ROOT if os.path.exists(PROJECT_ROOT) else "/"
        du = shutil.disk_usage(target)
        total_gb = du.total / (1024**3)
        free_gb = du.free / (1024**3)
        used_gb = du.used / (1024**3)
        pct = (used_gb / total_gb * 100.0) if total_gb > 0 else 0.0
        return used_gb, free_gb, total_gb, pct

    class CpuSampler:
        def __init__(self):
            self.prev = self._read()
            if psutil is not None:
                try:
                    psutil.cpu_percent(interval=None)
                except Exception:
                    pass

        @staticmethod
        def _read():
            if os.path.isfile("/proc/stat"):
                try:
                    with open("/proc/stat", "r", encoding="utf-8") as f:
                        parts = [int(x) for x in f.readline().split()[1:]]
                    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
                    return idle, sum(parts)
                except Exception:
                    pass
            return None

        def read_pct(self) -> float:
            if psutil is not None:
                try:
                    return max(0.0, min(100.0, float(psutil.cpu_percent(interval=None))))
                except Exception:
                    pass
            cur = self._read()
            prev, self.prev = self.prev, cur
            if not cur or not prev or cur[1] == prev[1]:
                return 0.0
            return max(0.0, min(100.0, 100.0 * (1.0 - (cur[0] - prev[0]) / (cur[1] - prev[1]))))


def copy_to_clipboard(text: str) -> bool:
    """Copy text to the OS clipboard without external Python packages."""
    candidates = []
    if IS_WINDOWS:
        candidates = [["clip"]]
    elif IS_MACOS:
        candidates = [["pbcopy"]]
    else:
        candidates = [
            ["wl-copy"],
            ["xclip", "-selection", "clipboard"],
            ["xsel", "--clipboard", "--input"],
        ]
    for cmd in candidates:
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text, text=True, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
            except Exception:
                continue
    return False


def _is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.15)
            return s.connect_ex((host, port)) == 0
    except Exception:
        return False


def cleanup_orphan_on_port(port: int):
    """Fast TCP check first (<2ms). Only inspects/kills an orphan llama-server if port is actually bound."""
    if not _is_port_open(port):
        return
    if IS_WINDOWS:
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"Get-NetTCPConnection -LocalPort {int(port)} -ErrorAction SilentlyContinue "
                    "| Select-Object -ExpandProperty OwningProcess",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            for line in out.splitlines():
                line = line.strip()
                if line.isdigit():
                    pid = int(line)
                    pname = subprocess.check_output(
                        [
                            "powershell",
                            "-NoProfile",
                            "-Command",
                            f"(Get-Process -Id {pid} -ErrorAction SilentlyContinue).ProcessName",
                        ],
                        text=True,
                        stderr=subprocess.DEVNULL,
                        timeout=2,
                    ).strip().lower()
                    if "llama-server" in pname or "strata-basalt" in pname:
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                        )
        except Exception:
            pass
    else:
        if psutil is not None:
            try:
                for conn in psutil.net_connections(kind="tcp"):
                    if conn.laddr and conn.laddr.port == port and conn.pid:
                        p = psutil.Process(conn.pid)
                        p_low = p.name().lower()
                        if "llama-server" in p_low or "strata-basalt" in p_low:
                            p.kill()
            except Exception:
                pass
        elif shutil.which("lsof"):
            try:
                out = subprocess.check_output(["lsof", "-ti", f"tcp:{int(port)}"], text=True, stderr=subprocess.DEVNULL, timeout=2)
                for line in out.splitlines():
                    if line.strip().isdigit():
                        pid = int(line.strip())
                        comm = subprocess.check_output(["ps", "-p", str(pid), "-o", "comm="], text=True, stderr=subprocess.DEVNULL, timeout=2).strip().lower()
                        if "llama-server" in comm or "strata-basalt" in comm:
                            os.kill(pid, 9)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Universal llama-server Resolver
# ---------------------------------------------------------------------------
def llama_install_hint() -> str:
    if IS_WINDOWS:
        return "winget install ggml.llamacpp"
    if IS_MACOS:
        return "brew install llama.cpp"
    return "Build from https://github.com/ggml-org/llama.cpp or place llama-server in ./bin/"


def find_basalt_server(explicit_path: str | None = None, config_path: str | None = None) -> str | None:
    """Resolve native Strata-Basalt AVX-512 C++20 runner binary if compiled."""
    exe_name = "strata-basalt.exe" if IS_WINDOWS else "strata-basalt"

    def _valid(p: str | None) -> str | None:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
        return None

    if _valid(explicit_path):
        return _valid(explicit_path)
    env_p = os.environ.get("STRATA_BASALT_EXE")
    if _valid(env_p):
        return _valid(env_p)
    if config_path and os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            if isinstance(cfg, dict) and _valid(cfg.get("basalt_exe")):
                return _valid(cfg.get("basalt_exe"))
        except Exception:
            pass
    for rel in (
        os.path.join(PROJECT_ROOT, "bin", exe_name),
        os.path.join(PROJECT_ROOT, exe_name),
    ):
        if _valid(rel):
            return _valid(rel)
    which_p = shutil.which("strata-basalt")
    if _valid(which_p):
        return _valid(which_p)
    return None


def find_llama_server(explicit_path: str | None = None, config_path: str | None = None) -> str | None:
    """Resolve llama-server binary dynamically on any Windows, Linux, or macOS PC."""
    exe_name = "llama-server.exe" if IS_WINDOWS else "llama-server"

    def _valid(p: str | None) -> str | None:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
        return None

    # 1. Explicit CLI, env var, or saved config
    if _valid(explicit_path):
        return _valid(explicit_path)
    env_p = os.environ.get("STRATA_LLAMA_EXE")
    if _valid(env_p):
        return _valid(env_p)
    if config_path and os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            if isinstance(cfg, dict) and _valid(cfg.get("llama_exe")):
                return _valid(cfg.get("llama_exe"))
        except Exception:
            pass

    # 2. Portable bundle next to repo
    for rel in (
        os.path.join(PROJECT_ROOT, "bin", exe_name),
        os.path.join(PROJECT_ROOT, "llama.cpp", exe_name),
        os.path.join(PROJECT_ROOT, "llama.cpp", "build", "bin", exe_name),
        os.path.join(PROJECT_ROOT, exe_name),
    ):
        if _valid(rel):
            return _valid(rel)

    # 3. PATH
    which_p = shutil.which("llama-server")
    if _valid(which_p):
        return _valid(which_p)

    # 4. Platform package locations
    if IS_WINDOWS:
        candidates: list[str] = []
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            candidates.extend(glob.glob(os.path.join(local_app, "Microsoft", "WinGet", "Packages", "ggml.llamacpp*", "**", "llama-server.exe"), recursive=True))
            candidates.extend(glob.glob(os.path.join(local_app, "Programs", "llama*", "llama-server.exe")))
        user_prof = os.environ.get("USERPROFILE", "")
        if user_prof:
            candidates.append(os.path.join(user_prof, "scoop", "apps", "llama.cpp", "current", "llama-server.exe"))
        candidates.append(r"C:\ProgramData\chocolatey\bin\llama-server.exe")
        candidates = [c for c in candidates if os.path.isfile(c)]
        if candidates:
            candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            return os.path.abspath(candidates[0])
    else:
        for p in (
            "/opt/homebrew/bin/llama-server",
            "/usr/local/bin/llama-server",
            "/usr/bin/llama-server",
            os.path.expanduser("~/.local/bin/llama-server"),
        ):
            if _valid(p):
                return _valid(p)

    return None


# ---------------------------------------------------------------------------
# Universal CPU Topology & GPU Auto-Profiler
# ---------------------------------------------------------------------------
@dataclass
class GpuDevice:
    id: str
    name: str
    total_mib: int = 0
    free_mib: int = 0
    is_uma: bool = False
    backend: str = "unknown"


@dataclass
class HardwareProfile:
    os_name: str = ""
    cpu_name: str = "Unknown CPU"
    logical_cpus: int = 4
    physical_cores: int = 4
    p_cores: int = 4
    e_cores: int = 0
    is_hybrid: bool = False
    core_groups: list[tuple[int, int]] = field(default_factory=list)  # (bitmask, eff_class)
    decode_threads: int = 4
    batch_threads: int = 6
    decode_mask_hex: str = ""
    batch_mask_hex: str = ""
    simd_badge: str = "CPU"
    ram_total_gb: float = 0.0
    gpus: list[GpuDevice] = field(default_factory=list)
    llama_exe: str | None = None
    llama_version: str = ""

    @property
    def discrete_gpus(self) -> list[GpuDevice]:
        return [g for g in self.gpus if not g.is_uma]

    @property
    def best_discrete_gpu(self) -> GpuDevice | None:
        dg = self.discrete_gpus
        if not dg:
            return None
        return max(dg, key=lambda g: g.total_mib)

    @property
    def best_gpu(self) -> GpuDevice | None:
        if self.best_discrete_gpu:
            return self.best_discrete_gpu
        return self.gpus[0] if self.gpus else None

    @property
    def has_only_uma_gpu(self) -> bool:
        return bool(self.gpus) and not self.discrete_gpus

    def summary_badge(self) -> str:
        core_str = f"{self.p_cores}P+{self.e_cores}E/{self.logical_cpus}T" if self.is_hybrid else f"{self.p_cores}P/{self.logical_cpus}T"
        parts = [core_str]
        if self.decode_mask_hex:
            parts.append(f"Mask {self.decode_mask_hex}")
        if self.simd_badge:
            parts.append(self.simd_badge)
        if self.best_discrete_gpu:
            g = self.best_discrete_gpu
            parts.append(f"{g.id} {g.total_mib // 1024}GB")
        elif self.has_only_uma_gpu:
            parts.append("UMA Bypass")
        else:
            parts.append("CPU Only")
        return " · ".join(parts)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["summary_badge"] = self.summary_badge()
        d["has_discrete_gpu"] = bool(self.discrete_gpus)
        d["has_only_uma_gpu"] = self.has_only_uma_gpu
        d["llama_exe_found"] = bool(self.llama_exe)
        d["install_hint"] = llama_install_hint()
        return d


def build_core_affinity_masks(
    core_groups: list[tuple[int, int]], logical_cpus: int
) -> tuple[list[int], str, str, int, int]:
    """
    Pure helper (unit-testable on any OS).
    Given [(bitmask, efficiency_class), ...] for physical cores in group 0:
    returns (p_core_masks, decode_mask_hex, batch_mask_hex, p_cores, physical_cores).
    """
    if not core_groups or logical_cpus <= 0:
        p = max(1, logical_cpus)
        return [], "", "", p, p
    physical_cores = len(core_groups)
    max_eff = max(eff for _, eff in core_groups)
    p_core_masks = [m for m, eff in core_groups if eff == max_eff and m > 0]
    if not p_core_masks:
        p_core_masks = [m for m, _ in core_groups if m > 0]
    p_cores = len(p_core_masks)

    if logical_cpus > 64 or not p_core_masks:
        return p_core_masks, "", "", p_cores, physical_cores

    # One logical thread (lowest set bit) per P-core avoids 2-way SMT AVX thrashing
    decode_mask = sum((m & -m) for m in p_core_masks)
    batch_mask = 0
    for m in p_core_masks:
        batch_mask |= m
    # If all cores are homogeneous, batch_mask covers every logical thread;
    # on hybrid P+E CPUs, batch_mask stays on P-cores when P-cores have >= 4 cores
    if len(p_core_masks) == physical_cores:
        all_m = 0
        for m, _ in core_groups:
            all_m |= m
        batch_mask = all_m
    return p_core_masks, f"0x{decode_mask:x}", f"0x{batch_mask:x}", p_cores, physical_cores


def build_submask_hex(core_groups: list[tuple[int, int]], count: int, logical_cpus: int) -> str:
    """
    Select `count` logical CPUs prioritizing 1 thread per distinct physical P-core,
    then 1 thread per distinct E-core, then SMT siblings of P-cores, then SMT siblings of E-cores.
    Guarantees e.g. `-t 6` on a 4C/8T CPU uses ALL 4 physical cores (0,2,4,6,1,3 = 0x57)
    instead of pinning 6 threads onto 3 cores (0..5 = 0x3f).
    """
    if not core_groups or count <= 0 or logical_cpus > 64:
        return ""
    max_eff = max(eff for _, eff in core_groups)
    p_cores = [m for m, eff in core_groups if eff == max_eff and m > 0]
    e_cores = [m for m, eff in core_groups if eff < max_eff and m > 0]

    def _bits(m: int) -> list[int]:
        out = []
        b = 0
        while m:
            if m & 1:
                out.append(b)
            m >>= 1
            b += 1
        return out

    ordered: list[int] = []
    # Tier 1: first logical CPU of each P-core
    for m in p_cores:
        bs = _bits(m)
        if bs:
            ordered.append(bs[0])
    # Tier 2: first logical CPU of each E-core
    for m in e_cores:
        bs = _bits(m)
        if bs:
            ordered.append(bs[0])
    # Tier 3: SMT siblings of P-cores
    for m in p_cores:
        bs = _bits(m)
        ordered.extend(bs[1:])
    # Tier 4: SMT siblings of E-cores
    for m in e_cores:
        bs = _bits(m)
        ordered.extend(bs[1:])

    chosen = ordered[:count]
    if not chosen:
        return ""
    mask = 0
    for b in chosen:
        mask |= 1 << b
    return f"0x{mask:x}"


def _detect_cpu_brand() -> str:
    if IS_WINDOWS:
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                return " ".join(str(val).split())
        except Exception:
            pass
    elif IS_MACOS:
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
        except Exception:
            pass
    elif os.path.isfile("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return os.environ.get("PROCESSOR_IDENTIFIER", "CPU")


def _detect_cpu_topology_windows() -> list[tuple[int, int]]:
    """Parse GetLogicalProcessorInformationEx(RelationProcessorCore=0) for P/E cores & SMT masks."""
    try:
        from ctypes import wintypes

        # RelationProcessorCore = 0
        length = wintypes.DWORD(0)
        _k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(length))
        if length.value > 0:
            buf = (ctypes.c_byte * length.value)()
            if _k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(length)):
                raw = bytes(buf)
                offset = 0
                groups: list[tuple[int, int]] = []
                while offset + 8 <= len(raw):
                    rel, rec_size = struct.unpack_from("<II", raw, offset)
                    if rec_size < 16 or offset + rec_size > len(raw):
                        break
                    if rel == 0:
                        # PROCESSOR_RELATIONSHIP: Flags(1), EfficiencyClass(1), Reserved(20), GroupCount(2), GroupMask[0]
                        eff_class = raw[offset + 9]
                        grp_count = struct.unpack_from("<H", raw, offset + 30)[0]
                        if grp_count >= 1 and offset + 32 + 16 <= len(raw):
                            mask, grp = struct.unpack_from("<QH", raw, offset + 32)
                            if grp == 0 and mask:
                                groups.append((int(mask), int(eff_class)))
                    offset += rec_size
                if groups:
                    return groups
    except Exception:
        pass

    # Fallback: GetLogicalProcessorInformation (homogeneous cores)
    try:
        from ctypes import wintypes

        length = wintypes.DWORD(0)
        _k32.GetLogicalProcessorInformation(None, ctypes.byref(length))
        if length.value > 0:
            buf = (ctypes.c_byte * length.value)()
            if _k32.GetLogicalProcessorInformation(buf, ctypes.byref(length)):
                groups = []
                n = length.value // 32
                for i in range(n):
                    mask, rel = struct.unpack_from("<QI", buf, i * 32)
                    if rel == 0 and mask:
                        groups.append((int(mask), 0))
                if groups:
                    return groups
    except Exception:
        pass
    return []


def _detect_cpu_topology_linux() -> list[tuple[int, int]]:
    base = "/sys/devices/system/cpu"
    if not os.path.isdir(base):
        return []
    cores: dict[tuple[str, str], dict] = {}
    try:
        for entry in os.listdir(base):
            if not re.match(r"^cpu\d+$", entry):
                continue
            cid = int(entry[3:])
            topo = os.path.join(base, entry, "topology")
            pkg_p = os.path.join(topo, "physical_package_id")
            core_p = os.path.join(topo, "core_id")
            if not (os.path.isfile(pkg_p) and os.path.isfile(core_p)):
                continue
            pkg = open(pkg_p, "r", encoding="utf-8").read().strip()
            core = open(core_p, "r", encoding="utf-8").read().strip()
            freq = 0
            freq_p = os.path.join(base, entry, "cpufreq", "cpuinfo_max_freq")
            if os.path.isfile(freq_p):
                try:
                    freq = int(open(freq_p, "r", encoding="utf-8").read().strip())
                except Exception:
                    freq = 0
            slot = cores.setdefault((pkg, core), {"mask": 0, "freq": 0})
            slot["mask"] |= 1 << cid
            slot["freq"] = max(slot["freq"], freq)
        if not cores:
            return []
        freqs = sorted({v["freq"] for v in cores.values() if v["freq"] > 0})
        max_f = max(freqs) if freqs else 0
        groups = []
        for v in cores.values():
            eff = 1 if (len(freqs) > 1 and v["freq"] >= max_f * 0.92) else 0
            groups.append((v["mask"], eff))
        return groups
    except Exception:
        return []


def _detect_simd_badge(cpu_name: str, llama_exe: str | None) -> str:
    low_cpu = cpu_name.lower()
    if llama_exe and IS_WINDOWS:
        d = os.path.dirname(llama_exe)
        dlls = {os.path.basename(p).lower() for p in glob.glob(os.path.join(d, "ggml-cpu-*.dll"))}
        if dlls:
            # Prefer matching ISA hint without spawning extra processes
            for key, label in (
                ("sapphirerapids", "AMX/AVX-512"),
                ("zen4", "AVX-512"),
                ("icelake", "AVX-512"),
                ("skylakex", "AVX-512"),
                ("cascadelake", "AVX-512"),
                ("cooperlake", "AVX-512"),
                ("alderlake", "AVX2"),
                ("haswell", "AVX2"),
            ):
                if f"ggml-cpu-{key}.dll" in dlls:
                    if key == "icelake" and any(k in low_cpu for k in ("11th gen", "1165", "1195", "1145", "1185", "tiger lake", "ice lake")):
                        return "AVX-512"
                    if key == "zen4" and any(k in low_cpu for k in ("7000", "8000", "9000", "ryzen 9 7", "ryzen 7 7", "ryzen 5 7", "ryzen ai")):
                        return "AVX-512"
                    if key == "alderlake" and any(k in low_cpu for k in ("12th gen", "13th gen", "14th gen", "ultra")):
                        return "AVX2 Hybrid"
    if IS_MACOS and ("apple" in low_cpu or "m1" in low_cpu or "m2" in low_cpu or "m3" in low_cpu or "m4" in low_cpu):
        return "NEON/Metal"
    if "avx-512" in low_cpu or any(k in low_cpu for k in ("11th gen", "1165g7", "1185g7", "1195g7", "ryzen 7 7", "ryzen 9 7", "ryzen 7 9", "ryzen 9 9")):
        return "AVX-512"
    if "intel" in low_cpu or "amd" in low_cpu or "ryzen" in low_cpu:
        return "AVX2"
    return "CPU"


def _heuristic_is_uma(name: str, total_mib: int, ram_total_gb: float) -> bool:
    low = name.lower()
    if any(k in low for k in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla", "a100", "h100", "l40", "radeon rx", "arc a7", "arc a5", "arc a3", "arc b5")):
        return False
    if any(k in low for k in ("iris", "uhd graphics", "intel(r) graphics", "radeon(tm) graphics", "vega 8", "vega 7", "vega 3", "radeon 680m", "radeon 780m", "radeon 890m")):
        return True
    # Shared memory on Windows iGPUs is commonly ~50% of system RAM
    if ram_total_gb > 0 and total_mib > 0:
        half_ram_mib = ram_total_gb * 1024 * 0.5
        if abs(total_mib - half_ram_mib) / max(half_ram_mib, 1.0) < 0.12 and "apple" not in low:
            return True
    return False


def _detect_gpus(llama_exe: str | None, ram_total_gb: float) -> tuple[list[GpuDevice], str]:
    devices: list[GpuDevice] = []
    version_str = ""
    if not llama_exe or not os.path.isfile(llama_exe):
        return devices, version_str

    # Read version quickly
    try:
        v_out = subprocess.check_output([llama_exe, "--version"], text=True, stderr=subprocess.STDOUT, timeout=4)
        for line in v_out.splitlines():
            if line.strip().lower().startswith("version:"):
                version_str = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass

    # Query UMA flags from llama-bench if located beside llama-server
    uma_map: dict[str, bool] = {}
    bench_name = "llama-bench.exe" if IS_WINDOWS else "llama-bench"
    bench_exe = os.path.join(os.path.dirname(llama_exe), bench_name)
    if os.path.isfile(bench_exe):
        try:
            b_out = subprocess.check_output([bench_exe, "--list-devices"], text=True, stderr=subprocess.STDOUT, timeout=5)
            for line in b_out.splitlines():
                m_u = re.search(r"ggml_(\w+):\s*(\d+)\s*=\s*(.+?)\s*\|.*uma:\s*(\d)", line)
                if m_u:
                    bname = m_u.group(1).lower()
                    idx = m_u.group(2)
                    prefix = "Vulkan" if bname == "vulkan" else ("CUDA" if bname == "cuda" else ("ROCm" if bname in ("rocm", "hip") else bname.upper()))
                    uma_map[f"{prefix}{idx}"] = (m_u.group(4) == "1")
        except Exception:
            pass

    try:
        out = subprocess.check_output([llama_exe, "--list-devices"], text=True, stderr=subprocess.STDOUT, timeout=5)
        for line in out.splitlines():
            # Format: "  Vulkan0: Intel(R) Iris(R) Xe Graphics (8039 MiB, 7381 MiB free)"
            m = re.match(r"^\s*([A-Za-z]+\d+):\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)", line)
            if m:
                dev_id, dev_name, tot_s, free_s = m.group(1), m.group(2).strip(), int(m.group(3)), int(m.group(4))
                backend = re.sub(r"\d+$", "", dev_id)
                is_uma = uma_map.get(dev_id, _heuristic_is_uma(dev_name, tot_s, ram_total_gb))
                if backend.upper() in ("MTL", "METAL"):
                    is_uma = False  # Apple Silicon unified memory IS high-bandwidth GPU-accelerated!
                devices.append(
                    GpuDevice(
                        id=dev_id,
                        name=dev_name,
                        total_mib=tot_s,
                        free_mib=free_s,
                        is_uma=is_uma,
                        backend=backend,
                    )
                )
    except Exception:
        pass
    return devices, version_str


def detect_hardware(llama_exe: str | None = None) -> HardwareProfile:
    """Profile CPU P/E topology, affinity masks, SIMD level, RAM, and GPU UMA status on any PC."""
    logical = os.cpu_count() or 4
    _, ram_total_gb, _, _ = get_ram_stats()
    cpu_name = _detect_cpu_brand()

    core_groups: list[tuple[int, int]] = []
    if IS_WINDOWS:
        core_groups = _detect_cpu_topology_windows()
    elif IS_LINUX:
        core_groups = _detect_cpu_topology_linux()

    if core_groups:
        _, decode_mask, batch_mask, p_cores, physical = build_core_affinity_masks(core_groups, logical)
        e_cores = max(0, physical - p_cores)
        is_hybrid = e_cores > 0
    elif IS_MACOS:
        try:
            physical = int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True, timeout=2).strip())
        except Exception:
            physical = max(1, logical // 2)
        try:
            p_cores = int(subprocess.check_output(["sysctl", "-n", "hw.perflevel0.physicalcpu"], text=True, timeout=2).strip())
        except Exception:
            p_cores = physical
        e_cores = max(0, physical - p_cores)
        is_hybrid = e_cores > 0
        decode_mask = ""
        batch_mask = ""
    else:
        physical = max(1, logical // 2) if logical >= 4 else logical
        p_cores = physical
        e_cores = 0
        is_hybrid = False
        decode_mask = ""
        batch_mask = ""

    decode_threads = max(1, min(64, p_cores))
    batch_threads = max(decode_threads, min(logical, max(decode_threads + 2, int(logical * 0.75))))
    simd_badge = _detect_simd_badge(cpu_name, llama_exe)
    gpus, llama_ver = _detect_gpus(llama_exe, ram_total_gb)

    return HardwareProfile(
        os_name=f"{'Windows' if IS_WINDOWS else ('macOS' if IS_MACOS else 'Linux')}",
        cpu_name=cpu_name,
        logical_cpus=logical,
        physical_cores=physical,
        p_cores=p_cores,
        e_cores=e_cores,
        is_hybrid=is_hybrid,
        core_groups=core_groups,
        decode_threads=decode_threads,
        batch_threads=batch_threads,
        decode_mask_hex=decode_mask,
        batch_mask_hex=batch_mask,
        simd_badge=simd_badge,
        ram_total_gb=round(ram_total_gb, 1),
        gpus=gpus,
        llama_exe=llama_exe,
        llama_version=llama_ver,
    )


def build_thread_options(hw: HardwareProfile) -> list[int]:
    opts = {hw.decode_threads, hw.physical_cores, hw.batch_threads, hw.logical_cpus}
    if hw.logical_cpus >= 4:
        opts.add(hw.logical_cpus - 1)
    for v in (1, 2, 4, 6, 8, 12, 16, 24, 32):
        if 1 <= v <= hw.logical_cpus:
            opts.add(v)
    return sorted(opts)


# ---------------------------------------------------------------------------
# GGUF Header Inspection & Model Discovery
# ---------------------------------------------------------------------------
def _coalesce_byte_ranges(
    ranges: list[tuple[str, int, int]], max_gap: int = 64
) -> list[tuple[str, int, int]]:
    """Merge adjacent/overlapping (path, start, length) spans within max_gap bytes."""
    out: list[tuple[str, int, int]] = []
    for sp, start, length in ranges:
        if length <= 0:
            continue
        if out and out[-1][0] == sp:
            prev_p, prev_s, prev_l = out[-1]
            prev_end = prev_s + prev_l
            if prev_s <= start <= prev_end + max_gap:
                new_end = max(prev_end, start + length)
                out[-1] = (prev_p, prev_s, new_end - prev_s)
                continue
        out.append((sp, start, length))
    return out


def inspect_gguf_header(path: str) -> dict:
    info = {
        "arch": "unknown",
        "model_name": "",
        "block_count": 0,
        "context_length": 0,
        "experts": 0,
        "experts_used": 0,
        "has_ple": False,
        "has_mtp": False,
        "has_ssm": False,
        "dory2_loops": 0,
        "shards": 1,
        "total_gb": 0.0,
        "active_shard_gb": 0.0,
        "ple_gb": 0.0,
        "dense_gb": 0.0,
        "active_shards": [path] if path else [],
        "prewarm_ranges": [],
    }
    try:
        m = SPLIT_RE.match(os.path.basename(path))
        if m:
            stem, total = m.group(1), int(m.group(3))
            folder = os.path.dirname(path)
            info["shards"] = total
            shard_paths = [os.path.join(folder, f"{stem}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]
        else:
            shard_paths = [path]

        existing_shards = [sp for sp in shard_paths if os.path.isfile(sp)]
        info["total_gb"] = sum(os.path.getsize(sp) for sp in existing_shards) / (1024**3)
        active_shards: list[str] = []
        dense_ranges: list[tuple[str, int, int]] = []
        expert_ranges: list[tuple[str, int, int]] = []
        ple_bytes = 0
        active_bytes = 0
        dense_bytes = 0

        for sp in existing_shards:
            sp_size = os.path.getsize(sp)
            shard_has_ple = False
            shard_has_other = False
            alignment = 32
            shard_tensors: list[tuple[int, str]] = []
            data_start = 0
            with open(sp, "rb") as f:
                if f.read(4) != b"GGUF":
                    continue
                ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
                if ver not in (2, 3):
                    continue

                def rs() -> str:
                    n = struct.unpack("<Q", f.read(8))[0]
                    return f.read(n).decode("utf-8", "replace")

                def sv(t: int):
                    sz_fmt = {
                        0: (1, "<B"), 1: (1, "<b"), 2: (2, "<H"), 3: (2, "<h"),
                        4: (4, "<I"), 5: (4, "<i"), 6: (4, "<f"), 7: (1, "<?"),
                        10: (8, "<Q"), 11: (8, "<q"), 12: (8, "<d"),
                    }
                    if t in sz_fmt:
                        n, fmt = sz_fmt[t]
                        return struct.unpack(fmt, f.read(n))[0]
                    if t == 8:
                        return rs()
                    if t == 9:
                        et, el = struct.unpack("<IQ", f.read(12))
                        for _ in range(el):
                            sv(et)
                        return None
                    return None

                for _ in range(nkv):
                    k = rs()
                    vt = struct.unpack("<I", f.read(4))[0]
                    v = sv(vt)
                    if k == "general.architecture" and isinstance(v, str):
                        info["arch"] = v
                    elif k == "general.name" and isinstance(v, str):
                        info["model_name"] = v
                    elif k == "general.alignment" and isinstance(v, int) and v > 0:
                        alignment = v
                    elif k.endswith(".block_count") and isinstance(v, int):
                        info["block_count"] = v
                    elif k.endswith(".context_length") and isinstance(v, int):
                        info["context_length"] = v
                    elif k.endswith(".expert_count") and isinstance(v, int):
                        info["experts"] = v
                    elif k.endswith(".expert_used_count") and isinstance(v, int):
                        info["experts_used"] = v
                    elif k.endswith(".embedding_length_per_layer_input") or ".ple." in k:
                        info["has_ple"] = True
                    elif k == "dory2.num_loops" and isinstance(v, int):
                        info["dory2_loops"] = v
                    elif ".ssm." in k or ".shortconv." in k:
                        info["has_ssm"] = True

                for _ in range(nt):
                    tname = rs()
                    nd = struct.unpack("<I", f.read(4))[0]
                    if nd > 0:
                        f.read(nd * 8)
                    _ttype, rel_off = struct.unpack("<IQ", f.read(12))
                    shard_tensors.append((rel_off, tname))
                    low_t = tname.lower()
                    if "per_layer_token_embd" in low_t or ".ple." in low_t:
                        info["has_ple"] = True
                        shard_has_ple = True
                    else:
                        shard_has_other = True
                    if "nextn" in low_t or ".mtp." in low_t:
                        info["has_mtp"] = True
                    if ".ssm." in low_t or ".shortconv." in low_t:
                        info["has_ssm"] = True

                header_end = f.tell()
                data_start = ((header_end + alignment - 1) // alignment) * alignment

            sorted_t = sorted(shard_tensors, key=lambda x: x[0])
            has_real_offsets = (
                bool(sorted_t)
                and sp_size > data_start
                and (data_start + sorted_t[-1][0] < sp_size)
                and (len(sorted_t) == 1 or sorted_t[-1][0] > sorted_t[0][0])
            )
            if has_real_offsets:
                if shard_has_other:
                    active_bytes += data_start
                    dense_bytes += data_start
                    dense_ranges.append((sp, 0, data_start))
                    active_shards.append(sp)
                else:
                    ple_bytes += data_start

                for idx, (rel_off, tname) in enumerate(sorted_t):
                    abs_start = data_start + rel_off
                    abs_end = (data_start + sorted_t[idx + 1][0]) if (idx + 1 < len(sorted_t)) else sp_size
                    sz = max(0, abs_end - abs_start)
                    if sz <= 0:
                        continue
                    low_t = tname.lower()
                    if "per_layer_token_embd" in low_t or ".ple." in low_t:
                        ple_bytes += sz
                    else:
                        active_bytes += sz
                        if "_exps." in low_t:
                            expert_ranges.append((sp, abs_start, sz))
                        else:
                            dense_bytes += sz
                            dense_ranges.append((sp, abs_start, sz))
            else:
                if shard_has_ple and not shard_has_other:
                    ple_bytes += sp_size
                else:
                    active_bytes += sp_size
                    dense_bytes += sp_size
                    active_shards.append(sp)
                    if sp_size > 0:
                        dense_ranges.append((sp, 0, sp_size))

        if not active_shards and existing_shards:
            active_shards = [existing_shards[0]]
            active_bytes = os.path.getsize(existing_shards[0])
        info["active_shards"] = active_shards
        info["active_shard_gb"] = active_bytes / (1024**3)
        info["ple_gb"] = ple_bytes / (1024**3)
        info["dense_gb"] = dense_bytes / (1024**3)
        info["prewarm_ranges"] = _coalesce_byte_ranges(dense_ranges) + _coalesce_byte_ranges(expert_ranges)
    except Exception:
        pass
    return info


def discover_models(models_dir: str) -> list[dict]:
    os.makedirs(models_dir, exist_ok=True)
    raw = sorted(
        glob.glob(os.path.join(models_dir, "*.gguf"))
        + glob.glob(os.path.join(models_dir, "*", "*.gguf"))
    )
    models = []
    seen = set()
    for p in raw:
        ap = os.path.abspath(p)
        if ap in seen:
            continue
        seen.add(ap)
        m = SPLIT_RE.match(os.path.basename(ap))
        if m and int(m.group(2)) != 1:
            continue
        meta = inspect_gguf_header(ap)
        models.append({"path": ap, "name": os.path.basename(ap), **meta})
    return models


def derive_model_alias(model_info: dict | None) -> str:
    if not model_info:
        return "local-model"
    raw = model_info.get("model_name") or os.path.splitext(model_info.get("name", "local-model"))[0]
    raw = re.sub(r"-00001-of-\d{5}$", "", raw, flags=re.IGNORECASE)
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw).strip("-").lower()
    return slug or "local-model"


# ---------------------------------------------------------------------------
# HTTP & Prometheus Helpers
# ---------------------------------------------------------------------------
def fetch_json(url: str, api_key: str, timeout: float = 0.5):
    req = urllib.request.Request(url)
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def fetch_text(url: str, api_key: str, timeout: float = 0.5):
    req = urllib.request.Request(url)
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None


def parse_prometheus_metrics(raw: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if not raw:
        return metrics
    for line in raw.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            key = parts[0].split("{")[0]
            try:
                metrics[key] = float(parts[1])
            except ValueError:
                pass
    return metrics


# ---------------------------------------------------------------------------
# Unified Engine Controller
# ---------------------------------------------------------------------------
class EngineController:
    def __init__(
        self,
        *,
        models_dir: str = DEFAULT_MODELS_DIR,
        config_path: str = DEFAULT_CONFIG_PATH,
        bench_path: str | None = None,
        llama_exe: str | None = None,
        basalt_exe: str | None = None,
        model_path: str | None = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        api_key: str | None = None,
        alias: str | None = None,
        ctx: int | None = None,
        threads: int | None = None,
    ):
        self.models_dir = os.path.abspath(models_dir)
        self.config_path = os.path.abspath(config_path)
        self.bench_path = os.path.abspath(bench_path) if bench_path else None
        self.host = host
        self.port = int(port)
        self.lock = threading.Lock()
        self.job = create_kill_on_close_job()

        self.llama_exe = find_llama_server(llama_exe, self.config_path)
        self.basalt_exe = find_basalt_server(basalt_exe, self.config_path)
        self.hw = detect_hardware(self.llama_exe)
        self.thread_options = build_thread_options(self.hw)

        # Load config first for defaults like api_key / alias
        saved = self._read_config_raw()

        self.api_key = api_key if api_key is not None else str(saved.get("api_key", "strata-local"))
        self.alias_cfg = alias if alias is not None else str(saved.get("alias", "auto"))

        # Discover initial model (prefer saved model basename if present)
        if model_path and os.path.isfile(model_path):
            ap = os.path.abspath(model_path)
            self.model_info = {"path": ap, "name": os.path.basename(ap), **inspect_gguf_header(ap)}
        else:
            found = discover_models(self.models_dir)
            saved_model = str(saved.get("model") or "").strip()
            chosen = next((m for m in found if m.get("name") == saved_model), None) if saved_model else None
            self.model_info = chosen or (found[0] if found else None)

        # Default optimal settings for the host hardware
        self.backend_idx = 0  # auto_basalt
        self.mode_idx = 0  # auto_max
        self.perf_idx = 0  # max_beast
        self.ctx_idx = CTX_OPTIONS.index(20480)
        self.thread_idx = self.thread_options.index(self.hw.decode_threads)
        self.cpu_strict = True
        self.auto_prewarm = True
        self.kv_idx = 0  # q4_0
        self.flash_attn = True
        self.spec_idx = 0  # none
        self.reasoning_idx = 0  # off
        self.think_budget_idx = THINK_BUDGET_OPTIONS.index(192)
        self.dory_loops_idx = DORY_LOOP_OPTIONS.index(2)  # k=2 accurate speed sweet spot
        self.disk_cache = True
        self.prompt_cache_dir = os.path.join(
            os.path.dirname(self.config_path) or PROJECT_ROOT,
            ".strata-cache",
            "prompt-cache",
        )
        self.ngl_idx = 0  # 99
        self.moe_cache_idx = self._default_moe_cache_idx()
        self.slots_idx = 0  # 1 slot for max single-user speed
        self.dirty = False

        self._apply_config_dict(saved)

        if ctx is not None and ctx in CTX_OPTIONS:
            self.ctx_idx = CTX_OPTIONS.index(ctx)
        if threads is not None:
            if threads not in self.thread_options:
                self.thread_options = sorted({*self.thread_options, threads})
            self.thread_idx = self.thread_options.index(threads)

        # Runtime state
        self.proc = None
        self._active_runner = "llama_cpp"
        self.logs: deque[str] = deque(maxlen=2000)
        self.start_time = time.time()
        self.boot_time = time.time()
        self.last_tps = 0.0
        self.prefill_tps = 0.0
        self.prompt_progress: tuple[int, float] | None = None
        self.compute_status_str = self.describe_compute_target()

        self.tps_h: deque[float] = deque(maxlen=120)
        self.pp_h: deque[float] = deque(maxlen=120)
        self.cpu_h: deque[float] = deque(maxlen=120)
        self.ram_h: deque[float] = deque(maxlen=120)
        self.disk_h: deque[float] = deque(maxlen=120)

        self.prev_read_bytes = 0
        self.prev_io_time = time.time()
        self.disk_read_mbs = 0.0
        self.toast = ""
        self.toast_until = 0.0

        self._cpu_sampler = CpuSampler()
        self.tel = {
            "cpu_pct": 0.0,
            "ram_used_gb": 0.0,
            "ram_total_gb": self.hw.ram_total_gb,
            "ram_pct": 0.0,
            "ws_gb": 0.0,
            "priv_gb": 0.0,
            "disk_free_gb": 0.0,
            "disk_total_gb": 0.0,
            "disk_pct": 0.0,
            "disk_label": get_disk_root(self.models_dir),
            "health_ok": False,
            "active_slots": 0,
            "ctx_used": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "pred_tps": 0.0,
            "prompt_tps": 0.0,
            "draft_tot": 0,
            "draft_acc": 0,
        }

        # Pre-warm state
        self.prewarm_running = False
        self.prewarm_stop = False
        self.prewarm_pct = 0.0
        self.prewarm_status = "Idle"
        self._auto_prewarm_done_for_pid = 0

        # Bench, Auto-tune, Verify
        self.bench_running = False
        self.autotune_running = False
        self.autotune_status = ""
        self.bench_results: list[dict] = self._load_bench_history()
        self.verify_status: dict | None = None
        self._models_cache: tuple[list[dict], float] = ([], 0.0)

    def _default_moe_cache_idx(self) -> int:
        dg = self.hw.best_discrete_gpu
        if not dg:
            return MOE_CACHE_OPTIONS.index(768)
        avail = max(0, dg.free_mib - 2048)
        best = 0
        for val in MOE_CACHE_OPTIONS:
            if val <= avail:
                best = val
        return MOE_CACHE_OPTIONS.index(best)

    @property
    def server_aliases(self) -> str:
        if self.alias_cfg and self.alias_cfg.lower() != "auto":
            cleaned = ",".join(p.strip() for p in self.alias_cfg.split(",") if p.strip())
            if cleaned:
                return cleaned
        return derive_model_alias(self.model_info)

    @property
    def active_alias(self) -> str:
        return self.server_aliases.split(",", 1)[0]

    @property
    def engine_base_url(self) -> str:
        connect_host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        return f"http://{connect_host}:{self.port}"

    def set_toast(self, msg: str, duration: float = 3.5):
        self.toast = msg
        self.toast_until = time.time() + duration

    # ---- Persistence ------------------------------------------------------
    def _read_config_raw(self) -> dict:
        if not os.path.isfile(self.config_path):
            return {}
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _apply_config_dict(self, cfg: dict):
        if not cfg:
            return
        for i, b in enumerate(BACKENDS):
            if b["id"] == cfg.get("backend_id"):
                self.backend_idx = i
        for i, m in enumerate(MODES):
            if m["id"] == cfg.get("mode_id"):
                self.mode_idx = i
        for i, p in enumerate(PERF_PROFILES):
            if p["id"] == cfg.get("perf_id"):
                self.perf_idx = i
        if cfg.get("ctx") in CTX_OPTIONS:
            self.ctx_idx = CTX_OPTIONS.index(cfg["ctx"])
        saved_t = cfg.get("threads")
        if isinstance(saved_t, int) and saved_t in self.thread_options:
            self.thread_idx = self.thread_options.index(saved_t)
        elif saved_t == "auto":
            self.thread_idx = self.thread_options.index(self.hw.decode_threads)
        if isinstance(cfg.get("cpu_strict"), bool):
            self.cpu_strict = cfg["cpu_strict"]
        if isinstance(cfg.get("auto_prewarm"), bool):
            self.auto_prewarm = cfg["auto_prewarm"]
        if cfg.get("kv") in KV_OPTIONS:
            self.kv_idx = KV_OPTIONS.index(cfg["kv"])
        if isinstance(cfg.get("flash_attn"), bool):
            self.flash_attn = cfg["flash_attn"]
        if cfg.get("spec") in SPEC_OPTIONS:
            self.spec_idx = SPEC_OPTIONS.index(cfg["spec"])
        if cfg.get("reasoning") in REASONING_OPTIONS:
            self.reasoning_idx = REASONING_OPTIONS.index(cfg["reasoning"])
        if cfg.get("think_budget") in THINK_BUDGET_OPTIONS:
            self.think_budget_idx = THINK_BUDGET_OPTIONS.index(cfg["think_budget"])
        if cfg.get("dory_loops") in DORY_LOOP_OPTIONS:
            self.dory_loops_idx = DORY_LOOP_OPTIONS.index(cfg["dory_loops"])
        if isinstance(cfg.get("disk_cache"), bool):
            self.disk_cache = cfg["disk_cache"]
        if cfg.get("ngl") in NGL_OPTIONS:
            self.ngl_idx = NGL_OPTIONS.index(cfg["ngl"])
        if cfg.get("moe_cache") in MOE_CACHE_OPTIONS:
            self.moe_cache_idx = MOE_CACHE_OPTIONS.index(cfg["moe_cache"])
        if cfg.get("slots") in SLOTS_OPTIONS:
            self.slots_idx = SLOTS_OPTIONS.index(cfg["slots"])

    def to_config_dict(self) -> dict:
        d = {
            "backend_id": BACKENDS[self.backend_idx]["id"],
            "mode_id": MODES[self.mode_idx]["id"],
            "perf_id": PERF_PROFILES[self.perf_idx]["id"],
            "ctx": CTX_OPTIONS[self.ctx_idx],
            "threads": self.thread_options[self.thread_idx],
            "cpu_strict": self.cpu_strict,
            "auto_prewarm": self.auto_prewarm,
            "kv": KV_OPTIONS[self.kv_idx],
            "flash_attn": self.flash_attn,
            "spec": SPEC_OPTIONS[self.spec_idx],
            "reasoning": REASONING_OPTIONS[self.reasoning_idx],
            "think_budget": THINK_BUDGET_OPTIONS[self.think_budget_idx],
            "dory_loops": DORY_LOOP_OPTIONS[self.dory_loops_idx],
            "disk_cache": self.disk_cache,
            "ngl": NGL_OPTIONS[self.ngl_idx],
            "moe_cache": MOE_CACHE_OPTIONS[self.moe_cache_idx],
            "slots": SLOTS_OPTIONS[self.slots_idx],
            "model": self.model_info["name"] if self.model_info else "",
            "api_key": self.api_key,
            "alias": self.alias_cfg,
        }
        return d

    def save_config(self):
        try:
            parent = os.path.dirname(self.config_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(self.to_config_dict(), f, indent=2)
        except Exception:
            pass

    def _load_bench_history(self) -> list[dict]:
        if not self.bench_path or not os.path.isfile(self.bench_path):
            return []
        try:
            with open(self.bench_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_bench_history(self):
        if not self.bench_path:
            return
        try:
            with open(self.bench_path, "w", encoding="utf-8") as f:
                json.dump(self.bench_results[-60:], f, indent=2)
        except Exception:
            pass

    # ---- Settings & Presets -----------------------------------------------
    def set_setting(self, key: str, value) -> bool:
        with self.lock:
            try:
                if key == "backend" and int(value) in range(len(BACKENDS)):
                    self.backend_idx = int(value)
                elif key == "mode" and int(value) in range(len(MODES)):
                    self.mode_idx = int(value)
                elif key == "perf" and int(value) in range(len(PERF_PROFILES)):
                    self.perf_idx = int(value)
                elif key == "ctx" and int(value) in range(len(CTX_OPTIONS)):
                    self.ctx_idx = int(value)
                elif key == "threads" and int(value) in range(len(self.thread_options)):
                    self.thread_idx = int(value)
                elif key == "cpu_strict":
                    self.cpu_strict = bool(value)
                elif key == "auto_prewarm":
                    self.auto_prewarm = bool(value)
                elif key == "kv" and int(value) in range(len(KV_OPTIONS)):
                    self.kv_idx = int(value)
                elif key == "flash_attn":
                    self.flash_attn = bool(value)
                elif key == "spec" and int(value) in range(len(SPEC_OPTIONS)):
                    self.spec_idx = int(value)
                elif key == "reasoning" and int(value) in range(len(REASONING_OPTIONS)):
                    self.reasoning_idx = int(value)
                elif key == "think_budget" and int(value) in range(len(THINK_BUDGET_OPTIONS)):
                    self.think_budget_idx = int(value)
                elif key == "dory_loops" and int(value) in range(len(DORY_LOOP_OPTIONS)):
                    self.dory_loops_idx = int(value)
                elif key == "disk_cache":
                    self.disk_cache = bool(value)
                elif key == "ngl" and int(value) in range(len(NGL_OPTIONS)):
                    self.ngl_idx = int(value)
                elif key == "moe_cache" and int(value) in range(len(MOE_CACHE_OPTIONS)):
                    self.moe_cache_idx = int(value)
                elif key == "slots" and int(value) in range(len(SLOTS_OPTIONS)):
                    self.slots_idx = int(value)
                else:
                    return False
            except Exception:
                return False
            self.dirty = True
            return True

    def apply_preset(self, num: int):
        with self.lock:
            if num == 1:
                # Auto Max Speed for this PC & model
                self.mode_idx = 0
                self.perf_idx = 0
                self.ctx_idx = CTX_OPTIONS.index(20480)
                self.thread_idx = self.thread_options.index(self.hw.decode_threads)
                self.cpu_strict = True
                self.auto_prewarm = True
                self.kv_idx = 0  # q4_0
                self.flash_attn = True
                self.spec_idx = 0
                self.reasoning_idx = 0
                self.slots_idx = 0
                self.set_toast("Preset F1: Auto Max Speed (press [R] to apply)")
            elif num == 2:
                # Smooth 80% Multitask
                self.mode_idx = 0
                self.perf_idx = 2
                self.ctx_idx = CTX_OPTIONS.index(16384)
                smooth_t = max(1, self.hw.decode_threads - (1 if self.hw.decode_threads >= 4 else 0))
                if smooth_t not in self.thread_options:
                    smooth_t = self.hw.decode_threads
                self.thread_idx = self.thread_options.index(smooth_t)
                self.cpu_strict = True
                self.auto_prewarm = True
                self.kv_idx = 0
                self.flash_attn = True
                self.spec_idx = 0
                self.reasoning_idx = 0
                self.set_toast("Preset F2: Smooth Multitask (press [R] to apply)")
            elif num == 3:
                # High-Quality Long Context (iq4_nl KV)
                self.mode_idx = 0
                self.perf_idx = 0
                self.ctx_idx = CTX_OPTIONS.index(32768)
                self.thread_idx = self.thread_options.index(self.hw.decode_threads)
                self.cpu_strict = True
                self.auto_prewarm = True
                self.kv_idx = KV_OPTIONS.index("iq4_nl")
                self.flash_attn = True
                self.spec_idx = 0
                self.reasoning_idx = 1  # auto
                self.set_toast("Preset F3: High-Quality Long Context iq4_nl (press [R] to apply)")
            self.dirty = True

    def effective_threads(self) -> int:
        raw_t = self.thread_options[self.thread_idx]
        cap_frac = PERF_PROFILES[self.perf_idx].get("cap_frac")
        if cap_frac:
            cap = max(1, int(self.hw.logical_cpus * cap_frac))
            return min(raw_t, cap)
        return raw_t

    def effective_batch_threads(self) -> int:
        eff_t = self.effective_threads()
        if self.perf_idx == 2:  # smooth_80
            return eff_t
        return max(eff_t, self.hw.batch_threads)

    def resolve_effective_mode(self) -> str:
        """
        Resolve `auto_max` into concrete backend:
        - `cpu_turbo` when no discrete GPU exists (or only UMA iGPU like Intel Iris Xe / AMD Radeon APU)
        - `dense_fit` when a discrete GPU has enough VRAM for the active model weights + overhead
        - `moe_4tier` when model is MoE and exceeds discrete VRAM
        - `dense_fit` otherwise when a discrete GPU exists
        """
        mode_id = MODES[self.mode_idx]["id"]
        if mode_id != "auto_max":
            return mode_id
        dg = self.hw.best_discrete_gpu
        if not dg:
            return "cpu_turbo"
        mi = self.model_info or {}
        active_gb = float(mi.get("active_shard_gb") or mi.get("total_gb") or 0.0)
        vram_gb = dg.total_mib / 1024.0
        if active_gb > 0 and vram_gb >= (active_gb + 1.5):
            return "dense_fit"
        if mi.get("experts", 0) > 0:
            return "moe_4tier"
        return "dense_fit"

    def resolve_active_runner(self, override: dict | None = None) -> str:
        """Select `basalt_cpu` (native C++20 AVX-512 VNNI engine) when available & compatible, else `llama_cpp`."""
        ov = override or {}
        forced = ov.get("runner")
        if forced in ("basalt_cpu", "llama_cpp"):
            if forced == "basalt_cpu" and (not self.basalt_exe or not os.path.isfile(self.basalt_exe)):
                return "llama_cpp"
            return forced

        backend_id = BACKENDS[self.backend_idx]["id"]
        if backend_id == "llama_cpp":
            return "llama_cpp"
        if not self.basalt_exe or not os.path.isfile(self.basalt_exe):
            return "llama_cpp"

        mi = self.model_info or {}
        if mi.get("arch") != "lfm2moe":
            return "llama_cpp"

        total_gb = float(mi.get("total_gb") or 0.0)
        ram_gb = self.hw.ram_total_gb or 16.0
        if total_gb > 0 and ram_gb < (total_gb + 2.5):
            return "llama_cpp"

        if backend_id == "basalt_cpu":
            return "basalt_cpu"

        # auto_basalt: activate on AVX-512 hosts whenever effective compute mode is pure CPU
        eff_mode = ov.get("eff_mode", self.resolve_effective_mode())
        if eff_mode == "cpu_turbo" and "AVX-512" in (self.hw.simd_badge or ""):
            return "basalt_cpu"
        return "llama_cpp"

    def build_basalt_flags(self, override: dict | None = None) -> list[str]:
        ov = override or {}
        ctx = CTX_OPTIONS[self.ctx_idx]
        reas = REASONING_OPTIONS[self.reasoning_idx]
        tb_val = 0 if reas == "off" else int(ov.get("think_budget", THINK_BUDGET_OPTIONS[self.think_budget_idx]))
        if "t" in ov:
            bt = int(ov["t"])
        elif self.perf_idx != 2 and self.thread_options[self.thread_idx] == self.hw.decode_threads:
            # Empirical optimum on AVX-512 SMT CPUs (e.g. 6T on 4C/8T): max prefill + steady-state decode
            bt = self.effective_batch_threads()
        else:
            bt = self.effective_threads()
        spec = ov.get("spec", SPEC_OPTIONS[self.spec_idx])
        spec_on = bool(ov.get("basalt_spec", spec != "off"))
        return [
            "-c", str(ctx),
            "-t", str(bt),
            "--reasoning", reas,
            "--reasoning-budget", str(tb_val),
            "--spec-draft", "1" if spec_on else "0",
        ]

    def preview_flags(self, override: dict | None = None) -> list[str]:
        if self.resolve_active_runner(override) == "basalt_cpu":
            return self.build_basalt_flags(override)
        return self.build_flags(override)

    def describe_compute_target(self) -> str:
        if self.resolve_active_runner() == "basalt_cpu":
            uma_tag = " (UMA Bypass)" if self.hw.has_only_uma_gpu else ""
            return f"Basalt-CPU {self.hw.simd_badge} VNNI{uma_tag}"
        eff = self.resolve_effective_mode()
        if eff == "cpu_turbo":
            pin = f" {self.hw.decode_mask_hex}" if (self.cpu_strict and self.hw.decode_mask_hex and self.effective_threads() == self.hw.decode_threads) else ""
            uma_tag = " (UMA Bypass)" if self.hw.has_only_uma_gpu else ""
            return f"CPU {self.hw.simd_badge}{pin}{uma_tag}"
        g = self.hw.best_gpu
        gid = g.id if g else "Vulkan0"
        if eff == "moe_4tier":
            return f"{gid} + CPU MoE ({MOE_CACHE_OPTIONS[self.moe_cache_idx]}M cache)"
        return f"{gid} Auto-Fit"

    def build_flags(self, override: dict | None = None) -> list[str]:
        ov = override or {}
        eff_mode = ov.get("eff_mode", self.resolve_effective_mode())
        perf = PERF_PROFILES[ov.get("perf_idx", self.perf_idx)]
        ngl = NGL_OPTIONS[self.ngl_idx]
        moe_cache = MOE_CACHE_OPTIONS[self.moe_cache_idx]
        ctx = CTX_OPTIONS[self.ctx_idx]
        eff_t = int(ov.get("t", self.effective_threads()))
        eff_tb = int(ov.get("tb", self.effective_batch_threads()))
        cpu_strict = bool(ov.get("cpu_strict", self.cpu_strict))
        kv = KV_OPTIONS[self.kv_idx]
        spec = ov.get("spec", SPEC_OPTIONS[self.spec_idx])
        reas = REASONING_OPTIONS[self.reasoning_idx]
        fa = "on" if self.flash_attn else "off"
        slots = SLOTS_OPTIONS[self.slots_idx]

        mi = self.model_info or {}
        arch = str(mi.get("arch") or "")
        has_ple = bool(mi.get("has_ple"))
        total_gb = float(mi.get("total_gb") or 0.0)
        ram_gb = self.hw.ram_total_gb or 16.0

        # Lazy PLE: stream huge PLE shards from NVMe when RAM can't hold everything comfortably
        if has_ple:
            lzm = "on" if ram_gb < (total_gb + 4.5) else "off"
        else:
            lzm = "auto"

        # Unlock GGML_CPU_REPACK (-lm none) on CPU when model fits comfortably in RAM without PLE
        use_repack = (
            eff_mode == "cpu_turbo"
            and not has_ple
            and total_gb > 0.0
            and ram_gb >= (total_gb + 4.0)
        )
        load_mode = str(ov.get("load_mode") or ("none" if use_repack else "mmap"))

        # Adaptive prompt cache & SSM checkpoints based on RAM budget
        if ram_gb < 20:
            cram = "256"
            ctx_cp = "4"
        elif ram_gb < 40:
            cram = "1024"
            ctx_cp = "12"
        else:
            cram = "2048"
            ctx_cp = "16"

        flags = [
            "-lm", load_mode,
            "-lzm", lzm,
            "-c", str(ctx),
            "-np", str(slots),
            "-cram", cram,
            "--ctx-checkpoints", ctx_cp,
            "--cache-reuse", "256",
            "--no-warmup",
            "-t", str(eff_t),
            "-tb", str(eff_tb),
        ]

        # Elastic Latent Recurrence loop count for Dory2 (default k=2 accuracy/speed sweet spot)
        if arch == "dory2":
            k_loops = int(ov.get("dory_loops", DORY_LOOP_OPTIONS[self.dory_loops_idx]))
            flags += ["--override-kv", f"dory2.num_loops=int:{k_loops}"]

        # Split physical-core decode affinity vs SMT batch affinity
        use_split_masks = ov.get("use_split_masks", True)
        if cpu_strict and self.hw.core_groups and self.hw.logical_cpus <= 64:
            if use_split_masks and eff_t == self.hw.decode_threads and self.hw.decode_mask_hex:
                flags += ["-C", self.hw.decode_mask_hex, "--cpu-strict", "1"]
                if self.hw.batch_mask_hex:
                    flags += ["-Cb", self.hw.batch_mask_hex, "--cpu-strict-batch", "0"]
            else:
                sub_t = build_submask_hex(self.hw.core_groups, eff_t, self.hw.logical_cpus)
                if sub_t:
                    flags += ["-C", sub_t, "--cpu-strict", "1"]
                else:
                    flags += ["--cpu-strict", "1"]
                sub_tb = build_submask_hex(self.hw.core_groups, eff_tb, self.hw.logical_cpus)
                if sub_tb:
                    flags += ["-Cb", sub_tb, "--cpu-strict-batch", "0"]
        else:
            flags += ["--cpu-strict", "1" if cpu_strict else "0"]

        flags += [
            "--poll", perf["poll"],
            "--poll-batch", perf["poll_batch"],
            "--prio", perf["prio"],
            "--prio-batch", perf["prio_batch"],
            "-b", perf["b"],
            "-ub", perf["ub"],
            "-ctk", kv,
            "-ctv", kv,
            "-fa", fa,
        ]
        tb_val = int(ov.get("think_budget", THINK_BUDGET_OPTIONS[self.think_budget_idx]))
        if reas == "off":
            flags += ["--reasoning", "off", "--reasoning-budget", "0", "--no-reasoning-preserve"]
        elif reas == "auto":
            flags += ["--reasoning", "auto", "--reasoning-budget", str(tb_val), "--no-reasoning-preserve"]
        else:
            flags += ["--reasoning", "on", "--reasoning-budget", str(tb_val)]

        if bool(ov.get("disk_cache", self.disk_cache)) and os.path.isdir(self.prompt_cache_dir):
            flags += ["-cdisk", self.prompt_cache_dir, "--cache-disk-max-size", "2048"]

        # Speculative decoding (guard draft-mtp when model lacks MTP head)
        if spec == "draft-mtp":
            if not mi or mi.get("has_mtp", True):
                flags += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-n-min", "1"]
        elif spec != "none":
            flags += ["--spec-type", spec]

        # Compute backend routing
        if eff_mode == "cpu_turbo":
            flags += ["--device", "none", "--no-op-offload", "-ngl", "0"]
        elif eff_mode == "moe_4tier":
            g = self.hw.best_gpu
            gid = g.id if g else "Vulkan0"
            flags += [
                "--device", gid,
                "-ngl", str(ngl),
                "--cpu-moe",
                "--moe-cache-mib", str(moe_cache),
                "--moe-cache-cpu-share", "0.5",
            ]
        else:
            dgs = self.hw.discrete_gpus
            if len(dgs) > 1:
                dev_str = ",".join(g.id for g in dgs)
                flags += ["--device", dev_str, "-sm", "row", "-ngl", str(ngl), "-fit", "on"]
            else:
                g = self.hw.best_gpu
                gid = g.id if g else "Vulkan0"
                flags += ["--device", gid, "-ngl", str(ngl), "-fit", "on"]
        return flags

    # ---- Lifecycle --------------------------------------------------------
    def stop(self):
        self.prewarm_stop = True
        proc = self.proc
        self.proc = None
        if proc:
            pid = proc.pid
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                pass
            if proc.poll() is None:
                if IS_WINDOWS:
                    try:
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                        )
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                else:
                    try:
                        os.killpg(os.getpgid(pid), 9)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
        self.disk_read_mbs = 0.0
        self.prev_read_bytes = 0
        self.prompt_progress = None

    def shutdown_all(self):
        self.stop()
        terminate_job(self.job)
        self.job = None

    def start(self, save: bool = True, flag_override: dict | None = None):
        if save:
            self.save_config()
        self.stop()
        cleanup_orphan_on_port(self.port)
        self.dirty = False
        self.logs.clear()
        self.start_time = time.time()
        self.prev_read_bytes = 0
        self.prev_io_time = time.time()
        self.prefill_tps = 0.0
        self.prompt_progress = None
        self._auto_prewarm_done_for_pid = 0
        self.prewarm_stop = False
        self.compute_status_str = self.describe_compute_target()

        runner = self.resolve_active_runner(flag_override)
        self._active_runner = runner

        if runner != "basalt_cpu" and (not self.llama_exe or not os.path.isfile(self.llama_exe)):
            self.logs.append("[ERROR] llama-server binary not found!")
            self.logs.append(f"[HINT] Install with: {llama_install_hint()}")
            self.logs.append("       Or pass --llama-exe /path/to/llama-server")
            return

        if not self.model_info:
            self.logs.append(f"[STANDBY] No .gguf model found in {self.models_dir}")
            self.logs.append(f"1. Place a .gguf model in {self.models_dir}")
            self.logs.append("2. Select/refresh model in the UI")
            return

        perf = PERF_PROFILES[self.perf_idx]
        if runner == "basalt_cpu":
            flags = self.build_basalt_flags(flag_override)
            cmd = [
                self.basalt_exe,
                "-m", self.model_info["path"],
                "--alias", self.server_aliases,
                "--host", self.host,
                "--port", str(self.port),
                "--api-key", self.api_key,
                *flags,
                "--metrics",
            ]
            self.prewarm_pct = 100.0
            self.prewarm_status = "100% Repacked in 64B VNNI RAM"
            self.logs.append(f"[HW] {self.hw.cpu_name} | {self.hw.summary_badge()} | {self.hw.ram_total_gb:.1f} GB RAM")
            self.logs.append(f"[ENGINE] Basalt-CPU Native C++20 AVX-512 VNNI | Profile: {perf['label']}")
            self.logs.append(f"[FLAGS] {' '.join(flags)}")
            try:
                self.proc = start_contained_process(cmd, perf, self.job)
                threading.Thread(target=self._read_output, args=(self.proc,), daemon=True).start()
            except Exception as e:
                self.logs.append(f"[ERROR] Failed to start strata-basalt: {e}")
            return

        if self.disk_cache:
            try:
                os.makedirs(self.prompt_cache_dir, exist_ok=True)
            except Exception:
                pass
        flags = self.build_flags(flag_override)
        cmd = [
            self.llama_exe,
            "-m", self.model_info["path"],
            "--alias", self.server_aliases,
            "--host", self.host,
            "--port", str(self.port),
            "--api-key", self.api_key,
            *flags,
            "--metrics",
        ]
        self.logs.append(f"[HW] {self.hw.cpu_name} | {self.hw.summary_badge()} | {self.hw.ram_total_gb:.1f} GB RAM")
        self.logs.append(f"[ENGINE] {MODES[self.mode_idx]['label']} -> {self.resolve_effective_mode()} | Profile: {perf['label']}")
        if SPEC_OPTIONS[self.spec_idx] == "draft-mtp" and not self.model_info.get("has_mtp", False):
            self.logs.append("[NOTE] Model has no MTP draft head — ignoring draft-mtp")
        self.logs.append(f"[FLAGS] {' '.join(flags)}")
        try:
            self.proc = start_contained_process(cmd, perf, self.job)
            threading.Thread(target=self._read_output, args=(self.proc,), daemon=True).start()
        except Exception as e:
            self.logs.append(f"[ERROR] Failed to start llama-server: {e}")

    def _read_output(self, proc):
        if proc.stdout is None:
            return
        for line in proc.stdout:
            clean = line.rstrip()
            if not clean:
                continue
            self.logs.append(clean)
            m_prog = re.search(
                r"prompt processing, n_tokens = (\d+), progress = ([\d.]+), t =\s*[\d.]+ s /\s*([\d.]+) tokens per second",
                clean,
            )
            if m_prog:
                self.prompt_progress = (int(m_prog.group(1)), float(m_prog.group(2)) * 100.0)
                self.prefill_tps = float(m_prog.group(3))
                continue
            m_off = re.search(r"offloaded\s+(\d+/\d+)\s+layers to GPU", clean, re.IGNORECASE)
            if m_off:
                g = self.hw.best_gpu
                gid = g.id if g else "GPU"
                self.compute_status_str = f"{gid} {m_off.group(1)} layers"
            if "eval time" in clean and "prompt eval" not in clean:
                m_tps = re.search(r"(\d+\.\d+)\s+tokens per second", clean)
                if m_tps:
                    self.last_tps = float(m_tps.group(1))
                    self.tps_h.append(self.last_tps)
                    self.prompt_progress = None

    def select_model(self, path: str) -> bool:
        if not path or not os.path.isfile(path):
            return False
        ap = os.path.abspath(path)
        self.model_info = {"path": ap, "name": os.path.basename(ap), **inspect_gguf_header(ap)}
        self.start(save=True)
        return True

    def models(self, force: bool = False) -> list[dict]:
        cached, ts = self._models_cache
        if force or time.time() - ts > 10:
            try:
                cached = discover_models(self.models_dir)
                self._models_cache = (cached, time.time())
            except Exception:
                pass
        return self._models_cache[0]

    # ---- Inference-Aware Auto Pre-Warm ------------------------------------
    def prewarm_async(self, auto: bool = False):
        if self.prewarm_running or not self.model_info:
            return
        self.prewarm_running = True
        self.prewarm_stop = False
        self.prewarm_pct = 0.0
        self.prewarm_status = "Auto-warming active weights..." if auto else "Warming active weights..."

        def _worker():
            mi = self.model_info or {}
            # Always stream prioritized non-PLE ranges when available (dense layers first, then routed experts)
            raw_ranges = mi.get("prewarm_ranges") or []
            if raw_ranges:
                ranges = [
                    (p, int(off), int(ln))
                    for (p, off, ln) in raw_ranges
                    if os.path.isfile(p) and int(ln) > 0
                ]
            else:
                if mi.get("has_ple") and self.hw.ram_total_gb < (float(mi.get("total_gb", 0.0)) + 4.5):
                    paths = list(mi.get("active_shards") or [mi["path"]])
                else:
                    paths = [mi["path"]]
                ranges = [(p, 0, os.path.getsize(p)) for p in paths if os.path.isfile(p)]

            if not ranges:
                self.prewarm_running = False
                self.prewarm_status = "No shard found"
                return

            chunk = 16 * 1024 * 1024
            try:
                total_bytes = max(1, sum(ln for _, _, ln in ranges))
                read_total = 0
                bytes_since_ram_check = 0
                t0 = time.time()
                for sp, start_off, length in ranges:
                    with open(sp, "rb") as f:
                        if start_off > 0:
                            f.seek(start_off)
                        remaining = length
                        while remaining > 0:
                            if self.prewarm_stop:
                                self.prewarm_status = "Paused / stopped"
                                return
                            # Pause gracefully during active inference so prompts never contend with disk I/O
                            while self.tel.get("active_slots", 0) > 0 and not self.prewarm_stop:
                                self.prewarm_status = f"Yielding to inference ({self.prewarm_pct:.0f}%)"
                                time.sleep(0.25)
                            buf = f.read(min(chunk, remaining))
                            if not buf:
                                break
                            n_read = len(buf)
                            remaining -= n_read
                            read_total += n_read
                            bytes_since_ram_check += n_read
                            self.prewarm_pct = min(100.0, (read_total / total_bytes) * 100.0)
                            if bytes_since_ram_check >= 64 * 1024 * 1024:
                                bytes_since_ram_check = 0
                                used_gb, tot_gb, _, _ = get_ram_stats()
                                avail_gb = tot_gb - used_gb
                                floor_gb = max(3.0, tot_gb * 0.19) if tot_gb < 20.0 else max(2.2, tot_gb * 0.14)
                                if avail_gb < floor_gb:
                                    elapsed = max(0.1, time.time() - t0)
                                    self.prewarm_status = (
                                        f"Warmed {read_total/(1024**3):.1f} GB in {elapsed:.1f}s "
                                        f"(safe stop @ {avail_gb:.1f} GB free)"
                                    )
                                    return
                elapsed = max(0.1, time.time() - t0)
                self.prewarm_pct = 100.0
                self.prewarm_status = (
                    f"Warmed {read_total/(1024**3):.1f} GB in {elapsed:.1f}s "
                    f"({(read_total / (1024**2)) / elapsed:.0f} MB/s)"
                )
            except Exception as e:
                self.prewarm_status = f"Pre-warm error: {e}"
            finally:
                self.prewarm_running = False

        threading.Thread(target=_worker, daemon=True).start()

    # ---- Benchmark, Verify & Auto-Tune ------------------------------------
    def wait_healthy(self, timeout_s: float = 90.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if not self.proc or self.proc.poll() is not None:
                return False
            h = fetch_json(f"{self.engine_base_url}/health", self.api_key, timeout=0.6)
            if h and h.get("status") == "ok":
                return True
            time.sleep(0.5)
        return False

    def run_bench(
        self,
        prompt: str = "Explain how a hash table handles collisions in 2 concise sentences.",
        max_tokens: int = 48,
        cfg_label: str | None = None,
    ) -> dict:
        req = urllib.request.Request(
            f"{self.engine_base_url}/v1/chat/completions",
            data=json.dumps({
                "model": self.active_alias,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            }).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
        wall = time.time() - t0
        tm = data.get("timings") or {}
        pid = self.proc.pid if (self.proc and self.proc.poll() is None) else 0
        ws_gb = get_proc_stats(pid)[0] if pid else 0.0
        pp = float(tm.get("prompt_per_second", 0.0))
        tg = float(tm.get("predicted_per_second", 0.0))
        if tg > 0:
            self.last_tps = tg
            self.tps_h.append(tg)
        if pp > 0:
            self.prefill_tps = pp
        label = cfg_label or (
            f"{self.resolve_effective_mode()} {PERF_PROFILES[self.perf_idx]['label']} "
            f"t={self.effective_threads()} kv={KV_OPTIONS[self.kv_idx]} {SPEC_OPTIONS[self.spec_idx]}"
        )
        rec = {
            "time": time.strftime("%m-%d %H:%M:%S"),
            "cfg": label,
            "pp": pp,
            "tg": tg,
            "ttft": float(tm.get("prompt_ms", 0.0)) / 1000.0,
            "toks": int(tm.get("predicted_n", 0)),
            "ws_gb": ws_gb,
            "wall": wall,
        }
        self.bench_results.append(rec)
        self._save_bench_history()
        return rec

    def bench_async(self):
        if self.bench_running or self.autotune_running:
            return
        self.bench_running = True
        self.set_toast("Running live speed benchmark...")

        def _worker():
            try:
                rec = self.run_bench()
                self.set_toast(f"Bench: {rec['tg']:.2f} tok/s decode | {rec['pp']:.1f} tok/s prefill")
            except Exception as e:
                self.set_toast(f"Bench failed: {e}", 4.5)
            finally:
                self.bench_running = False

        threading.Thread(target=_worker, daemon=True).start()

    def autotune_async(self):
        """Empirical 2-3 candidate shootout to lock in the fastest config on ANY PC."""
        if self.autotune_running or self.bench_running or not self.model_info:
            return
        self.autotune_running = True
        self.autotune_status = "Preparing auto-tune..."
        self.set_toast("Auto-tuning for maximum speed on this PC...")

        def _worker():
            mi = self.model_info or {}
            candidates: list[dict] = []
            if (
                self.basalt_exe
                and os.path.isfile(self.basalt_exe)
                and mi.get("arch") == "lfm2moe"
                and "AVX-512" in (self.hw.simd_badge or "")
            ):
                candidates.append({
                    "name": f"Basalt AVX-512 VNNI ({self.hw.batch_threads}T)",
                    "override": {"runner": "basalt_cpu", "eff_mode": "cpu_turbo", "t": self.hw.batch_threads},
                    "apply": {"backend_id": "auto_basalt", "mode_id": "cpu_turbo", "threads": self.hw.batch_threads, "cpu_strict": False},
                })
                if self.hw.decode_threads != self.hw.batch_threads:
                    candidates.append({
                        "name": f"Basalt AVX-512 VNNI ({self.hw.decode_threads}T P-Core)",
                        "override": {"runner": "basalt_cpu", "eff_mode": "cpu_turbo", "t": self.hw.decode_threads},
                        "apply": {"backend_id": "auto_basalt", "mode_id": "cpu_turbo", "threads": self.hw.decode_threads, "cpu_strict": True},
                    })
            candidates.extend([
                {
                    "name": f"llama.cpp P-Core Split ({self.hw.decode_threads}T/{self.hw.batch_threads}T)",
                    "override": {"runner": "llama_cpp", "eff_mode": "cpu_turbo", "t": self.hw.decode_threads, "tb": self.hw.batch_threads, "cpu_strict": True, "use_split_masks": True, "spec": "none"},
                    "apply": {"backend_id": "llama_cpp", "mode_id": "cpu_turbo", "threads": self.hw.decode_threads, "cpu_strict": True, "spec": "none"},
                },
                {
                    "name": f"llama.cpp All-Core Flex ({self.hw.batch_threads}T)",
                    "override": {"runner": "llama_cpp", "eff_mode": "cpu_turbo", "t": self.hw.batch_threads, "tb": self.hw.batch_threads, "cpu_strict": False, "use_split_masks": False, "spec": "none"},
                    "apply": {"backend_id": "llama_cpp", "mode_id": "cpu_turbo", "threads": self.hw.batch_threads, "cpu_strict": False, "spec": "none"},
                },
            ])
            if self.hw.best_discrete_gpu:
                g = self.hw.best_discrete_gpu
                eff_g = "moe_4tier" if mi.get("experts", 0) > 0 and (g.total_mib / 1024.0) < (float(mi.get("active_shard_gb", 0.0)) + 1.5) else "dense_fit"
                candidates.append({
                    "name": f"GPU {g.id} ({eff_g})",
                    "override": {"eff_mode": eff_g, "t": self.hw.decode_threads, "tb": self.hw.batch_threads, "cpu_strict": True, "spec": "none"},
                    "apply": {"mode_id": eff_g, "threads": self.hw.decode_threads, "cpu_strict": True, "spec": "none"},
                })
            elif mi.get("has_mtp"):
                candidates.append({
                    "name": f"CPU P-Core + draft-mtp",
                    "override": {"eff_mode": "cpu_turbo", "t": self.hw.decode_threads, "tb": self.hw.batch_threads, "cpu_strict": True, "use_split_masks": True, "spec": "draft-mtp"},
                    "apply": {"mode_id": "cpu_turbo", "threads": self.hw.decode_threads, "cpu_strict": True, "spec": "draft-mtp"},
                })

            best_cand = None
            best_score = (-1.0, -1.0)
            try:
                for idx, cand in enumerate(candidates, 1):
                    self.autotune_status = f"[{idx}/{len(candidates)}] Testing {cand['name']}..."
                    self.start(save=False, flag_override=cand["override"])
                    if not self.wait_healthy(timeout_s=90.0):
                        continue
                    # Quick warmup pass (discard cold fault cost)
                    try:
                        self.run_bench("Hi", max_tokens=16, cfg_label=f"TUNE-WARM {cand['name']}")
                        rec = self.run_bench(
                            f"Write a short Python function that checks if a number {idx} is prime.",
                            max_tokens=40,
                            cfg_label=f"TUNE {cand['name']}",
                        )
                        score = (rec["tg"], rec["pp"])
                        if score > best_score:
                            best_score = score
                            best_cand = cand
                    except Exception:
                        continue

                if best_cand:
                    self._apply_config_dict(best_cand["apply"])
                    self.save_config()
                    self.autotune_status = f"Winner: {best_cand['name']} ({best_score[0]:.2f} tok/s decode | {best_score[1]:.1f} prefill)"
                    self.set_toast(self.autotune_status, 6.0)
                    self.start(save=True)
                else:
                    self.autotune_status = "Auto-tune failed — kept current config."
                    self.set_toast(self.autotune_status, 4.0)
                    self.start(save=False)
            finally:
                self.autotune_running = False

        threading.Thread(target=_worker, daemon=True).start()

    def verify_async(self):
        def _worker():
            h = fetch_json(f"{self.engine_base_url}/health", self.api_key, timeout=1.5)
            m = fetch_json(f"{self.engine_base_url}/v1/models", self.api_key, timeout=1.5)
            if h and h.get("status") == "ok" and isinstance(m, dict) and m.get("data"):
                ids = [x.get("id", "?") for x in m["data"]]
                self.verify_status = {"ok": True, "text": f"API OK — serving: {', '.join(ids)}"}
                self.set_toast("API verified OK!")
            else:
                self.verify_status = {"ok": False, "text": "Unreachable or still loading — wait for ONLINE"}
                self.set_toast("API not ready yet", 3.0)

        threading.Thread(target=_worker, daemon=True).start()

    # ---- Telemetry Polling ------------------------------------------------
    def poll_once(self):
        tel = self.tel
        now = time.time()

        cpu_pct = self._cpu_sampler.read_pct()
        used, total, ram_pct, _ = get_ram_stats()
        _, disk_free, disk_total, disk_pct = get_disk_stats(self.models_dir)

        pid = self.proc.pid if (self.proc and self.proc.poll() is None) else 0
        ws_gb, priv_gb, read_bytes = get_proc_stats(pid)
        dt = max(0.05, now - self.prev_io_time)
        if self.prev_read_bytes > 0 and read_bytes >= self.prev_read_bytes:
            self.disk_read_mbs = (read_bytes - self.prev_read_bytes) / (1024**2) / dt
        else:
            self.disk_read_mbs = 0.0
        self.prev_read_bytes = read_bytes
        self.prev_io_time = now

        self.cpu_h.append(cpu_pct)
        self.ram_h.append(ram_pct)
        self.disk_h.append(self.disk_read_mbs)
        self.pp_h.append(self.prefill_tps if self.prefill_tps > 0 else 0.0)

        tel["cpu_pct"] = cpu_pct
        tel["ram_used_gb"] = used
        tel["ram_total_gb"] = total
        tel["ram_pct"] = ram_pct
        tel["ws_gb"] = ws_gb
        tel["priv_gb"] = priv_gb
        tel["disk_free_gb"] = disk_free
        tel["disk_total_gb"] = disk_total
        tel["disk_pct"] = disk_pct
        tel["disk_label"] = get_disk_root(self.models_dir)

        if pid:
            health = fetch_json(f"{self.engine_base_url}/health", self.api_key, timeout=0.6)
            tel["health_ok"] = bool(health and health.get("status") == "ok")
            slots = fetch_json(f"{self.engine_base_url}/slots", self.api_key, timeout=0.6)
            active = 0
            ctx_used = 0
            if isinstance(slots, list):
                for s in slots:
                    if s.get("is_processing"):
                        active += 1
                    ntok = s.get("next_token")
                    if isinstance(ntok, list) and ntok:
                        ctx_used = max(ctx_used, int(ntok[0].get("n_decoded", 0)))
            tel["active_slots"] = active
            tel["ctx_used"] = ctx_used
            prom = parse_prometheus_metrics(fetch_text(f"{self.engine_base_url}/metrics", self.api_key, timeout=0.6) or "")
            tel["tokens_in"] = int(prom.get("llamacpp:prompt_tokens_total", 0))
            tel["tokens_out"] = int(prom.get("llamacpp:tokens_predicted_total", 0))
            tel["pred_tps"] = prom.get("llamacpp:predicted_tokens_seconds", 0.0) or self.last_tps
            tel["prompt_tps"] = prom.get("llamacpp:prompt_tokens_seconds", 0.0) or self.prefill_tps
            tel["draft_tot"] = int(prom.get("llamacpp:spec_decode_num_draft_tokens_total", 0))
            tel["draft_acc"] = int(prom.get("llamacpp:spec_decode_num_accepted_tokens_total", 0))

            # Trigger automatic background Shard-1 warm-up shortly after /health becomes ok
            # (Skip when Basalt-CPU is active since 100% of weights are already repacked in aligned RAM!)
            if (
                tel["health_ok"]
                and self._active_runner != "basalt_cpu"
                and self.auto_prewarm
                and not self.autotune_running
                and not self.prewarm_running
                and self._auto_prewarm_done_for_pid != pid
                and (now - self.start_time) >= 1.5
            ):
                self._auto_prewarm_done_for_pid = pid
                self.prewarm_async(auto=True)
        else:
            tel["health_ok"] = False
            tel["active_slots"] = 0

    def status(self) -> dict:
        tel = self.tel
        if self.autotune_running:
            return {"code": "tuning", "text": "AUTO-TUNING"}
        if not self.proc:
            return {"code": "standby", "text": "STANDBY"}
        if self.proc.poll() is not None:
            return {"code": "exited", "text": f"EXITED ({self.proc.returncode})"}
        if not tel["health_ok"]:
            return {"code": "loading", "text": "LOADING"}
        if tel["active_slots"] and self.prompt_progress:
            return {"code": "prefill", "text": "READING PROMPT"}
        if tel["active_slots"]:
            return {"code": "generating", "text": "GENERATING"}
        return {"code": "ready", "text": "ONLINE"}

    def settings_payload(self) -> dict:
        return {
            "current": {
                "backend": self.backend_idx,
                "mode": self.mode_idx,
                "perf": self.perf_idx,
                "ctx": self.ctx_idx,
                "threads": self.thread_idx,
                "cpu_strict": self.cpu_strict,
                "auto_prewarm": self.auto_prewarm,
                "kv": self.kv_idx,
                "flash_attn": self.flash_attn,
                "spec": self.spec_idx,
                "reasoning": self.reasoning_idx,
                "think_budget": self.think_budget_idx,
                "disk_cache": self.disk_cache,
                "ngl": self.ngl_idx,
                "moe_cache": self.moe_cache_idx,
                "slots": self.slots_idx,
            },
            "options": {
                "backend": BACKENDS,
                "mode": MODES,
                "perf": [{"id": p["id"], "label": p["label"]} for p in PERF_PROFILES],
                "ctx": [{"label": f"{v:,}"} for v in CTX_OPTIONS],
                "threads": [
                    {
                        "label": f"{v} (P-cores)" if v == self.hw.decode_threads else f"{v} threads"
                    }
                    for v in self.thread_options
                ],
                "kv": [{"label": v} for v in KV_OPTIONS],
                "spec": [{"label": v} for v in SPEC_OPTIONS],
                "reasoning": [{"label": v} for v in REASONING_OPTIONS],
                "think_budget": [
                    {
                        "label": (
                            "0 (instant / no think)" if v == 0 else
                            "Unlimited (-1)" if v < 0 else
                            f"{v} tokens (fast agent)" if v == 192 else
                            f"{v} tokens"
                        )
                    }
                    for v in THINK_BUDGET_OPTIONS
                ],
                "ngl": [{"label": str(v)} for v in NGL_OPTIONS],
                "moe_cache": [{"label": f"{v} MiB"} for v in MOE_CACHE_OPTIONS],
                "slots": [{"label": f"{v} slot(s)"} for v in SLOTS_OPTIONS],
            },
        }

    def state_payload(self, ui_port: int = 8090) -> dict:
        tel = self.tel
        m = self.model_info or {}
        ctx_max = CTX_OPTIONS[self.ctx_idx]
        ctx_used = max(int(tel["ctx_used"]), 0)
        draft_tot, draft_acc = int(tel["draft_tot"]), int(tel["draft_acc"])
        return {
            "time": time.time(),
            "uptime_s": int(time.time() - self.boot_time),
            "engine_uptime_s": int(time.time() - self.start_time) if self.proc else 0,
            "status": self.status(),
            "dirty": self.dirty,
            "hardware": self.hw.to_dict(),
            "active_runner": self.resolve_active_runner(),
            "basalt_available": bool(self.basalt_exe and os.path.isfile(self.basalt_exe)),
            "effective_mode": self.resolve_effective_mode(),
            "model": {
                "name": m.get("name"),
                "path": m.get("path"),
                "arch": m.get("arch"),
                "experts": m.get("experts", 0),
                "has_ple": bool(m.get("has_ple")),
                "has_mtp": bool(m.get("has_mtp")),
                "has_ssm": bool(m.get("has_ssm")),
                "shards": m.get("shards", 1),
                "total_gb": round(float(m.get("total_gb", 0.0)), 2),
                "active_shard_gb": round(float(m.get("active_shard_gb", 0.0)), 2),
                "ple_gb": round(float(m.get("ple_gb", 0.0)), 2),
                "dense_gb": round(float(m.get("dense_gb", 0.0)), 2),
            },
            "models": [
                {
                    "name": x["name"],
                    "path": x["path"],
                    "arch": x["arch"],
                    "experts": x.get("experts", 0),
                    "has_ple": bool(x.get("has_ple")),
                    "has_mtp": bool(x.get("has_mtp")),
                    "shards": x.get("shards", 1),
                    "total_gb": round(float(x.get("total_gb", 0.0)), 2),
                    "active": x["path"] == (m.get("path") or ""),
                }
                for x in self.models()
            ],
            "alias": self.active_alias,
            "engine_port": self.port,
            "ui_port": ui_port,
            "api_key": self.api_key,
            "settings": self.settings_payload(),
            "flags_preview": self.preview_flags(),
            "gpu_status": self.compute_status_str,
            "effective_threads": self.effective_threads(),
            "effective_batch_threads": self.effective_batch_threads(),
            "prompt_progress": self.prompt_progress,
            "last_tps": self.last_tps,
            "prefill_tps": self.prefill_tps,
            "engine": {
                "tokens_in": tel["tokens_in"],
                "tokens_out": tel["tokens_out"],
                "pred_tps": tel["pred_tps"],
                "prompt_tps": tel["prompt_tps"],
                "draft_tot": draft_tot,
                "draft_acc": draft_acc,
                "draft_pct": (draft_acc / draft_tot * 100.0) if draft_tot else 0.0,
                "ctx_max": ctx_max,
                "ctx_used": ctx_used,
                "ctx_pct": min(100.0, ctx_used / ctx_max * 100.0) if ctx_max else 0.0,
                "active_slots": tel["active_slots"],
            },
            "telemetry": {
                "cpu_pct": round(tel["cpu_pct"], 1),
                "ram_used_gb": round(tel["ram_used_gb"], 1),
                "ram_total_gb": round(tel["ram_total_gb"], 1),
                "ram_pct": round(tel["ram_pct"], 1),
                "ws_gb": round(tel["ws_gb"], 2),
                "disk_read_mbs": round(self.disk_read_mbs, 1),
                "disk_free_gb": round(tel["disk_free_gb"], 1),
                "disk_total_gb": round(tel["disk_total_gb"], 0),
                "disk_pct": round(tel["disk_pct"], 1),
                "disk_label": tel["disk_label"],
            },
            "histories": {
                "tps": list(self.tps_h),
                "pp": list(self.pp_h),
                "cpu": list(self.cpu_h),
                "ram": list(self.ram_h),
                "disk": list(self.disk_h),
            },
            "prewarm": {
                "running": self.prewarm_running,
                "pct": round(self.prewarm_pct, 1),
                "status": self.prewarm_status,
            },
            "bench": {
                "running": self.bench_running,
                "results": self.bench_results[-30:],
            },
            "autotune": {
                "running": self.autotune_running,
                "status": self.autotune_status,
            },
            "verify": self.verify_status,
            "logs": list(self.logs)[-500:],
        }


def register_exit_cleanup(engine: EngineController):
    atexit.register(engine.shutdown_all)
    if IS_WINDOWS:
        from ctypes import wintypes

        HandlerRoutine = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        def _handler(ctrl_type):
            if ctrl_type in (0, 1, 2, 5, 6):
                engine.shutdown_all()
            return False

        ref = HandlerRoutine(_handler)
        _k32.SetConsoleCtrlHandler(ref, True)
        return ref
    return None
