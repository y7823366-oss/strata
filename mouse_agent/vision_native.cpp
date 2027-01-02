// vision_native.cpp — Ultra-fast (<30ms) Windows UI Automation + Win32 SendInput
// + High-DPI + WDA_EXCLUDEFROMCAPTURE native library for Strata Mouse Agent.
// Pure Win32/COM C++20, zero external dependencies.

#define _WIN32_WINNT 0x0A00
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <uiautomation.h>
#include <psapi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#define SV_API extern "C" __declspec(dllexport)
#else
#define SV_API extern "C"
#endif

namespace {

static void ensure_dpi_aware() {
    static bool done = false;
    if (done) return;
    done = true;
    HMODULE u32 = GetModuleHandleW(L"user32.dll");
    if (u32) {
        using Fn = BOOL(WINAPI*)(void*);
        auto fn = reinterpret_cast<Fn>(GetProcAddress(u32, "SetProcessDpiAwarenessContext"));
        if (fn) {
            // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (HANDLE)-4
            fn(reinterpret_cast<void*>(static_cast<intptr_t>(-4)));
            return;
        }
    }
    SetProcessDPIAware();
}

static std::string wide_to_utf8(const wchar_t* ws, int max_chars = 120) {
    if (!ws || !ws[0]) return "";
    int len = static_cast<int>(wcslen(ws));
    if (len > max_chars) len = max_chars;
    int need = WideCharToMultiByte(CP_UTF8, 0, ws, len, nullptr, 0, nullptr, nullptr);
    if (need <= 0) return "";
    std::string out(static_cast<size_t>(need), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, len, out.data(), need, nullptr, nullptr);
    // Collapse whitespace & control chars
    std::string clean;
    clean.reserve(out.size());
    bool prev_sp = false;
    for (unsigned char c : out) {
        if (c < 0x20 || c == 0x7F) {
            if (!prev_sp && !clean.empty()) { clean.push_back(' '); prev_sp = true; }
        } else if (c == ' ') {
            if (!prev_sp && !clean.empty()) { clean.push_back(' '); prev_sp = true; }
        } else {
            clean.push_back(static_cast<char>(c));
            prev_sp = false;
        }
    }
    while (!clean.empty() && clean.back() == ' ') clean.pop_back();
    return clean;
}

static void append_json_escaped(std::string& dst, const std::string& s) {
    dst.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  dst += "\\\""; break;
            case '\\': dst += "\\\\"; break;
            case '\b': dst += "\\b";  break;
            case '\f': dst += "\\f";  break;
            case '\n': dst += "\\n";  break;
            case '\r': dst += "\\r";  break;
            case '\t': dst += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    dst += buf;
                } else {
                    dst.push_back(static_cast<char>(c));
                }
        }
    }
    dst.push_back('"');
}

static const char* control_type_tag(CONTROLTYPEID ct) {
    switch (ct) {
        case UIA_ButtonControlTypeId:      return "BTN";
        case UIA_EditControlTypeId:        return "TXT";
        case UIA_HyperlinkControlTypeId:   return "LNK";
        case UIA_MenuItemControlTypeId:    return "MNU";
        case UIA_TabItemControlTypeId:     return "TAB";
        case UIA_CheckBoxControlTypeId:    return "CHK";
        case UIA_RadioButtonControlTypeId: return "RAD";
        case UIA_ComboBoxControlTypeId:    return "CMB";
        case UIA_ListItemControlTypeId:    return "LST";
        case UIA_TreeItemControlTypeId:    return "TRE";
        case UIA_SliderControlTypeId:      return "SLD";
        case UIA_SplitButtonControlTypeId: return "BTN";
        case UIA_DocumentControlTypeId:    return "DOC";
        case UIA_TextControlTypeId:        return "LBL";
        case UIA_DataItemControlTypeId:    return "ROW";
        default:                           return nullptr;
    }
}

static int control_priority(CONTROLTYPEID ct) {
    switch (ct) {
        case UIA_ButtonControlTypeId:
        case UIA_SplitButtonControlTypeId:
        case UIA_EditControlTypeId:
        case UIA_HyperlinkControlTypeId:
        case UIA_TabItemControlTypeId:
        case UIA_MenuItemControlTypeId:
        case UIA_CheckBoxControlTypeId:
        case UIA_RadioButtonControlTypeId:
        case UIA_ComboBoxControlTypeId:
            return 0; // primary interactive
        case UIA_ListItemControlTypeId:
        case UIA_TreeItemControlTypeId:
        case UIA_SliderControlTypeId:
        case UIA_DataItemControlTypeId:
            return 1;
        case UIA_DocumentControlTypeId:
        case UIA_TextControlTypeId:
            return 2; // informational / fallback clickable
        default:
            return 3;
    }
}

struct ThreadUia {
    bool initialized = false;
    bool com_owner = false;
    IUIAutomation* uia = nullptr;
    IUIAutomationCondition* cond = nullptr;
    IUIAutomationCacheRequest* cache = nullptr;

    bool ensure() {
        if (initialized) return (uia != nullptr && cond != nullptr && cache != nullptr);
        initialized = true;
        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (hr == S_OK || hr == S_FALSE) {
            com_owner = true;
        } else if (hr != RPC_E_CHANGED_MODE) {
            return false;
        }
        hr = CoCreateInstance(CLSID_CUIAutomation, nullptr, CLSCTX_INPROC_SERVER,
                              IID_IUIAutomation, reinterpret_cast<void**>(&uia));
        if (FAILED(hr) || !uia) return false;

        // Build fast OR condition for meaningful interactive & text control types
        static const CONTROLTYPEID kTypes[] = {
            UIA_ButtonControlTypeId,
            UIA_EditControlTypeId,
            UIA_HyperlinkControlTypeId,
            UIA_MenuItemControlTypeId,
            UIA_TabItemControlTypeId,
            UIA_CheckBoxControlTypeId,
            UIA_RadioButtonControlTypeId,
            UIA_ComboBoxControlTypeId,
            UIA_ListItemControlTypeId,
            UIA_TreeItemControlTypeId,
            UIA_SliderControlTypeId,
            UIA_SplitButtonControlTypeId,
            UIA_DataItemControlTypeId,
            UIA_TextControlTypeId,
        };
        std::vector<IUIAutomationCondition*> parts;
        parts.reserve(sizeof(kTypes) / sizeof(kTypes[0]));
        for (CONTROLTYPEID ct : kTypes) {
            VARIANT v;
            VariantInit(&v);
            v.vt = VT_I4;
            v.lVal = ct;
            IUIAutomationCondition* c = nullptr;
            if (SUCCEEDED(uia->CreatePropertyCondition(UIA_ControlTypePropertyId, v, &c)) && c) {
                parts.push_back(c);
            }
        }
        if (parts.empty()) return false;

        IUIAutomationCondition* or_cond = parts[0];
        or_cond->AddRef();
        for (size_t i = 1; i < parts.size(); ++i) {
            IUIAutomationCondition* next = nullptr;
            if (SUCCEEDED(uia->CreateOrCondition(or_cond, parts[i], &next)) && next) {
                or_cond->Release();
                or_cond = next;
            }
        }
        for (auto* c : parts) c->Release();

        // Filter out offscreen elements right inside UIA server-side!
        VARIANT v_false;
        VariantInit(&v_false);
        v_false.vt = VT_BOOL;
        v_false.boolVal = VARIANT_FALSE;
        IUIAutomationCondition* on_screen = nullptr;
        if (SUCCEEDED(uia->CreatePropertyCondition(UIA_IsOffscreenPropertyId, v_false, &on_screen)) && on_screen) {
            uia->CreateAndCondition(or_cond, on_screen, &cond);
            on_screen->Release();
            or_cond->Release();
        } else {
            cond = or_cond;
        }

        if (SUCCEEDED(uia->CreateCacheRequest(&cache)) && cache) {
            cache->AddProperty(UIA_NamePropertyId);
            cache->AddProperty(UIA_ControlTypePropertyId);
            cache->AddProperty(UIA_BoundingRectanglePropertyId);
            cache->AddProperty(UIA_IsEnabledPropertyId);
            cache->AddProperty(UIA_ValueValuePropertyId);
            cache->put_TreeScope(TreeScope_Element);
        }
        return (uia && cond && cache);
    }

    ~ThreadUia() {
        if (cache) { cache->Release(); cache = nullptr; }
        if (cond)  { cond->Release();  cond  = nullptr; }
        if (uia)   { uia->Release();   uia   = nullptr; }
        if (com_owner) CoUninitialize();
    }
};

static SRWLOCK g_uia_lock = SRWLOCK_INIT;
static ThreadUia g_uia;

struct UiElem {
    const char* tag;
    int prio;
    std::string name;
    std::string val;
    int cx, cy, w, h;
};

static void normalize_abs_coords(int x, int y, LONG& out_dx, LONG& out_dy) {
    int vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
    int vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
    int vw = std::max(1, GetSystemMetrics(SM_CXVIRTUALSCREEN));
    int vh = std::max(1, GetSystemMetrics(SM_CYVIRTUALSCREEN));
    double nx = (static_cast<double>(x - vx) * 65535.0) / std::max(1, vw - 1);
    double ny = (static_cast<double>(y - vy) * 65535.0) / std::max(1, vh - 1);
    out_dx = static_cast<LONG>(std::clamp(std::lround(nx), 0L, 65535L));
    out_dy = static_cast<LONG>(std::clamp(std::lround(ny), 0L, 65535L));
}

static void send_move_abs(int x, int y) {
    INPUT inp{};
    inp.type = INPUT_MOUSE;
    normalize_abs_coords(x, y, inp.mi.dx, inp.mi.dy);
    inp.mi.dwFlags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK;
    SendInput(1, &inp, sizeof(INPUT));
}

static HWND find_target_foreground(DWORD self_pid) {
    HWND fg = GetForegroundWindow();
    if (fg) {
        DWORD pid = 0;
        GetWindowThreadProcessId(fg, &pid);
        if (pid != self_pid && IsWindowVisible(fg) && !IsIconic(fg)) {
            return fg;
        }
    }
    // Walk Z-order to find top non-self visible application window
    HWND cur = GetTopWindow(nullptr);
    while (cur) {
        DWORD pid = 0;
        GetWindowThreadProcessId(cur, &pid);
        if (pid != self_pid && IsWindowVisible(cur) && !IsIconic(cur)) {
            LONG ex = GetWindowLongW(cur, GWL_EXSTYLE);
            if (!(ex & WS_EX_TOOLWINDOW)) {
                RECT rc{};
                if (GetWindowRect(cur, &rc) && (rc.right - rc.left) >= 160 && (rc.bottom - rc.top) >= 120) {
                    return cur;
                }
            }
        }
        cur = GetWindow(cur, GW_HWNDNEXT);
    }
    return fg;
}

static std::string get_proc_basename(DWORD pid) {
    if (!pid) return "";
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return "";
    wchar_t buf[MAX_PATH]{};
    DWORD sz = MAX_PATH;
    std::string res;
    if (QueryFullProcessImageNameW(h, 0, buf, &sz)) {
        const wchar_t* slash = wcsrchr(buf, L'\\');
        res = wide_to_utf8(slash ? slash + 1 : buf, 64);
    }
    CloseHandle(h);
    return res;
}

} // namespace

SV_API int sv_init() {
    ensure_dpi_aware();
    AcquireSRWLockExclusive(&g_uia_lock);
    bool ok = g_uia.ensure();
    ReleaseSRWLockExclusive(&g_uia_lock);
    return ok ? 1 : 0;
}

SV_API int sv_get_screen_size(int* out_w, int* out_h) {
    ensure_dpi_aware();
    if (out_w) *out_w = GetSystemMetrics(SM_CXSCREEN);
    if (out_h) *out_h = GetSystemMetrics(SM_CYSCREEN);
    return 1;
}

SV_API int sv_get_cursor(int* out_x, int* out_y) {
    ensure_dpi_aware();
    POINT pt{};
    if (!GetCursorPos(&pt)) return 0;
    if (out_x) *out_x = pt.x;
    if (out_y) *out_y = pt.y;
    return 1;
}

SV_API int sv_get_foreground_rect(uint32_t self_pid, int* out_rect) {
    ensure_dpi_aware();
    HWND hwnd = find_target_foreground(static_cast<DWORD>(self_pid));
    if (!hwnd || !out_rect) return 0;
    RECT rc{};
    if (!GetWindowRect(hwnd, &rc)) return 0;
    int sw = GetSystemMetrics(SM_CXSCREEN);
    int sh = GetSystemMetrics(SM_CYSCREEN);
    int x = std::max(0, static_cast<int>(rc.left));
    int y = std::max(0, static_cast<int>(rc.top));
    int r = std::min(sw, static_cast<int>(rc.right));
    int b = std::min(sh, static_cast<int>(rc.bottom));
    if (r - x < 120 || b - y < 80) {
        out_rect[0] = 0; out_rect[1] = 0; out_rect[2] = sw; out_rect[3] = sh;
        return 1;
    }
    out_rect[0] = x; out_rect[1] = y; out_rect[2] = r - x; out_rect[3] = b - y;
    return 1;
}

SV_API int sv_read_uia(uint32_t self_pid, char* out_json, int cap, int max_elems, int* out_ms) {
    ensure_dpi_aware();
    auto t0 = std::chrono::steady_clock::now();
    if (!out_json || cap < 64) return -1;
    AcquireSRWLockExclusive(&g_uia_lock);
    if (!g_uia.ensure()) {
        ReleaseSRWLockExclusive(&g_uia_lock);
        std::snprintf(out_json, static_cast<size_t>(cap), "{\"ok\":false,\"elems\":[]}");
        return 0;
    }

    HWND hwnd = find_target_foreground(static_cast<DWORD>(self_pid));
    DWORD fg_pid = 0;
    std::string title;
    std::string proc_name;
    RECT wrc{0, 0, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)};
    if (hwnd) {
        GetWindowThreadProcessId(hwnd, &fg_pid);
        wchar_t tbuf[256]{};
        GetWindowTextW(hwnd, tbuf, 255);
        title = wide_to_utf8(tbuf, 96);
        proc_name = get_proc_basename(fg_pid);
        GetWindowRect(hwnd, &wrc);
    }

    int sw = GetSystemMetrics(SM_CXSCREEN);
    int sh = GetSystemMetrics(SM_CYSCREEN);
    std::vector<UiElem> found;
    found.reserve(128);

    IUIAutomationElement* root = nullptr;
    if (hwnd && SUCCEEDED(g_uia.uia->ElementFromHandle(hwnd, &root)) && root) {
        IUIAutomationElementArray* arr = nullptr;
        HRESULT hr = root->FindAllBuildCache(TreeScope_Subtree, g_uia.cond, g_uia.cache, &arr);
        if (SUCCEEDED(hr) && arr) {
            int count = 0;
            arr->get_Length(&count);
            int scan_cap = std::min(count, 420);
            for (int i = 0; i < scan_cap; ++i) {
                IUIAutomationElement* el = nullptr;
                if (FAILED(arr->GetElement(i, &el)) || !el) continue;

                BOOL enabled = TRUE;
                el->get_CachedIsEnabled(&enabled);
                if (!enabled) { el->Release(); continue; }

                RECT rc{};
                if (FAILED(el->get_CachedBoundingRectangle(&rc))) { el->Release(); continue; }
                int w = rc.right - rc.left;
                int h = rc.bottom - rc.top;
                if (w < 6 || h < 6 || w > sw || h > sh) { el->Release(); continue; }
                int cx = (rc.left + rc.right) / 2;
                int cy = (rc.top + rc.bottom) / 2;
                if (cx < 0 || cy < 0 || cx >= sw || cy >= sh) { el->Release(); continue; }

                CONTROLTYPEID ct = 0;
                el->get_CachedControlType(&ct);
                const char* tag = control_type_tag(ct);
                if (!tag) { el->Release(); continue; }

                BSTR bname = nullptr;
                el->get_CachedName(&bname);
                std::string name = bname ? wide_to_utf8(bname, 72) : "";
                if (bname) SysFreeString(bname);

                std::string val;
                if (ct == UIA_EditControlTypeId || ct == UIA_ComboBoxControlTypeId) {
                    VARIANT vval;
                    VariantInit(&vval);
                    if (SUCCEEDED(el->GetCachedPropertyValue(UIA_ValueValuePropertyId, &vval))) {
                        if (vval.vt == VT_BSTR && vval.bstrVal) {
                            val = wide_to_utf8(vval.bstrVal, 48);
                        }
                        VariantClear(&vval);
                    }
                }
                el->Release();

                if (name.empty() && val.empty() && ct != UIA_EditControlTypeId) continue;

                // Deduplicate identical center (within 6px)
                bool dup = false;
                for (const auto& prev : found) {
                    if (std::abs(prev.cx - cx) <= 6 && std::abs(prev.cy - cy) <= 6) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                found.push_back({tag, control_priority(ct), std::move(name), std::move(val), cx, cy, w, h});
            }
            arr->Release();
        }
        root->Release();
    }
    ReleaseSRWLockExclusive(&g_uia_lock);

    // Prioritize primary interactive elements first, then reading order (top->bottom, left->right)
    std::stable_sort(found.begin(), found.end(), [](const UiElem& a, const UiElem& b) {
        if (a.prio != b.prio) return a.prio < b.prio;
        if (std::abs(a.cy - b.cy) > 16) return a.cy < b.cy;
        return a.cx < b.cx;
    });
    if (max_elems > 0 && static_cast<int>(found.size()) > max_elems) {
        found.resize(static_cast<size_t>(max_elems));
    }

    auto t1 = std::chrono::steady_clock::now();
    int ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
    if (out_ms) *out_ms = ms;

    std::string j;
    j.reserve(4096);
    j += "{\"ok\":true,\"ms\":";
    j += std::to_string(ms);
    j += ",\"proc\":";
    append_json_escaped(j, proc_name);
    j += ",\"title\":";
    append_json_escaped(j, title);
    j += ",\"win\":[";
    j += std::to_string(std::max(0L, wrc.left)) + "," +
         std::to_string(std::max(0L, wrc.top)) + "," +
         std::to_string(std::max(0L, std::min(static_cast<LONG>(sw), wrc.right) - std::max(0L, wrc.left))) + "," +
         std::to_string(std::max(0L, std::min(static_cast<LONG>(sh), wrc.bottom) - std::max(0L, wrc.top)));
    j += "],\"elems\":[";
    for (size_t i = 0; i < found.size(); ++i) {
        if (i > 0) j.push_back(',');
        const auto& e = found[i];
        j += "[";
        append_json_escaped(j, e.tag);
        j.push_back(',');
        append_json_escaped(j, e.name);
        j.push_back(',');
        append_json_escaped(j, e.val);
        j += "," + std::to_string(e.cx) + "," + std::to_string(e.cy) +
             "," + std::to_string(e.w) + "," + std::to_string(e.h) + "]";
    }
    j += "]}";

    if (static_cast<int>(j.size()) >= cap) {
        // Safely truncate fallback
        std::snprintf(out_json, static_cast<size_t>(cap), "{\"ok\":true,\"ms\":%d,\"elems\":[]}", ms);
        return static_cast<int>(strlen(out_json));
    }
    std::memcpy(out_json, j.data(), j.size() + 1);
    return static_cast<int>(j.size());
}

// Smooth micro-eased mouse move; returns 1 on completion, -1 if human took over mid-glide
SV_API int sv_move_smooth(int tx, int ty, int duration_ms, int check_takeover) {
    ensure_dpi_aware();
    POINT start{};
    GetCursorPos(&start);
    int dx = tx - start.x;
    int dy = ty - start.y;
    if (std::abs(dx) <= 2 && std::abs(dy) <= 2) {
        send_move_abs(tx, ty);
        return 1;
    }
    if (duration_ms <= 0) {
        send_move_abs(tx, ty);
        return 1;
    }
    int steps = std::clamp(duration_ms / 8, 4, 24);
    int sleep_ms = std::max(1, duration_ms / steps);
    int expect_x = start.x;
    int expect_y = start.y;
    for (int i = 1; i <= steps; ++i) {
        if (check_takeover && i > 1) {
            POINT now{};
            GetCursorPos(&now);
            if (std::abs(now.x - expect_x) > 36 || std::abs(now.y - expect_y) > 36) {
                return -1; // human grabbed mouse!
            }
        }
        double t = static_cast<double>(i) / steps;
        // Cubic ease-out: snappy arrival
        double ease = 1.0 - std::pow(1.0 - t, 3.0);
        int nx = start.x + static_cast<int>(std::lround(dx * ease));
        int ny = start.y + static_cast<int>(std::lround(dy * ease));
        send_move_abs(nx, ny);
        expect_x = nx;
        expect_y = ny;
        if (i < steps) Sleep(static_cast<DWORD>(sleep_ms));
    }
    send_move_abs(tx, ty);
    return 1;
}

// button: 0=left, 1=right, 2=middle
SV_API int sv_click(int x, int y, int button, int clicks, int glide_ms) {
    ensure_dpi_aware();
    if (x >= 0 && y >= 0) {
        int r = sv_move_smooth(x, y, glide_ms, 1);
        if (r < 0) return -1;
        Sleep(12);
    }
    DWORD down_f = MOUSEEVENTF_LEFTDOWN, up_f = MOUSEEVENTF_LEFTUP;
    if (button == 1) { down_f = MOUSEEVENTF_RIGHTDOWN; up_f = MOUSEEVENTF_RIGHTUP; }
    else if (button == 2) { down_f = MOUSEEVENTF_MIDDLEDOWN; up_f = MOUSEEVENTF_MIDDLEUP; }

    int n = std::clamp(clicks, 1, 3);
    for (int i = 0; i < n; ++i) {
        INPUT inps[2]{};
        inps[0].type = INPUT_MOUSE; inps[0].mi.dwFlags = down_f;
        inps[1].type = INPUT_MOUSE; inps[1].mi.dwFlags = up_f;
        SendInput(2, inps, sizeof(INPUT));
        if (i + 1 < n) Sleep(35);
    }
    return 1;
}

SV_API int sv_drag(int x1, int y1, int x2, int y2, int duration_ms) {
    ensure_dpi_aware();
    if (sv_move_smooth(x1, y1, 45, 1) < 0) return -1;
    Sleep(15);
    INPUT down{};
    down.type = INPUT_MOUSE;
    down.mi.dwFlags = MOUSEEVENTF_LEFTDOWN;
    SendInput(1, &down, sizeof(INPUT));
    Sleep(20);
    int r = sv_move_smooth(x2, y2, std::max(80, duration_ms), 1);
    Sleep(20);
    INPUT up{};
    up.type = INPUT_MOUSE;
    up.mi.dwFlags = MOUSEEVENTF_LEFTUP;
    SendInput(1, &up, sizeof(INPUT));
    return r;
}

SV_API int sv_scroll(int x, int y, int delta) {
    ensure_dpi_aware();
    if (x >= 0 && y >= 0) {
        if (sv_move_smooth(x, y, 30, 1) < 0) return -1;
    }
    INPUT inp{};
    inp.type = INPUT_MOUSE;
    inp.mi.dwFlags = MOUSEEVENTF_WHEEL;
    inp.mi.mouseData = static_cast<DWORD>(delta * WHEEL_DELTA);
    SendInput(1, &inp, sizeof(INPUT));
    return 1;
}

SV_API int sv_type_unicode(const wchar_t* text) {
    if (!text) return 0;
    size_t len = wcslen(text);
    if (len == 0) return 1;
    std::vector<INPUT> batch;
    batch.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        wchar_t ch = text[i];
        if (ch == L'\n') {
            INPUT d{}, u{};
            d.type = INPUT_KEYBOARD; d.ki.wVk = VK_RETURN;
            u.type = INPUT_KEYBOARD; u.ki.wVk = VK_RETURN; u.ki.dwFlags = KEYEVENTF_KEYUP;
            batch.push_back(d); batch.push_back(u);
        } else if (ch == L'\t') {
            INPUT d{}, u{};
            d.type = INPUT_KEYBOARD; d.ki.wVk = VK_TAB;
            u.type = INPUT_KEYBOARD; u.ki.wVk = VK_TAB; u.ki.dwFlags = KEYEVENTF_KEYUP;
            batch.push_back(d); batch.push_back(u);
        } else {
            INPUT d{}, u{};
            d.type = INPUT_KEYBOARD; d.ki.wScan = ch; d.ki.dwFlags = KEYEVENTF_UNICODE;
            u.type = INPUT_KEYBOARD; u.ki.wScan = ch; u.ki.dwFlags = KEYEVENTF_UNICODE | KEYEVENTF_KEYUP;
            batch.push_back(d); batch.push_back(u);
        }
    }
    if (!batch.empty()) {
        SendInput(static_cast<UINT>(batch.size()), batch.data(), sizeof(INPUT));
    }
    return 1;
}

SV_API int sv_key_combo(const int* vks, int count) {
    if (!vks || count <= 0 || count > 8) return 0;
    std::vector<INPUT> inps;
    inps.reserve(static_cast<size_t>(count) * 2);
    for (int i = 0; i < count; ++i) {
        INPUT d{};
        d.type = INPUT_KEYBOARD;
        d.ki.wVk = static_cast<WORD>(vks[i]);
        inps.push_back(d);
    }
    for (int i = count - 1; i >= 0; --i) {
        INPUT u{};
        u.type = INPUT_KEYBOARD;
        u.ki.wVk = static_cast<WORD>(vks[i]);
        u.ki.dwFlags = KEYEVENTF_KEYUP;
        inps.push_back(u);
    }
    SendInput(static_cast<UINT>(inps.size()), inps.data(), sizeof(INPUT));
    return 1;
}

SV_API int sv_exclude_from_capture(void* hwnd_ptr, int make_clickthrough) {
    HWND hwnd = reinterpret_cast<HWND>(hwnd_ptr);
    if (!hwnd || !IsWindow(hwnd)) return 0;
    // WDA_EXCLUDEFROMCAPTURE = 0x11 (Windows 10 2004+ / Windows 11)
    SetWindowDisplayAffinity(hwnd, 0x00000011);
    if (make_clickthrough) {
        LONG_PTR ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        ex |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;
        SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex);
    }
    return 1;
}
