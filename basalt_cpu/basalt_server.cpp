// basalt_server.cpp — Standalone zero-dependency native C++20 AVX-512 VNNI inference runner
// and OpenAI-compatible HTTP/1.1 + SSE server for Strata / Strata-X / Cherry Studio / Night-Builder.

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static constexpr sock_t INVALID_SOCK = INVALID_SOCKET;
inline void close_sock(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static constexpr sock_t INVALID_SOCK = -1;
inline void close_sock(sock_t s) { close(s); }
#endif

#include "lfm2_model.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace basalt {

// ---------------------------------------------------------------------------
// Minimal RFC 8259 Recursive-Descent JSON Parser & Serializer
// ---------------------------------------------------------------------------
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b_val = false;
    double n_val = 0.0;
    std::string s_val;
    std::vector<JsonVal> a_val;
    std::vector<std::pair<std::string, JsonVal>> o_val;

    bool is_null() const { return type == J_NULL; }
    bool is_str() const { return type == J_STR; }
    bool is_arr() const { return type == J_ARR; }
    bool is_obj() const { return type == J_OBJ; }
    bool is_bool() const { return type == J_BOOL; }
    bool is_num() const { return type == J_NUM; }

    const JsonVal* get(const std::string& k) const {
        if (type != J_OBJ) return nullptr;
        for (const auto& kv : o_val) {
            if (kv.first == k) return &kv.second;
        }
        return nullptr;
    }

    std::string get_str(const std::string& k, const std::string& def = "") const {
        const auto* v = get(k);
        return (v && v->type == J_STR) ? v->s_val : def;
    }

    double get_num(const std::string& k, double def = 0.0) const {
        const auto* v = get(k);
        return (v && v->type == J_NUM) ? v->n_val : def;
    }

    int get_int(const std::string& k, int def = 0) const {
        const auto* v = get(k);
        return (v && v->type == J_NUM) ? (int)v->n_val : def;
    }

    bool get_bool(const std::string& k, bool def = false) const {
        const auto* v = get(k);
        return (v && v->type == J_BOOL) ? v->b_val : def;
    }
};

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

inline std::string json_dump(const JsonVal& v) {
    switch (v.type) {
        case JsonVal::J_NULL: return "null";
        case JsonVal::J_BOOL: return v.b_val ? "true" : "false";
        case JsonVal::J_NUM: {
            char buf[64];
            double iv = std::floor(v.n_val);
            if (std::isfinite(v.n_val) && v.n_val == iv && std::fabs(v.n_val) < 9e15) {
                std::snprintf(buf, sizeof(buf), "%lld", (long long)v.n_val);
            } else {
                std::snprintf(buf, sizeof(buf), "%.10g", v.n_val);
            }
            return buf;
        }
        case JsonVal::J_STR:
            return "\"" + json_escape(v.s_val) + "\"";
        case JsonVal::J_ARR: {
            std::string s = "[";
            for (size_t i = 0; i < v.a_val.size(); ++i) {
                if (i) s += ", ";
                s += json_dump(v.a_val[i]);
            }
            s += "]";
            return s;
        }
        case JsonVal::J_OBJ: {
            std::string s = "{";
            for (size_t i = 0; i < v.o_val.size(); ++i) {
                if (i) s += ", ";
                s += "\"" + json_escape(v.o_val[i].first) + "\": " + json_dump(v.o_val[i].second);
            }
            s += "}";
            return s;
        }
    }
    return "null";
}

class JsonParser {
    const std::string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n'))
            ++pos;
    }

    uint32_t parse_hex4() {
        if (pos + 4 > src.size()) throw std::runtime_error("Bad \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src[pos++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else throw std::runtime_error("Invalid hex in \\u escape");
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) out.push_back((char)cp);
        else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    std::string parse_str() {
        if (pos >= src.size() || src[pos] != '"') throw std::runtime_error("Expected '\"'");
        ++pos;
        std::string out;
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= src.size()) throw std::runtime_error("Unterminated escape");
                char e = src[pos++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos + 2 <= src.size() && src[pos] == '\\' && src[pos + 1] == 'u') {
                            pos += 2;
                            uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

public:
    explicit JsonParser(const std::string& s) : src(s) {}

    JsonVal parse_val() {
        skip_ws();
        if (pos >= src.size()) throw std::runtime_error("Unexpected EOF in JSON");
        char c = src[pos];
        if (c == '"') {
            JsonVal v;
            v.type = JsonVal::J_STR;
            v.s_val = parse_str();
            return v;
        }
        if (c == '{') {
            ++pos;
            JsonVal v;
            v.type = JsonVal::J_OBJ;
            skip_ws();
            if (pos < src.size() && src[pos] == '}') { ++pos; return v; }
            while (true) {
                skip_ws();
                std::string key = parse_str();
                skip_ws();
                if (pos >= src.size() || src[pos] != ':') throw std::runtime_error("Expected ':'");
                ++pos;
                v.o_val.emplace_back(std::move(key), parse_val());
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == '}') { ++pos; break; }
                throw std::runtime_error("Expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            ++pos;
            JsonVal v;
            v.type = JsonVal::J_ARR;
            skip_ws();
            if (pos < src.size() && src[pos] == ']') { ++pos; return v; }
            while (true) {
                v.a_val.push_back(parse_val());
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == ']') { ++pos; break; }
                throw std::runtime_error("Expected ',' or ']'");
            }
            return v;
        }
        if (src.compare(pos, 4, "true") == 0) {
            pos += 4;
            JsonVal v; v.type = JsonVal::J_BOOL; v.b_val = true; return v;
        }
        if (src.compare(pos, 5, "false") == 0) {
            pos += 5;
            JsonVal v; v.type = JsonVal::J_BOOL; v.b_val = false; return v;
        }
        if (src.compare(pos, 4, "null") == 0) {
            pos += 4;
            return JsonVal{};
        }
        // Number
        char* endp = nullptr;
        double d = std::strtod(src.c_str() + pos, &endp);
        if (endp == src.c_str() + pos) throw std::runtime_error("Invalid JSON token");
        pos = (size_t)(endp - src.c_str());
        JsonVal v;
        v.type = JsonVal::J_NUM;
        v.n_val = d;
        return v;
    }
};

inline JsonVal parse_json(const std::string& s) {
    JsonParser p(s);
    return p.parse_val();
}

// ---------------------------------------------------------------------------
// LFM2.5 Chat & Tool Template Formatter
// ---------------------------------------------------------------------------
inline std::string extract_content_text(const JsonVal* c) {
    if (!c || c->is_null()) return "";
    if (c->is_str()) return c->s_val;
    if (c->is_arr()) {
        std::string out;
        for (const auto& item : c->a_val) {
            if (item.is_str()) out += item.s_val;
            else if (item.is_obj()) {
                std::string t = item.get_str("type");
                if (t == "text") out += item.get_str("text");
                else if (t == "image" || t == "image_url") out += "<image>";
                else out += json_dump(item);
            }
        }
        return out;
    }
    return json_dump(*c);
}

inline std::string py_repr_arg(const JsonVal& v) {
    if (v.is_str()) {
        std::string out = "'";
        for (char c : v.s_val) {
            if (c == '\\') out += "\\\\";
            else if (c == '\'') out += "\\'";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else out.push_back(c);
        }
        out.push_back('\'');
        return out;
    }
    return json_dump(v);
}

inline std::string render_lfm2_tool_calls(const JsonVal* tc_arr) {
    if (!tc_arr || !tc_arr->is_arr() || tc_arr->a_val.empty()) return "";
    std::string calls;
    for (size_t i = 0; i < tc_arr->a_val.size(); ++i) {
        if (i) calls += ", ";
        const auto& tc = tc_arr->a_val[i];
        const JsonVal* fn = tc.get("function");
        if (!fn) fn = &tc;
        std::string name = fn->get_str("name");
        const JsonVal* args_v = fn->get("arguments");
        JsonVal parsed_obj;
        const JsonVal* arg_obj = nullptr;
        if (args_v && args_v->is_obj()) {
            arg_obj = args_v;
        } else if (args_v && args_v->is_str() && !args_v->s_val.empty()) {
            try {
                parsed_obj = parse_json(args_v->s_val);
                if (parsed_obj.is_obj()) arg_obj = &parsed_obj;
            } catch (...) {}
        }
        std::string arg_str;
        if (arg_obj) {
            for (size_t j = 0; j < arg_obj->o_val.size(); ++j) {
                if (j) arg_str += ", ";
                arg_str += arg_obj->o_val[j].first + "=" + py_repr_arg(arg_obj->o_val[j].second);
            }
        }
        calls += name + "(" + arg_str + ")";
    }
    return "<|tool_call_start|>[" + calls + "]<|tool_call_end|>";
}

inline std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

inline std::string format_lfm2_chat(
    const JsonVal& req,
    int effective_think_budget,
    bool& out_started_in_think
) {
    std::string prompt = "<|startoftext|>";
    const JsonVal* msgs_v = req.get("messages");
    const JsonVal* tools_v = req.get("tools");

    std::string sys_prompt;
    size_t start_idx = 0;
    if (msgs_v && msgs_v->is_arr() && !msgs_v->a_val.empty()) {
        if (msgs_v->a_val[0].get_str("role") == "system") {
            sys_prompt = extract_content_text(msgs_v->a_val[0].get("content"));
            start_idx = 1;
        }
    }
    if (tools_v && tools_v->is_arr() && !tools_v->a_val.empty()) {
        if (!sys_prompt.empty()) sys_prompt += "\n";
        sys_prompt += "List of tools: [";
        for (size_t i = 0; i < tools_v->a_val.size(); ++i) {
            if (i) sys_prompt += ", ";
            sys_prompt += tools_v->a_val[i].is_str() ? tools_v->a_val[i].s_val : json_dump(tools_v->a_val[i]);
        }
        sys_prompt += "]";
    }
    if (!sys_prompt.empty()) {
        prompt += "<|im_start|>system\n" + sys_prompt + "<|im_end|>\n";
    }

    if (msgs_v && msgs_v->is_arr()) {
        for (size_t i = start_idx; i < msgs_v->a_val.size(); ++i) {
            const auto& m = msgs_v->a_val[i];
            std::string role = m.get_str("role", "user");
            prompt += "<|im_start|>" + role + "\n";
            if (role == "assistant") {
                std::string content = extract_content_text(m.get("content"));
                auto tp = content.rfind("</think>");
                if (tp != std::string::npos) {
                    content = trim_ws(content.substr(tp + 8));
                }
                if (effective_think_budget == 0) {
                    prompt += "<think></think>";
                }
                prompt += content;
                prompt += render_lfm2_tool_calls(m.get("tool_calls"));
                prompt += "<|im_end|>\n";
            } else {
                prompt += extract_content_text(m.get("content"));
                prompt += "<|im_end|>\n";
            }
        }
    }

    if (effective_think_budget == 0) {
        prompt += "<|im_start|>assistant\n<think></think>";
        out_started_in_think = false;
    } else {
        prompt += "<|im_start|>assistant\n<think>";
        out_started_in_think = true;
    }
    return prompt;
}

// ---------------------------------------------------------------------------
// Server Configuration & Live Telemetry State
// ---------------------------------------------------------------------------
struct ServerConfig {
    std::string model_path;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string api_key;
    std::vector<std::string> aliases;
    int ctx_size = 20480;
    int n_threads = 6;
    std::string reasoning_mode = "off"; // off | auto | on
    int reasoning_budget = 0;           // 0 = disabled, -1 = unlimited, >0 = max think tokens
    bool spec_draft = true;
    bool bench_only = false;
};

struct TelemetryState {
    std::atomic<bool> model_ready{false};
    std::atomic<bool> is_processing{false};
    std::atomic<int> ctx_used{0};
    std::atomic<uint64_t> prompt_tokens_total{0};
    std::atomic<uint64_t> predicted_tokens_total{0};
    std::atomic<uint64_t> draft_tokens_total{0};
    std::atomic<uint64_t> accepted_tokens_total{0};
    std::atomic<double> last_prompt_tps{0.0};
    std::atomic<double> last_pred_tps{0.0};
};

// ---------------------------------------------------------------------------
// HTTP/1.1 Parsing & Socket Helpers
// ---------------------------------------------------------------------------
struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers; // lowercased keys
    std::string body;
};

inline bool send_all(sock_t s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int n = ::send(s, data + sent, (int)std::min<size_t>(len - sent, 1 << 20), 0);
#else
        ssize_t n = ::send(s, data + sent, len - sent, MSG_NOSIGNAL);
#endif
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

inline bool send_str(sock_t s, const std::string& str) {
    return send_all(s, str.data(), str.size());
}

inline void send_json_response(sock_t s, int code, const std::string& status_txt, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status_txt << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization, Accept\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(s, oss.str());
}

inline void send_text_response(sock_t s, int code, const std::string& ctype, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " OK\r\n"
        << "Content-Type: " << ctype << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(s, oss.str());
}

inline bool read_http_request(sock_t s, HttpRequest& req) {
    std::string raw;
    raw.reserve(8192);
    char buf[8192];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        int n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, (size_t)n);
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > 32 * 1024 * 1024) return false;
    }

    std::string head = raw.substr(0, header_end);
    size_t body_start = header_end + 4;
    std::istringstream iss(head);
    std::string line;
    if (!std::getline(iss, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    {
        std::istringstream lss(line);
        std::string ver;
        lss >> req.method >> req.path >> ver;
    }
    auto qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);

    size_t content_len = 0;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto cpos = line.find(':');
        if (cpos == std::string::npos) continue;
        std::string k = line.substr(0, cpos);
        for (char& ch : k) ch = (char)std::tolower((unsigned char)ch);
        std::string v = trim_ws(line.substr(cpos + 1));
        req.headers[k] = v;
        if (k == "content-length") {
            content_len = (size_t)std::strtoull(v.c_str(), nullptr, 10);
        }
    }

    req.body = raw.substr(body_start);
    while (req.body.size() < content_len) {
        int n = ::recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.body.append(buf, (size_t)n);
    }
    if (req.body.size() > content_len && content_len > 0) {
        req.body.resize(content_len);
    }
    return !req.method.empty();
}

// ---------------------------------------------------------------------------
// Offline --bench Mode
// ---------------------------------------------------------------------------
inline int run_offline_benchmark(Lfm2Model& model, SpinPool& pool) {
    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.repeat_penalty = 1.0f;

    std::string p_prose =
        "<|startoftext|><|im_start|>system\nYou are a concise computer science professor.<|im_end|>\n"
        "<|im_start|>user\nExplain how CPU cache lines, TLB pages, and SIMD vector registers accelerate matrix multiplication in modern processors.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>";
    auto ids_prose = model.tokenizer.encode(p_prose, true);

    // Warmup 8 tokens
    model.reset_cache();
    model.generate(ids_prose, 8, sp, false, 0, false, pool, nullptr);

    // 1. Pure B=1 Decode + Prefill
    model.reset_cache();
    auto st_b1 = model.generate(ids_prose, 64, sp, false, 0, false, pool, nullptr);
    double pp_tps = st_b1.prompt_tokens * 1000.0 / std::max(0.1, st_b1.prefill_ms);
    double tg_b1 = (st_b1.completion_tokens > 1)
        ? ((st_b1.completion_tokens - 1) * 1000.0 / std::max(0.1, st_b1.decode_ms)) : 0.0;

    // 2. Structured Python Refactoring / Night-Builder Agent Task (Speculative Drafting)
    std::string p_code =
        "<|startoftext|><|im_start|>system\nYou are Strata Night-Builder. Always output clean Python functions.<|im_end|>\n"
        "<|im_start|>user\nRefactor this helper module by adding `validate_record(rec)` before `transform_record(rec)` and keeping all existing checks:\n"
        "```python\n"
        "def transform_record(rec: dict) -> dict:\n"
        "    if not isinstance(rec, dict) or 'id' not in rec or 'payload' not in rec:\n"
        "        raise ValueError('invalid record schema')\n"
        "    return {'id': int(rec['id']), 'payload': str(rec['payload']).strip(), 'valid': True}\n"
        "```\n<|im_end|>\n<|im_start|>assistant\n<think></think>";
    auto ids_code = model.tokenizer.encode(p_code, true);

    model.reset_cache();
    auto st_spec = model.generate(ids_code, 96, sp, true, 0, false, pool, nullptr);
    double pp_code_tps = st_spec.prompt_tokens * 1000.0 / std::max(0.1, st_spec.prefill_ms);
    double tg_spec = (st_spec.completion_tokens > 1)
        ? ((st_spec.completion_tokens - 1) * 1000.0 / std::max(0.1, st_spec.decode_ms)) : 0.0;

    std::printf("\n====================================================================\n");
    std::printf(" STRATA-BASALT AVX-512 VNNI BENCHMARK (threads=%d, ctx=%d)\n", pool.n_threads, model.max_ctx);
    std::printf("====================================================================\n");
    std::printf(" Prefill (prose/code) : %.2f / %.2f tok/s\n", pp_tps, pp_code_tps);
    std::printf(" Decode Pure B=1      : %.2f tok/s (%d tokens in %.1f ms)\n",
                tg_b1, st_b1.completion_tokens, st_b1.decode_ms);
    std::printf(" Decode Speculative   : %.2f tok/s (%d tokens in %.1f ms, accepted %d/%d)\n",
                tg_spec, st_spec.completion_tokens, st_spec.decode_ms,
                st_spec.accepted_tokens, st_spec.drafted_tokens);
    std::printf("====================================================================\n");
    std::printf("{\"pp_tps\": %.2f, \"tg_b1_tps\": %.2f, \"tg_spec_tps\": %.2f, \"accepted\": %d, \"drafted\": %d}\n",
                std::max(pp_tps, pp_code_tps), tg_b1, tg_spec, st_spec.accepted_tokens, st_spec.drafted_tokens);
    std::fflush(stdout);
    return 0;
}

} // namespace basalt

static std::atomic<bool> g_stop_server{false};
static void on_sigint(int) { g_stop_server.store(true); }

int main(int argc, char** argv) {
    using namespace basalt;

    std::signal(SIGINT, on_sigint);
    std::signal(SIGTERM, on_sigint);

    ServerConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_s = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value after " + a);
            return argv[++i];
        };
        if (a == "-m" || a == "--model") cfg.model_path = next_s();
        else if (a == "--host") cfg.host = next_s();
        else if (a == "--port") cfg.port = std::atoi(next_s().c_str());
        else if (a == "--api-key") cfg.api_key = next_s();
        else if (a == "--alias" || a == "-a") {
            std::string raw = next_s();
            std::stringstream ss(raw);
            std::string item;
            while (std::getline(ss, item, ',')) {
                item = trim_ws(item);
                if (!item.empty()) cfg.aliases.push_back(item);
            }
        }
        else if (a == "-c" || a == "--ctx-size") cfg.ctx_size = std::atoi(next_s().c_str());
        else if (a == "-t" || a == "--threads") cfg.n_threads = std::atoi(next_s().c_str());
        else if (a == "--reasoning") cfg.reasoning_mode = next_s();
        else if (a == "--reasoning-budget") cfg.reasoning_budget = std::atoi(next_s().c_str());
        else if (a == "--spec-draft") cfg.spec_draft = (std::atoi(next_s().c_str()) != 0);
        else if (a == "--no-spec-draft") cfg.spec_draft = false;
        else if (a == "--bench") cfg.bench_only = true;
        else if (a == "--metrics" || a == "--no-warmup" || a == "--no-reasoning-preserve" || a == "--no-op-offload") {
            // Accepted for seamless llama-server CLI flag compatibility
        }
        else if (a == "-h" || a == "--help") {
            std::printf("Usage: strata-basalt -m <model.gguf> [--host 127.0.0.1] [--port 8080] [--api-key KEY]\n"
                        "                     [--alias a,b] [-c 20480] [-t 6] [--reasoning off|auto|on]\n"
                        "                     [--reasoning-budget 0] [--spec-draft 1] [--bench]\n");
            return 0;
        }
    }

    if (cfg.model_path.empty()) {
        std::fprintf(stderr, "[basalt] Error: -m <model.gguf> is required.\n");
        return 1;
    }
    if (cfg.reasoning_mode == "off") {
        cfg.reasoning_budget = 0;
    }
    if (cfg.aliases.empty()) {
        size_t slash = cfg.model_path.find_last_of("/\\");
        std::string base = (slash == std::string::npos) ? cfg.model_path : cfg.model_path.substr(slash + 1);
        cfg.aliases.push_back(base);
    }

    if (cfg.bench_only) {
        SpinPool pool(cfg.n_threads);
        Lfm2Model model;
        model.load(cfg.model_path, pool, cfg.ctx_size);
        return run_offline_benchmark(model, pool);
    }

#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "[basalt] WSAStartup failed\n");
        return 1;
    }
#endif

    // Bind listening socket immediately so UI sees port bound while weights repack into VNNI layout!
    sock_t listen_sock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listen_sock == INVALID_SOCK) {
        std::fprintf(stderr, "[basalt] Failed to create TCP socket\n");
        return 1;
    }
    int opt = 1;
    ::setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)cfg.port);
    if (cfg.host == "0.0.0.0" || cfg.host.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        ::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr);
    }

    if (::bind(listen_sock, (sockaddr*)&addr, sizeof(addr)) != 0 || ::listen(listen_sock, 16) != 0) {
        std::fprintf(stderr, "[basalt] Failed to bind/listen on %s:%d\n", cfg.host.c_str(), cfg.port);
        close_sock(listen_sock);
        return 1;
    }

    TelemetryState tel;
    SpinPool pool(cfg.n_threads);
    Lfm2Model model;
    std::mutex infer_mtx;

    // Load model asynchronously while HTTP /health answers 503 {"status":"loading"}
    std::atomic<bool> load_failed{false};
    std::thread loader_thread([&]() {
        try {
            std::lock_guard<std::mutex> lk(infer_mtx);
            model.load(cfg.model_path, pool, cfg.ctx_size);
            tel.model_ready.store(true, std::memory_order_release);
            std::printf("server_run_i: model loaded (Basalt-CPU AVX-512 VNNI | spec_draft=%s)\n",
                        cfg.spec_draft ? "ON" : "OFF");
            std::printf("server_on_li: listening on http://%s:%d\n", cfg.host.c_str(), cfg.port);
            std::fflush(stdout);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[basalt] Fatal load error: %s\n", e.what());
            load_failed.store(true);
            g_stop_server.store(true);
        }
    });

    auto check_auth = [&](const HttpRequest& req) -> bool {
        if (cfg.api_key.empty()) return true;
        auto it = req.headers.find("authorization");
        if (it != req.headers.end()) {
            const std::string& v = it->second;
            if (v.size() > 7 && (v.compare(0, 7, "Bearer ") == 0 || v.compare(0, 7, "bearer ") == 0)) {
                return trim_ws(v.substr(7)) == cfg.api_key;
            }
            return v == cfg.api_key;
        }
        auto it2 = req.headers.find("x-api-key");
        if (it2 != req.headers.end()) return it2->second == cfg.api_key;
        return false;
    };

    auto handle_client = [&](sock_t cs) {
        int nodelay = 1;
        ::setsockopt(cs, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(nodelay));

        HttpRequest req;
        if (!read_http_request(cs, req)) {
            close_sock(cs);
            return;
        }

        if (req.method == "OPTIONS") {
            send_json_response(cs, 200, "OK", "{}");
            close_sock(cs);
            return;
        }

        if (req.path == "/health" || req.path == "/v1/health") {
            if (tel.model_ready.load(std::memory_order_acquire)) {
                send_json_response(cs, 200, "OK", "{\"status\":\"ok\",\"engine\":\"strata-basalt-avx512\"}");
            } else {
                send_json_response(cs, 503, "Service Unavailable",
                                   "{\"error\":{\"message\":\"Loading model\",\"type\":\"unavailable_error\",\"code\":503},\"status\":\"loading\"}");
            }
            close_sock(cs);
            return;
        }

        // Note: /slots and /metrics may also be polled with or without api_key locally; allow localhost or valid key
        if (req.path == "/v1/models" || req.path == "/v1/chat/completions" || req.path == "/v1/completions") {
            if (!check_auth(req)) {
                send_json_response(cs, 401, "Unauthorized",
                    "{\"error\":{\"message\":\"Invalid API key\",\"type\":\"authentication_error\",\"code\":401}}");
                close_sock(cs);
                return;
            }
        }

        if (req.path == "/v1/models") {
            long long now_ts = (long long)std::time(nullptr);
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[";
            for (size_t i = 0; i < cfg.aliases.size(); ++i) {
                if (i) oss << ",";
                oss << "{\"id\":\"" << json_escape(cfg.aliases[i])
                    << "\",\"object\":\"model\",\"created\":" << now_ts
                    << ",\"owned_by\":\"strata-basalt\"}";
            }
            oss << "]}";
            send_json_response(cs, 200, "OK", oss.str());
            close_sock(cs);
            return;
        }

        if (req.path == "/slots") {
            std::ostringstream oss;
            oss << "[{\"id\":0,\"is_processing\":" << (tel.is_processing.load() ? "true" : "false")
                << ",\"n_ctx\":" << cfg.ctx_size
                << ",\"next_token\":[{\"n_decoded\":" << tel.ctx_used.load() << "}]}]";
            send_json_response(cs, 200, "OK", oss.str());
            close_sock(cs);
            return;
        }

        if (req.path == "/metrics") {
            std::ostringstream oss;
            oss << "llamacpp:prompt_tokens_total " << tel.prompt_tokens_total.load() << "\n"
                << "llamacpp:tokens_predicted_total " << tel.predicted_tokens_total.load() << "\n"
                << "llamacpp:predicted_tokens_seconds " << tel.last_pred_tps.load() << "\n"
                << "llamacpp:prompt_tokens_seconds " << tel.last_prompt_tps.load() << "\n"
                << "llamacpp:spec_decode_num_draft_tokens_total " << tel.draft_tokens_total.load() << "\n"
                << "llamacpp:spec_decode_num_accepted_tokens_total " << tel.accepted_tokens_total.load() << "\n";
            send_text_response(cs, 200, "text/plain; version=0.0.4", oss.str());
            close_sock(cs);
            return;
        }

        if ((req.path == "/v1/chat/completions" || req.path == "/v1/completions") && req.method == "POST") {
            if (!tel.model_ready.load(std::memory_order_acquire)) {
                send_json_response(cs, 503, "Service Unavailable",
                    "{\"error\":{\"message\":\"Model is still loading\",\"type\":\"unavailable_error\",\"code\":503}}");
                close_sock(cs);
                return;
            }

            JsonVal jreq;
            try {
                jreq = parse_json(req.body);
            } catch (const std::exception& e) {
                send_json_response(cs, 400, "Bad Request",
                    "{\"error\":{\"message\":\"Invalid JSON: " + json_escape(e.what()) + "\"}}");
                close_sock(cs);
                return;
            }

            bool stream = jreq.get_bool("stream", false);
            int max_tokens = jreq.get_int("max_tokens", jreq.get_int("max_completion_tokens", 2048));
            if (max_tokens <= 0) max_tokens = 2048;

            SamplingParams sp;
            sp.temperature = (float)jreq.get_num("temperature", 0.1);
            sp.top_p = (float)jreq.get_num("top_p", 0.95);
            sp.top_k = jreq.get_int("top_k", 50);
            sp.repeat_penalty = (float)jreq.get_num("repeat_penalty", 1.05);
            if (sp.temperature <= 1e-5f && jreq.get("repeat_penalty") == nullptr) {
                sp.repeat_penalty = 1.0f; // True greedy when temperature == 0
            }
            sp.seed = (uint64_t)jreq.get_num("seed", (double)std::chrono::steady_clock::now().time_since_epoch().count());

            std::vector<std::string> stop_strs;
            if (const JsonVal* sv = jreq.get("stop")) {
                if (sv->is_str() && !sv->s_val.empty()) stop_strs.push_back(sv->s_val);
                else if (sv->is_arr()) {
                    for (const auto& it : sv->a_val) if (it.is_str() && !it.s_val.empty()) stop_strs.push_back(it.s_val);
                }
            }

            int eff_budget = cfg.reasoning_budget;
            if (const JsonVal* rb = jreq.get("reasoning_budget")) {
                if (rb->is_num()) eff_budget = (int)rb->n_val;
            }
            if (jreq.get_str("reasoning_effort") == "none") eff_budget = 0;
            if (const JsonVal* kw = jreq.get("chat_template_kwargs")) {
                if (const JsonVal* et = kw->get("enable_thinking")) {
                    if (et->is_bool() && !et->b_val) eff_budget = 0;
                    if (et->is_bool() && et->b_val && eff_budget == 0) eff_budget = -1;
                }
            }

            std::string req_model = jreq.get_str("model", cfg.aliases[0]);
            bool started_in_think = false;
            std::string prompt_text;
            if (req.path == "/v1/completions") {
                prompt_text = jreq.get_str("prompt", "");
                started_in_think = false;
            } else {
                prompt_text = format_lfm2_chat(jreq, eff_budget, started_in_think);
            }

            std::lock_guard<std::mutex> lk(infer_mtx);
            tel.is_processing.store(true);

            auto prompt_ids = model.tokenizer.encode(prompt_text, true);
            long long created_ts = (long long)std::time(nullptr);
            std::string cmpl_id = "chatcmpl-basalt-" + std::to_string(created_ts);

            if (stream) {
                std::string sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Connection: close\r\n"
                    "Access-Control-Allow-Origin: *\r\n\r\n";
                if (!send_str(cs, sse_hdr)) {
                    tel.is_processing.store(false);
                    close_sock(cs);
                    return;
                }
                // Initial role chunk
                std::ostringstream init_ev;
                init_ev << "data: {\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                        << created_ts << ",\"model\":\"" << json_escape(req_model)
                        << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                send_str(cs, init_ev.str());
            }

            bool cur_in_think = started_in_think;
            bool just_exited_think = !started_in_think;
            std::string full_reasoning;
            std::string full_content;
            bool client_alive = true;

            GenerationStats gst = model.generate(
                prompt_ids,
                max_tokens,
                sp,
                cfg.spec_draft,
                eff_budget,
                started_in_think,
                pool,
                [&](int32_t tok_id, const std::string& piece) -> bool {
                    tel.ctx_used.store(model.kv_len);
                    if (tok_id == model.tokenizer.think_start_id) {
                        cur_in_think = true;
                        return true;
                    }
                    if (tok_id == model.tokenizer.think_end_id) {
                        cur_in_think = false;
                        just_exited_think = true;
                        return true;
                    }

                    std::string emit = piece;
                    if (!cur_in_think && just_exited_think) {
                        size_t p = 0;
                        while (p < emit.size() && (emit[p] == '\n' || emit[p] == '\r')) ++p;
                        emit = emit.substr(p);
                        if (!emit.empty()) just_exited_think = false;
                        else return true;
                    }

                    if (cur_in_think) {
                        full_reasoning += emit;
                    } else {
                        full_content += emit;
                        for (const auto& s : stop_strs) {
                            if (full_content.size() >= s.size() &&
                                full_content.compare(full_content.size() - s.size(), s.size(), s) == 0) {
                                full_content.resize(full_content.size() - s.size());
                                return false;
                            }
                        }
                    }

                    if (stream && !emit.empty()) {
                        std::string field = cur_in_think ? "reasoning_content" : "content";
                        std::ostringstream ev;
                        ev << "data: {\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                           << created_ts << ",\"model\":\"" << json_escape(req_model)
                           << "\",\"choices\":[{\"index\":0,\"delta\":{\"" << field << "\":\""
                           << json_escape(emit) << "\"},\"finish_reason\":null}]}\n\n";
                        if (!send_str(cs, ev.str())) {
                            client_alive = false;
                            return false;
                        }
                    }
                    return true;
                }
            );

            int new_prompt_toks = std::max(1, gst.prompt_tokens - gst.cached_prefix_tokens);
            double pp_tps = new_prompt_toks * 1000.0 / std::max(0.5, gst.prefill_ms);
            double tg_tps = (gst.completion_tokens > 1)
                ? ((gst.completion_tokens - 1) * 1000.0 / std::max(0.5, gst.decode_ms))
                : (gst.completion_tokens * 1000.0 / std::max(0.5, gst.prefill_ms + gst.decode_ms));

            tel.ctx_used.store(model.kv_len);
            tel.prompt_tokens_total.fetch_add((uint64_t)gst.prompt_tokens);
            tel.predicted_tokens_total.fetch_add((uint64_t)gst.completion_tokens);
            tel.draft_tokens_total.fetch_add((uint64_t)gst.drafted_tokens);
            tel.accepted_tokens_total.fetch_add((uint64_t)gst.accepted_tokens);
            tel.last_prompt_tps.store(pp_tps);
            tel.last_pred_tps.store(tg_tps);
            tel.is_processing.store(false);

            // Emit log lines matching llama-server telemetry regex in strata_core.py!
            std::printf("slot print_timing: prompt eval time = %.2f ms / %d tokens (%.2f tokens per second) [cached=%d]\n",
                        gst.prefill_ms, new_prompt_toks, pp_tps, gst.cached_prefix_tokens);
            std::printf("slot print_timing: eval time = %.2f ms / %d runs (%.2f tokens per second) [spec=%d/%d]\n",
                        gst.decode_ms, gst.completion_tokens, tg_tps, gst.accepted_tokens, gst.drafted_tokens);
            std::fflush(stdout);

            std::ostringstream timings_json;
            timings_json << "{\"prompt_n\":" << new_prompt_toks
                         << ",\"prompt_ms\":" << gst.prefill_ms
                         << ",\"prompt_per_second\":" << pp_tps
                         << ",\"predicted_n\":" << gst.completion_tokens
                         << ",\"predicted_ms\":" << gst.decode_ms
                         << ",\"predicted_per_second\":" << tg_tps
                         << ",\"cache_n\":" << gst.cached_prefix_tokens << "}";

            if (stream) {
                if (client_alive) {
                    std::ostringstream fin;
                    fin << "data: {\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                        << created_ts << ",\"model\":\"" << json_escape(req_model)
                        << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                        << gst.finish_reason << "\"}],\"usage\":{\"prompt_tokens\":" << gst.prompt_tokens
                        << ",\"completion_tokens\":" << gst.completion_tokens
                        << ",\"total_tokens\":" << (gst.prompt_tokens + gst.completion_tokens)
                        << "},\"timings\":" << timings_json.str() << "}\n\n"
                        << "data: [DONE]\n\n";
                    send_str(cs, fin.str());
                }
            } else {
                std::ostringstream resp;
                resp << "{\"id\":\"" << cmpl_id
                     << "\",\"object\":\"" << ((req.path == "/v1/completions") ? "text_completion" : "chat.completion")
                     << "\",\"created\":" << created_ts
                     << ",\"model\":\"" << json_escape(req_model) << "\",\"choices\":[{\"index\":0,";
                if (req.path == "/v1/completions") {
                    resp << "\"text\":\"" << json_escape(full_content) << "\",";
                } else {
                    resp << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(full_content) << "\"";
                    if (!full_reasoning.empty()) {
                        resp << ",\"reasoning_content\":\"" << json_escape(full_reasoning) << "\"";
                    }
                    resp << "},";
                }
                resp << "\"finish_reason\":\"" << gst.finish_reason << "\"}],"
                     << "\"usage\":{\"prompt_tokens\":" << gst.prompt_tokens
                     << ",\"completion_tokens\":" << gst.completion_tokens
                     << ",\"total_tokens\":" << (gst.prompt_tokens + gst.completion_tokens) << "},"
                     << "\"timings\":" << timings_json.str() << "}";
                send_json_response(cs, 200, "OK", resp.str());
            }

            close_sock(cs);
            return;
        }

        send_json_response(cs, 404, "Not Found", "{\"error\":{\"message\":\"Endpoint not found\"}}");
        close_sock(cs);
    };

    // Main HTTP accept loop (supports concurrent /health, /slots, /metrics polling while inference runs!)
    while (!g_stop_server.load()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(listen_sock, &rfds);
        timeval tv{0, 250000}; // 250 ms poll for clean shutdown
        int r = ::select((int)listen_sock + 1, &rfds, nullptr, nullptr, &tv);
        if (r > 0 && FD_ISSET(listen_sock, &rfds)) {
            sock_t cs = ::accept(listen_sock, nullptr, nullptr);
            if (cs != INVALID_SOCK) {
                std::thread(handle_client, cs).detach();
            }
        }
    }

    close_sock(listen_sock);
    if (loader_thread.joinable()) loader_thread.join();
#ifdef _WIN32
    WSACleanup();
#endif
    return load_failed.load() ? 1 : 0;
}
