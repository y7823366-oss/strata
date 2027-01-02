#pragma once
// bpe_tokenizer.hpp — Zero-dependency GPT-2 / LFM2 / Qwen byte-level BPE tokenizer for Strata-Basalt.

#include "gguf_loader.hpp"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt {

class BpeTokenizer {
public:
    std::vector<std::string> id_to_token;
    std::vector<int32_t> token_types;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_ranks;
    std::vector<std::pair<std::string, int32_t>> special_tokens; // sorted longest-first

    std::string byte_to_utf8[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    int32_t bos_id = 124894;
    int32_t eos_id = 124900;
    int32_t pad_id = 124893;
    int32_t im_end_id = -1;
    int32_t think_start_id = -1;
    int32_t think_end_id = -1;
    bool add_bos = false;

    static std::string codepoint_to_utf8(uint32_t cp) {
        std::string out;
        if (cp <= 0x7F) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return out;
    }

    static size_t next_utf8_cp(const std::string& s, size_t pos, uint32_t& cp) {
        unsigned char c0 = (unsigned char)s[pos];
        if (c0 < 0x80) { cp = c0; return 1; }
        if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
            cp = ((uint32_t)(c0 & 0x1F) << 6) | ((unsigned char)s[pos + 1] & 0x3F);
            return 2;
        }
        if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
            cp = ((uint32_t)(c0 & 0x0F) << 12)
               | ((uint32_t)((unsigned char)s[pos + 1] & 0x3F) << 6)
               | ((unsigned char)s[pos + 2] & 0x3F);
            return 3;
        }
        if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
            cp = ((uint32_t)(c0 & 0x07) << 18)
               | ((uint32_t)((unsigned char)s[pos + 1] & 0x3F) << 12)
               | ((uint32_t)((unsigned char)s[pos + 2] & 0x3F) << 6)
               | ((unsigned char)s[pos + 3] & 0x3F);
            return 4;
        }
        cp = c0;
        return 1;
    }

    void init_gpt2_byte_tables() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t extra = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : (256U + extra++);
            byte_to_utf8[b] = codepoint_to_utf8(cp);
            cp_to_byte[cp] = (uint8_t)b;
        }
    }

    void load_from_gguf(const GgufFile& gguf) {
        init_gpt2_byte_tables();
        bos_id = (int32_t)gguf.get_int("tokenizer.ggml.bos_token_id", 124894);
        eos_id = (int32_t)gguf.get_int("tokenizer.ggml.eos_token_id", 124900);
        pad_id = (int32_t)gguf.get_int("tokenizer.ggml.padding_token_id", 124893);
        add_bos = gguf.get_int("tokenizer.ggml.add_bos_token", 0) != 0;

        auto it_tok = gguf.kv_arr_str.find("tokenizer.ggml.tokens");
        if (it_tok == gguf.kv_arr_str.end()) throw std::runtime_error("Missing tokenizer.ggml.tokens");
        id_to_token = it_tok->second;

        auto it_tt = gguf.kv_arr_int.find("tokenizer.ggml.token_type");
        if (it_tt != gguf.kv_arr_int.end()) {
            token_types.resize(it_tt->second.size());
            for (size_t i = 0; i < it_tt->second.size(); ++i) token_types[i] = (int32_t)it_tt->second[i];
        } else {
            token_types.assign(id_to_token.size(), 1);
        }

        token_to_id.reserve(id_to_token.size() * 2);
        for (size_t i = 0; i < id_to_token.size(); ++i) {
            const auto& t = id_to_token[i];
            token_to_id[t] = (int32_t)i;
            // Control / user-defined / special tokens (type 3 or 4, or <|...|> / <think> / </think>)
            int32_t tt = (i < token_types.size()) ? token_types[i] : 1;
            if ((tt == 3 || tt == 4) && t.size() >= 3) {
                special_tokens.emplace_back(t, (int32_t)i);
            }
        }

        // Ensure <think> and </think> are treated as special if present in vocab
        for (const char* tag : {"<think>", "</think>", "<|im_start|>", "<|im_end|>", "<|tool_call_start|>", "<|tool_call_end|>"}) {
            auto it = token_to_id.find(tag);
            if (it != token_to_id.end()) {
                bool exists = false;
                for (auto& sp : special_tokens) if (sp.second == it->second) { exists = true; break; }
                if (!exists) special_tokens.emplace_back(tag, it->second);
            }
        }
        std::sort(special_tokens.begin(), special_tokens.end(), [](const auto& a, const auto& b) {
            return a.first.size() > b.first.size();
        });

        if (token_to_id.count("<|im_end|>")) im_end_id = token_to_id["<|im_end|>"];
        if (token_to_id.count("<think>")) think_start_id = token_to_id["<think>"];
        if (token_to_id.count("</think>")) think_end_id = token_to_id["</think>"];

        auto it_m = gguf.kv_arr_str.find("tokenizer.ggml.merges");
        if (it_m != gguf.kv_arr_str.end()) {
            merge_ranks.reserve(it_m->second.size() * 2);
            for (size_t i = 0; i < it_m->second.size(); ++i) {
                merge_ranks[it_m->second[i]] = (int32_t)i;
            }
        }
    }

    bool is_eos(int32_t id) const {
        return id == eos_id || (im_end_id >= 0 && id == im_end_id);
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || (size_t)id >= id_to_token.size()) return "";
        int32_t tt = ((size_t)id < token_types.size()) ? token_types[(size_t)id] : 1;
        const std::string& raw = id_to_token[(size_t)id];
        if (tt == 3 || tt == 4) return raw;
        std::string out;
        out.reserve(raw.size());
        size_t pos = 0;
        while (pos < raw.size()) {
            uint32_t cp = 0;
            size_t adv = next_utf8_cp(raw, pos, cp);
            auto it = cp_to_byte.find(cp);
            if (it != cp_to_byte.end()) {
                out.push_back((char)it->second);
            } else {
                out.append(raw, pos, adv);
            }
            pos += adv;
        }
        return out;
    }

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const {
        std::vector<int32_t> out;
        if (add_bos) out.push_back(bos_id);
        if (text.empty()) return out;

        size_t pos = 0;
        while (pos < text.size()) {
            if (parse_special && !special_tokens.empty()) {
                // Find earliest matching special token from pos onwards
                size_t best_pos = std::string::npos;
                size_t best_len = 0;
                int32_t best_id = -1;
                // Quick scan: most special tokens start with '<'
                for (size_t scan = pos; scan < text.size(); ++scan) {
                    char c = text[scan];
                    if (c != '<' && c != '[') continue;
                    for (const auto& sp : special_tokens) {
                        if (sp.first[0] == c && scan + sp.first.size() <= text.size() &&
                            std::memcmp(text.data() + scan, sp.first.data(), sp.first.size()) == 0) {
                            best_pos = scan;
                            best_len = sp.first.size();
                            best_id = sp.second;
                            break; // special_tokens is sorted longest-first
                        }
                    }
                    if (best_pos != std::string::npos) break;
                }
                if (best_pos != std::string::npos) {
                    if (best_pos > pos) encode_plain_segment(text.substr(pos, best_pos - pos), out);
                    out.push_back(best_id);
                    pos = best_pos + best_len;
                    continue;
                }
            }
            encode_plain_segment(text.substr(pos), out);
            break;
        }
        return out;
    }

private:
    static bool is_ascii_letter(unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    }
    static bool is_ascii_digit(unsigned char c) {
        return (c >= '0' && c <= '9');
    }
    static bool is_unicode_whitespace(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0xA0;
    }
    static bool is_unicode_digit(uint32_t cp) {
        return (cp >= '0' && cp <= '9');
    }
    static bool is_unicode_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp < 0x80) return false;
        if (cp == 0xA0) return false;
        // Common Unicode punctuation / symbol blocks excluded from \p{L}
        if (cp >= 0x2000 && cp <= 0x2BFF) return false; // General punctuation, arrows, math, box drawing, dingbats
        if (cp >= 0x3000 && cp <= 0x303F) return false; // CJK symbols & punctuation
        if (cp >= 0xFE30 && cp <= 0xFE6F) return false;
        if (cp >= 0xFF00 && cp <= 0xFF0F) return false;
        if (cp >= 0xFF1A && cp <= 0xFF20) return false;
        if (cp >= 0xFF3B && cp <= 0xFF40) return false;
        if (cp >= 0xFF5B && cp <= 0xFF65) return false;
        if (cp >= 0x1F000) return false;                // Emoji / symbols
        if (cp >= 0x00A1 && cp <= 0x00BF && cp != 0x00AA && cp != 0x00B5 && cp != 0x00BA) return false;
        if (cp == 0x00D7 || cp == 0x00F7) return false;
        return true;
    }

    // Pre-tokenize following exact cl100k_base / Llama-3 / LFM2 7-branch regex:
    //   1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    //   2. [^\r\n\p{L}\p{N}]?\p{L}+
    //   3. \p{N}{1,3}
    //   4.  ?[^\s\p{L}\p{N}]+[\r\n]*
    //   5. \s*[\r\n]+
    //   6. \s+(?!\S)
    //   7. \s+
    static std::vector<std::string> pre_tokenize(const std::string& s) {
        std::vector<std::string> chunks;
        size_t i = 0, n = s.size();
        while (i < n) {
            uint32_t cp0 = 0;
            size_t adv0 = next_utf8_cp(s, i, cp0);

            // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (cp0 == '\'' && i + 1 < n) {
                char n1 = (char)std::tolower((unsigned char)s[i + 1]);
                if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
                    chunks.push_back(s.substr(i, 2));
                    i += 2;
                    continue;
                }
                if (i + 2 < n) {
                    char n2 = (char)std::tolower((unsigned char)s[i + 2]);
                    if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                        chunks.push_back(s.substr(i, 3));
                        i += 3;
                        continue;
                    }
                }
            }

            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_unicode_letter(cp0)) {
                size_t st = i;
                i += adv0;
                while (i < n) {
                    uint32_t cp = 0;
                    size_t adv = next_utf8_cp(s, i, cp);
                    if (is_unicode_letter(cp)) i += adv;
                    else break;
                }
                chunks.push_back(s.substr(st, i - st));
                continue;
            }
            if (cp0 != '\r' && cp0 != '\n' && !is_unicode_digit(cp0) && i + adv0 < n) {
                uint32_t cp1 = 0;
                size_t adv1 = next_utf8_cp(s, i + adv0, cp1);
                if (is_unicode_letter(cp1)) {
                    size_t st = i;
                    i += adv0 + adv1;
                    while (i < n) {
                        uint32_t cp = 0;
                        size_t adv = next_utf8_cp(s, i, cp);
                        if (is_unicode_letter(cp)) i += adv;
                        else break;
                    }
                    chunks.push_back(s.substr(st, i - st));
                    continue;
                }
            }

            // 3. \p{N}{1,3}
            if (is_unicode_digit(cp0)) {
                size_t st = i;
                i += adv0;
                int dcnt = 1;
                while (dcnt < 3 && i < n) {
                    uint32_t cp = 0;
                    size_t adv = next_utf8_cp(s, i, cp);
                    if (is_unicode_digit(cp)) {
                        i += adv;
                        ++dcnt;
                    } else break;
                }
                chunks.push_back(s.substr(st, i - st));
                continue;
            }

            // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
            {
                size_t p = i;
                if (cp0 == ' ' && i + 1 < n) {
                    uint32_t cp1 = 0;
                    size_t adv1 = next_utf8_cp(s, i + 1, cp1);
                    if (!is_unicode_whitespace(cp1) && !is_unicode_letter(cp1) && !is_unicode_digit(cp1)) {
                        p = i + 1;
                    }
                }
                uint32_t cpp = 0;
                size_t advp = next_utf8_cp(s, p, cpp);
                if (!is_unicode_whitespace(cpp) && !is_unicode_letter(cpp) && !is_unicode_digit(cpp)) {
                    size_t st = i;
                    i = p + advp;
                    while (i < n) {
                        uint32_t cp = 0;
                        size_t adv = next_utf8_cp(s, i, cp);
                        if (!is_unicode_whitespace(cp) && !is_unicode_letter(cp) && !is_unicode_digit(cp)) {
                            i += adv;
                        } else break;
                    }
                    while (i < n && (s[i] == '\r' || s[i] == '\n')) ++i;
                    chunks.push_back(s.substr(st, i - st));
                    continue;
                }
            }

            // 5, 6, 7. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
            if (is_unicode_whitespace(cp0)) {
                size_t st = i;
                size_t last_nl_end = std::string::npos;
                size_t scan = i;
                while (scan < n) {
                    uint32_t cp = 0;
                    size_t adv = next_utf8_cp(s, scan, cp);
                    if (!is_unicode_whitespace(cp)) break;
                    scan += adv;
                    if (cp == '\r' || cp == '\n') last_nl_end = scan;
                }
                // Branch 5: \s*[\r\n]+ matches greedily up through the last \r or \n in the whitespace run
                if (last_nl_end != std::string::npos) {
                    i = last_nl_end;
                    chunks.push_back(s.substr(st, i - st));
                    continue;
                }
                // No newlines in this whitespace run [st, scan)
                // Branch 6: \s+(?!\S) — if scan == n, consume all; if scan < n and run length > 1 codepoint,
                // consume up to the second-to-last whitespace char so the final single space can attach in next iter!
                if (scan == n) {
                    i = scan;
                    chunks.push_back(s.substr(st, i - st));
                    continue;
                }
                // Count how many whitespace chars in [st, scan)
                std::vector<size_t> ws_pos;
                size_t tmp = st;
                while (tmp < scan) {
                    ws_pos.push_back(tmp);
                    uint32_t cp = 0;
                    tmp += next_utf8_cp(s, tmp, cp);
                }
                if (ws_pos.size() > 1) {
                    // \s+(?!\S) matches all except the last whitespace character!
                    i = ws_pos.back();
                    chunks.push_back(s.substr(st, i - st));
                    continue;
                }
                // Single whitespace char (e.g. ' ' before a digit) -> Branch 7: \s+
                i = scan;
                chunks.push_back(s.substr(st, i - st));
                continue;
            }

            chunks.push_back(s.substr(i, adv0));
            i += adv0;
        }
        return chunks;
    }

    void bpe_word(const std::string& piece, std::vector<int32_t>& out) const {
        if (piece.empty()) return;
        std::vector<std::string> syms;
        syms.reserve(piece.size());
        for (unsigned char b : piece) syms.push_back(byte_to_utf8[b]);

        if (syms.size() == 1) {
            auto it = token_to_id.find(syms[0]);
            if (it != token_to_id.end()) out.push_back(it->second);
            return;
        }

        // Fast direct lookup if whole piece is already a single vocab token!
        std::string full_encoded;
        for (const auto& s : syms) full_encoded += s;
        auto it_full = token_to_id.find(full_encoded);
        if (it_full != token_to_id.end()) {
            out.push_back(it_full->second);
            return;
        }

        while (syms.size() > 1) {
            int32_t best_rank = INT32_MAX;
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string key = syms[i] + " " + syms[i + 1];
                auto it = merge_ranks.find(key);
                if (it != merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + (ptrdiff_t)best_idx + 1);
        }

        for (const auto& s : syms) {
            auto it = token_to_id.find(s);
            if (it != token_to_id.end()) out.push_back(it->second);
        }
    }

    void encode_plain_segment(const std::string& seg, std::vector<int32_t>& out) const {
        for (const auto& chunk : pre_tokenize(seg)) {
            bpe_word(chunk, out);
        }
    }
};

} // namespace basalt
