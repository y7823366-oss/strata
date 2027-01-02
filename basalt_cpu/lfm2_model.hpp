#pragma once
// lfm2_model.hpp — Zero-overhead native C++20 AVX-512 VNNI engine for LFM2.5-24B-A2B (lfm2moe):
//   - Parallel streaming GGUF -> 64B-aligned VNNI repacker (peak staging RAM: 32 MiB)
//   - 30 ShortConv layers + 10 GQA KV-grouped Online FlashAttention layers (FP16 KV cache)
//   - 2 Leading Dense SwiGLU layers + 38 Top-4/64 Sigmoid+Bias Routed MoE layers (fused & coalesced)
//   - Lossless N-gram/Suffix Multi-Token Speculative Drafter with O(1) KV + ShortConv state rollback
//   - Multi-checkpoint Prefix Cache Reuse for instant multi-turn chat & Strata Night-Builder steps

#include "bpe_tokenizer.hpp"
#include "gguf_loader.hpp"
#include "vnni_kernels.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace basalt {

// ---------------------------------------------------------------------------
// Zero-Copy 64-Byte-Aligned `.basalt` Pre-Packed Weight Mmap Arena (`BASALT01`)
// Stores Always-Active Dense Segment first [64 .. dense_end_off) and Sparse
// Routed MoE Experts second [dense_end_off .. total_size).
// Eliminates 100% of dirty private heap commit (~8.9 GiB -> 0.0 GiB), prevents
// Windows Memory Compression / pagefile swap, and enables <1s instant startup!
// ---------------------------------------------------------------------------
struct BasaltPackHeader {
    char magic[8];          // "BASALT01"
    uint64_t gguf_size;     // Source GGUF byte size for automatic cache invalidation
    uint64_t dense_end_off; // End offset of always-active dense + router weights
    uint64_t total_size;    // Total .basalt file size in bytes
    uint64_t arch_hash;     // Model shape sanity hash
    uint64_t reserved[3];
};
static_assert(sizeof(BasaltPackHeader) == 64, "BasaltPackHeader must be 64 bytes");

struct BasaltMmapArena {
    uint8_t* base = nullptr;
    size_t size_bytes = 0;
    bool writable = false;
#ifdef _WIN32
    HANDLE h_file = INVALID_HANDLE_VALUE;
    HANDLE h_map = nullptr;
#else
    int fd = -1;
#endif

    BasaltMmapArena() = default;
    ~BasaltMmapArena() { close(); }
    BasaltMmapArena(const BasaltMmapArena&) = delete;
    BasaltMmapArena& operator=(const BasaltMmapArena&) = delete;

    void close() {
#ifdef _WIN32
        if (base) {
            if (writable) FlushViewOfFile(base, 0);
            UnmapViewOfFile(base);
            base = nullptr;
        }
        if (h_map) { CloseHandle(h_map); h_map = nullptr; }
        if (h_file != INVALID_HANDLE_VALUE) { CloseHandle(h_file); h_file = INVALID_HANDLE_VALUE; }
#else
        if (base && base != MAP_FAILED) {
            if (writable) msync(base, size_bytes, MS_SYNC);
            munmap(base, size_bytes);
        }
        base = nullptr;
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        size_bytes = 0;
        writable = false;
    }

    bool open_ro(const std::string& path) {
        close();
#ifdef _WIN32
        h_file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(h_file, &fsz) || fsz.QuadPart < 64) { close(); return false; }
        size_bytes = (size_t)fsz.QuadPart;
        h_map = CreateFileMappingA(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map) { close(); return false; }
        base = static_cast<uint8_t*>(MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, 0));
        if (!base) { close(); return false; }
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 64) { close(); return false; }
        size_bytes = (size_t)st.st_size;
        void* p = ::mmap(nullptr, size_bytes, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { close(); return false; }
        base = static_cast<uint8_t*>(p);
#endif
        writable = false;
        return true;
    }

    bool create_rw(const std::string& path, size_t total_bytes) {
        close();
#ifdef _WIN32
        h_file = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                             CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_file == INVALID_HANDLE_VALUE) return false;
        DWORD hi = (DWORD)((uint64_t)total_bytes >> 32);
        DWORD lo = (DWORD)((uint64_t)total_bytes & 0xFFFFFFFFULL);
        h_map = CreateFileMappingA(h_file, nullptr, PAGE_READWRITE, hi, lo, nullptr);
        if (!h_map) { close(); return false; }
        base = static_cast<uint8_t*>(MapViewOfFile(h_map, FILE_MAP_ALL_ACCESS, 0, 0, 0));
        if (!base) { close(); return false; }
#else
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return false;
        if (ftruncate(fd, (off_t)total_bytes) != 0) { close(); return false; }
        void* p = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { close(); return false; }
        base = static_cast<uint8_t*>(p);
#endif
        size_bytes = total_bytes;
        writable = true;
        return true;
    }

    static uint64_t free_disk_bytes(const std::string& filepath) {
#ifdef _WIN32
        size_t sl = filepath.find_last_of("/\\");
        std::string dir = (sl == std::string::npos) ? "." : filepath.substr(0, sl + 1);
        ULARGE_INTEGER avail{}, tot{}, free_b{};
        if (GetDiskFreeSpaceExA(dir.c_str(), &avail, &tot, &free_b)) return (uint64_t)avail.QuadPart;
        return 0;
#else
        size_t sl = filepath.find_last_of('/');
        std::string dir = (sl == std::string::npos) ? "." : filepath.substr(0, sl + 1);
        struct statvfs sv{};
        if (statvfs(dir.c_str(), &sv) == 0) return (uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize;
        return 0;
#endif
    }

    void prefetch_smart(size_t dense_end_off) const {
        if (!base || size_bytes == 0) return;
#ifdef _WIN32
        struct MemRange { void* VirtualAddress; SIZE_T NumberOfBytes; };
        using PrefetchFn = BOOL (WINAPI*)(HANDLE, ULONG_PTR, MemRange*, ULONG);
        auto fn = reinterpret_cast<PrefetchFn>(
            GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory"));

        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        GlobalMemoryStatusEx(&ms);
        // Leave 1.8 GiB headroom for OS + KV cache + desktop apps so Windows NEVER compresses or swaps!
        uint64_t safe_budget = (ms.ullAvailPhys > (1800ULL << 20))
            ? (ms.ullAvailPhys - (1800ULL << 20))
            : std::min<uint64_t>(dense_end_off, ms.ullAvailPhys / 2);
        size_t target = (size_t)std::min<uint64_t>(size_bytes, std::max<uint64_t>(dense_end_off, safe_budget));

        if (fn) {
            constexpr size_t CHUNK = 256ULL << 20;
            for (size_t off = 0; off < target; off += CHUNK) {
                MemRange mr{base + off, std::min(CHUNK, target - off)};
                fn(GetCurrentProcess(), 1, &mr, 0);
            }
        }
#else
        size_t target = std::min(size_bytes, dense_end_off);
        madvise(base, target, MADV_WILLNEED);
#endif
    }
};

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 40;
    float repeat_penalty = 1.05f;
    int repeat_last_n = 64;
    uint64_t seed = 42;
};

struct GenerationStats {
    int prompt_tokens = 0;
    int cached_prefix_tokens = 0;
    int completion_tokens = 0;
    int drafted_tokens = 0;
    int accepted_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::string finish_reason = "stop";
};

struct Lfm2Layer {
    bool is_attention = false; // true at layers 2,6,10..38; false -> ShortConv
    bool is_moe = false;       // false at layers 0,1; true at layers 2..39
    int attn_slot = -1;        // 0..9 for attention layers
    int conv_slot = -1;        // 0..29 for ShortConv layers

    AlignedBuffer<float> attn_norm; // [2048]
    AlignedBuffer<float> ffn_norm;  // [2048]

    // Attention weights (if is_attention)
    PackedQ8 attn_q;                // [2048, 2048]
    PackedQ8 attn_k;                // [512, 2048]
    PackedQ8 attn_v;                // [512, 2048]
    PackedQ8 attn_output;           // [2048, 2048]
    AlignedBuffer<float> attn_q_norm; // [64]
    AlignedBuffer<float> attn_k_norm; // [64]

    // ShortConv weights (if !is_attention)
    PackedQ8 sc_in_proj;            // [6144, 2048]
    PackedQ8 sc_out_proj;           // [2048, 2048]
    AlignedBuffer<float> sc_conv_w; // [2048 * 3]

    // Dense FFN weights (if !is_moe)
    PackedQ8 ffn_gate;              // [11776, 2048]
    PackedQ8 ffn_up;                // [11776, 2048]
    PackedQ8 ffn_down;              // [2048, 11776]

    // MoE FFN weights (if is_moe)
    AlignedBuffer<float> ffn_gate_inp; // [64 * 2048]
    AlignedBuffer<float> exp_probs_b;  // [64]
    PackedKMatrix ffn_gate_exps;       // [64 * 1536, 2048]
    PackedKMatrix ffn_up_exps;         // [64 * 1536, 2048]
    PackedKMatrix ffn_down_exps;       // [64 * 2048, 1536]
};

class Lfm2Model {
public:
    static constexpr int MAX_BATCH = 32;
    static constexpr int MAX_SPEC_DRAFT = 4;

    GgufFile gguf;
    BpeTokenizer tokenizer;

    int n_layers = 40;
    int n_embd = 2048;
    int n_ff_dense = 11776;
    int n_ff_exp = 1536;
    int n_experts = 64;
    int n_experts_used = 4;
    int n_heads = 32;
    int n_kv_heads = 8;
    int head_dim = 64;
    int vocab_size = 128000;
    int n_attn_layers = 0;
    int n_conv_layers = 0;
    int max_ctx = 20480;

    float rms_eps = 1e-5f;
    float rope_freq_base = 10000000.0f;
    bool rope_neox = true;

    // Declare mmap arena BEFORE weight tensors so weight views unbind before unmap on destruction
    BasaltMmapArena weight_arena;

    PackedQ8 token_embd;                 // [128000, 2048] (shared input lookup + output LM head)
    AlignedBuffer<float> token_embd_norm; // [2048]
    std::vector<Lfm2Layer> layers;
    std::array<float, 32> rope_inv_freq{};

    // Persistent KV Cache (FP16: [n_attn_layers * max_ctx * 512]) + ShortConv State ([n_conv_layers * 2 * 2048])
    AlignedBuffer<uint16_t> k_cache;
    AlignedBuffer<uint16_t> v_cache;
    AlignedBuffer<float> conv_state; // [n_conv_layers * 2 * 2048]: slot*4096 + 0..2047 = prev2, +2048..4095 = prev1
    int kv_len = 0;

    // Speculative verification per-step ShortConv snapshots: [(MAX_SPEC_DRAFT + 1) * conv_state_floats]
    AlignedBuffer<float> spec_conv_snaps;

    // Prefix cache checkpoints for instant multi-turn reuse
    struct PrefixCheckpoint {
        int pos = 0; // number of tokens processed into KV + conv_state
        std::vector<float> saved_conv;
    };
    std::vector<int32_t> cached_seq;
    std::vector<PrefixCheckpoint> checkpoints;

    // Pre-allocated scratch buffers for zero-allocation forward passes
    AlignedBuffer<float> x_buf;          // [MAX_BATCH * 2048]
    AlignedBuffer<float> h_buf;          // [MAX_BATCH * 2048]
    AlignedBuffer<float> proj_buf;       // [MAX_BATCH * 23552] (big enough for dense gate+up 2*11776 or in_proj 6144)
    AlignedBuffer<float> mid_buf;        // [MAX_BATCH * 11776]
    AlignedBuffer<float> moe_gate_buf;   // [MAX_BATCH * 4 * 1536]
    AlignedBuffer<float> moe_up_buf;     // [MAX_BATCH * 4 * 1536]
    AlignedBuffer<float> moe_down_buf;   // [MAX_BATCH * 4 * 2048]
    AlignedBuffer<float> logits_buf;     // [(MAX_SPEC_DRAFT + 1) * 128000]

    QuantActQ8 act_q8_embd;              // [MAX_BATCH, 2048]
    QuantActQ8 act_q8_dense_ff;          // [MAX_BATCH, 11776]
    QuantActK act_k_embd;                // [MAX_BATCH, 2048]
    QuantActK act_k_moe_mid;             // [MAX_BATCH * 4, 1536]

    void reset_cache() {
        kv_len = 0;
        if (conv_state.size() > 0) {
            std::memset(conv_state.data(), 0, conv_state.size() * sizeof(float));
        }
        cached_seq.clear();
        checkpoints.clear();
    }

    void save_checkpoint(int pos) {
        if (pos <= 0 || conv_state.size() == 0) return;
        for (auto& cp : checkpoints) {
            if (cp.pos == pos) {
                std::memcpy(cp.saved_conv.data(), conv_state.data(), conv_state.size() * sizeof(float));
                return;
            }
        }
        PrefixCheckpoint cp;
        cp.pos = pos;
        cp.saved_conv.resize(conv_state.size());
        std::memcpy(cp.saved_conv.data(), conv_state.data(), conv_state.size() * sizeof(float));
        if (checkpoints.size() >= 24) {
            // Keep checkpoint 0 (system prompt) and drop the oldest turn checkpoint
            checkpoints.erase(checkpoints.begin() + 1);
        }
        checkpoints.push_back(std::move(cp));
    }

    void load(const std::string& model_path, SpinPool& pool, int ctx_len = 20480) {
        auto t0 = std::chrono::high_resolution_clock::now();
        gguf.parse_header(model_path);
        std::string arch = gguf.get_str("general.architecture", "");
        if (arch != "lfm2moe") {
            throw std::runtime_error("Unsupported GGUF architecture for Basalt LFM2 engine: " + arch);
        }
        tokenizer.load_from_gguf(gguf);

        n_layers = (int)gguf.get_int("lfm2moe.block_count", 40);
        n_embd = (int)gguf.get_int("lfm2moe.embedding_length", 2048);
        n_ff_dense = (int)gguf.get_int("lfm2moe.feed_forward_length", 11776);
        n_ff_exp = (int)gguf.get_int("lfm2moe.expert_feed_forward_length", 1536);
        n_experts = (int)gguf.get_int("lfm2moe.expert_count", 64);
        n_experts_used = (int)gguf.get_int("lfm2moe.expert_used_count", 4);
        n_heads = (int)gguf.get_int("lfm2moe.attention.head_count", 32);
        head_dim = n_embd / n_heads;
        rms_eps = (float)gguf.get_float("lfm2moe.attention.layer_norm_rms_epsilon", 1e-5);
        rope_freq_base = (float)gguf.get_float("lfm2moe.rope.freq_base", 10000000.0);
        max_ctx = std::max(512, ctx_len);

        for (int i = 0; i < 32; ++i) {
            rope_inv_freq[i] = 1.0f / std::pow(rope_freq_base, (2.0f * (float)i) / (float)head_dim);
        }

        const auto& emb_ti = gguf.get_tensor("token_embd.weight");
        vocab_size = (int)emb_ti.dims[1];

        auto kv_heads_arr = gguf.kv_arr_int["lfm2moe.attention.head_count_kv"];
        layers.resize(n_layers);
        n_attn_layers = 0;
        n_conv_layers = 0;
        int leading_dense = (int)gguf.get_int("lfm2moe.leading_dense_block_count", 2);

        for (int l = 0; l < n_layers; ++l) {
            int kvh = (l < (int)kv_heads_arr.size()) ? (int)kv_heads_arr[l] : 0;
            layers[l].is_attention = (kvh > 0);
            layers[l].is_moe = (l >= leading_dense);
            if (layers[l].is_attention) {
                n_kv_heads = kvh;
                layers[l].attn_slot = n_attn_layers++;
            } else {
                layers[l].conv_slot = n_conv_layers++;
            }
        }

        std::fprintf(stderr,
            "[basalt] Loading %s (%d layers: %d ShortConv + %d GQA, %d experts top-%d, ctx=%d, threads=%d)...\n",
            model_path.c_str(), n_layers, n_conv_layers, n_attn_layers, n_experts, n_experts_used, max_ctx, pool.n_threads);

        // Register every weight buffer into Dense Segment 1 (always active every token)
        // vs Expert Segment 2 (top-4/64 sparse routed MoE) for 64B-aligned `.basalt` mmap layout!
        struct ArenaSlice {
            size_t offset = 0;
            size_t bytes = 0;
            std::function<void(uint8_t*)> bind_fn;
            std::function<void()> heap_alloc_fn;
        };
        std::vector<ArenaSlice> dense_slices;
        std::vector<ArenaSlice> expert_slices;

        auto reg_buf = [&](bool is_expert, auto& abuf, size_t elem_cnt) {
            using ElemT = std::remove_reference_t<decltype(abuf[0])>;
            size_t bsz = ((elem_cnt * sizeof(ElemT) + 63ULL) & ~63ULL);
            ArenaSlice sl;
            sl.bytes = bsz;
            sl.bind_fn = [&abuf, elem_cnt](uint8_t* p) {
                abuf.bind_external(reinterpret_cast<ElemT*>(p), elem_cnt);
            };
            sl.heap_alloc_fn = [&abuf, elem_cnt]() {
                abuf.resize(elem_cnt);
            };
            if (is_expert) expert_slices.push_back(std::move(sl));
            else dense_slices.push_back(std::move(sl));
        };

        // Map every GGUF tensor name to a streaming loader callback so we read sequentially from disk
        struct LoadTask {
            uint64_t offset;
            const TensorInfo* ti;
            std::function<void(FILE*, std::vector<uint8_t>&)> loader;
        };
        std::vector<LoadTask> tasks;
        tasks.reserve(gguf.tensors.size());

        auto add_f32 = [&](const std::string& name, AlignedBuffer<float>& dst) {
            const auto& ti = gguf.get_tensor(name);
            size_t cnt = 1;
            for (auto d : ti.dims) cnt *= (size_t)d;
            reg_buf(false, dst, cnt);
            tasks.push_back({ti.abs_offset, &ti, [&dst, cnt, &ti](FILE* f, std::vector<uint8_t>& stage) {
                if (ti.type == GGML_TYPE_F32) {
                    if (std::fread(dst.data(), sizeof(float), cnt, f) != cnt)
                        throw std::runtime_error("EOF reading F32 tensor " + ti.name);
                } else if (ti.type == GGML_TYPE_F16) {
                    size_t bytes = cnt * 2;
                    if (stage.size() < bytes) stage.resize(bytes);
                    if (std::fread(stage.data(), 1, bytes, f) != bytes)
                        throw std::runtime_error("EOF reading F16 tensor " + ti.name);
                    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(stage.data());
                    for (size_t i = 0; i < cnt; ++i) dst[i] = fp16_to_fp32(s16[i]);
                } else {
                    throw std::runtime_error("Expected F32/F16 tensor for " + ti.name);
                }
            }});
        };

        auto add_q8 = [&](const std::string& name, PackedQ8& dst) {
            const auto& ti = gguf.get_tensor(name);
            if (ti.type != GGML_TYPE_Q8_0) throw std::runtime_error("Expected Q8_0 tensor for " + name);
            int cols = (int)ti.dims[0];
            int rows = (int)ti.dims[1];
            dst.set_shape(rows, cols);
            reg_buf(false, dst.uqs, (size_t)dst.rows * dst.padded_cols);
            reg_buf(false, dst.d_f16, (size_t)dst.rows * dst.n_chunks512 * 16ULL);
            tasks.push_back({ti.abs_offset, &ti, [&dst, rows, cols, &pool, &ti](FILE* f, std::vector<uint8_t>& stage) {
                size_t raw_row_bytes = (size_t)(cols / 32) * 34ULL;
                int chunk_rows = std::max(64, (int)(stage.size() / raw_row_bytes));
                for (int r0 = 0; r0 < rows; r0 += chunk_rows) {
                    int r1 = std::min(rows, r0 + chunk_rows);
                    size_t to_read = (size_t)(r1 - r0) * raw_row_bytes;
                    if (std::fread(stage.data(), 1, to_read, f) != to_read)
                        throw std::runtime_error("EOF reading Q8_0 tensor " + ti.name);
                    struct RepackQ8Ctx {
                        PackedQ8* dst;
                        const uint8_t* raw;
                        int r0, count;
                        size_t row_bytes;
                    } rctx{&dst, stage.data(), r0, r1 - r0, raw_row_bytes};
                    pool.run([](int tid, int nt, void* vc) {
                        auto* c = static_cast<RepackQ8Ctx*>(vc);
                        int a = (c->count * tid) / nt;
                        int b = (c->count * (tid + 1)) / nt;
                        if (a < b) {
                            c->dst->repack_rows(c->raw + (size_t)a * c->row_bytes, c->r0 + a, c->r0 + b);
                        }
                    }, &rctx);
                }
            }});
        };

        auto add_kmat = [&](const std::string& name, PackedKMatrix& dst) {
            const auto& ti = gguf.get_tensor(name);
            if (ti.type != GGML_TYPE_Q2_K && ti.type != GGML_TYPE_Q4_K)
                throw std::runtime_error("Expected Q2_K or Q4_K tensor for " + name);
            bool is_q4k = (ti.type == GGML_TYPE_Q4_K);
            int cols = (int)ti.dims[0];
            int rows = (int)ti.dims[1] * ((ti.dims.size() >= 3) ? (int)ti.dims[2] : 1);
            dst.set_shape(is_q4k, rows, cols);
            size_t q_per_blk = is_q4k ? 128ULL : 64ULL;
            reg_buf(true, dst.qs, (size_t)dst.rows * dst.n_blocks256 * q_per_blk);
            reg_buf(true, dst.dm, (size_t)dst.rows * dst.n_blocks256);
            reg_buf(true, dst.scales, (size_t)dst.rows * dst.n_blocks256 * 16ULL);
            tasks.push_back({ti.abs_offset, &ti, [&dst, is_q4k, rows, cols, &pool, &ti](FILE* f, std::vector<uint8_t>& stage) {
                size_t raw_row_bytes = (size_t)(cols / 256) * (is_q4k ? 144ULL : 84ULL);
                int chunk_rows = std::max(64, (int)(stage.size() / raw_row_bytes));
                for (int r0 = 0; r0 < rows; r0 += chunk_rows) {
                    int r1 = std::min(rows, r0 + chunk_rows);
                    size_t to_read = (size_t)(r1 - r0) * raw_row_bytes;
                    if (std::fread(stage.data(), 1, to_read, f) != to_read)
                        throw std::runtime_error("EOF reading K-quant tensor " + ti.name);
                    struct RepackKCtx {
                        PackedKMatrix* dst;
                        const uint8_t* raw;
                        int r0, count;
                        size_t row_bytes;
                    } rctx{&dst, stage.data(), r0, r1 - r0, raw_row_bytes};
                    pool.run([](int tid, int nt, void* vc) {
                        auto* c = static_cast<RepackKCtx*>(vc);
                        int a = (c->count * tid) / nt;
                        int b = (c->count * (tid + 1)) / nt;
                        if (a < b) {
                            c->dst->repack_rows(c->raw + (size_t)a * c->row_bytes, c->r0 + a, c->r0 + b);
                        }
                    }, &rctx);
                }
            }});
        };

        add_q8("token_embd.weight", token_embd);
        add_f32("token_embd_norm.weight", token_embd_norm);

        for (int l = 0; l < n_layers; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            auto& ly = layers[l];
            add_f32(p + "attn_norm.weight", ly.attn_norm);
            add_f32(p + "ffn_norm.weight", ly.ffn_norm);
            if (ly.is_attention) {
                add_q8(p + "attn_q.weight", ly.attn_q);
                add_q8(p + "attn_k.weight", ly.attn_k);
                add_q8(p + "attn_v.weight", ly.attn_v);
                add_q8(p + "attn_output.weight", ly.attn_output);
                add_f32(p + "attn_q_norm.weight", ly.attn_q_norm);
                add_f32(p + "attn_k_norm.weight", ly.attn_k_norm);
            } else {
                add_q8(p + "shortconv.in_proj.weight", ly.sc_in_proj);
                add_q8(p + "shortconv.out_proj.weight", ly.sc_out_proj);
                // Load shortconv.conv.weight [3, n_embd] and transpose AoS [n_embd, 3] -> SoA [3, n_embd] for AVX-512!
                const auto& cti = gguf.get_tensor(p + "shortconv.conv.weight");
                size_t ccnt = (size_t)(3 * n_embd);
                reg_buf(false, ly.sc_conv_w, ccnt);
                int emb = n_embd;
                auto* dst_ptr = &ly.sc_conv_w;
                tasks.push_back({cti.abs_offset, &cti, [dst_ptr, ccnt, emb, &cti](FILE* f, std::vector<uint8_t>&) {
                    std::vector<float> tmp(ccnt);
                    if (std::fread(tmp.data(), sizeof(float), ccnt, f) != ccnt)
                        throw std::runtime_error("EOF reading shortconv.conv.weight " + cti.name);
                    for (int ch = 0; ch < emb; ++ch) {
                        (*dst_ptr)[0 * emb + ch] = tmp[ch * 3 + 0];
                        (*dst_ptr)[1 * emb + ch] = tmp[ch * 3 + 1];
                        (*dst_ptr)[2 * emb + ch] = tmp[ch * 3 + 2];
                    }
                }});
            }
            if (!ly.is_moe) {
                add_q8(p + "ffn_gate.weight", ly.ffn_gate);
                add_q8(p + "ffn_up.weight", ly.ffn_up);
                add_q8(p + "ffn_down.weight", ly.ffn_down);
            } else {
                add_f32(p + "ffn_gate_inp.weight", ly.ffn_gate_inp);
                add_f32(p + "exp_probs_b.bias", ly.exp_probs_b);
                add_kmat(p + "ffn_gate_exps.weight", ly.ffn_gate_exps);
                add_kmat(p + "ffn_up_exps.weight", ly.ffn_up_exps);
                add_kmat(p + "ffn_down_exps.weight", ly.ffn_down_exps);
            }
        }

        // Compute deterministic 64B-aligned `.basalt` arena offsets (Dense first, Experts second)
        size_t cur_off = sizeof(BasaltPackHeader); // 64
        for (auto& sl : dense_slices) {
            sl.offset = cur_off;
            cur_off += sl.bytes;
        }
        const size_t dense_end_off = cur_off;
        for (auto& sl : expert_slices) {
            sl.offset = cur_off;
            cur_off += sl.bytes;
        }
        const size_t total_pack_bytes = cur_off;
        const uint64_t arch_hash = ((uint64_t)n_layers << 48) ^ ((uint64_t)n_embd << 32) ^
                                   ((uint64_t)n_experts << 16) ^ (uint64_t)vocab_size;

        auto bind_all_to_arena = [&](uint8_t* base_ptr) {
            for (auto& sl : dense_slices) sl.bind_fn(base_ptr + sl.offset);
            for (auto& sl : expert_slices) sl.bind_fn(base_ptr + sl.offset);
        };

        auto stream_repack_from_gguf = [&]() {
            std::sort(tasks.begin(), tasks.end(), [](const LoadTask& a, const LoadTask& b) {
                return a.offset < b.offset;
            });
            FILE* f = std::fopen(model_path.c_str(), "rb");
            if (!f) throw std::runtime_error("Cannot open GGUF for weight streaming: " + model_path);
            std::vector<uint8_t> stage(32 * 1024 * 1024);
            for (auto& tk : tasks) {
#ifdef _WIN32
                _fseeki64(f, (int64_t)tk.offset, SEEK_SET);
#else
                fseeko(f, (off_t)tk.offset, SEEK_SET);
#endif
                tk.loader(f, stage);
            }
            std::fclose(f);
        };

        const std::string basalt_path = model_path + ".basalt";
        const std::string basalt_tmp = basalt_path + ".tmp";
        bool loaded_from_pack = false;

        // 1. Fast Instant-Load Path: check existing `<model>.gguf.basalt` pre-packed mmap cache!
        if (weight_arena.open_ro(basalt_path) && weight_arena.size_bytes == total_pack_bytes) {
            BasaltPackHeader hdr{};
            std::memcpy(&hdr, weight_arena.base, sizeof(hdr));
            if (std::memcmp(hdr.magic, "BASALT01", 8) == 0 &&
                hdr.gguf_size == gguf.file_size &&
                hdr.dense_end_off == dense_end_off &&
                hdr.total_size == total_pack_bytes &&
                hdr.arch_hash == arch_hash) {
                bind_all_to_arena(weight_arena.base);
                weight_arena.prefetch_smart(dense_end_off);
                loaded_from_pack = true;
            } else {
                weight_arena.close();
            }
        } else {
            weight_arena.close();
        }

        // 2. First-Run `.basalt` Pack Builder (if free disk >= pack_size + 3 GiB)
        if (!loaded_from_pack) {
            uint64_t free_disk = BasaltMmapArena::free_disk_bytes(model_path);
            if (free_disk >= total_pack_bytes + (3ULL << 30) &&
                weight_arena.create_rw(basalt_tmp, total_pack_bytes)) {
                std::fprintf(stderr,
                    "[basalt] Building one-time 64B-aligned AVX-512 VNNI pack (%s, %.2f GiB)...\n",
                    basalt_path.c_str(), (double)total_pack_bytes / (1024.0 * 1024.0 * 1024.0));
                BasaltPackHeader hdr{};
                std::memcpy(hdr.magic, "BASALT01", 8);
                hdr.gguf_size = gguf.file_size;
                hdr.dense_end_off = dense_end_off;
                hdr.total_size = total_pack_bytes;
                hdr.arch_hash = arch_hash;
                std::memcpy(weight_arena.base, &hdr, sizeof(hdr));

                bind_all_to_arena(weight_arena.base);
                stream_repack_from_gguf();
                weight_arena.close(); // Flush & release RW view so OS drops dirty status!

                std::remove(basalt_path.c_str());
                if (std::rename(basalt_tmp.c_str(), basalt_path.c_str()) == 0 &&
                    weight_arena.open_ro(basalt_path)) {
                    bind_all_to_arena(weight_arena.base);
                    weight_arena.prefetch_smart(dense_end_off);
                    loaded_from_pack = true;
                } else {
                    std::remove(basalt_tmp.c_str());
                }
            }
        }

        // 3. Fallback Heap Path (only if disk lacks space for `.basalt` cache)
        if (!loaded_from_pack) {
            for (auto& sl : dense_slices) sl.heap_alloc_fn();
            for (auto& sl : expert_slices) sl.heap_alloc_fn();
            stream_repack_from_gguf();
        }

        // Allocate KV cache, ShortConv states, and scratch buffers
        size_t kv_elems = (size_t)n_attn_layers * (size_t)max_ctx * (size_t)(n_kv_heads * head_dim);
        k_cache.resize(kv_elems);
        v_cache.resize(kv_elems);
        conv_state.resize((size_t)n_conv_layers * 2ULL * (size_t)n_embd);
        spec_conv_snaps.resize((size_t)(MAX_SPEC_DRAFT + 1) * conv_state.size());
        reset_cache();

        x_buf.resize((size_t)MAX_BATCH * n_embd);
        h_buf.resize((size_t)MAX_BATCH * n_embd);
        proj_buf.resize((size_t)MAX_BATCH * (size_t)(2 * n_ff_dense));
        mid_buf.resize((size_t)MAX_BATCH * (size_t)n_ff_dense);
        moe_gate_buf.resize((size_t)MAX_BATCH * (size_t)n_experts_used * (size_t)n_ff_exp);
        moe_up_buf.resize((size_t)MAX_BATCH * (size_t)n_experts_used * (size_t)n_ff_exp);
        moe_down_buf.resize((size_t)MAX_BATCH * (size_t)n_experts_used * (size_t)n_embd);
        logits_buf.resize((size_t)(MAX_SPEC_DRAFT + 1) * (size_t)vocab_size);

        act_q8_embd.init(MAX_BATCH, n_embd);
        act_q8_dense_ff.init(MAX_BATCH, n_ff_dense);
        act_k_embd.init(MAX_BATCH, n_embd);
        act_k_moe_mid.init(MAX_BATCH * n_experts_used, n_ff_exp);

        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        double kv_mib = (2.0 * (double)kv_elems * sizeof(uint16_t)) / (1024.0 * 1024.0);
        std::fprintf(stderr, "[basalt] Model ready in %.2fs (%s | FP16 KV max: %.1f MiB demand-paged)\n",
                     sec, loaded_from_pack ? "zero-copy .basalt mmap" : "heap repacked", kv_mib);
    }

    // -----------------------------------------------------------------------
    // Core 40-Layer Forward Pass for B = 1 .. MAX_BATCH tokens
    // If save_spec_snaps == true (used when B = K + 1 <= MAX_SPEC_DRAFT + 1),
    // saves ShortConv state snapshot after each token b = 0..B-1 and computes
    // all B output logit vectors in logits_buf[0 .. B*vocab_size - 1]!
    // Otherwise computes logits only for the final token B-1 in logits_buf[0..vocab_size-1].
    // -----------------------------------------------------------------------
    void forward_batch(
        const int32_t* tokens,
        int n_tokens,
        int start_pos,
        SpinPool& pool,
        bool save_spec_snaps = false
    ) {
        if (n_tokens <= 0 || n_tokens > MAX_BATCH) {
            throw std::runtime_error("Invalid forward_batch n_tokens");
        }
        if (start_pos + n_tokens > max_ctx) {
            throw std::runtime_error("Context overflow in forward_batch");
        }

        // 0. Dequantize input token embeddings into x_buf [n_tokens, 2048]
        for (int b = 0; b < n_tokens; ++b) {
            int32_t tid = tokens[b];
            if (tid < 0 || tid >= vocab_size) tid = tokenizer. pad_id;
            token_embd.dequantize_row(tid, x_buf.data() + (size_t)b * n_embd);
        }

        // If save_spec_snaps, we maintain per-step ShortConv snapshots [n_tokens][conv_state.size()]
        // Because layers execute 0..39 across the batch, each ShortConv layer `cs` writes its per-token
        // updated [prev2, prev1] directly into spec_conv_snaps[b * conv_total + cs * 4096]!
        const size_t conv_total = conv_state.size();

        for (int l = 0; l < n_layers; ++l) {
            const Lfm2Layer& ly = layers[l];

            // 1. Pre-Attention / Pre-ShortConv RMSNorm + Quantize into act_q8_embd
            for (int b = 0; b < n_tokens; ++b) {
                const float* xb = x_buf.data() + (size_t)b * n_embd;
                float* hb = h_buf.data() + (size_t)b * n_embd;
                rms_norm_f32(hb, xb, ly.attn_norm.data(), n_embd, rms_eps);
                act_q8_embd.quantize_row(b, hb, n_embd);
            }

            if (!ly.is_attention) {
                // --- ShortConv Block ---
                // a) in_proj: [6144, 2048] -> proj_buf [n_tokens, 6144]
                const int in_proj_rows = 3 * n_embd; // 6144
                struct Q8GemmCtx {
                    const PackedQ8* mat;
                    const QuantActQ8* xq;
                    float* out;
                    int n_batch;
                    int stride;
                } in_ctx{&ly.sc_in_proj, &act_q8_embd, proj_buf.data(), n_tokens, in_proj_rows};

                pool.run([](int tid, int nt, void* vc) {
                    auto* c = static_cast<Q8GemmCtx*>(vc);
                    int r0 = ((c->mat->rows * tid) / nt) & ~3;
                    int r1 = (tid + 1 == nt) ? c->mat->rows : (((c->mat->rows * (tid + 1)) / nt) & ~3);
                    if (r0 < r1) c->mat->gemm_range(*c->xq, c->n_batch, c->out, c->stride, r0, r1);
                }, &in_ctx);

                // b) Causal depthwise conv1d (l_cache = 3, SoA AVX-512) sequentially across b = 0..n_tokens-1
                float* cs_ptr = conv_state.data() + (size_t)ly.conv_slot * 2ULL * n_embd;
                float* prev2 = cs_ptr;
                float* prev1 = cs_ptr + n_embd;
                const float* cw0 = ly.sc_conv_w.data();
                const float* cw1 = cw0 + n_embd;
                const float* cw2 = cw0 + 2 * n_embd;

                for (int b = 0; b < n_tokens; ++b) {
                    const float* bcx = proj_buf.data() + (size_t)b * in_proj_rows;
                    const float* B_vec = bcx;
                    const float* C_vec = bcx + n_embd;
                    const float* V_vec = bcx + 2 * n_embd;
                    float* y_out = h_buf.data() + (size_t)b * n_embd;

                    for (int ch = 0; ch < n_embd; ch += 16) {
                        __m512 bx = _mm512_mul_ps(_mm512_loadu_ps(B_vec + ch), _mm512_loadu_ps(V_vec + ch));
                        __m512 p2 = _mm512_load_ps(prev2 + ch);
                        __m512 p1 = _mm512_load_ps(prev1 + ch);
                        __m512 cv = _mm512_fmadd_ps(_mm512_load_ps(cw0 + ch), p2,
                                    _mm512_fmadd_ps(_mm512_load_ps(cw1 + ch), p1,
                                                    _mm512_mul_ps(_mm512_load_ps(cw2 + ch), bx)));
                        _mm512_store_ps(prev2 + ch, p1);
                        _mm512_store_ps(prev1 + ch, bx);
                        _mm512_store_ps(y_out + ch, _mm512_mul_ps(_mm512_loadu_ps(C_vec + ch), cv));
                    }
                    if (save_spec_snaps) {
                        float* snap_dst = spec_conv_snaps.data() + (size_t)b * conv_total + (size_t)ly.conv_slot * 2ULL * n_embd;
                        std::memcpy(snap_dst, cs_ptr, 2ULL * n_embd * sizeof(float));
                    }
                    act_q8_embd.quantize_row(b, y_out, n_embd);
                }

                // c) out_proj: [2048, 2048] -> proj_buf [n_tokens, 2048], then x_buf += proj_buf
                Q8GemmCtx out_ctx{&ly.sc_out_proj, &act_q8_embd, proj_buf.data(), n_tokens, n_embd};
                pool.run([](int tid, int nt, void* vc) {
                    auto* c = static_cast<Q8GemmCtx*>(vc);
                    int r0 = ((c->mat->rows * tid) / nt) & ~3;
                    int r1 = (tid + 1 == nt) ? c->mat->rows : (((c->mat->rows * (tid + 1)) / nt) & ~3);
                    if (r0 < r1) c->mat->gemm_range(*c->xq, c->n_batch, c->out, c->stride, r0, r1);
                }, &out_ctx);

                const int total_f = n_tokens * n_embd;
                for (int i = 0; i < total_f; i += 16) {
                    __m512 vx = _mm512_load_ps(x_buf.data() + i);
                    __m512 vp = _mm512_load_ps(proj_buf.data() + i);
                    _mm512_store_ps(x_buf.data() + i, _mm512_add_ps(vx, vp));
                }
            } else {
                // --- GQA Attention Block ---
                // a) Fused Q (2048) + K (512) + V (512) = 3072 rows in ONE SpinPool barrier!
                const int q_dim = n_heads * head_dim;    // 2048
                const int kv_dim = n_kv_heads * head_dim; // 512
                const int qkv_stride = q_dim + 2 * kv_dim; // 3072

                struct FusedQkvCtx {
                    const Lfm2Layer* ly;
                    const QuantActQ8* xq;
                    float* qkv;
                    int n_batch, q_dim, kv_dim, stride;
                } qkv_ctx{&ly, &act_q8_embd, proj_buf.data(), n_tokens, q_dim, kv_dim, qkv_stride};

                pool.run([](int tid, int nt, void* vc) {
                    auto* c = static_cast<FusedQkvCtx*>(vc);
                    int total = c->stride;
                    int r0 = ((total * tid) / nt) & ~3;
                    int r1 = (tid + 1 == nt) ? total : (((total * (tid + 1)) / nt) & ~3);
                    // Partition [r0, r1) across Q [0..2048), K [2048..2560), V [2560..3072)
                    int qa = std::max(r0, 0), qb = std::min(r1, c->q_dim);
                    if (qa < qb) c->ly->attn_q.gemm_range(*c->xq, c->n_batch, c->qkv, c->stride, qa, qb);

                    int ka = std::max(r0, c->q_dim) - c->q_dim;
                    int kb = std::min(r1, c->q_dim + c->kv_dim) - c->q_dim;
                    if (ka < kb) c->ly->attn_k.gemm_range(*c->xq, c->n_batch, c->qkv + c->q_dim, c->stride, ka, kb);

                    int va = std::max(r0, c->q_dim + c->kv_dim) - (c->q_dim + c->kv_dim);
                    int vb = std::min(r1, c->stride) - (c->q_dim + c->kv_dim);
                    if (va < vb) c->ly->attn_v.gemm_range(*c->xq, c->n_batch, c->qkv + c->q_dim + c->kv_dim, c->stride, va, vb);
                }, &qkv_ctx);

                // b) Per-head QK RMSNorm + RoPE + Store FP16 KV Cache sequentially for b = 0..n_tokens-1
                uint16_t* k_slot_base = k_cache.data() + (size_t)ly.attn_slot * (size_t)max_ctx * kv_dim;
                uint16_t* v_slot_base = v_cache.data() + (size_t)ly.attn_slot * (size_t)max_ctx * kv_dim;

                for (int b = 0; b < n_tokens; ++b) {
                    const int pos = start_pos + b;
                    float* q_ptr = proj_buf.data() + (size_t)b * qkv_stride;
                    float* k_ptr = q_ptr + q_dim;
                    float* v_ptr = k_ptr + kv_dim;

                    float cos_tbl[32], sin_tbl[32];
                    for (int i = 0; i < 32; ++i) {
                        float th = (float)pos * rope_inv_freq[i];
                        cos_tbl[i] = std::cos(th);
                        sin_tbl[i] = std::sin(th);
                    }

                    auto apply_rope_64 = [&](float* vec) {
                        if (rope_neox) {
                            for (int i = 0; i < 32; ++i) {
                                float x0 = vec[i];
                                float x1 = vec[i + 32];
                                vec[i]      = x0 * cos_tbl[i] - x1 * sin_tbl[i];
                                vec[i + 32] = x0 * sin_tbl[i] + x1 * cos_tbl[i];
                            }
                        } else {
                            for (int i = 0; i < 32; ++i) {
                                float x0 = vec[2 * i];
                                float x1 = vec[2 * i + 1];
                                vec[2 * i]     = x0 * cos_tbl[i] - x1 * sin_tbl[i];
                                vec[2 * i + 1] = x0 * sin_tbl[i] + x1 * cos_tbl[i];
                            }
                        }
                    };

                    for (int qh = 0; qh < n_heads; ++qh) {
                        float* qh_p = q_ptr + qh * 64;
                        rms_norm_f32(qh_p, qh_p, ly.attn_q_norm.data(), 64, rms_eps);
                        apply_rope_64(qh_p);
                    }
                    for (int kh = 0; kh < n_kv_heads; ++kh) {
                        float* kh_p = k_ptr + kh * 64;
                        rms_norm_f32(kh_p, kh_p, ly.attn_k_norm.data(), 64, rms_eps);
                        apply_rope_64(kh_p);
                    }

                    // Convert K (512 floats) and V (512 floats) -> FP16 KV cache using AVX-512 F16C!
                    uint16_t* k_dst = k_slot_base + (size_t)pos * kv_dim;
                    uint16_t* v_dst = v_slot_base + (size_t)pos * kv_dim;
                    for (int i = 0; i < kv_dim; i += 16) {
                        _mm256_storeu_si256((__m256i*)(k_dst + i),
                            _mm512_cvtps_ph(_mm512_loadu_ps(k_ptr + i), _MM_FROUND_TO_NEAREST_INT));
                        _mm256_storeu_si256((__m256i*)(v_dst + i),
                            _mm512_cvtps_ph(_mm512_loadu_ps(v_ptr + i), _MM_FROUND_TO_NEAREST_INT));
                    }
                }

                // c) KV-Grouped Online FlashAttention across (b, qh) tasks -> h_buf [n_tokens, 2048]
                struct AttnExecCtx {
                    const float* qkv;
                    const uint16_t* k_base;
                    const uint16_t* v_base;
                    float* attn_out;
                    int n_tokens, start_pos, qkv_stride, n_heads, n_kv_heads, kv_dim;
                } actx{proj_buf.data(), k_slot_base, v_slot_base, h_buf.data(),
                       n_tokens, start_pos, qkv_stride, n_heads, n_kv_heads, kv_dim};

                pool.run([](int tid, int nt, void* vc) {
                    auto* c = static_cast<AttnExecCtx*>(vc);
                    const int total_tasks = c->n_tokens * c->n_heads;
                    const int t0 = (total_tasks * tid) / nt;
                    const int t1 = (total_tasks * (tid + 1)) / nt;
                    const int gqa_ratio = c->n_heads / c->n_kv_heads; // 4
                    const __m512 vscale = _mm512_set1_ps(0.125f);      // 1 / sqrt(64)

                    for (int task = t0; task < t1; ++task) {
                        const int b = task / c->n_heads;
                        const int qh = task % c->n_heads;
                        const int kh = qh / gqa_ratio;
                        const int pos = c->start_pos + b;

                        const float* qp = c->qkv + (size_t)b * c->qkv_stride + qh * 64;
                        __m512 q0 = _mm512_mul_ps(_mm512_loadu_ps(qp + 0),  vscale);
                        __m512 q1 = _mm512_mul_ps(_mm512_loadu_ps(qp + 16), vscale);
                        __m512 q2 = _mm512_mul_ps(_mm512_loadu_ps(qp + 32), vscale);
                        __m512 q3 = _mm512_mul_ps(_mm512_loadu_ps(qp + 48), vscale);

                        __m512 acc0 = _mm512_setzero_ps();
                        __m512 acc1 = _mm512_setzero_ps();
                        __m512 acc2 = _mm512_setzero_ps();
                        __m512 acc3 = _mm512_setzero_ps();
                        float m_i = -1e30f;
                        float l_i = 0.0f;

                        for (int t = 0; t <= pos; ++t) {
                            const uint16_t* kp = c->k_base + (size_t)t * c->kv_dim + kh * 64;
                            __m512 k0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(kp + 0)));
                            __m512 k1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(kp + 16)));
                            __m512 k2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(kp + 32)));
                            __m512 k3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(kp + 48)));
                            __m512 dp = _mm512_fmadd_ps(q0, k0,
                                        _mm512_fmadd_ps(q1, k1,
                                        _mm512_fmadd_ps(q2, k2, _mm512_mul_ps(q3, k3))));
                            float score = _mm512_reduce_add_ps(dp);

                            const uint16_t* vp = c->v_base + (size_t)t * c->kv_dim + kh * 64;
                            __m512 v0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(vp + 0)));
                            __m512 v1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(vp + 16)));
                            __m512 v2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(vp + 32)));
                            __m512 v3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(vp + 48)));

                            if (score > m_i) {
                                float alpha = (m_i <= -1e29f) ? 0.0f : std::exp(m_i - score);
                                __m512 va = _mm512_set1_ps(alpha);
                                acc0 = _mm512_fmadd_ps(acc0, va, v0);
                                acc1 = _mm512_fmadd_ps(acc1, va, v1);
                                acc2 = _mm512_fmadd_ps(acc2, va, v2);
                                acc3 = _mm512_fmadd_ps(acc3, va, v3);
                                l_i = l_i * alpha + 1.0f;
                                m_i = score;
                            } else {
                                float w = std::exp(score - m_i);
                                l_i += w;
                                __m512 vw = _mm512_set1_ps(w);
                                acc0 = _mm512_fmadd_ps(vw, v0, acc0);
                                acc1 = _mm512_fmadd_ps(vw, v1, acc1);
                                acc2 = _mm512_fmadd_ps(vw, v2, acc2);
                                acc3 = _mm512_fmadd_ps(vw, v3, acc3);
                            }
                        }

                        __m512 inv_l = _mm512_set1_ps(1.0f / l_i);
                        float* dst = c->attn_out + (size_t)b * 2048 + qh * 64;
                        _mm512_storeu_ps(dst + 0,  _mm512_mul_ps(acc0, inv_l));
                        _mm512_storeu_ps(dst + 16, _mm512_mul_ps(acc1, inv_l));
                        _mm512_storeu_ps(dst + 32, _mm512_mul_ps(acc2, inv_l));
                        _mm512_storeu_ps(dst + 48, _mm512_mul_ps(acc3, inv_l));
                    }
                }, &actx);

                // d) Quantize attn_out + project attn_output [2048, 2048] + residual x_buf += proj_buf
                for (int b = 0; b < n_tokens; ++b) {
                    act_q8_embd.quantize_row(b, h_buf.data() + (size_t)b * n_embd, n_embd);
                }
                struct Q8GemmCtx {
                    const PackedQ8* mat;
                    const QuantActQ8* xq;
                    float* out;
                    int n_batch;
                    int stride;
                } o_ctx{&ly.attn_output, &act_q8_embd, proj_buf.data(), n_tokens, n_embd};
                pool.run([](int tid, int nt, void* vc) {
                    auto* c = static_cast<Q8GemmCtx*>(vc);
                    int r0 = ((c->mat->rows * tid) / nt) & ~3;
                    int r1 = (tid + 1 == nt) ? c->mat->rows : (((c->mat->rows * (tid + 1)) / nt) & ~3);
                    if (r0 < r1) c->mat->gemm_range(*c->xq, c->n_batch, c->out, c->stride, r0, r1);
                }, &o_ctx);

                const int total_f = n_tokens * n_embd;
                for (int i = 0; i < total_f; i += 16) {
                    _mm512_store_ps(x_buf.data() + i,
                        _mm512_add_ps(_mm512_load_ps(x_buf.data() + i), _mm512_load_ps(proj_buf.data() + i)));
                }
            }

            // 2. Pre-FFN RMSNorm
            for (int b = 0; b < n_tokens; ++b) {
                rms_norm_f32(h_buf.data() + (size_t)b * n_embd,
                             x_buf.data() + (size_t)b * n_embd,
                             ly.ffn_norm.data(), n_embd, rms_eps);
            }

            if (!ly.is_moe) {
                // --- Dense SwiGLU FFN (Blocks 0, 1: 11776 intermediate) ---
                for (int b = 0; b < n_tokens; ++b) {
                    act_q8_embd.quantize_row(b, h_buf.data() + (size_t)b * n_embd, n_embd);
                }
                const int two_ff = 2 * n_ff_dense; // 23552
                struct DenseGateUpCtx {
                    const Lfm2Layer* ly;
                    const QuantActQ8* xq;
                    float* out;
                    int n_batch, ff, stride;
                } gu_ctx{&ly, &act_q8_embd, proj_buf.data(), n_tokens, n_ff_dense, two_ff};

                pool.run([](int tid, int nt, void* vc) {
                    auto* c = static_cast<DenseGateUpCtx*>(vc);
                    int r0 = ((c->stride * tid) / nt) & ~3;
                    int r1 = (tid + 1 == nt) ? c->stride : (((c->stride * (tid + 1)) / nt) & ~3);
                    int ga = std::max(r0, 0), gb = std::min(r1, c->ff);
                    if (ga < gb) c->ly->ffn_gate.gemm_range(*c->xq, c->n_batch, c->out, c->stride, ga, gb);
                    int ua = std::max(r0, c->ff) - c->ff, ub = std::min(r1, c->stride) - c->ff;
                    if (ua < ub) c->ly->ffn_up.gemm_range(*c->xq, c->n_batch, c->out + c->ff, c->stride, ua, ub);
                }, &gu_ctx);

                for (int b = 0; b < n_tokens; ++b) {
                    const float* gp = proj_buf.data() + (size_t)b * two_ff;
                    const float* up = gp + n_ff_dense;
                    float* mp = mid_buf.data() + (size_t)b * n_ff_dense;
                    silu_mul_f32_avx512(mp, gp, up, n_ff_dense);
                    act_q8_dense_ff.quantize_row(b, mp, n_ff_dense);
                }

                struct DenseDownCtx {
                    const PackedQ8* mat;
                    const QuantActQ8* xq;
                    float* out;
                    int n_batch, stride;
                } dn_ctx{&ly.ffn_down, &act_q8_dense_ff, proj_buf.data(), n_tokens, n_embd};

                pool.run([](int tid, int nt, void* vc) {
                    auto* c = static_cast<DenseDownCtx*>(vc);
                    int r0 = ((c->mat->rows * tid) / nt) & ~3;
                    int r1 = (tid + 1 == nt) ? c->mat->rows : (((c->mat->rows * (tid + 1)) / nt) & ~3);
                    if (r0 < r1) c->mat->gemm_range(*c->xq, c->n_batch, c->out, c->stride, r0, r1);
                }, &dn_ctx);

                const int total_f = n_tokens * n_embd;
                for (int i = 0; i < total_f; i += 16) {
                    _mm512_store_ps(x_buf.data() + i,
                        _mm512_add_ps(_mm512_load_ps(x_buf.data() + i), _mm512_load_ps(proj_buf.data() + i)));
                }
            } else {
                // --- Sparse Top-4 / 64 Sigmoid + Bias MoE Block (Blocks 2..39) ---
                // a) Quantize h_buf into act_k_embd + compute router top-4 per token
                int sel_exp[MAX_BATCH][4];
                float sel_w[MAX_BATCH][4];

                // Group active assignments by expert_id [0..63] for multi-token weight coalescing!
                struct ExpAssign {
                    uint8_t count = 0;
                    int b_idx[MAX_BATCH];
                    int slot_idx[MAX_BATCH]; // b * 4 + k
                };
                ExpAssign exp_groups[64];
                int active_experts[64];
                int n_active_experts = 0;

                // a) Parallel Router (64 x 2048 FP32 per token across SpinPool) + Quantize h_buf into act_k_embd
                for (int b = 0; b < n_tokens; ++b) {
                    act_k_embd.quantize_row(b, h_buf.data() + (size_t)b * n_embd);
                }
                alignas(64) float all_probs[MAX_BATCH][64];
                alignas(64) float all_scores[MAX_BATCH][64];
                struct RouterCtx {
                    const float* router_w;
                    const float* bias_b;
                    const float* h_all;
                    float (*probs)[64];
                    float (*scores)[64];
                    int n_tokens, n_experts, n_embd;
                } r_ctx{ly.ffn_gate_inp.data(), ly.exp_probs_b.data(), h_buf.data(),
                        all_probs, all_scores, n_tokens, n_experts, n_embd};

                pool.run([](int tid, int nt, void* vc) {
                    auto* c = static_cast<RouterCtx*>(vc);
                    int total = c->n_tokens * c->n_experts;
                    int i0 = (total * tid) / nt;
                    int i1 = (total * (tid + 1)) / nt;
                    for (int idx = i0; idx < i1; ++idx) {
                        int b = idx / c->n_experts;
                        int e = idx % c->n_experts;
                        const float* hb = c->h_all + (size_t)b * c->n_embd;
                        float logit = dot_f32_avx512(c->router_w + (size_t)e * c->n_embd, hb, c->n_embd);
                        float p = 1.0f / (1.0f + std::exp(-logit));
                        c->probs[b][e] = p;
                        c->scores[b][e] = p + c->bias_b[e];
                    }
                }, &r_ctx);

                for (int b = 0; b < n_tokens; ++b) {
                    const float* probs = all_probs[b];
                    const float* scores = all_scores[b];

                    // Top-4 selection on biased scores
                    int top_e[4] = {0, 1, 2, 3};
                    for (int k = 0; k < 4; ++k) {
                        int best_e = -1;
                        float best_s = -1e30f;
                        for (int e = 0; e < n_experts; ++e) {
                            bool used = false;
                            for (int j = 0; j < k; ++j) if (top_e[j] == e) { used = true; break; }
                            if (!used && scores[e] > best_s) {
                                best_s = scores[e];
                                best_e = e;
                            }
                        }
                        top_e[k] = best_e;
                    }

                    // Gather unbiased sigmoid probs & normalize
                    float wsum = 1e-20f;
                    for (int k = 0; k < 4; ++k) {
                        sel_exp[b][k] = top_e[k];
                        sel_w[b][k] = probs[top_e[k]];
                        wsum += sel_w[b][k];
                    }
                    float inv_w = 1.0f / wsum;
                    for (int k = 0; k < 4; ++k) {
                        sel_w[b][k] *= inv_w;
                        int e = top_e[k];
                        if (exp_groups[e].count == 0) {
                            active_experts[n_active_experts++] = e;
                        }
                        uint8_t c = exp_groups[e].count++;
                        exp_groups[e].b_idx[c] = b;
                        exp_groups[e].slot_idx[c] = b * 4 + k;
                    }
                }

                // b) Fused & Coalesced MoE Gate + Up GEMM across all active experts in ONE barrier!
                // Divide each active expert's (gate 1536 + up 1536 = 3072 rows) into 64-row tiles
                // so all threads stay 100% load-balanced for both B=1 (4 experts * 48 tiles = 192 tiles)
                // and B>1 (up to 64 experts * 48 tiles = 3072 tiles)!
                constexpr int TILE_ROWS = 64;
                const int tiles_per_mat = n_ff_exp / TILE_ROWS; // 1536 / 64 = 24
                const int tiles_per_exp = 2 * tiles_per_mat;    // 48 (0..23 = gate, 24..47 = up)
                const int total_gu_tiles = n_active_experts * tiles_per_exp;

                struct MoeGateUpCtx {
                    const Lfm2Layer* ly;
                    const QuantActK* xk;
                    const int* active_exps;
                    const ExpAssign* groups;
                    float* gate_buf;
                    float* up_buf;
                    int total_tiles, tiles_per_exp, tiles_per_mat, ff_exp;
                } mgu_ctx{&ly, &act_k_embd, active_experts, exp_groups,
                          moe_gate_buf.data(), moe_up_buf.data(),
                          total_gu_tiles, tiles_per_exp, tiles_per_mat, n_ff_exp};

                pool.run([](int tid, int nt, void* vc) {
                    auto* c = static_cast<MoeGateUpCtx*>(vc);
                    int t0 = (c->total_tiles * tid) / nt;
                    int t1 = (c->total_tiles * (tid + 1)) / nt;
                    float* out_ptrs[MAX_BATCH];

                    for (int tile = t0; tile < t1; ++tile) {
                        int ae_idx = tile / c->tiles_per_exp;
                        int sub = tile % c->tiles_per_exp;
                        int e = c->active_exps[ae_idx];
                        const auto& grp = c->groups[e];
                        bool is_up = (sub >= c->tiles_per_mat);
                        int m_tile = is_up ? (sub - c->tiles_per_mat) : sub;
                        int local_r0 = m_tile * TILE_ROWS;
                        int local_r1 = local_r0 + TILE_ROWS;
                        int global_r0 = e * c->ff_exp + local_r0;
                        int global_r1 = e * c->ff_exp + local_r1;

                        float* base_buf = is_up ? c->up_buf : c->gate_buf;
                        for (int i = 0; i < grp.count; ++i) {
                            out_ptrs[i] = base_buf + (size_t)grp.slot_idx[i] * c->ff_exp + local_r0;
                        }
                        const PackedKMatrix& mat = is_up ? c->ly->ffn_up_exps : c->ly->ffn_gate_exps;
                        mat.gemm_coalesced_rows(*c->xk, grp.b_idx, out_ptrs, grp.count, global_r0, global_r1);
                    }
                }, &mgu_ctx);

                // c) Vectorized AVX-512 SiLU(gate) * up + Quantize all (n_tokens * 4) 1536-dim vectors into act_k_moe_mid
                // If n_tokens == 1 && pool.n_threads == 4, fuse SiLU + quantize directly on the 4 threads in parallel!
                const int n_slots = n_tokens * 4;
                if (n_slots >= 4) {
                    struct MoeSiluQuantCtx {
                        float* gate_buf;
                        const float* up_buf;
                        QuantActK* act_mid;
                        int n_slots, ff_exp;
                    } sq_ctx{moe_gate_buf.data(), moe_up_buf.data(), &act_k_moe_mid, n_slots, n_ff_exp};
                    pool.run([](int tid, int nt, void* vc) {
                        auto* c = static_cast<MoeSiluQuantCtx*>(vc);
                        int s0 = (c->n_slots * tid) / nt;
                        int s1 = (c->n_slots * (tid + 1)) / nt;
                        for (int s = s0; s < s1; ++s) {
                            float* gp = c->gate_buf + (size_t)s * c->ff_exp;
                            const float* up = c->up_buf + (size_t)s * c->ff_exp;
                            silu_mul_f32_avx512(gp, gp, up, c->ff_exp);
                            c->act_mid->quantize_row(s, gp);
                        }
                    }, &sq_ctx);
                } else {
                    for (int s = 0; s < n_slots; ++s) {
                        float* gp = moe_gate_buf.data() + (size_t)s * n_ff_exp;
                        const float* up = moe_up_buf.data() + (size_t)s * n_ff_exp;
                        silu_mul_f32_avx512(gp, gp, up, n_ff_exp);
                        act_k_moe_mid.quantize_row(s, gp);
                    }
                }

                // d) Coalesced MoE Down GEMM across all active experts in ONE barrier!
                // Notice here the input row index in act_k_moe_mid for grp.b_idx[i] is grp.slot_idx[i]!
                const int down_tiles_per_exp = n_embd / TILE_ROWS; // 2048 / 64 = 32
                const int total_dn_tiles = n_active_experts * down_tiles_per_exp;

                struct MoeDownCtx {
                    const Lfm2Layer* ly;
                    const QuantActK* xk_mid;
                    const int* active_exps;
                    const ExpAssign* groups;
                    float* down_buf;
                    int total_tiles, tiles_per_exp, embd;
                } mdn_ctx{&ly, &act_k_moe_mid, active_experts, exp_groups,
                          moe_down_buf.data(), total_dn_tiles, down_tiles_per_exp, n_embd};

                pool.run([](int tid, int nt, void* vc) {
                    auto* c = static_cast<MoeDownCtx*>(vc);
                    int t0 = (c->total_tiles * tid) / nt;
                    int t1 = (c->total_tiles * (tid + 1)) / nt;
                    float* out_ptrs[MAX_BATCH];

                    for (int tile = t0; tile < t1; ++tile) {
                        int ae_idx = tile / c->tiles_per_exp;
                        int m_tile = tile % c->tiles_per_exp;
                        int e = c->active_exps[ae_idx];
                        const auto& grp = c->groups[e];
                        int local_r0 = m_tile * TILE_ROWS;
                        int global_r0 = e * c->embd + local_r0;
                        int global_r1 = global_r0 + TILE_ROWS;

                        for (int i = 0; i < grp.count; ++i) {
                            out_ptrs[i] = c->down_buf + (size_t)grp.slot_idx[i] * c->embd + local_r0;
                        }
                        // Pass grp.slot_idx as the batch indices into act_k_moe_mid!
                        c->ly->ffn_down_exps.gemm_coalesced_rows(
                            *c->xk_mid, grp.slot_idx, out_ptrs, grp.count, global_r0, global_r1);
                    }
                }, &mdn_ctx);

                // e) Weighted sum of top-4 expert outputs into x_buf
                for (int b = 0; b < n_tokens; ++b) {
                    float* xb = x_buf.data() + (size_t)b * n_embd;
                    __m512 vw0 = _mm512_set1_ps(sel_w[b][0]);
                    __m512 vw1 = _mm512_set1_ps(sel_w[b][1]);
                    __m512 vw2 = _mm512_set1_ps(sel_w[b][2]);
                    __m512 vw3 = _mm512_set1_ps(sel_w[b][3]);
                    const float* d0 = moe_down_buf.data() + (size_t)(b * 4 + 0) * n_embd;
                    const float* d1 = moe_down_buf.data() + (size_t)(b * 4 + 1) * n_embd;
                    const float* d2 = moe_down_buf.data() + (size_t)(b * 4 + 2) * n_embd;
                    const float* d3 = moe_down_buf.data() + (size_t)(b * 4 + 3) * n_embd;
                    for (int i = 0; i < n_embd; i += 16) {
                        __m512 acc = _mm512_load_ps(xb + i);
                        acc = _mm512_fmadd_ps(vw0, _mm512_load_ps(d0 + i), acc);
                        acc = _mm512_fmadd_ps(vw1, _mm512_load_ps(d1 + i), acc);
                        acc = _mm512_fmadd_ps(vw2, _mm512_load_ps(d2 + i), acc);
                        acc = _mm512_fmadd_ps(vw3, _mm512_load_ps(d3 + i), acc);
                        _mm512_store_ps(xb + i, acc);
                    }
                }
            }
        }

        kv_len = start_pos + n_tokens;

        // 3. Final RMSNorm + Tied Output LM Head (token_embd [128000, 2048])
        if (save_spec_snaps) {
            // Compute logits for ALL n_tokens (<= MAX_SPEC_DRAFT + 1) in ONE batched VNNI pass!
            for (int b = 0; b < n_tokens; ++b) {
                float* hb = h_buf.data() + (size_t)b * n_embd;
                rms_norm_f32(hb, x_buf.data() + (size_t)b * n_embd, token_embd_norm.data(), n_embd, rms_eps);
                act_q8_embd.quantize_row(b, hb, n_embd);
            }
            struct LmHeadCtx {
                const PackedQ8* mat;
                const QuantActQ8* xq;
                float* out;
                int n_batch, vocab;
            } lm_ctx{&token_embd, &act_q8_embd, logits_buf.data(), n_tokens, vocab_size};
            pool.run([](int tid, int nt, void* vc) {
                auto* c = static_cast<LmHeadCtx*>(vc);
                int r0 = ((c->vocab * tid) / nt) & ~3;
                int r1 = (tid + 1 == nt) ? c->vocab : (((c->vocab * (tid + 1)) / nt) & ~3);
                if (r0 < r1) c->mat->gemm_range(*c->xq, c->n_batch, c->out, c->vocab, r0, r1);
            }, &lm_ctx);
        } else {
            // Only compute logits for the last token (n_tokens - 1)
            float* hb = h_buf.data();
            rms_norm_f32(hb, x_buf.data() + (size_t)(n_tokens - 1) * n_embd, token_embd_norm.data(), n_embd, rms_eps);
            act_q8_embd.quantize_row(0, hb, n_embd);
            struct LmHeadCtx {
                const PackedQ8* mat;
                const QuantActQ8* xq;
                float* out;
                int vocab;
            } lm_ctx{&token_embd, &act_q8_embd, logits_buf.data(), vocab_size};
            pool.run([](int tid, int nt, void* vc) {
                auto* c = static_cast<LmHeadCtx*>(vc);
                int r0 = ((c->vocab * tid) / nt) & ~3;
                int r1 = (tid + 1 == nt) ? c->vocab : (((c->vocab * (tid + 1)) / nt) & ~3);
                if (r0 < r1) c->mat->gemv_range(*c->xq, c->out, r0, r1, 0);
            }, &lm_ctx);
        }
    }

    // -----------------------------------------------------------------------
    // High-Precision Lossless Prompt + Output Suffix N-gram Speculative Drafter
    // Only drafts when a >=3-token exact suffix match exists (or a 2-token suffix
    // match confirmed consistently >=2 times in context), ensuring high acceptance
    // on sparse 64-expert MoE without wasting B>1 expert bandwidth on uncertain prose!
    // -----------------------------------------------------------------------
    static int propose_suffix_draft(
        const std::vector<int32_t>& seq,
        int max_draft,
        int32_t* draft_out,
        int32_t eos1,
        int32_t eos2
    ) {
        const int n = (int)seq.size();
        if (n < 7 || max_draft <= 0) return 0;

        int search_limit = std::max(0, n - 4096);
        // 1. High-confidence 5-gram or 6-gram exact suffix match -> propose up to max_draft (4) tokens
        for (int m = 6; m >= 5; --m) {
            if (n <= m + 2) continue;
            const int32_t* needle = seq.data() + (n - m);
            for (int pos = n - m - 1; pos >= search_limit; --pos) {
                if (seq[pos] == needle[0] &&
                    std::memcmp(seq.data() + pos, needle, (size_t)m * sizeof(int32_t)) == 0) {
                    int cnt = 0;
                    for (int j = pos + m; j < n - 1 && cnt < max_draft; ++j) {
                        int32_t cand = seq[j];
                        draft_out[cnt++] = cand;
                        if (cand == eos1 || (eos2 >= 0 && cand == eos2)) break;
                    }
                    if (cnt >= 2) return cnt;
                }
            }
        }

        // 2. Confirmed 3-gram or 4-gram match: require the suffix appeared >= 2 times with the SAME next 2 tokens!
        for (int m = 4; m >= 3; --m) {
            if (n <= m + 3 || max_draft < 2) continue;
            const int32_t* needle = seq.data() + (n - m);
            int first_pos = -1;
            for (int pos = n - m - 1; pos >= search_limit; --pos) {
                if (seq[pos] == needle[0] && pos + m + 1 < n &&
                    std::memcmp(seq.data() + pos, needle, (size_t)m * sizeof(int32_t)) == 0) {
                    if (first_pos < 0) {
                        first_pos = pos;
                    } else if (seq[pos + m] == seq[first_pos + m] && seq[pos + m + 1] == seq[first_pos + m + 1]) {
                        int k_max = std::min(max_draft, (m == 4) ? 4 : 3);
                        int cnt = 0;
                        for (int j = first_pos + m; j < n - 1 && cnt < k_max; ++j) {
                            int32_t cand = seq[j];
                            draft_out[cnt++] = cand;
                            if (cand == eos1 || (eos2 >= 0 && cand == eos2)) break;
                        }
                        if (cnt >= 2) return cnt;
                        break;
                    } else {
                        break; // Ambiguous continuation -> stay in fast B=1!
                    }
                }
            }
        }
        return 0;
    }

    // -----------------------------------------------------------------------
    // Token Sampler (Greedy exact argmax when temp <= 1e-5, or Top-K/Top-P + Repeat Penalty)
    // -----------------------------------------------------------------------
    int32_t sample_logits(
        const float* logits,
        const SamplingParams& sp,
        const std::vector<int32_t>& history,
        std::mt19937_64& rng
    ) const {
        // Fast path: pure greedy without repeat penalty
        if (sp.temperature <= 1e-5f && (sp.repeat_penalty <= 1.0001f || sp.repeat_last_n <= 0)) {
            int32_t best_id = 0;
            float best_val = logits[0];
            for (int i = 1; i < vocab_size; ++i) {
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best_id = i;
                }
            }
            return best_id;
        }

        // Apply repeat penalty on recent window if configured
        std::vector<std::pair<int32_t, float>> penalized;
        int win = std::min((int)history.size(), sp.repeat_last_n);
        auto get_logit = [&](int32_t id) -> float {
            float v = logits[id];
            if (sp.repeat_penalty > 1.0001f && win > 0) {
                for (int j = (int)history.size() - win; j < (int)history.size(); ++j) {
                    if (history[j] == id) {
                        v = (v > 0.0f) ? (v / sp.repeat_penalty) : (v * sp.repeat_penalty);
                        break;
                    }
                }
            }
            return v;
        };

        if (sp.temperature <= 1e-5f) {
            int32_t best_id = 0;
            float best_val = get_logit(0);
            for (int i = 1; i < vocab_size; ++i) {
                float v = logits[i];
                if (v <= best_val && sp.repeat_penalty >= 1.0f && best_val >= 0.0f) continue;
                float pv = get_logit(i);
                if (pv > best_val) {
                    best_val = pv;
                    best_id = i;
                }
            }
            return best_id;
        }

        int k = (sp.top_k > 0 && sp.top_k < vocab_size) ? sp.top_k : 64;
        struct Cand { int32_t id; float val; };
        std::vector<Cand> heap;
        heap.reserve(k + 1);
        auto min_cmp = [](const Cand& a, const Cand& b) { return a.val > b.val; };

        for (int i = 0; i < vocab_size; ++i) {
            float v = logits[i];
            if ((int)heap.size() == k && v <= heap.front().val && sp.repeat_penalty >= 1.0f && heap.front().val >= 0.0f) {
                continue;
            }
            float pv = get_logit(i);
            if ((int)heap.size() < k) {
                heap.push_back({i, pv});
                std::push_heap(heap.begin(), heap.end(), min_cmp);
            } else if (pv > heap.front().val) {
                std::pop_heap(heap.begin(), heap.end(), min_cmp);
                heap.back() = {i, pv};
                std::push_heap(heap.begin(), heap.end(), min_cmp);
            }
        }
        std::sort(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.val > b.val; });

        float inv_t = 1.0f / sp.temperature;
        float max_l = heap[0].val;
        float sum_p = 0.0f;
        for (auto& c : heap) {
            c.val = std::exp((c.val - max_l) * inv_t);
            sum_p += c.val;
        }
        float cum = 0.0f;
        float cutoff = sp.top_p * sum_p;
        size_t keep = heap.size();
        for (size_t i = 0; i < heap.size(); ++i) {
            cum += heap[i].val;
            if (cum >= cutoff) {
                keep = i + 1;
                break;
            }
        }
        heap.resize(keep);
        sum_p = 0.0f;
        for (const auto& c : heap) sum_p += c.val;

        std::uniform_real_distribution<float> dist(0.0f, sum_p);
        float r = dist(rng);
        float acc = 0.0f;
        for (const auto& c : heap) {
            acc += c.val;
            if (r <= acc) return c.id;
        }
        return heap.back().id;
    }

    // -----------------------------------------------------------------------
    // High-Level End-to-End Generation Loop (with Prefix Reuse, Speculative Drafting,
    // Reasoning Budget Enforcement, and Streaming Token Callback)
    // -----------------------------------------------------------------------
    GenerationStats generate(
        const std::vector<int32_t>& prompt_ids,
        int max_new_tokens,
        const SamplingParams& sp,
        bool enable_spec_draft,
        int reasoning_budget, // -1 = unlimited, 0 = disabled, >0 = force </think> after N tokens inside <think>
        bool started_in_think,
        SpinPool& pool,
        const std::function<bool(int32_t tok_id, const std::string& piece)>& on_token
    ) {
        GenerationStats st;
        if (prompt_ids.empty()) return st;

        // Trim prompt from left if prompt + max_new_tokens exceeds max_ctx
        std::vector<int32_t> p_ids = prompt_ids;
        int reserve_gen = std::min(max_new_tokens, max_ctx / 2);
        if ((int)p_ids.size() + reserve_gen > max_ctx) {
            int keep = std::max(64, max_ctx - reserve_gen);
            p_ids.erase(p_ids.begin(), p_ids.end() - keep);
            reset_cache();
        }
        st.prompt_tokens = (int)p_ids.size();

        // 1. Find longest reusable prefix checkpoint (< p_ids.size() so at least 1 token produces logits)
        int lcp = 0;
        int max_lcp = std::min((int)cached_seq.size(), (int)p_ids.size() - 1);
        while (lcp < max_lcp && cached_seq[lcp] == p_ids[lcp]) ++lcp;

        int reuse_pos = 0;
        const PrefixCheckpoint* best_cp = nullptr;
        for (const auto& cp : checkpoints) {
            if (cp.pos <= lcp && cp.pos > reuse_pos) {
                reuse_pos = cp.pos;
                best_cp = &cp;
            }
        }

        if (best_cp) {
            kv_len = reuse_pos;
            std::memcpy(conv_state.data(), best_cp->saved_conv.data(), conv_state.size() * sizeof(float));
            cached_seq.assign(p_ids.begin(), p_ids.begin() + reuse_pos);
            // Drop any checkpoints past reuse_pos
            checkpoints.erase(
                std::remove_if(checkpoints.begin(), checkpoints.end(),
                               [reuse_pos](const PrefixCheckpoint& c) { return c.pos > reuse_pos; }),
                checkpoints.end());
        } else {
            reset_cache();
        }
        st.cached_prefix_tokens = reuse_pos;

        // 2. Prefill remaining prompt tokens [reuse_pos .. p_ids.size() - 1] in MAX_BATCH chunks!
        // Notice: we stop 1 token before the end OR prefill up to p_ids.size() - 1 and let the last prompt
        // token either produce logits directly OR enter the speculative decode loop!
        // Wait: prefilling all the way to p_ids.size() gives us the first generated token immediately at the end of prefill!
        auto tp0 = std::chrono::high_resolution_clock::now();
        int cur = reuse_pos;
        const int p_len = (int)p_ids.size();

        // Collect every <|im_end|> turn boundary so multi-turn chats & mouse agent steps reuse 100% of prior turns!
        std::vector<int> turn_bounds;
        if (tokenizer.im_end_id >= 0) {
            for (int i = reuse_pos; i < p_len - 1; ++i) {
                if (p_ids[i] == tokenizer.im_end_id) {
                    int b = i + 1;
                    // Include trailing newline token after <|im_end|> if present
                    if (b < p_len - 1 && tokenizer.decode_token(p_ids[b]) == "\n") ++b;
                    if (b > reuse_pos && b < p_len - 1) turn_bounds.push_back(b);
                }
            }
        }
        size_t tb_idx = 0;

        while (cur < p_len) {
            int step = std::min(MAX_BATCH, p_len - cur);
            while (tb_idx < turn_bounds.size() && turn_bounds[tb_idx] <= cur) ++tb_idx;
            if (tb_idx < turn_bounds.size() && cur + step > turn_bounds[tb_idx]) {
                step = turn_bounds[tb_idx] - cur;
            }
            // Also save a checkpoint right before the final prompt token (p_len - 1)
            if (p_len - 1 > cur && cur + step > p_len - 1 && step > 1) {
                if (p_len > 16) step = (p_len - 1) - cur;
            }
            forward_batch(p_ids.data() + cur, step, cur, pool, false);
            cached_seq.insert(cached_seq.end(), p_ids.begin() + cur, p_ids.begin() + cur + step);
            cur += step;
            bool is_bound = (tb_idx < turn_bounds.size() && cur == turn_bounds[tb_idx]);
            if (is_bound || cur == p_len - 1) {
                save_checkpoint(cur);
            }
        }
        auto tp1 = std::chrono::high_resolution_clock::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        if (max_new_tokens <= 0) return st;

        // 3. Sample the first completion token from prefill's final logits!
        std::mt19937_64 rng(sp.seed);
        bool in_think = started_in_think;
        int think_tokens = 0;

        int32_t cur_tok = sample_logits(logits_buf.data(), sp, cached_seq, rng);
        auto td0 = std::chrono::high_resolution_clock::now();

        auto emit_and_check = [&](int32_t tok) -> bool {
            if (tokenizer.is_eos(tok)) {
                st.finish_reason = "stop";
                return false;
            }
            cached_seq.push_back(tok);
            st.completion_tokens++;
            if (tok == tokenizer.think_start_id) in_think = true;
            else if (tok == tokenizer.think_end_id) in_think = false;
            else if (in_think) think_tokens++;

            std::string piece = tokenizer.decode_token(tok);
            if (on_token && !on_token(tok, piece)) {
                st.finish_reason = "stop";
                return false;
            }
            if (st.completion_tokens >= max_new_tokens) {
                st.finish_reason = "length";
                return false;
            }
            if (kv_len + MAX_SPEC_DRAFT + 2 >= max_ctx) {
                st.finish_reason = "length";
                return false;
            }
            return true;
        };

        if (!emit_and_check(cur_tok)) {
            st.decode_ms = std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() - td0).count();
            return st;
        }

        // Note: right now `cached_seq.back()` is `cur_tok`, which has NOT yet been fed into `forward_batch`
        // (kv_len == cached_seq.size() - 1).
        int spec_cooldown = 0;
        int consecutive_zero_accept = 0;

        while (st.completion_tokens < max_new_tokens) {
            // Reasoning budget enforcement: if inside <think> and budget exceeded, force </think>!
            if (in_think && reasoning_budget > 0 && think_tokens >= reasoning_budget && tokenizer.think_end_id >= 0) {
                // Evaluate cur_tok first so KV + conv_state include cur_tok
                forward_batch(&cur_tok, 1, kv_len, pool, false);
                cur_tok = tokenizer.think_end_id;
                if (!emit_and_check(cur_tok)) break;
                continue;
            }

            // Propose up to K=4 lossless speculative draft tokens from suffix history
            int32_t batch_toks[MAX_SPEC_DRAFT + 1];
            batch_toks[0] = cur_tok;
            int n_draft = 0;
            if (enable_spec_draft) {
                if (spec_cooldown > 0) {
                    --spec_cooldown;
                } else {
                    int rem = max_new_tokens - st.completion_tokens;
                    if (in_think && reasoning_budget > 0) {
                        rem = std::min(rem, std::max(0, reasoning_budget - think_tokens));
                    }
                    int max_k = std::min(MAX_SPEC_DRAFT, std::max(0, rem - 1));
                    if (max_k >= 2) {
                        n_draft = propose_suffix_draft(
                            cached_seq, max_k, batch_toks + 1, tokenizer.eos_id, tokenizer.im_end_id);
                    }
                }
            }

            if (n_draft == 0) {
                // Pure zero-overhead B=1 fast path
                forward_batch(&cur_tok, 1, kv_len, pool, false);
                cur_tok = sample_logits(logits_buf.data(), sp, cached_seq, rng);
                if (!emit_and_check(cur_tok)) break;
            } else {
                // Batched B = 1 + n_draft verification pass!
                const int base_pos = kv_len;
                st.drafted_tokens += n_draft;
                forward_batch(batch_toks, 1 + n_draft, base_pos, pool, true);

                int accepted = 0;
                int32_t bonus_tok = -1;
                bool stopped = false;

                for (int k = 0; k <= n_draft; ++k) {
                    const float* lk = logits_buf.data() + (size_t)k * vocab_size;
                    int32_t target_tok = sample_logits(lk, sp, cached_seq, rng);

                    if (k < n_draft && target_tok == batch_toks[k + 1]) {
                        // Draft token k+1 ACCEPTED!
                        accepted++;
                        st.accepted_tokens++;
                        if (!emit_and_check(target_tok)) {
                            stopped = true;
                            break;
                        }
                    } else {
                        // First mismatch at k (or k == n_draft: all drafts accepted + 1 bonus token!)
                        bonus_tok = target_tok;
                        break;
                    }
                }

                if (accepted == 0) {
                    if (++consecutive_zero_accept >= 2) {
                        spec_cooldown = 4;
                        consecutive_zero_accept = 0;
                    }
                } else {
                    consecutive_zero_accept = 0;
                }

                // Rollback KV length & ShortConv state to base_pos + accepted + 1!
                // Note: batch_toks[0..accepted] were all valid inputs that stay in KV & ShortConv,
                // while bonus_tok is the newly sampled token (not yet fed into forward_batch).
                int valid_fed = accepted + 1; // 1 .. 1 + n_draft
                if (valid_fed < 1 + n_draft) {
                    kv_len = base_pos + valid_fed;
                    const float* snap = spec_conv_snaps.data() + (size_t)(valid_fed - 1) * conv_state.size();
                    std::memcpy(conv_state.data(), snap, conv_state.size() * sizeof(float));
                }

                if (stopped) break;
                cur_tok = bonus_tok;
                if (!emit_and_check(cur_tok)) break;
            }
        }

        // Save checkpoint at current kv_len so the next chat turn can reuse prompt + assistant answer!
        if (kv_len == (int)cached_seq.size() - 1) {
            // Note: cached_seq has `cur_tok` at the end which hasn't been forwarded yet; checkpoint at kv_len!
            save_checkpoint(kv_len);
        } else if (kv_len == (int)cached_seq.size()) {
            save_checkpoint(kv_len);
        }

        auto td1 = std::chrono::high_resolution_clock::now();
        st.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        return st;
    }
};

} // namespace basalt
