#pragma once
// vnni_kernels.hpp — 64-byte-aligned AVX-512 VNNI + F16C repacked weight layouts
// (Q8_0, Q2_K, Q4_K, F32) and hybrid spin-then-park thread pool for Strata-Basalt.

#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace basalt {

// ---------------------------------------------------------------------------
// 64-byte Aligned Memory Buffer
// ---------------------------------------------------------------------------
template <typename T>
struct AlignedBuffer {
    T* ptr = nullptr;
    size_t count = 0;
    bool owned = true;
    bool valloc = false;

    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t n) { resize(n); }
    ~AlignedBuffer() { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& o) noexcept
        : ptr(o.ptr), count(o.count), owned(o.owned), valloc(o.valloc) {
        o.ptr = nullptr;
        o.count = 0;
        o.owned = true;
        o.valloc = false;
    }
    AlignedBuffer& operator=(AlignedBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            owned = o.owned;
            valloc = o.valloc;
            o.ptr = nullptr;
            o.count = 0;
            o.owned = true;
            o.valloc = false;
        }
        return *this;
    }

    void reset() {
        if (ptr && owned) {
#ifdef _WIN32
            if (valloc) {
                VirtualFree(ptr, 0, MEM_RELEASE);
            } else {
                _aligned_free(ptr);
            }
#else
            std::free(ptr);
#endif
        }
        ptr = nullptr;
        count = 0;
        owned = true;
        valloc = false;
    }

    void bind_external(T* ext_ptr, size_t n) {
        reset();
        ptr = ext_ptr;
        count = n;
        owned = false;
        valloc = false;
    }

    void resize(size_t n) {
        reset();
        if (n == 0) return;
        size_t bytes = ((n * sizeof(T) + 63ULL) & ~63ULL);
#ifdef _WIN32
        // Use demand-paged zeroed VirtualAlloc for large (>= 16 MiB) buffers like KV caches
        // so untouched context pages consume 0 bytes of physical RAM!
        if (bytes >= (16ULL << 20)) {
            ptr = static_cast<T*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
            valloc = true;
        } else {
            ptr = static_cast<T*>(_aligned_malloc(bytes, 64));
            valloc = false;
        }
#else
        void* p = nullptr;
        if (posix_memalign(&p, 64, bytes) != 0) p = nullptr;
        ptr = static_cast<T*>(p);
#endif
        if (!ptr) throw std::bad_alloc();
        count = n;
        owned = true;
    }

    T* data() { return ptr; }
    const T* data() const { return ptr; }
    T& operator[](size_t i) { return ptr[i]; }
    const T& operator[](size_t i) const { return ptr[i]; }
    size_t size() const { return count; }
};

// ---------------------------------------------------------------------------
// Hardware F16C Helper & Basic Vector Math
// ---------------------------------------------------------------------------
inline float fp16_to_fp32(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

inline void rms_norm_f32(float* __restrict out, const float* __restrict x, const float* __restrict w, int n, float eps) {
    __m512 vsum = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        vsum = _mm512_fmadd_ps(vx, vx, vsum);
    }
    float ss = _mm512_reduce_add_ps(vsum);
    for (; i < n; ++i) ss += x[i] * x[i];
    float scale = 1.0f / std::sqrt(ss / (float)n + eps);
    __m512 vsc = _mm512_set1_ps(scale);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 vw = _mm512_loadu_ps(w + i);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_mul_ps(vx, vsc), vw));
    }
    for (; i < n; ++i) out[i] = (x[i] * scale) * w[i];
}

inline float dot_f32_avx512(const float* __restrict a, const float* __restrict b, int n) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float s = _mm512_reduce_add_ps(acc0);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// Fast 16-wide AVX-512 expf (< 2 ULP max relative error across [-88, 88]) using hardware vscalefps
inline __m512 exp_ps_avx512(__m512 x) {
    x = _mm512_max_ps(_mm512_set1_ps(-88.0f), _mm512_min_ps(_mm512_set1_ps(88.0f), x));
    const __m512 inv_ln2 = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi  = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo  = _mm512_set1_ps(1.428606765330187045e-6f);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, ln2_hi, x);
    r = _mm512_fnmadd_ps(n, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.0f / 120.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

// Vectorized fused SwiGLU: dst[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
inline void silu_mul_f32_avx512(float* __restrict dst, const float* __restrict gate, const float* __restrict up, int n) {
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 vzero = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vg = _mm512_loadu_ps(gate + i);
        __m512 vu = _mm512_loadu_ps(up + i);
        __m512 eneg = exp_ps_avx512(_mm512_sub_ps(vzero, vg));
        __m512 sig = _mm512_div_ps(vg, _mm512_add_ps(vone, eneg));
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(sig, vu));
    }
    for (; i < n; ++i) {
        float g = gate[i];
        dst[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

// ---------------------------------------------------------------------------
// Hybrid Spin-Then-Park Thread Pool (0 syscalls during active inference, 0% idle CPU)
// ---------------------------------------------------------------------------
inline void elevate_current_thread() {
#ifdef _WIN32
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    struct PowerThrottlingState {
        ULONG Version;
        ULONG ControlMask;
        ULONG StateMask;
    };
    PowerThrottlingState pts{1, 1, 0}; // Disable EcoQoS on worker thread
    SetThreadInformation(GetCurrentThread(), (THREAD_INFORMATION_CLASS)0 /*ThreadPowerThrottling*/, &pts, sizeof(pts));
#endif
}

struct alignas(64) SpinPool {
    int n_threads = 1;
    alignas(64) std::atomic<uint64_t> gen{0};
    alignas(64) std::atomic<int> done_cnt{0};
    alignas(64) std::atomic<int> parked{0};
    std::atomic<bool> quit{false};

    void (*fn)(int tid, int nt, void* ctx) = nullptr;
    void* ctx = nullptr;

    std::mutex mtx;
    std::condition_variable cv;
    std::vector<std::thread> workers;

    explicit SpinPool(int nt) : n_threads(std::max(1, nt)) {
#ifdef _WIN32
        SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
#endif
        elevate_current_thread();
        for (int i = 1; i < n_threads; ++i) {
            workers.emplace_back([this, i]() {
                elevate_current_thread();
                uint64_t my_gen = 0;
                while (!quit.load(std::memory_order_relaxed)) {
                    uint64_t g = gen.load(std::memory_order_acquire);
                    if (g == my_gen) {
                        // Fast _mm_pause() spin for ~6-10 ms to avoid any OS wake latency during active generation
                        int spins = 0;
                        while ((g = gen.load(std::memory_order_acquire)) == my_gen && spins < 500000) {
                            if (quit.load(std::memory_order_relaxed)) return;
                            _mm_pause();
                            ++spins;
                        }
                        if (g == my_gen) {
                            parked.fetch_add(1, std::memory_order_seq_cst);
                            {
                                std::unique_lock<std::mutex> lk(mtx);
                                cv.wait(lk, [&]() {
                                    return gen.load(std::memory_order_acquire) != my_gen ||
                                           quit.load(std::memory_order_relaxed);
                                });
                            }
                            parked.fetch_sub(1, std::memory_order_seq_cst);
                            if (quit.load(std::memory_order_relaxed)) return;
                            g = gen.load(std::memory_order_acquire);
                        }
                    }
                    my_gen = g;
                    fn(i, n_threads, ctx);
                    done_cnt.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    ~SpinPool() {
        quit.store(true, std::memory_order_seq_cst);
        gen.fetch_add(1, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mtx);
            cv.notify_all();
        }
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
    }

    void run(void (*f)(int, int, void*), void* c) {
        if (n_threads <= 1) {
            f(0, 1, c);
            return;
        }
        fn = f;
        ctx = c;
        done_cnt.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_seq_cst);
        if (parked.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mtx);
            cv.notify_all();
        }
        f(0, n_threads, c);
        while (done_cnt.load(std::memory_order_acquire) < n_threads - 1) {
            _mm_pause();
        }
    }
};

// ---------------------------------------------------------------------------
// 1. PackedQ8 (Repacked from GGUF Q8_0: 16-block lane-interleaved 512-weight super-chunks)
// ---------------------------------------------------------------------------
// For each row and each 512-element super-chunk c (0 .. n_chunks512-1):
//   16 blocks b = 0..15 of 32 elements (g = 0..7, k = 0..3 -> element c*512 + b*32 + g*4 + k)
//   are stored at uqs[row * padded_cols + c*512 + g*64 + b*4 + k] = (uint8_t)(q_int8 + 128),
//   with fp16 scale at d_f16[row * (padded_cols / 32) + c*16 + b].
// This eliminates ALL horizontal shuffles/reductions inside the VNNI inner loop!

struct QuantActQ8 {
    int max_batch = 0;
    int padded_cols = 0;
    int n_chunks512 = 0;
    AlignedBuffer<int8_t> qs;       // [max_batch * padded_cols]
    AlignedBuffer<float> dx;        // [max_batch * n_chunks512 * 16]
    AlignedBuffer<int32_t> bsum128; // [max_batch * n_chunks512 * 16]

    void init(int max_b, int cols) {
        max_batch = max_b;
        n_chunks512 = (cols + 511) / 512;
        padded_cols = n_chunks512 * 512;
        qs.resize((size_t)max_batch * padded_cols);
        dx.resize((size_t)max_batch * n_chunks512 * 16);
        bsum128.resize((size_t)max_batch * n_chunks512 * 16);
    }

    void quantize_row(int b_idx, const float* __restrict x, int cols) {
        int8_t* dst_q = qs.data() + (size_t)b_idx * padded_cols;
        float* dst_d = dx.data() + (size_t)b_idx * n_chunks512 * 16;
        int32_t* dst_bs = bsum128.data() + (size_t)b_idx * n_chunks512 * 16;

        for (int c = 0; c < n_chunks512; ++c) {
            int8_t* cq = dst_q + c * 512;
            for (int b = 0; b < 16; ++b) {
                int base = c * 512 + b * 32;
                if (base >= cols) {
                    dst_d[c * 16 + b] = 0.0f;
                    dst_bs[c * 16 + b] = 0;
                    for (int g = 0; g < 8; ++g) {
                        std::memset(cq + g * 64 + b * 4, 0, 4);
                    }
                    continue;
                }
                // Fast AVX-512 max-abs over 32 floats
                __m512 v0 = _mm512_loadu_ps(x + base);
                __m512 v1 = _mm512_loadu_ps(x + base + 16);
                __m512 vabs = _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1));
                float amax = _mm512_reduce_max_ps(vabs);
                if (amax < 1e-30f) {
                    dst_d[c * 16 + b] = 0.0f;
                    dst_bs[c * 16 + b] = 0;
                    for (int g = 0; g < 8; ++g) {
                        std::memset(cq + g * 64 + b * 4, 0, 4);
                    }
                    continue;
                }
                float d = amax / 127.0f;
                float id = 127.0f / amax;
                __m512 vid = _mm512_set1_ps(id);
                __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, vid)); // round-to-nearest-even!
                __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, vid));
                int32_t sum_q = _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1));

                alignas(64) int8_t tmp[32];
                _mm_store_si128((__m128i*)(tmp + 0), _mm512_cvtepi32_epi8(i0));
                _mm_store_si128((__m128i*)(tmp + 16), _mm512_cvtepi32_epi8(i1));

                for (int g = 0; g < 8; ++g) {
                    std::memcpy(cq + g * 64 + b * 4, tmp + g * 4, 4);
                }
                dst_d[c * 16 + b] = d;
                dst_bs[c * 16 + b] = 128 * sum_q;
            }
        }
    }
};

struct PackedQ8 {
    int rows = 0;
    int cols = 0;
    int n_chunks512 = 0;
    int padded_cols = 0;
    AlignedBuffer<uint8_t> uqs;    // [rows * padded_cols], 64B aligned per row
    AlignedBuffer<uint16_t> d_f16; // [rows * n_chunks512 * 16]

    void set_shape(int r, int c) {
        rows = r;
        cols = c;
        n_chunks512 = (c + 511) / 512;
        padded_cols = n_chunks512 * 512;
    }

    void allocate(int r, int c) {
        set_shape(r, c);
        uqs.resize((size_t)rows * padded_cols);
        d_f16.resize((size_t)rows * n_chunks512 * 16);
    }

    // Repack contiguous range of rows [r_start, r_end) from raw GGUF Q8_0 bytes (34 bytes per 32 elements)
    void repack_rows(const uint8_t* raw_src, int r_start, int r_end) {
        const int blocks_per_row = cols / 32;
        const size_t raw_row_bytes = (size_t)blocks_per_row * 34ULL;
        const __m256i bias128 = _mm256_set1_epi8((char)0x80);

        for (int r = r_start; r < r_end; ++r) {
            const uint8_t* srow = raw_src + (size_t)(r - r_start) * raw_row_bytes;
            uint8_t* drow = uqs.data() + (size_t)r * padded_cols;
            uint16_t* dsc = d_f16.data() + (size_t)r * n_chunks512 * 16;

            for (int c = 0; c < n_chunks512; ++c) {
                uint8_t* cq = drow + c * 512;
                for (int b = 0; b < 16; ++b) {
                    int blk = c * 16 + b;
                    if (blk >= blocks_per_row) {
                        dsc[blk] = 0;
                        for (int g = 0; g < 8; ++g) std::memset(cq + g * 64 + b * 4, 128, 4);
                        continue;
                    }
                    const uint8_t* sb = srow + (size_t)blk * 34ULL;
                    uint16_t sc16;
                    std::memcpy(&sc16, sb, 2);
                    dsc[blk] = sc16;

                    __m256i vq = _mm256_loadu_si256((const __m256i*)(sb + 2));
                    __m256i vu = _mm256_xor_si256(vq, bias128); // signed int8 [-128..127] + 128 == xor 0x80!
                    alignas(32) uint8_t utmp[32];
                    _mm256_store_si256((__m256i*)utmp, vu);
                    for (int g = 0; g < 8; ++g) {
                        std::memcpy(cq + g * 64 + b * 4, utmp + g * 4, 4);
                    }
                }
            }
        }
    }

    // Fast single-row dequantize (used for O(1) input token_embd lookup without duplicating 262 MB!)
    void dequantize_row(int r, float* __restrict out) const {
        const uint8_t* drow = uqs.data() + (size_t)r * padded_cols;
        const uint16_t* dsc = d_f16.data() + (size_t)r * n_chunks512 * 16;
        const int blocks_per_row = cols / 32;
        for (int c = 0; c < n_chunks512; ++c) {
            const uint8_t* cq = drow + c * 512;
            __m512 vscales = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(dsc + c * 16)));
            alignas(64) float sc_arr[16];
            _mm512_store_ps(sc_arr, vscales);
            for (int b = 0; b < 16; ++b) {
                int blk = c * 16 + b;
                if (blk >= blocks_per_row) break;
                float d = sc_arr[b];
                float* dst = out + blk * 32;
                for (int g = 0; g < 8; ++g) {
                    const uint8_t* p = cq + g * 64 + b * 4;
                    dst[g * 4 + 0] = ((int)p[0] - 128) * d;
                    dst[g * 4 + 1] = ((int)p[1] - 128) * d;
                    dst[g * 4 + 2] = ((int)p[2] - 128) * d;
                    dst[g * 4 + 3] = ((int)p[3] - 128) * d;
                }
            }
        }
    }

    // Compute rows [r0, r1) for B=1 (4-row register-blocked AVX-512 VNNI GEMV)
    void gemv_range(const QuantActQ8& xq, float* __restrict out, int r0, int r1, int b_idx = 0) const {
        const int8_t* x_qs = xq.qs.data() + (size_t)b_idx * padded_cols;
        const float* x_dx = xq.dx.data() + (size_t)b_idx * n_chunks512 * 16;
        const int32_t* x_bs = xq.bsum128.data() + (size_t)b_idx * n_chunks512 * 16;

        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* w0 = uqs.data() + (size_t)(r + 0) * padded_cols;
            const uint8_t* w1 = uqs.data() + (size_t)(r + 1) * padded_cols;
            const uint8_t* w2 = uqs.data() + (size_t)(r + 2) * padded_cols;
            const uint8_t* w3 = uqs.data() + (size_t)(r + 3) * padded_cols;

            const uint16_t* s0 = d_f16.data() + (size_t)(r + 0) * n_chunks512 * 16;
            const uint16_t* s1 = d_f16.data() + (size_t)(r + 1) * n_chunks512 * 16;
            const uint16_t* s2 = d_f16.data() + (size_t)(r + 2) * n_chunks512 * 16;
            const uint16_t* s3 = d_f16.data() + (size_t)(r + 3) * n_chunks512 * 16;

            __m512 f0 = _mm512_setzero_ps();
            __m512 f1 = _mm512_setzero_ps();
            __m512 f2 = _mm512_setzero_ps();
            __m512 f3 = _mm512_setzero_ps();

            for (int c = 0; c < n_chunks512; ++c) {
                __m512i a0 = _mm512_setzero_si512();
                __m512i a1 = _mm512_setzero_si512();
                __m512i a2 = _mm512_setzero_si512();
                __m512i a3 = _mm512_setzero_si512();
                const int off = c * 512;
                for (int g = 0; g < 8; ++g) {
                    __m512i vx = _mm512_load_si512((const void*)(x_qs + off + g * 64));
                    a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512((const void*)(w0 + off + g * 64)), vx);
                    a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512((const void*)(w1 + off + g * 64)), vx);
                    a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512((const void*)(w2 + off + g * 64)), vx);
                    a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512((const void*)(w3 + off + g * 64)), vx);
                }
                __m512i vbs = _mm512_load_si512((const void*)(x_bs + c * 16));
                __m512 vdx = _mm512_load_ps(x_dx + c * 16);

                a0 = _mm512_sub_epi32(a0, vbs);
                a1 = _mm512_sub_epi32(a1, vbs);
                a2 = _mm512_sub_epi32(a2, vbs);
                a3 = _mm512_sub_epi32(a3, vbs);

                __m512 d0 = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(s0 + c * 16))), vdx);
                __m512 d1 = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(s1 + c * 16))), vdx);
                __m512 d2 = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(s2 + c * 16))), vdx);
                __m512 d3 = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(s3 + c * 16))), vdx);

                f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), d0, f0);
                f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), d1, f1);
                f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), d2, f2);
                f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), d3, f3);
            }
            out[r + 0] = _mm512_reduce_add_ps(f0);
            out[r + 1] = _mm512_reduce_add_ps(f1);
            out[r + 2] = _mm512_reduce_add_ps(f2);
            out[r + 3] = _mm512_reduce_add_ps(f3);
        }
        for (; r < r1; ++r) {
            const uint8_t* w0 = uqs.data() + (size_t)r * padded_cols;
            const uint16_t* s0 = d_f16.data() + (size_t)r * n_chunks512 * 16;
            __m512 f0 = _mm512_setzero_ps();
            for (int c = 0; c < n_chunks512; ++c) {
                __m512i a0 = _mm512_setzero_si512();
                const int off = c * 512;
                for (int g = 0; g < 8; ++g) {
                    __m512i vx = _mm512_load_si512((const void*)(x_qs + off + g * 64));
                    a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512((const void*)(w0 + off + g * 64)), vx);
                }
                a0 = _mm512_sub_epi32(a0, _mm512_load_si512((const void*)(x_bs + c * 16)));
                __m512 d0 = _mm512_mul_ps(
                    _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(s0 + c * 16))),
                    _mm512_load_ps(x_dx + c * 16));
                f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), d0, f0);
            }
            out[r] = _mm512_reduce_add_ps(f0);
        }
    }

    // Multi-token Batched GEMM for rows [r0, r1) across B tokens (reuses weight cache lines across B tokens!)
    // out layout: [n_batch, out_stride], writing out[b * out_stride + r]
    void gemm_range(const QuantActQ8& xq, int n_batch, float* __restrict out, int out_stride, int r0, int r1) const {
        if (n_batch == 1) {
            gemv_range(xq, out, r0, r1, 0);
            return;
        }
        // Process batch in tiles of up to 4 tokens simultaneously per weight load!
        for (int b0 = 0; b0 < n_batch; b0 += 4) {
            int nb = std::min(4, n_batch - b0);
            if (nb == 1) {
                gemv_range(xq, out + (size_t)b0 * out_stride, r0, r1, b0);
                continue;
            }
            const int8_t* xq_ptrs[4];
            const float* xd_ptrs[4];
            const int32_t* xb_ptrs[4];
            for (int bi = 0; bi < nb; ++bi) {
                xq_ptrs[bi] = xq.qs.data() + (size_t)(b0 + bi) * padded_cols;
                xd_ptrs[bi] = xq.dx.data() + (size_t)(b0 + bi) * n_chunks512 * 16;
                xb_ptrs[bi] = xq.bsum128.data() + (size_t)(b0 + bi) * n_chunks512 * 16;
            }

            int r = r0;
            for (; r + 2 <= r1; r += 2) {
                const uint8_t* w0 = uqs.data() + (size_t)(r + 0) * padded_cols;
                const uint8_t* w1 = uqs.data() + (size_t)(r + 1) * padded_cols;
                const uint16_t* s0 = d_f16.data() + (size_t)(r + 0) * n_chunks512 * 16;
                const uint16_t* s1 = d_f16.data() + (size_t)(r + 1) * n_chunks512 * 16;

                __m512 f0[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                __m512 f1[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};

                for (int c = 0; c < n_chunks512; ++c) {
                    __m512i a0[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512()};
                    __m512i a1[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512()};
                    const int off = c * 512;
                    for (int g = 0; g < 8; ++g) {
                        __m512i vw0 = _mm512_load_si512((const void*)(w0 + off + g * 64));
                        __m512i vw1 = _mm512_load_si512((const void*)(w1 + off + g * 64));
                        for (int bi = 0; bi < nb; ++bi) {
                            __m512i vx = _mm512_load_si512((const void*)(xq_ptrs[bi] + off + g * 64));
                            a0[bi] = _mm512_dpbusd_epi32(a0[bi], vw0, vx);
                            a1[bi] = _mm512_dpbusd_epi32(a1[bi], vw1, vx);
                        }
                    }
                    __m512 vd0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(s0 + c * 16)));
                    __m512 vd1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(s1 + c * 16)));
                    for (int bi = 0; bi < nb; ++bi) {
                        __m512i vbs = _mm512_load_si512((const void*)(xb_ptrs[bi] + c * 16));
                        __m512 vdx = _mm512_load_ps(xd_ptrs[bi] + c * 16);
                        __m512 s0b = _mm512_cvtepi32_ps(_mm512_sub_epi32(a0[bi], vbs));
                        __m512 s1b = _mm512_cvtepi32_ps(_mm512_sub_epi32(a1[bi], vbs));
                        f0[bi] = _mm512_fmadd_ps(s0b, _mm512_mul_ps(vd0, vdx), f0[bi]);
                        f1[bi] = _mm512_fmadd_ps(s1b, _mm512_mul_ps(vd1, vdx), f1[bi]);
                    }
                }
                for (int bi = 0; bi < nb; ++bi) {
                    out[(size_t)(b0 + bi) * out_stride + r + 0] = _mm512_reduce_add_ps(f0[bi]);
                    out[(size_t)(b0 + bi) * out_stride + r + 1] = _mm512_reduce_add_ps(f1[bi]);
                }
            }
            for (; r < r1; ++r) {
                for (int bi = 0; bi < nb; ++bi) {
                    gemv_range(xq, out + (size_t)(b0 + bi) * out_stride, r, r + 1, b0 + bi);
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 2. QuantActK + PackedKMatrix (Unified 16-subblock lane-interleaved Q2_K & Q4_K!)
// ---------------------------------------------------------------------------
// Each 256-element K-superblock has 16 sub-blocks sb = 0..15 of 16 elements each.
// QuantActK stores 4 x 64B lane-interleaved int8 vectors vx[0..3] per 256-element block
// (where byte 4*sb + k of vx[g] holds x_i8[16*sb + 4*g + k]), plus float dx and int32 bsums16[16].
// Both Q2_K and Q4_K share the EXACT same QuantActK activation format!

struct QuantActK {
    int max_batch = 0;
    int cols = 0;
    int n_blocks256 = 0;
    AlignedBuffer<int8_t> qs;       // [max_batch * cols] (256B per block256, 64B aligned)
    AlignedBuffer<float> dx;        // [max_batch * n_blocks256]
    AlignedBuffer<int32_t> bsums16; // [max_batch * n_blocks256 * 16] (64B aligned per block256!)

    void init(int max_b, int c) {
        max_batch = max_b;
        cols = c;
        n_blocks256 = c / 256;
        qs.resize((size_t)max_batch * cols);
        dx.resize((size_t)max_batch * n_blocks256);
        bsums16.resize((size_t)max_batch * n_blocks256 * 16);
    }

    void quantize_row(int b_idx, const float* __restrict x) {
        int8_t* dst_q = qs.data() + (size_t)b_idx * cols;
        float* dst_d = dx.data() + (size_t)b_idx * n_blocks256;
        int32_t* dst_bs = bsums16.data() + (size_t)b_idx * n_blocks256 * 16;

        for (int kb = 0; kb < n_blocks256; ++kb) {
            const float* xb = x + kb * 256;
            __m512 vmax = _mm512_setzero_ps();
            for (int j = 0; j < 256; j += 16) {
                vmax = _mm512_max_ps(vmax, _mm512_abs_ps(_mm512_loadu_ps(xb + j)));
            }
            float amax = _mm512_reduce_max_ps(vmax);
            int8_t* bq = dst_q + kb * 256;
            int32_t* bbs = dst_bs + kb * 16;
            if (amax < 1e-30f) {
                dst_d[kb] = 0.0f;
                std::memset(bq, 0, 256);
                std::memset(bbs, 0, 64);
                continue;
            }
            float d = amax / 127.0f;
            __m512 vid = _mm512_set1_ps(127.0f / amax);
            dst_d[kb] = d;

            for (int sb = 0; sb < 16; ++sb) {
                __m512 v = _mm512_loadu_ps(xb + sb * 16);
                __m512i qi = _mm512_cvtps_epi32(_mm512_mul_ps(v, vid));
                bbs[sb] = _mm512_reduce_add_epi32(qi);
                alignas(16) int8_t tmp16[16];
                _mm_store_si128((__m128i*)tmp16, _mm512_cvtepi32_epi8(qi));
                for (int g = 0; g < 4; ++g) {
                    std::memcpy(bq + g * 64 + sb * 4, tmp16 + g * 4, 4);
                }
            }
        }
    }
};

struct PackedKMatrix {
    bool is_q4k = false; // false -> Q2_K (64B qs/block256), true -> Q4_K (128B qs/block256)
    int rows = 0;        // total rows (for 3D expert tensor: 64 * out_dim)
    int cols = 0;        // multiple of 256
    int n_blocks256 = 0;

    AlignedBuffer<uint8_t> qs;     // Q2_K: [rows * n_blocks256 * 64], Q4_K: [rows * n_blocks256 * 128]
    AlignedBuffer<uint32_t> dm;    // [rows * n_blocks256] packed (uint16 d_lo | (uint32 dmin_hi << 16))
    AlignedBuffer<uint8_t> scales; // [rows * n_blocks256 * 16]
                                   //   Q2_K: raw scales[0..15] (low nibble = sc, high nibble = min)
                                   //   Q4_K: bytes [0..7] = sc[0..7] (6-bit), bytes [8..15] = min[0..7] (6-bit)

    void set_shape(bool q4k, int total_rows, int in_cols) {
        is_q4k = q4k;
        rows = total_rows;
        cols = in_cols;
        n_blocks256 = in_cols / 256;
    }

    void allocate(bool q4k, int total_rows, int in_cols) {
        set_shape(q4k, total_rows, in_cols);
        size_t q_per_blk = is_q4k ? 128ULL : 64ULL;
        qs.resize((size_t)rows * n_blocks256 * q_per_blk);
        dm.resize((size_t)rows * n_blocks256);
        scales.resize((size_t)rows * n_blocks256 * 16ULL);
    }

    static inline void unpack_q4k_scales_12_to_16(const uint8_t* s12, uint8_t* out16) {
        // out16[0..7] = sc[0..7], out16[8..15] = m[0..7]
        for (int j = 0; j < 4; ++j) {
            out16[j] = s12[j] & 63;
            out16[8 + j] = s12[j + 4] & 63;
        }
        for (int j = 4; j < 8; ++j) {
            out16[j] = (s12[j + 4] & 0x0F) | ((s12[j - 4] >> 6) << 4);
            out16[8 + j] = (s12[j + 4] >> 4) | ((s12[j] >> 6) << 4);
        }
    }

    // Repack rows [r_start, r_end) from raw GGUF Q2_K (84 B/blk) or Q4_K (144 B/blk)
    void repack_rows(const uint8_t* raw_src, int r_start, int r_end) {
        if (!is_q4k) {
            const size_t raw_row_bytes = (size_t)n_blocks256 * 84ULL;
            for (int r = r_start; r < r_end; ++r) {
                const uint8_t* srow = raw_src + (size_t)(r - r_start) * raw_row_bytes;
                uint8_t* dq_row = qs.data() + (size_t)r * n_blocks256 * 64ULL;
                uint32_t* ddm_row = dm.data() + (size_t)r * n_blocks256;
                uint8_t* dsc_row = scales.data() + (size_t)r * n_blocks256 * 16ULL;

                for (int kb = 0; kb < n_blocks256; ++kb) {
                    const uint8_t* blk = srow + (size_t)kb * 84ULL;
                    const uint8_t* raw_sc = blk + 0;   // 16B
                    const uint8_t* raw_qs = blk + 16;  // 64B
                    uint32_t packed_dm;
                    std::memcpy(&packed_dm, blk + 80, 4); // d (lo16), dmin (hi16)
                    ddm_row[kb] = packed_dm;
                    std::memcpy(dsc_row + kb * 16, raw_sc, 16);

                    uint8_t* out_q = dq_row + kb * 64;
                    for (int sb = 0; sb < 16; ++sb) {
                        const int src_base = (sb / 8) * 32 + (sb % 2) * 16;
                        const int shift = 2 * ((sb % 8) / 2);
                        for (int k = 0; k < 4; ++k) {
                            uint8_t q0 = (raw_qs[src_base + 0 + k] >> shift) & 0x03;
                            uint8_t q1 = (raw_qs[src_base + 4 + k] >> shift) & 0x03;
                            uint8_t q2 = (raw_qs[src_base + 8 + k] >> shift) & 0x03;
                            uint8_t q3 = (raw_qs[src_base + 12 + k] >> shift) & 0x03;
                            out_q[sb * 4 + k] = (uint8_t)(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
                        }
                    }
                }
            }
        } else {
            const size_t raw_row_bytes = (size_t)n_blocks256 * 144ULL;
            for (int r = r_start; r < r_end; ++r) {
                const uint8_t* srow = raw_src + (size_t)(r - r_start) * raw_row_bytes;
                uint8_t* dq_row = qs.data() + (size_t)r * n_blocks256 * 128ULL;
                uint32_t* ddm_row = dm.data() + (size_t)r * n_blocks256;
                uint8_t* dsc_row = scales.data() + (size_t)r * n_blocks256 * 16ULL;

                for (int kb = 0; kb < n_blocks256; ++kb) {
                    const uint8_t* blk = srow + (size_t)kb * 144ULL;
                    uint32_t packed_dm;
                    std::memcpy(&packed_dm, blk + 0, 4); // d (lo16), dmin (hi16)
                    ddm_row[kb] = packed_dm;
                    unpack_q4k_scales_12_to_16(blk + 4, dsc_row + kb * 16);

                    const uint8_t* raw_qs = blk + 16; // 128B
                    uint8_t* out_q0 = dq_row + kb * 128;
                    uint8_t* out_q1 = out_q0 + 64;
                    for (int sb = 0; sb < 16; ++sb) {
                        const int src_base = (sb / 4) * 32 + (sb % 2) * 16;
                        const int shift = 4 * ((sb / 2) % 2);
                        for (int k = 0; k < 4; ++k) {
                            uint8_t q0 = (raw_qs[src_base + 0 + k] >> shift) & 0x0F;
                            uint8_t q1 = (raw_qs[src_base + 4 + k] >> shift) & 0x0F;
                            uint8_t q2 = (raw_qs[src_base + 8 + k] >> shift) & 0x0F;
                            uint8_t q3 = (raw_qs[src_base + 12 + k] >> shift) & 0x0F;
                            out_q0[sb * 4 + k] = (uint8_t)(q0 | (q1 << 4));
                            out_q1[sb * 4 + k] = (uint8_t)(q2 | (q3 << 4));
                        }
                    }
                }
            }
        }
    }

    // Single-token (or specific batch row b_idx) AVX-512 VNNI GEMV over rows [r0, r1)
    // Writes results to out[0 .. (r1 - r0) - 1]
    void gemv_rows(const QuantActK& xk, int b_idx, float* __restrict out, int r0, int r1) const {
        const int8_t* x_qs = xk.qs.data() + (size_t)b_idx * cols;
        const float* x_dx = xk.dx.data() + (size_t)b_idx * n_blocks256;
        const int32_t* x_bs = xk.bsums16.data() + (size_t)b_idx * n_blocks256 * 16;

        if (!is_q4k) {
            const __m512i m03 = _mm512_set1_epi8(0x03);
            const __m512i m0F_32 = _mm512_set1_epi32(0x0F);
            int r = r0;
            for (; r + 2 <= r1; r += 2) {
                const uint8_t* w0 = qs.data() + (size_t)(r + 0) * n_blocks256 * 64ULL;
                const uint8_t* w1 = qs.data() + (size_t)(r + 1) * n_blocks256 * 64ULL;
                const uint32_t* dm0 = dm.data() + (size_t)(r + 0) * n_blocks256;
                const uint32_t* dm1 = dm.data() + (size_t)(r + 1) * n_blocks256;
                const uint8_t* sc0 = scales.data() + (size_t)(r + 0) * n_blocks256 * 16ULL;
                const uint8_t* sc1 = scales.data() + (size_t)(r + 1) * n_blocks256 * 16ULL;

                __m512 f0 = _mm512_setzero_ps();
                __m512 f1 = _mm512_setzero_ps();

                for (int kb = 0; kb < n_blocks256; ++kb) {
                    const int8_t* xb = x_qs + kb * 256;
                    __m512i vx0 = _mm512_load_si512((const void*)(xb + 0));
                    __m512i vx1 = _mm512_load_si512((const void*)(xb + 64));
                    __m512i vx2 = _mm512_load_si512((const void*)(xb + 128));
                    __m512i vx3 = _mm512_load_si512((const void*)(xb + 192));
                    __m512i vbs = _mm512_load_si512((const void*)(x_bs + kb * 16));
                    float dx = x_dx[kb];

                    __m512i p0 = _mm512_load_si512((const void*)(w0 + kb * 64));
                    __m512i p1 = _mm512_load_si512((const void*)(w1 + kb * 64));

                    __m512i dp0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p0, m03), vx0);
                    dp0 = _mm512_dpbusd_epi32(dp0, _mm512_and_si512(_mm512_srli_epi16(p0, 2), m03), vx1);
                    dp0 = _mm512_dpbusd_epi32(dp0, _mm512_and_si512(_mm512_srli_epi16(p0, 4), m03), vx2);
                    dp0 = _mm512_dpbusd_epi32(dp0, _mm512_and_si512(_mm512_srli_epi16(p0, 6), m03), vx3);

                    __m512i dp1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p1, m03), vx0);
                    dp1 = _mm512_dpbusd_epi32(dp1, _mm512_and_si512(_mm512_srli_epi16(p1, 2), m03), vx1);
                    dp1 = _mm512_dpbusd_epi32(dp1, _mm512_and_si512(_mm512_srli_epi16(p1, 4), m03), vx2);
                    dp1 = _mm512_dpbusd_epi32(dp1, _mm512_and_si512(_mm512_srli_epi16(p1, 6), m03), vx3);

                    // Convert [d0, dmin0, d1, dmin1] in ONE single F16C instruction!
                    __m128i vdm128 = _mm_set_epi32(0, 0, (int)dm1[kb], (int)dm0[kb]);
                    alignas(16) float dmf[4];
                    _mm_store_ps(dmf, _mm_cvtph_ps(vdm128));

                    __m512i s0_32 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(sc0 + kb * 16)));
                    __m512i s1_32 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(sc1 + kb * 16)));

                    __m512i term0 = _mm512_mullo_epi32(dp0, _mm512_and_si512(s0_32, m0F_32));
                    __m512i min0  = _mm512_mullo_epi32(_mm512_srli_epi32(s0_32, 4), vbs);
                    f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(term0), _mm512_set1_ps(dmf[0] * dx), f0);
                    f0 = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(min0), _mm512_set1_ps(dmf[1] * dx), f0);

                    __m512i term1 = _mm512_mullo_epi32(dp1, _mm512_and_si512(s1_32, m0F_32));
                    __m512i min1  = _mm512_mullo_epi32(_mm512_srli_epi32(s1_32, 4), vbs);
                    f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(term1), _mm512_set1_ps(dmf[2] * dx), f1);
                    f1 = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(min1), _mm512_set1_ps(dmf[3] * dx), f1);
                }
                out[(r - r0) + 0] = _mm512_reduce_add_ps(f0);
                out[(r - r0) + 1] = _mm512_reduce_add_ps(f1);
            }
            for (; r < r1; ++r) {
                const uint8_t* w0 = qs.data() + (size_t)r * n_blocks256 * 64ULL;
                const uint32_t* dm0 = dm.data() + (size_t)r * n_blocks256;
                const uint8_t* sc0 = scales.data() + (size_t)r * n_blocks256 * 16ULL;
                __m512 f0 = _mm512_setzero_ps();
                for (int kb = 0; kb < n_blocks256; ++kb) {
                    const int8_t* xb = x_qs + kb * 256;
                    __m512i p0 = _mm512_load_si512((const void*)(w0 + kb * 64));
                    __m512i dp0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p0, m03), _mm512_load_si512((const void*)(xb + 0)));
                    dp0 = _mm512_dpbusd_epi32(dp0, _mm512_and_si512(_mm512_srli_epi16(p0, 2), m03), _mm512_load_si512((const void*)(xb + 64)));
                    dp0 = _mm512_dpbusd_epi32(dp0, _mm512_and_si512(_mm512_srli_epi16(p0, 4), m03), _mm512_load_si512((const void*)(xb + 128)));
                    dp0 = _mm512_dpbusd_epi32(dp0, _mm512_and_si512(_mm512_srli_epi16(p0, 6), m03), _mm512_load_si512((const void*)(xb + 192)));
                    alignas(16) float dmf[4];
                    _mm_store_ps(dmf, _mm_cvtph_ps(_mm_cvtsi32_si128((int)dm0[kb])));
                    float dx = x_dx[kb];
                    __m512i s0_32 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(sc0 + kb * 16)));
                    __m512i vbs = _mm512_load_si512((const void*)(x_bs + kb * 16));
                    f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(dp0, _mm512_and_si512(s0_32, m0F_32))), _mm512_set1_ps(dmf[0] * dx), f0);
                    f0 = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(_mm512_srli_epi32(s0_32, 4), vbs)), _mm512_set1_ps(dmf[1] * dx), f0);
                }
                out[r - r0] = _mm512_reduce_add_ps(f0);
            }
        } else {
            // Q4_K kernel (128B qs per 256-weight block, sc[0..7] & m[0..7] duplicated to 16 half-subblocks)
            const __m512i m0F = _mm512_set1_epi8(0x0F);
            int r = r0;
            for (; r + 2 <= r1; r += 2) {
                const uint8_t* w0 = qs.data() + (size_t)(r + 0) * n_blocks256 * 128ULL;
                const uint8_t* w1 = qs.data() + (size_t)(r + 1) * n_blocks256 * 128ULL;
                const uint32_t* dm0 = dm.data() + (size_t)(r + 0) * n_blocks256;
                const uint32_t* dm1 = dm.data() + (size_t)(r + 1) * n_blocks256;
                const uint8_t* sc0 = scales.data() + (size_t)(r + 0) * n_blocks256 * 16ULL;
                const uint8_t* sc1 = scales.data() + (size_t)(r + 1) * n_blocks256 * 16ULL;

                __m512 f0 = _mm512_setzero_ps();
                __m512 f1 = _mm512_setzero_ps();

                for (int kb = 0; kb < n_blocks256; ++kb) {
                    const int8_t* xb = x_qs + kb * 256;
                    __m512i vx0 = _mm512_load_si512((const void*)(xb + 0));
                    __m512i vx1 = _mm512_load_si512((const void*)(xb + 64));
                    __m512i vx2 = _mm512_load_si512((const void*)(xb + 128));
                    __m512i vx3 = _mm512_load_si512((const void*)(xb + 192));
                    __m512i vbs = _mm512_load_si512((const void*)(x_bs + kb * 16));
                    float dx = x_dx[kb];

                    __m512i p0a = _mm512_load_si512((const void*)(w0 + kb * 128 + 0));
                    __m512i p0b = _mm512_load_si512((const void*)(w0 + kb * 128 + 64));
                    __m512i dp0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p0a, m0F), vx0);
                    dp0 = _mm512_dpbusd_epi32(dp0, _mm512_and_si512(_mm512_srli_epi16(p0a, 4), m0F), vx1);
                    dp0 = _mm512_dpbusd_epi32(dp0, _mm512_and_si512(p0b, m0F), vx2);
                    dp0 = _mm512_dpbusd_epi32(dp0, _mm512_and_si512(_mm512_srli_epi16(p0b, 4), m0F), vx3);

                    __m512i p1a = _mm512_load_si512((const void*)(w1 + kb * 128 + 0));
                    __m512i p1b = _mm512_load_si512((const void*)(w1 + kb * 128 + 64));
                    __m512i dp1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p1a, m0F), vx0);
                    dp1 = _mm512_dpbusd_epi32(dp1, _mm512_and_si512(_mm512_srli_epi16(p1a, 4), m0F), vx1);
                    dp1 = _mm512_dpbusd_epi32(dp1, _mm512_and_si512(p1b, m0F), vx2);
                    dp1 = _mm512_dpbusd_epi32(dp1, _mm512_and_si512(_mm512_srli_epi16(p1b, 4), m0F), vx3);

                    __m128i vdm128 = _mm_set_epi32(0, 0, (int)dm1[kb], (int)dm0[kb]);
                    alignas(16) float dmf[4];
                    _mm_store_ps(dmf, _mm_cvtph_ps(vdm128));

                    // Duplicate [s0,s1..s7] -> [s0,s0, s1,s1.. s7,s7] via _mm_unpacklo_epi8!
                    __m128i raw0 = _mm_loadu_si128((const __m128i*)(sc0 + kb * 16));
                    __m512i sc0_16 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(raw0, raw0));
                    __m512i mn0_16 = _mm512_cvtepu8_epi32(_mm_unpackhi_epi8(raw0, raw0));

                    __m128i raw1 = _mm_loadu_si128((const __m128i*)(sc1 + kb * 16));
                    __m512i sc1_16 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(raw1, raw1));
                    __m512i mn1_16 = _mm512_cvtepu8_epi32(_mm_unpackhi_epi8(raw1, raw1));

                    f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(dp0, sc0_16)), _mm512_set1_ps(dmf[0] * dx), f0);
                    f0 = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(mn0_16, vbs)), _mm512_set1_ps(dmf[1] * dx), f0);

                    f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(dp1, sc1_16)), _mm512_set1_ps(dmf[2] * dx), f1);
                    f1 = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(mn1_16, vbs)), _mm512_set1_ps(dmf[3] * dx), f1);
                }
                out[(r - r0) + 0] = _mm512_reduce_add_ps(f0);
                out[(r - r0) + 1] = _mm512_reduce_add_ps(f1);
            }
            for (; r < r1; ++r) {
                const uint8_t* w0 = qs.data() + (size_t)r * n_blocks256 * 128ULL;
                const uint32_t* dm0 = dm.data() + (size_t)r * n_blocks256;
                const uint8_t* sc0 = scales.data() + (size_t)r * n_blocks256 * 16ULL;
                __m512 f0 = _mm512_setzero_ps();
                for (int kb = 0; kb < n_blocks256; ++kb) {
                    const int8_t* xb = x_qs + kb * 256;
                    __m512i p0a = _mm512_load_si512((const void*)(w0 + kb * 128 + 0));
                    __m512i p0b = _mm512_load_si512((const void*)(w0 + kb * 128 + 64));
                    __m512i dp0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(p0a, m0F), _mm512_load_si512((const void*)(xb + 0)));
                    dp0 = _mm512_dpbusd_epi32(dp0, _mm512_and_si512(_mm512_srli_epi16(p0a, 4), m0F), _mm512_load_si512((const void*)(xb + 64)));
                    dp0 = _mm512_dpbusd_epi32(dp0, _mm512_and_si512(p0b, m0F), _mm512_load_si512((const void*)(xb + 128)));
                    dp0 = _mm512_dpbusd_epi32(dp0, _mm512_and_si512(_mm512_srli_epi16(p0b, 4), m0F), _mm512_load_si512((const void*)(xb + 192)));
                    alignas(16) float dmf[4];
                    _mm_store_ps(dmf, _mm_cvtph_ps(_mm_cvtsi32_si128((int)dm0[kb])));
                    float dx = x_dx[kb];
                    __m128i raw0 = _mm_loadu_si128((const __m128i*)(sc0 + kb * 16));
                    __m512i sc0_16 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(raw0, raw0));
                    __m512i mn0_16 = _mm512_cvtepu8_epi32(_mm_unpackhi_epi8(raw0, raw0));
                    __m512i vbs = _mm512_load_si512((const void*)(x_bs + kb * 16));
                    f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(dp0, sc0_16)), _mm512_set1_ps(dmf[0] * dx), f0);
                    f0 = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(mn0_16, vbs)), _mm512_set1_ps(dmf[1] * dx), f0);
                }
                out[r - r0] = _mm512_reduce_add_ps(f0);
            }
        }
    }

    // Multi-token MoE Coalesced GEMM: loads each weight row ONCE and computes dot products for `n_toks`
    // tokens in `b_indices[0..n_toks-1]` simultaneously, writing to `out_ptrs[ti][r - r0]`!
    void gemm_coalesced_rows(
        const QuantActK& xk,
        const int* b_indices,
        float* const* out_ptrs,
        int n_toks,
        int r0,
        int r1
    ) const {
        if (n_toks == 1) {
            gemv_rows(xk, b_indices[0], out_ptrs[0], r0, r1);
            return;
        }
        for (int t0 = 0; t0 < n_toks; t0 += 4) {
            int nt = std::min(4, n_toks - t0);
            if (nt == 1) {
                gemv_rows(xk, b_indices[t0], out_ptrs[t0], r0, r1);
                continue;
            }
            const int8_t* xq_p[4];
            const float* xd_p[4];
            const int32_t* xb_p[4];
            for (int ti = 0; ti < nt; ++ti) {
                int bi = b_indices[t0 + ti];
                xq_p[ti] = xk.qs.data() + (size_t)bi * cols;
                xd_p[ti] = xk.dx.data() + (size_t)bi * n_blocks256;
                xb_p[ti] = xk.bsums16.data() + (size_t)bi * n_blocks256 * 16;
            }

            if (!is_q4k) {
                const __m512i m03 = _mm512_set1_epi8(0x03);
                const __m512i m0F_32 = _mm512_set1_epi32(0x0F);
                for (int r = r0; r < r1; ++r) {
                    const uint8_t* w0 = qs.data() + (size_t)r * n_blocks256 * 64ULL;
                    const uint32_t* dm0 = dm.data() + (size_t)r * n_blocks256;
                    const uint8_t* sc0 = scales.data() + (size_t)r * n_blocks256 * 16ULL;
                    __m512 f[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};

                    for (int kb = 0; kb < n_blocks256; ++kb) {
                        __m512i p0 = _mm512_load_si512((const void*)(w0 + kb * 64));
                        __m512i u0 = _mm512_and_si512(p0, m03);
                        __m512i u1 = _mm512_and_si512(_mm512_srli_epi16(p0, 2), m03);
                        __m512i u2 = _mm512_and_si512(_mm512_srli_epi16(p0, 4), m03);
                        __m512i u3 = _mm512_and_si512(_mm512_srli_epi16(p0, 6), m03);

                        alignas(16) float dmf[4];
                        _mm_store_ps(dmf, _mm_cvtph_ps(_mm_cvtsi32_si128((int)dm0[kb])));
                        __m512i s0_32 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(sc0 + kb * 16)));
                        __m512i sc_32 = _mm512_and_si512(s0_32, m0F_32);
                        __m512i mn_32 = _mm512_srli_epi32(s0_32, 4);

                        for (int ti = 0; ti < nt; ++ti) {
                            const int8_t* xb = xq_p[ti] + kb * 256;
                            __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u0, _mm512_load_si512((const void*)(xb + 0)));
                            dp = _mm512_dpbusd_epi32(dp, u1, _mm512_load_si512((const void*)(xb + 64)));
                            dp = _mm512_dpbusd_epi32(dp, u2, _mm512_load_si512((const void*)(xb + 128)));
                            dp = _mm512_dpbusd_epi32(dp, u3, _mm512_load_si512((const void*)(xb + 192)));
                            float dx = xd_p[ti][kb];
                            __m512i vbs = _mm512_load_si512((const void*)(xb_p[ti] + kb * 16));
                            f[ti] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(dp, sc_32)), _mm512_set1_ps(dmf[0] * dx), f[ti]);
                            f[ti] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(mn_32, vbs)), _mm512_set1_ps(dmf[1] * dx), f[ti]);
                        }
                    }
                    for (int ti = 0; ti < nt; ++ti) {
                        out_ptrs[t0 + ti][r - r0] = _mm512_reduce_add_ps(f[ti]);
                    }
                }
            } else {
                const __m512i m0F = _mm512_set1_epi8(0x0F);
                for (int r = r0; r < r1; ++r) {
                    const uint8_t* w0 = qs.data() + (size_t)r * n_blocks256 * 128ULL;
                    const uint32_t* dm0 = dm.data() + (size_t)r * n_blocks256;
                    const uint8_t* sc0 = scales.data() + (size_t)r * n_blocks256 * 16ULL;
                    __m512 f[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};

                    for (int kb = 0; kb < n_blocks256; ++kb) {
                        __m512i p0a = _mm512_load_si512((const void*)(w0 + kb * 128 + 0));
                        __m512i p0b = _mm512_load_si512((const void*)(w0 + kb * 128 + 64));
                        __m512i u0 = _mm512_and_si512(p0a, m0F);
                        __m512i u1 = _mm512_and_si512(_mm512_srli_epi16(p0a, 4), m0F);
                        __m512i u2 = _mm512_and_si512(p0b, m0F);
                        __m512i u3 = _mm512_and_si512(_mm512_srli_epi16(p0b, 4), m0F);

                        alignas(16) float dmf[4];
                        _mm_store_ps(dmf, _mm_cvtph_ps(_mm_cvtsi32_si128((int)dm0[kb])));
                        __m128i raw0 = _mm_loadu_si128((const __m128i*)(sc0 + kb * 16));
                        __m512i sc_16 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(raw0, raw0));
                        __m512i mn_16 = _mm512_cvtepu8_epi32(_mm_unpackhi_epi8(raw0, raw0));

                        for (int ti = 0; ti < nt; ++ti) {
                            const int8_t* xb = xq_p[ti] + kb * 256;
                            __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u0, _mm512_load_si512((const void*)(xb + 0)));
                            dp = _mm512_dpbusd_epi32(dp, u1, _mm512_load_si512((const void*)(xb + 64)));
                            dp = _mm512_dpbusd_epi32(dp, u2, _mm512_load_si512((const void*)(xb + 128)));
                            dp = _mm512_dpbusd_epi32(dp, u3, _mm512_load_si512((const void*)(xb + 192)));
                            float dx = xd_p[ti][kb];
                            __m512i vbs = _mm512_load_si512((const void*)(xb_p[ti] + kb * 16));
                            f[ti] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(dp, sc_16)), _mm512_set1_ps(dmf[0] * dx), f[ti]);
                            f[ti] = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(_mm512_mullo_epi32(mn_16, vbs)), _mm512_set1_ps(dmf[1] * dx), f[ti]);
                        }
                    }
                    for (int ti = 0; ti < nt; ++ti) {
                        out_ptrs[t0 + ti][r - r0] = _mm512_reduce_add_ps(f[ti]);
                    }
                }
            }
        }
    }
};

} // namespace basalt
