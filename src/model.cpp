#include "model.h"
#include "iq1s_grid.h"
#include "util.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <map>
#include <mutex>
#include <set>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>

static constexpr size_t CHUNK_BYTES = size_t(2) << 30;   // 2 GiB buffers (maxBufferSize is 4 GiB)

// ---- CPU dequantization (embedding lookup only) -------------------------------------------------
static void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

static float bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; memcpy(&f, &u, 4); return f; }

static void dequant_row(uint32_t type, const uint8_t * src, float * y, int64_t k) {
    switch (type) {
        case T_F32: memcpy(y, src, k * 4); return;
        case T_F16: for (int64_t i = 0; i < k; ++i) y[i] = fp16_to_f32(((const uint16_t *) src)[i]); return;
        case T_BF16: for (int64_t i = 0; i < k; ++i) y[i] = bf16_to_f32(((const uint16_t *) src)[i]); return;
        case T_Q8_0:
            for (int64_t b = 0; b < k / 32; ++b) {
                const uint8_t * blk = src + b * 34;
                float d = fp16_to_f32(*(const uint16_t *) blk);
                for (int i = 0; i < 32; ++i) y[b * 32 + i] = d * (int8_t) blk[2 + i];
            }
            return;
        case T_Q4_K:
            for (int64_t b = 0; b < k / 256; ++b) {
                const uint8_t * blk = src + b * 144;
                float d = fp16_to_f32(*(const uint16_t *) blk), dmin = fp16_to_f32(*(const uint16_t *) (blk + 2));
                const uint8_t * sc = blk + 4, * q = blk + 16;
                float * o = y + b * 256;
                for (int j = 0, is = 0; j < 256; j += 64, is += 2) {
                    uint8_t s0, m0, s1, m1;
                    get_scale_min_k4(is, sc, s0, m0);
                    get_scale_min_k4(is + 1, sc, s1, m1);
                    for (int l = 0; l < 32; ++l) o[j + l] = d * s0 * (q[l] & 0xF) - dmin * m0;
                    for (int l = 0; l < 32; ++l) o[j + 32 + l] = d * s1 * (q[l] >> 4) - dmin * m1;
                    q += 32;
                }
            }
            return;
        case T_Q6_K:
            for (int64_t b = 0; b < k / 256; ++b) {
                const uint8_t * blk = src + b * 210;
                const uint8_t * ql = blk, * qh = blk + 128;
                const int8_t * sc = (const int8_t *) (blk + 192);
                float d = fp16_to_f32(*(const uint16_t *) (blk + 208));
                float * o = y + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        o[l] = d * sc[is] * ((int) ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32);
                        o[l + 32] = d * sc[is + 2] * ((int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                        o[l + 64] = d * sc[is + 4] * ((int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                        o[l + 96] = d * sc[is + 6] * ((int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    }
                    o += 128; ql += 64; qh += 32; sc += 8;
                }
            }
            return;
    }
    die("embedding type %s not supported on CPU", qtype(type).name);
}

// ---- parallel helper ----------------------------------------------------------------------------
template <class F> static void parallel_rows(int64_t n, F && f) {
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    const int nt = (int) std::min<int64_t>(hw, std::max<int64_t>(1, n / 64));
    if (nt == 1) { f(0, n); return; }
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) {
        int64_t a = n * i / nt, b = n * (i + 1) / nt;
        th.emplace_back([&, a, b] { f(a, b); });
    }
    for (auto & t : th) t.join();
}

model::alloc_t model::gpu_alloc_from(std::vector<chunk> & pool, size_t bytes, const char * label, size_t min_chunk) {
    bytes = (bytes + 255) & ~size_t(255);
    if (bytes > CHUNK_BYTES) die("tensor of %zu bytes exceeds chunk size", bytes);
    if (pool.empty() || pool.back().used + bytes > pool.back().buf.size) {
        const size_t csz = std::max(bytes, min_chunk);
        pool.push_back({vk.alloc(csz, label), 0});
    }
    auto & c = pool.back();
    alloc_t a{c.buf.addr + c.used, c.buf.host + c.used};
    c.used += bytes;
    gpu_bytes += bytes;
    return a;
}

model::alloc_t model::gpu_alloc(size_t bytes) { return gpu_alloc_from(chunks, bytes, "weights", size_t(256) << 20); }
model::alloc_t model::moe_alloc(size_t bytes) { return gpu_alloc_from(moe_chunks, bytes, "moe weights", CHUNK_BYTES); }

uint64_t model::upload_f32(const gguf_tensor & t) {
    if (t.type != T_F32) die("%s: expected f32", t.name.c_str());
    auto a = gpu_alloc(t.nbytes);
    memcpy(a.host, t.data, t.nbytes);
    return a.addr;
}

static inline int round_clamp(float v, int hi) {
    if (v <= 0.0f) return 0;
    const int i = (int) (v + 0.5f);
    return i > hi ? hi : i;
}

// Weighted least-squares 4-bit asymmetric quantizer for one 32-element sub-block (matches llama.cpp make_qkx2_quants).
static float make_q4_subblock(const float * x, float & min_out) {
    float xmin = x[0], xmax = x[0], sum_w = 0.0f, sum_x = 0.0f, sum_x2 = 0.0f;
    for (int i = 0; i < 32; ++i) {
        xmin = std::min(xmin, x[i]);
        xmax = std::max(xmax, x[i]);
        sum_x2 += x[i] * x[i];
    }
    if (xmin > 0.0f) xmin = 0.0f;
    if (xmax == xmin) { min_out = 0.0f; return 0.0f; }

    const float av_x = sqrtf(sum_x2 * (1.0f / 32.0f));
    float w[32];
    for (int i = 0; i < 32; ++i) {
        w[i] = av_x + fabsf(x[i]);
        sum_w += w[i];
        sum_x += w[i] * x[i];
    }

    const float inv_range = 1.0f / (xmax - xmin);
    float best_scale = (xmax - xmin) * (1.0f / 15.0f), best_min = xmin, best_mad = 1e30f;
    for (int step = -4; step <= 4; ++step) {
        const float is = (15.0f + 0.2f * step) * inv_range;
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        uint8_t L[32];
        for (int i = 0; i < 32; ++i) {
            const int l = round_clamp(is * (x[i] - xmin), 15);
            L[i] = (uint8_t) l;
            const float wl = w[i] * (float) l;
            sum_l += wl;
            sum_l2 += wl * (float) l;
            sum_xl += wl * x[i];
        }
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D <= 0.0f) continue;
        float sc = (sum_w * sum_xl - sum_x * sum_l) / D;
        float mn = (sum_l2 * sum_x - sum_l * sum_xl) / D;
        if (mn > 0.0f) {
            mn = 0.0f;
            sc = sum_xl / sum_l2;
        }
        if (sc <= 0.0f) continue;
        float mad = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float diff = sc * (float) L[i] + mn - x[i];
            mad += w[i] * diff * diff;
        }
        if (mad < best_mad) {
            best_mad = mad;
            best_scale = sc;
            best_min = mn;
        }
    }
    min_out = -best_min;
    return best_scale;
}

static void quantize_q8_0_to_q4_k_row(const uint8_t * src_q8, uint8_t * dst_q4k, int64_t K) {
    float x[256];
    for (int64_t b = 0; b < K / 256; ++b) {
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t * blk = src_q8 + (b * 8 + sb) * 34;
            const float d8 = fp16_to_f32(*(const uint16_t *) blk);
            for (int i = 0; i < 32; ++i) x[sb * 32 + i] = d8 * (int8_t) blk[2 + i];
        }
        float scales[8], mins[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int sb = 0; sb < 8; ++sb) {
            scales[sb] = make_q4_subblock(x + sb * 32, mins[sb]);
            max_scale = std::max(max_scale, scales[sb]);
            max_min = std::max(max_min, mins[sb]);
        }
        const uint16_t d_h = f32_to_fp16(max_scale * (1.0f / 63.0f));
        const uint16_t dmin_h = f32_to_fp16(max_min * (1.0f / 63.0f));
        const float d = fp16_to_f32(d_h);
        const float dmin = fp16_to_f32(dmin_h);
        const float inv_d = d > 0.0f ? 1.0f / d : 0.0f;
        const float inv_dm = dmin > 0.0f ? 1.0f / dmin : 0.0f;

        uint8_t ls[8], lm[8];
        for (int sb = 0; sb < 8; ++sb) {
            ls[sb] = (uint8_t) round_clamp(scales[sb] * inv_d, 63);
            lm[sb] = (uint8_t) round_clamp(mins[sb] * inv_dm, 63);
        }

        uint8_t * out = dst_q4k + b * 144;
        memcpy(out, &d_h, 2);
        memcpy(out + 2, &dmin_h, 2);
        uint8_t * sc = out + 4;
        for (int j = 0; j < 4; ++j) {
            sc[j] = (uint8_t) (ls[j] | ((ls[j + 4] >> 4) << 6));
            sc[j + 4] = (uint8_t) (lm[j] | ((lm[j + 4] >> 4) << 6));
            sc[j + 8] = (uint8_t) ((ls[j + 4] & 0xF) | ((lm[j + 4] & 0xF) << 4));
        }
        uint8_t * qs = out + 16;
        for (int c = 0; c < 4; ++c) {
            const float sc0 = d * ls[2 * c], mn0 = dmin * lm[2 * c];
            const float sc1 = d * ls[2 * c + 1], mn1 = dmin * lm[2 * c + 1];
            const float is0 = sc0 > 0.0f ? 1.0f / sc0 : 0.0f;
            const float is1 = sc1 > 0.0f ? 1.0f / sc1 : 0.0f;
            const float * x0 = x + c * 64;
            const float * x1 = x0 + 32;
            uint8_t * q = qs + c * 32;
            for (int l = 0; l < 32; ++l) {
                const uint8_t q0 = (uint8_t) round_clamp((x0[l] + mn0) * is0, 15);
                const uint8_t q1 = (uint8_t) round_clamp((x1[l] + mn1) * is1, 15);
                q[l] = (uint8_t) (q0 | (q1 << 4));
            }
        }
    }
}

static size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

// Compute repacked GPU plane sizes for one expert (or dense matrix) of shape [K, M].
static void mat_plane_sizes(uint32_t type, uint32_t K, uint32_t M, uint32_t & blk_row, uint64_t & es_q, uint64_t & es_s,
                            uint64_t & es_h, const char * name) {
    size_t bq = 0, bs = 0, bh = 0;
    if (type == T_BF16 || type == T_F16) {
        if (K % 16) die("%s: K=%u not divisible by 16", name, K);
        blk_row = K / 16;
        bq = 32;
    } else {
        const auto & qi = qtype(type);
        if (K % qi.block_elems) die("%s: K=%u not divisible by %s block", name, K, qi.name);
        blk_row = K / qi.block_elems;
        switch (type) {
            case T_Q4_K: bq = 144; break;
            case T_Q6_K: bq = 212; break;
            case T_Q8_0: bq = 32; bs = 2; break;
            case T_Q5_0: bq = 16; bs = 2; bh = 4; break;
            case T_Q2_0: bq = 16; bs = 2; break;
            case T_IQ1_S: bq = 64; bs = 2; bh = 4; break;
            case T_NVFP4: bq = 36; break;
            default: die("%s: weight type %s not supported", name, qi.name);
        }
    }
    const uint64_t nb = (uint64_t) M * blk_row;
    es_q = nb * bq; es_s = nb * bs; es_h = nb * bh;
}

// Repack rows [r0, r1) of a single expert e from gguf_tensor into destination plane pointers.
static void repack_rows(const gguf_tensor & t, int64_t e, int64_t r0, int64_t r1, int64_t dst_row0, int64_t dst_M,
                        uint32_t blk_row, uint8_t * dst_q, uint8_t * dst_s, uint8_t * dst_h) {
    const uint32_t type = t.type;
    const int64_t rows = t.ne[1];
    const size_t src_row = row_bytes(type, t.ne[0]);
    if (type == T_BF16 || type == T_F16 || type == T_NVFP4 || type == T_Q4_K) {
        // 1:1 native layout: contiguous copy across rows [r0, r1)
        const uint8_t * src = t.data + (e * rows + r0) * src_row;
        uint8_t * dst = dst_q + (e * dst_M + dst_row0 + r0) * src_row;
        memcpy(dst, src, (size_t) (r1 - r0) * src_row);
        return;
    }
    const auto & qi = qtype(type);
    const int64_t nb = blk_row;
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * src = t.data + (e * rows + r) * src_row;
        const int64_t g0 = (e * dst_M + dst_row0 + r) * nb;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t * blk = src + b * qi.block_bytes;
            const int64_t g = g0 + b;
            switch (type) {
                case T_Q6_K: memcpy(dst_q + g * 212, blk, 210); memset(dst_q + g * 212 + 210, 0, 2); break;
                case T_Q8_0: memcpy(dst_s + g * 2, blk, 2); memcpy(dst_q + g * 32, blk + 2, 32); break;
                case T_Q5_0: memcpy(dst_s + g * 2, blk, 2); memcpy(dst_h + g * 4, blk + 2, 4); memcpy(dst_q + g * 16, blk + 6, 16); break;
                case T_Q2_0: {
                    memcpy(dst_s + g * 2, blk, 2);
                    for (int wi = 0; wi < 4; ++wi) {
                        uint32_t src_w, dst_w = 0;
                        memcpy(&src_w, blk + 2 + wi * 4, 4);
                        for (int k = 0; k < 16; ++k) dst_w |= ((src_w >> (2 * k)) & 3u) << (8 * (k % 4) + 2 * (k / 4));
                        memcpy(dst_q + g * 16 + wi * 4, &dst_w, 4);
                    }
                } break;
                case T_IQ1_S: repack_iq1s_block(blk, dst_q + g * 64, dst_s + g * 2, dst_h + g * 4); break;
            }
        }
    }
}

// Read one expert's raw bytes from SSD without polluting the OS page cache.
static const uint8_t * read_expert_ssd(int fd, bool direct_io, uint64_t file_off, size_t nbytes,
                                       uint8_t * aligned_buf, size_t buf_cap) {
    if (direct_io) {
        const uint64_t aoff = file_off & ~uint64_t(4095);
        const size_t lead = (size_t) (file_off - aoff);
        const size_t alen = (lead + nbytes + 4095) & ~size_t(4095);
        if (alen > buf_cap) die("moe stream: O_DIRECT read %zu > scratch %zu", alen, buf_cap);
        size_t got = 0;
        while (got < lead + nbytes) {
            const ssize_t r = pread(fd, aligned_buf + got, alen - got, (off_t) (aoff + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                die("moe stream: O_DIRECT pread failed: %s", strerror(errno));
            }
            if (r == 0) die("moe stream: unexpected EOF at offset %llu", (unsigned long long) (aoff + got));
            got += (size_t) r;
        }
        return aligned_buf + lead;
    }
    if (nbytes > buf_cap) die("moe stream: pread %zu > scratch %zu", nbytes, buf_cap);
    size_t got = 0;
    while (got < nbytes) {
        const ssize_t r = pread(fd, aligned_buf + got, nbytes - got, (off_t) (file_off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            die("moe stream: pread failed: %s", strerror(errno));
        }
        if (r == 0) die("moe stream: unexpected EOF at offset %llu", (unsigned long long) (file_off + got));
        got += (size_t) r;
    }
    const uint64_t aoff = file_off & ~uint64_t(4095);
    const size_t alen = ((size_t) (file_off - aoff) + nbytes + 4095) & ~size_t(4095);
    posix_fadvise(fd, (off_t) aoff, (off_t) alen, POSIX_FADV_DONTNEED);
    return aligned_buf;
}

// Repack one complete expert from raw bytes exp_src into a single contiguous GPU slot (planes dst_q, dst_s, dst_h).
static void repack_one_expert(const gguf_tensor & t, const uint8_t * exp_src, uint32_t blk_row,
                              uint8_t * dst_q, uint8_t * dst_s, uint8_t * dst_h) {
    const uint32_t type = t.type;
    const int64_t rows = t.ne[1];
    const size_t src_row = row_bytes(type, t.ne[0]);
    if (type == T_BF16 || type == T_F16 || type == T_NVFP4 || type == T_Q4_K) {
        memcpy(dst_q, exp_src, (size_t) rows * src_row);
        return;
    }
    const auto & qi = qtype(type);
    const int64_t nb = blk_row;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t * src = exp_src + (size_t) r * src_row;
        const int64_t g0 = r * nb;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t * blk = src + b * qi.block_bytes;
            const int64_t g = g0 + b;
            switch (type) {
                case T_Q6_K: memcpy(dst_q + g * 212, blk, 210); memset(dst_q + g * 212 + 210, 0, 2); break;
                case T_Q8_0: memcpy(dst_s + g * 2, blk, 2); memcpy(dst_q + g * 32, blk + 2, 32); break;
                case T_Q5_0: memcpy(dst_s + g * 2, blk, 2); memcpy(dst_h + g * 4, blk + 2, 4); memcpy(dst_q + g * 16, blk + 6, 16); break;
                case T_Q2_0: {
                    memcpy(dst_s + g * 2, blk, 2);
                    for (int wi = 0; wi < 4; ++wi) {
                        uint32_t src_w, dst_w = 0;
                        memcpy(&src_w, blk + 2 + wi * 4, 4);
                        for (int k = 0; k < 16; ++k) dst_w |= ((src_w >> (2 * k)) & 3u) << (8 * (k % 4) + 2 * (k / 4));
                        memcpy(dst_q + g * 16 + wi * 4, &dst_w, 4);
                    }
                } break;
                case T_IQ1_S: repack_iq1s_block(blk, dst_q + g * 64, dst_s + g * 2, dst_h + g * 4); break;
            }
        }
    }
}

static bool is_raw_copy_type(uint32_t type, bool raw_layout) {
    return type == T_BF16 || type == T_F16 || type == T_NVFP4 || type == T_Q4_K || (type == T_Q8_0 && raw_layout);
}

// Persistent async SSD reader: Linux io_uring + O_DIRECT at deep queue depth (QD=12..32),
// overlapping CPU copy/repack with remaining in-flight NVMe reads as each CQE completes.
// Falls back cleanly to a persistent worker pool if io_uring_setup is unavailable.
struct model::uring_reader {
    static constexpr int MAX_QD = 32;

    struct io_job {
        uint64_t file_off = 0;
        size_t nbytes = 0;
        const gguf_tensor * tensor = nullptr;
        uint32_t blk_row = 0;
        uint8_t * dst_q = nullptr, * dst_s = nullptr, * dst_h = nullptr;
        bool raw_copy = false;
        std::atomic<int> * pending_counter = nullptr;
    };

    int fd = -1;
    bool direct_io = false;
    bool use_uring = false;
    int rfd = -1;
    uint8_t * sq_ptr = nullptr, * cq_ptr = nullptr;
    size_t sq_sz = 0, cq_sz = 0;
    bool single_mmap = false;
    io_uring_sqe * sqes = nullptr;
    size_t sqes_sz = 0;
    std::atomic<uint32_t> * sq_tail = nullptr;
    uint32_t sq_mask = 0;
    uint32_t * sq_arr = nullptr;
    std::atomic<uint32_t> * cq_head = nullptr, * cq_tail = nullptr;
    uint32_t cq_mask = 0;
    io_uring_cqe * cqes = nullptr;

    size_t buf_bytes = 0;
    std::vector<uint8_t *> bufs;   // 4096-aligned staging buffers

    // Persistent io_uring async state (single-threaded owner: inference thread)
    struct inflight {
        io_job job;
        int buf_idx = -1;
        uint64_t aoff = 0;
        size_t lead = 0, alen = 0, done = 0;
        uint8_t * dst = nullptr;
    };
    inflight inf[MAX_QD];
    int free_inf[MAX_QD]{};
    int n_free_inf = 0;
    int free_buf[MAX_QD]{};
    int n_free_buf = 0;
    int io_inflight = 0;
    int pending_sub = 0;
    uint32_t sq_tail_local = 0;
    std::deque<io_job> demand_q;     // high priority: always submitted ahead of prefetch_q
    std::deque<io_job> prefetch_q;   // low priority: speculative look-ahead reads

    // Persistent async copy/repack workers (keep main thread feeding io_uring & saturate WC mem_type=0 bandwidth)
    struct copy_task {
        io_job job;
        const uint8_t * raw = nullptr;
        int buf_idx = -1;
    };
    std::vector<std::thread> copy_workers;
    std::mutex copy_mu;
    std::condition_variable copy_cv, copy_done_cv;
    bool copy_stop = false;
    copy_task copy_ring[64];
    int copy_head = 0, copy_tail = 0, copy_pending = 0;
    int freed_bufs[MAX_QD]{};
    int n_freed_bufs = 0;

    // Persistent worker-pool fallback (only spawned if io_uring_setup fails)
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    bool stop_pool = false;
    const io_job * cur_jobs = nullptr;
    int cur_n = 0;
    std::atomic<int> cur_next{0};
    int cur_pending = 0;
    uint64_t cur_gen = 0;
    double pool_io[16]{}, pool_rep[16]{};

    void copy_worker_loop() {
        while (true) {
            copy_task t;
            {
                std::unique_lock<std::mutex> lk(copy_mu);
                copy_cv.wait(lk, [&] { return copy_stop || copy_head != copy_tail; });
                if (copy_stop) return;
                t = copy_ring[copy_head & 63];
                ++copy_head;
            }
            const auto & j = t.job;
            if (j.raw_copy) memcpy(j.dst_q, t.raw, j.nbytes);
            else repack_one_expert(*j.tensor, t.raw, j.blk_row, j.dst_q, j.dst_s, j.dst_h);
            if (j.pending_counter) j.pending_counter->fetch_sub(1, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(copy_mu);
                if (t.buf_idx >= 0) freed_bufs[n_freed_bufs++] = t.buf_idx;
                --copy_pending;
                copy_done_cv.notify_all();
            }
        }
    }

    bool init(int fd_, bool direct_, size_t max_exp_bytes) {
        fd = fd_;
        direct_io = direct_;
        buf_bytes = (max_exp_bytes + 8192 + 4095) & ~size_t(4095);
        // Keep staging pool <= 128 MiB while maintaining deep QD=12..32
        const int n_bufs = std::clamp<int>((int) ((size_t(128) << 20) / std::max<size_t>(buf_bytes, 4096)), 12, MAX_QD);
        bufs.resize(n_bufs, nullptr);
        for (int i = 0; i < n_bufs; ++i) {
            void * p = nullptr;
            if (posix_memalign(&p, 4096, buf_bytes) != 0 || !p) die("moe stream: aligned staging alloc failed");
            memset(p, 0, buf_bytes);   // pre-fault staging pages once
            bufs[i] = (uint8_t *) p;
        }
        n_free_inf = MAX_QD;
        for (int i = 0; i < MAX_QD; ++i) free_inf[i] = MAX_QD - 1 - i;
        n_free_buf = n_bufs;
        for (int i = 0; i < n_bufs; ++i) free_buf[i] = n_bufs - 1 - i;

        io_uring_params p{};
        rfd = (int) syscall(__NR_io_uring_setup, 128, &p);
        if (rfd >= 0) {
            single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
            sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
            cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
            if (single_mmap) sq_sz = cq_sz = std::max(sq_sz, cq_sz);
            sq_ptr = (uint8_t *) mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
            cq_ptr = single_mmap ? sq_ptr
                                 : (uint8_t *) mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
            sqes_sz = p.sq_entries * sizeof(io_uring_sqe);
            sqes = (io_uring_sqe *) mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
            if (sq_ptr != MAP_FAILED && cq_ptr != MAP_FAILED && sqes != MAP_FAILED) {
                sq_tail = (std::atomic<uint32_t> *) (sq_ptr + p.sq_off.tail);
                sq_mask = *(uint32_t *) (sq_ptr + p.sq_off.ring_mask);
                sq_arr = (uint32_t *) (sq_ptr + p.sq_off.array);
                cq_head = (std::atomic<uint32_t> *) (cq_ptr + p.cq_off.head);
                cq_tail = (std::atomic<uint32_t> *) (cq_ptr + p.cq_off.tail);
                cq_mask = *(uint32_t *) (cq_ptr + p.cq_off.ring_mask);
                cqes = (io_uring_cqe *) (cq_ptr + p.cq_off.cqes);
                sq_tail_local = sq_tail->load(std::memory_order_relaxed);
                use_uring = true;
                const int ncw = std::clamp<int>((int) std::thread::hardware_concurrency() / 2, 2, 4);
                for (int i = 0; i < ncw; ++i) copy_workers.emplace_back([this] { copy_worker_loop(); });
                return true;
            }
            cleanup_uring();
        }

        // Fallback: persistent worker threads (no per-miss thread spawn)
        const int nw = std::clamp<int>((int) std::thread::hardware_concurrency(), 2, std::min(8, n_bufs));
        for (int tid = 0; tid < nw; ++tid) {
            workers.emplace_back([this, tid] { worker_loop(tid); });
        }
        return false;
    }

    void cleanup_uring() {
        if (sqes && sqes != MAP_FAILED) munmap(sqes, sqes_sz);
        if (cq_ptr && cq_ptr != MAP_FAILED && !single_mmap) munmap(cq_ptr, cq_sz);
        if (sq_ptr && sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
        if (rfd >= 0) close(rfd);
        sqes = nullptr; sq_ptr = cq_ptr = nullptr; rfd = -1; use_uring = false;
    }

    ~uring_reader() {
        if (use_uring) drain_all();
        if (!copy_workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(copy_mu);
                copy_stop = true;
            }
            copy_cv.notify_all();
            for (auto & t : copy_workers) t.join();
        }
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop_pool = true;
            }
            cv_work.notify_all();
            for (auto & t : workers) t.join();
        }
        cleanup_uring();
        for (auto * p : bufs) free(p);
    }

    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&] { return stop_pool || cur_gen != my_gen; });
                if (stop_pool) return;
                my_gen = cur_gen;
            }
            double t_io = 0.0, t_rep = 0.0;
            uint8_t * sbuf = bufs[tid];
            while (true) {
                const int idx = cur_next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= cur_n) break;
                const auto & j = cur_jobs[idx];
                const double s0 = now_s();
                const uint8_t * raw = read_expert_ssd(fd, direct_io, j.file_off, j.nbytes, sbuf, buf_bytes);
                const double s1 = now_s();
                if (j.raw_copy) memcpy(j.dst_q, raw, j.nbytes);
                else repack_one_expert(*j.tensor, raw, j.blk_row, j.dst_q, j.dst_s, j.dst_h);
                if (j.pending_counter) j.pending_counter->fetch_sub(1, std::memory_order_release);
                const double s2 = now_s();
                t_io += s1 - s0;
                t_rep += s2 - s1;
            }
            pool_io[tid] = t_io;
            pool_rep[tid] = t_rep;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--cur_pending == 0) cv_done.notify_one();
            }
        }
    }

    void push_sqe(int slot, uint64_t off, uint8_t * addr, size_t len) {
        const uint32_t idx = sq_tail_local & sq_mask;
        io_uring_sqe & sqe = sqes[idx];
        memset(&sqe, 0, sizeof(sqe));
        sqe.opcode = IORING_OP_READ;
        sqe.fd = fd;
        sqe.off = off;
        sqe.addr = (uint64_t) addr;
        sqe.len = (uint32_t) len;
        sqe.user_data = (uint64_t) slot;
        sq_arr[idx] = idx;
        ++sq_tail_local;
        ++pending_sub;
    }

    void reclaim_bufs() {
        std::lock_guard<std::mutex> lk(copy_mu);
        while (n_freed_bufs > 0) free_buf[n_free_buf++] = freed_bufs[--n_freed_bufs];
    }

    void reap_cqes() {
        uint32_t h = cq_head->load(std::memory_order_relaxed);
        const uint32_t t = cq_tail->load(std::memory_order_acquire);
        if (h == t) return;
        int enqueued_copies = 0;
        while (h != t) {
            const io_uring_cqe & cqe = cqes[h & cq_mask];
            const int s = (int) cqe.user_data;
            const int32_t res = cqe.res;
            ++h;
            if (res < 0) die("moe stream: io_uring read failed: %s", strerror(-res));
            if (res == 0) die("moe stream: io_uring unexpected EOF");
            auto & f = inf[s];
            f.done += (size_t) res;
            if (f.done < f.lead + f.job.nbytes) {
                push_sqe(s, f.aoff + f.done, f.dst + f.done, f.alen - f.done);
                continue;
            }
            if (!direct_io) {
                const uint64_t pa = f.job.file_off & ~uint64_t(4095);
                const size_t pl = ((size_t) (f.job.file_off - pa) + f.job.nbytes + 4095) & ~size_t(4095);
                posix_fadvise(fd, (off_t) pa, (off_t) pl, POSIX_FADV_DONTNEED);
            }
            {
                std::lock_guard<std::mutex> lk(copy_mu);
                copy_ring[copy_tail & 63] = {f.job, f.dst + f.lead, f.buf_idx};
                ++copy_tail;
                ++copy_pending;
                ++enqueued_copies;
            }
            f.buf_idx = -1;
            free_inf[n_free_inf++] = s;
            --io_inflight;
        }
        cq_head->store(h, std::memory_order_release);
        if (enqueued_copies == 1) copy_cv.notify_one();
        else if (enqueued_copies > 1) copy_cv.notify_all();
    }

    void fill_sqes() {
        reclaim_bufs();
        while (n_free_inf > 0 && n_free_buf > 0 && (!demand_q.empty() || !prefetch_q.empty())) {
            io_job j;
            if (!demand_q.empty()) {
                j = demand_q.front();
                demand_q.pop_front();
            } else {
                j = prefetch_q.front();
                prefetch_q.pop_front();
            }
            const int s = free_inf[--n_free_inf];
            auto & f = inf[s];
            f.job = j;
            f.buf_idx = free_buf[--n_free_buf];
            f.dst = bufs[f.buf_idx];
            if (direct_io) {
                f.aoff = j.file_off & ~uint64_t(4095);
                f.lead = (size_t) (j.file_off - f.aoff);
                f.alen = (f.lead + j.nbytes + 4095) & ~size_t(4095);
            } else {
                f.aoff = j.file_off;
                f.lead = 0;
                f.alen = j.nbytes;
            }
            if (f.alen > buf_bytes) die("moe stream: io_uring read %zu > buf %zu", f.alen, buf_bytes);
            f.done = 0;
            push_sqe(s, f.aoff, f.dst, f.alen);
            ++io_inflight;
        }
    }

    void flush_sqes_nonblock() {
        if (pending_sub == 0) return;
        sq_tail->store(sq_tail_local, std::memory_order_release);
        long r = syscall(__NR_io_uring_enter, rfd, (unsigned) pending_sub, 0u, 0u, nullptr, 0);
        while (r < 0 && errno == EINTR) {
            r = syscall(__NR_io_uring_enter, rfd, (unsigned) pending_sub, 0u, 0u, nullptr, 0);
        }
        if (r < 0) die("moe stream: io_uring_enter submit failed: %s", strerror(errno));
        pending_sub = 0;
    }

    void poll() {
        if (!use_uring) return;
        reap_cqes();
        fill_sqes();
        flush_sqes_nonblock();
    }

    bool has_active_io() const {
        return use_uring && (io_inflight > 0 || !demand_q.empty() || !prefetch_q.empty());
    }

    void enqueue(const io_job * jobs, int n_jobs, bool is_prefetch) {
        if (n_jobs <= 0 || !use_uring) return;
        auto & q = is_prefetch ? prefetch_q : demand_q;
        for (int i = 0; i < n_jobs; ++i) q.push_back(jobs[i]);
        poll();
    }

    void wait_for(std::atomic<int> * const * counters, int n_counters, double & out_io_s, double & out_repack_s) {
        if (n_counters <= 0 || !use_uring) return;
        auto is_target = [&](const std::atomic<int> * c) {
            for (int i = 0; i < n_counters; ++i)
                if (counters[i] == c) return true;
            return false;
        };
        // Promote any matching queued prefetches ahead of remaining prefetches
        if (!prefetch_q.empty()) {
            std::deque<io_job> keep;
            while (!prefetch_q.empty()) {
                io_job j = prefetch_q.front();
                prefetch_q.pop_front();
                if (is_target(j.pending_counter)) demand_q.push_front(j);
                else keep.push_back(j);
            }
            prefetch_q.swap(keep);
        }
        auto all_done = [&]() {
            for (int i = 0; i < n_counters; ++i)
                if (counters[i]->load(std::memory_order_acquire) > 0) return false;
            return true;
        };
        auto target_in_io = [&]() {
            if (!demand_q.empty()) return true;
            for (int s = 0; s < MAX_QD; ++s)
                if (inf[s].buf_idx >= 0 && is_target(inf[s].job.pending_counter)) return true;
            return false;
        };
        while (true) {
            reap_cqes();
            fill_sqes();
            if (all_done()) {
                flush_sqes_nonblock();
                return;
            }
            if (io_inflight > 0 && target_in_io()) {
                if (pending_sub > 0) sq_tail->store(sq_tail_local, std::memory_order_release);
                const double t_enter = now_s();
                long r = syscall(__NR_io_uring_enter, rfd, (unsigned) pending_sub, 1u, IORING_ENTER_GETEVENTS, nullptr, 0);
                while (r < 0 && errno == EINTR) {
                    r = syscall(__NR_io_uring_enter, rfd, 0u, 1u, IORING_ENTER_GETEVENTS, nullptr, 0);
                }
                out_io_s += now_s() - t_enter;
                if (r < 0) die("moe stream: io_uring_enter wait failed: %s", strerror(errno));
                pending_sub = 0;
            } else {
                flush_sqes_nonblock();
                const double tw0 = now_s();
                std::unique_lock<std::mutex> lk(copy_mu);
                copy_done_cv.wait(lk, [&] { return n_freed_bufs > 0 || copy_pending == 0 || all_done(); });
                out_repack_s += now_s() - tw0;
            }
        }
    }

    void drain_all() {
        if (!use_uring) return;
        while (true) {
            reap_cqes();
            fill_sqes();
            if (io_inflight > 0) {
                if (pending_sub > 0) sq_tail->store(sq_tail_local, std::memory_order_release);
                long r = syscall(__NR_io_uring_enter, rfd, (unsigned) pending_sub, 1u, IORING_ENTER_GETEVENTS, nullptr, 0);
                while (r < 0 && errno == EINTR) {
                    r = syscall(__NR_io_uring_enter, rfd, 0u, 1u, IORING_ENTER_GETEVENTS, nullptr, 0);
                }
                if (r < 0) die("moe stream: io_uring_enter drain failed: %s", strerror(errno));
                pending_sub = 0;
                continue;
            }
            flush_sqes_nonblock();
            std::unique_lock<std::mutex> lk(copy_mu);
            if (copy_pending == 0 && demand_q.empty() && prefetch_q.empty()) return;
            copy_done_cv.wait(lk, [&] { return n_freed_bufs > 0 || copy_pending == 0; });
        }
    }

    void run_batch_fallback(const io_job * jobs, int n_jobs, double & out_io_s, double & out_repack_s) {
        if (n_jobs <= 0) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_jobs = jobs;
            cur_n = n_jobs;
            cur_next.store(0, std::memory_order_relaxed);
            cur_pending = (int) workers.size();
            ++cur_gen;
        }
        cv_work.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return cur_pending == 0; });
        }
        const int nw = std::min((int) workers.size(), n_jobs);
        double sio = 0.0, srep = 0.0;
        for (size_t i = 0; i < workers.size(); ++i) { sio += pool_io[i]; srep += pool_rep[i]; }
        out_io_s += sio / std::max(1, nw);
        out_repack_s += srep / std::max(1, nw);
    }
};

gpu_mat model::upload_mat(const std::vector<const gguf_tensor *> & parts, bool force_f16, bool force_q4k, bool to_moe_pool) {
    auto alloc = [&](size_t bytes) { return to_moe_pool ? moe_alloc(bytes) : gpu_alloc(bytes); };
    const gguf_tensor & p0 = *parts[0];
    gpu_mat m;
    m.K = (uint32_t) p0.ne[0];
    const int64_t E = p0.ne[2];
    int64_t M = 0;
    for (auto * p : parts) {
        if (p->ne[0] != p0.ne[0] || p->type != p0.type || p->ne[2] != E) die("mat group mismatch at %s", p->name.c_str());
        M += p->ne[1];
    }
    if (E > 1 && parts.size() > 1) die("cannot concatenate expert tensors");
    m.M = (uint32_t) M;
    uint32_t type = p0.type;
    if (type == T_F32 || force_f16) {
        if (type != T_F32 && type != T_F16 && type != T_BF16) die("%s: cannot convert %s to f16", p0.name.c_str(), qtype(type).name);
        m.type = T_F16;
        m.blk_row = m.K / 16;
        m.es_q = (uint64_t) M * m.K * 2;
        auto a = alloc(m.es_q * E);
        m.q = a.addr;
        int64_t row0 = 0;
        for (auto * p : parts) {
            const int64_t rows = p->ne[1] * E;
            parallel_rows(rows, [&](int64_t r0, int64_t r1) {
                for (int64_t r = r0; r < r1; ++r) {
                    uint16_t * dst = (uint16_t *) (a.host + ((row0 + r) * m.K) * 2);
                    if (p->type == T_F32) { const float * s = (const float *) p->data + r * m.K; for (uint32_t i = 0; i < m.K; ++i) dst[i] = f32_to_fp16(s[i]); }
                    else if (p->type == T_BF16) { const uint16_t * s = (const uint16_t *) p->data + r * m.K; for (uint32_t i = 0; i < m.K; ++i) dst[i] = f32_to_fp16(bf16_to_f32(s[i])); }
                    else memcpy(dst, (const uint16_t *) p->data + r * m.K, m.K * 2);
                }
            });
            row0 += p->ne[1];
        }
        return m;
    }

    if (force_q4k && type == T_Q8_0 && (m.K % 256) == 0) {
        m.type = T_Q4_K;
        m.blk_row = m.K / 256;
        const int64_t nb = m.blk_row;
        m.es_q = (uint64_t) M * nb * 144;
        auto aq = alloc(m.es_q * E);
        m.q = aq.addr;
        int64_t row0 = 0;
        for (auto * p : parts) {
            const int64_t rows = p->ne[1];
            const size_t src_row = row_bytes(T_Q8_0, p->ne[0]);
            parallel_rows(rows * E, [&](int64_t r0, int64_t r1) {
                for (int64_t rr = r0; rr < r1; ++rr) {
                    const int64_t e = rr / rows, r = rr % rows;
                    const uint8_t * src = p->data + rr * src_row;
                    uint8_t * dst = aq.host + (e * M + row0 + r) * nb * 144;
                    quantize_q8_0_to_q4_k_row(src, dst, m.K);
                }
            });
            row0 += rows;
        }
        return m;
    }

    m.type = type;
    mat_plane_sizes(type, m.K, m.M, m.blk_row, m.es_q, m.es_s, m.es_h, p0.name.c_str());
    auto aq = alloc(m.es_q * E);
    m.q = aq.addr;
    alloc_t as{0, nullptr}, ah{0, nullptr};
    if (m.es_s) { as = alloc(m.es_s * E); m.s = as.addr; }
    if (m.es_h) { ah = alloc(m.es_h * E); m.h = ah.addr; }

    int64_t row0 = 0;
    for (auto * p : parts) {
        const int64_t rows = p->ne[1];
        if (E == 1) {
            parallel_rows(rows, [&](int64_t r0, int64_t r1) {
                repack_rows(*p, 0, r0, r1, row0, M, m.blk_row, aq.host, as.host, ah.host);
            });
        } else {
            parallel_rows(E, [&](int64_t e0, int64_t e1) {
                for (int64_t e = e0; e < e1; ++e)
                    repack_rows(*p, e, 0, rows, row0, M, m.blk_row, aq.host, as.host, ah.host);
            });
        }
        row0 += rows;
    }
    return m;
}

model::model(const std::string & path, vk_context & vk_, bool verbose, const model_options & opts) : vk(vk_) {
    const double t0 = now_s();
    file = std::make_unique<gguf_file>(path);
    const gguf_file & f = *file;
    const std::string arch = f.get_str("general.architecture");
    if (arch != "inkling2_loop" && arch != "inkling2") die("unsupported architecture %s", arch.c_str());
    madvise(f.map, f.map_size, MADV_SEQUENTIAL);
    auto key = [&](const char * k) { return arch + "." + k; };

    hp.n_layer = (int) f.get_int(key("block_count"));
    hp.n_embd = (int) f.get_int(key("embedding_length"));
    auto first = [&](const char * k) {
        auto it = f.kv.find(key(k));
        if (it == f.kv.end()) die("missing %s", k);
        if (auto * v = std::get_if<int64_t>(&it->second)) return (int) *v;
        const auto & a = std::get<std::vector<int64_t>>(it->second);
        for (auto x : a) if (x != a[0]) die("%s varies per layer: unsupported", k);
        return (int) a[0];
    };
    hp.n_head = first("attention.head_count");
    hp.n_head_kv = first("attention.head_count_kv");
    hp.head_dim = (int) f.get_int(key("attention.key_length"));
    hp.n_expert = (int) f.get_int(key("expert_count"));
    hp.n_expert_used = (int) f.get_int(key("expert_used_count"));
    hp.n_ff_exp = first("expert_feed_forward_length");
    hp.n_vocab = (int) f.get_int(key("vocab_size_unpadded"));
    hp.n_vocab_padded = (int) f.get_int(key("vocab_size"));
    hp.n_swa = (int) f.get_int(key("attention.sliding_window"));
    hp.n_rel = (int) f.get_int(key("attention.relative_length"));
    hp.n_rel_extent = (int) f.get_int(key("attention.relative_extent"));
    hp.n_conv = (int) f.get_int(key("shortconv.l_cache"));
    hp.block_size = (int) f.get_int(key("attn_res.block_size"));
    hp.eps = (float) f.get_float(key("attention.layer_norm_rms_epsilon"));
    hp.qk_clip = (float) f.get_float(key("attention.qk_clip"));
    hp.rel_clip = (float) f.get_float(key("attention.relative_clip"));
    hp.log_alpha = (float) f.get_float(key("attention.log_scale_alpha"));
    hp.log_floor = (float) f.get_float(key("attention.log_scale_floor"));
    hp.situ_beta = (float) f.get_float(key("activation.situ_beta"));
    hp.situ_lb = (float) f.get_float(key("activation.situ_linear_beta"));
    hp.expert_scale = (float) f.get_float(key("expert_weights_scale"), 1.0);
    hp.softcap = (float) f.get_float(key("final_logit_softcapping"), 0.0);
    hp.is_swa = f.get_bool_arr(key("attention.sliding_window_pattern"));
    if (arch == "inkling2_loop") {
        hp.loop_start = (int) f.get_int(key("loop.start"));
        hp.loop_end = (int) f.get_int(key("loop.end"));
        hp.n_passes = (int) f.get_int(key("loop.count"));
        hp.gate_rank = (int) f.get_int(key("loop.gate_rank"));
        if (f.get_bool(key("loop.varying"), false)) die("varying loops unsupported");
    }
    if (hp.n_embd != 2304 || hp.n_head != 24 || hp.n_head_kv != 8 || hp.head_dim != 128 || hp.n_rel != 16 ||
        hp.n_conv != 4 || hp.n_expert_used != 8 || hp.n_expert != 128 || hp.n_swa != 1024 || hp.n_rel_extent != 1024 ||
        (hp.gate_rank && hp.gate_rank != 64)) {
        die("model dimensions differ from the Inkling 2 Mini shapes the kernels are specialised for");
    }

    // tables: [0..4096) packed 2-bit/trit for XMX SLM; [4096..20480) raw 2048 x uvec2 signed bytes for L1-cached DP4A
    {
        auto a = gpu_alloc(4096 + sizeof(k_iq1s_grid));
        uint16_t * dst = (uint16_t *) a.host;
        for (int i = 0; i < 2048; ++i) {
            const uint64_t g = k_iq1s_grid[i];
            uint16_t p = 0;
            for (int k = 0; k < 8; ++k) {
                const int8_t v = (int8_t) ((g >> (8 * k)) & 0xFF);
                p |= uint16_t((v + 1) & 3) << (2 * k);
            }
            dst[i] = p;
        }
        memcpy(a.host + 4096, k_iq1s_grid, sizeof(k_iq1s_grid));
        iq1s_grid = a.addr;
    }

    tok_embd = &f.tensor("token_embd.weight");
    {
        const auto & tn = f.tensor("token_embd_norm.weight");
        tok_norm.assign((const float *) tn.data, (const float *) tn.data + hp.n_embd);
    }
    output = upload_mat({&f.tensor("output.weight")});
    output_norm = upload_f32(f.tensor("output_norm.weight"));
    output_res_query = upload_f32(f.tensor("output_res_query.weight"));

    // Pass 1: upload all dense / attention / router / norm / controller / MoE-scale tensors (always GPU-resident)
    layers.resize(hp.n_layer);
    std::vector<const gguf_tensor *> gu_src(hp.n_layer), dn_src(hp.n_layer);
    std::vector<size_t> gu_slot_sz(hp.n_layer), dn_slot_sz(hp.n_layer), exp_slot_sz(hp.n_layer);
    size_t total_moe_bytes = 0;

    for (int il = 0; il < hp.n_layer; ++il) {
        auto & L = layers[il];
        auto T = [&](const char * n) -> const gguf_tensor & { return f.tensor("blk." + std::to_string(il) + "." + n); };
        auto TF = [&](const char * n) { return f.find("blk." + std::to_string(il) + "." + n); };
        const bool swa = hp.is_swa[il];

        // attention input projections, canonical order Q R S G | K KP | V VP, grouped by type
        struct part { const gguf_tensor * t; uint32_t off; int seg; };
        std::vector<part> ps = {{&T("attn_q.weight"), 0, 0}, {&T("attn_rel.weight"), 3072, 0},
                                {&T("attn_sink_proj.weight"), 3456, 0}, {&T("attn_gate.weight"), 3480, 0},
                                {&T("attn_k.weight"), 6552, 1}};
        if (!swa) ps.push_back({&T("attn_k_conv_proj.weight"), 7576, 1});
        ps.push_back({&T("attn_v.weight"), 7608, 2});
        if (!swa) ps.push_back({&T("attn_v_conv_proj.weight"), 8632, 2});
        size_t i = 0;
        while (i < ps.size()) {
            size_t j = i + 1;
            uint32_t end_off = ps[i].off + (uint32_t) ps[i].t->ne[1];
            while (j < ps.size() && ps[j].t->type == ps[i].t->type && ps[j].off == end_off) {
                end_off += (uint32_t) ps[j].t->ne[1];
                ++j;
            }
            mat_group g;
            std::vector<const gguf_tensor *> ts;
            uint32_t row = 0;
            g.b1 = g.b2 = UINT32_MAX;
            for (size_t k = i; k < j; ++k) {
                if (ps[k].seg >= 1 && g.b1 == UINT32_MAX) g.b1 = row;
                if (ps[k].seg >= 2 && g.b2 == UINT32_MAX) g.b2 = row;
                ts.push_back(ps[k].t);
                row += (uint32_t) ps[k].t->ne[1];
            }
            if (g.b2 == UINT32_MAX) g.b2 = row;
            if (g.b1 == UINT32_MAX) g.b1 = g.b2;
            g.yoff = ps[i].off;
            g.w = upload_mat(ts, false, opts.requant_attn);
            L.attn_in.push_back(g);
            i = j;
        }
        L.wo = upload_mat({&T("attn_output.weight")}, false, opts.requant_attn);
        L.q_clip = upload_f32(T("attn_q_clip.weight"));
        L.rel_clip = upload_f32(T("attn_rel_clip.weight"));
        L.rel_bias = upload_f32(T("attn_rel_bias.weight"));
        L.k_conv = upload_f32(T("attn_k_conv.weight"));
        L.v_conv = upload_f32(T("attn_v_conv.weight"));
        L.attn_post_conv = upload_f32(T("attn_post_conv.weight"));
        L.ffn_post_conv = upload_f32(T("ffn_post_conv.weight"));
        if (swa) {
            L.attn_norm = upload_f32(T("attn_norm.weight"));
        } else {
            L.q_norm = upload_f32(T("attn_q_inp_norm.weight"));
            L.k_norm = upload_f32(T("attn_k_inp_norm.weight"));
            L.v_norm = upload_f32(T("attn_v_inp_norm.weight"));
        }
        if (auto * rq = TF("attn_res_query.weight")) {
            L.attn_res_query = upload_f32(*rq);
            L.attn_res_nq = (int) rq->ne[1];
        }
        L.ffn_res_query = upload_f32(T("ffn_res_query.weight"));
        L.ffn_norm = upload_f32(T("ffn_norm.weight"));
        {   // the reference runs the router in f32 (expert_router_f32): f16 weights flip near-tied expert choices
            const auto & t = T("ffn_gate_inp.weight");
            if (t.type != T_F32) die("router weights are %s, expected f32", qtype(t.type).name);
            L.router.type = T_F32;
            L.router.K = (uint32_t) t.ne[0];
            L.router.M = (uint32_t) t.ne[1];
            L.router.blk_row = L.router.K / 16;
            L.router.q = upload_f32(t);
        }
        L.probs_b_cpu.assign(hp.n_expert, 0.0f);
        if (auto * pb = TF("exp_probs_b.bias")) {
            L.probs_b = upload_f32(*pb);
            dequant_row(pb->type, pb->data, L.probs_b_cpu.data(), hp.n_expert);
        } else {
            auto a = gpu_alloc(hp.n_expert * 4);
            memset(a.host, 0, hp.n_expert * 4);
            L.probs_b = a.addr;
        }

        // MoE tensor geometry & optional per-expert NVFP4 scales
        gu_src[il] = &T("ffn_gate_up_exps.weight");
        dn_src[il] = &T("ffn_down_exps.weight");
        auto init_moe_meta = [&](gpu_mat & m, const gguf_tensor & t) {
            m.type = t.type;
            m.K = (uint32_t) t.ne[0];
            m.M = (uint32_t) t.ne[1];
            mat_plane_sizes(t.type, m.K, m.M, m.blk_row, m.es_q, m.es_s, m.es_h, t.name.c_str());
        };
        init_moe_meta(L.gate_up, *gu_src[il]);
        init_moe_meta(L.down, *dn_src[il]);
        if (auto * s = TF("ffn_gate_up_exps.scale")) L.gate_up.exp_scale = upload_f32(*s);
        if (auto * s = TF("ffn_down_exps.scale")) L.down.exp_scale = upload_f32(*s);

        gu_slot_sz[il] = align256(L.gate_up.es_q + L.gate_up.es_s + L.gate_up.es_h);
        dn_slot_sz[il] = align256(L.down.es_q + L.down.es_s + L.down.es_h);
        exp_slot_sz[il] = gu_slot_sz[il] + dn_slot_sz[il];
        total_moe_bytes += exp_slot_sz[il] * (size_t) hp.n_expert;

        if (il >= hp.loop_start && il < hp.loop_end && hp.n_passes > 1) {
            L.msg_query = upload_f32(T("loop_msg_query.weight"));
            // controllers q, k, v, ffn: down[rank][2n], gain[n][rank], forget[n][rank] as f16, contiguous
            const char * names[4] = {"q", "k", "v", "ffn"};
            const size_t n = hp.n_embd, r = hp.gate_rank;
            const size_t per = r * 2 * n + 2 * n * r;
            auto a = gpu_alloc(per * 4 * 2);
            L.ctrl = a.addr;
            uint16_t * dst = (uint16_t *) a.host;
            for (int c = 0; c < 4; ++c) {
                const std::string base = std::string("loop_") + names[c] + "_ctrl_";
                const gguf_tensor * ws[3] = {&T((base + "down.weight").c_str()), &T((base + "gain.weight").c_str()),
                                             &T((base + "forget.weight").c_str())};
                size_t off = 0;
                for (auto * w : ws) {
                    std::vector<float> tmp(w->nelements());
                    for (int64_t row = 0; row < w->ne[1]; ++row)
                        dequant_row(w->type, w->data + row * row_bytes(w->type, w->ne[0]), tmp.data() + row * w->ne[0], w->ne[0]);
                    for (size_t k = 0; k < tmp.size(); ++k) dst[c * per + off + k] = f32_to_fp16(tmp[k]);
                    off += tmp.size();
                }
                if (off != per) die("loop controller size mismatch");
            }
        }
    }

    moe_src_gu = gu_src;
    moe_src_dn = dn_src;

    // Pass 2: exact memory accounting (KV cache, activations, checkpoints, DSpark, dense weights, page cache)
    const size_t dense_gpu = vk.allocated;   // actual Vulkan bytes allocated for dense weights
    const int n_slots = hp.n_slots();
    const int swa_cells = hp.n_swa + 1024;   // engine::MAX_T
    size_t kv_bytes = 0, swa_kv_bytes = 0;
    for (int s = 0; s < n_slots; ++s) {
        const int p = s < hp.n_layer ? s : hp.loop_start + (s - hp.n_layer) % (hp.loop_end - hp.loop_start);
        const size_t cells = hp.is_swa[p] ? (size_t) swa_cells : (size_t) opts.n_ctx;
        const size_t plane = align256(cells * (size_t) hp.n_head_kv * (size_t) opts.kv_code_bytes);
        kv_bytes += 2 * plane;
        if (hp.is_swa[p]) swa_kv_bytes += 2 * plane;
    }
    const size_t conv_bytes = (size_t) n_slots * 16 * 6656 * 4;
    const size_t act_bytes = (size_t(456) << 20) + (opts.with_dspark ? (size_t) 4 * 1024 * hp.n_embd * 4 : 0);
    const size_t ckpt_bytes = (size_t) std::max(0, opts.cache_slots) * (conv_bytes + swa_kv_bytes);
    size_t dspark_bytes = 0;
    if (opts.with_dspark) {
        const size_t d_swa_kv = 2 * (2 * align256((size_t) (1024 + 1024) * 8 * 256));
        const size_t d_full_kv = 2 * align256((size_t) opts.n_ctx * 8 * 256);
        dspark_bytes = (size_t(880) << 20) + d_swa_kv + d_full_kv +
                       (size_t) std::max(0, opts.cache_slots) * ((size_t(1) << 20) + d_swa_kv);
    }
    const size_t runtime_gpu = kv_bytes + conv_bytes + act_bytes + ckpt_bytes + dspark_bytes;
    const size_t tok_bytes = tok_embd->nbytes;
    const size_t sys_overhead = size_t(256) << 20;   // Vulkan driver + host RSS + O_DIRECT scratch buffers
    const size_t fixed_gpu = dense_gpu + runtime_gpu;
    const size_t fixed_total = fixed_gpu + tok_bytes + sys_overhead;

    auto min_pool_bytes = [&](const std::vector<bool> & pin) -> size_t {
        std::set<std::pair<size_t, size_t>> classes;
        for (int il = 0; il < hp.n_layer; ++il)
            if (!pin[il]) classes.insert({gu_slot_sz[il], dn_slot_sz[il]});
        size_t need = 0;
        for (auto [g, d] : classes) need += (g + d) * (size_t) hp.n_expert;
        return need;
    };

    bool use_streaming = false;
    size_t moe_budget = total_moe_bytes;
    if (opts.moe_cache_mib == 0 && opts.mem_limit_bytes <= 0) {
        use_streaming = false;
    } else if (opts.mem_limit_bytes > 0) {
        const size_t limit = (size_t) opts.mem_limit_bytes;
        const size_t avail_total = limit > fixed_total ? (limit - fixed_total) : 0;
        const size_t avail_gpu = (vk.heap_bytes > fixed_gpu + sys_overhead) ? (vk.heap_bytes - fixed_gpu - sys_overhead) : 0;
        moe_budget = vk.heap_bytes > 0 ? std::min(avail_total, avail_gpu) : avail_total;
        if (opts.moe_cache_mib > 0) moe_budget = std::min(moe_budget, (size_t) opts.moe_cache_mib << 20);
        use_streaming = opts.stream_all || (moe_budget < total_moe_bytes);
        if (use_streaming) {
            std::vector<bool> none_pinned(hp.n_layer, false);
            const size_t min_all = min_pool_bytes(none_pinned);
            if (min_all > moe_budget) {
                die("memory limit %.2f GiB is too small (minimum %.2f GiB: %.2f GiB dense + %.2f GiB kv/runtime + %.2f GiB embd/sys + %.2f GiB min MoE cache; try larger --mem, smaller -c, or --kv tq4)",
                    limit / 1073741824.0, (fixed_total + min_all) / 1073741824.0,
                    dense_gpu / 1073741824.0, runtime_gpu / 1073741824.0,
                    (tok_bytes + sys_overhead) / 1073741824.0, min_all / 1073741824.0);
            }
        }
    } else if (opts.moe_cache_mib > 0) {
        moe_budget = (size_t) opts.moe_cache_mib << 20;
        use_streaming = opts.stream_all || (moe_budget < total_moe_bytes);
    } else {
        // Auto-streaming: activate when full model + KV/runtime would exceed safe Vulkan heap budget
        if (vk.heap_bytes > 0 && fixed_gpu + total_moe_bytes + sys_overhead > vk.heap_bytes) {
            use_streaming = true;
            moe_budget = vk.heap_bytes > (fixed_gpu + sys_overhead) ? (vk.heap_bytes - fixed_gpu - sys_overhead) : (size_t(4) << 30);
        }
    }

    pinned_layers.assign(hp.n_layer, true);
    if (use_streaming) {
        // Priority order for pinning resident layers: looped layers (3x visits/token) first, then smallest layers first
        std::vector<int> order(hp.n_layer);
        for (int il = 0; il < hp.n_layer; ++il) order[il] = il;
        auto is_loop = [&](int il) { return il >= hp.loop_start && il < hp.loop_end && hp.n_passes > 1; };
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (is_loop(a) != is_loop(b)) return is_loop(a) > is_loop(b);
            if (exp_slot_sz[a] != exp_slot_sz[b]) return exp_slot_sz[a] < exp_slot_sz[b];
            return a < b;
        });

        int best_k = 0;
        if (!opts.stream_all) {
            size_t acc = 0;
            for (int k = 0; k <= hp.n_layer; ++k) {
                std::vector<bool> cand(hp.n_layer, false);
                for (int j = 0; j < k; ++j) cand[order[j]] = true;
                if (acc + min_pool_bytes(cand) <= moe_budget) best_k = k;
                if (k < hp.n_layer) acc += exp_slot_sz[order[k]] * (size_t) hp.n_expert;
            }
        }
        std::fill(pinned_layers.begin(), pinned_layers.end(), false);
        for (int j = 0; j < best_k; ++j) pinned_layers[order[j]] = true;
    }

    // Configure GPU LRU pools for streamed MoE layers (grouped by (gu_bytes, dn_bytes) size class)
    streamed_layers.resize(hp.n_layer);
    int n_pinned = 0;
    size_t pinned_moe_bytes = 0;
    for (int il = 0; il < hp.n_layer; ++il) {
        if (pinned_layers[il]) {
            ++n_pinned;
            pinned_moe_bytes += exp_slot_sz[il] * (size_t) hp.n_expert;
        }
    }

    size_t cache_slots_total = 0;
    size_t max_src_exp_bytes = 0;
    const bool use_q8_raw = (getenv("INKLING_NO_Q8_RAW") == nullptr);
    if (const char * env_lam = getenv("INKLING_CACHE_LAMBDA")) {
        cache_lambda = std::clamp(strtof(env_lam, nullptr), 0.0f, 0.9999f);
    }
    if (n_pinned < hp.n_layer) {
        std::map<std::pair<size_t, size_t>, std::vector<int>> groups;
        for (int il = 0; il < hp.n_layer; ++il) {
            if (pinned_layers[il]) continue;
            auto & L = layers[il];
            if (use_q8_raw) {
                if (L.gate_up.type == T_Q8_0) {
                    L.gate_up.raw_layout = true;
                    L.gate_up.es_q = (uint64_t) L.gate_up.M * L.gate_up.blk_row * 34;
                    L.gate_up.es_s = 0;
                    L.gate_up.es_h = 0;
                }
                if (L.down.type == T_Q8_0) {
                    L.down.raw_layout = true;
                    L.down.es_q = (uint64_t) L.down.M * L.down.blk_row * 34;
                    L.down.es_s = 0;
                    L.down.es_h = 0;
                }
            }
            if ((L.gate_up.es_q & 255) || (L.gate_up.es_s & 255) || (L.down.es_q & 255) || (L.down.es_s & 255))
                die("layer %d: streamed MoE planes must be 256-byte aligned", il);
            groups[{gu_slot_sz[il], dn_slot_sz[il]}].push_back(il);
            max_src_exp_bytes = std::max(max_src_exp_bytes, (size_t) gu_src[il]->ne[1] * row_bytes(gu_src[il]->type, gu_src[il]->ne[0]));
            max_src_exp_bytes = std::max(max_src_exp_bytes, (size_t) dn_src[il]->ne[1] * row_bytes(dn_src[il]->type, dn_src[il]->ne[0]));
        }

        // Open O_DIRECT fd first and probe alignment so reader knows if O_DIRECT is active
        if (opts.direct_io) {
            direct_fd = open(path.c_str(), O_RDONLY | O_DIRECT);
            if (direct_fd >= 0) {
                void * probe = nullptr;
                if (posix_memalign(&probe, 4096, 4096) == 0 && probe && pread(direct_fd, probe, 4096, 0) == 4096) {
                    use_direct_io = true;
                } else {
                    close(direct_fd);
                    direct_fd = -1;
                }
                free(probe);
            }
        }

        size_t min_need = 0;
        for (const auto & [sz, ls] : groups) min_need += (sz.first + sz.second) * (size_t) hp.n_expert;
        const size_t avail_cache = moe_budget > pinned_moe_bytes ? (moe_budget - pinned_moe_bytes) : 0;
        const size_t eff_cache = std::max(avail_cache, min_need);
        if (eff_cache > avail_cache && opts.moe_cache_mib > 0 && verbose) {
            fprintf(stderr, "\nmoe stream: raising cache from %.0f MiB to %.0f MiB (minimum 128 slots per active type for prefill)\n",
                    avail_cache / 1048576.0, eff_cache / 1048576.0);
        }
        const size_t extra_budget = eff_cache - min_need;

        auto visits_of = [&](int il) -> double {
            return (il >= hp.loop_start && il < hp.loop_end && hp.n_passes > 1) ? (double) hp.n_passes : 1.0;
        };
        double total_weight = 0.0;
        std::vector<double> weights;
        for (const auto & [sz, ls] : groups) {
            double w = 0.0;
            for (int il : ls) w += visits_of(il) * (double) (sz.first + sz.second);
            weights.push_back(w);
            total_weight += w;
        }

        size_t gi = 0;
        for (const auto & [sz, ls] : groups) {
            const int pidx = (int) moe_pools.size();
            moe_pools.emplace_back();
            auto & pool = moe_pools.back();
            pool.gu_bytes = sz.first;
            pool.dn_bytes = sz.second;
            pool.slot_bytes = pool.gu_bytes + pool.dn_bytes;

            const size_t share = total_weight > 0.0 ? (size_t) (extra_budget * (weights[gi] / total_weight)) : 0;
            const size_t max_slots = ls.size() * (size_t) hp.n_expert;
            pool.n_slots = std::min(max_slots, (size_t) hp.n_expert + share / pool.slot_bytes);
            cache_slots_total += pool.n_slots;
            for (int il : ls) {
                layers[il].gate_up.streamed = true;
                layers[il].down.streamed = true;
                auto & sl = streamed_layers[il];
                sl.pool_idx = pidx;
                sl.visit_weight = (float) visits_of(il);
                sl.src_gu = gu_src[il];
                sl.src_dn = dn_src[il];
                sl.slot_of.assign(hp.n_expert, -1);
                sl.freq.assign(hp.n_expert, 0.0f);
            }
            ++gi;
        }

        reader = std::make_unique<uring_reader>();
        reader->init(use_direct_io ? direct_fd : file->fd, use_direct_io, max_src_exp_bytes);
    }

    // Upload resident MoE layers (exact-sized chunks) + allocate LRFU cache pools
    experts_loaded = false;
    reload_experts(false);

    if (verbose) {
        if (n_pinned < hp.n_layer) {
            size_t cache_bytes_total = 0;
            for (const auto & p : moe_pools)
                for (const auto & b : p.bufs) cache_bytes_total += b.size;
            const size_t est_total = vk.allocated + runtime_gpu + tok_bytes + sys_overhead;
            fprintf(stderr, "moe stream: %d/%d layers resident (%.2f GiB), %d layers streamed via %.2f GiB cache (%zu slots, %s%s, %s)\n",
                    n_pinned, hp.n_layer, pinned_moe_bytes / 1073741824.0, hp.n_layer - n_pinned,
                    cache_bytes_total / 1073741824.0, cache_slots_total,
                    (reader && reader->use_uring) ? "io_uring+" : "pool+",
                    use_direct_io ? "O_DIRECT" : "pread",
                    cache_lambda > 0.0f ? "LRFU" : "LRU");
            if (opts.mem_limit_bytes > 0) {
                fprintf(stderr, "memory budget: est total %.2f / %.2f GiB (model %.2f + kv %.2f + runtime %.2f + embd/sys %.2f GiB)\n",
                        est_total / 1073741824.0, opts.mem_limit_bytes / 1073741824.0,
                        vk.allocated / 1073741824.0, kv_bytes / 1073741824.0,
                        (runtime_gpu - kv_bytes) / 1073741824.0, (tok_bytes + sys_overhead) / 1073741824.0);
            }
        }
        fprintf(stderr, "model: %s, %.2f GiB on GPU, loaded in %.1f s\n", f.get_str("general.name").c_str(),
                gpu_bytes / 1073741824.0, now_s() - t0);
    }
}

void model::alloc_moe_pools() {
    for (auto & pool : moe_pools) {
        const size_t per_buf = std::max<size_t>(1, CHUNK_BYTES / pool.slot_bytes);
        pool.slots.clear();
        pool.slots.reserve(pool.n_slots);
        pool.slot_pending = std::make_unique<std::atomic<int>[]>(pool.n_slots);
        for (size_t i = 0; i < pool.n_slots; ++i) pool.slot_pending[i].store(0, std::memory_order_relaxed);
        for (size_t rem = pool.n_slots; rem > 0;) {
            const size_t take = std::min(rem, per_buf);
            const size_t bbytes = take * pool.slot_bytes;
            pool.bufs.push_back(vk.alloc(bbytes, "moe cache"));
            gpu_bytes += pool.bufs.back().size;
            auto & buf = pool.bufs.back();
            for (size_t s = 0; s < take; ++s) {
                const size_t off = s * pool.slot_bytes;
                moe_slot sl;
                sl.addr_gu = buf.addr + off;
                sl.host_gu = buf.host + off;
                sl.addr_dn = sl.addr_gu + pool.gu_bytes;
                sl.host_dn = sl.host_gu + pool.gu_bytes;
                pool.slots.push_back(sl);
            }
            rem -= take;
        }
    }
    for (auto & sl : streamed_layers)
        if (sl.pool_idx >= 0) std::fill(sl.slot_of.begin(), sl.slot_of.end(), -1);
}

void model::drop_page_cache(bool keep_tok_embd) const {
    const gguf_file & f = *file;
    const size_t pg = 4096;
    if (!keep_tok_embd || !tok_embd) {
        madvise(f.map, f.map_size, MADV_DONTNEED);
        posix_fadvise(f.fd, 0, (off_t) f.map_size, POSIX_FADV_DONTNEED);
        return;
    }
    const size_t off = (size_t) (tok_embd->data - f.map);
    const size_t lo = off & ~(pg - 1);
    const size_t hi = std::min(f.map_size, (off + tok_embd->nbytes + pg - 1) & ~(pg - 1));
    if (lo > 0) {
        madvise(f.map, lo, MADV_DONTNEED);
        posix_fadvise(f.fd, 0, (off_t) lo, POSIX_FADV_DONTNEED);
    }
    if (hi < f.map_size) {
        madvise(f.map + hi, f.map_size - hi, MADV_DONTNEED);
        posix_fadvise(f.fd, (off_t) hi, (off_t) (f.map_size - hi), POSIX_FADV_DONTNEED);
    }
    madvise(f.map + lo, hi - lo, MADV_WILLNEED);
}

void model::unload_experts(bool verbose) {
    if (!experts_loaded) return;
    drain_prefetch();
    vkDeviceWaitIdle(vk.dev);
    size_t freed = 0;
    for (auto & c : moe_chunks) {
        freed += c.buf.size;
        gpu_bytes -= c.used;
        vk.free(c.buf);
    }
    moe_chunks.clear();
    for (int il = 0; il < hp.n_layer; ++il) {
        if (!pinned_layers[il]) continue;
        layers[il].gate_up.q = layers[il].gate_up.s = layers[il].gate_up.h = 0;
        layers[il].down.q = layers[il].down.s = layers[il].down.h = 0;
    }
    for (auto & p : moe_pools) {
        for (auto & b : p.bufs) {
            freed += b.size;
            gpu_bytes -= b.size;
            vk.free(b);
        }
        p.bufs.clear();
        p.slots.clear();
        p.slot_pending.reset();
    }
    for (auto & sl : streamed_layers)
        if (sl.pool_idx >= 0) std::fill(sl.slot_of.begin(), sl.slot_of.end(), -1);
    experts_loaded = false;
    drop_page_cache(true);
    if (verbose) {
        fprintf(stderr, "[server] unloaded MoE experts (freed %.2f GiB, %.2f GiB remaining on GPU)\n",
                freed / 1073741824.0, vk.allocated / 1073741824.0);
    }
}

void model::reload_experts(bool verbose) {
    if (experts_loaded) return;
    const double t0 = now_s();
    // Pre-size moe_chunks tightly around pinned layers so there is zero wasted chunk slack
    std::vector<int> pin_list;
    std::vector<size_t> layer_sz(hp.n_layer, 0);
    for (int il = 0; il < hp.n_layer; ++il) {
        if (!pinned_layers[il]) continue;
        pin_list.push_back(il);
        const auto & lg = layers[il].gate_up;
        const auto & ld = layers[il].down;
        const size_t E = (size_t) hp.n_expert;
        layer_sz[il] = align256(lg.es_q * E) + align256(lg.es_s * E) + align256(lg.es_h * E) +
                       align256(ld.es_q * E) + align256(ld.es_s * E) + align256(ld.es_h * E);
    }
    size_t idx = 0;
    while (idx < pin_list.size()) {
        size_t bin_sz = 0;
        size_t j = idx;
        while (j < pin_list.size() && (bin_sz == 0 || bin_sz + layer_sz[pin_list[j]] <= CHUNK_BYTES)) {
            bin_sz += layer_sz[pin_list[j]];
            ++j;
        }
        moe_chunks.push_back({vk.alloc(bin_sz, "moe weights"), 0});
        for (size_t k = idx; k < j; ++k) {
            const int il = pin_list[k];
            auto & L = layers[il];
            const uint64_t esc_gu = L.gate_up.exp_scale;
            const uint64_t esc_dn = L.down.exp_scale;
            L.gate_up = upload_mat({moe_src_gu[il]}, false, false, true);
            L.down = upload_mat({moe_src_dn[il]}, false, false, true);
            L.gate_up.exp_scale = esc_gu;
            L.down.exp_scale = esc_dn;
        }
        idx = j;
    }
    alloc_moe_pools();
    drop_page_cache(true);
    experts_loaded = true;
    if (verbose) {
        fprintf(stderr, "[server] reloaded MoE experts (%.2f GiB on GPU) in %.2f s\n",
                vk.allocated / 1073741824.0, now_s() - t0);
    }
}

model::~model() {
    reader.reset();
    for (auto & c : chunks) vk.free(c.buf);
    for (auto & c : moe_chunks) vk.free(c.buf);
    for (auto & p : moe_pools)
        for (auto & b : p.bufs) vk.free(b);
    if (direct_fd >= 0) close(direct_fd);
}

void model::ensure_experts(int il, const uint32_t * unique_ids, int n_unique, const uint16_t * counts, int n_tok,
                           uint64_t * out_gu, uint64_t * out_dn) {
    if (n_unique <= 0) return;
    if (!experts_loaded) reload_experts(true);
    if (n_tok > 1) drain_prefetch();
    auto & sl = streamed_layers[il];
    auto & pool = moe_pools[sl.pool_idx];
    const auto & gu = layers[il].gate_up;
    const auto & dn = layers[il].down;
    const uint64_t tick = ++lru_tick;

    // Update exponentially decayed activation frequency (LRFU), scale-invariant across prefill and decode
    if (cache_lambda > 0.0f && n_tok > 0) {
        const float lam = cache_lambda;
        const float dec = (n_tok == 1) ? lam : powf(lam, (float) n_tok);
        const float add_scale = (n_tok == 1) ? 1.0f : (1.0f - dec) / ((float) n_tok * (1.0f - lam));
        const int E = (int) sl.freq.size();
        for (int e = 0; e < E; ++e) {
            sl.freq[e] = sl.freq[e] * dec + (float) counts[e] * add_scale;
        }
    }

    if (reader && reader->use_uring) reader->poll();

    struct miss_t { uint32_t e; int slot_idx; };
    miss_t misses[128];
    int n_miss = 0;
    std::atomic<int> * wait_ptrs[128];
    int n_wait = 0;

    // 1. Pin all hits (including already-completed or in-flight prefetches) first so they cannot be evicted
    for (int i = 0; i < n_unique; ++i) {
        const uint32_t e = unique_ids[i];
        const int s = sl.slot_of[e];
        if (s >= 0) {
            auto & slot = pool.slots[s];
            slot.last_use = tick;
            if (slot.prefetched) {
                slot.prefetched = false;
                moe_stats.prefetch_hits++;
            }
            out_gu[e] = slot.addr_gu;
            out_dn[e] = slot.addr_dn;
            moe_stats.hits++;
            if (pool.slot_pending[s].load(std::memory_order_acquire) > 0) {
                wait_ptrs[n_wait++] = &pool.slot_pending[s];
            }
        } else {
            misses[n_miss++] = {e, -1};
        }
    }
    if (n_miss == 0 && n_wait == 0) {
        gpu_pinned_tick = tick;
        return;
    }

    const double t0 = now_s();
    const uint64_t base_gu = (uint64_t) (sl.src_gu->data - file->map);
    const uint64_t base_dn = (uint64_t) (sl.src_dn->data - file->map);
    const size_t exp_gu_bytes = (size_t) sl.src_gu->ne[1] * row_bytes(sl.src_gu->type, sl.src_gu->ne[0]);
    const size_t exp_dn_bytes = (size_t) sl.src_dn->ne[1] * row_bytes(sl.src_dn->type, sl.src_dn->ne[0]);
    const bool raw_gu = is_raw_copy_type(gu.type, gu.raw_layout);
    const bool raw_dn = is_raw_copy_type(dn.type, dn.raw_layout);

    // 2. Evict lowest-priority ready slots (last_use < tick and slot_pending == 0) for each demand miss
    for (int i = 0; i < n_miss; ++i) {
        int best = -1;
        uint64_t best_t = UINT64_MAX;
        float best_score = 1e30f;
        for (size_t s = 0; s < pool.slots.size(); ++s) {
            const auto & cand = pool.slots[s];
            if (cand.last_use >= tick) continue;
            if (pool.slot_pending[s].load(std::memory_order_acquire) > 0) continue;
            if (cand.layer < 0) {
                best = (int) s;
                break;   // empty slot
            }
            if (cache_lambda > 0.0f) {
                const auto & csl = streamed_layers[cand.layer];
                const float score = csl.visit_weight * csl.freq[cand.expert];
                if (score < best_score || (score == best_score && cand.last_use < best_t)) {
                    best_score = score;
                    best_t = cand.last_use;
                    best = (int) s;
                }
            } else {
                if (cand.last_use < best_t) {
                    best_t = cand.last_use;
                    best = (int) s;
                }
            }
        }
        if (best < 0) {
            // Fallback: drain any straggler prefetches if every non-pinned slot happened to be in-flight
            drain_prefetch();
            for (size_t s = 0; s < pool.slots.size(); ++s) {
                if (pool.slots[s].last_use < tick) { best = (int) s; break; }
            }
            if (best < 0) die("moe cache exhausted (slots=%zu, need=%d)", pool.slots.size(), n_unique);
        }
        auto & slot = pool.slots[best];
        if (slot.layer >= 0) streamed_layers[slot.layer].slot_of[slot.expert] = -1;
        const uint32_t e = misses[i].e;
        slot.layer = il;
        slot.expert = (int) e;
        slot.last_use = tick;
        slot.prefetched = false;
        sl.slot_of[e] = best;
        out_gu[e] = slot.addr_gu;
        out_dn[e] = slot.addr_dn;
        misses[i].slot_idx = best;
        pool.slot_pending[best].store(2, std::memory_order_relaxed);
        wait_ptrs[n_wait++] = &pool.slot_pending[best];
    }

    // 3. Submit demand misses at top priority & wait ONLY for this layer's needed slots
    uring_reader::io_job jobs[256];
    int nj = 0;
    for (int i = 0; i < n_miss; ++i) {
        const auto & m = misses[i];
        auto & slot = pool.slots[m.slot_idx];
        std::atomic<int> * cnt = &pool.slot_pending[m.slot_idx];
        {
            auto & j = jobs[nj++];
            j.file_off = base_gu + (uint64_t) m.e * exp_gu_bytes;
            j.nbytes = exp_gu_bytes;
            j.tensor = sl.src_gu;
            j.blk_row = gu.blk_row;
            j.dst_q = slot.host_gu;
            j.dst_s = slot.host_gu + gu.es_q;
            j.dst_h = slot.host_gu + gu.es_q + gu.es_s;
            j.raw_copy = raw_gu;
            j.pending_counter = cnt;
        }
        {
            auto & j = jobs[nj++];
            j.file_off = base_dn + (uint64_t) m.e * exp_dn_bytes;
            j.nbytes = exp_dn_bytes;
            j.tensor = sl.src_dn;
            j.blk_row = dn.blk_row;
            j.dst_q = slot.host_dn;
            j.dst_s = slot.host_dn + dn.es_q;
            j.dst_h = slot.host_dn + dn.es_q + dn.es_s;
            j.raw_copy = raw_dn;
            j.pending_counter = cnt;
        }
    }
    double batch_io = 0.0, batch_rep = 0.0;
    if (reader->use_uring) {
        if (nj > 0) reader->enqueue(jobs, nj, false);
        reader->wait_for(wait_ptrs, n_wait, batch_io, batch_rep);
    } else {
        reader->run_batch_fallback(jobs, nj, batch_io, batch_rep);
    }

    gpu_pinned_tick = tick;
    moe_stats.misses += (uint64_t) n_miss;
    moe_stats.bytes_streamed += (uint64_t) n_miss * pool.slot_bytes;
    moe_stats.bytes_io += (uint64_t) n_miss * (exp_gu_bytes + exp_dn_bytes);
    moe_stats.io_s += batch_io;
    moe_stats.repack_s += batch_rep;
    moe_stats.stream_s += now_s() - t0;
}

void model::prefetch_experts(int il, const uint32_t * pred_ids, int n_pred, int max_prefetch) {
    if (max_prefetch <= 0 || n_pred <= 0 || !experts_loaded || !reader || !reader->use_uring) return;
    if (il < 0 || il >= (int) streamed_layers.size() || streamed_layers[il].pool_idx < 0) return;
    auto & sl = streamed_layers[il];
    auto & pool = moe_pools[sl.pool_idx];
    const auto & gu = layers[il].gate_up;
    const auto & dn = layers[il].down;
    reader->poll();

    const uint64_t base_gu = (uint64_t) (sl.src_gu->data - file->map);
    const uint64_t base_dn = (uint64_t) (sl.src_dn->data - file->map);
    const size_t exp_gu_bytes = (size_t) sl.src_gu->ne[1] * row_bytes(sl.src_gu->type, sl.src_gu->ne[0]);
    const size_t exp_dn_bytes = (size_t) sl.src_dn->ne[1] * row_bytes(sl.src_dn->type, sl.src_dn->ne[0]);
    const bool raw_gu = is_raw_copy_type(gu.type, gu.raw_layout);
    const bool raw_dn = is_raw_copy_type(dn.type, dn.raw_layout);

    uring_reader::io_job jobs[32];
    int nj = 0, n_iss = 0;
    const int cap = std::min(max_prefetch, 16);
    const uint64_t pin = gpu_pinned_tick;

    for (int i = 0; i < n_pred && n_iss < cap; ++i) {
        const uint32_t e = pred_ids[i];
        if (e >= (uint32_t) hp.n_expert || sl.slot_of[e] >= 0) continue;

        int best = -1;
        uint64_t best_t = UINT64_MAX;
        float best_score = 1e30f;
        for (size_t s = 0; s < pool.slots.size(); ++s) {
            const auto & cand = pool.slots[s];
            if (pin > 0 && cand.last_use >= pin) continue;   // currently read by GPU
            if (pool.slot_pending[s].load(std::memory_order_acquire) > 0) continue;
            if (cand.layer < 0) {
                best = (int) s;
                break;
            }
            if (cache_lambda > 0.0f) {
                const auto & csl = streamed_layers[cand.layer];
                const float score = csl.visit_weight * csl.freq[cand.expert];
                if (score < best_score || (score == best_score && cand.last_use < best_t)) {
                    best_score = score;
                    best_t = cand.last_use;
                    best = (int) s;
                }
            } else {
                if (cand.last_use < best_t) {
                    best_t = cand.last_use;
                    best = (int) s;
                }
            }
        }
        if (best < 0) break;

        auto & slot = pool.slots[best];
        if (slot.layer >= 0) streamed_layers[slot.layer].slot_of[slot.expert] = -1;
        slot.layer = il;
        slot.expert = (int) e;
        slot.last_use = pin > 0 ? pin - 1 : lru_tick;
        slot.prefetched = true;
        sl.slot_of[e] = best;
        pool.slot_pending[best].store(2, std::memory_order_relaxed);
        std::atomic<int> * cnt = &pool.slot_pending[best];
        {
            auto & j = jobs[nj++];
            j.file_off = base_gu + (uint64_t) e * exp_gu_bytes;
            j.nbytes = exp_gu_bytes;
            j.tensor = sl.src_gu;
            j.blk_row = gu.blk_row;
            j.dst_q = slot.host_gu;
            j.dst_s = slot.host_gu + gu.es_q;
            j.dst_h = slot.host_gu + gu.es_q + gu.es_s;
            j.raw_copy = raw_gu;
            j.pending_counter = cnt;
        }
        {
            auto & j = jobs[nj++];
            j.file_off = base_dn + (uint64_t) e * exp_dn_bytes;
            j.nbytes = exp_dn_bytes;
            j.tensor = sl.src_dn;
            j.blk_row = dn.blk_row;
            j.dst_q = slot.host_dn;
            j.dst_s = slot.host_dn + dn.es_q;
            j.dst_h = slot.host_dn + dn.es_q + dn.es_s;
            j.raw_copy = raw_dn;
            j.pending_counter = cnt;
        }
        ++n_iss;
    }
    if (n_iss > 0) {
        reader->enqueue(jobs, nj, true);
        moe_stats.prefetch_issued += (uint64_t) n_iss;
        moe_stats.bytes_streamed += (uint64_t) n_iss * pool.slot_bytes;
        moe_stats.bytes_io += (uint64_t) n_iss * (exp_gu_bytes + exp_dn_bytes);
    }
}

void model::poll_prefetch() {
    if (reader) reader->poll();
}

bool model::has_active_prefetch() const {
    return reader && reader->has_active_io();
}

void model::drain_prefetch() {
    if (reader) reader->drain_all();
}

void model::embed(int32_t id, float * out) const {
    const size_t rb = row_bytes(tok_embd->type, tok_embd->ne[0]);
    dequant_row(tok_embd->type, tok_embd->data + (size_t) id * rb, out, hp.n_embd);
    double ss = 0;
    for (int i = 0; i < hp.n_embd; ++i) ss += (double) out[i] * out[i];
    const float inv = 1.0f / sqrtf((float) (ss / hp.n_embd) + hp.eps);
    for (int i = 0; i < hp.n_embd; ++i) out[i] = out[i] * inv * tok_norm[i];
}
