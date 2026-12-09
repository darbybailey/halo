// cetris_core.c (v2)
// 16-thread pthreads:
//   1. Parallel Arrow UTF-8 -> delimited bytearray scatter (for gigatoken BytesSource)
//   2. Parallel u32->i32 EOS appender (tokenization track)
//   3. Two-phase parallel 2-level bitset BFD packer (zero per-block mallocs, parallel scatter)
// Compile: gcc -O2 -pthread -shared -fPIC cetris_core.c -o libcetris.so

#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sys/mman.h>

static inline void hint_hugepage(void *ptr, size_t len) {
#ifdef MADV_HUGEPAGE
    if (len >= (2ULL << 20)) {
        uintptr_t start = ((uintptr_t)ptr + 4095ULL) & ~4095ULL;
        uintptr_t end   = ((uintptr_t)ptr + len) & ~4095ULL;
        if (end > start) {
            madvise((void *)start, (size_t)(end - start), MADV_HUGEPAGE);
        }
    }
#else
    (void)ptr; (void)len;
#endif
}

typedef struct {
    int32_t len;
    int32_t orig_row;
    int32_t orig_len;
} DocItem;

static inline void bs_add(uint64_t *L0, uint64_t L1[64], int32_t s) {
    int32_t w = s >> 6;
    L1[w] |= (1ULL << (s & 63));
    *L0 |= (1ULL << w);
}

static inline void bs_remove(uint64_t *L0, uint64_t L1[64], int32_t s) {
    int32_t w = s >> 6;
    L1[w] &= ~(1ULL << (s & 63));
    if (L1[w] == 0) *L0 &= ~(1ULL << w);
}

static inline int32_t bs_search(uint64_t L0, const uint64_t L1[64], int32_t length, int32_t seq_length) {
    if (length >= seq_length) return seq_length;
    int32_t w = length >> 6;
    uint64_t m = L1[w] & (~0ULL << (length & 63));
    if (m) return (w << 6) | __builtin_ctzll(m);
    if (w < 63) {
        uint64_t hi = L0 & (~0ULL << (w + 1));
        if (hi) {
            int32_t w2 = __builtin_ctzll(hi);
            return (w2 << 6) | __builtin_ctzll(L1[w2]);
        }
    }
    return seq_length;
}

// ============================================================================
// 1. Parallel Arrow UTF-8 -> delimited bytearray scatter (BytesSource)
// ============================================================================

typedef struct {
    const uint8_t *data;
    const void    *offsets;    // int32_t* if is_large == 0, int64_t* if is_large == 1
    int64_t        offset;     // chunk.offset
    int64_t        length;     // len(chunk)
    int32_t        is_large;   // 0 = pa.string(), 1 = pa.large_string()
} ArrowStrChunk;

int64_t cetris_measure_arrow_strings(
    const ArrowStrChunk *chunks,
    int32_t              num_chunks,
    int64_t             *out_total_rows,
    int64_t             *out_empty_rows
) {
    if (!chunks && num_chunks > 0) return -1;
    int64_t total_rows = 0;
    int64_t total_bytes = 0;
    int64_t empty_rows = 0;

    for (int32_t c = 0; c < num_chunks; c++) {
        int64_t n = chunks[c].length;
        if (n <= 0) continue;
        int64_t off = chunks[c].offset;
        if (chunks[c].is_large) {
            const int64_t *offs = (const int64_t *)chunks[c].offsets;
            total_bytes += (offs[off + n] - offs[off]);
            for (int64_t i = 0; i < n; i++) {
                if (offs[off + i + 1] == offs[off + i]) empty_rows++;
            }
        } else {
            const int32_t *offs = (const int32_t *)chunks[c].offsets;
            total_bytes += (int64_t)(offs[off + n] - offs[off]);
            for (int64_t i = 0; i < n; i++) {
                if (offs[off + i + 1] == offs[off + i]) empty_rows++;
            }
        }
        total_rows += n;
    }

    if (out_total_rows) *out_total_rows = total_rows;
    if (out_empty_rows) *out_empty_rows = empty_rows;
    return total_bytes + (total_rows > 0 ? (total_rows - 1) : 0);
}

typedef struct {
    const ArrowStrChunk *chunks;
    int32_t              num_chunks;
    const int64_t       *chunk_row_starts;
    const int64_t       *chunk_byte_starts;
    uint8_t             *dst;
    uint8_t              sep;
    int64_t              total_rows;
    int                  tid;
    int                  num_threads;
} ScatterStrArgs;

static void *scatter_str_worker(void *arg) {
    ScatterStrArgs *a = (ScatterStrArgs *)arg;
    int64_t r_start = (a->total_rows * a->tid) / a->num_threads;
    int64_t r_end   = (a->total_rows * (a->tid + 1)) / a->num_threads;
    if (r_start >= r_end) return NULL;

    // Locate starting chunk
    int32_t c = 0;
    while (c + 1 < a->num_chunks && a->chunk_row_starts[c + 1] <= r_start) c++;

    for (; c < a->num_chunks; c++) {
        int64_t c_row0 = a->chunk_row_starts[c];
        int64_t c_len  = a->chunks[c].length;
        if (c_row0 >= r_end) break;
        if (c_len <= 0) continue;

        int64_t i0 = r_start > c_row0 ? (r_start - c_row0) : 0;
        int64_t i1 = r_end < (c_row0 + c_len) ? (r_end - c_row0) : c_len;
        if (i0 >= i1) continue;

        int64_t off = a->chunks[c].offset;
        const uint8_t *data = a->chunks[c].data;

        if (a->chunks[c].is_large) {
            const int64_t *offs = (const int64_t *)a->chunks[c].offsets;
            int64_t base_byte = offs[off];
            int64_t cursor = a->chunk_byte_starts[c] + (offs[off + i0] - base_byte) + (c_row0 + i0);
            for (int64_t i = i0; i < i1; i++) {
                int64_t global_r = c_row0 + i;
                if (global_r > 0) a->dst[cursor - 1] = a->sep;
                int64_t s = offs[off + i];
                int64_t len = offs[off + i + 1] - s;
                if (len > 0) {
                    memcpy(a->dst + cursor, data + s, (size_t)len);
                    cursor += len;
                }
                cursor += 1; // reserve sep slot for next row
            }
        } else {
            const int32_t *offs = (const int32_t *)a->chunks[c].offsets;
            int64_t base_byte = (int64_t)offs[off];
            int64_t cursor = a->chunk_byte_starts[c] + ((int64_t)offs[off + i0] - base_byte) + (c_row0 + i0);
            for (int64_t i = i0; i < i1; i++) {
                int64_t global_r = c_row0 + i;
                if (global_r > 0) a->dst[cursor - 1] = a->sep;
                int64_t s = (int64_t)offs[off + i];
                int64_t len = (int64_t)offs[off + i + 1] - s;
                if (len > 0) {
                    memcpy(a->dst + cursor, data + s, (size_t)len);
                    cursor += len;
                }
                cursor += 1;
            }
        }
    }
    return NULL;
}

int cetris_scatter_arrow_strings_mt(
    const ArrowStrChunk *chunks,
    int32_t              num_chunks,
    uint8_t             *dst,
    int64_t              dst_len,
    uint8_t              sep,
    int32_t              num_threads
) {
    if (!dst || (!chunks && num_chunks > 0) || dst_len < 0) return -1;
    if (dst_len == 0 || num_chunks == 0) return 0;

    hint_hugepage(dst, (size_t)dst_len);

    int64_t *chunk_row_starts  = (int64_t *)malloc((size_t)(num_chunks + 1) * sizeof(int64_t));
    int64_t *chunk_byte_starts = (int64_t *)malloc((size_t)(num_chunks + 1) * sizeof(int64_t));
    if (!chunk_row_starts || !chunk_byte_starts) {
        free(chunk_row_starts); free(chunk_byte_starts);
        return -2;
    }

    int64_t total_rows = 0;
    int64_t total_bytes = 0;
    for (int32_t c = 0; c < num_chunks; c++) {
        chunk_row_starts[c] = total_rows;
        chunk_byte_starts[c] = total_bytes;
        int64_t n = chunks[c].length;
        if (n > 0) {
            int64_t off = chunks[c].offset;
            if (chunks[c].is_large) {
                const int64_t *offs = (const int64_t *)chunks[c].offsets;
                total_bytes += (offs[off + n] - offs[off]);
            } else {
                const int32_t *offs = (const int32_t *)chunks[c].offsets;
                total_bytes += (int64_t)(offs[off + n] - offs[off]);
            }
            total_rows += n;
        }
    }
    chunk_row_starts[num_chunks] = total_rows;
    chunk_byte_starts[num_chunks] = total_bytes;

    if (num_threads < 1) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    if (total_rows < 2048) num_threads = 1;

    pthread_t threads[64];
    ScatterStrArgs args[64];
    for (int t = 0; t < num_threads; t++) {
        args[t] = (ScatterStrArgs){
            .chunks = chunks,
            .num_chunks = num_chunks,
            .chunk_row_starts = chunk_row_starts,
            .chunk_byte_starts = chunk_byte_starts,
            .dst = dst,
            .sep = sep,
            .total_rows = total_rows,
            .tid = t,
            .num_threads = num_threads,
        };
        if (num_threads == 1) {
            scatter_str_worker(&args[0]);
        } else {
            pthread_create(&threads[t], NULL, scatter_str_worker, &args[t]);
        }
    }
    if (num_threads > 1) {
        for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);
    }

    free(chunk_row_starts);
    free(chunk_byte_starts);
    return 0;
}

// ============================================================================
// 2. Parallel EOS Appender (Tokenization Track): u32/i64 -> i32/i64
// ============================================================================

typedef struct {
    const uint32_t *in_values;
    const int64_t  *in_offsets;
    int32_t        *out_values;
    int64_t        *out_offsets;
    int64_t         num_rows;
    int32_t         eos_id;
    int             append_eos;
    int             tid;
    int             num_threads;
} EosWorkerArgs;

static void *eos_worker(void *arg) {
    EosWorkerArgs *a = (EosWorkerArgs *)arg;
    int64_t start = (a->num_rows * a->tid) / a->num_threads;
    int64_t end   = (a->num_rows * (a->tid + 1)) / a->num_threads;
    int64_t extra = a->append_eos ? 1 : 0;

    for (int64_t r = start; r < end; r++) {
        int64_t s = a->in_offsets[r];
        int64_t e = a->in_offsets[r + 1];
        int64_t len = e - s;
        int64_t dst = s + (a->append_eos ? r : 0);
        if (len > 0) {
            memcpy(a->out_values + dst, a->in_values + s, (size_t)len * sizeof(int32_t));
        }
        if (a->append_eos) {
            a->out_values[dst + len] = a->eos_id;
        }
        a->out_offsets[r + 1] = dst + len + extra;
    }
    return NULL;
}

int cetris_append_eos_u32_to_i32_mt(
    const uint32_t *in_values,
    const int64_t  *in_offsets,
    int64_t         num_rows,
    int32_t         eos_id,
    int32_t         append_eos,
    int32_t         num_threads,
    int32_t        *out_values,
    int64_t        *out_offsets
) {
    if (!in_offsets || !out_offsets || num_rows < 0) return -1;
    out_offsets[0] = 0;
    if (num_rows == 0) return 0;
    if (!in_values || !out_values) return -1;

    int64_t total_out = in_offsets[num_rows] + (append_eos ? num_rows : 0);
    hint_hugepage(out_values, (size_t)total_out * sizeof(int32_t));

    if (num_threads < 1) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    if (num_rows < 2048) num_threads = 1;

    pthread_t threads[64];
    EosWorkerArgs args[64];
    for (int t = 0; t < num_threads; t++) {
        args[t] = (EosWorkerArgs){
            .in_values = in_values,
            .in_offsets = in_offsets,
            .out_values = out_values,
            .out_offsets = out_offsets,
            .num_rows = num_rows,
            .eos_id = eos_id,
            .append_eos = append_eos ? 1 : 0,
            .tid = t,
            .num_threads = num_threads,
        };
        if (num_threads == 1) {
            eos_worker(&args[0]);
        } else {
            pthread_create(&threads[t], NULL, eos_worker, &args[t]);
        }
    }
    if (num_threads > 1) {
        for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);
    }
    return 0;
}

// ============================================================================
// 3. Two-Phase Parallel BFD Packer (Zero per-block mallocs, parallel scatter)
// ============================================================================

typedef struct {
    DocItem sorted[2048];
    int32_t bin_doc_head[2048];
    int32_t doc_next_in_bin[2048];
    int32_t num_bins;
    int64_t num_tokens;
    int32_t num_docs;
    int64_t tok_base;
    int64_t bin_base;
    int64_t doc_base;
} BlockPlan;

typedef struct {
    int32_t *out_values;
    int64_t *out_offsets;
    int32_t *out_seq_lengths;
    int32_t *out_seq_offsets;
    int64_t  out_num_bins;
    int64_t  out_num_tokens;
    int64_t  out_num_docs;
} CetrisPackFullResult;

typedef struct {
    const uint32_t       *in_values;
    const int64_t        *in_offsets;
    int64_t               num_rows;
    int32_t               batch_rows;
    int32_t               seq_length;
    int32_t               eos_id;
    int                   append_eos;
    int32_t               num_blocks;
    int32_t               next_block;
    BlockPlan            *plans;
    CetrisPackFullResult *out;
} PackPoolV2;

static void plan_one_block(
    const int64_t *in_offsets,
    int64_t        row_start,
    int32_t        n_rows,
    int32_t        seq_length,
    int            append_eos,
    BlockPlan     *bp
) {
    int32_t counts[4097];
    int32_t pos[4097];
    int32_t bucket_head[4097];
    int32_t bucket_tail[4097];
    int32_t bin_next_in_bucket[2048];
    int32_t bin_doc_tail[2048];

    memset(counts, 0, (size_t)(seq_length + 1) * sizeof(int32_t));

    int32_t non_empty = 0;
    int64_t total_toks = 0;
    for (int32_t r = 0; r < n_rows; r++) {
        int64_t orig_len = in_offsets[row_start + r + 1] - in_offsets[row_start + r];
        int64_t raw_len = orig_len + (append_eos ? 1 : 0);
        if (raw_len <= 0) continue;
        int32_t eff_len = raw_len > seq_length ? seq_length : (int32_t)raw_len;
        counts[eff_len]++;
        non_empty++;
        total_toks += eff_len;
    }

    if (non_empty == 0) {
        bp->num_bins = 0;
        bp->num_tokens = 0;
        bp->num_docs = 0;
        return;
    }

    int32_t acc = 0;
    for (int32_t len = seq_length; len >= 1; len--) {
        pos[len] = acc;
        acc += counts[len];
    }
    for (int32_t r = 0; r < n_rows; r++) {
        int64_t orig_len = in_offsets[row_start + r + 1] - in_offsets[row_start + r];
        int64_t raw_len = orig_len + (append_eos ? 1 : 0);
        if (raw_len <= 0) continue;
        int32_t eff_len = raw_len > seq_length ? seq_length : (int32_t)raw_len;
        int32_t idx = pos[eff_len]++;
        bp->sorted[idx].len = eff_len;
        bp->sorted[idx].orig_row = r;
        bp->sorted[idx].orig_len = (int32_t)(orig_len > seq_length ? seq_length : orig_len);
    }

    uint64_t L0 = 0;
    uint64_t L1[64];
    memset(L1, 0, sizeof(L1));
    memset(bucket_head, -1, (size_t)(seq_length + 1) * sizeof(int32_t));
    memset(bucket_tail, -1, (size_t)(seq_length + 1) * sizeof(int32_t));

    int32_t num_bins = 0;
    for (int32_t i = 0; i < non_empty; i++) {
        int32_t length = bp->sorted[i].len;
        int32_t space = bs_search(L0, L1, length, seq_length);
        int32_t b;

        if (space < seq_length) {
            b = bucket_head[space];
            bucket_head[space] = bin_next_in_bucket[b];
            if (bucket_head[space] == -1) {
                bucket_tail[space] = -1;
                bs_remove(&L0, L1, space);
            }
            bin_next_in_bucket[b] = -1;
        } else {
            b = num_bins++;
            bp->bin_doc_head[b] = -1;
            bin_doc_tail[b] = -1;
            bin_next_in_bucket[b] = -1;
        }

        bp->doc_next_in_bin[i] = -1;
        if (bin_doc_tail[b] == -1) {
            bp->bin_doc_head[b] = i;
            bin_doc_tail[b] = i;
        } else {
            bp->doc_next_in_bin[bin_doc_tail[b]] = i;
            bin_doc_tail[b] = i;
        }

        int32_t rem = space - length;
        if (rem > 0) {
            bin_next_in_bucket[b] = -1;
            if (bucket_tail[rem] == -1) {
                bucket_head[rem] = b;
                bucket_tail[rem] = b;
                bs_add(&L0, L1, rem);
            } else {
                bin_next_in_bucket[bucket_tail[rem]] = b;
                bucket_tail[rem] = b;
            }
        }
    }

    bp->num_bins = num_bins;
    bp->num_tokens = total_toks;
    bp->num_docs = non_empty;
}

static void *phase1_plan_worker(void *arg) {
    PackPoolV2 *pool = (PackPoolV2 *)arg;
    for (;;) {
        int32_t blk = __atomic_fetch_add(&pool->next_block, 1, __ATOMIC_RELAXED);
        if (blk >= pool->num_blocks) break;
        int64_t row_start = (int64_t)blk * pool->batch_rows;
        int64_t rem = pool->num_rows - row_start;
        int32_t n_rows = rem > pool->batch_rows ? pool->batch_rows : (int32_t)rem;
        plan_one_block(pool->in_offsets, row_start, n_rows, pool->seq_length, pool->append_eos, &pool->plans[blk]);
    }
    return NULL;
}

static void *phase2_scatter_worker(void *arg) {
    PackPoolV2 *pool = (PackPoolV2 *)arg;
    CetrisPackFullResult *out = pool->out;
    for (;;) {
        int32_t blk = __atomic_fetch_add(&pool->next_block, 1, __ATOMIC_RELAXED);
        if (blk >= pool->num_blocks) break;
        BlockPlan *bp = &pool->plans[blk];
        if (bp->num_bins == 0) continue;

        int64_t row_start = (int64_t)blk * pool->batch_rows;
        int64_t tok_cursor = bp->tok_base;
        int64_t doc_cursor = bp->doc_base;
        int64_t bin_base   = bp->bin_base;

        for (int32_t b = 0; b < bp->num_bins; b++) {
            for (int32_t i = bp->bin_doc_head[b]; i != -1; i = bp->doc_next_in_bin[i]) {
                int32_t r = bp->sorted[i].orig_row;
                int32_t eff_len = bp->sorted[i].len;
                int32_t copy_len = bp->sorted[i].orig_len;
                int64_t src_off = pool->in_offsets[row_start + r];
                if (copy_len > 0) {
                    memcpy(out->out_values + tok_cursor, pool->in_values + src_off, (size_t)copy_len * sizeof(int32_t));
                }
                if (pool->append_eos && copy_len < eff_len) {
                    out->out_values[tok_cursor + copy_len] = pool->eos_id;
                }
                tok_cursor += eff_len;
                out->out_seq_lengths[doc_cursor++] = eff_len;
            }
            out->out_offsets[bin_base + b + 1] = tok_cursor;
            out->out_seq_offsets[bin_base + b + 1] = (int32_t)doc_cursor;
        }
    }
    return NULL;
}

int cetris_pack_bfd_u32_to_i32_mt(
    const uint32_t *in_values,
    const int64_t  *in_offsets,
    int64_t         num_rows,
    int32_t         batch_rows,
    int32_t         seq_length,
    int32_t         eos_id,
    int32_t         append_eos,
    int32_t         num_threads,
    CetrisPackFullResult *out
) {
    if (!out || seq_length <= 0 || seq_length > 4096 || batch_rows <= 0 || batch_rows > 2048 || num_rows < 0)
        return -1;

    out->out_num_bins = 0;
    out->out_num_tokens = 0;
    out->out_num_docs = 0;
    out->out_offsets[0] = 0;
    out->out_seq_offsets[0] = 0;
    if (num_rows == 0) return 0;
    if (!in_values || !in_offsets) return -1;

    int32_t num_blocks = (int32_t)((num_rows + batch_rows - 1) / batch_rows);
    BlockPlan *plans = (BlockPlan *)malloc((size_t)num_blocks * sizeof(BlockPlan));
    if (!plans) return -2;

    if (num_threads < 1) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    if (num_blocks < num_threads) num_threads = num_blocks;

    PackPoolV2 pool = {
        .in_values = in_values,
        .in_offsets = in_offsets,
        .num_rows = num_rows,
        .batch_rows = batch_rows,
        .seq_length = seq_length,
        .eos_id = eos_id,
        .append_eos = append_eos ? 1 : 0,
        .num_blocks = num_blocks,
        .next_block = 0,
        .plans = plans,
        .out = out,
    };

    pthread_t threads[64];

    // Phase 1: Metadata-only parallel BFD planning
    if (num_threads == 1) {
        phase1_plan_worker(&pool);
    } else {
        for (int t = 0; t < num_threads; t++) pthread_create(&threads[t], NULL, phase1_plan_worker, &pool);
        for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);
    }

    // Prefix sum (main thread, < 0.001 ms)
    int64_t bin_cursor = 0, tok_cursor = 0, doc_cursor = 0;
    for (int32_t blk = 0; blk < num_blocks; blk++) {
        plans[blk].bin_base = bin_cursor;
        plans[blk].tok_base = tok_cursor;
        plans[blk].doc_base = doc_cursor;
        bin_cursor += plans[blk].num_bins;
        tok_cursor += plans[blk].num_tokens;
        doc_cursor += plans[blk].num_docs;
    }

    hint_hugepage(out->out_values, (size_t)tok_cursor * sizeof(int32_t));

    // Phase 2: Direct 16-thread parallel scatter into output buffers
    pool.next_block = 0;
    if (num_threads == 1) {
        phase2_scatter_worker(&pool);
    } else {
        for (int t = 0; t < num_threads; t++) pthread_create(&threads[t], NULL, phase2_scatter_worker, &pool);
        for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);
    }

    free(plans);
    out->out_num_bins = bin_cursor;
    out->out_num_tokens = tok_cursor;
    out->out_num_docs = doc_cursor;
    return 0;
}
