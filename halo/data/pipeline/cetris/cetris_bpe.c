#ifdef __AVX2__
typedef char          v32qi  __attribute__((vector_size(32)));
typedef signed char   v32si8 __attribute__((vector_size(32)));
typedef short         v16hi  __attribute__((vector_size(32)));
static inline v32qi v32_set1(char c) {
    return (v32qi){
        c,c,c,c,c,c,c,c, c,c,c,c,c,c,c,c,
        c,c,c,c,c,c,c,c, c,c,c,c,c,c,c,c
    };
}
static inline v32si8 v32s_set1(signed char c) {
    return (v32si8){
        c,c,c,c,c,c,c,c, c,c,c,c,c,c,c,c,
        c,c,c,c,c,c,c,c, c,c,c,c,c,c,c,c
    };
}
#endif
#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>

/* Autotuner-converged equilibrium defaults (override via -D for re-tuning) */
#ifndef HASH_MODE
#define HASH_MODE 2
#endif
#ifndef PCACHE_BITS
#define PCACHE_BITS 15
#endif
#ifndef FAST_EQ
#define FAST_EQ 0
#endif
#ifndef PCACHE_STORE_DIRECT
#define PCACHE_STORE_DIRECT 0
#endif
#ifndef PREFETCH_DIRECT
#define PREFETCH_DIRECT 0
#endif
#ifndef ENABLE_STATS
#define ENABLE_STATS 0
#endif

/* v15.0: zero <nmmintrin.h> (uses direct __builtin_ia32_crc32*) */

#define PRETOK_QWEN3  0u
#define PRETOK_O200K  1u
#define PRETOK_TEKKEN 2u
#define PRETOK_GEMMA4 3u

#define UCAT_BYTES 557056u

#if !defined(CETRIS_TU_BUILD) && !defined(CETRIS_TU_QWEN) && !defined(CETRIS_TU_O200K) && !defined(CETRIS_TU_GEMMA) && !defined(CETRIS_TU_CORE)
#define CETRIS_TU_BUILD 1
#define CETRIS_TU_QWEN 1
#define CETRIS_TU_O200K 1
#define CETRIS_TU_GEMMA 1
#define CETRIS_TU_CORE 1
#endif

typedef struct {
    uint64_t key;
    uint32_t rank;
    uint32_t merged;
} MergeEntry;

typedef struct {
    uint8_t  bytes[11];
    uint8_t  len;      /* 0 = empty, 2..11 = occupied */
    uint32_t tok_id;
} Direct11Entry; /* exact 16 bytes */

typedef struct {
    uint32_t hash;
    uint32_t off;
    uint32_t len;      /* 0 = empty */
    uint32_t tok_id;
} DirectLongEntry; /* exact 16 bytes */

typedef struct {
    uint32_t id;
    uint32_t len;
    char text[56];
} SpecialEntry;

#if PCACHE_BITS > 0
#define PCACHE_SIZE (1u << PCACHE_BITS)
#define PCACHE_MASK (PCACHE_SIZE - 1u)
#endif

#define CETRIS_MERGE_SAFE_BIT 0x80000000u
#define CETRIS_MERGE_ID_MASK  0x7FFFFFFFu

typedef struct {
    uint32_t hash;
    uint32_t toks[2];
    uint8_t  len;
    uint8_t  n_toks;
    uint8_t  bytes[18];
} PieceCacheEntry; /* exact 32 bytes */

static inline int cetris_eq_short(const uint8_t *a, const uint8_t *b, size_t n) {
    if (n >= 8) {
        uint64_t x0, y0, x1, y1;
        memcpy(&x0, a, 8); memcpy(&y0, b, 8);
        memcpy(&x1, a + n - 8, 8); memcpy(&y1, b + n - 8, 8);
        if (((x0 ^ y0) | (x1 ^ y1)) != 0) return 0;
        if (n <= 16) return 1;
        uint32_t xm, ym;
        memcpy(&xm, a + 8, 4); memcpy(&ym, b + 8, 4);
        return xm == ym;
    }
    if (n >= 4) {
        uint32_t x0, y0, x1, y1;
        memcpy(&x0, a, 4); memcpy(&y0, b, 4);
        memcpy(&x1, a + n - 4, 4); memcpy(&y1, b + n - 4, 4);
        return ((x0 ^ y0) | (x1 ^ y1)) == 0;
    }
    if (n == 3) return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
    if (n == 2) return a[0] == b[0] && a[1] == b[1];
    return n == 0 || a[0] == b[0];
}

#define GEMMA_PCACHE_SIZE (1u << 14)
#define GEMMA_PCACHE_MASK (GEMMA_PCACHE_SIZE - 1u)
typedef struct {
    uint32_t hash;
    uint32_t toks[6];
    uint8_t  len;
    uint8_t  n_toks;
    uint8_t  bytes[34];
} GemmaPcacheEntry; /* exact 64 bytes (1 cache line) */

typedef struct {
    uint64_t key;    /* ((uint64_t)rank << 32) | (uint32_t)pos */
    uint32_t merged;
    uint32_t right;
    uint32_t ver_i;
    uint32_t ver_j;
} HeapItem;

typedef struct {
    uint32_t *ids;
    int32_t  *prev;
    int32_t  *next;
    uint8_t  *alive;
    uint32_t *ver;
    size_t    cap;
    HeapItem *heap;
    size_t    hcap;
} GemmaScratch;

typedef struct {
    uint32_t magic;        /* 0x43425045 ("CBPE") */
    uint32_t version;      /* 7 */
    uint32_t ht_mask;
    uint32_t n_special;
    uint32_t direct_mask;
    uint32_t hash_mode;
    uint32_t vocab_size;
    uint32_t pretok_mode;  /* 0=Qwen3, 1=o200k, 2=Tekken, 3=Gemma4 */
    uint32_t ignore_merges;
    uint32_t long_mask;
    uint32_t long_pool_bytes;
    uint32_t n_sp_triggers;
    uint8_t  sp_triggers[8];
    uint32_t has_bmp_table;
    uint32_t pad;
} BpeHeader; /* exact 64 bytes */

typedef struct CetrisBpe {
    void *map_base;
    size_t map_size;
    const uint32_t *byte_to_id;
    const uint32_t *bmp_to_id;
    const uint8_t *ucat;
    const MergeEntry *ht;
    uint32_t ht_mask;
    const Direct11Entry *direct_ht;
    uint32_t direct_mask;
    const DirectLongEntry *long_ht;
    uint32_t long_mask;
    const uint8_t *long_pool;
    const uint32_t *sp_bucket_off;
    const SpecialEntry *specials;
    uint32_t n_special;
    uint32_t n_sp_triggers;
    uint8_t  sp_triggers[8];
    uint8_t  sp_first_bitmap[256];
    uint8_t  sp_lo_lut[16];
    uint8_t  sp_hi_lut[16];
    uint32_t vocab_size;
    uint32_t pretok_mode;
    uint32_t ignore_merges;
    PieceCacheEntry **pcaches;
    GemmaScratch **gemma_scratches;
    GemmaPcacheEntry **gemma_pcaches;
} CetrisBpe;

/* 0=other, 1=Ll, 2=Lu, 5=N, 6=S for ASCII 0..127 */
static const uint8_t ASCII_CAT[128] = {
    0,0,0,0,0,0,0,0,0,6,6,6,6,6,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 5,5,5,5,5,5,5,5,5,5,0,0,0,0,0,0,
    0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2, 2,2,2,2,2,2,2,2,2,2,2,0,0,0,0,0,
    0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0
};

static inline uint32_t sp_bucket_key(uint8_t c0, uint8_t c1) {
    return ((uint32_t)c0 * 31u ^ (uint32_t)c1) & 255u;
}

static inline uint32_t hash_bytes32(const uint8_t *s, size_t n) {
#if HASH_MODE == 1 && defined(__SSE4_2__)
    uint64_t h = (uint64_t)n;
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t w;
        memcpy(&w, s + i, 8);
        h = __builtin_ia32_crc32di(h, w);
        i += 8;
    }
    if (i + 4 <= n) {
        uint32_t w;
        memcpy(&w, s + i, 4);
        h = __builtin_ia32_crc32si((uint32_t)h, w);
        i += 4;
    }
    while (i < n) h = __builtin_ia32_crc32qi((uint32_t)h, s[i++]);
    uint32_t h32 = (uint32_t)h;
    h32 ^= h32 >> 16;
    h32 *= 0x85ebca6bu;
    h32 ^= h32 >> 13;
    return h32 ? h32 : 1u;
#elif HASH_MODE == 2
    uint64_t a = 0, b = 0;
    if (n >= 8) {
        memcpy(&a, s, 8);
        memcpy(&b, s + n - 8, 8);
        if (n > 16) {
            uint64_t c;
            memcpy(&c, s + 8, 8);
            a ^= c * 0x9e3779b97f4a7c15ULL;
        }
    } else if (n >= 4) {
        uint32_t x, y;
        memcpy(&x, s, 4);
        memcpy(&y, s + n - 4, 4);
        a = ((uint64_t)x << 32) | y;
    } else if (n >= 2) {
        uint16_t x;
        memcpy(&x, s, 2);
        a = ((uint64_t)x << 8) | s[n - 1];
    } else if (n == 1) {
        a = s[0];
    }
    uint64_t h = (a ^ (n * 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
    h ^= (b + 0x94d049bb133111ebULL);
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 32;
    uint32_t h32 = (uint32_t)h;
    return h32 ? h32 : 1u;
#else
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n;
    size_t i = 0;
    while (i + 4 <= n) {
        uint32_t w;
        memcpy(&w, s + i, 4);
        h = (h ^ w) * 0xbf58476d1ce4e5b9ULL;
        i += 4;
    }
    while (i < n) h = (h ^ s[i++]) * 0x94d049bb133111ebULL;
    h ^= h >> 30;
    uint32_t h32 = (uint32_t)(h ^ (h >> 32));
    return h32 ? h32 : 1u;
#endif
}

static inline uint32_t hash_bytes_full32(const uint8_t *s, size_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n;
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t w;
        memcpy(&w, s + i, 8);
        h = (h ^ w) * 0xbf58476d1ce4e5b9ULL;
        i += 8;
    }
    while (i < n) h = (h ^ s[i++]) * 0x94d049bb133111ebULL;
    h ^= h >> 30;
    uint32_t h32 = (uint32_t)(h ^ (h >> 32));
    return h32 ? h32 : 1u;
}

static inline int bytes_eq_short(const uint8_t *a, const uint8_t *b, size_t n) {
#if FAST_EQ
    if (n >= 8) {
        if (n <= 16) {
            uint64_t a0, b0, a1, b1;
            memcpy(&a0, a, 8); memcpy(&b0, b, 8);
            memcpy(&a1, a + n - 8, 8); memcpy(&b1, b + n - 8, 8);
            return (a0 == b0) & (a1 == b1);
        }
        return memcmp(a, b, n) == 0;
    }
    if (n >= 4) {
        uint32_t a0, b0, a1, b1;
        memcpy(&a0, a, 4); memcpy(&b0, b, 4);
        memcpy(&a1, a + n - 4, 4); memcpy(&b1, b + n - 4, 4);
        return (a0 == b0) & (a1 == b1);
    }
    if (n >= 2) {
        uint16_t a0, b0;
        memcpy(&a0, a, 2); memcpy(&b0, b, 2);
        return (a0 == b0) & (a[n - 1] == b[n - 1]);
    }
    return a[0] == b[0];
#else
    return memcmp(a, b, n) == 0;
#endif
}

static inline int lookup_merge(const CetrisBpe *bpe, uint32_t left, uint32_t right,
                               uint32_t *out_rank, uint32_t *out_merged) {
    uint64_t key = ((uint64_t)left << 32) | (uint64_t)right;
    uint64_t h = key * 11400714819323198485ULL;
    uint32_t idx = (uint32_t)(h >> 32) & bpe->ht_mask;
    const MergeEntry *ht = bpe->ht;
    uint32_t mask = bpe->ht_mask;
    for (;;) {
        uint64_t k = ht[idx].key;
        if (k == key) {
            *out_rank = ht[idx].rank;
            *out_merged = ht[idx].merged & CETRIS_MERGE_ID_MASK;
            return 1;
        }
        if (k == 0xFFFFFFFFFFFFFFFFULL) return 0;
        idx = (idx + 1u) & mask;
    }
}

static inline uint64_t lookup_merge_pv(const CetrisBpe *bpe, uint32_t left, uint32_t right) {
    uint64_t key = ((uint64_t)left << 32) | (uint64_t)right;
    uint64_t h = key * 11400714819323198485ULL;
    uint32_t idx = (uint32_t)(h >> 32) & bpe->ht_mask;
    const MergeEntry *ht = bpe->ht;
    uint32_t mask = bpe->ht_mask;
    for (;;) {
        uint64_t k = ht[idx].key;
        if (k == key) {
            return ((uint64_t)ht[idx].rank << 32) | (uint64_t)ht[idx].merged;
        }
        if (k == 0xFFFFFFFFFFFFFFFFULL) return 0xFFFFFFFFFFFFFFFFULL;
        idx = (idx + 1u) & mask;
    }
}

/* v15.2: Bit-exact cached-pval + SAFE-bit merge_multipass BPE for short pieces */
static inline size_t bpe_merge_multipass(const CetrisBpe *bpe, uint32_t *ids, uint64_t *pval, size_t m) {
    if (m <= 1) return m;
    for (size_t i = 0; i + 1 < m; i++) {
        pval[i] = lookup_merge_pv(bpe, ids[i], ids[i + 1]);
    }
    while (m > 1) {
        uint64_t best_pv = 0xFFFFFFFFFFFFFFFFULL;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < m; i++) {
            if (pval[i] < best_pv) {
                best_pv = pval[i];
                best_i = i;
            }
        }
        if (best_pv == 0xFFFFFFFFFFFFFFFFULL) break;
        uint32_t raw_m = (uint32_t)best_pv;
        uint32_t merged_id = raw_m & CETRIS_MERGE_ID_MASK;

        if ((raw_m & CETRIS_MERGE_SAFE_BIT) && best_i + 2 < m) {
            size_t w = best_i;
            size_t r = best_i;
            int prev_dirty = 0;
            while (r < m) {
                if (r + 1 < m && pval[r] == best_pv) {
                    ids[w] = merged_id;
                    if (w > 0) pval[w - 1] = lookup_merge_pv(bpe, ids[w - 1], merged_id);
                    prev_dirty = 1;
                    r += 2;
                    w++;
                } else {
                    uint32_t tok = ids[r];
                    ids[w] = tok;
                    if (prev_dirty) {
                        pval[w - 1] = lookup_merge_pv(bpe, ids[w - 1], tok);
                        prev_dirty = 0;
                    } else if (w > best_i) {
                        pval[w - 1] = pval[r - 1];
                    }
                    r++;
                    w++;
                }
            }
            m = w;
        } else {
            ids[best_i] = merged_id;
            if (best_i + 2 < m) {
                memmove(&ids[best_i + 1], &ids[best_i + 2], (m - best_i - 2) * sizeof(uint32_t));
                if (best_i + 3 < m) {
                    memmove(&pval[best_i + 1], &pval[best_i + 2], (m - best_i - 3) * sizeof(uint64_t));
                }
            }
            m--;
            if (best_i > 0) pval[best_i - 1] = lookup_merge_pv(bpe, ids[best_i - 1], merged_id);
            if (best_i + 1 < m) pval[best_i] = lookup_merge_pv(bpe, merged_id, ids[best_i + 1]);
        }
    }
    return m;
}

static inline void free_gemma_scratch(GemmaScratch *gs) {
    if (!gs) return;
    free(gs->ids);
    free(gs->prev);
    free(gs->next);
    free(gs->alive);
    free(gs->ver);
    free(gs->heap);
    free(gs);
}

static inline uint32_t decode_utf8(const uint8_t *s, size_t len, size_t *step) {
    uint8_t c0 = s[0];
    if (__builtin_expect(c0 < 0x80, 1)) { *step = 1; return c0; }
    if ((c0 & 0xE0) == 0xC0 && len >= 2) {
        *step = 2;
        return ((uint32_t)(c0 & 0x1F) << 6) | (s[1] & 0x3F);
    }
    if ((c0 & 0xF0) == 0xE0 && len >= 3) {
        *step = 3;
        return ((uint32_t)(c0 & 0x0F) << 12) | ((uint32_t)(s[1] & 0x3F) << 6) | (s[2] & 0x3F);
    }
    if ((c0 & 0xF8) == 0xF0 && len >= 4) {
        *step = 4;
        return ((uint32_t)(c0 & 0x07) << 18) | ((uint32_t)(s[1] & 0x3F) << 12) |
               ((uint32_t)(s[2] & 0x3F) << 6) | (s[3] & 0x3F);
    }
    *step = 1;
    return 0xFFFD;
}

#ifdef CETRIS_TU_BUILD
int64_t cetris_bpe_build_bin(
    const char *out_path,
    const uint32_t *byte_to_id,
    const uint8_t *ucat,
    const uint32_t *merge_left,
    const uint32_t *merge_right,
    const uint32_t *merge_out,
    uint32_t n_merges,
    uint32_t ht_bits,
    const uint8_t *vocab_bytes,
    const uint32_t *vocab_offs,
    const uint32_t *vocab_ids,
    uint32_t n_vocab_cand,
    uint32_t direct_bits,
    const void *specials_raw,
    uint32_t n_special,
    uint32_t vocab_size,
    uint32_t pretok_mode,
    uint32_t ignore_merges,
    const uint32_t *bmp_to_id
) {
    size_t ht_size = (size_t)1u << ht_bits;
    uint32_t ht_mask = (uint32_t)(ht_size - 1u);
    MergeEntry *ht = (MergeEntry *)malloc(ht_size * sizeof(MergeEntry));
    if (!ht) return -1;
    for (size_t i = 0; i < ht_size; i++) {
        ht[i].key = 0xFFFFFFFFFFFFFFFFULL;
        ht[i].rank = 0;
        ht[i].merged = 0;
    }
    uint32_t *min_use = NULL;
    uint32_t max_tok_id = 0;
    if (n_merges > 0) {
        for (uint32_t r = 0; r < n_merges; r++) {
            if (merge_left[r] > max_tok_id) max_tok_id = merge_left[r];
            if (merge_right[r] > max_tok_id) max_tok_id = merge_right[r];
            if (merge_out[r] > max_tok_id) max_tok_id = merge_out[r];
        }
        min_use = (uint32_t *)malloc(((size_t)max_tok_id + 1u) * sizeof(uint32_t));
        if (!min_use) { free(ht); return -1; }
        memset(min_use, 0xFF, ((size_t)max_tok_id + 1u) * sizeof(uint32_t));
        for (uint32_t r = 0; r < n_merges; r++) {
            if (min_use[merge_left[r]] == 0xFFFFFFFFu)  min_use[merge_left[r]] = r;
            if (min_use[merge_right[r]] == 0xFFFFFFFFu) min_use[merge_right[r]] = r;
        }
    }
    for (uint32_t r = 0; r < n_merges; r++) {
        uint64_t key = ((uint64_t)merge_left[r] << 32) | (uint64_t)merge_right[r];
        uint64_t h = key * 11400714819323198485ULL;
        uint32_t idx = (uint32_t)(h >> 32) & ht_mask;
        while (ht[idx].key != 0xFFFFFFFFFFFFFFFFULL) idx = (idx + 1u) & ht_mask;
        ht[idx].key = key;
        ht[idx].rank = r;
        uint32_t safe_bit = (min_use && min_use[merge_out[r]] > r) ? CETRIS_MERGE_SAFE_BIT : 0u;
        ht[idx].merged = merge_out[r] | safe_bit;
    }
    free(min_use);

    size_t direct_size = (size_t)1u << direct_bits;
    uint32_t direct_mask = (uint32_t)(direct_size - 1u);
    Direct11Entry *dht = (Direct11Entry *)calloc(direct_size, sizeof(Direct11Entry));
    if (!dht) { free(ht); return -1; }

    CetrisBpe tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.byte_to_id = byte_to_id;
    tmp.ht = ht;
    tmp.ht_mask = ht_mask;

    uint32_t n_long = 0;
    size_t long_pool_bytes = 0;
    if (ignore_merges || pretok_mode == PRETOK_GEMMA4) {
        for (uint32_t c = 0; c < n_vocab_cand; c++) {
            uint32_t o0 = vocab_offs[c], o1 = vocab_offs[c + 1];
            uint32_t n = o1 - o0;
            if (pretok_mode == PRETOK_GEMMA4) {
                if (n == 4 && (vocab_bytes[o0] & 0xF8u) == 0xF0u) {
                    n_long++;
                    long_pool_bytes += n;
                }
            } else if (ignore_merges && n > 11) {
                n_long++;
                long_pool_bytes += n;
            }
        }
    }

    size_t long_size = 0;
    uint32_t long_mask = 0;
    DirectLongEntry *lht = NULL;
    uint8_t *lpool = NULL;
    if (n_long > 0) {
        long_size = 1024;
        while (long_size < (size_t)n_long * 3) long_size <<= 1;
        long_mask = (uint32_t)(long_size - 1u);
        lht = (DirectLongEntry *)calloc(long_size, sizeof(DirectLongEntry));
        lpool = (uint8_t *)malloc(long_pool_bytes ? long_pool_bytes : 1);
        if (!lht || !lpool) { free(ht); free(dht); free(lht); free(lpool); return -1; }
    }

    int64_t n_direct = 0;
    uint32_t lpool_pos = 0;
    if (pretok_mode == PRETOK_GEMMA4 && lht) {
        for (uint32_t c = 0; c < n_vocab_cand; c++) {
            uint32_t o0 = vocab_offs[c], o1 = vocab_offs[c + 1];
            size_t n = (size_t)(o1 - o0);
            const uint8_t *s = vocab_bytes + o0;
            if (n == 4 && (s[0] & 0xF8u) == 0xF0u) {
                uint32_t h32 = hash_bytes_full32(s, n);
                uint32_t idx = h32 & long_mask;
                while (lht[idx].len != 0) idx = (idx + 1u) & long_mask;
                memcpy(lpool + lpool_pos, s, n);
                lht[idx].hash = h32;
                lht[idx].off = lpool_pos;
                lht[idx].len = (uint32_t)n;
                lht[idx].tok_id = vocab_ids[c];
                lpool_pos += (uint32_t)n;
            }
        }
    }
    tmp.bmp_to_id = bmp_to_id;
    tmp.long_ht = lht;
    tmp.long_mask = long_mask;
    tmp.long_pool = lpool;

    for (uint32_t c = 0; c < n_vocab_cand; c++) {
        uint32_t o0 = vocab_offs[c], o1 = vocab_offs[c + 1];
        size_t n = (size_t)(o1 - o0);
        const uint8_t *s = vocab_bytes + o0;
        if (pretok_mode == PRETOK_GEMMA4) {
            if (n == 4 && (s[0] & 0xF8u) == 0xF0u) continue;
            if (n >= 2 && n <= 11 && bmp_to_id) {
                uint32_t ids[16];
                size_t m = 0, pos = 0;
                while (pos < n) {
                    uint8_t c0 = s[pos];
                    if (c0 < 0x80u) {
                        uint32_t cp = (c0 == ' ') ? 0x2581u : (uint32_t)c0;
                        uint32_t tid = bmp_to_id[cp];
                        ids[m++] = (tid != 0xFFFFFFFFu) ? tid : byte_to_id[c0];
                        pos++;
                    } else {
                        size_t st = 1;
                        uint32_t cp = 0xFFFDu;
                        if ((c0 & 0xE0u) == 0xC0u && n - pos >= 2) {
                            st = 2; cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (s[pos + 1] & 0x3Fu);
                        } else if ((c0 & 0xF0u) == 0xE0u && n - pos >= 3) {
                            st = 3; cp = ((uint32_t)(c0 & 0x0Fu) << 12) | ((uint32_t)(s[pos + 1] & 0x3Fu) << 6) | (s[pos + 2] & 0x3Fu);
                        } else if ((c0 & 0xF8u) == 0xF0u && n - pos >= 4) {
                            st = 4; cp = ((uint32_t)(c0 & 0x07u) << 18) | ((uint32_t)(s[pos + 1] & 0x3Fu) << 12) | ((uint32_t)(s[pos + 2] & 0x3Fu) << 6) | (s[pos + 3] & 0x3Fu);
                        }
                        uint32_t tid = 0xFFFFFFFFu;
                        if (cp < 0x10000u) {
                            tid = bmp_to_id[cp];
                        } else if (lht) {
                            uint32_t h32 = hash_bytes_full32(s + pos, st);
                            uint32_t li = h32 & long_mask;
                            for (;;) {
                                uint32_t el = lht[li].len;
                                if (el == 0) break;
                                if (el == (uint32_t)st && lht[li].hash == h32 && memcmp(lpool + lht[li].off, s + pos, st) == 0) {
                                    tid = lht[li].tok_id;
                                    break;
                                }
                                li = (li + 1u) & long_mask;
                            }
                        }
                        if (tid != 0xFFFFFFFFu) ids[m++] = tid;
                        else { for (size_t k = 0; k < st; k++) ids[m++] = byte_to_id[s[pos + k]]; }
                        pos += st;
                    }
                }
                while (m > 1) {
                    uint32_t best_r = 0xFFFFFFFFu, best_m = 0;
                    size_t best_i = (size_t)-1;
                    for (size_t i = 0; i + 1 < m; i++) {
                        uint32_t r, mg;
                        if (lookup_merge(&tmp, ids[i], ids[i + 1], &r, &mg) && r < best_r) {
                            best_r = r; best_m = mg; best_i = i;
                        }
                    }
                    if (best_i == (size_t)-1) break;
                    ids[best_i] = best_m;
                    if (best_i + 2 < m) memmove(&ids[best_i + 1], &ids[best_i + 2], (m - best_i - 2) * sizeof(uint32_t));
                    m--;
                }
                if (m == 1 && ids[0] == vocab_ids[c]) {
                    uint32_t idx = hash_bytes32(s, n) & direct_mask;
                    int dup = 0;
                    while (dht[idx].len != 0) {
                        if (dht[idx].len == (uint8_t)n && memcmp(dht[idx].bytes, s, n) == 0) { dup = 1; break; }
                        idx = (idx + 1u) & direct_mask;
                    }
                    if (!dup) {
                        memcpy(dht[idx].bytes, s, n);
                        dht[idx].len = (uint8_t)n;
                        dht[idx].tok_id = vocab_ids[c];
                        n_direct++;
                    }
                }
            }
            continue;
        }
        if (n >= 2 && n <= 11) {
            int ok = 1;
            if (!ignore_merges) {
                uint32_t ids[16];
                for (size_t i = 0; i < n; i++) ids[i] = byte_to_id[s[i]];
                size_t m = n;
                while (m > 1) {
                    uint32_t best_r = 0xFFFFFFFFu, best_m = 0;
                    size_t best_i = (size_t)-1;
                    for (size_t i = 0; i + 1 < m; i++) {
                        uint32_t r, mg;
                        if (lookup_merge(&tmp, ids[i], ids[i + 1], &r, &mg) && r < best_r) {
                            best_r = r; best_m = mg; best_i = i;
                        }
                    }
                    if (best_i == (size_t)-1) break;
                    ids[best_i] = best_m;
                    if (best_i + 2 < m) memmove(&ids[best_i + 1], &ids[best_i + 2], (m - best_i - 2) * sizeof(uint32_t));
                    m--;
                }
                ok = (m == 1 && ids[0] == vocab_ids[c]);
            }
            if (ok) {
                uint32_t idx = hash_bytes32(s, n) & direct_mask;
                while (dht[idx].len != 0) idx = (idx + 1u) & direct_mask;
                memcpy(dht[idx].bytes, s, n);
                dht[idx].len = (uint8_t)n;
                dht[idx].tok_id = vocab_ids[c];
                n_direct++;
            }
        } else if (ignore_merges && n > 11 && lht) {
            uint32_t h32 = hash_bytes_full32(s, n);
            uint32_t idx = h32 & long_mask;
            while (lht[idx].len != 0) idx = (idx + 1u) & long_mask;
            memcpy(lpool + lpool_pos, s, n);
            lht[idx].hash = h32;
            lht[idx].off = lpool_pos;
            lht[idx].len = (uint32_t)n;
            lht[idx].tok_id = vocab_ids[c];
            lpool_pos += (uint32_t)n;
        }
    }

    uint32_t sp_bucket_off[257];
    memset(sp_bucket_off, 0, sizeof(sp_bucket_off));
    const SpecialEntry *sp_in = (const SpecialEntry *)specials_raw;
    SpecialEntry *sp_sorted = NULL;
    uint8_t triggers[8];
    memset(triggers, 0, sizeof(triggers));
    uint32_t n_triggers = 0;

    if (n_special > 0 && sp_in) {
        uint32_t counts[256];
        memset(counts, 0, sizeof(counts));
        uint8_t seen[256];
        memset(seen, 0, sizeof(seen));
        for (uint32_t i = 0; i < n_special; i++) {
            uint8_t c0 = (uint8_t)sp_in[i].text[0];
            uint8_t c1 = (sp_in[i].len > 1) ? (uint8_t)sp_in[i].text[1] : 0u;
            counts[sp_bucket_key(c0, c1)]++;
            if (!seen[c0]) {
                seen[c0] = 1;
                if (n_triggers < 8) triggers[n_triggers] = c0;
                n_triggers++;
            }
        }
        uint32_t sum = 0;
        for (int b = 0; b < 256; b++) {
            sp_bucket_off[b] = sum;
            sum += counts[b];
        }
        sp_bucket_off[256] = sum;
        sp_sorted = (SpecialEntry *)malloc(n_special * sizeof(SpecialEntry));
        uint32_t write_pos[256];
        memcpy(write_pos, sp_bucket_off, 256 * sizeof(uint32_t));
        for (uint32_t i = 0; i < n_special; i++) {
            uint8_t c0 = (uint8_t)sp_in[i].text[0];
            uint8_t c1 = (sp_in[i].len > 1) ? (uint8_t)sp_in[i].text[1] : 0u;
            uint32_t bk = sp_bucket_key(c0, c1);
            sp_sorted[write_pos[bk]++] = sp_in[i];
        }
    }

    BpeHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = 0x43425045u;
    hdr.version = 9u;
    hdr.ht_mask = ht_mask;
    hdr.n_special = n_special;
    hdr.direct_mask = direct_mask;
    hdr.hash_mode = (uint32_t)HASH_MODE;
    hdr.vocab_size = vocab_size;
    hdr.pretok_mode = pretok_mode;
    hdr.ignore_merges = ignore_merges;
    hdr.long_mask = long_mask;
    hdr.long_pool_bytes = (uint32_t)((long_pool_bytes + 7u) & ~7u);
    hdr.n_sp_triggers = n_triggers;
    memcpy(hdr.sp_triggers, triggers, 8);
    hdr.has_bmp_table = (bmp_to_id != NULL) ? 1u : 0u;

    FILE *fp = fopen(out_path, "wb");
    if (!fp) { free(ht); free(dht); free(lht); free(lpool); free(sp_sorted); return -1; }
    fwrite(&hdr, sizeof(hdr), 1, fp);
    fwrite(byte_to_id, sizeof(uint32_t), 256, fp);
    fwrite(ucat, 1, UCAT_BYTES, fp);
    fwrite(ht, sizeof(MergeEntry), ht_size, fp);
    fwrite(dht, sizeof(Direct11Entry), direct_size, fp);
    if (long_mask > 0) {
        fwrite(lht, sizeof(DirectLongEntry), long_size, fp);
        fwrite(lpool, 1, long_pool_bytes, fp);
        uint32_t pad_bytes = hdr.long_pool_bytes - (uint32_t)long_pool_bytes;
        uint8_t zeros[8] = {0};
        if (pad_bytes > 0) fwrite(zeros, 1, pad_bytes, fp);
    }
    fwrite(sp_bucket_off, sizeof(uint32_t), 257, fp);
    if (n_special > 0 && sp_sorted) fwrite(sp_sorted, sizeof(SpecialEntry), n_special, fp);
    if (bmp_to_id != NULL) fwrite(bmp_to_id, sizeof(uint32_t), 65536, fp);
    fclose(fp);

    free(ht);
    free(dht);
    free(lht);
    free(lpool);
    free(sp_sorted);
    return n_direct;
}

/* CETRIS_TU_OPEN_MOVED to CETRIS_TU_QWEN */


typedef struct {
    uint64_t h;
    uint32_t off;
    uint32_t len;
    uint32_t id;
} VocabHtSlot;

static inline uint64_t vht_hash(const uint8_t *s, uint32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint64_t)s[i];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

static inline int vht_find(
    const VocabHtSlot *vht,
    uint32_t mask,
    const uint8_t *base,
    const uint8_t *s,
    uint32_t len,
    uint32_t *out_id
) {
    uint64_t h = vht_hash(s, len);
    uint32_t idx = (uint32_t)h & mask;
    for (;;) {
        uint32_t sl = vht[idx].len;
        if (sl == 0xFFFFFFFFu) return 0;
        if (sl == len && vht[idx].h == h && memcmp(base + vht[idx].off, s, len) == 0) {
            *out_id = vht[idx].id;
            return 1;
        }
        idx = (idx + 1u) & mask;
    }
}

int64_t cetris_bpe_build_bin_raw(
    const char *out_path,
    const uint8_t *vocab_raw,
    size_t vocab_raw_len,
    const uint32_t *vocab_ids_in,
    uint32_t n_vocab,
    const uint8_t *merge_raw,
    size_t merge_raw_len,
    uint32_t n_merges,
    uint32_t ht_bits,
    const uint8_t *ucat,
    uint32_t direct_bits,
    const void *specials_raw,
    uint32_t n_special,
    uint32_t vocab_size,
    uint32_t pretok_mode,
    uint32_t ignore_merges
) {
    if (!out_path || !vocab_raw || !vocab_ids_in || !ucat) return -1;

    uint32_t vht_sz = 1u;
    while (vht_sz < n_vocab * 2u + 16u) vht_sz <<= 1;
    uint32_t vht_mask = vht_sz - 1u;
    VocabHtSlot *vht = (VocabHtSlot *)malloc((size_t)vht_sz * sizeof(VocabHtSlot));
    uint32_t *v_str_off = (uint32_t *)malloc((size_t)(n_vocab ? n_vocab : 1u) * sizeof(uint32_t));
    uint32_t *v_str_len = (uint32_t *)malloc((size_t)(n_vocab ? n_vocab : 1u) * sizeof(uint32_t));
    if (!vht || !v_str_off || !v_str_len) {
        free(vht); free(v_str_off); free(v_str_len);
        return -10;
    }
    for (uint32_t i = 0; i < vht_sz; i++) vht[i].len = 0xFFFFFFFFu;

    size_t pos = 0;
    for (uint32_t i = 0; i < n_vocab; i++) {
        if (pos >= vocab_raw_len) { free(vht); free(v_str_off); free(v_str_len); return -11; }
        const uint8_t *nul = (const uint8_t *)memchr(vocab_raw + pos, 0, vocab_raw_len - pos);
        if (!nul) { free(vht); free(v_str_off); free(v_str_len); return -12; }
        uint32_t slen = (uint32_t)(nul - (vocab_raw + pos));
        v_str_off[i] = (uint32_t)pos;
        v_str_len[i] = slen;
        uint64_t h = vht_hash(vocab_raw + pos, slen);
        uint32_t idx = (uint32_t)h & vht_mask;
        while (vht[idx].len != 0xFFFFFFFFu) idx = (idx + 1u) & vht_mask;
        vht[idx].h = h;
        vht[idx].off = (uint32_t)pos;
        vht[idx].len = slen;
        vht[idx].id = vocab_ids_in[i];
        pos += (size_t)slen + 1u;
    }
    if (pos != vocab_raw_len) { free(vht); free(v_str_off); free(v_str_len); return -13; }

    uint32_t *m_left = n_merges ? (uint32_t *)malloc((size_t)n_merges * sizeof(uint32_t)) : NULL;
    uint32_t *m_right = n_merges ? (uint32_t *)malloc((size_t)n_merges * sizeof(uint32_t)) : NULL;
    uint32_t *m_out = n_merges ? (uint32_t *)malloc((size_t)n_merges * sizeof(uint32_t)) : NULL;
    if (n_merges && (!m_left || !m_right || !m_out)) {
        free(vht); free(v_str_off); free(v_str_len);
        free(m_left); free(m_right); free(m_out);
        return -14;
    }

    uint8_t ab_stack[4096];
    uint8_t *ab_heap = NULL;
    size_t ab_heap_cap = 0;
    size_t mpos = 0;
    int err = 0;
    for (uint32_t r = 0; r < n_merges; r++) {
        if (mpos >= merge_raw_len) { err = -15; break; }
        const uint8_t *na = (const uint8_t *)memchr(merge_raw + mpos, 0, merge_raw_len - mpos);
        if (!na) { err = -16; break; }
        const uint8_t *sa = merge_raw + mpos;
        uint32_t la = (uint32_t)(na - sa);
        mpos += (size_t)la + 1u;

        if (mpos >= merge_raw_len) { err = -17; break; }
        const uint8_t *nb = (const uint8_t *)memchr(merge_raw + mpos, 0, merge_raw_len - mpos);
        if (!nb) { err = -18; break; }
        const uint8_t *sb = merge_raw + mpos;
        uint32_t lb = (uint32_t)(nb - sb);
        mpos += (size_t)lb + 1u;

        uint32_t lid = 0, rid = 0, oid = 0;
        if (!vht_find(vht, vht_mask, vocab_raw, sa, la, &lid) ||
            !vht_find(vht, vht_mask, vocab_raw, sb, lb, &rid)) {
            err = -19;
            break;
        }
        uint32_t lab = la + lb;
        uint8_t *ab = ab_stack;
        if (lab > sizeof(ab_stack)) {
            if (lab > ab_heap_cap) {
                ab_heap_cap = (size_t)lab + 1024u;
                uint8_t *nh = (uint8_t *)realloc(ab_heap, ab_heap_cap);
                if (!nh) { err = -20; break; }
                ab_heap = nh;
            }
            ab = ab_heap;
        }
        memcpy(ab, sa, la);
        memcpy(ab + la, sb, lb);
        if (!vht_find(vht, vht_mask, vocab_raw, ab, lab, &oid)) {
            err = -21;
            break;
        }
        m_left[r] = lid;
        m_right[r] = rid;
        m_out[r] = oid;
    }
    free(ab_heap);
    if (!err && mpos != merge_raw_len) err = -22;

    uint32_t byte_to_id[256];
    uint32_t *bmp_to_id = NULL;
    size_t vb_cap = vocab_raw_len + 65536u;
    uint8_t *vb = (uint8_t *)malloc(vb_cap);
    uint32_t *vo = (uint32_t *)malloc(((size_t)n_vocab + 1u) * sizeof(uint32_t));
    uint32_t *vi = (uint32_t *)malloc((size_t)(n_vocab ? n_vocab : 1u) * sizeof(uint32_t));
    size_t vb_len = 0;
    uint32_t n_cand = 0;

    if (err || !vb || !vo || !vi) {
        free(vht); free(v_str_off); free(v_str_len);
        free(m_left); free(m_right); free(m_out);
        free(vb); free(vo); free(vi);
        return err ? err : -23;
    }
    vo[0] = 0;

    if (pretok_mode == PRETOK_GEMMA4) {
        for (int b = 0; b < 256; b++) {
            char hx[8];
            snprintf(hx, sizeof(hx), "<0x%02X>", b);
            if (!vht_find(vht, vht_mask, vocab_raw, (const uint8_t *)hx, 6u, &byte_to_id[b])) {
                err = -24;
                break;
            }
        }
        bmp_to_id = (uint32_t *)malloc(65536u * sizeof(uint32_t));
        if (!bmp_to_id) err = -25;
        if (!err) {
            for (uint32_t c = 0; c < 65536u; c++) bmp_to_id[c] = 0xFFFFFFFFu;
            for (uint32_t i = 0; i < n_vocab; i++) {
                const uint8_t *s = vocab_raw + v_str_off[i];
                uint32_t slen = v_str_len[i];
                uint32_t tid = vocab_ids_in[i];
                if (slen == 0) continue;
                size_t step0 = 0;
                uint32_t cp0 = decode_utf8(s, slen, &step0);
                if (step0 == slen) {
                    if (cp0 < 0x10000u) {
                        bmp_to_id[cp0] = tid;
                    } else {
                        if (vb_len + slen > vb_cap) {
                            vb_cap = (vb_len + slen) * 2u;
                            uint8_t *nb = (uint8_t *)realloc(vb, vb_cap);
                            if (!nb) { err = -26; break; }
                            vb = nb;
                        }
                        memcpy(vb + vb_len, s, slen);
                        vb_len += slen;
                        vo[n_cand + 1u] = (uint32_t)vb_len;
                        vi[n_cand++] = tid;
                    }
                } else {
                    if (memchr(s, ' ', slen) != NULL) continue;
                    if (slen == 6u && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') continue;
                    uint8_t rbuf[16];
                    uint32_t rlen = 0;
                    uint32_t k = 0;
                    while (k < slen && rlen <= 11u) {
                        if (k + 2u < slen && s[k] == 0xE2u && s[k + 1u] == 0x96u && s[k + 2u] == 0x81u) {
                            rbuf[rlen++] = (uint8_t)' ';
                            k += 3u;
                        } else {
                            rbuf[rlen++] = s[k++];
                        }
                    }
                    if (k == slen && rlen >= 2u && rlen <= 11u) {
                        if (vb_len + rlen > vb_cap) {
                            vb_cap = (vb_len + rlen) * 2u;
                            uint8_t *nb = (uint8_t *)realloc(vb, vb_cap);
                            if (!nb) { err = -27; break; }
                            vb = nb;
                        }
                        memcpy(vb + vb_len, rbuf, rlen);
                        vb_len += rlen;
                        vo[n_cand + 1u] = (uint32_t)vb_len;
                        vi[n_cand++] = tid;
                    }
                }
            }
        }
    } else {
        int32_t uni_to_byte[512];
        for (int c = 0; c < 512; c++) uni_to_byte[c] = -1;
        uint32_t byte_to_uni[256];
        int next_cp = 256;
        for (int b = 0; b < 256; b++) {
            int direct = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            int cp = direct ? b : next_cp++;
            byte_to_uni[b] = (uint32_t)cp;
            uni_to_byte[cp] = b;
        }
        for (int b = 0; b < 256; b++) {
            uint32_t cp = byte_to_uni[b];
            uint8_t u8[4];
            uint32_t u8len;
            if (cp < 0x80u) {
                u8[0] = (uint8_t)cp;
                u8len = 1u;
            } else {
                u8[0] = (uint8_t)(0xC0u | (cp >> 6));
                u8[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
                u8len = 2u;
            }
            if (!vht_find(vht, vht_mask, vocab_raw, u8, u8len, &byte_to_id[b])) {
                err = -28;
                break;
            }
        }
        if (!err) {
            for (uint32_t i = 0; i < n_vocab; i++) {
                const uint8_t *s = vocab_raw + v_str_off[i];
                uint32_t slen = v_str_len[i];
                uint32_t tid = vocab_ids_in[i];
                uint32_t n_chars = 0;
                for (uint32_t k = 0; k < slen; k++) {
                    if ((s[k] & 0xC0u) != 0x80u) n_chars++;
                }
                if (n_chars < 2u || (!ignore_merges && n_chars > 11u)) continue;
                if (vb_len + n_chars > vb_cap) {
                    vb_cap = (vb_len + n_chars) * 2u;
                    uint8_t *nb = (uint8_t *)realloc(vb, vb_cap);
                    if (!nb) { err = -29; break; }
                    vb = nb;
                }
                size_t k = 0;
                uint32_t out_n = 0;
                while (k < slen) {
                    size_t st = 0;
                    uint32_t cp = decode_utf8(s + k, slen - k, &st);
                    if (cp >= 512u || uni_to_byte[cp] < 0) { err = -30; break; }
                    vb[vb_len + out_n++] = (uint8_t)uni_to_byte[cp];
                    k += st;
                }
                if (err) break;
                vb_len += out_n;
                vo[n_cand + 1u] = (uint32_t)vb_len;
                vi[n_cand++] = tid;
            }
        }
    }

    int64_t ret = err ? (int64_t)err : cetris_bpe_build_bin(
        out_path, byte_to_id, ucat,
        m_left, m_right, m_out, n_merges, ht_bits,
        vb, vo, vi, n_cand, direct_bits,
        specials_raw, n_special, vocab_size,
        pretok_mode, ignore_merges, bmp_to_id
    );

    free(bmp_to_id);
    free(vb); free(vo); free(vi);
    free(m_left); free(m_right); free(m_out);
    free(vht); free(v_str_off); free(v_str_len);
    return ret;
}


/* ============================================================================
 * v15.0: Zero-allocation mmap C streaming tokenizer.json scanner & builder
 * ============================================================================ */
static inline const uint8_t *j_skip_ws(const uint8_t *p, const uint8_t *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static inline int j_hex(uint8_t c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

static inline const uint8_t *j_skip_str(const uint8_t *p, const uint8_t *end) {
    if (p >= end || *p != '"') return NULL;
    p++;
    while (p < end) {
        uint8_t c = *p++;
        if (c == '"') return p;
        if (c == '\\') {
            if (p >= end) return NULL;
            p++;
        }
    }
    return NULL;
}

static const uint8_t *j_skip_val(const uint8_t *p, const uint8_t *end) {
    p = j_skip_ws(p, end);
    if (p >= end) return NULL;
    uint8_t c = *p;
    if (c == '"') return j_skip_str(p, end);
    if (c == '{' || c == '[') {
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            uint8_t ch = *p++;
            if (ch == '"') {
                p = j_skip_str(p - 1, end);
                if (!p) return NULL;
            } else if (ch == '{' || ch == '[') {
                depth++;
            } else if (ch == '}' || ch == ']') {
                depth--;
            }
        }
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
        p++;
    }
    return p;
}

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
} JBuf;

static int jbuf_reserve(JBuf *jb, size_t extra) {
    if (jb->len + extra <= jb->cap) return 0;
    size_t ncap = jb->cap ? jb->cap * 2u : 65536u;
    while (ncap < jb->len + extra) ncap *= 2u;
    uint8_t *nb = (uint8_t *)realloc(jb->buf, ncap);
    if (!nb) return -1;
    jb->buf = nb;
    jb->cap = ncap;
    return 0;
}

static inline int jbuf_append(JBuf *jb, const void *src, size_t n) {
    if (jbuf_reserve(jb, n) != 0) return -1;
    memcpy(jb->buf + jb->len, src, n);
    jb->len += n;
    return 0;
}

static inline int jbuf_push(JBuf *jb, uint8_t b) {
    if (jb->len >= jb->cap && jbuf_reserve(jb, 1) != 0) return -1;
    jb->buf[jb->len++] = b;
    return 0;
}

static const uint8_t *j_parse_str_into(const uint8_t *p, const uint8_t *end, JBuf *out, int *has_nul) {
    if (p >= end || *p != '"') return NULL;
    p++;
    while (p < end) {
        const uint8_t *start = p;
        while (p < end && *p != '"' && *p != '\\') p++;
        if (p > start) {
            if (has_nul && memchr(start, 0, (size_t)(p - start))) *has_nul = 1;
            if (jbuf_append(out, start, (size_t)(p - start)) != 0) return NULL;
        }
        if (p >= end) return NULL;
        if (*p == '"') return p + 1;
        p++; /* skip '\\' */
        if (p >= end) return NULL;
        uint8_t e = *p++;
        uint8_t out_b;
        switch (e) {
            case '"':  out_b = '"';  break;
            case '\\': out_b = '\\'; break;
            case '/':  out_b = '/';  break;
            case 'b':  out_b = '\b'; break;
            case 'f':  out_b = '\f'; break;
            case 'n':  out_b = '\n'; break;
            case 'r':  out_b = '\r'; break;
            case 't':  out_b = '\t'; break;
            case 'u': {
                if (p + 4 > end) return NULL;
                int h0 = j_hex(p[0]), h1 = j_hex(p[1]), h2 = j_hex(p[2]), h3 = j_hex(p[3]);
                if ((h0 | h1 | h2 | h3) < 0) return NULL;
                uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                    int l0 = j_hex(p[2]), l1 = j_hex(p[3]), l2 = j_hex(p[4]), l3 = j_hex(p[5]);
                    if ((l0 | l1 | l2 | l3) >= 0) {
                        uint32_t lo = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                        if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            p += 6;
                        }
                    }
                }
                if (cp == 0u && has_nul) *has_nul = 1;
                if (cp < 0x80u) {
                    if (jbuf_push(out, (uint8_t)cp) != 0) return NULL;
                } else if (cp < 0x800u) {
                    uint8_t u2[2] = { (uint8_t)(0xC0u | (cp >> 6)), (uint8_t)(0x80u | (cp & 0x3Fu)) };
                    if (jbuf_append(out, u2, 2) != 0) return NULL;
                } else if (cp < 0x10000u) {
                    uint8_t u3[3] = {
                        (uint8_t)(0xE0u | (cp >> 12)),
                        (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)),
                        (uint8_t)(0x80u | (cp & 0x3Fu))
                    };
                    if (jbuf_append(out, u3, 3) != 0) return NULL;
                } else {
                    uint8_t u4[4] = {
                        (uint8_t)(0xF0u | (cp >> 18)),
                        (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu)),
                        (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)),
                        (uint8_t)(0x80u | (cp & 0x3Fu))
                    };
                    if (jbuf_append(out, u4, 4) != 0) return NULL;
                }
                continue;
            }
            default: return NULL;
        }
        if (jbuf_push(out, out_b) != 0) return NULL;
    }
    return NULL;
}

static inline int j_key_eq(const uint8_t *ks, const uint8_t *ke, const char *lit) {
    size_t n = strlen(lit);
    return (size_t)(ke - ks) == n + 2u && ks[0] == '"' && ke[-1] == '"' && memcmp(ks + 1, lit, n) == 0;
}

/* Extracts all non-vocab/non-merges JSON metadata + byte spans [v0, v1, m0, m1]. */
int cetris_bpe_extract_json_meta(
    const char *tok_json_path,
    uint8_t **out_meta_buf,
    size_t *out_meta_len,
    uint64_t *out_ranges /* 4 x u64: vocab_start, vocab_end, merges_start, merges_end */
) {
    if (!tok_json_path || !out_meta_buf || !out_meta_len || !out_ranges) return -1;
    *out_meta_buf = NULL;
    *out_meta_len = 0;
    out_ranges[0] = out_ranges[1] = out_ranges[2] = out_ranges[3] = 0;

    int fd = open(tok_json_path, O_RDONLY);
    if (fd < 0) return -2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return -3; }
    size_t fsz = (size_t)st.st_size;
    const uint8_t *base = (const uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return -4;

    const uint8_t *end = base + fsz;
    const uint8_t *p = j_skip_ws(base, end);
    if (p >= end || *p != '{') { munmap((void *)base, fsz); return -5; }
    p++;

    JBuf meta = { NULL, 0, 0 };
    if (jbuf_push(&meta, '{') != 0) { munmap((void *)base, fsz); return -6; }
    int first_top = 1;
    int got_v = 0, got_m = 0;

    while (1) {
        p = j_skip_ws(p, end);
        if (p >= end) goto fail;
        if (*p == '}') { p++; break; }
        if (!first_top) {
            if (*p != ',') goto fail;
            p = j_skip_ws(p + 1, end);
            if (jbuf_push(&meta, ',') != 0) goto fail;
        }
        first_top = 0;
        const uint8_t *ks = p;
        const uint8_t *ke = j_skip_str(ks, end);
        if (!ke) goto fail;
        p = j_skip_ws(ke, end);
        if (p >= end || *p != ':') goto fail;
        p = j_skip_ws(p + 1, end);

        if (j_key_eq(ks, ke, "model")) {
            if (p >= end || *p != '{') goto fail;
            p++;
            if (jbuf_append(&meta, "\"model\":{", 9) != 0) goto fail;
            int first_m = 1;
            while (1) {
                p = j_skip_ws(p, end);
                if (p >= end) goto fail;
                if (*p == '}') { p++; break; }
                if (!first_m) {
                    if (*p != ',') goto fail;
                    p = j_skip_ws(p + 1, end);
                    if (jbuf_push(&meta, ',') != 0) goto fail;
                }
                first_m = 0;
                const uint8_t *mks = p;
                const uint8_t *mke = j_skip_str(mks, end);
                if (!mke) goto fail;
                p = j_skip_ws(mke, end);
                if (p >= end || *p != ':') goto fail;
                p = j_skip_ws(p + 1, end);
                const uint8_t *vs = p;
                const uint8_t *ve = j_skip_val(vs, end);
                if (!ve) goto fail;
                p = ve;
                if (j_key_eq(mks, mke, "vocab")) {
                    out_ranges[0] = (uint64_t)(vs - base);
                    out_ranges[1] = (uint64_t)(ve - base);
                    got_v = 1;
                    if (jbuf_append(&meta, "\"vocab\":{}", 10) != 0) goto fail;
                } else if (j_key_eq(mks, mke, "merges")) {
                    out_ranges[2] = (uint64_t)(vs - base);
                    out_ranges[3] = (uint64_t)(ve - base);
                    got_m = 1;
                    if (jbuf_append(&meta, "\"merges\":[]", 11) != 0) goto fail;
                } else {
                    if (jbuf_append(&meta, mks, (size_t)(mke - mks)) != 0 ||
                        jbuf_push(&meta, ':') != 0 ||
                        jbuf_append(&meta, vs, (size_t)(ve - vs)) != 0) goto fail;
                }
            }
            if (jbuf_push(&meta, '}') != 0) goto fail;
        } else {
            const uint8_t *vs = p;
            const uint8_t *ve = j_skip_val(vs, end);
            if (!ve) goto fail;
            p = ve;
            if (jbuf_append(&meta, ks, (size_t)(ke - ks)) != 0 ||
                jbuf_push(&meta, ':') != 0 ||
                jbuf_append(&meta, vs, (size_t)(ve - vs)) != 0) goto fail;
        }
    }
    if (jbuf_push(&meta, '}') != 0) goto fail;
    munmap((void *)base, fsz);
    if (!got_v || !got_m) { free(meta.buf); return -7; }
    *out_meta_buf = meta.buf;
    *out_meta_len = meta.len;
    return 0;

fail:
    free(meta.buf);
    munmap((void *)base, fsz);
    return -8;
}

void cetris_bpe_free_build_buf(void *p) { free(p); }

int64_t cetris_bpe_build_bin_from_json(
    const char *tok_json_path,
    uint64_t v_start,
    uint64_t v_end,
    uint64_t m_start,
    uint64_t m_end,
    const char *out_path,
    const uint8_t *ucat,
    const void *specials_raw,
    uint32_t n_special,
    const uint8_t *eos_tok_utf8,
    uint32_t eos_tok_len,
    uint32_t pretok_mode,
    uint32_t ignore_merges,
    uint32_t *out_vocab_size,
    int64_t *out_eos_id
) {
    if (!tok_json_path || !out_path || !ucat || !out_vocab_size || !out_eos_id) return -1;
    *out_vocab_size = 0;
    *out_eos_id = -1;

    int fd = open(tok_json_path, O_RDONLY);
    if (fd < 0) return -2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return -3; }
    size_t fsz = (size_t)st.st_size;
    if (v_end > fsz || m_end > fsz || v_start >= v_end || m_start >= m_end) { close(fd); return -4; }
    const uint8_t *base = (const uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return -5;

    JBuf vbuf = { NULL, 0, 0 };
    JBuf mbuf = { NULL, 0, 0 };
    uint32_t vcap = 262144u;
    uint32_t *vids = (uint32_t *)malloc((size_t)vcap * sizeof(uint32_t));
    uint32_t n_vocab = 0, n_merges = 0;
    int has_nul = 0;
    int64_t ret = -6;

    if (!vids || jbuf_reserve(&vbuf, (size_t)(v_end - v_start) + 64u) != 0 ||
        jbuf_reserve(&mbuf, (size_t)(m_end - m_start) + 64u) != 0) {
        goto done;
    }

    /* 1. Stream-parse "vocab": { "tok": id, ... } */
    const uint8_t *p = j_skip_ws(base + v_start, base + v_end);
    const uint8_t *vend = base + v_end;
    if (p >= vend || *p != '{') { ret = -10; goto done; }
    p++;
    int first = 1;
    while (1) {
        p = j_skip_ws(p, vend);
        if (p >= vend) { ret = -11; goto done; }
        if (*p == '}') break;
        if (!first) {
            if (*p != ',') { ret = -12; goto done; }
            p = j_skip_ws(p + 1, vend);
        }
        first = 0;
        p = j_parse_str_into(p, vend, &vbuf, &has_nul);
        if (!p || has_nul || jbuf_push(&vbuf, 0) != 0) { ret = -13; goto done; }
        p = j_skip_ws(p, vend);
        if (p >= vend || *p != ':') { ret = -14; goto done; }
        p = j_skip_ws(p + 1, vend);
        if (p >= vend || *p < '0' || *p > '9') { ret = -15; goto done; }
        uint32_t id = 0;
        while (p < vend && *p >= '0' && *p <= '9') {
            id = id * 10u + (uint32_t)(*p++ - '0');
        }
        if (n_vocab == vcap) {
            vcap *= 2u;
            uint32_t *nv = (uint32_t *)realloc(vids, (size_t)vcap * sizeof(uint32_t));
            if (!nv) { ret = -16; goto done; }
            vids = nv;
        }
        vids[n_vocab++] = id;
    }

    /* 2. Stream-parse "merges": [ ["a","b"] | "a b", ... ] */
    p = j_skip_ws(base + m_start, base + m_end);
    const uint8_t *mend = base + m_end;
    if (p >= mend || *p != '[') { ret = -20; goto done; }
    p++;
    first = 1;
    while (1) {
        p = j_skip_ws(p, mend);
        if (p >= mend) { ret = -21; goto done; }
        if (*p == ']') break;
        if (!first) {
            if (*p != ',') { ret = -22; goto done; }
            p = j_skip_ws(p + 1, mend);
        }
        first = 0;
        if (p >= mend) { ret = -23; goto done; }
        if (*p == '[') {
            p = j_skip_ws(p + 1, mend);
            p = j_parse_str_into(p, mend, &mbuf, &has_nul);
            if (!p || has_nul || jbuf_push(&mbuf, 0) != 0) { ret = -24; goto done; }
            p = j_skip_ws(p, mend);
            if (p >= mend || *p != ',') { ret = -25; goto done; }
            p = j_skip_ws(p + 1, mend);
            p = j_parse_str_into(p, mend, &mbuf, &has_nul);
            if (!p || has_nul || jbuf_push(&mbuf, 0) != 0) { ret = -26; goto done; }
            p = j_skip_ws(p, mend);
            if (p >= mend || *p != ']') { ret = -27; goto done; }
            p++;
        } else if (*p == '"') {
            size_t m0 = mbuf.len;
            p = j_parse_str_into(p, mend, &mbuf, &has_nul);
            if (!p || has_nul) { ret = -28; goto done; }
            uint8_t *sp = (uint8_t *)memchr(mbuf.buf + m0, ' ', mbuf.len - m0);
            if (!sp) { ret = -29; goto done; }
            *sp = 0;
            if (jbuf_push(&mbuf, 0) != 0) { ret = -30; goto done; }
        } else {
            ret = -31;
            goto done;
        }
        n_merges++;
    }

    /* 3. Compute exact vocab_size (n_vocab + added not in vocab) & optional eos_id */
    uint32_t vht_sz = 1u;
    while (vht_sz < n_vocab * 2u + 16u) vht_sz <<= 1;
    uint32_t vht_mask = vht_sz - 1u;
    VocabHtSlot *vht = (VocabHtSlot *)malloc((size_t)vht_sz * sizeof(VocabHtSlot));
    if (!vht) { ret = -32; goto done; }
    for (uint32_t i = 0; i < vht_sz; i++) vht[i].len = 0xFFFFFFFFu;
    size_t vpos = 0;
    for (uint32_t i = 0; i < n_vocab; i++) {
        const uint8_t *nul = (const uint8_t *)memchr(vbuf.buf + vpos, 0, vbuf.len - vpos);
        uint32_t slen = (uint32_t)(nul - (vbuf.buf + vpos));
        uint64_t h = vht_hash(vbuf.buf + vpos, slen);
        uint32_t idx = (uint32_t)h & vht_mask;
        while (vht[idx].len != 0xFFFFFFFFu) idx = (idx + 1u) & vht_mask;
        vht[idx].h = h;
        vht[idx].off = (uint32_t)vpos;
        vht[idx].len = slen;
        vht[idx].id = vids[i];
        vpos += (size_t)slen + 1u;
    }
    uint32_t extra_sp = 0;
    const SpecialEntry *sps = (const SpecialEntry *)specials_raw;
    for (uint32_t i = 0; i < n_special; i++) {
        uint32_t dummy = 0;
        if (!vht_find(vht, vht_mask, vbuf.buf, (const uint8_t *)sps[i].text, sps[i].len, &dummy)) {
            extra_sp++;
        }
    }
    if (eos_tok_utf8 && eos_tok_len > 0) {
        uint32_t eid = 0;
        if (vht_find(vht, vht_mask, vbuf.buf, eos_tok_utf8, eos_tok_len, &eid)) {
            *out_eos_id = (int64_t)eid;
        }
    }
    free(vht);

    uint32_t vocab_size = n_vocab + extra_sp;
    *out_vocab_size = vocab_size;
    uint32_t ht_bits = (pretok_mode == 3u) ? ((n_merges > 450000u) ? 21u : 20u) : 20u;
    uint32_t direct_bits = (pretok_mode == 3u) ? 19u : ((n_vocab <= 160000u) ? 18u : 19u);

    ret = cetris_bpe_build_bin_raw(
        out_path,
        vbuf.buf, vbuf.len,
        vids, n_vocab,
        mbuf.buf ? mbuf.buf : (const uint8_t *)"", mbuf.len, n_merges, ht_bits,
        ucat, direct_bits,
        specials_raw, n_special, vocab_size,
        pretok_mode, ignore_merges
    );

done:
    free(vids);
    free(vbuf.buf);
    free(mbuf.buf);
    munmap((void *)base, fsz);
    return ret;
}

#endif /* CETRIS_TU_BUILD */


static inline uint8_t get_ucat(const uint8_t *ucat, uint32_t cp) {
    if (__builtin_expect(cp < 0x80u, 1)) return ASCII_CAT[cp];
    if (cp > 0x10FFFFu) return 0;
    uint8_t b = ucat[cp >> 1];
    return (cp & 1u) ? (b >> 4) : (b & 0x0Fu);
}

static inline int is_letter(uint8_t c)  { return c >= 1 && c <= 3; }
static inline int is_upper_m(uint8_t c) { return c >= 2 && c <= 4; }
static inline int is_lower_m(uint8_t c) { return c == 1 || c == 3 || c == 4; }
static inline int is_both_m(uint8_t c)  { return c == 3 || c == 4; }
static inline int is_num(uint8_t c)     { return c == 5; }
static inline int is_space(uint8_t c)   { return c == 6; }
static inline int is_punct(uint8_t c)   { return c == 0 || c == 4; }

static inline int lookup_direct11(const CetrisBpe *bpe, const uint8_t *s, size_t n,
                                  uint32_t h32, uint32_t *out_id) {
    uint32_t idx = h32 & bpe->direct_mask;
    const Direct11Entry *dht = bpe->direct_ht;
    uint32_t mask = bpe->direct_mask;
    for (;;) {
        uint8_t elen = dht[idx].len;
        if (elen == 0) return 0;
        if (elen == (uint8_t)n && bytes_eq_short(dht[idx].bytes, s, n)) {
            *out_id = dht[idx].tok_id;
            return 1;
        }
        idx = (idx + 1u) & mask;
    }
}

static inline int lookup_direct_long(const CetrisBpe *bpe, const uint8_t *s, size_t n, uint32_t *out_id) {
    if (!bpe->long_ht) return 0;
    uint32_t h32 = hash_bytes_full32(s, n);
    uint32_t idx = h32 & bpe->long_mask;
    const DirectLongEntry *lht = bpe->long_ht;
    uint32_t mask = bpe->long_mask;
    for (;;) {
        uint32_t elen = lht[idx].len;
        if (elen == 0) return 0;
        if (elen == (uint32_t)n && lht[idx].hash == h32 &&
            memcmp(bpe->long_pool + lht[idx].off, s, n) == 0) {
            *out_id = lht[idx].tok_id;
            return 1;
        }
        idx = (idx + 1u) & mask;
    }
}

typedef struct {
    uint32_t *data;
    size_t len;
    size_t cap;
} U32Vec;

typedef struct {
    int64_t *data;
    size_t len;
    size_t cap;
} I64Vec;

static inline void vec_ensure(U32Vec *v, size_t extra) {
    if (__builtin_expect(v->len + extra > v->cap, 0)) {
        size_t need = v->len + extra;
        size_t ncap = v->cap ? v->cap * 2 : 1024;
        while (ncap < need) ncap *= 2;
        v->data = (uint32_t *)realloc(v->data, ncap * sizeof(uint32_t));
        v->cap = ncap;
    }
}

static inline void vec_push(U32Vec *v, uint32_t val) {
    vec_ensure(v, 1);
    v->data[v->len++] = val;
}

static inline void i64_push(I64Vec *v, int64_t val) {
    if (__builtin_expect(v->len == v->cap, 0)) {
        v->cap = v->cap ? v->cap * 2 : 1024;
        v->data = (int64_t *)realloc(v->data, v->cap * sizeof(int64_t));
    }
    v->data[v->len++] = val;
}

typedef struct {
    uint64_t single_byte;
    uint64_t l1_hits;
    uint64_t direct_hits;
    uint64_t bpe_runs;
} BpeStats;

#if defined(CETRIS_TU_QWEN) || defined(CETRIS_TU_O200K)
static void encode_piece_slow(const CetrisBpe *bpe, const uint8_t *s, size_t n,
                              U32Vec *out, PieceCacheEntry *pe, uint32_t ph) {
    if (bpe->ignore_merges && n > 11) {
        uint32_t tid;
        if (lookup_direct_long(bpe, s, n, &tid)) {
            if (pe) {
                pe->hash = ph;
                pe->len = (uint8_t)n;
                pe->n_toks = 1;
                pe->toks[0] = tid;
                memcpy(pe->bytes, s, n);
            }
            vec_push(out, tid);
            return;
        }
    }

    uint32_t stack_buf[128];
    uint64_t pval_stack[128];
    uint32_t *ids = (n <= 128) ? stack_buf : (uint32_t *)malloc(n * sizeof(uint32_t));
    uint64_t *pval = (n <= 128) ? pval_stack : (uint64_t *)malloc(n * sizeof(uint64_t));
    for (size_t i = 0; i < n; i++) ids[i] = bpe->byte_to_id[s[i]];

    size_t m = bpe_merge_multipass(bpe, ids, pval, n);

    if (pe && m <= 2) {
        pe->hash = ph;
        pe->len = (uint8_t)n;
        pe->n_toks = (uint8_t)m;
        pe->toks[0] = ids[0];
        if (m == 2) pe->toks[1] = ids[1];
        memcpy(pe->bytes, s, n);
    }
    vec_ensure(out, m);
    memcpy(out->data + out->len, ids, m * sizeof(uint32_t));
    out->len += m;
    if (ids != stack_buf) free(ids);
    if (pval != pval_stack) free(pval);
}

static inline void encode_piece(const CetrisBpe *bpe, const uint8_t *s, size_t n,
                                U32Vec *out, PieceCacheEntry *pcache, BpeStats *st) {
    if (__builtin_expect(n == 1, 0)) {
#if ENABLE_STATS
        st->single_byte++;
#endif
        vec_push(out, bpe->byte_to_id[s[0]]);
        return;
    }
    uint32_t ph = 0;
    PieceCacheEntry *pe = NULL;
    if (__builtin_expect(n <= 18, 1)) {
        ph = hash_bytes32(s, n);
#if PREFETCH_DIRECT
        if (n <= 11) __builtin_prefetch(&bpe->direct_ht[ph & bpe->direct_mask], 0, 1);
#endif
#if PCACHE_BITS > 0
        pe = &pcache[ph & PCACHE_MASK];
        if (__builtin_expect(pe->hash == ph && pe->len == (uint8_t)n &&
                             bytes_eq_short(pe->bytes, s, n), 1)) {
#if ENABLE_STATS
            st->l1_hits++;
#endif
            uint8_t m = pe->n_toks;
            vec_ensure(out, m);
            out->data[out->len] = pe->toks[0];
            if (m == 2) out->data[out->len + 1] = pe->toks[1];
            out->len += m;
            return;
        }
#else
        (void)pcache;
#endif
        if (__builtin_expect(n <= 11, 1)) {
            uint32_t tid;
            if (__builtin_expect(lookup_direct11(bpe, s, n, ph, &tid), 1)) {
#if ENABLE_STATS
                st->direct_hits++;
#endif
#if PCACHE_BITS > 0 && PCACHE_STORE_DIRECT
                pe->hash = ph;
                pe->len = (uint8_t)n;
                pe->n_toks = 1;
                pe->toks[0] = tid;
                memcpy(pe->bytes, s, n);
#endif
                vec_push(out, tid);
                return;
            }
        }
    }
#if ENABLE_STATS
    st->bpe_runs++;
#else
    (void)st;
#endif
    encode_piece_slow(bpe, s, n, out, pe, ph);
}

/* ==================== 8-Byte SWAR Forward-Seeking Scanners ==================== */
static inline size_t scan_swar_ascii_alpha(const uint8_t *s, size_t pos, size_t len) {
    if (pos + 8 <= len) {
        uint64_t w;
        memcpy(&w, s + pos, 8);
        uint64_t wl = (w & 0x7F7F7F7F7F7F7F7FULL) | 0x2020202020202020ULL;
        uint64_t not_alpha = (~(wl + 0x1F1F1F1F1F1F1F1FULL) | (wl + 0x0505050505050505ULL) | w) & 0x8080808080808080ULL;
        if (not_alpha) return pos + (size_t)(__builtin_ctzll(not_alpha) >> 3);
        pos += 8;
    }
#ifdef __AVX2__
    if (pos + 32 <= len) {
        const v32si8 v_20 = v32s_set1(0x20);
        const v32si8 v_31 = v32s_set1(31);
        const v32si8 v_lim = v32s_set1(-103);
        while (pos + 32 <= len) {
            v32si8 v;
            memcpy(&v, s + pos, 32);
            v32si8 cl = v | v_20;
            v32si8 bad = (v32si8)((cl + v_31) > v_lim);
            uint32_t mask = (uint32_t)__builtin_ia32_pmovmskb256((v32qi)bad);
            if (mask) return pos + (size_t)__builtin_ctz(mask);
            pos += 32;
        }
    }
#endif
    while (pos + 8 <= len) {
        uint64_t w;
        memcpy(&w, s + pos, 8);
        uint64_t wl = (w & 0x7F7F7F7F7F7F7F7FULL) | 0x2020202020202020ULL;
        uint64_t not_alpha = (~(wl + 0x1F1F1F1F1F1F1F1FULL) | (wl + 0x0505050505050505ULL) | w) & 0x8080808080808080ULL;
        if (not_alpha) return pos + (size_t)(__builtin_ctzll(not_alpha) >> 3);
        pos += 8;
    }
    while (pos < len) {
        uint8_t c = s[pos];
        if (c >= 0x80 || !is_letter(ASCII_CAT[c])) return pos;
        pos++;
    }
    return pos;
}

static inline size_t scan_swar_ascii_lower(const uint8_t *s, size_t pos, size_t len) {
    while (pos + 8 <= len) {
        uint64_t w;
        memcpy(&w, s + pos, 8);
        uint64_t w7 = w & 0x7F7F7F7F7F7F7F7FULL;
        uint64_t not_az = (~(w7 + 0x1F1F1F1F1F1F1F1FULL) | (w7 + 0x0505050505050505ULL) | w) & 0x8080808080808080ULL;
        if (not_az) return pos + (size_t)(__builtin_ctzll(not_az) >> 3);
        pos += 8;
    }
    while (pos < len) {
        uint8_t c = s[pos];
        if ((uint8_t)(c - 'a') >= 26u) return pos;
        pos++;
    }
    return pos;
}

static inline size_t scan_letters_tail(const uint8_t *ucat, const uint8_t *s, size_t pos, size_t len) {
    pos = scan_swar_ascii_alpha(s, pos, len);
    while (pos < len) {
        uint8_t c = s[pos];
        if (__builtin_expect(c < 0x80, 1)) {
            if (!is_letter(ASCII_CAT[c])) return pos;
            pos++;
        } else {
            size_t st = 0;
            uint32_t cp = decode_utf8(s + pos, len - pos, &st);
            if (!is_letter(get_ucat(ucat, cp))) return pos;
            pos += st;
        }
    }
    return pos;
}

#endif /* QWEN || O200K (shared piece encoder) */

#ifdef CETRIS_TU_QWEN
/* ==================== Pretokenizer 0: Qwen3 ==================== */
static inline size_t next_qwen3_piece(const uint8_t *ucat, const uint8_t *s, size_t len) {
    uint8_t c0 = s[0];
    if (__builtin_expect(c0 < 0x80, 1)) {
        if (__builtin_expect(c0 == '\'' && len >= 2, 0)) {
            uint8_t c1 = s[1] | 32;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
            if (len >= 3) {
                uint8_t c2 = s[2] | 32;
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
                    return 3;
            }
        }
        uint8_t cat0 = ASCII_CAT[c0];
        if (is_letter(cat0)) return scan_letters_tail(ucat, s, 1, len);
        if (c0 != '\r' && c0 != '\n' && !is_num(cat0) && len > 1) {
            uint8_t c1 = s[1];
            if (__builtin_expect(c1 < 0x80, 1)) {
                if (is_letter(ASCII_CAT[c1])) return scan_letters_tail(ucat, s, 2, len);
            } else {
                size_t st1 = 0;
                uint32_t cp1 = decode_utf8(s + 1, len - 1, &st1);
                if (is_letter(get_ucat(ucat, cp1))) return scan_letters_tail(ucat, s, 1 + st1, len);
            }
        }
        if (is_num(cat0)) return 1;
        if (is_punct(cat0) || (c0 == ' ' && len > 1 &&
            ((s[1] < 0x80) ? is_punct(ASCII_CAT[s[1]])
                           : is_punct(get_ucat(ucat, decode_utf8(s + 1, len - 1, &(size_t){0})))))) {
            size_t pos = (c0 == ' ') ? 1 : 0;
            while (pos < len) {
                uint8_t c = s[pos];
                if (__builtin_expect(c < 0x80, 1)) {
                    if (!is_punct(ASCII_CAT[c])) break;
                    pos++;
                } else {
                    size_t st = 0;
                    uint32_t cp = decode_utf8(s + pos, len - pos, &st);
                    if (!is_punct(get_ucat(ucat, cp))) break;
                    pos += st;
                }
            }
            while (pos < len && (s[pos] == '\r' || s[pos] == '\n')) pos++;
            return pos;
        }
        size_t pos = 1;
        size_t last_nl_end = (c0 == '\r' || c0 == '\n') ? 1 : 0;
        size_t prev_pos = 0;
        while (pos < len) {
            uint8_t c = s[pos];
            if (__builtin_expect(c < 0x80, 1)) {
                if (!is_space(ASCII_CAT[c])) break;
                prev_pos = pos;
                pos++;
                if (c == '\r' || c == '\n') last_nl_end = pos;
            } else {
                size_t st = 0;
                uint32_t cp = decode_utf8(s + pos, len - pos, &st);
                if (!is_space(get_ucat(ucat, cp))) break;
                prev_pos = pos;
                pos += st;
            }
        }
        if (last_nl_end > 0) return last_nl_end;
        if (pos == len) return pos;
        if (prev_pos > 0) return prev_pos;
        return pos;
    }

    size_t st0 = 0;
    uint32_t cp0 = decode_utf8(s, len, &st0);
    uint8_t cat0 = get_ucat(ucat, cp0);
    if (is_letter(cat0)) return scan_letters_tail(ucat, s, st0, len);
    if (!is_num(cat0) && st0 < len) {
        size_t st1 = 0;
        uint32_t cp1 = decode_utf8(s + st0, len - st0, &st1);
        if (is_letter(get_ucat(ucat, cp1))) return scan_letters_tail(ucat, s, st0 + st1, len);
    }
    if (is_num(cat0)) return st0;
    if (is_punct(cat0)) {
        size_t pos = st0;
        while (pos < len) {
            size_t st = 0;
            uint32_t cp = decode_utf8(s + pos, len - pos, &st);
            if (!is_punct(get_ucat(ucat, cp))) break;
            pos += st;
        }
        while (pos < len && (s[pos] == '\r' || s[pos] == '\n')) pos++;
        return pos;
    }
    if (is_space(cat0)) {
        size_t pos = st0, last_nl_end = 0, prev_pos = 0;
        while (pos < len) {
            size_t st = 0;
            uint32_t cp = decode_utf8(s + pos, len - pos, &st);
            if (!is_space(get_ucat(ucat, cp))) break;
            prev_pos = pos;
            pos += st;
            if (cp == '\r' || cp == '\n') last_nl_end = pos;
        }
        if (last_nl_end > 0) return last_nl_end;
        if (pos == len) return pos;
        if (prev_pos > 0) return prev_pos;
        return pos;
    }
    return st0;
}


void cetris_encode_segment_qwen3(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                                 U32Vec *out, PieceCacheEntry *pcache, BpeStats *st) {
    size_t pos = 0;
    while (pos < len) {
        size_t plen = next_qwen3_piece(bpe->ucat, s + pos, len - pos);
        if (__builtin_expect(plen == 0, 0)) plen = 1;
        encode_piece(bpe, s + pos, plen, out, pcache, st);
        pos += plen;
    }
}
#endif /* CETRIS_TU_QWEN (part 1) */

#ifdef CETRIS_TU_O200K
/* ==================== Pretokenizer 1 & 2: o200k & Tekken ==================== */
static inline size_t match_contraction(const uint8_t *s, size_t pos, size_t len) {
    if (pos + 2 <= len && s[pos] == '\'') {
        uint8_t c1 = s[pos + 1] | 32;
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (pos + 3 <= len) {
            uint8_t c2 = s[pos + 2] | 32;
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))
                return 3;
        }
    }
    return 0;
}

static inline size_t scan_lower_m_tail(const uint8_t *ucat, const uint8_t *s, size_t pos, size_t len) {
    pos = scan_swar_ascii_lower(s, pos, len);
    while (pos < len) {
        uint8_t c = s[pos];
        if (__builtin_expect(c < 0x80, 1)) {
            if ((uint8_t)(c - 'a') >= 26u) return pos;
            pos++;
        } else {
            size_t st = 0;
            uint32_t cp = decode_utf8(s + pos, len - pos, &st);
            if (!is_lower_m(get_ucat(ucat, cp))) return pos;
            pos += st;
        }
    }
    return pos;
}

static inline size_t match_u_star_l_plus(const uint8_t *ucat, const uint8_t *s, size_t start, size_t len) {
    size_t pos = start;
    size_t last_b_end = 0;
    while (pos < len) {
        uint8_t c = s[pos];
        if (__builtin_expect(c < 0x80, 1)) {
            if (!is_upper_m(ASCII_CAT[c])) break;
            pos++;
        } else {
            size_t st = 0;
            uint32_t cp = decode_utf8(s + pos, len - pos, &st);
            uint8_t cat = get_ucat(ucat, cp);
            if (!is_upper_m(cat)) break;
            pos += st;
            if (is_both_m(cat)) last_b_end = pos;
        }
    }
    size_t p_u = pos;
    pos = scan_lower_m_tail(ucat, s, pos, len);
    if (pos > p_u) return pos;
    if (last_b_end > 0) return last_b_end;
    return 0;
}

static inline size_t match_u_plus_l_star(const uint8_t *ucat, const uint8_t *s, size_t start, size_t len) {
    size_t pos = start;
    while (pos < len) {
        uint8_t c = s[pos];
        if (__builtin_expect(c < 0x80, 1)) {
            if (!is_upper_m(ASCII_CAT[c])) break;
            pos++;
        } else {
            size_t st = 0;
            uint32_t cp = decode_utf8(s + pos, len - pos, &st);
            if (!is_upper_m(get_ucat(ucat, cp))) break;
            pos += st;
        }
    }
    if (pos == start) return 0;
    return scan_lower_m_tail(ucat, s, pos, len);
}

static inline size_t next_o200k_piece(const uint8_t *ucat, const uint8_t *s, size_t len,
                                      int allow_contractions, int max_digits) {
    uint8_t c0 = s[0];
    if (__builtin_expect(c0 < 0x80, 1)) {
        /* Ultra-fast ASCII word paths (covers ~90%+ of English/code pieces) */
        if (c0 == ' ' && len > 1) {
            uint8_t c1 = s[1];
            if (__builtin_expect((uint8_t)(c1 - 'a') < 26u, 1)) {
                size_t end = scan_lower_m_tail(ucat, s, 2, len);
                if (allow_contractions) end += match_contraction(s, end, len);
                return end;
            }
            if ((uint8_t)(c1 - 'A') < 26u) {
                size_t pos = 2;
                while (pos < len && (uint8_t)(s[pos] - 'A') < 26u) pos++;
                if (pos == len || s[pos] < 0x80) {
                    if (pos < len && (uint8_t)(s[pos] - 'a') < 26u) {
                        pos = scan_lower_m_tail(ucat, s, pos + 1, len);
                    }
                    if (allow_contractions) pos += match_contraction(s, pos, len);
                    return pos;
                }
            }
        } else if ((uint8_t)(c0 - 'a') < 26u) {
            size_t end = scan_lower_m_tail(ucat, s, 1, len);
            if (allow_contractions) end += match_contraction(s, end, len);
            return end;
        } else if ((uint8_t)(c0 - 'A') < 26u) {
            size_t pos = 1;
            while (pos < len && (uint8_t)(s[pos] - 'A') < 26u) pos++;
            if (pos == len || s[pos] < 0x80) {
                if (pos < len && (uint8_t)(s[pos] - 'a') < 26u) {
                    pos = scan_lower_m_tail(ucat, s, pos + 1, len);
                }
                if (allow_contractions) pos += match_contraction(s, pos, len);
                return pos;
            }
        } else if ((uint8_t)(c0 - '0') < 10u) {
            size_t pos = 1;
            int cnt = 1;
            while (cnt < max_digits && pos < len) {
                uint8_t c = s[pos];
                if (__builtin_expect(c < 0x80, 1)) {
                    if ((uint8_t)(c - '0') >= 10u) break;
                    pos++;
                } else {
                    size_t st = 0;
                    uint32_t cp = decode_utf8(s + pos, len - pos, &st);
                    if (!is_num(get_ucat(ucat, cp))) break;
                    pos += st;
                }
                cnt++;
            }
            return pos;
        }
    }

    size_t st0 = 0;
    uint32_t cp0 = decode_utf8(s, len, &st0);
    uint8_t cat0 = get_ucat(ucat, cp0);
    int is_p0 = (cp0 != '\r' && cp0 != '\n' && !is_letter(cat0) && !is_num(cat0));

    if (is_p0 && st0 < len) {
        size_t end1 = match_u_star_l_plus(ucat, s, st0, len);
        if (end1 > 0) {
            if (allow_contractions) end1 += match_contraction(s, end1, len);
            return end1;
        }
    }
    if (is_upper_m(cat0) || is_lower_m(cat0)) {
        size_t end1 = match_u_star_l_plus(ucat, s, 0, len);
        if (end1 > 0) {
            if (allow_contractions) end1 += match_contraction(s, end1, len);
            return end1;
        }
    }

    if (is_p0 && st0 < len) {
        size_t end2 = match_u_plus_l_star(ucat, s, st0, len);
        if (end2 > 0) {
            if (allow_contractions) end2 += match_contraction(s, end2, len);
            return end2;
        }
    }
    if (is_upper_m(cat0)) {
        size_t end2 = match_u_plus_l_star(ucat, s, 0, len);
        if (end2 > 0) {
            if (allow_contractions) end2 += match_contraction(s, end2, len);
            return end2;
        }
    }

    if (is_num(cat0)) {
        size_t pos = st0;
        int cnt = 1;
        while (cnt < max_digits && pos < len) {
            size_t st = 0;
            uint32_t cp = decode_utf8(s + pos, len - pos, &st);
            if (!is_num(get_ucat(ucat, cp))) break;
            pos += st;
            cnt++;
        }
        return pos;
    }

    if (is_punct(cat0) || (cp0 == ' ' && st0 < len &&
        is_punct(get_ucat(ucat, decode_utf8(s + st0, len - st0, &(size_t){0}))))) {
        size_t pos = (cp0 == ' ') ? st0 : 0;
        while (pos < len) {
            uint8_t c = s[pos];
            if (__builtin_expect(c < 0x80, 1)) {
                if (!is_punct(ASCII_CAT[c])) break;
                pos++;
            } else {
                size_t st = 0;
                uint32_t cp = decode_utf8(s + pos, len - pos, &st);
                if (!is_punct(get_ucat(ucat, cp))) break;
                pos += st;
            }
        }
        while (pos < len && (s[pos] == '\r' || s[pos] == '\n' || s[pos] == '/')) pos++;
        return pos;
    }

    if (is_space(cat0)) {
        size_t pos = st0;
        size_t last_nl_end = (cp0 == '\r' || cp0 == '\n') ? st0 : 0;
        size_t prev_pos = 0;
        while (pos < len) {
            uint8_t c = s[pos];
            if (__builtin_expect(c < 0x80, 1)) {
                if (!is_space(ASCII_CAT[c])) break;
                prev_pos = pos;
                pos++;
                if (c == '\r' || c == '\n') last_nl_end = pos;
            } else {
                size_t st = 0;
                uint32_t cp = decode_utf8(s + pos, len - pos, &st);
                if (!is_space(get_ucat(ucat, cp))) break;
                prev_pos = pos;
                pos += st;
                if (cp == '\r' || cp == '\n') last_nl_end = pos;
            }
        }
        if (last_nl_end > 0) return last_nl_end;
        if (pos == len) return pos;
        if (prev_pos > 0) return prev_pos;
        return pos;
    }

    return st0;
}


void cetris_encode_segment_o200k(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                                 U32Vec *out, PieceCacheEntry *pcache, BpeStats *st, int is_o200k) {
    size_t pos = 0;
    if (is_o200k) {
        while (pos < len) {
            size_t plen = next_o200k_piece(bpe->ucat, s + pos, len - pos, 1, 3);
            if (__builtin_expect(plen == 0, 0)) plen = 1;
            encode_piece(bpe, s + pos, plen, out, pcache, st);
            pos += plen;
        }
    } else {
        while (pos < len) {
            size_t plen = next_o200k_piece(bpe->ucat, s + pos, len - pos, 0, 1);
            if (__builtin_expect(plen == 0, 0)) plen = 1;
            encode_piece(bpe, s + pos, plen, out, pcache, st);
            pos += plen;
        }
    }
}
#endif /* CETRIS_TU_O200K */

#ifdef CETRIS_TU_GEMMA
/* ==================== Pretokenizer 3: Gemma 4 (Zero-Rehash O(N log N) Heap BPE) ==================== */
static inline void gemma_scratch_ensure(GemmaScratch *gs, size_t need) {
    if (__builtin_expect(need > gs->cap, 0)) {
        size_t ncap = gs->cap ? gs->cap * 2 : 4096;
        while (ncap < need) ncap *= 2;
        gs->ids   = (uint32_t *)realloc(gs->ids,   ncap * sizeof(uint32_t));
        gs->prev  = (int32_t *) realloc(gs->prev,  ncap * sizeof(int32_t));
        gs->next  = (int32_t *) realloc(gs->next,  ncap * sizeof(int32_t));
        gs->alive = (uint8_t *) realloc(gs->alive, ncap);
        gs->ver   = (uint32_t *)realloc(gs->ver,   ncap * sizeof(uint32_t));
        gs->cap   = ncap;
    }
}

static inline void heap_push(HeapItem **arr, size_t *len, size_t *cap,
                             uint32_t rank, uint32_t pos, uint32_t merged,
                             uint32_t right, uint32_t ver_i, uint32_t ver_j) {
    if (__builtin_expect(*len == *cap, 0)) {
        *cap = (*cap) ? (*cap) * 2 : 4096;
        *arr = (HeapItem *)realloc(*arr, (*cap) * sizeof(HeapItem));
    }
    uint64_t key = ((uint64_t)rank << 32) | (uint64_t)pos;
    size_t i = (*len)++;
    HeapItem *h = *arr;
    while (i > 0) {
        size_t par = (i - 1) >> 1;
        if (h[par].key <= key) break;
        h[i] = h[par];
        i = par;
    }
    h[i].key = key;
    h[i].merged = merged;
    h[i].right = right;
    h[i].ver_i = ver_i;
    h[i].ver_j = ver_j;
}

static inline HeapItem heap_pop(HeapItem *h, size_t *len) {
    HeapItem top = h[0];
    size_t n = --(*len);
    if (n > 0) {
        HeapItem last = h[n];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1;
            if (l >= n) break;
            size_t r = l + 1;
            size_t sm = (r < n && h[r].key < h[l].key) ? r : l;
            if (last.key <= h[sm].key) break;
            h[i] = h[sm];
            i = sm;
        }
        h[i] = last;
    }
    return top;
}

static void encode_gemma4_piece_slow(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                                     U32Vec *out, GemmaPcacheEntry *ge, uint32_t ph, GemmaScratch *gs) {
    const uint32_t *bmp = bpe->bmp_to_id;
    const uint32_t *b2id = bpe->byte_to_id;

    /* Fast L1 stack path with cached-pval + SAFE-bit merge_multipass (len <= 64) */
    if (__builtin_expect(len <= 64, 1)) {
        uint32_t ids[64];
        uint64_t pval[64];
        size_t n = 0, pos = 0;
        while (pos < len) {
            uint8_t c0 = s[pos];
            if (__builtin_expect(c0 < 0x80u, 1)) {
                uint32_t cp = (c0 == ' ') ? 0x2581u : (uint32_t)c0;
                uint32_t tid = bmp[cp];
                ids[n++] = (tid != 0xFFFFFFFFu) ? tid : b2id[c0];
                pos++;
            } else {
                size_t st = 0;
                uint32_t cp = decode_utf8(s + pos, len - pos, &st);
                uint32_t tid = 0xFFFFFFFFu;
                if (cp < 0x10000u) tid = bmp[cp];
                else lookup_direct_long(bpe, s + pos, st, &tid);
                if (tid != 0xFFFFFFFFu) ids[n++] = tid;
                else { for (size_t k = 0; k < st; k++) ids[n++] = b2id[s[pos + k]]; }
                pos += st;
            }
        }
        size_t m = bpe_merge_multipass(bpe, ids, pval, n);
        if (ge && m <= 6) {
            ge->hash = ph;
            ge->len = (uint8_t)len;
            ge->n_toks = (uint8_t)m;
            memcpy(ge->toks, ids, m * sizeof(uint32_t));
            memcpy(ge->bytes, s, len);
        }
        vec_ensure(out, m);
        memcpy(out->data + out->len, ids, m * sizeof(uint32_t));
        out->len += m;
        return;
    }

    /* Long piece fallback: O(N log N) version-checked min-heap BPE */
    gemma_scratch_ensure(gs, len + 16);
    uint32_t *ids = gs->ids;
    size_t n = 0, pos = 0;
    while (pos < len) {
        if (__builtin_expect(n + 4 > gs->cap, 0)) {
            gemma_scratch_ensure(gs, n + 64);
            ids = gs->ids;
        }
        uint8_t c0 = s[pos];
        if (__builtin_expect(c0 < 0x80u, 1)) {
            uint32_t cp = (c0 == ' ') ? 0x2581u : (uint32_t)c0;
            uint32_t tid = bmp[cp];
            ids[n++] = (tid != 0xFFFFFFFFu) ? tid : b2id[c0];
            pos++;
        } else {
            size_t st = 0;
            uint32_t cp = decode_utf8(s + pos, len - pos, &st);
            uint32_t tid = 0xFFFFFFFFu;
            if (cp < 0x10000u) tid = bmp[cp];
            else lookup_direct_long(bpe, s + pos, st, &tid);
            if (tid != 0xFFFFFFFFu) ids[n++] = tid;
            else { for (size_t k = 0; k < st; k++) ids[n++] = b2id[s[pos + k]]; }
            pos += st;
        }
    }
    if (n == 0) return;
    if (n == 1) { vec_push(out, ids[0]); return; }

    int32_t *prev = gs->prev;
    int32_t *next = gs->next;
    uint8_t *alive = gs->alive;
    uint32_t *ver = gs->ver;
    for (size_t i = 0; i < n; i++) {
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1 < n) ? (int32_t)(i + 1) : -1;
        alive[i] = 1;
        ver[i] = 0;
    }

    size_t hlen = 0;
    for (size_t i = 0; i + 1 < n; i++) {
        uint32_t r, mg;
        if (lookup_merge(bpe, ids[i], ids[i + 1], &r, &mg)) {
            heap_push(&gs->heap, &hlen, &gs->hcap, r, (uint32_t)i, mg, (uint32_t)(i + 1), 0u, 0u);
        }
    }

    while (hlen > 0) {
        HeapItem top = heap_pop(gs->heap, &hlen);
        uint32_t i = (uint32_t)(top.key & 0xFFFFFFFFu);
        uint32_t j = top.right;
        if (!alive[i] || (uint32_t)next[i] != j || !alive[j] ||
            ver[i] != top.ver_i || ver[j] != top.ver_j) {
            continue;
        }
        ids[i] = top.merged;
        ver[i]++;
        alive[j] = 0;
        int32_t nj = next[j];
        next[i] = nj;
        if (nj >= 0) prev[nj] = (int32_t)i;

        int32_t pi = prev[i];
        if (pi >= 0) {
            uint32_t r, mg;
            if (lookup_merge(bpe, ids[pi], ids[i], &r, &mg)) {
                heap_push(&gs->heap, &hlen, &gs->hcap, r, (uint32_t)pi, mg, i, ver[pi], ver[i]);
            }
        }
        if (nj >= 0) {
            uint32_t r, mg;
            if (lookup_merge(bpe, ids[i], ids[nj], &r, &mg)) {
                heap_push(&gs->heap, &hlen, &gs->hcap, r, i, mg, (uint32_t)nj, ver[i], ver[nj]);
            }
        }
    }

    vec_ensure(out, n);
    uint32_t *dst = out->data + out->len;
    size_t emitted = 0;
    int32_t cur = 0;
    while (cur >= 0) {
        dst[emitted++] = ids[cur];
        cur = next[cur];
    }
    out->len += emitted;
}

static inline void encode_gemma4_piece(const CetrisBpe *bpe, const uint8_t *s, size_t n,
                                       U32Vec *out, GemmaPcacheEntry *gpcache, GemmaScratch *gs, BpeStats *st) {
    (void)st;
    if (__builtin_expect(n == 1 && s[0] < 0x80u, 0)) {
        uint32_t cp = (s[0] == ' ') ? 0x2581u : (uint32_t)s[0];
        uint32_t tid = bpe->bmp_to_id[cp];
        vec_push(out, (tid != 0xFFFFFFFFu) ? tid : bpe->byte_to_id[s[0]]);
        return;
    }
    uint32_t ph = 0;
    GemmaPcacheEntry *ge = NULL;
    if (__builtin_expect(n <= 34, 1)) {
        ph = (n <= 18) ? hash_bytes32(s, n) : hash_bytes_full32(s, n);
        ge = &gpcache[ph & GEMMA_PCACHE_MASK];
        if (__builtin_expect(ge->hash == ph && ge->len == (uint8_t)n &&
                             ((n <= 18) ? cetris_eq_short(ge->bytes, s, n) : (memcmp(ge->bytes, s, n) == 0)), 1)) {
            uint8_t m = ge->n_toks;
            vec_ensure(out, m);
            memcpy(out->data + out->len, ge->toks, m * sizeof(uint32_t));
            out->len += m;
            return;
        }
        if (__builtin_expect(n <= 11, 1)) {
            uint32_t tid;
            if (__builtin_expect(lookup_direct11(bpe, s, n, ph, &tid), 1)) {
                vec_push(out, tid);
                return;
            }
        }
    }
    encode_gemma4_piece_slow(bpe, s, n, out, ge, ph, gs);
}

static inline uint64_t swar_has_byte(uint64_t w, uint8_t b) {
    uint64_t z = w ^ (0x0101010101010101ULL * (uint64_t)b);
    return (z - 0x0101010101010101ULL) & ~z & 0x8080808080808080ULL;
}

void cetris_encode_segment_gemma4(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                                  U32Vec *out, GemmaPcacheEntry *gpcache, GemmaScratch *gs, BpeStats *st) {
    /* Lossless SWAR barrier split:
     *  - '\t': 0 merges cross in EITHER direction (non-\t -> \t* = 0, *\t -> non-\t = 0)
     *  - '\n': 0 merges cross non-\n -> \n*
     *  - ' ' : only ('>', '▁</') crosses non-▁ -> ▁*
     */
#ifdef __AVX2__
    const v32qi v_sp = v32_set1(' ');
    const v32qi v_nl = v32_set1('\n');
    const v32qi v_tb = v32_set1('\t');
#endif
    size_t pos = 0;
    while (pos < len) {
        if (__builtin_expect(s[pos] == '\t', 0)) {
            size_t p_end = pos + 1;
            while (p_end < len && s[p_end] == '\t') p_end++;
            encode_gemma4_piece(bpe, s + pos, p_end - pos, out, gpcache, gs, st);
            pos = p_end;
            continue;
        }
        size_t p_end = pos + 1;
        while (p_end < len) {
#ifdef __AVX2__
            while (p_end + 32 <= len) {
                v32qi v;
                memcpy(&v, s + p_end, 32);
                v32qi eq = (v == v_sp) | (v == v_nl) | (v == v_tb);
                uint32_t mask = (uint32_t)__builtin_ia32_pmovmskb256(eq);
                if (mask) {
                    p_end += (size_t)__builtin_ctz(mask);
                    goto gemma_bar_hit;
                }
                p_end += 32;
            }
#endif
            while (p_end + 8 <= len) {
                uint64_t w;
                memcpy(&w, s + p_end, 8);
                uint64_t hit = swar_has_byte(w, ' ') | swar_has_byte(w, '\n') | swar_has_byte(w, '\t');
                if (hit) {
                    p_end += (size_t)(__builtin_ctzll(hit) >> 3);
                    break;
                }
                p_end += 8;
            }
        gemma_bar_hit:
            if (p_end >= len) break;
            uint8_t c = s[p_end];
            if (c == ' ') {
                uint8_t prev_c = s[p_end - 1];
                if (prev_c != ' ' && prev_c != '>' &&
                    !(p_end >= 3 && s[p_end - 3] == 0xE2 && s[p_end - 2] == 0x96 && prev_c == 0x81)) {
                    break;
                }
            } else if (c == '\n') {
                if (s[p_end - 1] != '\n') break;
            } else if (c == '\t') {
                break;
            }
            p_end++;
        }
        encode_gemma4_piece(bpe, s + pos, p_end - pos, out, gpcache, gs, st);
        pos = p_end;
    }
}

#endif /* CETRIS_TU_GEMMA */

#ifdef CETRIS_TU_CORE
#if defined(CETRIS_TU_ALL_DIALECTS)
extern void cetris_encode_segment_qwen3(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                                        U32Vec *out, PieceCacheEntry *pcache, BpeStats *st);
extern void cetris_encode_segment_o200k(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                                        U32Vec *out, PieceCacheEntry *pcache, BpeStats *st, int is_o200k);
extern void cetris_encode_segment_gemma4(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                                         U32Vec *out, GemmaPcacheEntry *gpcache, GemmaScratch *gs, BpeStats *st);
#endif

static void encode_segment(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                           U32Vec *out, PieceCacheEntry *pcache, GemmaPcacheEntry *gpcache, GemmaScratch *gs, BpeStats *st) {
    uint32_t mode = bpe->pretok_mode;
#if defined(CETRIS_TU_GEMMA) || defined(CETRIS_TU_ALL_DIALECTS)
    if (mode == PRETOK_GEMMA4) {
        cetris_encode_segment_gemma4(bpe, s, len, out, gpcache, gs, st);
        return;
    }
#endif
#if defined(CETRIS_TU_QWEN) || defined(CETRIS_TU_ALL_DIALECTS)
    if (mode == PRETOK_QWEN3) {
        cetris_encode_segment_qwen3(bpe, s, len, out, pcache, st);
        return;
    }
#endif
#if defined(CETRIS_TU_O200K) || defined(CETRIS_TU_ALL_DIALECTS)
    if (mode == PRETOK_O200K) {
        cetris_encode_segment_o200k(bpe, s, len, out, pcache, st, 1);
        return;
    }
    if (mode == PRETOK_TEKKEN) {
        cetris_encode_segment_o200k(bpe, s, len, out, pcache, st, 0);
        return;
    }
#endif
    (void)mode; (void)bpe; (void)s; (void)len; (void)out; (void)pcache; (void)gpcache; (void)gs; (void)st;
}

static inline int match_special_at(const CetrisBpe *bpe, const uint8_t *s, size_t pos, size_t len,
                                   uint32_t *out_id, uint32_t *out_len) {
    uint8_t c0 = s[pos];
    uint8_t c1 = (pos + 1 < len) ? s[pos + 1] : 0u;
    uint32_t bk = sp_bucket_key(c0, c1);
    uint32_t b0 = bpe->sp_bucket_off[bk];
    uint32_t b1 = bpe->sp_bucket_off[bk + 1];
    for (uint32_t k = b0; k < b1; k++) {
        uint32_t slen = bpe->specials[k].len;
        if (pos + slen <= len && memcmp(s + pos, bpe->specials[k].text, slen) == 0) {
            *out_id = bpe->specials[k].id;
            *out_len = slen;
            return 1;
        }
    }
    return 0;
}

static void encode_doc(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                       U32Vec *out, PieceCacheEntry *pcache, GemmaPcacheEntry *gpcache, GemmaScratch *gs, BpeStats *st) {
    if (bpe->n_special == 0) {
        encode_segment(bpe, s, len, out, pcache, gpcache, gs, st);
        return;
    }

    size_t pos = 0, seg_start = 0;
    if (bpe->n_sp_triggers == 1) {
        uint8_t trig = bpe->sp_triggers[0];
        while (pos < len) {
            const uint8_t *hit = (const uint8_t *)memchr(s + pos, trig, len - pos);
            if (!hit) break;
            pos = (size_t)(hit - s);
            uint32_t sid, slen;
            if (match_special_at(bpe, s, pos, len, &sid, &slen)) {
                if (pos > seg_start) encode_segment(bpe, s + seg_start, pos - seg_start, out, pcache, gpcache, gs, st);
                vec_push(out, sid);
                pos += slen;
                seg_start = pos;
                continue;
            }
            pos++;
        }
    } else if (bpe->n_sp_triggers == 2) {
        uint8_t t0 = bpe->sp_triggers[0], t1 = bpe->sp_triggers[1];
#ifdef __AVX2__
        const v32qi vt0 = v32_set1((char)t0);
        const v32qi vt1 = v32_set1((char)t1);
        while (pos + 32 <= len) {
            v32qi v;
            memcpy(&v, s + pos, 32);
            v32qi eq = (v == vt0) | (v == vt1);
            uint32_t mask = (uint32_t)__builtin_ia32_pmovmskb256(eq);
            while (mask) {
                uint32_t off = (uint32_t)__builtin_ctz(mask);
                size_t hit_pos = pos + off;
                uint32_t sid, slen;
                if (match_special_at(bpe, s, hit_pos, len, &sid, &slen)) {
                    if (hit_pos > seg_start) encode_segment(bpe, s + seg_start, hit_pos - seg_start, out, pcache, gpcache, gs, st);
                    vec_push(out, sid);
                    pos = hit_pos + slen;
                    seg_start = pos;
                    goto next_sp2_avx;
                }
                mask &= mask - 1u;
            }
            pos += 32;
        next_sp2_avx:;
        }
#endif
        while (pos < len) {
            uint8_t c = s[pos];
            if (__builtin_expect(c == t0 || c == t1, 0)) {
                uint32_t sid, slen;
                if (match_special_at(bpe, s, pos, len, &sid, &slen)) {
                    if (pos > seg_start) encode_segment(bpe, s + seg_start, pos - seg_start, out, pcache, gpcache, gs, st);
                    vec_push(out, sid);
                    pos += slen;
                    seg_start = pos;
                    continue;
                }
            }
            pos++;
        }
    } else {
#ifdef __AVX2__
        uint8_t lo_dup[32], hi_dup[32];
        memcpy(lo_dup, bpe->sp_lo_lut, 16);
        memcpy(lo_dup + 16, bpe->sp_lo_lut, 16);
        memcpy(hi_dup, bpe->sp_hi_lut, 16);
        memcpy(hi_dup + 16, bpe->sp_hi_lut, 16);
        v32qi v_lo_lut, v_hi_lut;
        memcpy(&v_lo_lut, lo_dup, 32);
        memcpy(&v_hi_lut, hi_dup, 32);
        const v32qi v_0f = v32_set1(0x0F);
        const v32qi v_zero = v32_set1(0);
        while (pos + 32 <= len) {
            v32qi v;
            memcpy(&v, s + pos, 32);
            v32qi lo = __builtin_ia32_pshufb256(v_lo_lut, v & v_0f);
            v32qi hi = __builtin_ia32_pshufb256(v_hi_lut, ((v32qi)__builtin_ia32_psrlwi256((v16hi)v, 4)) & v_0f);
            v32qi eq0 = ((lo & hi) == v_zero);
            uint32_t mask = ~(uint32_t)__builtin_ia32_pmovmskb256(eq0);
            while (mask) {
                uint32_t off = (uint32_t)__builtin_ctz(mask);
                size_t hit_pos = pos + off;
                if (bpe->sp_first_bitmap[s[hit_pos]]) {
                    uint32_t sid, slen;
                    if (match_special_at(bpe, s, hit_pos, len, &sid, &slen)) {
                        if (hit_pos > seg_start) encode_segment(bpe, s + seg_start, hit_pos - seg_start, out, pcache, gpcache, gs, st);
                        vec_push(out, sid);
                        pos = hit_pos + slen;
                        seg_start = pos;
                        goto next_spm_avx;
                    }
                }
                mask &= mask - 1u;
            }
            pos += 32;
        next_spm_avx:;
        }
#endif
        while (pos < len) {
            if (__builtin_expect(bpe->sp_first_bitmap[s[pos]], 0)) {
                uint32_t sid, slen;
                if (match_special_at(bpe, s, pos, len, &sid, &slen)) {
                    if (pos > seg_start) encode_segment(bpe, s + seg_start, pos - seg_start, out, pcache, gpcache, gs, st);
                    vec_push(out, sid);
                    pos += slen;
                    seg_start = pos;
                    continue;
                }
            }
            pos++;
        }
    }
    if (len > seg_start) encode_segment(bpe, s + seg_start, len - seg_start, out, pcache, gpcache, gs, st);
}

/* ==================== Thread Context Export for Fused Parquet->BPE ==================== */
typedef struct {
    PieceCacheEntry *pcache;
    GemmaPcacheEntry *gpcache;
    GemmaScratch *gs;
    int owns_pcache;
    int owns_gpcache;
    int owns_gs;
} CetrisBpeThreadCtx;

void cetris_bpe_thread_ctx_init(const CetrisBpe *bpe, int tid, CetrisBpeThreadCtx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
#if PCACHE_BITS > 0
    if (bpe->pretok_mode != PRETOK_GEMMA4) {
        if (bpe->pcaches && tid >= 0 && tid < 32) {
            ctx->pcache = bpe->pcaches[tid];
            if (!ctx->pcache) {
                if (posix_memalign((void **)&ctx->pcache, 64, PCACHE_SIZE * sizeof(PieceCacheEntry)) == 0) {
                    memset(ctx->pcache, 0, PCACHE_SIZE * sizeof(PieceCacheEntry));
                    bpe->pcaches[tid] = ctx->pcache;
                }
            }
        } else {
            if (posix_memalign((void **)&ctx->pcache, 64, PCACHE_SIZE * sizeof(PieceCacheEntry)) == 0) {
                memset(ctx->pcache, 0, PCACHE_SIZE * sizeof(PieceCacheEntry));
                ctx->owns_pcache = 1;
            }
        }
    }
#endif
    if (bpe->pretok_mode == PRETOK_GEMMA4) {
        if (bpe->gemma_pcaches && tid >= 0 && tid < 32) {
            ctx->gpcache = bpe->gemma_pcaches[tid];
            if (!ctx->gpcache) {
                if (posix_memalign((void **)&ctx->gpcache, 64, GEMMA_PCACHE_SIZE * sizeof(GemmaPcacheEntry)) == 0) {
                    memset(ctx->gpcache, 0, GEMMA_PCACHE_SIZE * sizeof(GemmaPcacheEntry));
                    bpe->gemma_pcaches[tid] = ctx->gpcache;
                }
            }
        } else {
            if (posix_memalign((void **)&ctx->gpcache, 64, GEMMA_PCACHE_SIZE * sizeof(GemmaPcacheEntry)) == 0) {
                memset(ctx->gpcache, 0, GEMMA_PCACHE_SIZE * sizeof(GemmaPcacheEntry));
                ctx->owns_gpcache = 1;
            }
        }
        if (bpe->gemma_scratches && tid >= 0 && tid < 32) {
            ctx->gs = bpe->gemma_scratches[tid];
            if (!ctx->gs) {
                ctx->gs = (GemmaScratch *)calloc(1, sizeof(GemmaScratch));
                bpe->gemma_scratches[tid] = ctx->gs;
            }
        } else {
            ctx->gs = (GemmaScratch *)calloc(1, sizeof(GemmaScratch));
            ctx->owns_gs = 1;
        }
    }
}

void cetris_bpe_thread_ctx_fini(CetrisBpeThreadCtx *ctx) {
    if (ctx->owns_pcache) free(ctx->pcache);
    if (ctx->owns_gpcache) free(ctx->gpcache);
    if (ctx->owns_gs) free_gemma_scratch(ctx->gs);
    ctx->pcache = NULL;
    ctx->gpcache = NULL;
    ctx->gs = NULL;
}

void cetris_bpe_encode_doc_ctx(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                               CetrisBpeThreadCtx *ctx,
                               uint32_t **out_data, size_t *out_len, size_t *out_cap) {
    U32Vec v = { *out_data, *out_len, *out_cap };
    BpeStats st;
    memset(&st, 0, sizeof(st));
    encode_doc(bpe, s, len, &v, ctx->pcache, ctx->gpcache, ctx->gs, &st);
    *out_data = v.data;
    *out_len = v.len;
    *out_cap = v.cap;
}


CetrisBpe *cetris_bpe_open(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(BpeHeader)) {
        close(fd);
        return NULL;
    }
    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return NULL;

    const BpeHeader *hdr = (const BpeHeader *)base;
    if (hdr->magic != 0x43425045u || hdr->version != 9u || hdr->hash_mode != (uint32_t)HASH_MODE) {
        munmap(base, (size_t)st.st_size);
        return NULL;
    }
    CetrisBpe *bpe = (CetrisBpe *)calloc(1, sizeof(CetrisBpe));
    if (!bpe) {
        munmap(base, (size_t)st.st_size);
        return NULL;
    }
    const uint8_t *p = (const uint8_t *)base + sizeof(BpeHeader);
    bpe->map_base = base;
    bpe->map_size = (size_t)st.st_size;
    bpe->byte_to_id = (const uint32_t *)p;
    p += 256 * sizeof(uint32_t);
    bpe->ucat = p;
    p += UCAT_BYTES;
    bpe->ht = (const MergeEntry *)p;
    bpe->ht_mask = hdr->ht_mask;
    p += (size_t)(hdr->ht_mask + 1) * sizeof(MergeEntry);
    bpe->direct_ht = (const Direct11Entry *)p;
    bpe->direct_mask = hdr->direct_mask;
    p += (size_t)(hdr->direct_mask + 1) * sizeof(Direct11Entry);
    if (hdr->long_mask > 0) {
        bpe->long_ht = (const DirectLongEntry *)p;
        bpe->long_mask = hdr->long_mask;
        p += (size_t)(hdr->long_mask + 1) * sizeof(DirectLongEntry);
        bpe->long_pool = p;
        p += hdr->long_pool_bytes;
    }
    bpe->sp_bucket_off = (const uint32_t *)p;
    p += 257 * sizeof(uint32_t);
    bpe->specials = (const SpecialEntry *)p;
    bpe->n_special = hdr->n_special;
    p += (size_t)hdr->n_special * sizeof(SpecialEntry);
    bpe->bmp_to_id = hdr->has_bmp_table ? (const uint32_t *)p : NULL;

    bpe->n_sp_triggers = hdr->n_sp_triggers;
    memcpy(bpe->sp_triggers, hdr->sp_triggers, 8);
    for (uint32_t i = 0; i < bpe->n_special; i++) {
        bpe->sp_first_bitmap[(uint8_t)bpe->specials[i].text[0]] = 1;
    }
    memset(bpe->sp_lo_lut, 0, 16);
    memset(bpe->sp_hi_lut, 0, 16);
    uint32_t sp_uniq = 0;
    for (uint32_t b = 0; b < 256; b++) {
        if (bpe->sp_first_bitmap[b]) {
            uint8_t bit = (uint8_t)(1u << (sp_uniq & 7u));
            bpe->sp_lo_lut[b & 0x0Fu] |= bit;
            bpe->sp_hi_lut[b >> 4]    |= bit;
            sp_uniq++;
        }
    }
    bpe->vocab_size = hdr->vocab_size;
    bpe->pretok_mode = hdr->pretok_mode;
    bpe->ignore_merges = hdr->ignore_merges;
    bpe->pcaches = (PieceCacheEntry **)calloc(32, sizeof(PieceCacheEntry *));
    bpe->gemma_scratches = (GemmaScratch **)calloc(32, sizeof(GemmaScratch *));
    bpe->gemma_pcaches = (GemmaPcacheEntry **)calloc(32, sizeof(GemmaPcacheEntry *));
    return bpe;
}

uint32_t cetris_bpe_vocab_size(const CetrisBpe *bpe) {
    return bpe ? bpe->vocab_size : 0u;
}

/* free_gemma_scratch hoisted as static inline above */

void cetris_bpe_close(CetrisBpe *bpe) {
    if (!bpe) return;
    if (bpe->pcaches) {
        for (int i = 0; i < 32; i++) free(bpe->pcaches[i]);
        free(bpe->pcaches);
    }
    if (bpe->gemma_scratches) {
        for (int i = 0; i < 32; i++) free_gemma_scratch(bpe->gemma_scratches[i]);
        free(bpe->gemma_scratches);
    }
    if (bpe->gemma_pcaches) {
        for (int i = 0; i < 32; i++) free(bpe->gemma_pcaches[i]);
        free(bpe->gemma_pcaches);
    }
    if (bpe->map_base) munmap(bpe->map_base, bpe->map_size);
    free(bpe);
}
void cetris_bpe_free(void *p) { free(p); }
#endif /* CETRIS_TU_CORE */



