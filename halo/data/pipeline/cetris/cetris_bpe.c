#ifdef __AVX2__
#include <immintrin.h>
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

#if HASH_MODE == 1 && defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

#define PRETOK_QWEN3  0u
#define PRETOK_O200K  1u
#define PRETOK_TEKKEN 2u
#define PRETOK_GEMMA4 3u

#define UCAT_BYTES 557056u

#if !defined(CETRIS_TU_BUILD) && !defined(CETRIS_TU_HOT) && !defined(CETRIS_TU_GEMMA)
#define CETRIS_TU_BUILD 1
#define CETRIS_TU_HOT 1
#define CETRIS_TU_GEMMA 1
#define CETRIS_LEGACY 1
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

typedef struct {
    uint32_t hash;
    uint32_t toks[2];
    uint8_t  len;
    uint8_t  n_toks;
    uint8_t  bytes[18];
} PieceCacheEntry; /* exact 32 bytes */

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
        h = _mm_crc32_u64(h, w);
        i += 8;
    }
    if (i + 4 <= n) {
        uint32_t w;
        memcpy(&w, s + i, 4);
        h = _mm_crc32_u32((uint32_t)h, w);
        i += 4;
    }
    while (i < n) h = _mm_crc32_u8((uint32_t)h, s[i++]);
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
            *out_merged = ht[idx].merged;
            return 1;
        }
        if (k == 0xFFFFFFFFFFFFFFFFULL) return 0;
        idx = (idx + 1u) & mask;
    }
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
    for (uint32_t r = 0; r < n_merges; r++) {
        uint64_t key = ((uint64_t)merge_left[r] << 32) | (uint64_t)merge_right[r];
        uint64_t h = key * 11400714819323198485ULL;
        uint32_t idx = (uint32_t)(h >> 32) & ht_mask;
        while (ht[idx].key != 0xFFFFFFFFFFFFFFFFULL) idx = (idx + 1u) & ht_mask;
        ht[idx].key = key;
        ht[idx].rank = r;
        ht[idx].merged = merge_out[r];
    }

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
    hdr.version = 8u;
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

CetrisBpe *cetris_bpe_open(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(BpeHeader)) {
        close(fd);
        return NULL;
    }
    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return NULL;
    madvise(base, (size_t)st.st_size, MADV_WILLNEED);

    const BpeHeader *hdr = (const BpeHeader *)base;
    if (hdr->magic != 0x43425045u || hdr->version != 8u || hdr->hash_mode != (uint32_t)HASH_MODE) {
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
#endif /* CETRIS_TU_BUILD */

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

#ifdef CETRIS_TU_HOT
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
    uint32_t *ids = (n <= 128) ? stack_buf : (uint32_t *)malloc(n * sizeof(uint32_t));
    for (size_t i = 0; i < n; i++) ids[i] = bpe->byte_to_id[s[i]];

    size_t m = n;
    while (m > 1) {
        uint32_t best_rank = 0xFFFFFFFFu;
        uint32_t best_merged = 0;
        size_t best_pos = (size_t)-1;
        for (size_t i = 0; i + 1 < m; i++) {
            uint32_t r, mg;
            if (lookup_merge(bpe, ids[i], ids[i + 1], &r, &mg)) {
                if (r < best_rank) {
                    best_rank = r;
                    best_merged = mg;
                    best_pos = i;
                }
            }
        }
        if (best_pos == (size_t)-1) break;
        ids[best_pos] = best_merged;
        if (best_pos + 2 < m) {
            memmove(&ids[best_pos + 1], &ids[best_pos + 2], (m - best_pos - 2) * sizeof(uint32_t));
        }
        m--;
    }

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
        const __m256i v_20 = _mm256_set1_epi8(0x20);
        const __m256i v_31 = _mm256_set1_epi8(31);
        const __m256i v_lim = _mm256_set1_epi8((char)-103);
        while (pos + 32 <= len) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(s + pos));
            __m256i cl = _mm256_or_si256(v, v_20);
            __m256i bad = _mm256_cmpgt_epi8(_mm256_add_epi8(cl, v_31), v_lim);
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(bad);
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

#endif /* CETRIS_TU_HOT (part 1) */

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

    /* Fast register/L1 stack path for short word pieces (n <= 48) */
    if (__builtin_expect(len <= 48, 1)) {
        uint32_t ids[64];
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
        size_t m = n;
        while (m > 1) {
            uint32_t best_r = 0xFFFFFFFFu, best_m = 0;
            size_t best_i = (size_t)-1;
            for (size_t i = 0; i + 1 < m; i++) {
                uint32_t r, mg;
                if (lookup_merge(bpe, ids[i], ids[i + 1], &r, &mg) && r < best_r) {
                    best_r = r; best_m = mg; best_i = i;
                }
            }
            if (best_i == (size_t)-1) break;
            ids[best_i] = best_m;
            if (best_i + 2 < m) memmove(&ids[best_i + 1], &ids[best_i + 2], (m - best_i - 2) * sizeof(uint32_t));
            m--;
        }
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
                             memcmp(ge->bytes, s, n) == 0, 1)) {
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
    const __m256i v_sp = _mm256_set1_epi8(' ');
    const __m256i v_nl = _mm256_set1_epi8('\n');
    const __m256i v_tb = _mm256_set1_epi8('\t');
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
                __m256i v = _mm256_loadu_si256((const __m256i *)(s + p_end));
                __m256i eq = _mm256_or_si256(
                    _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sp), _mm256_cmpeq_epi8(v, v_nl)),
                    _mm256_cmpeq_epi8(v, v_tb)
                );
                uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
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

#ifdef CETRIS_TU_HOT
extern void cetris_encode_segment_gemma4(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                                         U32Vec *out, GemmaPcacheEntry *gpcache, GemmaScratch *gs, BpeStats *st);

static void encode_segment(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                           U32Vec *out, PieceCacheEntry *pcache, GemmaPcacheEntry *gpcache, GemmaScratch *gs, BpeStats *st) {
    size_t pos = 0;
    uint32_t mode = bpe->pretok_mode;
    if (mode == PRETOK_GEMMA4) {
        cetris_encode_segment_gemma4(bpe, s, len, out, gpcache, gs, st);
        return;
    }
    if (mode == PRETOK_QWEN3) {
        while (pos < len) {
            size_t plen = next_qwen3_piece(bpe->ucat, s + pos, len - pos);
            if (__builtin_expect(plen == 0, 0)) plen = 1;
            encode_piece(bpe, s + pos, plen, out, pcache, st);
            pos += plen;
        }
    } else if (mode == PRETOK_O200K) {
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
        const __m256i vt0 = _mm256_set1_epi8((char)t0);
        const __m256i vt1 = _mm256_set1_epi8((char)t1);
        while (pos + 32 <= len) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(s + pos));
            __m256i eq = _mm256_or_si256(_mm256_cmpeq_epi8(v, vt0), _mm256_cmpeq_epi8(v, vt1));
            uint32_t mask = (uint32_t)_mm256_movemask_epi8(eq);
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
        const __m256i v_lo_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)bpe->sp_lo_lut));
        const __m256i v_hi_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)bpe->sp_hi_lut));
        const __m256i v_0f = _mm256_set1_epi8(0x0F);
        const __m256i v_zero = _mm256_setzero_si256();
        while (pos + 32 <= len) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(s + pos));
            __m256i lo = _mm256_shuffle_epi8(v_lo_lut, _mm256_and_si256(v, v_0f));
            __m256i hi = _mm256_shuffle_epi8(v_hi_lut, _mm256_and_si256(_mm256_srli_epi16(v, 4), v_0f));
            __m256i eq0 = _mm256_cmpeq_epi8(_mm256_and_si256(lo, hi), v_zero);
            uint32_t mask = ~(uint32_t)_mm256_movemask_epi8(eq0);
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

#endif /* CETRIS_TU_HOT (part 2) */

#ifdef CETRIS_LEGACY
static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

typedef struct BpeShared BpeShared;

typedef struct {
    int tid;
    BpeShared *sh;
    size_t start_doc;
    size_t end_doc;
    U32Vec out_tokens;
    int64_t *local_lens;
    size_t tok_base;
    BpeStats stats;
} BpeWorker;

struct BpeShared {
    const CetrisBpe *bpe;
    const uint8_t *data;
    const int64_t *doc_offsets;
    size_t n_docs;
    int nt;
    BpeWorker *workers;
    pthread_barrier_t barrier;
    uint32_t *all_toks;
    int64_t *all_offs;
    size_t total_tokens;
    double t_start;
    double t_encoded;
};

static void *bpe_worker_fn(void *arg) {
    BpeWorker *w = (BpeWorker *)arg;
    BpeShared *sh = w->sh;
    size_t n_docs = w->end_doc - w->start_doc;
    w->local_lens = (int64_t *)malloc((n_docs ? n_docs : 1) * sizeof(int64_t));
    size_t est_bytes = n_docs ? (size_t)(sh->doc_offsets[w->end_doc] - sh->doc_offsets[w->start_doc]) : 0;
    w->out_tokens.cap = est_bytes / 3 + 4096;
    w->out_tokens.data = (uint32_t *)malloc(w->out_tokens.cap * sizeof(uint32_t));
    w->out_tokens.len = 0;
    memset(&w->stats, 0, sizeof(w->stats));

    CetrisBpeThreadCtx ctx;
    cetris_bpe_thread_ctx_init(sh->bpe, w->tid, &ctx);

    for (size_t i = 0; i < n_docs; i++) {
        size_t d = w->start_doc + i;
        int64_t o0 = sh->doc_offsets[d];
        int64_t o1 = sh->doc_offsets[d + 1];
        size_t before = w->out_tokens.len;
        encode_doc(sh->bpe, sh->data + o0, (size_t)(o1 - o0), &w->out_tokens, ctx.pcache, ctx.gpcache, ctx.gs, &w->stats);
        w->local_lens[i] = (int64_t)(w->out_tokens.len - before);
    }
    cetris_bpe_thread_ctx_fini(&ctx);

    pthread_barrier_wait(&sh->barrier);
    if (w->tid == 0) {
        sh->t_encoded = now_ms();
        size_t total = 0;
        for (int t = 0; t < sh->nt; t++) {
            sh->workers[t].tok_base = total;
            total += sh->workers[t].out_tokens.len;
        }
        sh->total_tokens = total;
        sh->all_toks = (uint32_t *)malloc((total ? total : 1) * sizeof(uint32_t));
        sh->all_offs = (int64_t *)malloc((sh->n_docs + 1) * sizeof(int64_t));
        sh->all_offs[0] = 0;
    }
    pthread_barrier_wait(&sh->barrier);

    if (w->out_tokens.len > 0) {
        memcpy(sh->all_toks + w->tok_base, w->out_tokens.data, w->out_tokens.len * sizeof(uint32_t));
    }
    size_t cur = w->tok_base;
    for (size_t i = 0; i < n_docs; i++) {
        cur += (size_t)w->local_lens[i];
        sh->all_offs[w->start_doc + i + 1] = (int64_t)cur;
    }
    free(w->out_tokens.data);
    free(w->local_lens);
    return NULL;
}

static size_t lower_bound_i64(const int64_t *arr, size_t n, int64_t target) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

int cetris_bpe_encode_batch_mt(
    const CetrisBpe *bpe,
    const uint8_t *data,
    const int64_t *doc_offsets,
    size_t n_docs,
    int num_threads,
    uint32_t **out_tokens_ptr,
    int64_t **out_offsets_ptr,
    size_t *out_total_tokens,
    double *out_metrics6
) {
    int nt = num_threads < 1 ? 1 : (num_threads > 32 ? 32 : num_threads);
    if ((size_t)nt > n_docs) nt = (int)(n_docs ? n_docs : 1);

    pthread_t threads[32];
    BpeWorker workers[32];
    BpeShared sh;
    sh.bpe = bpe;
    sh.data = data;
    sh.doc_offsets = doc_offsets;
    sh.n_docs = n_docs;
    sh.nt = nt;
    sh.workers = workers;
    sh.all_toks = NULL;
    sh.all_offs = NULL;
    sh.total_tokens = 0;
    sh.t_start = now_ms();
    sh.t_encoded = sh.t_start;
    pthread_barrier_init(&sh.barrier, NULL, (unsigned)nt);

    int64_t total_bytes = doc_offsets[n_docs];
    size_t prev = 0;
    for (int t = 0; t < nt; t++) {
        size_t end = (t == nt - 1) ? n_docs
            : lower_bound_i64(doc_offsets, n_docs, (total_bytes * (int64_t)(t + 1)) / nt);
        if (end < prev) end = prev;
        workers[t].tid = t;
        workers[t].sh = &sh;
        workers[t].start_doc = prev;
        workers[t].end_doc = end;
        prev = end;
    }

    for (int t = 1; t < nt; t++) pthread_create(&threads[t], NULL, bpe_worker_fn, &workers[t]);
    bpe_worker_fn(&workers[0]);
    for (int t = 1; t < nt; t++) pthread_join(threads[t], NULL);
    double t_done = now_ms();
    pthread_barrier_destroy(&sh.barrier);

    if (out_metrics6) {
        uint64_t sb = 0, l1 = 0, dh = 0, br = 0;
        for (int t = 0; t < nt; t++) {
            sb += workers[t].stats.single_byte;
            l1 += workers[t].stats.l1_hits;
            dh += workers[t].stats.direct_hits;
            br += workers[t].stats.bpe_runs;
        }
        out_metrics6[0] = sh.t_encoded - sh.t_start;
        out_metrics6[1] = t_done - sh.t_encoded;
        out_metrics6[2] = (double)sb;
        out_metrics6[3] = (double)l1;
        out_metrics6[4] = (double)dh;
        out_metrics6[5] = (double)br;
    }

    *out_tokens_ptr = sh.all_toks;
    *out_offsets_ptr = sh.all_offs;
    *out_total_tokens = sh.total_tokens;
    return 0;
}

typedef struct DelimShared DelimShared;

typedef struct {
    int tid;
    DelimShared *sh;
    size_t v_start;
    size_t v_end;
    U32Vec out_tokens;
    I64Vec local_lens;
    size_t tok_base;
    size_t doc_base;
} DelimWorker;

struct DelimShared {
    const CetrisBpe *bpe;
    const uint8_t *const *ptrs;
    const size_t *eff_lens;
    const size_t *cum;
    int n_active;
    uint8_t sep;
    int nt;
    DelimWorker *workers;
    pthread_barrier_t barrier;
    uint32_t *all_toks;
    int64_t *all_offs;
    size_t total_docs;
    size_t total_tokens;
};

static void *delim_worker_fn(void *arg) {
    DelimWorker *w = (DelimWorker *)arg;
    DelimShared *sh = w->sh;
    size_t v_bytes = (w->v_end > w->v_start) ? (w->v_end - w->v_start) : 0;

    w->out_tokens.cap = v_bytes / 3 + 4096;
    w->out_tokens.data = (uint32_t *)malloc(w->out_tokens.cap * sizeof(uint32_t));
    w->out_tokens.len = 0;

    w->local_lens.cap = v_bytes / 1500 + 256;
    w->local_lens.data = (int64_t *)malloc(w->local_lens.cap * sizeof(int64_t));
    w->local_lens.len = 0;

    BpeStats st;
    memset(&st, 0, sizeof(st));
    CetrisBpeThreadCtx ctx;
    cetris_bpe_thread_ctx_init(sh->bpe, w->tid, &ctx);

    if (w->v_start < w->v_end) {
        uint8_t sep = sh->sep;
        for (int c = 0; c < sh->n_active; c++) {
            size_t c0 = sh->cum[c];
            size_t c1 = sh->cum[c + 1];
            if (c1 <= w->v_start) continue;
            if (c0 >= w->v_end) break;
            size_t eff = sh->eff_lens[c];
            if (w->v_start >= c0 + eff) continue;

            const uint8_t *base = sh->ptrs[c];
            size_t lo = (w->v_start > c0) ? (w->v_start - c0) : 0;
            size_t hi = (w->v_end < c1) ? (w->v_end - c0) : eff;
            if (w->v_end < c1 && hi > lo && base[hi - 1] == sep) hi--;

            size_t cur = lo;
            for (;;) {
                const uint8_t *sp = (cur < hi) ? (const uint8_t *)memchr(base + cur, sep, hi - cur) : NULL;
                size_t doc_end = sp ? (size_t)(sp - base) : hi;
                size_t before = w->out_tokens.len;
                encode_doc(sh->bpe, base + cur, doc_end - cur, &w->out_tokens, ctx.pcache, ctx.gpcache, ctx.gs, &st);
                i64_push(&w->local_lens, (int64_t)(w->out_tokens.len - before));
                if (!sp) break;
                cur = doc_end + 1;
            }
        }
    }
    cetris_bpe_thread_ctx_fini(&ctx);

    pthread_barrier_wait(&sh->barrier);
    if (w->tid == 0) {
        size_t tot_toks = 0, tot_docs = 0;
        for (int t = 0; t < sh->nt; t++) {
            sh->workers[t].tok_base = tot_toks;
            sh->workers[t].doc_base = tot_docs;
            tot_toks += sh->workers[t].out_tokens.len;
            tot_docs += sh->workers[t].local_lens.len;
        }
        sh->total_tokens = tot_toks;
        sh->total_docs = tot_docs;
        sh->all_toks = (uint32_t *)malloc((tot_toks ? tot_toks : 1) * sizeof(uint32_t));
#ifdef MADV_HUGEPAGE
        if (sh->all_toks && tot_toks >= 524288) madvise(sh->all_toks, tot_toks * sizeof(uint32_t), MADV_HUGEPAGE);
#endif
        sh->all_offs = (int64_t *)malloc((tot_docs + 1) * sizeof(int64_t));
        sh->all_offs[0] = 0;
    }
    pthread_barrier_wait(&sh->barrier);

    if (w->out_tokens.len > 0) {
        memcpy(sh->all_toks + w->tok_base, w->out_tokens.data, w->out_tokens.len * sizeof(uint32_t));
    }
    size_t cur_tok = w->tok_base;
    size_t nd = w->local_lens.len;
    for (size_t i = 0; i < nd; i++) {
        cur_tok += (size_t)w->local_lens.data[i];
        sh->all_offs[w->doc_base + i + 1] = (int64_t)cur_tok;
    }
    free(w->out_tokens.data);
    free(w->local_lens.data);
    return NULL;
}

int cetris_bpe_encode_delim_chunks_mt(
    const CetrisBpe *bpe,
    const uint8_t *const *chunk_ptrs,
    const int64_t *chunk_lens,
    int n_chunks,
    uint8_t sep,
    int num_threads,
    uint32_t **out_tokens_ptr,
    int64_t **out_offsets_ptr,
    size_t *out_n_docs,
    size_t *out_total_tokens
) {
    const uint8_t **active_ptrs = (const uint8_t **)malloc((size_t)(n_chunks > 0 ? n_chunks : 1) * sizeof(uint8_t *));
    size_t *eff_lens = (size_t *)malloc((size_t)(n_chunks > 0 ? n_chunks : 1) * sizeof(size_t));
    size_t *cum = (size_t *)malloc((size_t)(n_chunks + 1) * sizeof(size_t));
    if (!active_ptrs || !eff_lens || !cum) {
        free(active_ptrs); free(eff_lens); free(cum);
        return -1;
    }

    int n_active = 0;
    cum[0] = 0;
    for (int i = 0; i < n_chunks; i++) {
        if (!chunk_ptrs[i] || chunk_lens[i] <= 0) continue;
        size_t ln = (size_t)chunk_lens[i];
        if (ln > 0 && chunk_ptrs[i][ln - 1] == sep) ln--;
        if (ln == 0) continue;
        active_ptrs[n_active] = chunk_ptrs[i];
        eff_lens[n_active] = ln;
        cum[n_active + 1] = cum[n_active] + ln + 1;
        n_active++;
    }

    if (n_active == 0) {
        free(active_ptrs); free(eff_lens); free(cum);
        *out_tokens_ptr = (uint32_t *)malloc(sizeof(uint32_t));
        *out_offsets_ptr = (int64_t *)calloc(1, sizeof(int64_t));
        *out_n_docs = 0;
        *out_total_tokens = 0;
        return 0;
    }

    int nt = num_threads < 1 ? 1 : (num_threads > 32 ? 32 : num_threads);
    size_t total_virt = cum[n_active];
    size_t cuts[33];
    cuts[0] = 0;
    cuts[nt] = total_virt;
    for (int t = 1; t < nt; t++) {
        size_t target = (total_virt * (size_t)t) / (size_t)nt;
        int c = 0;
        while (c + 1 < n_active && cum[c + 1] <= target) c++;
        size_t off = target - cum[c];
        size_t cv;
        if (off >= eff_lens[c]) {
            cv = cum[c + 1];
        } else {
            const uint8_t *sp = (const uint8_t *)memchr(active_ptrs[c] + off, sep, eff_lens[c] - off);
            if (sp) cv = cum[c] + (size_t)(sp - active_ptrs[c]) + 1;
            else cv = cum[c + 1];
        }
        if (cv < cuts[t - 1]) cv = cuts[t - 1];
        cuts[t] = cv;
    }

    pthread_t threads[32];
    DelimWorker workers[32];
    DelimShared sh;
    sh.bpe = bpe;
    sh.ptrs = active_ptrs;
    sh.eff_lens = eff_lens;
    sh.cum = cum;
    sh.n_active = n_active;
    sh.sep = sep;
    sh.nt = nt;
    sh.workers = workers;
    sh.all_toks = NULL;
    sh.all_offs = NULL;
    sh.total_docs = 0;
    sh.total_tokens = 0;
    pthread_barrier_init(&sh.barrier, NULL, (unsigned)nt);

    for (int t = 0; t < nt; t++) {
        workers[t].tid = t;
        workers[t].sh = &sh;
        workers[t].v_start = cuts[t];
        workers[t].v_end = cuts[t + 1];
    }

    for (int t = 1; t < nt; t++) pthread_create(&threads[t], NULL, delim_worker_fn, &workers[t]);
    delim_worker_fn(&workers[0]);
    for (int t = 1; t < nt; t++) pthread_join(threads[t], NULL);
    pthread_barrier_destroy(&sh.barrier);
    free(active_ptrs);
    free(eff_lens);
    free(cum);

    *out_tokens_ptr = sh.all_toks;
    *out_offsets_ptr = sh.all_offs;
    *out_n_docs = sh.total_docs;
    *out_total_tokens = sh.total_tokens;
    return 0;
}

void cetris_bpe_checksum(
    const uint32_t *toks,
    size_t n_toks,
    const int64_t *offs,
    size_t n_docs,
    uint64_t out_hash[2]
) {
    uint64_t h0 = 0x243f6a8885a308d3ULL ^ n_toks;
    uint64_t h1 = 0x13198a2e03707344ULL ^ n_docs;
    for (size_t i = 0; i < n_toks; i++) {
        h0 = (h0 ^ (uint64_t)toks[i]) * 0x9e3779b97f4a7c15ULL;
        h0 ^= h0 >> 29;
    }
    for (size_t i = 0; i <= n_docs; i++) {
        h1 = (h1 ^ (uint64_t)offs[i]) * 0xbf58476d1ce4e5b9ULL;
        h1 ^= h1 >> 31;
    }
    out_hash[0] = h0;
    out_hash[1] = h1;
}

#endif /* CETRIS_LEGACY */

