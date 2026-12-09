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
#define PCACHE_BITS 14
#endif
#ifndef FAST_EQ
#define FAST_EQ 1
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

/* 4-bit Unicode categories (557,056 bytes for 0..0x10FFFF):
 *   0 = other ([^\s\p{L}\p{N}\p{M}])
 *   1 = Ll (lowercase letter)
 *   2 = Lu | Lt (upper/title letter)
 *   3 = Lm | Lo (modifier/other letter: in \p{L}, in both U and L)
 *   4 = M (mark: NOT in \p{L}, in both U and L, in [^\s\p{L}\p{N}])
 *   5 = N (\p{N})
 *   6 = S (\s)
 */
#define UCAT_BYTES 557056u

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

typedef struct {
    uint32_t magic;        /* 0x43425045 ("CBPE") */
    uint32_t version;      /* 5 */
    uint32_t ht_mask;
    uint32_t n_special;
    uint32_t direct_mask;
    uint32_t hash_mode;
    uint32_t vocab_size;
    uint32_t pretok_mode;  /* 0=Qwen3, 1=o200k, 2=Tekken */
    uint32_t ignore_merges;
    uint32_t long_mask;    /* 0 if no DirectLong table */
    uint32_t long_pool_bytes;
    uint32_t n_sp_triggers;
    uint8_t  sp_triggers[8];
    uint32_t pad[2];
} BpeHeader; /* exact 64 bytes */

typedef struct {
    void *map_base;
    size_t map_size;
    const uint32_t *byte_to_id;
    const uint8_t *ucat;
    const MergeEntry *ht;
    uint32_t ht_mask;
    const Direct11Entry *direct_ht;
    uint32_t direct_mask;
    const DirectLongEntry *long_ht;
    uint32_t long_mask;
    const uint8_t *long_pool;
    const uint32_t *sp_bucket_off; /* 257 entries */
    const SpecialEntry *specials;
    uint32_t n_special;
    uint32_t n_sp_triggers;
    uint8_t  sp_triggers[8];
    uint8_t  sp_first_bitmap[256];
    uint32_t vocab_size;
    uint32_t pretok_mode;
    uint32_t ignore_merges;
    PieceCacheEntry **pcaches;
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
    while (i < n) {
        h = _mm_crc32_u8((uint32_t)h, s[i++]);
    }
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
    while (i < n) {
        h = (h ^ s[i++]) * 0x94d049bb133111ebULL;
    }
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
    while (i < n) {
        h = (h ^ s[i++]) * 0x94d049bb133111ebULL;
    }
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
    uint32_t idx = (uint32_t)(h >> 45) & bpe->ht_mask;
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
    uint32_t ignore_merges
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
        uint32_t idx = (uint32_t)(h >> 45) & ht_mask;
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

    /* Count long vocab candidates if ignore_merges == 1 */
    uint32_t n_long = 0;
    size_t long_pool_bytes = 0;
    if (ignore_merges) {
        for (uint32_t c = 0; c < n_vocab_cand; c++) {
            uint32_t n = vocab_offs[c + 1] - vocab_offs[c];
            if (n > 11) {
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
    for (uint32_t c = 0; c < n_vocab_cand; c++) {
        uint32_t o0 = vocab_offs[c], o1 = vocab_offs[c + 1];
        size_t n = (size_t)(o1 - o0);
        const uint8_t *s = vocab_bytes + o0;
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

    /* Bucket specials by (c0, c1) preserving caller's longest-first ordering within each bucket */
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
    hdr.version = 5u;
    hdr.ht_mask = ht_mask;
    hdr.n_special = n_special;
    hdr.direct_mask = direct_mask;
    hdr.hash_mode = (uint32_t)HASH_MODE;
    hdr.vocab_size = vocab_size;
    hdr.pretok_mode = pretok_mode;
    hdr.ignore_merges = ignore_merges;
    hdr.long_mask = long_mask;
    hdr.long_pool_bytes = (uint32_t)((long_pool_bytes + 7u) & ~7u); /* 8-byte align tail */
    hdr.n_sp_triggers = n_triggers;
    memcpy(hdr.sp_triggers, triggers, 8);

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
    if (hdr->magic != 0x43425045u || hdr->version != 5u || hdr->hash_mode != (uint32_t)HASH_MODE) {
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
    bpe->n_sp_triggers = hdr->n_sp_triggers;
    memcpy(bpe->sp_triggers, hdr->sp_triggers, 8);
    for (uint32_t i = 0; i < bpe->n_special; i++) {
        bpe->sp_first_bitmap[(uint8_t)bpe->specials[i].text[0]] = 1;
    }
    bpe->vocab_size = hdr->vocab_size;
    bpe->pretok_mode = hdr->pretok_mode;
    bpe->ignore_merges = hdr->ignore_merges;
    bpe->pcaches = (PieceCacheEntry **)calloc(32, sizeof(PieceCacheEntry *));
    return bpe;
}

uint32_t cetris_bpe_vocab_size(const CetrisBpe *bpe) {
    return bpe ? bpe->vocab_size : 0u;
}

void cetris_bpe_close(CetrisBpe *bpe) {
    if (!bpe) return;
    if (bpe->pcaches) {
        for (int i = 0; i < 32; i++) free(bpe->pcaches[i]);
        free(bpe->pcaches);
    }
    if (bpe->map_base) munmap(bpe->map_base, bpe->map_size);
    free(bpe);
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
static inline int is_punct(uint8_t c)   { return c == 0 || c == 4; } /* [^\s\p{L}\p{N}] */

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

/* ==================== Pretokenizer 0: Qwen3 ==================== */
static inline size_t scan_letters_tail(const uint8_t *ucat, const uint8_t *s, size_t pos, size_t len) {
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

/* Exact leftmost-first match for U* L+ starting at start (returns 0 if no match, else end offset) */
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
    while (pos < len) {
        uint8_t c = s[pos];
        if (__builtin_expect(c < 0x80, 1)) {
            if (!is_lower_m(ASCII_CAT[c])) break;
            pos++;
        } else {
            size_t st = 0;
            uint32_t cp = decode_utf8(s + pos, len - pos, &st);
            if (!is_lower_m(get_ucat(ucat, cp))) break;
            pos += st;
        }
    }
    if (pos > p_u) return pos;
    if (last_b_end > 0) return last_b_end;
    return 0;
}

/* Exact match for U+ L* starting at start (returns 0 if no match, else end offset) */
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
    while (pos < len) {
        uint8_t c = s[pos];
        if (__builtin_expect(c < 0x80, 1)) {
            if (!is_lower_m(ASCII_CAT[c])) break;
            pos++;
        } else {
            size_t st = 0;
            uint32_t cp = decode_utf8(s + pos, len - pos, &st);
            if (!is_lower_m(get_ucat(ucat, cp))) break;
            pos += st;
        }
    }
    return pos;
}

static inline size_t next_o200k_piece(const uint8_t *ucat, const uint8_t *s, size_t len,
                                      int allow_contractions, int max_digits) {
    size_t st0 = 0;
    uint32_t cp0 = decode_utf8(s, len, &st0);
    uint8_t cat0 = get_ucat(ucat, cp0);
    int is_p0 = (cp0 != '\r' && cp0 != '\n' && !is_letter(cat0) && !is_num(cat0));

    /* Branch 1: P? U* L+ C? */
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

    /* Branch 2: P? U+ L* C? */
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

    /* Branch 3: \p{N}{1,max_digits} */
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

    /* Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]* */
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

    /* Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+ */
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

static void encode_segment(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                           U32Vec *out, PieceCacheEntry *pcache, BpeStats *st) {
    size_t pos = 0;
    uint32_t mode = bpe->pretok_mode;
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
                       U32Vec *out, PieceCacheEntry *pcache, BpeStats *st) {
    if (bpe->n_special == 0) {
        encode_segment(bpe, s, len, out, pcache, st);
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
                if (pos > seg_start) encode_segment(bpe, s + seg_start, pos - seg_start, out, pcache, st);
                vec_push(out, sid);
                pos += slen;
                seg_start = pos;
                continue;
            }
            pos++;
        }
    } else if (bpe->n_sp_triggers == 2) {
        uint8_t t0 = bpe->sp_triggers[0], t1 = bpe->sp_triggers[1];
        const uint8_t *p0 = (const uint8_t *)memchr(s, t0, len);
        const uint8_t *p1 = (const uint8_t *)memchr(s, t1, len);
        while (p0 || p1) {
            const uint8_t *hit = (!p1 || (p0 && p0 < p1)) ? p0 : p1;
            pos = (size_t)(hit - s);
            uint32_t sid, slen;
            if (match_special_at(bpe, s, pos, len, &sid, &slen)) {
                if (pos > seg_start) encode_segment(bpe, s + seg_start, pos - seg_start, out, pcache, st);
                vec_push(out, sid);
                pos += slen;
                seg_start = pos;
                if (p0 && (size_t)(p0 - s) < pos) p0 = (pos < len) ? (const uint8_t *)memchr(s + pos, t0, len - pos) : NULL;
                if (p1 && (size_t)(p1 - s) < pos) p1 = (pos < len) ? (const uint8_t *)memchr(s + pos, t1, len - pos) : NULL;
                continue;
            }
            size_t nxt = pos + 1;
            if (hit == p0) p0 = (nxt < len) ? (const uint8_t *)memchr(s + nxt, t0, len - nxt) : NULL;
            else p1 = (nxt < len) ? (const uint8_t *)memchr(s + nxt, t1, len - nxt) : NULL;
        }
    } else {
        while (pos < len) {
            if (__builtin_expect(bpe->sp_first_bitmap[s[pos]], 0)) {
                uint32_t sid, slen;
                if (match_special_at(bpe, s, pos, len, &sid, &slen)) {
                    if (pos > seg_start) encode_segment(bpe, s + seg_start, pos - seg_start, out, pcache, st);
                    vec_push(out, sid);
                    pos += slen;
                    seg_start = pos;
                    continue;
                }
            }
            pos++;
        }
    }
    if (len > seg_start) encode_segment(bpe, s + seg_start, len - seg_start, out, pcache, st);
}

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

    PieceCacheEntry *pcache = NULL;
#if PCACHE_BITS > 0
    if (posix_memalign((void **)&pcache, 64, PCACHE_SIZE * sizeof(PieceCacheEntry)) == 0) {
        memset(pcache, 0, PCACHE_SIZE * sizeof(PieceCacheEntry));
    }
#endif

    for (size_t i = 0; i < n_docs; i++) {
        size_t d = w->start_doc + i;
        int64_t o0 = sh->doc_offsets[d];
        int64_t o1 = sh->doc_offsets[d + 1];
        size_t before = w->out_tokens.len;
        encode_doc(sh->bpe, sh->data + o0, (size_t)(o1 - o0), &w->out_tokens, pcache, &w->stats);
        w->local_lens[i] = (int64_t)(w->out_tokens.len - before);
    }
    free(pcache);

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

    for (int t = 1; t < nt; t++) {
        pthread_create(&threads[t], NULL, bpe_worker_fn, &workers[t]);
    }
    bpe_worker_fn(&workers[0]);
    for (int t = 1; t < nt; t++) {
        pthread_join(threads[t], NULL);
    }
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

/* Zero-copy 16-thread BPE directly over 0xFF-delimited C Parquet chunks */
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
    PieceCacheEntry *pcache = NULL;
    int owns_pcache = 0;
#if PCACHE_BITS > 0
    if (sh->bpe->pcaches && w->tid < 32) {
        pcache = sh->bpe->pcaches[w->tid];
        if (!pcache) {
            if (posix_memalign((void **)&pcache, 64, PCACHE_SIZE * sizeof(PieceCacheEntry)) == 0) {
                memset(pcache, 0, PCACHE_SIZE * sizeof(PieceCacheEntry));
                sh->bpe->pcaches[w->tid] = pcache;
            }
        }
    } else {
        if (posix_memalign((void **)&pcache, 64, PCACHE_SIZE * sizeof(PieceCacheEntry)) == 0) {
            memset(pcache, 0, PCACHE_SIZE * sizeof(PieceCacheEntry));
            owns_pcache = 1;
        }
    }
#endif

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
            if (w->v_end < c1 && hi > lo && base[hi - 1] == sep) {
                hi--;
            }

            size_t cur = lo;
            for (;;) {
                const uint8_t *sp = (cur < hi) ? (const uint8_t *)memchr(base + cur, sep, hi - cur) : NULL;
                size_t doc_end = sp ? (size_t)(sp - base) : hi;
                size_t before = w->out_tokens.len;
                encode_doc(sh->bpe, base + cur, doc_end - cur, &w->out_tokens, pcache, &st);
                i64_push(&w->local_lens, (int64_t)(w->out_tokens.len - before));
                if (!sp) break;
                cur = doc_end + 1;
            }
        }
    }
    if (owns_pcache) free(pcache);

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

    for (int t = 1; t < nt; t++) {
        pthread_create(&threads[t], NULL, delim_worker_fn, &workers[t]);
    }
    delim_worker_fn(&workers[0]);
    for (int t = 1; t < nt; t++) {
        pthread_join(threads[t], NULL);
    }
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

void cetris_bpe_free(void *p) { free(p); }
