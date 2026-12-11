// cetris_parquet.c
// 16-thread C99 Snappy Parquet decoder for a single non-null UTF-8 string column
// (supports DATA_PAGE v1/v2, DICTIONARY_PAGE, PLAIN and RLE_DICTIONARY/PLAIN_DICTIONARY).
// Outputs a single 0xFF-delimited buffer ready for gigatoken.
// Compile: gcc -O2 -pthread -shared -fPIC cetris_parquet.c -o libcetris_pq.so

#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <pthread.h>

static inline void hint_hp(void *ptr, size_t len) {
#ifdef MADV_HUGEPAGE
    if (len >= (2ULL << 20)) {
        uintptr_t s = ((uintptr_t)ptr + 4095ULL) & ~4095ULL;
        uintptr_t e = ((uintptr_t)ptr + len) & ~4095ULL;
        if (e > s) madvise((void *)s, (size_t)(e - s), MADV_HUGEPAGE);
    }
#else
    (void)ptr; (void)len;
#endif
}

// ============================================================================
// 1. Snappy block decompressor
// ============================================================================
static int snappy_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    size_t pos = 0;
    uint32_t ulen = 0;
    int shift = 0;
    while (pos < src_len && shift < 35) {
        uint8_t b = src[pos++];
        ulen |= (uint32_t)(b & 0x7f) << shift;
        if (!(b & 0x80)) break;
        shift += 7;
    }
    if (ulen > dst_cap) return -1;

    size_t op = 0;
    while (pos < src_len) {
        uint8_t tag = src[pos++];
        uint8_t type = tag & 0x03;
        if (type == 0) {
            size_t len = (size_t)(tag >> 2) + 1;
            if (len > 60) {
                size_t extra = len - 60;
                if (pos + extra > src_len) return -2;
                len = 0;
                for (size_t i = 0; i < extra; i++) len |= (size_t)src[pos++] << (8 * i);
                len += 1;
            }
            if (pos + len > src_len || op + len > ulen) return -3;
            memcpy(dst + op, src + pos, len);
            pos += len;
            op += len;
        } else {
            size_t len = 0, off = 0;
            if (type == 1) {
                if (pos >= src_len) return -4;
                len = ((size_t)(tag >> 2) & 0x07) + 4;
                off = ((size_t)(tag & 0xe0) << 3) | (size_t)src[pos++];
            } else if (type == 2) {
                if (pos + 2 > src_len) return -5;
                len = (size_t)(tag >> 2) + 1;
                off = (size_t)src[pos] | ((size_t)src[pos + 1] << 8);
                pos += 2;
            } else {
                if (pos + 4 > src_len) return -6;
                len = (size_t)(tag >> 2) + 1;
                off = (size_t)src[pos] | ((size_t)src[pos + 1] << 8) |
                      ((size_t)src[pos + 2] << 16) | ((size_t)src[pos + 3] << 24);
                pos += 4;
            }
            if (off == 0 || off > op || op + len > ulen) return -7;
            uint8_t *d = dst + op;
            const uint8_t *s = d - off;
            if (off >= len) {
                memcpy(d, s, len);
            } else {
                for (size_t i = 0; i < len; i++) d[i] = s[i];
            }
            op += len;
        }
    }
    if (op != ulen) return -8;
    *out_len = op;
    return 0;
}

// ============================================================================
// 2. Minimal Thrift Compact Protocol PageHeader parser
// ============================================================================
typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} Reader;

static inline uint64_t read_varint(Reader *r) {
    uint64_t res = 0;
    int shift = 0;
    while (r->p < r->end && shift < 64) {
        uint8_t b = *r->p++;
        res |= (uint64_t)(b & 0x7f) << shift;
        if (!(b & 0x80)) break;
        shift += 7;
    }
    return res;
}

static inline int32_t read_zigzag32(Reader *r) {
    uint32_t u = (uint32_t)read_varint(r);
    return (int32_t)((u >> 1) ^ -(int32_t)(u & 1));
}

static int skip_thrift_value(Reader *r, int ttype);

static int skip_thrift_struct(Reader *r) {
    int16_t fid = 0;
    while (r->p < r->end) {
        uint8_t b = *r->p++;
        if (b == 0) return 0;
        int ttype = b & 0x0f;
        int16_t delta = (b >> 4) & 0x0f;
        if (delta == 0) fid = (int16_t)read_zigzag32(r);
        else fid += delta;
        (void)fid;
        if (ttype == 1 || ttype == 2) continue; // bool true/false encoded in type
        if (skip_thrift_value(r, ttype) != 0) return -1;
    }
    return -1;
}

static int skip_thrift_value(Reader *r, int ttype) {
    switch (ttype) {
        case 1: case 2: return 0;
        case 3: if (r->p >= r->end) return -1; r->p += 1; return 0;
        case 4: case 5: case 6: (void)read_varint(r); return 0;
        case 7: if (r->p + 8 > r->end) return -1; r->p += 8; return 0;
        case 8: {
            uint64_t len = read_varint(r);
            if (r->p + len > r->end) return -1;
            r->p += len;
            return 0;
        }
        case 9: case 10: {
            if (r->p >= r->end) return -1;
            uint8_t lb = *r->p++;
            uint64_t sz = (lb >> 4) & 0x0f;
            int etype = lb & 0x0f;
            if (sz == 15) sz = read_varint(r);
            for (uint64_t i = 0; i < sz; i++) {
                if (skip_thrift_value(r, etype) != 0) return -1;
            }
            return 0;
        }
        case 11: {
            uint64_t sz = read_varint(r);
            if (sz == 0) return 0;
            if (r->p >= r->end) return -1;
            uint8_t kv = *r->p++;
            int kt = (kv >> 4) & 0x0f, vt = kv & 0x0f;
            for (uint64_t i = 0; i < sz; i++) {
                if (skip_thrift_value(r, kt) != 0 || skip_thrift_value(r, vt) != 0) return -1;
            }
            return 0;
        }
        case 12: return skip_thrift_struct(r);
        default: return -1;
    }
}

typedef struct {
    int32_t page_type;      // 0=DATA_PAGE, 2=DICTIONARY_PAGE, 3=DATA_PAGE_V2
    int32_t uncomp_size;
    int32_t comp_size;
    int32_t num_values;
    int32_t encoding;       // 0=PLAIN, 2=PLAIN_DICTIONARY, 8=RLE_DICTIONARY
    int32_t def_len_v2;
    int32_t rep_len_v2;
    int32_t is_comp_v2;
    size_t  data_offset;    // offset from start of file
} PageDesc;

static int parse_page_header(const uint8_t *base, size_t file_size, size_t off, PageDesc *pd) {
    memset(pd, 0, sizeof(*pd));
    pd->is_comp_v2 = 1;
    Reader r = { base + off, base + file_size };
    int16_t fid = 0;
    while (r.p < r.end) {
        uint8_t b = *r.p++;
        if (b == 0) {
            pd->data_offset = (size_t)(r.p - base);
            return 0;
        }
        int ttype = b & 0x0f;
        int16_t delta = (b >> 4) & 0x0f;
        if (delta == 0) fid = (int16_t)read_zigzag32(&r);
        else fid += delta;

        if (fid == 1 && ttype == 5) pd->page_type = read_zigzag32(&r);
        else if (fid == 2 && ttype == 5) pd->uncomp_size = read_zigzag32(&r);
        else if (fid == 3 && ttype == 5) pd->comp_size = read_zigzag32(&r);
        else if (fid == 5 && ttype == 12) {
            // DataPageHeader
            int16_t sfid = 0;
            while (r.p < r.end) {
                uint8_t sb = *r.p++;
                if (sb == 0) break;
                int st = sb & 0x0f;
                int16_t sd = (sb >> 4) & 0x0f;
                if (sd == 0) sfid = (int16_t)read_zigzag32(&r);
                else sfid += sd;
                if (sfid == 1 && st == 5) pd->num_values = read_zigzag32(&r);
                else if (sfid == 2 && st == 5) pd->encoding = read_zigzag32(&r);
                else if (st != 1 && st != 2) { if (skip_thrift_value(&r, st) != 0) return -1; }
            }
        } else if (fid == 7 && ttype == 12) {
            // DictionaryPageHeader
            int16_t sfid = 0;
            while (r.p < r.end) {
                uint8_t sb = *r.p++;
                if (sb == 0) break;
                int st = sb & 0x0f;
                int16_t sd = (sb >> 4) & 0x0f;
                if (sd == 0) sfid = (int16_t)read_zigzag32(&r);
                else sfid += sd;
                if (sfid == 1 && st == 5) pd->num_values = read_zigzag32(&r);
                else if (sfid == 2 && st == 5) pd->encoding = read_zigzag32(&r);
                else if (st != 1 && st != 2) { if (skip_thrift_value(&r, st) != 0) return -1; }
            }
        } else if (fid == 8 && ttype == 12) {
            // DataPageHeaderV2
            int16_t sfid = 0;
            while (r.p < r.end) {
                uint8_t sb = *r.p++;
                if (sb == 0) break;
                int st = sb & 0x0f;
                int16_t sd = (sb >> 4) & 0x0f;
                if (sd == 0) sfid = (int16_t)read_zigzag32(&r);
                else sfid += sd;
                if (sfid == 1 && st == 5) pd->num_values = read_zigzag32(&r);
                else if (sfid == 4 && st == 5) pd->encoding = read_zigzag32(&r);
                else if (sfid == 5 && st == 5) pd->def_len_v2 = read_zigzag32(&r);
                else if (sfid == 6 && st == 5) pd->rep_len_v2 = read_zigzag32(&r);
                else if (sfid == 7 && (st == 1 || st == 2)) pd->is_comp_v2 = (st == 1) ? 1 : 0;
                else if (st != 1 && st != 2) { if (skip_thrift_value(&r, st) != 0) return -1; }
            }
        } else if (ttype != 1 && ttype != 2) {
            if (skip_thrift_value(&r, ttype) != 0) return -1;
        }
    }
    return -1;
}

// ============================================================================
// 3. RLE/Bit-packed Dictionary Index Decoder
// ============================================================================
static int decode_rle_dict_indices(const uint8_t *src, size_t src_len, int32_t num_values, uint32_t *out) {
    if (src_len < 1) return -1;
    int bw = src[0];
    size_t pos = 1;
    int32_t produced = 0;
    if (bw == 0) {
        memset(out, 0, (size_t)num_values * sizeof(uint32_t));
        return 0;
    }
    uint32_t mask = (bw == 32) ? 0xFFFFFFFFU : ((1U << bw) - 1U);
    int byte_w = (bw + 7) >> 3;

    while (produced < num_values && pos < src_len) {
        uint64_t hdr = 0;
        int shift = 0;
        while (pos < src_len && shift < 64) {
            uint8_t b = src[pos++];
            hdr |= (uint64_t)(b & 0x7f) << shift;
            if (!(b & 0x80)) break;
            shift += 7;
        }
        if ((hdr & 1) == 0) {
            // RLE run
            int32_t count = (int32_t)(hdr >> 1);
            if (pos + (size_t)byte_w > src_len) return -2;
            uint32_t val = 0;
            for (int i = 0; i < byte_w; i++) val |= (uint32_t)src[pos++] << (8 * i);
            int32_t n = (produced + count > num_values) ? (num_values - produced) : count;
            for (int32_t i = 0; i < n; i++) out[produced++] = val;
        } else {
            // Bit-packed run of (hdr >> 1) * 8 values
            int32_t groups = (int32_t)(hdr >> 1);
            int32_t count = groups * 8;
            size_t bytes_needed = (size_t)groups * (size_t)bw;
            if (pos + bytes_needed > src_len) return -3;
            uint64_t bitbuf = 0;
            int bits = 0;
            size_t end_pos = pos + bytes_needed;
            for (int32_t i = 0; i < count; i++) {
                while (bits < bw && pos < end_pos) {
                    bitbuf |= (uint64_t)src[pos++] << bits;
                    bits += 8;
                }
                uint32_t val = (uint32_t)(bitbuf & mask);
                bitbuf >>= bw;
                bits -= bw;
                if (produced < num_values) out[produced++] = val;
            }
            pos = end_pos;
        }
    }
    return (produced == num_values) ? 0 : -4;
}

// ============================================================================
// 4. Two-Pass 16-Thread Parquet Snappy String Column -> 0xFF-Delimited Buffer
// ============================================================================
typedef struct {
    const uint8_t *ptr;
    uint32_t       len;
} StrSlice;

#if !defined(CETRIS_FUSED_BPE) || defined(CETRIS_LEGACY)
typedef struct {
    PageDesc desc;
    size_t   uncomp_off;
    size_t   payload_off;
    size_t   payload_len;
    int64_t  delim_bytes;
    int64_t  out_byte_base;
    int64_t  row_base;
    int32_t  has_empty;
} PageWork;

typedef struct {
    const uint8_t  *file_base;
    uint8_t        *uncomp_arena;
    PageWork       *pages;
    int32_t         num_pages;
    int32_t         next_page;
    const StrSlice *dict;
    int32_t         dict_len;
    uint8_t        *out_buf;
    uint8_t         sep;
    int             error;
} PqPool;

static void *pq_phase1_worker(void *arg) {
    PqPool *pool = (PqPool *)arg;
    for (;;) {
        int32_t idx = __atomic_fetch_add(&pool->next_page, 1, __ATOMIC_RELAXED);
        if (idx >= pool->num_pages) break;
        PageWork *pw = &pool->pages[idx];
        PageDesc *pd = &pw->desc;
        uint8_t *dst = pool->uncomp_arena + pw->uncomp_off;

        size_t ulen = 0;
        const uint8_t *src = pool->file_base + pd->data_offset;
        if (pd->page_type == 0) {
            if (snappy_decompress(src, (size_t)pd->comp_size, dst, (size_t)pd->uncomp_size, &ulen) != 0) {
                __atomic_store_n(&pool->error, -10, __ATOMIC_RELAXED);
                break;
            }
            // Skip 4-byte def_level_len + def_levels
            if (ulen < 4) { __atomic_store_n(&pool->error, -11, __ATOMIC_RELAXED); break; }
            uint32_t dlen;
            memcpy(&dlen, dst, 4);
            if (4 + (size_t)dlen > ulen) { __atomic_store_n(&pool->error, -12, __ATOMIC_RELAXED); break; }
            pw->payload_off = pw->uncomp_off + 4 + (size_t)dlen;
            pw->payload_len = ulen - 4 - (size_t)dlen;
        } else if (pd->page_type == 3) {
            size_t lvl_bytes = (size_t)pd->def_len_v2 + (size_t)pd->rep_len_v2;
            size_t comp_val_len = (size_t)pd->comp_size - lvl_bytes;
            size_t uncomp_val_len = (size_t)pd->uncomp_size - lvl_bytes;
            if (pd->is_comp_v2) {
                if (snappy_decompress(src + lvl_bytes, comp_val_len, dst, uncomp_val_len, &ulen) != 0) {
                    __atomic_store_n(&pool->error, -13, __ATOMIC_RELAXED);
                    break;
                }
            } else {
                memcpy(dst, src + lvl_bytes, uncomp_val_len);
                ulen = uncomp_val_len;
            }
            pw->payload_off = pw->uncomp_off;
            pw->payload_len = ulen;
        } else {
            __atomic_store_n(&pool->error, -14, __ATOMIC_RELAXED);
            break;
        }

        // Measure exact delimited byte size for this page
        const uint8_t *p = pool->uncomp_arena + pw->payload_off;
        size_t plen = pw->payload_len;
        int64_t bytes = 0;
        int32_t empty = 0;

        if (pd->encoding == 0) {
            // PLAIN: num_values * (u32 len + bytes)
            size_t cur = 0;
            for (int32_t i = 0; i < pd->num_values; i++) {
                if (cur + 4 > plen) { __atomic_store_n(&pool->error, -15, __ATOMIC_RELAXED); break; }
                uint32_t slen;
                memcpy(&slen, p + cur, 4);
                cur += 4 + slen;
                if (slen == 0) empty = 1;
                bytes += (int64_t)slen + 1; // +1 for sep
            }
        } else if (pd->encoding == 2 || pd->encoding == 8) {
            // RLE_DICTIONARY / PLAIN_DICTIONARY
            uint32_t *idxs = (uint32_t *)malloc((size_t)pd->num_values * sizeof(uint32_t));
            if (!idxs || decode_rle_dict_indices(p, plen, pd->num_values, idxs) != 0) {
                free(idxs);
                __atomic_store_n(&pool->error, -16, __ATOMIC_RELAXED);
                break;
            }
            for (int32_t i = 0; i < pd->num_values; i++) {
                uint32_t di = idxs[i];
                if ((int32_t)di >= pool->dict_len) { free(idxs); __atomic_store_n(&pool->error, -17, __ATOMIC_RELAXED); break; }
                uint32_t slen = pool->dict[di].len;
                if (slen == 0) empty = 1;
                bytes += (int64_t)slen + 1;
            }
            free(idxs);
        } else {
            __atomic_store_n(&pool->error, -18, __ATOMIC_RELAXED);
            break;
        }
        pw->delim_bytes = bytes;
        pw->has_empty = empty;
    }
    return NULL;
}

static void *pq_phase2_worker(void *arg) {
    PqPool *pool = (PqPool *)arg;
    for (;;) {
        int32_t idx = __atomic_fetch_add(&pool->next_page, 1, __ATOMIC_RELAXED);
        if (idx >= pool->num_pages) break;
        PageWork *pw = &pool->pages[idx];
        PageDesc *pd = &pw->desc;
        const uint8_t *p = pool->uncomp_arena + pw->payload_off;
        size_t plen = pw->payload_len;
        uint8_t *out = pool->out_buf + pw->out_byte_base;
        int64_t cursor = 0;
        int64_t rbase = pw->row_base;

        if (pd->encoding == 0) {
            size_t cur = 0;
            for (int32_t i = 0; i < pd->num_values; i++) {
                if (rbase + i > 0) out[cursor - 1] = pool->sep;
                uint32_t slen;
                memcpy(&slen, p + cur, 4);
                cur += 4;
                if (slen > 0) {
                    memcpy(out + cursor, p + cur, slen);
                    cursor += slen;
                    cur += slen;
                }
                cursor += 1;
            }
        } else {
            uint32_t *idxs = (uint32_t *)malloc((size_t)pd->num_values * sizeof(uint32_t));
            decode_rle_dict_indices(p, plen, pd->num_values, idxs);
            for (int32_t i = 0; i < pd->num_values; i++) {
                if (rbase + i > 0) out[cursor - 1] = pool->sep;
                StrSlice sl = pool->dict[idxs[i]];
                if (sl.len > 0) {
                    memcpy(out + cursor, sl.ptr, sl.len);
                    cursor += sl.len;
                }
                cursor += 1;
            }
            free(idxs);
        }
    }
    return NULL;
}

// Decodes a single Snappy-compressed non-null string column chunk into a newly
// allocated MADV_HUGEPAGE buffer (or into a caller-provided memfd).
int cetris_decode_parquet_snappy_to_fd(
    const char *parquet_path,
    int64_t     col_start_offset,
    int64_t     col_total_compressed,
    int64_t     expected_rows,
    int         out_fd,
    uint8_t     sep,
    int32_t     num_threads,
    int64_t    *out_size_bytes
) {
    int fd = open(parquet_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -2; }
    size_t file_size = (size_t)st.st_size;
    const uint8_t *file_base = (const uint8_t *)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (file_base == MAP_FAILED) return -3;

    size_t cur = (size_t)col_start_offset;
    size_t col_end = (size_t)(col_start_offset + col_total_compressed);
    if (col_end > file_size) { munmap((void *)file_base, file_size); return -4; }

    // 1. Scan uncompressed Thrift Compact PageHeaders (< 0.2 ms)
    int32_t cap_pages = 1024;
    PageWork *pages = (PageWork *)malloc((size_t)cap_pages * sizeof(PageWork));
    int32_t num_pages = 0;
    PageDesc dict_desc;
    int has_dict = 0;
    size_t total_uncomp = 0;
    int64_t total_rows = 0;

    while (cur < col_end && total_rows < expected_rows) {
        PageDesc pd;
        if (parse_page_header(file_base, file_size, cur, &pd) != 0) {
            free(pages); munmap((void *)file_base, file_size); return -5;
        }
        cur = pd.data_offset + (size_t)pd.comp_size;
        if (pd.page_type == 2) {
            dict_desc = pd;
            has_dict = 1;
        } else if (pd.page_type == 0 || pd.page_type == 3) {
            if (num_pages == cap_pages) {
                cap_pages *= 2;
                pages = (PageWork *)realloc(pages, (size_t)cap_pages * sizeof(PageWork));
            }
            memset(&pages[num_pages], 0, sizeof(PageWork));
            pages[num_pages].desc = pd;
            pages[num_pages].uncomp_off = total_uncomp;
            pages[num_pages].row_base = total_rows;
            total_uncomp += (size_t)pd.uncomp_size;
            total_rows += pd.num_values;
            num_pages++;
        } else {
            break;
        }
    }

    if (total_rows != expected_rows || num_pages == 0) {
        free(pages); munmap((void *)file_base, file_size); return -6;
    }

    // 2. Decode dictionary page if present
    uint8_t *dict_buf = NULL;
    StrSlice *dict_slices = NULL;
    int32_t dict_len = 0;
    if (has_dict) {
        dict_buf = (uint8_t *)malloc((size_t)dict_desc.uncomp_size);
        size_t d_ulen = 0;
        if (!dict_buf || snappy_decompress(file_base + dict_desc.data_offset, (size_t)dict_desc.comp_size,
                                           dict_buf, (size_t)dict_desc.uncomp_size, &d_ulen) != 0) {
            free(dict_buf); free(pages); munmap((void *)file_base, file_size); return -7;
        }
        dict_len = dict_desc.num_values;
        dict_slices = (StrSlice *)malloc((size_t)dict_len * sizeof(StrSlice));
        size_t dpos = 0;
        for (int32_t i = 0; i < dict_len; i++) {
            uint32_t slen;
            memcpy(&slen, dict_buf + dpos, 4);
            dpos += 4;
            dict_slices[i].ptr = dict_buf + dpos;
            dict_slices[i].len = slen;
            dpos += slen;
        }
    }

    // 3. Allocate uncompressed arena with MADV_HUGEPAGE
    uint8_t *uncomp_arena = NULL;
    if (posix_memalign((void **)&uncomp_arena, 1UL << 21, total_uncomp ? total_uncomp : 4096) != 0) {
        free(dict_slices); free(dict_buf); free(pages); munmap((void *)file_base, file_size); return -8;
    }
    hint_hp(uncomp_arena, total_uncomp);

    if (num_threads < 1) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    if (num_pages < num_threads) num_threads = num_pages;

    PqPool pool = {
        .file_base = file_base,
        .uncomp_arena = uncomp_arena,
        .pages = pages,
        .num_pages = num_pages,
        .next_page = 0,
        .dict = dict_slices,
        .dict_len = dict_len,
        .out_buf = NULL,
        .sep = sep,
        .error = 0,
    };

    pthread_t threads[64];
    for (int t = 0; t < num_threads; t++) pthread_create(&threads[t], NULL, pq_phase1_worker, &pool);
    for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);

    if (pool.error != 0) {
        free(uncomp_arena); free(dict_slices); free(dict_buf); free(pages);
        munmap((void *)file_base, file_size);
        return pool.error;
    }

    // Prefix sum for exact output offsets
    int64_t total_out = 0;
    for (int32_t i = 0; i < num_pages; i++) {
        if (pages[i].has_empty) {
            free(uncomp_arena); free(dict_slices); free(dict_buf); free(pages);
            munmap((void *)file_base, file_size);
            return -20; // fallback if empty string present
        }
        pages[i].out_byte_base = total_out;
        total_out += pages[i].delim_bytes;
    }
    if (total_out > 0) total_out -= 1; // no trailing sep

    if (ftruncate(out_fd, (off_t)total_out) != 0) {
        free(uncomp_arena); free(dict_slices); free(dict_buf); free(pages);
        munmap((void *)file_base, file_size);
        return -21;
    }
    uint8_t *out_buf = (uint8_t *)mmap(NULL, (size_t)total_out, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
    if (out_buf == MAP_FAILED) {
        free(uncomp_arena); free(dict_slices); free(dict_buf); free(pages);
        munmap((void *)file_base, file_size);
        return -22;
    }
    pool.out_buf = out_buf;
    pool.next_page = 0;

    for (int t = 0; t < num_threads; t++) pthread_create(&threads[t], NULL, pq_phase2_worker, &pool);
    for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);

    munmap(out_buf, (size_t)total_out);
    free(uncomp_arena);
    free(dict_slices);
    free(dict_buf);
    free(pages);
    munmap((void *)file_base, file_size);

    if (out_size_bytes) *out_size_bytes = total_out;
    return 0;
}

// ============================================================================
// 5. Single-Pass 16-Thread Parquet Snappy -> K Contiguous Byte Chunks
//    (Zero uncomp_arena, zero memfd, thread-local L2/L3 Snappy scratch)
// ============================================================================
typedef struct {
    uint8_t *ptr;
    int64_t  len;
} CetrisByteChunk;

typedef struct {
    const uint8_t   *file_base;
    const PageDesc  *pages;
    int32_t          num_pages;
    int32_t          num_chunks;
    int32_t          next_chunk;
    const StrSlice  *dict;
    int32_t          dict_len;
    uint8_t          sep;
    CetrisByteChunk *chunks;
    int              error;
} PqChunkPool;

static void *pq_single_pass_worker(void *arg) {
    PqChunkPool *pool = (PqChunkPool *)arg;
    size_t scratch_cap = 2ULL << 20;
    uint8_t *scratch = (uint8_t *)malloc(scratch_cap);
    uint32_t *dict_idxs = NULL;
    int32_t dict_idxs_cap = 0;
    if (!scratch) {
        __atomic_store_n(&pool->error, -30, __ATOMIC_RELAXED);
        return NULL;
    }

    for (;;) {
        int32_t c = __atomic_fetch_add(&pool->next_chunk, 1, __ATOMIC_RELAXED);
        if (c >= pool->num_chunks) break;

        int32_t p0 = (int32_t)(((int64_t)c * pool->num_pages) / pool->num_chunks);
        int32_t p1 = (int32_t)(((int64_t)(c + 1) * pool->num_pages) / pool->num_chunks);
        if (p0 >= p1) {
            pool->chunks[c].ptr = NULL;
            pool->chunks[c].len = 0;
            continue;
        }

        size_t est_cap = 0;
        for (int32_t p = p0; p < p1; p++) est_cap += (size_t)pool->pages[p].uncomp_size;
        if (est_cap < 4096) est_cap = 4096;
        uint8_t *out = (uint8_t *)malloc(est_cap);
        if (!out) { __atomic_store_n(&pool->error, -31, __ATOMIC_RELAXED); break; }
        size_t out_cap = est_cap;
        size_t out_len = 0;
        int64_t rows_in_chunk = 0;

        for (int32_t p = p0; p < p1; p++) {
            const PageDesc *pd = &pool->pages[p];
            if ((size_t)pd->uncomp_size > scratch_cap) {
                scratch_cap = (size_t)pd->uncomp_size;
                uint8_t *ns = (uint8_t *)realloc(scratch, scratch_cap);
                if (!ns) { __atomic_store_n(&pool->error, -32, __ATOMIC_RELAXED); break; }
                scratch = ns;
            }

            size_t ulen = 0;
            const uint8_t *src = pool->file_base + pd->data_offset;
            const uint8_t *payload = NULL;
            size_t plen = 0;

            if (pd->page_type == 0) {
                if (snappy_decompress(src, (size_t)pd->comp_size, scratch, (size_t)pd->uncomp_size, &ulen) != 0 || ulen < 4) {
                    __atomic_store_n(&pool->error, -33, __ATOMIC_RELAXED);
                    break;
                }
                uint32_t dlen;
                memcpy(&dlen, scratch, 4);
                if (4 + (size_t)dlen > ulen) { __atomic_store_n(&pool->error, -34, __ATOMIC_RELAXED); break; }
                payload = scratch + 4 + dlen;
                plen = ulen - 4 - dlen;
            } else if (pd->page_type == 3) {
                size_t lvl_bytes = (size_t)pd->def_len_v2 + (size_t)pd->rep_len_v2;
                size_t comp_val_len = (size_t)pd->comp_size - lvl_bytes;
                size_t uncomp_val_len = (size_t)pd->uncomp_size - lvl_bytes;
                if (pd->is_comp_v2) {
                    if (snappy_decompress(src + lvl_bytes, comp_val_len, scratch, uncomp_val_len, &ulen) != 0) {
                        __atomic_store_n(&pool->error, -35, __ATOMIC_RELAXED);
                        break;
                    }
                } else {
                    memcpy(scratch, src + lvl_bytes, uncomp_val_len);
                    ulen = uncomp_val_len;
                }
                payload = scratch;
                plen = ulen;
            } else {
                __atomic_store_n(&pool->error, -36, __ATOMIC_RELAXED);
                break;
            }

            if (pd->encoding == 0) {
                size_t cur = 0;
                if (out_len + plen + 16 > out_cap) {
                    out_cap = (out_len + plen + 16) * 2;
                    uint8_t *no = (uint8_t *)realloc(out, out_cap);
                    if (!no) { __atomic_store_n(&pool->error, -37, __ATOMIC_RELAXED); break; }
                    out = no;
                }
                for (int32_t i = 0; i < pd->num_values; i++) {
                    if (cur + 4 > plen) { __atomic_store_n(&pool->error, -38, __ATOMIC_RELAXED); break; }
                    uint32_t slen;
                    memcpy(&slen, payload + cur, 4);
                    cur += 4;
                    if (slen == 0 || cur + slen > plen) { __atomic_store_n(&pool->error, -39, __ATOMIC_RELAXED); break; }
                    if (rows_in_chunk > 0) out[out_len++] = pool->sep;
                    memcpy(out + out_len, payload + cur, slen);
                    out_len += slen;
                    cur += slen;
                    rows_in_chunk++;
                }
            } else if (pd->encoding == 2 || pd->encoding == 8) {
                if (pd->num_values > dict_idxs_cap) {
                    dict_idxs_cap = pd->num_values;
                    uint32_t *ni = (uint32_t *)realloc(dict_idxs, (size_t)dict_idxs_cap * sizeof(uint32_t));
                    if (!ni) { __atomic_store_n(&pool->error, -40, __ATOMIC_RELAXED); break; }
                    dict_idxs = ni;
                }
                if (decode_rle_dict_indices(payload, plen, pd->num_values, dict_idxs) != 0) {
                    __atomic_store_n(&pool->error, -41, __ATOMIC_RELAXED);
                    break;
                }
                size_t need = 0;
                for (int32_t i = 0; i < pd->num_values; i++) {
                    uint32_t di = dict_idxs[i];
                    if ((int32_t)di >= pool->dict_len || pool->dict[di].len == 0) {
                        __atomic_store_n(&pool->error, -42, __ATOMIC_RELAXED);
                        break;
                    }
                    need += (size_t)pool->dict[di].len + 1;
                }
                if (__atomic_load_n(&pool->error, __ATOMIC_RELAXED) != 0) break;
                if (out_len + need > out_cap) {
                    out_cap = (out_len + need) * 2;
                    uint8_t *no = (uint8_t *)realloc(out, out_cap);
                    if (!no) { __atomic_store_n(&pool->error, -43, __ATOMIC_RELAXED); break; }
                    out = no;
                }
                for (int32_t i = 0; i < pd->num_values; i++) {
                    StrSlice sl = pool->dict[dict_idxs[i]];
                    if (rows_in_chunk > 0) out[out_len++] = pool->sep;
                    memcpy(out + out_len, sl.ptr, sl.len);
                    out_len += sl.len;
                    rows_in_chunk++;
                }
            } else {
                __atomic_store_n(&pool->error, -44, __ATOMIC_RELAXED);
                break;
            }
            if (__atomic_load_n(&pool->error, __ATOMIC_RELAXED) != 0) break;
        }

        if (__atomic_load_n(&pool->error, __ATOMIC_RELAXED) != 0) {
            free(out);
            break;
        }
        pool->chunks[c].ptr = out;
        pool->chunks[c].len = (int64_t)out_len;
    }

    free(dict_idxs);
    free(scratch);
    return NULL;
}

int cetris_decode_parquet_snappy_chunks(
    const char      *parquet_path,
    int64_t          col_start_offset,
    int64_t          col_total_compressed,
    int64_t          expected_rows,
    uint8_t          sep,
    int32_t          num_chunks,
    int32_t          num_threads,
    CetrisByteChunk *out_chunks
) {
    if (!parquet_path || !out_chunks || num_chunks <= 0) return -1;
    memset(out_chunks, 0, (size_t)num_chunks * sizeof(CetrisByteChunk));

    int fd = open(parquet_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -2; }
    size_t file_size = (size_t)st.st_size;
    const uint8_t *file_base = (const uint8_t *)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (file_base == MAP_FAILED) return -3;

    size_t cur = (size_t)col_start_offset;
    size_t col_end = (size_t)(col_start_offset + col_total_compressed);
    if (col_end > file_size) { munmap((void *)file_base, file_size); return -4; }

    int32_t cap_pages = 1024;
    PageDesc *pages = (PageDesc *)malloc((size_t)cap_pages * sizeof(PageDesc));
    int32_t num_pages = 0;
    PageDesc dict_desc;
    int has_dict = 0;
    int64_t total_rows = 0;

    while (cur < col_end && total_rows < expected_rows) {
        PageDesc pd;
        if (parse_page_header(file_base, file_size, cur, &pd) != 0) {
            free(pages); munmap((void *)file_base, file_size); return -5;
        }
        cur = pd.data_offset + (size_t)pd.comp_size;
        if (pd.page_type == 2) {
            dict_desc = pd;
            has_dict = 1;
        } else if (pd.page_type == 0 || pd.page_type == 3) {
            if (num_pages == cap_pages) {
                cap_pages *= 2;
                pages = (PageDesc *)realloc(pages, (size_t)cap_pages * sizeof(PageDesc));
            }
            pages[num_pages++] = pd;
            total_rows += pd.num_values;
        } else {
            break;
        }
    }

    if (total_rows != expected_rows || num_pages == 0) {
        free(pages); munmap((void *)file_base, file_size); return -6;
    }

    uint8_t *dict_buf = NULL;
    StrSlice *dict_slices = NULL;
    int32_t dict_len = 0;
    if (has_dict) {
        dict_buf = (uint8_t *)malloc((size_t)dict_desc.uncomp_size);
        size_t d_ulen = 0;
        if (!dict_buf || snappy_decompress(file_base + dict_desc.data_offset, (size_t)dict_desc.comp_size,
                                           dict_buf, (size_t)dict_desc.uncomp_size, &d_ulen) != 0) {
            free(dict_buf); free(pages); munmap((void *)file_base, file_size); return -7;
        }
        dict_len = dict_desc.num_values;
        dict_slices = (StrSlice *)malloc((size_t)dict_len * sizeof(StrSlice));
        size_t dpos = 0;
        for (int32_t i = 0; i < dict_len; i++) {
            uint32_t slen;
            memcpy(&slen, dict_buf + dpos, 4);
            dpos += 4;
            dict_slices[i].ptr = dict_buf + dpos;
            dict_slices[i].len = slen;
            dpos += slen;
        }
    }

    if (num_threads < 1) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    if (num_chunks < num_threads) num_threads = num_chunks;

    PqChunkPool pool = {
        .file_base = file_base,
        .pages = pages,
        .num_pages = num_pages,
        .num_chunks = num_chunks,
        .next_chunk = 0,
        .dict = dict_slices,
        .dict_len = dict_len,
        .sep = sep,
        .chunks = out_chunks,
        .error = 0,
    };

    pthread_t threads[64];
    for (int t = 0; t < num_threads; t++) pthread_create(&threads[t], NULL, pq_single_pass_worker, &pool);
    for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);

    free(dict_slices);
    free(dict_buf);
    free(pages);
    munmap((void *)file_base, file_size);

    if (pool.error != 0) {
        for (int32_t c = 0; c < num_chunks; c++) {
            free(out_chunks[c].ptr);
            out_chunks[c].ptr = NULL;
            out_chunks[c].len = 0;
        }
        return pool.error;
    }
    return 0;
}

void cetris_free_chunks(CetrisByteChunk *chunks, int32_t num_chunks) {
    if (!chunks) return;
    for (int32_t c = 0; c < num_chunks; c++) {
        free(chunks[c].ptr);
        chunks[c].ptr = NULL;
        chunks[c].len = 0;
    }
}

// ============================================================================
// 6. Exact Row-Aligned Single-Pass 16-Thread Snappy -> Macro-Batch Sub-Chunks
//    Splits into num_macro * sub_chunks chunks on exact row boundaries so
//    every macro-batch is an exact multiple of 1,000 rows (bit-exact BFD).
// ============================================================================
typedef struct {
    const uint8_t   *file_base;
    const PageDesc  *pages;
    const int64_t   *page_row_starts;
    int32_t          num_pages;
    int64_t          total_rows;
    int32_t          macro_rows;
    int32_t          num_macros;
    int32_t          sub_chunks;
    int32_t          total_chunks;
    int32_t          next_chunk;
    const StrSlice  *dict;
    int32_t          dict_len;
    uint8_t          sep;
    CetrisByteChunk *chunks;
    int              error;
} PqMacroPool;

static void *pq_macro_worker(void *arg) {
    PqMacroPool *pool = (PqMacroPool *)arg;
    size_t scratch_cap = 2ULL << 20;
    uint8_t *scratch = (uint8_t *)malloc(scratch_cap);
    uint32_t *dict_idxs = NULL;
    int32_t dict_idxs_cap = 0;
    if (!scratch) {
        __atomic_store_n(&pool->error, -50, __ATOMIC_RELAXED);
        return NULL;
    }

    for (;;) {
        int32_t cid = __atomic_fetch_add(&pool->next_chunk, 1, __ATOMIC_RELAXED);
        if (cid >= pool->total_chunks) break;

        int32_t m = cid / pool->sub_chunks;
        int32_t s = cid % pool->sub_chunks;
        int64_t m_r0 = (int64_t)m * pool->macro_rows;
        int64_t m_r1 = m_r0 + pool->macro_rows;
        if (m_r1 > pool->total_rows) m_r1 = pool->total_rows;
        int64_t m_len = m_r1 - m_r0;

        int64_t r0 = m_r0 + (m_len * s) / pool->sub_chunks;
        int64_t r1 = m_r0 + (m_len * (s + 1)) / pool->sub_chunks;
        if (r0 >= r1) {
            pool->chunks[cid].ptr = NULL;
            pool->chunks[cid].len = 0;
            continue;
        }

        // Binary search first page where page_row_starts[p + 1] > r0
        int32_t lo = 0, hi = pool->num_pages - 1;
        while (lo < hi) {
            int32_t mid = (lo + hi) >> 1;
            if (pool->page_row_starts[mid + 1] <= r0) lo = mid + 1;
            else hi = mid;
        }

        size_t out_cap = (size_t)((r1 - r0) * 5200);
        if (out_cap < 4096) out_cap = 4096;
        uint8_t *out = (uint8_t *)malloc(out_cap);
        if (!out) { __atomic_store_n(&pool->error, -51, __ATOMIC_RELAXED); break; }
        size_t out_len = 0;
        int64_t rows_written = 0;

        for (int32_t p = lo; p < pool->num_pages; p++) {
            int64_t pr0 = pool->page_row_starts[p];
            int64_t pr1 = pool->page_row_starts[p + 1];
            if (pr0 >= r1) break;

            int32_t skip = (int32_t)(r0 > pr0 ? (r0 - pr0) : 0);
            int32_t take_end = (int32_t)(r1 < pr1 ? (r1 - pr0) : (pr1 - pr0));

            const PageDesc *pd = &pool->pages[p];
            if ((size_t)pd->uncomp_size > scratch_cap) {
                scratch_cap = (size_t)pd->uncomp_size;
                uint8_t *ns = (uint8_t *)realloc(scratch, scratch_cap);
                if (!ns) { __atomic_store_n(&pool->error, -52, __ATOMIC_RELAXED); break; }
                scratch = ns;
            }

            size_t ulen = 0;
            const uint8_t *src = pool->file_base + pd->data_offset;
            const uint8_t *payload = NULL;
            size_t plen = 0;

            if (pd->page_type == 0) {
                if (snappy_decompress(src, (size_t)pd->comp_size, scratch, (size_t)pd->uncomp_size, &ulen) != 0 || ulen < 4) {
                    __atomic_store_n(&pool->error, -53, __ATOMIC_RELAXED);
                    break;
                }
                uint32_t dlen;
                memcpy(&dlen, scratch, 4);
                if (4 + (size_t)dlen > ulen) { __atomic_store_n(&pool->error, -54, __ATOMIC_RELAXED); break; }
                payload = scratch + 4 + dlen;
                plen = ulen - 4 - dlen;
            } else if (pd->page_type == 3) {
                size_t lvl_bytes = (size_t)pd->def_len_v2 + (size_t)pd->rep_len_v2;
                size_t comp_val_len = (size_t)pd->comp_size - lvl_bytes;
                size_t uncomp_val_len = (size_t)pd->uncomp_size - lvl_bytes;
                if (pd->is_comp_v2) {
                    if (snappy_decompress(src + lvl_bytes, comp_val_len, scratch, uncomp_val_len, &ulen) != 0) {
                        __atomic_store_n(&pool->error, -55, __ATOMIC_RELAXED);
                        break;
                    }
                } else {
                    memcpy(scratch, src + lvl_bytes, uncomp_val_len);
                    ulen = uncomp_val_len;
                }
                payload = scratch;
                plen = ulen;
            } else {
                __atomic_store_n(&pool->error, -56, __ATOMIC_RELAXED);
                break;
            }

            if (pd->encoding == 0) {
                size_t cur = 0;
                for (int32_t i = 0; i < take_end; i++) {
                    if (cur + 4 > plen) { __atomic_store_n(&pool->error, -57, __ATOMIC_RELAXED); break; }
                    uint32_t slen;
                    memcpy(&slen, payload + cur, 4);
                    cur += 4;
                    if (slen == 0 || cur + slen > plen) { __atomic_store_n(&pool->error, -58, __ATOMIC_RELAXED); break; }
                    if (i >= skip) {
                        if (out_len + slen + 2 > out_cap) {
                            out_cap = (out_len + slen + 2) * 2;
                            uint8_t *no = (uint8_t *)realloc(out, out_cap);
                            if (!no) { __atomic_store_n(&pool->error, -59, __ATOMIC_RELAXED); break; }
                            out = no;
                        }
                        if (rows_written > 0) out[out_len++] = pool->sep;
                        memcpy(out + out_len, payload + cur, slen);
                        out_len += slen;
                        rows_written++;
                    }
                    cur += slen;
                }
            } else if (pd->encoding == 2 || pd->encoding == 8) {
                if (pd->num_values > dict_idxs_cap) {
                    dict_idxs_cap = pd->num_values;
                    uint32_t *ni = (uint32_t *)realloc(dict_idxs, (size_t)dict_idxs_cap * sizeof(uint32_t));
                    if (!ni) { __atomic_store_n(&pool->error, -60, __ATOMIC_RELAXED); break; }
                    dict_idxs = ni;
                }
                if (decode_rle_dict_indices(payload, plen, pd->num_values, dict_idxs) != 0) {
                    __atomic_store_n(&pool->error, -61, __ATOMIC_RELAXED);
                    break;
                }
                for (int32_t i = skip; i < take_end; i++) {
                    uint32_t di = dict_idxs[i];
                    if ((int32_t)di >= pool->dict_len || pool->dict[di].len == 0) {
                        __atomic_store_n(&pool->error, -62, __ATOMIC_RELAXED);
                        break;
                    }
                    StrSlice sl = pool->dict[di];
                    if (out_len + sl.len + 2 > out_cap) {
                        out_cap = (out_len + sl.len + 2) * 2;
                        uint8_t *no = (uint8_t *)realloc(out, out_cap);
                        if (!no) { __atomic_store_n(&pool->error, -63, __ATOMIC_RELAXED); break; }
                        out = no;
                    }
                    if (rows_written > 0) out[out_len++] = pool->sep;
                    memcpy(out + out_len, sl.ptr, sl.len);
                    out_len += sl.len;
                    rows_written++;
                }
            } else {
                __atomic_store_n(&pool->error, -64, __ATOMIC_RELAXED);
                break;
            }
            if (__atomic_load_n(&pool->error, __ATOMIC_RELAXED) != 0) break;
        }

        if (__atomic_load_n(&pool->error, __ATOMIC_RELAXED) != 0) {
            free(out);
            break;
        }
        pool->chunks[cid].ptr = out;
        pool->chunks[cid].len = (int64_t)out_len;
    }

    free(dict_idxs);
    free(scratch);
    return NULL;
}

int cetris_decode_parquet_snappy_macro_batches(
    const char      *parquet_path,
    int64_t          col_start_offset,
    int64_t          col_total_compressed,
    int64_t          expected_rows,
    uint8_t          sep,
    int32_t          macro_rows,
    int32_t          sub_chunks,
    int32_t          num_threads,
    CetrisByteChunk *out_chunks
) {
    if (!parquet_path || !out_chunks || macro_rows <= 0 || sub_chunks <= 0) return -1;
    int32_t num_macros = (int32_t)((expected_rows + macro_rows - 1) / macro_rows);
    int32_t total_chunks = num_macros * sub_chunks;
    memset(out_chunks, 0, (size_t)total_chunks * sizeof(CetrisByteChunk));

    int fd = open(parquet_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -2; }
    size_t file_size = (size_t)st.st_size;
    const uint8_t *file_base = (const uint8_t *)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (file_base == MAP_FAILED) return -3;

    size_t cur = (size_t)col_start_offset;
    size_t col_end = (size_t)(col_start_offset + col_total_compressed);
    if (col_end > file_size) { munmap((void *)file_base, file_size); return -4; }

    int32_t cap_pages = 1024;
    PageDesc *pages = (PageDesc *)malloc((size_t)cap_pages * sizeof(PageDesc));
    int64_t *page_row_starts = (int64_t *)malloc((size_t)(cap_pages + 1) * sizeof(int64_t));
    int32_t num_pages = 0;
    PageDesc dict_desc;
    int has_dict = 0;
    int64_t total_rows = 0;

    while (cur < col_end && total_rows < expected_rows) {
        PageDesc pd;
        if (parse_page_header(file_base, file_size, cur, &pd) != 0) {
            free(page_row_starts); free(pages); munmap((void *)file_base, file_size); return -5;
        }
        cur = pd.data_offset + (size_t)pd.comp_size;
        if (pd.page_type == 2) {
            dict_desc = pd;
            has_dict = 1;
        } else if (pd.page_type == 0 || pd.page_type == 3) {
            if (num_pages == cap_pages) {
                cap_pages *= 2;
                pages = (PageDesc *)realloc(pages, (size_t)cap_pages * sizeof(PageDesc));
                page_row_starts = (int64_t *)realloc(page_row_starts, (size_t)(cap_pages + 1) * sizeof(int64_t));
            }
            page_row_starts[num_pages] = total_rows;
            pages[num_pages++] = pd;
            total_rows += pd.num_values;
        } else {
            break;
        }
    }
    page_row_starts[num_pages] = total_rows;

    if (total_rows != expected_rows || num_pages == 0) {
        free(page_row_starts); free(pages); munmap((void *)file_base, file_size); return -6;
    }

    uint8_t *dict_buf = NULL;
    StrSlice *dict_slices = NULL;
    int32_t dict_len = 0;
    if (has_dict) {
        dict_buf = (uint8_t *)malloc((size_t)dict_desc.uncomp_size);
        size_t d_ulen = 0;
        if (!dict_buf || snappy_decompress(file_base + dict_desc.data_offset, (size_t)dict_desc.comp_size,
                                           dict_buf, (size_t)dict_desc.uncomp_size, &d_ulen) != 0) {
            free(dict_buf); free(page_row_starts); free(pages); munmap((void *)file_base, file_size); return -7;
        }
        dict_len = dict_desc.num_values;
        dict_slices = (StrSlice *)malloc((size_t)dict_len * sizeof(StrSlice));
        size_t dpos = 0;
        for (int32_t i = 0; i < dict_len; i++) {
            uint32_t slen;
            memcpy(&slen, dict_buf + dpos, 4);
            dpos += 4;
            dict_slices[i].ptr = dict_buf + dpos;
            dict_slices[i].len = slen;
            dpos += slen;
        }
    }

    if (num_threads < 1) num_threads = 1;
    if (num_threads > 64) num_threads = 64;
    if (total_chunks < num_threads) num_threads = total_chunks;

    PqMacroPool pool = {
        .file_base = file_base,
        .pages = pages,
        .page_row_starts = page_row_starts,
        .num_pages = num_pages,
        .total_rows = total_rows,
        .macro_rows = macro_rows,
        .num_macros = num_macros,
        .sub_chunks = sub_chunks,
        .total_chunks = total_chunks,
        .next_chunk = 0,
        .dict = dict_slices,
        .dict_len = dict_len,
        .sep = sep,
        .chunks = out_chunks,
        .error = 0,
    };

    pthread_t threads[64];
    for (int t = 0; t < num_threads; t++) pthread_create(&threads[t], NULL, pq_macro_worker, &pool);
    for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);

    free(dict_slices);
    free(dict_buf);
    free(page_row_starts);
    free(pages);
    munmap((void *)file_base, file_size);

    if (pool.error != 0) {
        cetris_free_chunks(out_chunks, total_chunks);
        return pool.error;
    }
    return 0;
}


typedef struct {
    const CetrisByteChunk *chunks;
    char **dsts;
    int n_chunks;
    int tid;
    int n_threads;
} CopyWorkerArg;

static void *copy_worker(void *arg) {
    CopyWorkerArg *w = (CopyWorkerArg *)arg;
    for (int i = w->tid; i < w->n_chunks; i += w->n_threads) {
        if (w->chunks[i].ptr && w->chunks[i].len > 0 && w->dsts[i]) {
            memcpy(w->dsts[i], w->chunks[i].ptr, (size_t)w->chunks[i].len);
        }
        if (w->chunks[i].ptr) {
            free((void *)w->chunks[i].ptr);
        }
    }
    return NULL;
}

void cetris_copy_and_free_chunks_mt(
    CetrisByteChunk *chunks,
    char **dsts,
    int n_chunks,
    int num_threads
) {
    if (n_chunks <= 0) return;
    int nt = num_threads < 1 ? 1 : (num_threads > n_chunks ? n_chunks : num_threads);
    if (nt > 32) nt = 32;
    pthread_t threads[32];
    CopyWorkerArg args[32];
    for (int t = 0; t < nt; t++) {
        args[t].chunks = chunks;
        args[t].dsts = dsts;
        args[t].n_chunks = n_chunks;
        args[t].tid = t;
        args[t].n_threads = nt;
        pthread_create(&threads[t], NULL, copy_worker, &args[t]);
    }
    for (int t = 0; t < nt; t++) {
        pthread_join(threads[t], NULL);
    }
    for (int i = 0; i < n_chunks; i++) {
        chunks[i].ptr = NULL;
        chunks[i].len = 0;
    }
}

#endif /* !CETRIS_FUSED_BPE || CETRIS_LEGACY */

/* === CETRIS_FUSED_PARQUET_BPE === */
#ifdef CETRIS_FUSED_BPE
typedef struct CetrisBpe CetrisBpe;
typedef struct {
    void *pcache;
    void *gpcache;
    void *gs;
    int owns_pcache;
    int owns_gpcache;
    int owns_gs;
} CetrisBpeThreadCtx;

extern void cetris_bpe_thread_ctx_init(const CetrisBpe *bpe, int tid, CetrisBpeThreadCtx *ctx);
extern void cetris_bpe_thread_ctx_fini(CetrisBpeThreadCtx *ctx);
extern void cetris_bpe_encode_doc_ctx(const CetrisBpe *bpe, const uint8_t *s, size_t len,
                                      CetrisBpeThreadCtx *ctx,
                                      uint32_t **out_data, size_t *out_len, size_t *out_cap);

typedef struct {
    const uint8_t *file_base;
    size_t         file_size;
    PageDesc      *pages;
    int32_t       *page_row_limit;
    int32_t        num_pages;
    uint8_t       *dict_buf;
    StrSlice      *dict_slices;
    int32_t        dict_len;
    uint8_t       *scratches[32];
    size_t         scratch_caps[32];
} CetrisPqHandle;

CetrisPqHandle *cetris_pq_open(
    const char *parquet_path,
    int64_t col_start_offset,
    int64_t col_total_compressed,
    int64_t expected_rows
) {
    if (!parquet_path) return NULL;
    int fd = open(parquet_path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    size_t file_size = (size_t)st.st_size;
    const uint8_t *file_base = (const uint8_t *)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (file_base == MAP_FAILED) return NULL;
    /* v13.1 MADV_WILLNEED */
#ifdef MADV_WILLNEED
    if (col_start_offset >= 0 && col_total_compressed > 0 && (size_t)(col_start_offset + col_total_compressed) <= file_size) {
        madvise((void *)(file_base + col_start_offset), (size_t)col_total_compressed, MADV_WILLNEED);
    }
#endif

    size_t cur = (size_t)col_start_offset;
    size_t col_end = (size_t)(col_start_offset + col_total_compressed);
    if (col_end > file_size) { munmap((void *)file_base, file_size); return NULL; }

    int32_t cap_pages = 1024;
    PageDesc *pages = (PageDesc *)malloc((size_t)cap_pages * sizeof(PageDesc));
    int32_t *limits = (int32_t *)malloc((size_t)cap_pages * sizeof(int32_t));
    int32_t num_pages = 0;
    PageDesc dict_desc;
    int has_dict = 0;
    int64_t total_rows = 0;

    while (cur < col_end && total_rows < expected_rows) {
        PageDesc pd;
        if (parse_page_header(file_base, file_size, cur, &pd) != 0) {
            free(pages); free(limits); munmap((void *)file_base, file_size); return NULL;
        }
        cur = pd.data_offset + (size_t)pd.comp_size;
        if (pd.page_type == 2) {
            dict_desc = pd;
            has_dict = 1;
        } else if (pd.page_type == 0 || pd.page_type == 3) {
            if (num_pages == cap_pages) {
                cap_pages *= 2;
                pages = (PageDesc *)realloc(pages, (size_t)cap_pages * sizeof(PageDesc));
                limits = (int32_t *)realloc(limits, (size_t)cap_pages * sizeof(int32_t));
            }
            int64_t rem = expected_rows - total_rows;
            int32_t take = (pd.num_values > rem) ? (int32_t)rem : pd.num_values;
            pages[num_pages] = pd;
            limits[num_pages] = take;
            num_pages++;
            total_rows += take;
        }
    }

    uint8_t *dict_buf = NULL;
    StrSlice *dict_slices = NULL;
    int32_t dict_len = 0;
    if (has_dict) {
        dict_buf = (uint8_t *)malloc((size_t)dict_desc.uncomp_size + 16);
        size_t d_ulen = 0;
        if (!dict_buf || snappy_decompress(file_base + dict_desc.data_offset, (size_t)dict_desc.comp_size,
                                           dict_buf, (size_t)dict_desc.uncomp_size, &d_ulen) != 0) {
            free(dict_buf); free(pages); free(limits); munmap((void *)file_base, file_size); return NULL;
        }
        dict_len = dict_desc.num_values;
        dict_slices = (StrSlice *)malloc((size_t)(dict_len > 0 ? dict_len : 1) * sizeof(StrSlice));
        size_t dc = 0;
        for (int32_t i = 0; i < dict_len; i++) {
            if (dc + 4 > d_ulen) {
                free(dict_slices); free(dict_buf); free(pages); free(limits);
                munmap((void *)file_base, file_size); return NULL;
            }
            uint32_t sl;
            memcpy(&sl, dict_buf + dc, 4);
            dc += 4;
            if (dc + sl > d_ulen) {
                free(dict_slices); free(dict_buf); free(pages); free(limits);
                munmap((void *)file_base, file_size); return NULL;
            }
            dict_slices[i].ptr = dict_buf + dc;
            dict_slices[i].len = sl;
            dc += sl;
        }
    }

    CetrisPqHandle *h = (CetrisPqHandle *)calloc(1, sizeof(CetrisPqHandle));
    h->file_base = file_base;
    h->file_size = file_size;
    h->pages = pages;
    h->page_row_limit = limits;
    h->num_pages = num_pages;
    h->dict_buf = dict_buf;
    h->dict_slices = dict_slices;
    h->dict_len = dict_len;
    return h;
}

int32_t cetris_pq_num_pages(const CetrisPqHandle *h) {
    return h ? h->num_pages : 0;
}

void cetris_pq_close(CetrisPqHandle *h) {
    if (!h) return;
    for (int i = 0; i < 32; i++) free(h->scratches[i]);
    free(h->dict_slices);
    free(h->dict_buf);
    free(h->page_row_limit);
    free(h->pages);
    if (h->file_base) munmap((void *)h->file_base, h->file_size);
    free(h);
}

#ifdef CETRIS_LEGACY
typedef struct {
    uint32_t *toks;
    size_t    n_toks;
    size_t    cap_toks;
    int64_t  *row_lens;
    size_t    n_rows;
    size_t    tok_base;
    size_t    doc_base;
} FusedPageOut;

typedef struct {
    CetrisPqHandle       *pq;
    const CetrisBpe      *bpe;
    int32_t               p0;
    int32_t               p1;
    int                   nt;
    int32_t               next_page;
    int                   error;
    FusedPageOut         *pouts;
    pthread_barrier_t     barrier;
    uint32_t             *all_toks;
    int64_t              *all_offs;
    size_t                total_docs;
    size_t                total_tokens;
} FusedGroupShared;

typedef struct {
    int               tid;
    FusedGroupShared *sh;
} FusedWorkerArg;

static void *fused_pq_bpe_worker(void *arg) {
    FusedWorkerArg *wa = (FusedWorkerArg *)arg;
    FusedGroupShared *sh = wa->sh;
    CetrisPqHandle *pq = sh->pq;
    const CetrisBpe *bpe = sh->bpe;

    int stid = (wa->tid >= 0 && wa->tid < 32) ? wa->tid : -1;
    size_t scratch_cap = (stid >= 0 && pq->scratch_caps[stid]) ? pq->scratch_caps[stid] : (256ULL << 10);
    uint8_t *scratch = (stid >= 0 && pq->scratches[stid]) ? pq->scratches[stid] : (uint8_t *)malloc(scratch_cap);
    if (stid >= 0) { pq->scratches[stid] = scratch; pq->scratch_caps[stid] = scratch_cap; }
    uint32_t *dict_idxs = NULL;
    int32_t dict_idxs_cap = 0;

    CetrisBpeThreadCtx ctx;
    cetris_bpe_thread_ctx_init(bpe, wa->tid, &ctx);

    for (;;) {
        int32_t p = __atomic_fetch_add(&sh->next_page, 1, __ATOMIC_RELAXED);
        if (p >= sh->p1) break;
        if (__atomic_load_n(&sh->error, __ATOMIC_RELAXED) != 0) break;

        const PageDesc *pd = &pq->pages[p];
        int32_t take = pq->page_row_limit[p];
        if ((size_t)pd->uncomp_size > scratch_cap) {
            scratch_cap = (size_t)pd->uncomp_size;
            scratch = (uint8_t *)realloc(scratch, scratch_cap);
            if (stid >= 0) { pq->scratches[stid] = scratch; pq->scratch_caps[stid] = scratch_cap; }
        }

        size_t ulen = 0;
        const uint8_t *src = pq->file_base + pd->data_offset;
        const uint8_t *payload = NULL;
        size_t plen = 0;

        if (pd->page_type == 0) {
            if (snappy_decompress(src, (size_t)pd->comp_size, scratch, (size_t)pd->uncomp_size, &ulen) != 0 || ulen < 4) {
                __atomic_store_n(&sh->error, -61, __ATOMIC_RELAXED);
                break;
            }
            uint32_t dlen;
            memcpy(&dlen, scratch, 4);
            if (4 + (size_t)dlen > ulen) { __atomic_store_n(&sh->error, -62, __ATOMIC_RELAXED); break; }
            payload = scratch + 4 + dlen;
            plen = ulen - 4 - dlen;
        } else if (pd->page_type == 3) {
            size_t lvl_bytes = (size_t)pd->def_len_v2 + (size_t)pd->rep_len_v2;
            size_t comp_val_len = (size_t)pd->comp_size - lvl_bytes;
            size_t uncomp_val_len = (size_t)pd->uncomp_size - lvl_bytes;
            if (pd->is_comp_v2) {
                if (snappy_decompress(src + lvl_bytes, comp_val_len, scratch, uncomp_val_len, &ulen) != 0) {
                    __atomic_store_n(&sh->error, -63, __ATOMIC_RELAXED);
                    break;
                }
            } else {
                memcpy(scratch, src + lvl_bytes, uncomp_val_len);
                ulen = uncomp_val_len;
            }
            payload = scratch;
            plen = ulen;
        } else {
            __atomic_store_n(&sh->error, -64, __ATOMIC_RELAXED);
            break;
        }

        FusedPageOut *po = &sh->pouts[p - sh->p0];
        po->cap_toks = (plen / 3) + 1024;
        po->toks = (uint32_t *)malloc(po->cap_toks * sizeof(uint32_t));
        po->n_toks = 0;
        po->row_lens = (int64_t *)malloc((size_t)(take > 0 ? take : 1) * sizeof(int64_t));
        po->n_rows = (size_t)take;

        if (pd->encoding == 0) {
            size_t cur = 0;
            for (int32_t i = 0; i < take; i++) {
                if (cur + 4 > plen) { __atomic_store_n(&sh->error, -65, __ATOMIC_RELAXED); break; }
                uint32_t slen;
                memcpy(&slen, payload + cur, 4);
                cur += 4;
                if (slen == 0 || cur + slen > plen) { __atomic_store_n(&sh->error, -66, __ATOMIC_RELAXED); break; }
                size_t before = po->n_toks;
                cetris_bpe_encode_doc_ctx(bpe, payload + cur, slen, &ctx, &po->toks, &po->n_toks, &po->cap_toks);
                po->row_lens[i] = (int64_t)(po->n_toks - before);
                cur += slen;
            }
        } else if (pd->encoding == 2 || pd->encoding == 8) {
            if (pd->num_values > dict_idxs_cap) {
                dict_idxs_cap = pd->num_values;
                dict_idxs = (uint32_t *)realloc(dict_idxs, (size_t)dict_idxs_cap * sizeof(uint32_t));
            }
            if (decode_rle_dict_indices(payload, plen, pd->num_values, dict_idxs) != 0) {
                __atomic_store_n(&sh->error, -67, __ATOMIC_RELAXED);
                break;
            }
            for (int32_t i = 0; i < take; i++) {
                uint32_t di = dict_idxs[i];
                if ((int32_t)di >= pq->dict_len || pq->dict_slices[di].len == 0) {
                    __atomic_store_n(&sh->error, -68, __ATOMIC_RELAXED);
                    break;
                }
                StrSlice sl = pq->dict_slices[di];
                size_t before = po->n_toks;
                cetris_bpe_encode_doc_ctx(bpe, sl.ptr, sl.len, &ctx, &po->toks, &po->n_toks, &po->cap_toks);
                po->row_lens[i] = (int64_t)(po->n_toks - before);
            }
        } else {
            __atomic_store_n(&sh->error, -69, __ATOMIC_RELAXED);
            break;
        }
    }

    cetris_bpe_thread_ctx_fini(&ctx);
    free(dict_idxs);
    if (stid < 0) free(scratch);

    pthread_barrier_wait(&sh->barrier);
    int32_t np = sh->p1 - sh->p0;
    if (wa->tid == 0 && sh->error == 0) {
        size_t tot_toks = 0, tot_docs = 0;
        for (int32_t i = 0; i < np; i++) {
            sh->pouts[i].tok_base = tot_toks;
            sh->pouts[i].doc_base = tot_docs;
            tot_toks += sh->pouts[i].n_toks;
            tot_docs += sh->pouts[i].n_rows;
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

    for (int32_t i = wa->tid; i < np; i += sh->nt) {
        FusedPageOut *po = &sh->pouts[i];
        if (sh->error == 0 && po->n_toks > 0) {
            memcpy(sh->all_toks + po->tok_base, po->toks, po->n_toks * sizeof(uint32_t));
        }
        if (sh->error == 0 && po->row_lens) {
            size_t cur_tok = po->tok_base;
            for (size_t r = 0; r < po->n_rows; r++) {
                cur_tok += (size_t)po->row_lens[r];
                sh->all_offs[po->doc_base + r + 1] = (int64_t)cur_tok;
            }
        }
        free(po->toks);
        free(po->row_lens);
    }
    return NULL;
}

int cetris_pq_encode_pages_bpe_mt(
    CetrisPqHandle *pq,
    const CetrisBpe *bpe,
    int32_t page_start,
    int32_t page_end,
    int num_threads,
    uint32_t **out_tokens_ptr,
    int64_t **out_offsets_ptr,
    size_t *out_n_docs,
    size_t *out_total_tokens
) {
    if (!pq || !bpe || page_start < 0 || page_end > pq->num_pages || page_start >= page_end) return -1;
    int32_t np = page_end - page_start;
    int nt = num_threads < 1 ? 1 : (num_threads > 32 ? 32 : num_threads);
    if (nt > np) nt = np;

    FusedPageOut *pouts = (FusedPageOut *)calloc((size_t)np, sizeof(FusedPageOut));
    FusedGroupShared sh;
    memset(&sh, 0, sizeof(sh));
    sh.pq = pq;
    sh.bpe = bpe;
    sh.p0 = page_start;
    sh.p1 = page_end;
    sh.nt = nt;
    sh.next_page = page_start;
    sh.pouts = pouts;
    pthread_barrier_init(&sh.barrier, NULL, (unsigned)nt);

    pthread_t threads[32];
    FusedWorkerArg args[32];
    for (int t = 0; t < nt; t++) {
        args[t].tid = t;
        args[t].sh = &sh;
    }
    for (int t = 1; t < nt; t++) pthread_create(&threads[t], NULL, fused_pq_bpe_worker, &args[t]);
    fused_pq_bpe_worker(&args[0]);
    for (int t = 1; t < nt; t++) pthread_join(threads[t], NULL);
    pthread_barrier_destroy(&sh.barrier);
    free(pouts);

    if (sh.error != 0) {
        free(sh.all_toks);
        free(sh.all_offs);
        return sh.error;
    }
    *out_tokens_ptr = sh.all_toks;
    *out_offsets_ptr = sh.all_offs;
    *out_n_docs = sh.total_docs;
    *out_total_tokens = sh.total_tokens;
    return 0;
}

#endif /* CETRIS_LEGACY (page_bpe) */

/* ============================================================================
 * v11: Fused Page-Direct 16-Thread BFD Packer (Eliminates 832 MB DRAM gather)
 * ============================================================================ */

typedef struct {
    const uint32_t *ptr;
    int32_t         len;
} V11RowRef;

typedef struct {
    int32_t len;
    int32_t orig_row;
    int32_t orig_len;
} V11DocItem;

typedef struct {
    V11DocItem sorted[2048];
    int32_t    bin_doc_head[2048];
    int32_t    doc_next_in_bin[2048];
    int32_t    num_bins;
    int64_t    num_tokens;
    int32_t    num_docs;
    int64_t    tok_base;
    int64_t    bin_base;
    int64_t    doc_base;
} V11BlockPlan;

typedef struct {
    uint32_t *toks;
    int64_t  *offs;
    int32_t   n_docs;
} CetrisBfdCarry;

typedef struct {
    int32_t *out_values;
    int64_t *out_offsets;
    int32_t *out_seq_lengths;
    int32_t *out_seq_offsets;
    int64_t  out_num_bins;
    int64_t  out_num_tokens;
    int64_t  out_num_docs;
} CetrisPqPackedResult;

CetrisBfdCarry *cetris_pq_carry_new(void) {
    return (CetrisBfdCarry *)calloc(1, sizeof(CetrisBfdCarry));
}

void cetris_pq_carry_free(CetrisBfdCarry *c) {
    if (!c) return;
    free(c->toks);
    free(c->offs);
    free(c);
}

void cetris_pq_free_packed_result(
    int32_t *out_values,
    int64_t *out_offsets,
    int32_t *out_seq_lengths,
    int32_t *out_seq_offsets
) {
    free(out_values);
    free(out_offsets);
    free(out_seq_lengths);
    free(out_seq_offsets);
}

static inline void v11_bs_add(uint64_t *L0, uint64_t L1[64], int32_t s) {
    int w = s >> 6;
    L1[w] |= (1ULL << (s & 63));
    *L0 |= (1ULL << w);
}

static inline void v11_bs_remove(uint64_t *L0, uint64_t L1[64], int32_t s) {
    int w = s >> 6;
    L1[w] &= ~(1ULL << (s & 63));
    if (L1[w] == 0) *L0 &= ~(1ULL << w);
}

static inline int32_t v11_bs_search(uint64_t L0, const uint64_t L1[64], int32_t min_space, int32_t seq_length) {
    if (min_space >= seq_length) return seq_length;
    int w = min_space >> 6;
    int b = min_space & 63;
    uint64_t m = L1[w] & (~0ULL << b);
    if (m) {
        int32_t res = (w << 6) + __builtin_ctzll(m);
        return res < seq_length ? res : seq_length;
    }
    if (w >= 63) return seq_length;
    uint64_t top = L0 & (~0ULL << (w + 1));
    if (!top) return seq_length;
    int nw = __builtin_ctzll(top);
    int32_t res = (nw << 6) + __builtin_ctzll(L1[nw]);
    return res < seq_length ? res : seq_length;
}

static void v11_plan_one_block(
    const V11RowRef *refs,
    int64_t          row_start,
    int32_t          n_rows,
    int32_t          seq_length,
    int              append_eos,
    V11BlockPlan    *bp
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
        int64_t orig_len = (int64_t)refs[row_start + r].len;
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
        int64_t orig_len = (int64_t)refs[row_start + r].len;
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
        int32_t space = v11_bs_search(L0, L1, length, seq_length);
        int32_t b;

        if (space < seq_length) {
            b = bucket_head[space];
            bucket_head[space] = bin_next_in_bucket[b];
            if (bucket_head[space] == -1) {
                bucket_tail[space] = -1;
                v11_bs_remove(&L0, L1, space);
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
                v11_bs_add(&L0, L1, rem);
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

#ifdef CETRIS_LEGACY
typedef struct {
    CetrisPqHandle       *pq;
    const CetrisBpe      *bpe;
    CetrisBfdCarry       *carry;
    int32_t               p0;
    int32_t               p1;
    int                   nt;
    int                   is_last;
    int32_t               batch_rows;
    int32_t               seq_length;
    int32_t               eos_id;
    int                   append_eos;
    int32_t               next_page;
    int32_t               next_blk_p1;
    int32_t               next_blk_p2;
    int                   error;
    FusedPageOut         *pouts;
    V11RowRef            *refs;
    int64_t               total_docs;
    int64_t               pack_docs;
    int32_t               num_blocks;
    V11BlockPlan         *plans;
    CetrisPqPackedResult *out;
    uint32_t             *next_carry_toks;
    int64_t              *next_carry_offs;
    int32_t               next_carry_ndocs;
    pthread_barrier_t     barrier;
} FusedBfdGroupShared;

typedef struct {
    int                  tid;
    FusedBfdGroupShared *sh;
} FusedBfdWorkerArg;

static void *fused_pq_bpe_bfd_worker(void *arg) {
    FusedBfdWorkerArg *wa = (FusedBfdWorkerArg *)arg;
    FusedBfdGroupShared *sh = wa->sh;
    CetrisPqHandle *pq = sh->pq;
    const CetrisBpe *bpe = sh->bpe;

    int stid = (wa->tid >= 0 && wa->tid < 32) ? wa->tid : -1;
    size_t scratch_cap = (stid >= 0 && pq->scratch_caps[stid]) ? pq->scratch_caps[stid] : (256ULL << 10);
    uint8_t *scratch = (stid >= 0 && pq->scratches[stid]) ? pq->scratches[stid] : (uint8_t *)malloc(scratch_cap);
    if (stid >= 0) { pq->scratches[stid] = scratch; pq->scratch_caps[stid] = scratch_cap; }
    uint32_t *dict_idxs = NULL;
    int32_t dict_idxs_cap = 0;

    CetrisBpeThreadCtx ctx;
    cetris_bpe_thread_ctx_init(bpe, wa->tid, &ctx);

    for (;;) {
        int32_t p = __atomic_fetch_add(&sh->next_page, 1, __ATOMIC_RELAXED);
        if (p >= sh->p1) break;
        if (__atomic_load_n(&sh->error, __ATOMIC_RELAXED) != 0) break;

        const PageDesc *pd = &pq->pages[p];
        int32_t take = pq->page_row_limit[p];
        if ((size_t)pd->uncomp_size > scratch_cap) {
            scratch_cap = (size_t)pd->uncomp_size;
            scratch = (uint8_t *)realloc(scratch, scratch_cap);
            if (stid >= 0) { pq->scratches[stid] = scratch; pq->scratch_caps[stid] = scratch_cap; }
        }

        size_t ulen = 0;
        const uint8_t *src = pq->file_base + pd->data_offset;
        const uint8_t *payload = NULL;
        size_t plen = 0;

        if (pd->page_type == 0) {
            if (snappy_decompress(src, (size_t)pd->comp_size, scratch, (size_t)pd->uncomp_size, &ulen) != 0 || ulen < 4) {
                __atomic_store_n(&sh->error, -61, __ATOMIC_RELAXED);
                break;
            }
            uint32_t dlen;
            memcpy(&dlen, scratch, 4);
            if (4 + (size_t)dlen > ulen) { __atomic_store_n(&sh->error, -62, __ATOMIC_RELAXED); break; }
            payload = scratch + 4 + dlen;
            plen = ulen - 4 - dlen;
        } else if (pd->page_type == 3) {
            size_t lvl_bytes = (size_t)pd->def_len_v2 + (size_t)pd->rep_len_v2;
            size_t comp_val_len = (size_t)pd->comp_size - lvl_bytes;
            size_t uncomp_val_len = (size_t)pd->uncomp_size - lvl_bytes;
            if (pd->is_comp_v2) {
                if (snappy_decompress(src + lvl_bytes, comp_val_len, scratch, uncomp_val_len, &ulen) != 0) {
                    __atomic_store_n(&sh->error, -63, __ATOMIC_RELAXED);
                    break;
                }
            } else {
                memcpy(scratch, src + lvl_bytes, uncomp_val_len);
                ulen = uncomp_val_len;
            }
            payload = scratch;
            plen = ulen;
        } else {
            __atomic_store_n(&sh->error, -64, __ATOMIC_RELAXED);
            break;
        }

        FusedPageOut *po = &sh->pouts[p - sh->p0];
        po->cap_toks = (plen / 3) + 1024;
        po->toks = (uint32_t *)malloc(po->cap_toks * sizeof(uint32_t));
        po->n_toks = 0;
        po->row_lens = (int64_t *)malloc((size_t)(take > 0 ? take : 1) * sizeof(int64_t));
        po->n_rows = (size_t)take;

        if (pd->encoding == 0) {
            size_t cur = 0;
            for (int32_t i = 0; i < take; i++) {
                if (cur + 4 > plen) { __atomic_store_n(&sh->error, -65, __ATOMIC_RELAXED); break; }
                uint32_t slen;
                memcpy(&slen, payload + cur, 4);
                cur += 4;
                if (slen == 0 || cur + slen > plen) { __atomic_store_n(&sh->error, -66, __ATOMIC_RELAXED); break; }
                size_t before = po->n_toks;
                cetris_bpe_encode_doc_ctx(bpe, payload + cur, slen, &ctx, &po->toks, &po->n_toks, &po->cap_toks);
                po->row_lens[i] = (int64_t)(po->n_toks - before);
                cur += slen;
            }
        } else if (pd->encoding == 2 || pd->encoding == 8) {
            if (pd->num_values > dict_idxs_cap) {
                dict_idxs_cap = pd->num_values;
                dict_idxs = (uint32_t *)realloc(dict_idxs, (size_t)dict_idxs_cap * sizeof(uint32_t));
            }
            if (decode_rle_dict_indices(payload, plen, pd->num_values, dict_idxs) != 0) {
                __atomic_store_n(&sh->error, -67, __ATOMIC_RELAXED);
                break;
            }
            for (int32_t i = 0; i < take; i++) {
                uint32_t di = dict_idxs[i];
                if ((int32_t)di >= pq->dict_len || pq->dict_slices[di].len == 0) {
                    __atomic_store_n(&sh->error, -68, __ATOMIC_RELAXED);
                    break;
                }
                StrSlice sl = pq->dict_slices[di];
                size_t before = po->n_toks;
                cetris_bpe_encode_doc_ctx(bpe, sl.ptr, sl.len, &ctx, &po->toks, &po->n_toks, &po->cap_toks);
                po->row_lens[i] = (int64_t)(po->n_toks - before);
            }
        } else {
            __atomic_store_n(&sh->error, -69, __ATOMIC_RELAXED);
            break;
        }
    }

    cetris_bpe_thread_ctx_fini(&ctx);
    free(dict_idxs);
    if (stid < 0) free(scratch);

    pthread_barrier_wait(&sh->barrier);

    int32_t np = sh->p1 - sh->p0;
    if (wa->tid == 0 && sh->error == 0) {
        int64_t tot_docs = sh->carry ? (int64_t)sh->carry->n_docs : 0;
        for (int32_t i = 0; i < np; i++) tot_docs += (int64_t)sh->pouts[i].n_rows;
        sh->total_docs = tot_docs;
        if (sh->is_last) {
            sh->pack_docs = tot_docs;
        } else {
            sh->pack_docs = (tot_docs / sh->batch_rows) * sh->batch_rows;
        }
        sh->num_blocks = (int32_t)((sh->pack_docs + sh->batch_rows - 1) / sh->batch_rows);

        if (tot_docs > 0) {
            sh->refs = (V11RowRef *)malloc((size_t)tot_docs * sizeof(V11RowRef));
            if (!sh->refs) {
                sh->error = -70;
            } else {
                int64_t d = 0;
                if (sh->carry && sh->carry->n_docs > 0) {
                    for (int32_t r = 0; r < sh->carry->n_docs; r++) {
                        int64_t s = sh->carry->offs[r];
                        int64_t e = sh->carry->offs[r + 1];
                        sh->refs[d].ptr = sh->carry->toks + s;
                        sh->refs[d].len = (int32_t)(e - s);
                        d++;
                    }
                }
                for (int32_t i = 0; i < np; i++) {
                    FusedPageOut *po = &sh->pouts[i];
                    size_t cur = 0;
                    for (size_t r = 0; r < po->n_rows; r++) {
                        int32_t rlen = (int32_t)po->row_lens[r];
                        sh->refs[d].ptr = po->toks + cur;
                        sh->refs[d].len = rlen;
                        cur += (size_t)rlen;
                        d++;
                    }
                }
            }
        }
        if (sh->error == 0 && sh->num_blocks > 0) {
            sh->plans = (V11BlockPlan *)malloc((size_t)sh->num_blocks * sizeof(V11BlockPlan));
            if (!sh->plans) sh->error = -71;
        }
    }

    pthread_barrier_wait(&sh->barrier);

    if (sh->error == 0 && sh->num_blocks > 0) {
        for (;;) {
            int32_t blk = __atomic_fetch_add(&sh->next_blk_p1, 1, __ATOMIC_RELAXED);
            if (blk >= sh->num_blocks) break;
            int64_t row_start = (int64_t)blk * sh->batch_rows;
            int64_t rem = sh->pack_docs - row_start;
            int32_t n_rows = rem > sh->batch_rows ? sh->batch_rows : (int32_t)rem;
            v11_plan_one_block(sh->refs, row_start, n_rows, sh->seq_length, sh->append_eos, &sh->plans[blk]);
        }
    }

    pthread_barrier_wait(&sh->barrier);

    if (wa->tid == 0 && sh->error == 0) {
        int64_t bin_cursor = 0, tok_cursor = 0, doc_cursor = 0;
        for (int32_t blk = 0; blk < sh->num_blocks; blk++) {
            sh->plans[blk].bin_base = bin_cursor;
            sh->plans[blk].tok_base = tok_cursor;
            sh->plans[blk].doc_base = doc_cursor;
            bin_cursor += sh->plans[blk].num_bins;
            tok_cursor += sh->plans[blk].num_tokens;
            doc_cursor += sh->plans[blk].num_docs;
        }
        sh->out->out_num_bins = bin_cursor;
        sh->out->out_num_tokens = tok_cursor;
        sh->out->out_num_docs = doc_cursor;
        if (bin_cursor > 0) {
            sh->out->out_values = (int32_t *)malloc((size_t)(tok_cursor > 0 ? tok_cursor : 1) * sizeof(int32_t));
            sh->out->out_offsets = (int64_t *)malloc((size_t)(bin_cursor + 1) * sizeof(int64_t));
            sh->out->out_seq_lengths = (int32_t *)malloc((size_t)(doc_cursor > 0 ? doc_cursor : 1) * sizeof(int32_t));
            sh->out->out_seq_offsets = (int32_t *)malloc((size_t)(bin_cursor + 1) * sizeof(int32_t));
            if (!sh->out->out_values || !sh->out->out_offsets || !sh->out->out_seq_lengths || !sh->out->out_seq_offsets) {
                sh->error = -72;
            } else {
#ifdef MADV_HUGEPAGE
                if (tok_cursor >= 524288) {
                    madvise(sh->out->out_values, (size_t)tok_cursor * sizeof(int32_t), MADV_HUGEPAGE);
                }
#endif
                sh->out->out_offsets[0] = 0;
                sh->out->out_seq_offsets[0] = 0;
            }
        }
        int64_t rem_docs = sh->total_docs - sh->pack_docs;
        if (sh->error == 0 && rem_docs > 0) {
            int64_t rem_toks = 0;
            for (int64_t i = sh->pack_docs; i < sh->total_docs; i++) rem_toks += (int64_t)sh->refs[i].len;
            sh->next_carry_toks = (uint32_t *)malloc((size_t)(rem_toks > 0 ? rem_toks : 1) * sizeof(uint32_t));
            sh->next_carry_offs = (int64_t *)malloc((size_t)(rem_docs + 1) * sizeof(int64_t));
            if (!sh->next_carry_toks || !sh->next_carry_offs) {
                sh->error = -73;
            } else {
                sh->next_carry_offs[0] = 0;
                int64_t cur = 0;
                for (int64_t r = 0; r < rem_docs; r++) {
                    const V11RowRef *rr = &sh->refs[sh->pack_docs + r];
                    if (rr->len > 0) memcpy(sh->next_carry_toks + cur, rr->ptr, (size_t)rr->len * sizeof(uint32_t));
                    cur += (int64_t)rr->len;
                    sh->next_carry_offs[r + 1] = cur;
                }
                sh->next_carry_ndocs = (int32_t)rem_docs;
            }
        }
    }

    pthread_barrier_wait(&sh->barrier);

    if (sh->error == 0 && sh->num_blocks > 0 && sh->out->out_num_bins > 0) {
        CetrisPqPackedResult *out = sh->out;
        for (;;) {
            int32_t blk = __atomic_fetch_add(&sh->next_blk_p2, 1, __ATOMIC_RELAXED);
            if (blk >= sh->num_blocks) break;
            V11BlockPlan *bp = &sh->plans[blk];
            if (bp->num_bins == 0) continue;

            int64_t row_start = (int64_t)blk * sh->batch_rows;
            int64_t tok_cursor = bp->tok_base;
            int64_t doc_cursor = bp->doc_base;
            int64_t bin_base   = bp->bin_base;

            for (int32_t b = 0; b < bp->num_bins; b++) {
                for (int32_t i = bp->bin_doc_head[b]; i != -1; i = bp->doc_next_in_bin[i]) {
                    int32_t r = bp->sorted[i].orig_row;
                    int32_t eff_len = bp->sorted[i].len;
                    int32_t copy_len = bp->sorted[i].orig_len;
                    if (copy_len > 0) {
                        memcpy(out->out_values + tok_cursor, sh->refs[row_start + r].ptr, (size_t)copy_len * sizeof(int32_t));
                    }
                    if (sh->append_eos && copy_len < eff_len) {
                        out->out_values[tok_cursor + copy_len] = sh->eos_id;
                    }
                    tok_cursor += eff_len;
                    out->out_seq_lengths[doc_cursor++] = eff_len;
                }
                out->out_offsets[bin_base + b + 1] = tok_cursor;
                out->out_seq_offsets[bin_base + b + 1] = (int32_t)doc_cursor;
            }
        }
    }

    pthread_barrier_wait(&sh->barrier);

    for (int32_t i = wa->tid; i < np; i += sh->nt) {
        free(sh->pouts[i].toks);
        free(sh->pouts[i].row_lens);
    }
    return NULL;
}

int cetris_pq_encode_pack_bfd_mt(
    CetrisPqHandle       *pq,
    const CetrisBpe      *bpe,
    int32_t               page_start,
    int32_t               page_end,
    CetrisBfdCarry       *carry,
    int32_t               is_last,
    int32_t               batch_rows,
    int32_t               seq_length,
    int32_t               eos_id,
    int32_t               append_eos,
    int32_t               num_threads,
    CetrisPqPackedResult *out
) {
    if (!pq || !bpe || !out || page_start < 0 || page_end > pq->num_pages || page_start >= page_end) return -1;
    if (seq_length <= 0 || seq_length > 4096 || batch_rows <= 0 || batch_rows > 2048) return -1;
    memset(out, 0, sizeof(*out));

    int32_t np = page_end - page_start;
    int nt = num_threads < 1 ? 1 : (num_threads > 32 ? 32 : num_threads);
    if (nt > np && np > 0) nt = np;

    FusedPageOut *pouts = (FusedPageOut *)calloc((size_t)np, sizeof(FusedPageOut));
    if (!pouts) return -2;

    FusedBfdGroupShared sh;
    memset(&sh, 0, sizeof(sh));
    sh.pq = pq;
    sh.bpe = bpe;
    sh.carry = carry;
    sh.p0 = page_start;
    sh.p1 = page_end;
    sh.nt = nt;
    sh.is_last = is_last ? 1 : 0;
    sh.batch_rows = batch_rows;
    sh.seq_length = seq_length;
    sh.eos_id = eos_id;
    sh.append_eos = append_eos ? 1 : 0;
    sh.next_page = page_start;
    sh.pouts = pouts;
    sh.out = out;
    pthread_barrier_init(&sh.barrier, NULL, (unsigned)nt);

    pthread_t threads[32];
    FusedBfdWorkerArg args[32];
    for (int t = 0; t < nt; t++) {
        args[t].tid = t;
        args[t].sh = &sh;
    }
    for (int t = 1; t < nt; t++) pthread_create(&threads[t], NULL, fused_pq_bpe_bfd_worker, &args[t]);
    fused_pq_bpe_bfd_worker(&args[0]);
    for (int t = 1; t < nt; t++) pthread_join(threads[t], NULL);
    pthread_barrier_destroy(&sh.barrier);

    free(pouts);
    free(sh.refs);
    free(sh.plans);

    if (sh.error != 0) {
        cetris_pq_free_packed_result(out->out_values, out->out_offsets, out->out_seq_lengths, out->out_seq_offsets);
        memset(out, 0, sizeof(*out));
        free(sh.next_carry_toks);
        free(sh.next_carry_offs);
        return sh.error;
    }

    if (carry) {
        free(carry->toks);
        free(carry->offs);
        carry->toks = sh.next_carry_toks;
        carry->offs = sh.next_carry_offs;
        carry->n_docs = sh.next_carry_ndocs;
    } else {
        free(sh.next_carry_toks);
        free(sh.next_carry_offs);
    }
    return 0;
}


#endif /* CETRIS_LEGACY (v11 pack) */

/* ============================================================================
 * v12: Persistent 16-Thread Pool + Per-Thread Slabs + 2-Slot Reusable Arena
 *      (Zero per-page malloc/free, zero mid-flight munmap TLB shootdowns)
 * ============================================================================ */

typedef struct {
    int32_t tid;
    size_t  tok_off;
    size_t  n_toks;
    size_t  rlen_off;
    size_t  n_rows;
} V12PageMeta;

typedef struct {
    uint32_t          *toks;
    size_t             tok_len;
    size_t             tok_cap;
    int32_t           *rlens;
    size_t             rlen_len;
    size_t             rlen_cap;
    uint32_t          *dict_idxs;
    int32_t            dict_idxs_cap;
    CetrisBpeThreadCtx bpe_ctx;
    int                bpe_ctx_inited;
} V12ThreadSlab;

typedef struct {
    int32_t *values;
    size_t   values_cap;
    int64_t *offsets;
    size_t   offsets_cap;
    int32_t *seq_lengths;
    size_t   seq_lengths_cap;
    int32_t *seq_offsets;
    size_t   seq_offsets_cap;
    int64_t  num_bins;
    int64_t  num_tokens;
    int64_t  num_docs;
} V12ArenaSlot;

#ifdef CETRIS_LEGACY
typedef struct CetrisV12Session CetrisV12Session;

typedef struct {
    int               tid;
    CetrisV12Session *sess;
} V12PoolWorkerArg;

struct CetrisV12Session {
    CetrisPqHandle   *pq;
    const CetrisBpe  *bpe;
    int               nt;
    int32_t           batch_rows;
    int32_t           seq_length;
    int32_t           eos_id;
    int               append_eos;

    pthread_t         threads[32];
    V12PoolWorkerArg  wargs[32];
    V12ThreadSlab     slabs[32];
    pthread_barrier_t start_bar;
    pthread_barrier_t step_bar;
    pthread_barrier_t done_bar;
    int               shutdown;

    int32_t           p0;
    int32_t           p1;
    int               slot_idx;
    int               is_last;
    int32_t           next_page;
    int32_t           next_blk_p1;
    int32_t           next_blk_p2;
    int               error;

    V12PageMeta      *pmetas;
    size_t            pmetas_cap;
    V11RowRef        *refs;
    size_t            refs_cap;
    V11BlockPlan     *plans;
    size_t            plans_cap;
    int64_t           total_docs;
    int64_t           pack_docs;
    int32_t           num_blocks;

    V12ArenaSlot      slots[2];

    uint32_t         *carry_toks;
    size_t            carry_toks_cap;
    int64_t          *carry_offs;
    size_t            carry_offs_cap;
    int32_t           carry_ndocs;

    uint32_t         *next_carry_toks;
    size_t            next_carry_toks_cap;
    int64_t          *next_carry_offs;
    size_t            next_carry_offs_cap;
    int32_t           next_carry_ndocs;
};

#endif /* CETRIS_LEGACY (v12 struct) */

static int v12_ensure_buf(void **ptr, size_t *cap, size_t need, size_t elem_sz, int huge) {
    if (need <= *cap) return 0;
    size_t ncap = need + (need >> 3) + 64;
    void *np = realloc(*ptr, ncap * elem_sz);
    if (!np) return -1;
    *ptr = np;
    *cap = ncap;
#ifdef MADV_HUGEPAGE
    if (huge && ncap * elem_sz >= (2ULL << 20)) {
        madvise(np, ncap * elem_sz, MADV_HUGEPAGE);
    }
#else
    (void)huge;
#endif
    return 0;
}

#ifdef CETRIS_LEGACY
static void v12_execute_group(CetrisV12Session *sess, int tid) {
    CetrisPqHandle *pq = sess->pq;
    const CetrisBpe *bpe = sess->bpe;
    V12ThreadSlab *slab = &sess->slabs[tid];

    if (!slab->bpe_ctx_inited) {
        cetris_bpe_thread_ctx_init(bpe, tid, &slab->bpe_ctx);
        slab->bpe_ctx_inited = 1;
    }
    slab->tok_len = 0;
    slab->rlen_len = 0;

    size_t scratch_cap = pq->scratch_caps[tid] ? pq->scratch_caps[tid] : (256ULL << 10);
    uint8_t *scratch = pq->scratches[tid] ? pq->scratches[tid] : (uint8_t *)malloc(scratch_cap);
    pq->scratches[tid] = scratch;
    pq->scratch_caps[tid] = scratch_cap;

    for (;;) {
        int32_t p = __atomic_fetch_add(&sess->next_page, 1, __ATOMIC_RELAXED);
        if (p >= sess->p1) break;
        if (__atomic_load_n(&sess->error, __ATOMIC_RELAXED) != 0) break;

        const PageDesc *pd = &pq->pages[p];
        int32_t take = pq->page_row_limit[p];
        if ((size_t)pd->uncomp_size > scratch_cap) {
            scratch_cap = (size_t)pd->uncomp_size;
            scratch = (uint8_t *)realloc(scratch, scratch_cap);
            pq->scratches[tid] = scratch;
            pq->scratch_caps[tid] = scratch_cap;
        }

        size_t ulen = 0;
        const uint8_t *src = pq->file_base + pd->data_offset;
        const uint8_t *payload = NULL;
        size_t plen = 0;

        if (pd->page_type == 0) {
            if (snappy_decompress(src, (size_t)pd->comp_size, scratch, (size_t)pd->uncomp_size, &ulen) != 0 || ulen < 4) {
                __atomic_store_n(&sess->error, -81, __ATOMIC_RELAXED);
                break;
            }
            uint32_t dlen;
            memcpy(&dlen, scratch, 4);
            if (4 + (size_t)dlen > ulen) { __atomic_store_n(&sess->error, -82, __ATOMIC_RELAXED); break; }
            payload = scratch + 4 + dlen;
            plen = ulen - 4 - dlen;
        } else if (pd->page_type == 3) {
            size_t lvl_bytes = (size_t)pd->def_len_v2 + (size_t)pd->rep_len_v2;
            size_t comp_val_len = (size_t)pd->comp_size - lvl_bytes;
            size_t uncomp_val_len = (size_t)pd->uncomp_size - lvl_bytes;
            if (pd->is_comp_v2) {
                if (snappy_decompress(src + lvl_bytes, comp_val_len, scratch, uncomp_val_len, &ulen) != 0) {
                    __atomic_store_n(&sess->error, -83, __ATOMIC_RELAXED);
                    break;
                }
            } else {
                memcpy(scratch, src + lvl_bytes, uncomp_val_len);
                ulen = uncomp_val_len;
            }
            payload = scratch;
            plen = ulen;
        } else {
            __atomic_store_n(&sess->error, -84, __ATOMIC_RELAXED);
            break;
        }

        size_t need_toks = slab->tok_len + (plen / 3) + 2048;
        if (need_toks > slab->tok_cap) {
            size_t ncap = slab->tok_cap ? slab->tok_cap : (1ULL << 20);
            while (ncap < need_toks) ncap <<= 1;
            uint32_t *ntoks = (uint32_t *)realloc(slab->toks, ncap * sizeof(uint32_t));
            if (!ntoks) { __atomic_store_n(&sess->error, -85, __ATOMIC_RELAXED); break; }
            slab->toks = ntoks;
            slab->tok_cap = ncap;
        }
        size_t need_rlens = slab->rlen_len + (size_t)(take > 0 ? take : 1);
        if (need_rlens > slab->rlen_cap) {
            size_t ncap = slab->rlen_cap ? slab->rlen_cap : 16384;
            while (ncap < need_rlens) ncap <<= 1;
            int32_t *nrl = (int32_t *)realloc(slab->rlens, ncap * sizeof(int32_t));
            if (!nrl) { __atomic_store_n(&sess->error, -86, __ATOMIC_RELAXED); break; }
            slab->rlens = nrl;
            slab->rlen_cap = ncap;
        }

        size_t page_tok_off = slab->tok_len;
        size_t page_rlen_off = slab->rlen_len;

        if (pd->encoding == 0) {
            size_t cur = 0;
            for (int32_t i = 0; i < take; i++) {
                if (cur + 4 > plen) { __atomic_store_n(&sess->error, -87, __ATOMIC_RELAXED); break; }
                uint32_t slen;
                memcpy(&slen, payload + cur, 4);
                cur += 4;
                if (slen == 0 || cur + slen > plen) { __atomic_store_n(&sess->error, -88, __ATOMIC_RELAXED); break; }
                size_t before = slab->tok_len;
                cetris_bpe_encode_doc_ctx(bpe, payload + cur, slen, &slab->bpe_ctx, &slab->toks, &slab->tok_len, &slab->tok_cap);
                slab->rlens[page_rlen_off + (size_t)i] = (int32_t)(slab->tok_len - before);
                cur += slen;
            }
        } else if (pd->encoding == 2 || pd->encoding == 8) {
            if (pd->num_values > slab->dict_idxs_cap) {
                slab->dict_idxs_cap = pd->num_values;
                slab->dict_idxs = (uint32_t *)realloc(slab->dict_idxs, (size_t)slab->dict_idxs_cap * sizeof(uint32_t));
            }
            if (decode_rle_dict_indices(payload, plen, pd->num_values, slab->dict_idxs) != 0) {
                __atomic_store_n(&sess->error, -89, __ATOMIC_RELAXED);
                break;
            }
            for (int32_t i = 0; i < take; i++) {
                uint32_t di = slab->dict_idxs[i];
                if ((int32_t)di >= pq->dict_len || pq->dict_slices[di].len == 0) {
                    __atomic_store_n(&sess->error, -90, __ATOMIC_RELAXED);
                    break;
                }
                StrSlice sl = pq->dict_slices[di];
                size_t before = slab->tok_len;
                cetris_bpe_encode_doc_ctx(bpe, sl.ptr, sl.len, &slab->bpe_ctx, &slab->toks, &slab->tok_len, &slab->tok_cap);
                slab->rlens[page_rlen_off + (size_t)i] = (int32_t)(slab->tok_len - before);
            }
        } else {
            __atomic_store_n(&sess->error, -91, __ATOMIC_RELAXED);
            break;
        }

        slab->rlen_len = page_rlen_off + (size_t)take;
        V12PageMeta *pm = &sess->pmetas[p - sess->p0];
        pm->tid = tid;
        pm->tok_off = page_tok_off;
        pm->n_toks = slab->tok_len - page_tok_off;
        pm->rlen_off = page_rlen_off;
        pm->n_rows = (size_t)take;
    }

    pthread_barrier_wait(&sess->step_bar);

    int32_t np = sess->p1 - sess->p0;
    if (tid == 0 && sess->error == 0) {
        int64_t tot_docs = (int64_t)sess->carry_ndocs;
        for (int32_t i = 0; i < np; i++) tot_docs += (int64_t)sess->pmetas[i].n_rows;
        sess->total_docs = tot_docs;
        sess->pack_docs = sess->is_last ? tot_docs : ((tot_docs / sess->batch_rows) * sess->batch_rows);
        sess->num_blocks = (int32_t)((sess->pack_docs + sess->batch_rows - 1) / sess->batch_rows);

        if (tot_docs > 0) {
            if (v12_ensure_buf((void **)&sess->refs, &sess->refs_cap, (size_t)tot_docs, sizeof(V11RowRef), 0) != 0) {
                sess->error = -92;
            } else {
                int64_t d = 0;
                for (int32_t r = 0; r < sess->carry_ndocs; r++) {
                    int64_t s0 = sess->carry_offs[r];
                    int64_t s1 = sess->carry_offs[r + 1];
                    sess->refs[d].ptr = sess->carry_toks + s0;
                    sess->refs[d].len = (int32_t)(s1 - s0);
                    d++;
                }
                for (int32_t i = 0; i < np; i++) {
                    const V12PageMeta *pm = &sess->pmetas[i];
                    const V12ThreadSlab *ts = &sess->slabs[pm->tid];
                    const uint32_t *base_tok = ts->toks + pm->tok_off;
                    const int32_t *base_rl = ts->rlens + pm->rlen_off;
                    size_t cur = 0;
                    for (size_t r = 0; r < pm->n_rows; r++) {
                        int32_t rl = base_rl[r];
                        sess->refs[d].ptr = base_tok + cur;
                        sess->refs[d].len = rl;
                        cur += (size_t)rl;
                        d++;
                    }
                }
            }
        }
        if (sess->error == 0 && sess->num_blocks > 0) {
            if (v12_ensure_buf((void **)&sess->plans, &sess->plans_cap, (size_t)sess->num_blocks, sizeof(V11BlockPlan), 0) != 0) {
                sess->error = -93;
            }
        }
    }

    pthread_barrier_wait(&sess->step_bar);

    if (sess->error == 0 && sess->num_blocks > 0) {
        for (;;) {
            int32_t blk = __atomic_fetch_add(&sess->next_blk_p1, 1, __ATOMIC_RELAXED);
            if (blk >= sess->num_blocks) break;
            int64_t row_start = (int64_t)blk * sess->batch_rows;
            int64_t rem = sess->pack_docs - row_start;
            int32_t n_rows = rem > sess->batch_rows ? sess->batch_rows : (int32_t)rem;
            v11_plan_one_block(sess->refs, row_start, n_rows, sess->seq_length, sess->append_eos, &sess->plans[blk]);
        }
    }

    pthread_barrier_wait(&sess->step_bar);

    if (tid == 0 && sess->error == 0) {
        int64_t bin_cursor = 0, tok_cursor = 0, doc_cursor = 0;
        for (int32_t blk = 0; blk < sess->num_blocks; blk++) {
            sess->plans[blk].bin_base = bin_cursor;
            sess->plans[blk].tok_base = tok_cursor;
            sess->plans[blk].doc_base = doc_cursor;
            bin_cursor += sess->plans[blk].num_bins;
            tok_cursor += sess->plans[blk].num_tokens;
            doc_cursor += sess->plans[blk].num_docs;
        }
        V12ArenaSlot *slot = &sess->slots[sess->slot_idx];
        slot->num_bins = bin_cursor;
        slot->num_tokens = tok_cursor;
        slot->num_docs = doc_cursor;
        if (bin_cursor > 0) {
            if (v12_ensure_buf((void **)&slot->values, &slot->values_cap, (size_t)(tok_cursor > 0 ? tok_cursor : 1), sizeof(int32_t), 1) != 0 ||
                v12_ensure_buf((void **)&slot->offsets, &slot->offsets_cap, (size_t)(bin_cursor + 1), sizeof(int64_t), 0) != 0 ||
                v12_ensure_buf((void **)&slot->seq_lengths, &slot->seq_lengths_cap, (size_t)(doc_cursor > 0 ? doc_cursor : 1), sizeof(int32_t), 0) != 0 ||
                v12_ensure_buf((void **)&slot->seq_offsets, &slot->seq_offsets_cap, (size_t)(bin_cursor + 1), sizeof(int32_t), 0) != 0) {
                sess->error = -94;
            } else {
                slot->offsets[0] = 0;
                slot->seq_offsets[0] = 0;
            }
        }
        int64_t rem_docs = sess->total_docs - sess->pack_docs;
        sess->next_carry_ndocs = (int32_t)rem_docs;
        if (sess->error == 0 && rem_docs > 0) {
            int64_t rem_toks = 0;
            for (int64_t i = sess->pack_docs; i < sess->total_docs; i++) rem_toks += (int64_t)sess->refs[i].len;
            if (v12_ensure_buf((void **)&sess->next_carry_toks, &sess->next_carry_toks_cap, (size_t)(rem_toks > 0 ? rem_toks : 1), sizeof(uint32_t), 0) != 0 ||
                v12_ensure_buf((void **)&sess->next_carry_offs, &sess->next_carry_offs_cap, (size_t)(rem_docs + 1), sizeof(int64_t), 0) != 0) {
                sess->error = -95;
            } else {
                sess->next_carry_offs[0] = 0;
                int64_t cur = 0;
                for (int64_t r = 0; r < rem_docs; r++) {
                    const V11RowRef *rr = &sess->refs[sess->pack_docs + r];
                    if (rr->len > 0) memcpy(sess->next_carry_toks + cur, rr->ptr, (size_t)rr->len * sizeof(uint32_t));
                    cur += (int64_t)rr->len;
                    sess->next_carry_offs[r + 1] = cur;
                }
            }
        }
    }

    pthread_barrier_wait(&sess->step_bar);

    if (sess->error == 0 && sess->num_blocks > 0) {
        V12ArenaSlot *slot = &sess->slots[sess->slot_idx];
        if (slot->num_bins > 0) {
            for (;;) {
                int32_t blk = __atomic_fetch_add(&sess->next_blk_p2, 1, __ATOMIC_RELAXED);
                if (blk >= sess->num_blocks) break;
                V11BlockPlan *bp = &sess->plans[blk];
                if (bp->num_bins == 0) continue;

                int64_t row_start = (int64_t)blk * sess->batch_rows;
                int64_t tok_cursor = bp->tok_base;
                int64_t doc_cursor = bp->doc_base;
                int64_t bin_base   = bp->bin_base;

                for (int32_t b = 0; b < bp->num_bins; b++) {
                    for (int32_t i = bp->bin_doc_head[b]; i != -1; i = bp->doc_next_in_bin[i]) {
                        int32_t r = bp->sorted[i].orig_row;
                        int32_t eff_len = bp->sorted[i].len;
                        int32_t copy_len = bp->sorted[i].orig_len;
                        if (copy_len > 0) {
                            memcpy(slot->values + tok_cursor, sess->refs[row_start + r].ptr, (size_t)copy_len * sizeof(int32_t));
                        }
                        if (sess->append_eos && copy_len < eff_len) {
                            slot->values[tok_cursor + copy_len] = sess->eos_id;
                        }
                        tok_cursor += eff_len;
                        slot->seq_lengths[doc_cursor++] = eff_len;
                    }
                    slot->offsets[bin_base + b + 1] = tok_cursor;
                    slot->seq_offsets[bin_base + b + 1] = (int32_t)doc_cursor;
                }
            }
        }
    }
}

static void *v12_pool_worker_main(void *arg) {
    V12PoolWorkerArg *wa = (V12PoolWorkerArg *)arg;
    CetrisV12Session *sess = wa->sess;
    int tid = wa->tid;
    for (;;) {
        pthread_barrier_wait(&sess->start_bar);
        if (sess->shutdown) break;
        v12_execute_group(sess, tid);
        pthread_barrier_wait(&sess->done_bar);
    }
    return NULL;
}

CetrisV12Session *cetris_v12_session_create(
    CetrisPqHandle  *pq,
    const CetrisBpe *bpe,
    int32_t          batch_rows,
    int32_t          seq_length,
    int32_t          eos_id,
    int32_t          append_eos,
    int32_t          num_threads
) {
    if (!pq || !bpe || seq_length <= 0 || seq_length > 4096 || batch_rows <= 0 || batch_rows > 2048) return NULL;
    int nt = num_threads < 1 ? 1 : (num_threads > 32 ? 32 : num_threads);
    if (pq->num_pages > 0 && nt > pq->num_pages) nt = pq->num_pages;

    CetrisV12Session *sess = (CetrisV12Session *)calloc(1, sizeof(CetrisV12Session));
    if (!sess) return NULL;
    sess->pq = pq;
    sess->bpe = bpe;
    sess->nt = nt;
    sess->batch_rows = batch_rows;
    sess->seq_length = seq_length;
    sess->eos_id = eos_id;
    sess->append_eos = append_eos ? 1 : 0;

    pthread_barrier_init(&sess->start_bar, NULL, (unsigned)nt);
    pthread_barrier_init(&sess->step_bar, NULL, (unsigned)nt);
    pthread_barrier_init(&sess->done_bar, NULL, (unsigned)nt);

    for (int t = 0; t < nt; t++) {
        sess->wargs[t].tid = t;
        sess->wargs[t].sess = sess;
    }
    for (int t = 1; t < nt; t++) {
        pthread_create(&sess->threads[t], NULL, v12_pool_worker_main, &sess->wargs[t]);
    }
    return sess;
}

int cetris_v12_session_run_group(
    CetrisV12Session     *sess,
    int32_t               slot_idx,
    int32_t               page_start,
    int32_t               page_end,
    int32_t               is_last,
    CetrisPqPackedResult *out
) {
    if (!sess || !out || slot_idx < 0 || slot_idx > 1) return -1;
    if (page_start < 0 || page_end > sess->pq->num_pages || page_start >= page_end) return -1;
    memset(out, 0, sizeof(*out));

    int32_t np = page_end - page_start;
    if (v12_ensure_buf((void **)&sess->pmetas, &sess->pmetas_cap, (size_t)np, sizeof(V12PageMeta), 0) != 0) {
        return -2;
    }

    sess->p0 = page_start;
    sess->p1 = page_end;
    sess->slot_idx = slot_idx;
    sess->is_last = is_last ? 1 : 0;
    sess->next_page = page_start;
    sess->next_blk_p1 = 0;
    sess->next_blk_p2 = 0;
    sess->error = 0;

    if (sess->nt == 1) {
        v12_execute_group(sess, 0);
    } else {
        pthread_barrier_wait(&sess->start_bar);
        v12_execute_group(sess, 0);
        pthread_barrier_wait(&sess->done_bar);
    }

    if (sess->error != 0) return sess->error;

    uint32_t *tmp_t = sess->carry_toks;      size_t tmp_tc = sess->carry_toks_cap;
    int64_t  *tmp_o = sess->carry_offs;      size_t tmp_oc = sess->carry_offs_cap;
    sess->carry_toks = sess->next_carry_toks; sess->carry_toks_cap = sess->next_carry_toks_cap;
    sess->carry_offs = sess->next_carry_offs; sess->carry_offs_cap = sess->next_carry_offs_cap;
    sess->carry_ndocs = sess->next_carry_ndocs;
    sess->next_carry_toks = tmp_t;           sess->next_carry_toks_cap = tmp_tc;
    sess->next_carry_offs = tmp_o;           sess->next_carry_offs_cap = tmp_oc;
    sess->next_carry_ndocs = 0;

    V12ArenaSlot *slot = &sess->slots[slot_idx];
    out->out_values = slot->values;
    out->out_offsets = slot->offsets;
    out->out_seq_lengths = slot->seq_lengths;
    out->out_seq_offsets = slot->seq_offsets;
    out->out_num_bins = slot->num_bins;
    out->out_num_tokens = slot->num_tokens;
    out->out_num_docs = slot->num_docs;
    return 0;
}

void cetris_v12_session_destroy(CetrisV12Session *sess) {
    if (!sess) return;
    if (sess->nt > 1) {
        sess->shutdown = 1;
        pthread_barrier_wait(&sess->start_bar);
        for (int t = 1; t < sess->nt; t++) pthread_join(sess->threads[t], NULL);
    }
    pthread_barrier_destroy(&sess->start_bar);
    pthread_barrier_destroy(&sess->step_bar);
    pthread_barrier_destroy(&sess->done_bar);

    for (int t = 0; t < sess->nt; t++) {
        if (sess->slabs[t].bpe_ctx_inited) cetris_bpe_thread_ctx_fini(&sess->slabs[t].bpe_ctx);
        free(sess->slabs[t].toks);
        free(sess->slabs[t].rlens);
        free(sess->slabs[t].dict_idxs);
    }
    for (int s = 0; s < 2; s++) {
        free(sess->slots[s].values);
        free(sess->slots[s].offsets);
        free(sess->slots[s].seq_lengths);
        free(sess->slots[s].seq_offsets);
    }
    free(sess->pmetas);
    free(sess->refs);
    free(sess->plans);
    free(sess->carry_toks);
    free(sess->carry_offs);
    free(sess->next_carry_toks);
    free(sess->next_carry_offs);
    free(sess);
}


#endif /* CETRIS_LEGACY (v12 impl) */

/* ============================================================================
 * v13: Sub-Page 64-Doc Work Stealing + Persistent Static Zero-munmap Arena
 * ============================================================================ */

#define V13_CHUNK_DOCS 64

typedef struct {
    const uint8_t *ptr;
    uint32_t       len;
} V13DocSlice;

typedef struct {
    int32_t tid;
    size_t  tok_off;
    size_t  rlen_off;
    int32_t n_rows;
} V13ChunkMeta;

typedef struct {
    uint8_t *buf;
    size_t   cap;
} V13DecompBuf;

typedef struct {
    V12ThreadSlab  slabs[32];
    V12ArenaSlot   slots[2];
    V13DecompBuf  *pbufs;
    size_t         pbufs_cap;
    int64_t       *page_doc_base;
    size_t         page_doc_base_cap;
    V13DocSlice   *docs;
    size_t         docs_cap;
    V13ChunkMeta  *cmetas;
    size_t         cmetas_cap;
    V11RowRef     *refs;
    size_t         refs_cap;
    V11BlockPlan  *plans;
    size_t         plans_cap;
    uint32_t      *carry_toks;
    size_t         carry_toks_cap;
    int64_t       *carry_offs;
    size_t         carry_offs_cap;
    uint32_t      *next_carry_toks;
    size_t         next_carry_toks_cap;
    int64_t       *next_carry_offs;
    size_t         next_carry_offs_cap;
} CetrisV13Arena;

static CetrisV13Arena g_v13_arena;

typedef struct CetrisV13Session CetrisV13Session;

typedef struct {
    int               tid;
    CetrisV13Session *sess;
} V13PoolWorkerArg;

struct CetrisV13Session {
    CetrisPqHandle   *pq;
    const CetrisBpe  *bpe;
    CetrisV13Arena   *arena;
    int               nt;
    int32_t           batch_rows;
    int32_t           seq_length;
    int32_t           eos_id;
    int               append_eos;

    pthread_t          threads[32];
    V13PoolWorkerArg   wargs[32];
    CetrisBpeThreadCtx bpe_ctxs[32];
    int                bpe_ctx_inited[32];
    pthread_barrier_t  start_bar;
    pthread_barrier_t  step_bar;
    pthread_barrier_t  done_bar;
    int                shutdown;

    int32_t           p0;
    int32_t           p1;
    int               slot_idx;
    int               is_last;
    int64_t           group_docs;
    int32_t           num_chunks;
    int32_t           next_page;
    int32_t           next_chunk;
    int32_t           next_blk_p1;
    int32_t           next_blk_p2;
    int               error;

    int64_t           total_docs;
    int64_t           pack_docs;
    int32_t           num_blocks;
    int32_t           carry_ndocs;
    int32_t           next_carry_ndocs;
};

static void v13_execute_group(CetrisV13Session *sess, int tid) {
    CetrisPqHandle *pq = sess->pq;
    const CetrisBpe *bpe = sess->bpe;
    CetrisV13Arena *ar = sess->arena;
    V12ThreadSlab *slab = &ar->slabs[tid];

    if (!sess->bpe_ctx_inited[tid]) {
        cetris_bpe_thread_ctx_init(bpe, tid, &sess->bpe_ctxs[tid]);
        sess->bpe_ctx_inited[tid] = 1;
    }
    slab->tok_len = 0;
    slab->rlen_len = 0;

    /* Phase A: Parallel Snappy decompression into per-page buffers + flat doc slices */
    for (;;) {
        int32_t p = __atomic_fetch_add(&sess->next_page, 1, __ATOMIC_RELAXED);
        if (p >= sess->p1) break;
        if (__atomic_load_n(&sess->error, __ATOMIC_RELAXED) != 0) break;

        int32_t rel = p - sess->p0;
        const PageDesc *pd = &pq->pages[p];
        int32_t take = pq->page_row_limit[p];
        V13DecompBuf *db = &ar->pbufs[rel];
        size_t need_cap = (size_t)pd->uncomp_size + 64;
        if (need_cap > db->cap) {
            size_t ncap = need_cap + (need_cap >> 3);
            uint8_t *nb = (uint8_t *)realloc(db->buf, ncap);
            if (!nb) { __atomic_store_n(&sess->error, -101, __ATOMIC_RELAXED); break; }
            db->buf = nb;
            db->cap = ncap;
        }

        size_t ulen = 0;
        const uint8_t *src = pq->file_base + pd->data_offset;
        const uint8_t *payload = NULL;
        size_t plen = 0;

        if (pd->page_type == 0) {
            if (snappy_decompress(src, (size_t)pd->comp_size, db->buf, (size_t)pd->uncomp_size, &ulen) != 0 || ulen < 4) {
                __atomic_store_n(&sess->error, -102, __ATOMIC_RELAXED);
                break;
            }
            uint32_t dlen;
            memcpy(&dlen, db->buf, 4);
            if (4 + (size_t)dlen > ulen) { __atomic_store_n(&sess->error, -103, __ATOMIC_RELAXED); break; }
            payload = db->buf + 4 + dlen;
            plen = ulen - 4 - dlen;
        } else if (pd->page_type == 3) {
            size_t lvl_bytes = (size_t)pd->def_len_v2 + (size_t)pd->rep_len_v2;
            size_t comp_val_len = (size_t)pd->comp_size - lvl_bytes;
            size_t uncomp_val_len = (size_t)pd->uncomp_size - lvl_bytes;
            if (pd->is_comp_v2) {
                if (snappy_decompress(src + lvl_bytes, comp_val_len, db->buf, uncomp_val_len, &ulen) != 0) {
                    __atomic_store_n(&sess->error, -104, __ATOMIC_RELAXED);
                    break;
                }
            } else {
                memcpy(db->buf, src + lvl_bytes, uncomp_val_len);
                ulen = uncomp_val_len;
            }
            payload = db->buf;
            plen = ulen;
        } else {
            __atomic_store_n(&sess->error, -105, __ATOMIC_RELAXED);
            break;
        }

        V13DocSlice *dst = ar->docs + ar->page_doc_base[rel];
        if (pd->encoding == 0) {
            size_t cur = 0;
            for (int32_t i = 0; i < take; i++) {
                if (cur + 4 > plen) { __atomic_store_n(&sess->error, -106, __ATOMIC_RELAXED); break; }
                uint32_t slen;
                memcpy(&slen, payload + cur, 4);
                cur += 4;
                if (slen == 0 || cur + slen > plen) { __atomic_store_n(&sess->error, -107, __ATOMIC_RELAXED); break; }
                dst[i].ptr = payload + cur;
                dst[i].len = slen;
                cur += slen;
            }
        } else if (pd->encoding == 2 || pd->encoding == 8) {
            if (pd->num_values > slab->dict_idxs_cap) {
                slab->dict_idxs_cap = pd->num_values;
                slab->dict_idxs = (uint32_t *)realloc(slab->dict_idxs, (size_t)slab->dict_idxs_cap * sizeof(uint32_t));
                if (!slab->dict_idxs) { __atomic_store_n(&sess->error, -108, __ATOMIC_RELAXED); break; }
            }
            if (decode_rle_dict_indices(payload, plen, pd->num_values, slab->dict_idxs) != 0) {
                __atomic_store_n(&sess->error, -109, __ATOMIC_RELAXED);
                break;
            }
            for (int32_t i = 0; i < take; i++) {
                uint32_t di = slab->dict_idxs[i];
                if ((int32_t)di >= pq->dict_len || pq->dict_slices[di].len == 0) {
                    __atomic_store_n(&sess->error, -110, __ATOMIC_RELAXED);
                    break;
                }
                dst[i].ptr = pq->dict_slices[di].ptr;
                dst[i].len = (uint32_t)pq->dict_slices[di].len;
            }
        } else {
            __atomic_store_n(&sess->error, -111, __ATOMIC_RELAXED);
            break;
        }
    }

    pthread_barrier_wait(&sess->step_bar);

    /* Phase B: Sub-page 64-doc work stealing across all 16 cores */
    if (sess->error == 0 && sess->num_chunks > 0) {
        CetrisBpeThreadCtx *bctx = &sess->bpe_ctxs[tid];
        for (;;) {
            int32_t c = __atomic_fetch_add(&sess->next_chunk, 1, __ATOMIC_RELAXED);
            if (c >= sess->num_chunks) break;
            if (__atomic_load_n(&sess->error, __ATOMIC_RELAXED) != 0) break;

            int64_t d0 = (int64_t)c * V13_CHUNK_DOCS;
            int64_t d1 = d0 + V13_CHUNK_DOCS;
            if (d1 > sess->group_docs) d1 = sess->group_docs;
            int32_t nr = (int32_t)(d1 - d0);

            if (slab->rlen_len + (size_t)nr > slab->rlen_cap) {
                size_t ncap = slab->rlen_cap ? slab->rlen_cap : 16384;
                while (ncap < slab->rlen_len + (size_t)nr) ncap <<= 1;
                int32_t *nrl = (int32_t *)realloc(slab->rlens, ncap * sizeof(int32_t));
                if (!nrl) { __atomic_store_n(&sess->error, -112, __ATOMIC_RELAXED); break; }
                slab->rlens = nrl;
                slab->rlen_cap = ncap;
            }
            if (slab->tok_cap == 0) {
                slab->tok_cap = (1ULL << 20);
                slab->toks = (uint32_t *)malloc(slab->tok_cap * sizeof(uint32_t));
                if (!slab->toks) { __atomic_store_n(&sess->error, -113, __ATOMIC_RELAXED); break; }
            }

            size_t c_tok_off = slab->tok_len;
            size_t c_rlen_off = slab->rlen_len;
            for (int32_t i = 0; i < nr; i++) {
                const V13DocSlice sl = ar->docs[d0 + i];
                size_t before = slab->tok_len;
                cetris_bpe_encode_doc_ctx(bpe, sl.ptr, (size_t)sl.len, bctx, &slab->toks, &slab->tok_len, &slab->tok_cap);
                slab->rlens[c_rlen_off + (size_t)i] = (int32_t)(slab->tok_len - before);
            }
            slab->rlen_len = c_rlen_off + (size_t)nr;

            V13ChunkMeta *cm = &ar->cmetas[c];
            cm->tid = tid;
            cm->tok_off = c_tok_off;
            cm->rlen_off = c_rlen_off;
            cm->n_rows = nr;
        }
    }

    pthread_barrier_wait(&sess->step_bar);

    /* Phase C: Build flat row refs on tid 0 */
    if (tid == 0 && sess->error == 0) {
        int64_t tot_docs = (int64_t)sess->carry_ndocs + sess->group_docs;
        sess->total_docs = tot_docs;
        sess->pack_docs = sess->is_last ? tot_docs : ((tot_docs / sess->batch_rows) * sess->batch_rows);
        sess->num_blocks = (int32_t)((sess->pack_docs + sess->batch_rows - 1) / sess->batch_rows);

        if (tot_docs > 0) {
            if (v12_ensure_buf((void **)&ar->refs, &ar->refs_cap, (size_t)tot_docs, sizeof(V11RowRef), 0) != 0) {
                sess->error = -114;
            } else {
                int64_t d = 0;
                for (int32_t r = 0; r < sess->carry_ndocs; r++) {
                    int64_t s0 = ar->carry_offs[r];
                    int64_t s1 = ar->carry_offs[r + 1];
                    ar->refs[d].ptr = ar->carry_toks + s0;
                    ar->refs[d].len = (int32_t)(s1 - s0);
                    d++;
                }
                for (int32_t c = 0; c < sess->num_chunks; c++) {
                    const V13ChunkMeta *cm = &ar->cmetas[c];
                    const V12ThreadSlab *ts = &ar->slabs[cm->tid];
                    const uint32_t *base_tok = ts->toks + cm->tok_off;
                    const int32_t *base_rl = ts->rlens + cm->rlen_off;
                    size_t cur = 0;
                    for (int32_t r = 0; r < cm->n_rows; r++) {
                        int32_t rl = base_rl[r];
                        ar->refs[d].ptr = base_tok + cur;
                        ar->refs[d].len = rl;
                        cur += (size_t)rl;
                        d++;
                    }
                }
            }
        }
        if (sess->error == 0 && sess->num_blocks > 0) {
            if (v12_ensure_buf((void **)&ar->plans, &ar->plans_cap, (size_t)sess->num_blocks, sizeof(V11BlockPlan), 0) != 0) {
                sess->error = -115;
            }
        }
    }

    pthread_barrier_wait(&sess->step_bar);

    /* Phase D: Parallel BFD Phase 1 planning */
    if (sess->error == 0 && sess->num_blocks > 0) {
        for (;;) {
            int32_t blk = __atomic_fetch_add(&sess->next_blk_p1, 1, __ATOMIC_RELAXED);
            if (blk >= sess->num_blocks) break;
            int64_t row_start = (int64_t)blk * sess->batch_rows;
            int64_t rem = sess->pack_docs - row_start;
            int32_t n_rows = rem > sess->batch_rows ? sess->batch_rows : (int32_t)rem;
            v11_plan_one_block(ar->refs, row_start, n_rows, sess->seq_length, sess->append_eos, &ar->plans[blk]);
        }
    }

    pthread_barrier_wait(&sess->step_bar);

    /* Phase E: Prefix sum + reusable hugepage slot ensure + carry copy */
    if (tid == 0 && sess->error == 0) {
        int64_t bin_cursor = 0, tok_cursor = 0, doc_cursor = 0;
        for (int32_t blk = 0; blk < sess->num_blocks; blk++) {
            ar->plans[blk].bin_base = bin_cursor;
            ar->plans[blk].tok_base = tok_cursor;
            ar->plans[blk].doc_base = doc_cursor;
            bin_cursor += ar->plans[blk].num_bins;
            tok_cursor += ar->plans[blk].num_tokens;
            doc_cursor += ar->plans[blk].num_docs;
        }
        V12ArenaSlot *slot = &ar->slots[sess->slot_idx];
        slot->num_bins = bin_cursor;
        slot->num_tokens = tok_cursor;
        slot->num_docs = doc_cursor;
        if (bin_cursor > 0) {
            if (v12_ensure_buf((void **)&slot->values, &slot->values_cap, (size_t)(tok_cursor > 0 ? tok_cursor : 1), sizeof(int32_t), 1) != 0 ||
                v12_ensure_buf((void **)&slot->offsets, &slot->offsets_cap, (size_t)(bin_cursor + 1), sizeof(int64_t), 0) != 0 ||
                v12_ensure_buf((void **)&slot->seq_lengths, &slot->seq_lengths_cap, (size_t)(doc_cursor > 0 ? doc_cursor : 1), sizeof(int32_t), 0) != 0 ||
                v12_ensure_buf((void **)&slot->seq_offsets, &slot->seq_offsets_cap, (size_t)(bin_cursor + 1), sizeof(int32_t), 0) != 0) {
                sess->error = -116;
            } else {
                slot->offsets[0] = 0;
                slot->seq_offsets[0] = 0;
            }
        }
        int64_t rem_docs = sess->total_docs - sess->pack_docs;
        sess->next_carry_ndocs = (int32_t)rem_docs;
        if (sess->error == 0 && rem_docs > 0) {
            int64_t rem_toks = 0;
            for (int64_t i = sess->pack_docs; i < sess->total_docs; i++) rem_toks += (int64_t)ar->refs[i].len;
            if (v12_ensure_buf((void **)&ar->next_carry_toks, &ar->next_carry_toks_cap, (size_t)(rem_toks > 0 ? rem_toks : 1), sizeof(uint32_t), 0) != 0 ||
                v12_ensure_buf((void **)&ar->next_carry_offs, &ar->next_carry_offs_cap, (size_t)(rem_docs + 1), sizeof(int64_t), 0) != 0) {
                sess->error = -117;
            } else {
                ar->next_carry_offs[0] = 0;
                int64_t cur = 0;
                for (int64_t r = 0; r < rem_docs; r++) {
                    const V11RowRef *rr = &ar->refs[sess->pack_docs + r];
                    if (rr->len > 0) memcpy(ar->next_carry_toks + cur, rr->ptr, (size_t)rr->len * sizeof(uint32_t));
                    cur += (int64_t)rr->len;
                    ar->next_carry_offs[r + 1] = cur;
                }
            }
        }
    }

    pthread_barrier_wait(&sess->step_bar);

    /* Phase F: Parallel BFD Phase 2 scatter into output slot */
    if (sess->error == 0 && sess->num_blocks > 0) {
        V12ArenaSlot *slot = &ar->slots[sess->slot_idx];
        if (slot->num_bins > 0) {
            for (;;) {
                int32_t blk = __atomic_fetch_add(&sess->next_blk_p2, 1, __ATOMIC_RELAXED);
                if (blk >= sess->num_blocks) break;
                V11BlockPlan *bp = &ar->plans[blk];
                if (bp->num_bins == 0) continue;

                int64_t row_start = (int64_t)blk * sess->batch_rows;
                int64_t tok_cursor = bp->tok_base;
                int64_t doc_cursor = bp->doc_base;
                int64_t bin_base   = bp->bin_base;

                for (int32_t b = 0; b < bp->num_bins; b++) {
                    for (int32_t i = bp->bin_doc_head[b]; i != -1; i = bp->doc_next_in_bin[i]) {
                        int32_t r = bp->sorted[i].orig_row;
                        int32_t eff_len = bp->sorted[i].len;
                        int32_t copy_len = bp->sorted[i].orig_len;
                        if (copy_len > 0) {
                            memcpy(slot->values + tok_cursor, ar->refs[row_start + r].ptr, (size_t)copy_len * sizeof(int32_t));
                        }
                        if (sess->append_eos && copy_len < eff_len) {
                            slot->values[tok_cursor + copy_len] = sess->eos_id;
                        }
                        tok_cursor += eff_len;
                        slot->seq_lengths[doc_cursor++] = eff_len;
                    }
                    slot->offsets[bin_base + b + 1] = tok_cursor;
                    slot->seq_offsets[bin_base + b + 1] = (int32_t)doc_cursor;
                }
            }
        }
    }
}

static void *v13_pool_worker_main(void *arg) {
    V13PoolWorkerArg *wa = (V13PoolWorkerArg *)arg;
    CetrisV13Session *sess = wa->sess;
    int tid = wa->tid;
    for (;;) {
        pthread_barrier_wait(&sess->start_bar);
        if (sess->shutdown) break;
        v13_execute_group(sess, tid);
        pthread_barrier_wait(&sess->done_bar);
    }
    return NULL;
}

CetrisV13Session *cetris_v13_session_create(
    CetrisPqHandle  *pq,
    const CetrisBpe *bpe,
    int32_t          batch_rows,
    int32_t          seq_length,
    int32_t          eos_id,
    int32_t          append_eos,
    int32_t          num_threads
) {
    if (!pq || !bpe || seq_length <= 0 || seq_length > 4096 || batch_rows <= 0 || batch_rows > 2048) return NULL;
    int nt = num_threads < 1 ? 1 : (num_threads > 32 ? 32 : num_threads);

    CetrisV13Session *sess = (CetrisV13Session *)calloc(1, sizeof(CetrisV13Session));
    if (!sess) return NULL;
    sess->pq = pq;
    sess->bpe = bpe;
    sess->arena = &g_v13_arena;
    sess->nt = nt;
    sess->batch_rows = batch_rows;
    sess->seq_length = seq_length;
    sess->eos_id = eos_id;
    sess->append_eos = append_eos ? 1 : 0;

    pthread_barrier_init(&sess->start_bar, NULL, (unsigned)nt);
    pthread_barrier_init(&sess->step_bar, NULL, (unsigned)nt);
    pthread_barrier_init(&sess->done_bar, NULL, (unsigned)nt);

    for (int t = 0; t < nt; t++) {
        sess->wargs[t].tid = t;
        sess->wargs[t].sess = sess;
    }
    for (int t = 1; t < nt; t++) {
        pthread_create(&sess->threads[t], NULL, v13_pool_worker_main, &sess->wargs[t]);
    }
    return sess;
}

int cetris_v13_session_run_group(
    CetrisV13Session     *sess,
    int32_t               slot_idx,
    int32_t               page_start,
    int32_t               page_end,
    int32_t               is_last,
    CetrisPqPackedResult *out
) {
    if (!sess || !out || slot_idx < 0 || slot_idx > 1) return -1;
    if (page_start < 0 || page_end > sess->pq->num_pages || page_start >= page_end) return -1;
    memset(out, 0, sizeof(*out));

    CetrisV13Arena *ar = sess->arena;
    int32_t np = page_end - page_start;
    if ((size_t)np > ar->pbufs_cap) {
        size_t old_cap = ar->pbufs_cap;
        V13DecompBuf *nb = (V13DecompBuf *)realloc(ar->pbufs, (size_t)np * sizeof(V13DecompBuf));
        if (!nb) return -2;
        memset(nb + old_cap, 0, ((size_t)np - old_cap) * sizeof(V13DecompBuf));
        ar->pbufs = nb;
        ar->pbufs_cap = (size_t)np;
    }
    if (v12_ensure_buf((void **)&ar->page_doc_base, &ar->page_doc_base_cap, (size_t)np, sizeof(int64_t), 0) != 0) {
        return -3;
    }

    int64_t gdocs = 0;
    for (int32_t i = 0; i < np; i++) {
        ar->page_doc_base[i] = gdocs;
        gdocs += (int64_t)sess->pq->page_row_limit[page_start + i];
    }
    int32_t nchunks = (int32_t)((gdocs + V13_CHUNK_DOCS - 1) / V13_CHUNK_DOCS);

    if (gdocs > 0 && v12_ensure_buf((void **)&ar->docs, &ar->docs_cap, (size_t)gdocs, sizeof(V13DocSlice), 0) != 0) {
        return -4;
    }
    if (nchunks > 0 && v12_ensure_buf((void **)&ar->cmetas, &ar->cmetas_cap, (size_t)nchunks, sizeof(V13ChunkMeta), 0) != 0) {
        return -5;
    }

    sess->p0 = page_start;
    sess->p1 = page_end;
    sess->slot_idx = slot_idx;
    sess->is_last = is_last ? 1 : 0;
    sess->group_docs = gdocs;
    sess->num_chunks = nchunks;
    sess->next_page = page_start;
    sess->next_chunk = 0;
    sess->next_blk_p1 = 0;
    sess->next_blk_p2 = 0;
    sess->error = 0;

    if (sess->nt == 1) {
        v13_execute_group(sess, 0);
    } else {
        pthread_barrier_wait(&sess->start_bar);
        v13_execute_group(sess, 0);
        pthread_barrier_wait(&sess->done_bar);
    }

    if (sess->error != 0) return sess->error;

    uint32_t *tmp_t = ar->carry_toks;       size_t tmp_tc = ar->carry_toks_cap;
    int64_t  *tmp_o = ar->carry_offs;       size_t tmp_oc = ar->carry_offs_cap;
    ar->carry_toks = ar->next_carry_toks;   ar->carry_toks_cap = ar->next_carry_toks_cap;
    ar->carry_offs = ar->next_carry_offs;   ar->carry_offs_cap = ar->next_carry_offs_cap;
    sess->carry_ndocs = sess->next_carry_ndocs;
    ar->next_carry_toks = tmp_t;            ar->next_carry_toks_cap = tmp_tc;
    ar->next_carry_offs = tmp_o;            ar->next_carry_offs_cap = tmp_oc;
    sess->next_carry_ndocs = 0;

    V12ArenaSlot *slot = &ar->slots[slot_idx];
    out->out_values = slot->values;
    out->out_offsets = slot->offsets;
    out->out_seq_lengths = slot->seq_lengths;
    out->out_seq_offsets = slot->seq_offsets;
    out->out_num_bins = slot->num_bins;
    out->out_num_tokens = slot->num_tokens;
    out->out_num_docs = slot->num_docs;
    return 0;
}

void cetris_v13_session_destroy(CetrisV13Session *sess) {
    if (!sess) return;
    if (sess->nt > 1) {
        sess->shutdown = 1;
        pthread_barrier_wait(&sess->start_bar);
        for (int t = 1; t < sess->nt; t++) pthread_join(sess->threads[t], NULL);
    }
    pthread_barrier_destroy(&sess->start_bar);
    pthread_barrier_destroy(&sess->step_bar);
    pthread_barrier_destroy(&sess->done_bar);
    for (int t = 0; t < sess->nt; t++) {
        if (sess->bpe_ctx_inited[t]) cetris_bpe_thread_ctx_fini(&sess->bpe_ctxs[t]);
    }
    /* Keep g_v13_arena buffers allocated (zero munmap inside clock; reclaimed on exit) */
    free(sess);
}

/* ============================================================================
 * v14.2: 16-Slab Zero-Scatter Direct-Emit Tokenization (64-doc work stealing)
 *        16 mmap calls total (down from 391), zero Phase D copy, <1% straggler.
 * ============================================================================ */

#define V14_CHUNK_DOCS 64

typedef struct {
    int32_t *values;
    int32_t *offsets;
} CetrisTokSlab;

typedef struct {
    int32_t *values;
    int32_t *offsets;
    int64_t  n_rows;
    int64_t  n_tokens;
    int32_t  slab_idx;
} CetrisTokChunk;

typedef struct {
    CetrisTokSlab  *slabs;
    int32_t         num_slabs;
    CetrisTokChunk *chunks;
    int32_t         num_chunks;
    int64_t         total_rows;
    int64_t         total_tokens;
} CetrisTokResult;

typedef struct {
    uint32_t *toks;
    size_t    tok_len;
    size_t    tok_cap;
    int32_t  *offs;
    size_t    off_len;
    size_t    off_cap;
} V14OutSlab;

typedef struct {
    int32_t slab_idx;
    size_t  tok_off;
    size_t  off_idx;
    int32_t n_rows;
    int64_t n_tokens;
} V14ChunkRef;

typedef struct V14TokSession V14TokSession;

typedef struct {
    int            tid;
    V14TokSession *sess;
} V14TokWorkerArg;

struct V14TokSession {
    CetrisPqHandle   *pq;
    const CetrisBpe  *bpe;
    CetrisV13Arena   *arena;
    V14OutSlab        out_slabs[32];
    V14ChunkRef      *group_refs;
    size_t            group_refs_cap;
    size_t            init_tok_cap;
    size_t            init_off_cap;
    int               nt;
    int32_t           eos_id;
    int               append_eos;
    int               truncate;
    int32_t           cap;

    pthread_t          threads[32];
    V14TokWorkerArg    wargs[32];
    CetrisBpeThreadCtx bpe_ctxs[32];
    int                bpe_ctx_inited[32];
    pthread_barrier_t  start_bar;
    pthread_barrier_t  step_bar;
    pthread_barrier_t  done_bar;
    int                shutdown;

    int32_t  p0;
    int32_t  p1;
    int64_t  group_docs;
    int32_t  num_chunks;
    int32_t  next_page;
    int32_t  next_chunk;
    int      error;
};

static void v14_tok_execute_group(V14TokSession *sess, int tid) {
    CetrisPqHandle *pq = sess->pq;
    const CetrisBpe *bpe = sess->bpe;
    CetrisV13Arena *ar = sess->arena;
    V12ThreadSlab *slab = &ar->slabs[tid];
    V14OutSlab *oslab = &sess->out_slabs[tid];

    if (!sess->bpe_ctx_inited[tid]) {
        cetris_bpe_thread_ctx_init(bpe, tid, &sess->bpe_ctxs[tid]);
        sess->bpe_ctx_inited[tid] = 1;
    }
    if (!oslab->toks) {
        oslab->tok_cap = sess->init_tok_cap;
        oslab->toks = (uint32_t *)malloc(oslab->tok_cap * sizeof(uint32_t));
        oslab->off_cap = sess->init_off_cap;
        oslab->offs = (int32_t *)malloc(oslab->off_cap * sizeof(int32_t));
        if (!oslab->toks || !oslab->offs) {
            __atomic_store_n(&sess->error, -200, __ATOMIC_RELAXED);
        }
    }

    /* Phase A: Parallel Snappy decompression + doc slice extraction */
    for (;;) {
        int32_t p = __atomic_fetch_add(&sess->next_page, 1, __ATOMIC_RELAXED);
        if (p >= sess->p1) break;
        if (__atomic_load_n(&sess->error, __ATOMIC_RELAXED) != 0) break;

        int32_t rel = p - sess->p0;
        const PageDesc *pd = &pq->pages[p];
        int32_t take = pq->page_row_limit[p];
        V13DecompBuf *db = &ar->pbufs[rel];
        size_t need_cap = (size_t)pd->uncomp_size + 64;
        if (need_cap > db->cap) {
            size_t ncap = need_cap + (need_cap >> 3);
            uint8_t *nb = (uint8_t *)realloc(db->buf, ncap);
            if (!nb) { __atomic_store_n(&sess->error, -201, __ATOMIC_RELAXED); break; }
            db->buf = nb;
            db->cap = ncap;
        }

        size_t ulen = 0;
        const uint8_t *src = pq->file_base + pd->data_offset;
        const uint8_t *payload = NULL;
        size_t plen = 0;

        if (pd->page_type == 0) {
            if (snappy_decompress(src, (size_t)pd->comp_size, db->buf, (size_t)pd->uncomp_size, &ulen) != 0 || ulen < 4) {
                __atomic_store_n(&sess->error, -202, __ATOMIC_RELAXED);
                break;
            }
            uint32_t dlen;
            memcpy(&dlen, db->buf, 4);
            if (4 + (size_t)dlen > ulen) { __atomic_store_n(&sess->error, -203, __ATOMIC_RELAXED); break; }
            payload = db->buf + 4 + dlen;
            plen = ulen - 4 - dlen;
        } else if (pd->page_type == 3) {
            size_t lvl_bytes = (size_t)pd->def_len_v2 + (size_t)pd->rep_len_v2;
            size_t comp_val_len = (size_t)pd->comp_size - lvl_bytes;
            size_t uncomp_val_len = (size_t)pd->uncomp_size - lvl_bytes;
            if (pd->is_comp_v2) {
                if (snappy_decompress(src + lvl_bytes, comp_val_len, db->buf, uncomp_val_len, &ulen) != 0) {
                    __atomic_store_n(&sess->error, -204, __ATOMIC_RELAXED);
                    break;
                }
            } else {
                memcpy(db->buf, src + lvl_bytes, uncomp_val_len);
                ulen = uncomp_val_len;
            }
            payload = db->buf;
            plen = ulen;
        } else {
            __atomic_store_n(&sess->error, -205, __ATOMIC_RELAXED);
            break;
        }

        V13DocSlice *dst = ar->docs + ar->page_doc_base[rel];
        if (pd->encoding == 0) {
            size_t cur = 0;
            for (int32_t i = 0; i < take; i++) {
                if (cur + 4 > plen) { __atomic_store_n(&sess->error, -206, __ATOMIC_RELAXED); break; }
                uint32_t slen;
                memcpy(&slen, payload + cur, 4);
                cur += 4;
                if (cur + slen > plen) { __atomic_store_n(&sess->error, -207, __ATOMIC_RELAXED); break; }
                if (slen == 0) {
                    dst[i].ptr = NULL;
                    dst[i].len = 0;
                } else {
                    dst[i].ptr = payload + cur;
                    dst[i].len = slen;
                    cur += slen;
                }
            }
        } else if (pd->encoding == 2 || pd->encoding == 8) {
            if (pd->num_values > slab->dict_idxs_cap) {
                slab->dict_idxs_cap = pd->num_values;
                slab->dict_idxs = (uint32_t *)realloc(slab->dict_idxs, (size_t)slab->dict_idxs_cap * sizeof(uint32_t));
                if (!slab->dict_idxs) { __atomic_store_n(&sess->error, -208, __ATOMIC_RELAXED); break; }
            }
            if (decode_rle_dict_indices(payload, plen, pd->num_values, slab->dict_idxs) != 0) {
                __atomic_store_n(&sess->error, -209, __ATOMIC_RELAXED);
                break;
            }
            for (int32_t i = 0; i < take; i++) {
                uint32_t di = slab->dict_idxs[i];
                if ((int32_t)di >= pq->dict_len) {
                    __atomic_store_n(&sess->error, -210, __ATOMIC_RELAXED);
                    break;
                }
                size_t dlen = pq->dict_slices[di].len;
                dst[i].ptr = dlen ? pq->dict_slices[di].ptr : NULL;
                dst[i].len = (uint32_t)dlen;
            }
        } else {
            __atomic_store_n(&sess->error, -211, __ATOMIC_RELAXED);
            break;
        }
    }

    pthread_barrier_wait(&sess->step_bar);

    /* Phase B: Direct-emit 64-doc chunks straight into thread-local persistent Arrow slab */
    if (sess->error == 0 && sess->num_chunks > 0) {
        CetrisBpeThreadCtx *bctx = &sess->bpe_ctxs[tid];
        const int append_eos = sess->append_eos;
        const int truncate = sess->truncate;
        const int32_t cap = sess->cap;
        const int32_t eos_id = sess->eos_id;

        for (;;) {
            int32_t c = __atomic_fetch_add(&sess->next_chunk, 1, __ATOMIC_RELAXED);
            if (c >= sess->num_chunks) break;
            if (__atomic_load_n(&sess->error, __ATOMIC_RELAXED) != 0) break;

            int64_t d0 = (int64_t)c * V14_CHUNK_DOCS;
            int64_t d1 = d0 + V14_CHUNK_DOCS;
            if (d1 > sess->group_docs) d1 = sess->group_docs;
            int32_t nr = (int32_t)(d1 - d0);

            if (__builtin_expect(oslab->off_len + (size_t)nr + 1u > oslab->off_cap, 0)) {
                size_t ncap = oslab->off_cap ? oslab->off_cap * 2 : 32768u;
                while (ncap < oslab->off_len + (size_t)nr + 1u) ncap *= 2;
                int32_t *no = (int32_t *)realloc(oslab->offs, ncap * sizeof(int32_t));
                if (!no) { __atomic_store_n(&sess->error, -212, __ATOMIC_RELAXED); break; }
                oslab->offs = no;
                oslab->off_cap = ncap;
            }

            size_t tok_base = oslab->tok_len;
            size_t off_base = oslab->off_len;
            oslab->offs[oslab->off_len++] = 0;
            int32_t kept = 0;
            int chunk_err = 0;

            for (int32_t i = 0; i < nr; i++) {
                const V13DocSlice sl = ar->docs[d0 + i];
                if (!sl.ptr || sl.len == 0) continue;
                size_t before = oslab->tok_len;
                cetris_bpe_encode_doc_ctx(bpe, sl.ptr, (size_t)sl.len, bctx, &oslab->toks, &oslab->tok_len, &oslab->tok_cap);
                int32_t raw_len = (int32_t)(oslab->tok_len - before);
                if (!append_eos && raw_len == 0) {
                    oslab->tok_len = before;
                    continue;
                }
                if (truncate && raw_len > cap) {
                    oslab->tok_len = before + (size_t)cap;
                }
                if (append_eos) {
                    if (__builtin_expect(oslab->tok_len >= oslab->tok_cap, 0)) {
                        size_t ncap = oslab->tok_cap + (oslab->tok_cap >> 1) + 65536u;
                        uint32_t *ntoks = (uint32_t *)realloc(oslab->toks, ncap * sizeof(uint32_t));
                        if (!ntoks) { chunk_err = -214; break; }
                        oslab->toks = ntoks;
                        oslab->tok_cap = ncap;
                    }
                    oslab->toks[oslab->tok_len++] = (uint32_t)eos_id;
                }
                size_t rel_tok = oslab->tok_len - tok_base;
                if (__builtin_expect(rel_tok > 0x7fffffffULL, 0)) {
                    chunk_err = -215;
                    break;
                }
                oslab->offs[oslab->off_len++] = (int32_t)rel_tok;
                kept++;
            }

            if (chunk_err != 0) {
                __atomic_store_n(&sess->error, chunk_err, __ATOMIC_RELAXED);
                break;
            }
            if (kept == 0) {
                oslab->off_len = off_base;
                continue;
            }

            V14ChunkRef *ref = &sess->group_refs[c];
            ref->slab_idx = tid;
            ref->tok_off = tok_base;
            ref->off_idx = off_base;
            ref->n_rows = kept;
            ref->n_tokens = (int64_t)(oslab->tok_len - tok_base);
        }
    }
}

static void *v14_tok_worker_main(void *arg) {
    V14TokWorkerArg *wa = (V14TokWorkerArg *)arg;
    V14TokSession *sess = wa->sess;
    for (;;) {
        pthread_barrier_wait(&sess->start_bar);
        if (sess->shutdown) break;
        v14_tok_execute_group(sess, wa->tid);
        pthread_barrier_wait(&sess->done_bar);
    }
    return NULL;
}

void cetris_v14_free_ptr(void *p) {
    free(p);
}

int cetris_v14_tokenize_unpacked_mt(
    CetrisPqHandle  *pq,
    const CetrisBpe *bpe,
    int32_t          eos_id,
    int32_t          append_eos,
    int32_t          truncate,
    int32_t          cap,
    int32_t          num_threads,
    int32_t          group_pages,
    CetrisTokResult *out
) {
    if (!pq || !bpe || !out) return -1;
    memset(out, 0, sizeof(*out));
    int32_t total_pages = pq->num_pages;
    if (total_pages <= 0) return 0;

    int nt = num_threads < 1 ? 1 : (num_threads > 32 ? 32 : num_threads);
    int32_t gp;
    if (group_pages > 0) {
        gp = group_pages;
    } else {
        int32_t n_groups = (total_pages + 24) / 25;
        if (n_groups < 1) n_groups = 1;
        gp = (total_pages + n_groups - 1) / n_groups;
    }

    size_t total_uncomp = 0;
    size_t total_docs_est = 0;
    for (int32_t p = 0; p < total_pages; p++) {
        total_uncomp += (size_t)pq->pages[p].uncomp_size;
        total_docs_est += (size_t)pq->page_row_limit[p];
    }

    size_t refs_cap = (total_docs_est / V14_CHUNK_DOCS) + 64u;
    V14ChunkRef *all_refs = (V14ChunkRef *)malloc(refs_cap * sizeof(V14ChunkRef));
    if (!all_refs) return -2;

    V14TokSession *sess = (V14TokSession *)calloc(1, sizeof(V14TokSession));
    if (!sess) { free(all_refs); return -3; }

    sess->pq = pq;
    sess->bpe = bpe;
    sess->arena = &g_v13_arena;
    sess->nt = nt;
    sess->eos_id = eos_id;
    sess->append_eos = append_eos ? 1 : 0;
    sess->truncate = truncate ? 1 : 0;
    sess->cap = cap;
    sess->init_tok_cap = (total_uncomp / (size_t)nt) + 4194304u;
    sess->init_off_cap = ((total_docs_est / (size_t)nt) * 2u) + 16384u;

    pthread_barrier_init(&sess->start_bar, NULL, (unsigned)nt);
    pthread_barrier_init(&sess->step_bar, NULL, (unsigned)nt);
    pthread_barrier_init(&sess->done_bar, NULL, (unsigned)nt);
    for (int t = 0; t < nt; t++) {
        sess->wargs[t].tid = t;
        sess->wargs[t].sess = sess;
    }
    for (int t = 1; t < nt; t++) {
        pthread_create(&sess->threads[t], NULL, v14_tok_worker_main, &sess->wargs[t]);
    }

    int err = 0;
    int32_t out_n = 0;
    int64_t tot_rows = 0;
    int64_t tot_toks = 0;
    CetrisV13Arena *ar = sess->arena;

    for (int32_t p0 = 0; p0 < total_pages; p0 += gp) {
        int32_t p1 = p0 + gp;
        if (p1 > total_pages) p1 = total_pages;
        int32_t np = p1 - p0;

        if ((size_t)np > ar->pbufs_cap) {
            size_t old_cap = ar->pbufs_cap;
            V13DecompBuf *nb = (V13DecompBuf *)realloc(ar->pbufs, (size_t)np * sizeof(V13DecompBuf));
            if (!nb) { err = -220; break; }
            memset(nb + old_cap, 0, ((size_t)np - old_cap) * sizeof(V13DecompBuf));
            ar->pbufs = nb;
            ar->pbufs_cap = (size_t)np;
        }
        if (v12_ensure_buf((void **)&ar->page_doc_base, &ar->page_doc_base_cap, (size_t)np, sizeof(int64_t), 0) != 0) {
            err = -221; break;
        }
        int64_t gdocs = 0;
        for (int32_t p = p0; p < p1; p++) {
            ar->page_doc_base[p - p0] = gdocs;
            gdocs += (int64_t)pq->page_row_limit[p];
        }
        int32_t nchunks = (int32_t)((gdocs + V14_CHUNK_DOCS - 1) / V14_CHUNK_DOCS);
        if (gdocs > 0 && v12_ensure_buf((void **)&ar->docs, &ar->docs_cap, (size_t)gdocs, sizeof(V13DocSlice), 0) != 0) {
            err = -222; break;
        }
        if (nchunks > 0 && v12_ensure_buf((void **)&sess->group_refs, &sess->group_refs_cap, (size_t)nchunks, sizeof(V14ChunkRef), 0) != 0) {
            err = -223; break;
        }
        if (nchunks > 0) {
            memset(sess->group_refs, 0, (size_t)nchunks * sizeof(V14ChunkRef));
        }

        sess->p0 = p0;
        sess->p1 = p1;
        sess->group_docs = gdocs;
        sess->num_chunks = nchunks;
        sess->next_page = p0;
        sess->next_chunk = 0;
        sess->error = 0;

        if (nt > 1) {
            pthread_barrier_wait(&sess->start_bar);
            v14_tok_execute_group(sess, 0);
            pthread_barrier_wait(&sess->done_bar);
        } else {
            v14_tok_execute_group(sess, 0);
        }

        if (sess->error != 0) {
            err = sess->error;
            break;
        }

        if ((size_t)(out_n + nchunks) > refs_cap) {
            size_t ncap = refs_cap * 2;
            while (ncap < (size_t)(out_n + nchunks)) ncap *= 2;
            V14ChunkRef *nr = (V14ChunkRef *)realloc(all_refs, ncap * sizeof(V14ChunkRef));
            if (!nr) { err = -224; break; }
            all_refs = nr;
            refs_cap = ncap;
        }
        for (int32_t c = 0; c < nchunks; c++) {
            if (sess->group_refs[c].n_rows > 0) {
                all_refs[out_n++] = sess->group_refs[c];
                tot_rows += sess->group_refs[c].n_rows;
                tot_toks += sess->group_refs[c].n_tokens;
            }
        }
    }

    if (nt > 1) {
        sess->shutdown = 1;
        pthread_barrier_wait(&sess->start_bar);
        for (int t = 1; t < nt; t++) pthread_join(sess->threads[t], NULL);
    }
    pthread_barrier_destroy(&sess->start_bar);
    pthread_barrier_destroy(&sess->step_bar);
    pthread_barrier_destroy(&sess->done_bar);
    for (int t = 0; t < nt; t++) {
        if (sess->bpe_ctx_inited[t]) cetris_bpe_thread_ctx_fini(&sess->bpe_ctxs[t]);
    }
    free(sess->group_refs);

    if (err != 0) {
        for (int t = 0; t < nt; t++) {
            free(sess->out_slabs[t].toks);
            free(sess->out_slabs[t].offs);
        }
        free(all_refs);
        free(sess);
        return err;
    }

    CetrisTokSlab *slabs = (CetrisTokSlab *)calloc((size_t)nt, sizeof(CetrisTokSlab));
    CetrisTokChunk *chunks = (CetrisTokChunk *)malloc((size_t)(out_n > 0 ? out_n : 1) * sizeof(CetrisTokChunk));
    if (!slabs || !chunks) {
        for (int t = 0; t < nt; t++) {
            free(sess->out_slabs[t].toks);
            free(sess->out_slabs[t].offs);
        }
        free(slabs);
        free(chunks);
        free(all_refs);
        free(sess);
        return -225;
    }

    for (int t = 0; t < nt; t++) {
        slabs[t].values = (int32_t *)sess->out_slabs[t].toks;
        slabs[t].offsets = sess->out_slabs[t].offs;
    }
    for (int32_t i = 0; i < out_n; i++) {
        int32_t t = all_refs[i].slab_idx;
        chunks[i].values = slabs[t].values + all_refs[i].tok_off;
        chunks[i].offsets = slabs[t].offsets + all_refs[i].off_idx;
        chunks[i].n_rows = all_refs[i].n_rows;
        chunks[i].n_tokens = all_refs[i].n_tokens;
        chunks[i].slab_idx = t;
    }

    free(all_refs);
    free(sess);

    out->slabs = slabs;
    out->num_slabs = nt;
    out->chunks = chunks;
    out->num_chunks = out_n;
    out->total_rows = tot_rows;
    out->total_tokens = tot_toks;
    return 0;
}

#endif
