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

static inline int64_t read_zigzag64(Reader *r) {
    uint64_t u = read_varint(r);
    return (int64_t)((u >> 1) ^ -(int64_t)(u & 1ULL));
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


/* === CETRIS_FUSED_PARQUET_BPE === */
#ifdef CETRIS_FUSED_BPE
#if !defined(CETRIS_TU_PQ_V13) && !defined(CETRIS_TU_PQ_V14)
#define CETRIS_TU_PQ_V13 1
#define CETRIS_TU_PQ_V14 1
#endif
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

#if defined(CETRIS_TU_PQ_V13) || defined(CETRIS_TU_PQ_V14)
static CetrisPqHandle *cetris_pq_open_mapped(
    const uint8_t *file_base,
    size_t file_size,
    int64_t col_start_offset,
    int64_t col_total_compressed,
    int64_t expected_rows
);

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
    return cetris_pq_open_mapped(file_base, file_size, col_start_offset, col_total_compressed, expected_rows);
}

/* v15.0: Native C Thrift Compact Protocol Parquet footer reader (1 RG, SNAPPY text col) */
static int parse_parquet_footer_single_rg(
    const uint8_t *file_base,
    size_t file_size,
    const char *col_name,
    int64_t *out_start_offset,
    int64_t *out_total_compressed,
    int64_t *out_num_rows
) {
    if (file_size < 12 || memcmp(file_base + file_size - 4, "PAR1", 4) != 0) return -1;
    uint32_t footer_len = 0;
    memcpy(&footer_len, file_base + file_size - 8, 4);
    if (footer_len == 0 || (size_t)footer_len + 8u > file_size) return -2;

    size_t col_name_len = strlen(col_name);
    Reader r = { file_base + file_size - 8u - (size_t)footer_len, file_base + file_size - 8u };
    int16_t fid = 0;
    int found_col = 0;
    int64_t rg_rows = 0;
    int64_t start_off = 0, comp_sz = 0;

    while (r.p < r.end) {
        uint8_t b = *r.p++;
        if (b == 0) break;
        int ttype = b & 0x0f;
        int16_t delta = (b >> 4) & 0x0f;
        fid = (delta == 0) ? (int16_t)read_zigzag32(&r) : (int16_t)(fid + delta);

        if (fid == 4 && ttype == 9) {
            if (r.p >= r.end) return -3;
            uint8_t lb = *r.p++;
            uint64_t n_rg = (lb >> 4) & 0x0f;
            int et = lb & 0x0f;
            if (n_rg == 15) n_rg = read_varint(&r);
            if (n_rg != 1 || et != 12) return -4;

            /* RowGroup struct */
            int16_t rg_fid = 0;
            while (r.p < r.end) {
                uint8_t rb = *r.p++;
                if (rb == 0) break;
                int rt = rb & 0x0f;
                int16_t rd = (rb >> 4) & 0x0f;
                rg_fid = (rd == 0) ? (int16_t)read_zigzag32(&r) : (int16_t)(rg_fid + rd);
                if (rg_fid == 3 && rt == 6) {
                    rg_rows = read_zigzag64(&r);
                } else if (rg_fid == 1 && rt == 9) {
                    if (r.p >= r.end) return -5;
                    uint8_t clb = *r.p++;
                    uint64_t n_cols = (clb >> 4) & 0x0f;
                    int cet = clb & 0x0f;
                    if (n_cols == 15) n_cols = read_varint(&r);
                    if (cet != 12) return -6;
                    for (uint64_t ci = 0; ci < n_cols; ci++) {
                        /* ColumnChunk struct */
                        int16_t cc_fid = 0;
                        while (r.p < r.end) {
                            uint8_t cb = *r.p++;
                            if (cb == 0) break;
                            int ct = cb & 0x0f;
                            int16_t cd = (cb >> 4) & 0x0f;
                            cc_fid = (cd == 0) ? (int16_t)read_zigzag32(&r) : (int16_t)(cc_fid + cd);
                            if (cc_fid == 3 && ct == 12) {
                                /* ColumnMetaData struct */
                                int name_ok = 0, codec = -1, has_dict_off = 0;
                                int64_t c_comp = 0, data_off = 0, dict_off = 0;
                                int16_t cm_fid = 0;
                                while (r.p < r.end) {
                                    uint8_t mb = *r.p++;
                                    if (mb == 0) break;
                                    int mt = mb & 0x0f;
                                    int16_t md = (mb >> 4) & 0x0f;
                                    cm_fid = (md == 0) ? (int16_t)read_zigzag32(&r) : (int16_t)(cm_fid + md);
                                    if (cm_fid == 3 && mt == 9) {
                                        if (r.p >= r.end) return -7;
                                        uint8_t plb = *r.p++;
                                        uint64_t plen = (plb >> 4) & 0x0f;
                                        int pet = plb & 0x0f;
                                        if (plen == 15) plen = read_varint(&r);
                                        for (uint64_t pi = 0; pi < plen; pi++) {
                                            if (pet == 8) {
                                                uint64_t sl = read_varint(&r);
                                                if (r.p + sl > r.end) return -8;
                                                if (plen == 1 && sl == col_name_len && memcmp(r.p, col_name, col_name_len) == 0) {
                                                    name_ok = 1;
                                                }
                                                r.p += sl;
                                            } else {
                                                if (skip_thrift_value(&r, pet) != 0) return -9;
                                            }
                                        }
                                    } else if (cm_fid == 4 && mt == 5) {
                                        codec = read_zigzag32(&r);
                                    } else if (cm_fid == 7 && mt == 6) {
                                        c_comp = read_zigzag64(&r);
                                    } else if (cm_fid == 9 && mt == 6) {
                                        data_off = read_zigzag64(&r);
                                    } else if (cm_fid == 11 && mt == 6) {
                                        dict_off = read_zigzag64(&r);
                                        if (dict_off > 0) has_dict_off = 1;
                                    } else if (mt != 1 && mt != 2) {
                                        if (skip_thrift_value(&r, mt) != 0) return -10;
                                    }
                                }
                                if (name_ok) {
                                    if (codec != 1) return -11; /* SNAPPY == 1 */
                                    found_col = 1;
                                    comp_sz = c_comp;
                                    start_off = has_dict_off ? dict_off : data_off;
                                }
                            } else if (ct != 1 && ct != 2) {
                                if (skip_thrift_value(&r, ct) != 0) return -12;
                            }
                        }
                    }
                } else if (rt != 1 && rt != 2) {
                    if (skip_thrift_value(&r, rt) != 0) return -13;
                }
            }
        } else if (ttype != 1 && ttype != 2) {
            if (skip_thrift_value(&r, ttype) != 0) return -14;
        }
    }
    if (!found_col || rg_rows <= 0 || comp_sz <= 0 || start_off < 0) return -15;
    *out_start_offset = start_off;
    *out_total_compressed = comp_sz;
    *out_num_rows = rg_rows;
    return 0;
}

CetrisPqHandle *cetris_pq_open_auto(
    const char *parquet_path,
    const char *col_name,
    int64_t *out_num_rows
) {
    if (!parquet_path || !col_name || !out_num_rows) return NULL;
    int fd = open(parquet_path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 12) { close(fd); return NULL; }
    size_t file_size = (size_t)st.st_size;
    const uint8_t *file_base = (const uint8_t *)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (file_base == MAP_FAILED) return NULL;

    int64_t start_off = 0, comp_sz = 0, num_rows = 0;
    if (parse_parquet_footer_single_rg(file_base, file_size, col_name, &start_off, &comp_sz, &num_rows) != 0) {
        munmap((void *)file_base, file_size);
        return NULL;
    }
    *out_num_rows = num_rows;
    return cetris_pq_open_mapped(file_base, file_size, start_off, comp_sz, num_rows);
}

static CetrisPqHandle *cetris_pq_open_mapped(
    const uint8_t *file_base,
    size_t file_size,
    int64_t col_start_offset,
    int64_t col_total_compressed,
    int64_t expected_rows
) {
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
#endif /* CETRIS_TU_PQ_COMMON (pq_open) */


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

#ifdef CETRIS_TU_PQ_V13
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


#endif /* CETRIS_TU_PQ_V13 (v11 plan) */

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

#ifdef CETRIS_TU_PQ_V13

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

#endif /* CETRIS_TU_PQ_V13 (v13 impl) */

#ifdef CETRIS_TU_PQ_V14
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

#endif /* CETRIS_TU_PQ_V14 */
#endif
