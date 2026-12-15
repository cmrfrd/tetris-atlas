/*
 * verify_family.c: an independent check that every board of a closed family wins one whole bag.
 *
 * The claim: for every board B of FAMILY (one board per line, ten column words, bit r of word c
 * is row r of column c) the player wins the bag game from (B, all seven kinds left): at every
 * position (board, kinds left) and for every kind still left, the chosen hard drop is legal on
 * the 10-column board, does not lose (no filled cell at row 20 or above after the full rows are
 * cleared), and after the seventh piece the board is in FAMILY. Boards inside a bag may have
 * holes. The player sees the current piece and the kinds left, nothing else.
 *
 * This file shares no code with symbolic.c or lattice.c. Its pieces are built from the seven
 * tetromino cell sets by quarter turns; its drop, clear and loss code is written from the rules
 * of the canonical engine (crates/tetris-game: the piece falls straight down until it rests on
 * the highest filled cell of a column it covers, full rows are removed and the rows above move
 * down, the game is lost when a filled cell is at row 20 or above after that). `xcmp` compares
 * it with the canonical Rust engine (crates/tetris-game/examples/drop_sets.rs).
 *
 * The strategy stream (binary, little endian), written by `symbolic prune` with PRUNE_STREAM:
 *   'R' root[10 x u32] n[u64] move[n x u8]   a won root and its moves
 *   'L' root[10 x u32]                       the producer found no strategy (a failure here)
 *   'X' root[10 x u32]                       the producer's walk failed (a failure here)
 *   'Z' records[u64]                         end of stream: the number of records before it
 * A move byte is rank * 16 + column: `column` is the leftmost column of the piece, `rank` the
 * position of the orientation's cell mask (bit 4y+x for the cell x columns right of the left
 * edge and y rows above the bottom of the orientation) among the kind's distinct orientations
 * sorted by increasing mask. The moves are in the order of one walk that this program does by
 * itself: depth first from (root, all kinds), every position (board, kinds left) entered once
 * per root (a position reached again is skipped), at a position every kind left in the order
 * I J L O S T Z, each move followed at once by the walk of its successor. The stream decides
 * nothing else: a missing or extra move, an illegal or losing move, an end board outside the
 * family, a root outside the chunk, a duplicate or missing root, or a truncated stream fails.
 *
 * Modes:
 *   run FAMILY START COUNT [LOG] < STREAM   verify the roots of family lines START..START+COUNT-1
 *                                           (0-based); appends one CHUNK_OK / CHUNK_FAIL line to LOG
 *   summary FAMILY LOG...                   VERIFY_OK iff the CHUNK_OK lines tile every line once
 *   xgen SEED N > QUERIES                   N random (kind, board) queries for the engine check
 *   xcmp QUERIES < RUST_OUTPUT              compare this engine with drop_sets on QUERIES
 *   mutate MODE FAMILY < STREAM > STREAM2   negative controls: illegal | endout | dropmove |
 *                                           droproot | duproot | truncate
 *
 * Build: cc -O3 -std=c11 -o artifacts/w3/bin/verify_family proofs-bend/search-c/verify_family.c
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------ pieces from the rules */

enum { NK = 7, COLS = 10, LOSS_ROW = 20 };
static const char KIND_NAME[NK + 1] = "IJLOSTZ";
/* one orientation of each kind as (x, y) cells, y up */
static const int BASE[NK][4][2] = {
    {{0, 0}, {1, 0}, {2, 0}, {3, 0}}, /* I */
    {{0, 0}, {1, 0}, {2, 0}, {0, 1}}, /* J: three in a row, one above the left end */
    {{0, 0}, {1, 0}, {2, 0}, {2, 1}}, /* L: three in a row, one above the right end */
    {{0, 0}, {1, 0}, {0, 1}, {1, 1}}, /* O */
    {{0, 0}, {1, 0}, {1, 1}, {2, 1}}, /* S: bottom row left, top row right */
    {{0, 0}, {1, 0}, {2, 0}, {1, 1}}, /* T */
    {{1, 0}, {2, 0}, {0, 1}, {1, 1}}, /* Z: top row left, bottom row right */
};

typedef struct {
    uint16_t mask; /* bit 4y+x */
    int width, height;
    int bot[4];       /* lowest cell of piece column x, relative to the piece's bottom */
    uint32_t col[4];  /* cells of piece column x, bit y */
} Orient;

static Orient OR[NK][4];
static int NOR[NK];

static void build_pieces(void) {
    for (int k = 0; k < NK; k++) {
        int cx[4], cy[4];
        for (int i = 0; i < 4; i++) cx[i] = BASE[k][i][0], cy[i] = BASE[k][i][1];
        uint16_t masks[4];
        int n = 0;
        for (int turn = 0; turn < 4; turn++) {
            int minx = 99, miny = 99;
            for (int i = 0; i < 4; i++) minx = cx[i] < minx ? cx[i] : minx, miny = cy[i] < miny ? cy[i] : miny;
            uint16_t m = 0;
            for (int i = 0; i < 4; i++) m |= (uint16_t)(1u << (4 * (cy[i] - miny) + (cx[i] - minx)));
            int dup = 0;
            for (int j = 0; j < n; j++) dup |= masks[j] == m;
            if (!dup) masks[n++] = m;
            for (int i = 0; i < 4; i++) { /* a quarter turn: (x, y) -> (y, -x) */
                int x = cx[i];
                cx[i] = cy[i], cy[i] = -x;
            }
        }
        for (int i = 1; i < n; i++) /* sort by mask */
            for (int j = i; j > 0 && masks[j - 1] > masks[j]; j--) {
                uint16_t t = masks[j];
                masks[j] = masks[j - 1], masks[j - 1] = t;
            }
        NOR[k] = n;
        for (int r = 0; r < n; r++) {
            Orient *o = &OR[k][r];
            memset(o, 0, sizeof *o);
            o->mask = masks[r];
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++)
                    if (masks[r] >> (4 * y + x) & 1) {
                        o->col[x] |= 1u << y;
                        if (x + 1 > o->width) o->width = x + 1;
                        if (y + 1 > o->height) o->height = y + 1;
                    }
            for (int x = 0; x < o->width; x++) o->bot[x] = __builtin_ctz(o->col[x]);
        }
    }
}

/* ------------------------------------------------------------------ board and hard drop */

typedef struct { uint32_t c[COLS]; } Board;

static inline int col_height(uint32_t w) { return w ? 32 - __builtin_clz(w) : 0; }

static int board_height(const Board *b) {
    uint32_t a = 0;
    for (int i = 0; i < COLS; i++) a |= b->c[i];
    return col_height(a);
}

/* removes row r from a column word: the rows above move down by one */
static inline uint32_t remove_row(uint32_t w, int r) {
    uint32_t below = w & ((1u << r) - 1u);
    return below | ((w >> (r + 1)) << r);
}

/* Drops orientation `rank` of kind k with its left edge at `column`. Returns -1 if the move is not
 * a legal hard drop, 1 if it loses, 0 otherwise; *out is the board after clearing, *top the
 * highest row (exclusive) the piece reached before clearing. */
static int drop(const Board *in, int k, int rank, int column, Board *out, int *top) {
    if (k < 0 || k >= NK || rank < 0 || rank >= NOR[k]) return -1;
    const Orient *o = &OR[k][rank];
    if (column < 0 || column + o->width > COLS) return -1;
    /* the piece's bottom row comes to rest at y: every piece column x stays above the highest
     * filled cell of board column column+x */
    int y = 0;
    for (int x = 0; x < o->width; x++) {
        int need = col_height(in->c[column + x]) - o->bot[x];
        if (need > y) y = need;
    }
    if (y + o->height > 31) return -1; /* cannot happen from a board within 20 rows */
    Board b = *in;
    for (int x = 0; x < o->width; x++) {
        if (b.c[column + x] & (o->col[x] << y)) return -1; /* overlap: cannot happen */
        b.c[column + x] |= o->col[x] << y;
    }
    *top = y + o->height;
    uint32_t full = ~0u;
    for (int i = 0; i < COLS; i++) full &= b.c[i];
    for (int r = 31; r >= 0; r--) /* highest first, so lower row numbers stay valid */
        if (full >> r & 1)
            for (int i = 0; i < COLS; i++) b.c[i] = remove_row(b.c[i], r);
    *out = b;
    for (int i = 0; i < COLS; i++)
        if (b.c[i] >> LOSS_ROW) return 1;
    return 0;
}

static uint64_t board_hash(const Board *b, uint32_t extra) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ extra;
    for (int i = 0; i < COLS; i++) {
        h ^= b->c[i] + 0x632BE59BD9B4E019ull + (h << 6) + (h >> 2);
        h *= 0xFF51AFD7ED558CCDull;
    }
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 29;
    return h;
}

static void print_board(FILE *f, const Board *b) {
    for (int i = 0; i < COLS; i++) fprintf(f, i ? " %u" : "%u", b->c[i]);
}

static int parse_board(const char *s, Board *b) {
    char *e;
    for (int i = 0; i < COLS; i++) {
        unsigned long v = strtoul(s, &e, 10);
        if (e == s || v > 0xFFFFFFFFul) return 0;
        b->c[i] = (uint32_t)v;
        s = e;
    }
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    return *s == 0;
}

/* ------------------------------------------------------------------ the family */

static Board *FAM;
static uint32_t FAMN, *FTAB, FCAP;
static uint64_t FDIGEST; /* FNV-1a of the file bytes */

static int64_t fam_find(const Board *b) {
    uint64_t h = board_hash(b, 0) & (FCAP - 1);
    while (FTAB[h]) {
        if (!memcmp(&FAM[FTAB[h] - 1], b, sizeof *b)) return FTAB[h] - 1;
        h = (h + 1) & (FCAP - 1);
    }
    return -1;
}

static void die(const char *msg) {
    fprintf(stderr, "%s\n", msg);
    exit(2);
}

static void load_family(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) die("cannot read the family");
    uint32_t cap = 1u << 16;
    FAM = malloc((size_t)cap * sizeof *FAM);
    FDIGEST = 0xCBF29CE484222325ull;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        for (char *p = line; *p; p++) FDIGEST = (FDIGEST ^ (uint8_t)*p) * 0x100000001B3ull;
        if (FAMN == cap) FAM = realloc(FAM, (size_t)(cap *= 2) * sizeof *FAM);
        if (!FAM) die("out of memory");
        if (!parse_board(line, &FAM[FAMN])) {
            fprintf(stderr, "family line %u is not a board: %s", FAMN + 1, line);
            exit(2);
        }
        /* a family board is a board of the game: no filled row, nothing at row 20 or above */
        uint32_t full = ~0u;
        for (int i = 0; i < COLS; i++) full &= FAM[FAMN].c[i];
        if (full || board_height(&FAM[FAMN]) > LOSS_ROW) {
            fprintf(stderr, "family line %u is not a live board: %s", FAMN + 1, line);
            exit(2);
        }
        FAMN++;
    }
    fclose(f);
    FCAP = 1;
    while (FCAP < 2 * FAMN + 2) FCAP <<= 1;
    FTAB = calloc(FCAP, 4);
    if (!FTAB) die("out of memory");
    for (uint32_t i = 0; i < FAMN; i++) {
        uint64_t h = board_hash(&FAM[i], 0) & (FCAP - 1);
        while (FTAB[h]) {
            if (!memcmp(&FAM[FTAB[h] - 1], &FAM[i], sizeof(Board))) {
                fprintf(stderr, "family lines %u and %u are the same board\n", FTAB[h], i + 1);
                exit(2);
            }
            h = (h + 1) & (FCAP - 1);
        }
        FTAB[h] = i + 1;
    }
}

/* ------------------------------------------------------------------ positions seen in one root */

typedef struct {
    Board b;
    uint32_t S, gen;
} Seen;
static Seen *ST;
static uint64_t SCAP, SN;
static uint32_t SGEN;

static void seen_reset(void) {
    SGEN++, SN = 0;
    if (!ST) SCAP = 1u << 14, ST = calloc(SCAP, sizeof *ST), SGEN = 1;
}
/* 1 if (b, S) was seen in this root, else records it and returns 0 */
static int seen_add(const Board *b, uint32_t S) {
    if (2 * (SN + 1) > SCAP) {
        uint64_t nc = SCAP * 2;
        Seen *n = calloc(nc, sizeof *n);
        if (!n) die("out of memory");
        for (uint64_t i = 0; i < SCAP; i++)
            if (ST[i].gen == SGEN) {
                uint64_t h = board_hash(&ST[i].b, ST[i].S) & (nc - 1);
                while (n[h].gen == SGEN) h = (h + 1) & (nc - 1);
                n[h] = ST[i];
            }
        free(ST);
        ST = n, SCAP = nc;
    }
    uint64_t h = board_hash(b, S) & (SCAP - 1);
    while (ST[h].gen == SGEN) {
        if (ST[h].S == S && !memcmp(&ST[h].b, b, sizeof *b)) return 1;
        h = (h + 1) & (SCAP - 1);
    }
    ST[h].b = *b, ST[h].S = S, ST[h].gen = SGEN, SN++;
    return 0;
}

/* ------------------------------------------------------------------ the walk of one root */

typedef struct {
    const uint8_t *mv;
    uint64_t n, pos;
    uint64_t positions, edges;
    int maxh, maxtop;
    int path[8], depth, faildepth; /* kinds played so far, for a failure report */
    const char *fail;
    Board failb;
    uint32_t failS;
    int failk;
    /* mutate endout: the first terminal move that can be replaced by a legal non-losing move
     * ending outside the family */
    int want_endout;
    int64_t endout_pos;
    uint8_t endout_byte;
} Walk;

static int fail_at(Walk *w, const char *why, const Board *b, uint32_t S, int k) {
    w->fail = why, w->failb = *b, w->failS = S, w->failk = k, w->faildepth = w->depth;
    return 0;
}

static int walk(Walk *w, const Board *b, uint32_t S) {
    w->positions++;
    for (int k = 0; k < NK; k++) {
        if (!(S >> k & 1)) continue;
        w->path[w->depth] = k;
        if (w->pos >= w->n) return fail_at(w, "missing move", b, S, k);
        uint8_t m = w->mv[w->pos++];
        w->edges++;
        Board nb;
        int top;
        int r = drop(b, k, m >> 4, m & 15, &nb, &top);
        if (r < 0) return fail_at(w, "illegal move", b, S, k);
        if (r > 0) return fail_at(w, "losing move", b, S, k);
        int h = board_height(&nb);
        if (h > w->maxh) w->maxh = h;
        if (top > w->maxtop) w->maxtop = top;
        uint32_t S2 = S & ~(1u << k);
        if (!S2) {
            if (w->want_endout && w->endout_pos < 0)
                for (int rr = 0; rr < NOR[k] && w->endout_pos < 0; rr++)
                    for (int c = 0; c < COLS && w->endout_pos < 0; c++) {
                        Board ab;
                        int at;
                        if (drop(b, k, rr, c, &ab, &at) == 0 && fam_find(&ab) < 0)
                            w->endout_pos = (int64_t)w->pos - 1, w->endout_byte = (uint8_t)(rr * 16 + c);
                    }
            if (fam_find(&nb) < 0) return fail_at(w, "end board outside the family", b, S, k);
            continue;
        }
        if (seen_add(&nb, S2)) continue;
        w->depth++;
        int ok = walk(w, &nb, S2);
        w->depth--;
        if (!ok) return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------ stream reading */

static FILE *IN;
static int rd(void *p, size_t n) { return fread(p, 1, n, IN) == n; }
static int rd_u64(uint64_t *v) {
    uint8_t b[8];
    if (!rd(b, 8)) return 0;
    *v = 0;
    for (int i = 7; i >= 0; i--) *v = *v << 8 | b[i];
    return 1;
}
static int rd_board(Board *bd) {
    uint8_t b[40];
    if (!rd(b, 40)) return 0;
    for (int i = 0; i < COLS; i++)
        bd->c[i] = (uint32_t)b[4 * i] | (uint32_t)b[4 * i + 1] << 8 | (uint32_t)b[4 * i + 2] << 16 | (uint32_t)b[4 * i + 3] << 24;
    return 1;
}
static void wr_u64(FILE *f, uint64_t v) {
    for (int i = 0; i < 8; i++) fputc((int)(v >> (8 * i) & 255), f);
}
static void wr_board(FILE *f, const Board *b) {
    for (int i = 0; i < COLS; i++)
        for (int j = 0; j < 4; j++) fputc((int)(b->c[i] >> (8 * j) & 255), f);
}

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static double cpu_s(void) { return (double)clock() / CLOCKS_PER_SEC; }

/* ------------------------------------------------------------------ run */

static FILE *LOGF;
static uint64_t START, COUNT;

static int chunk_fail(const char *why, const Board *root, int64_t line) {
    printf("VERIFY_FAIL chunk_start=%llu reason=\"%s\"", (unsigned long long)START, why);
    if (root) printf(" root_line=%lld root=\"", (long long)(line + 1)), print_board(stdout, root), printf("\"");
    printf("\n");
    if (LOGF) {
        fprintf(LOGF, "CHUNK_FAIL start=%llu count=%llu reason=\"%s\"", (unsigned long long)START, (unsigned long long)COUNT, why);
        if (root) fprintf(LOGF, " root_line=%lld root=\"", (long long)(line + 1)), print_board(LOGF, root), fprintf(LOGF, "\"");
        fprintf(LOGF, "\n");
        fclose(LOGF);
    }
    return 1;
}

static int mode_run(int argc, char **argv) {
    if (argc < 5) die("usage: run FAMILY START COUNT [LOG] < STREAM");
    double t0 = now_s();
    load_family(argv[2]);
    START = strtoull(argv[3], NULL, 10), COUNT = strtoull(argv[4], NULL, 10);
    if (START > FAMN) START = FAMN;
    if (COUNT > FAMN - START) COUNT = FAMN - START;
    if (argc > 5 && !(LOGF = fopen(argv[5], "a"))) die("cannot open the log");
    uint8_t *seen = calloc(COUNT + 1, 1), *buf = NULL;
    uint64_t bcap = 0, roots = 0, records = 0, positions = 0, edges = 0;
    int maxh = 0, maxtop = 0;
    IN = stdin;
    static char iobuf[1 << 22];
    setvbuf(IN, iobuf, _IOFBF, sizeof iobuf);
    double tl = now_s() - t0;
    for (;;) {
        int tag = fgetc(IN);
        if (tag == EOF) return chunk_fail("stream ends without its end record", NULL, 0);
        if (tag == 'Z') {
            uint64_t n;
            if (!rd_u64(&n) || n != records) return chunk_fail("bad end record", NULL, 0);
            if (fgetc(IN) != EOF) return chunk_fail("data after the end record", NULL, 0);
            break;
        }
        Board root;
        if (!rd_board(&root)) return chunk_fail("truncated record", NULL, 0);
        records++;
        int64_t line = fam_find(&root);
        if (line < 0) return chunk_fail("root not in the family", &root, -1);
        if ((uint64_t)line < START || (uint64_t)line >= START + COUNT) return chunk_fail("root outside this chunk", &root, line);
        if (seen[line - START]) return chunk_fail("root given twice", &root, line);
        seen[line - START] = 1;
        if (tag == 'L') return chunk_fail("the producer found no strategy for this root", &root, line);
        if (tag == 'X') return chunk_fail("the producer's walk failed for this root", &root, line);
        if (tag != 'R') return chunk_fail("bad record tag", &root, line);
        uint64_t n;
        if (!rd_u64(&n) || n > (1ull << 32)) return chunk_fail("bad move count", &root, line);
        if (n > bcap) buf = realloc(buf, bcap = n);
        if (n && (!buf || !rd(buf, n))) return chunk_fail("truncated moves", &root, line);
        Walk w = {0};
        w.mv = buf, w.n = n, w.endout_pos = -1;
        seen_reset();
        seen_add(&root, 127);
        if (!walk(&w, &root, 127)) {
            printf("VERIFY_FAIL root_line=%lld root=\"", (long long)(line + 1));
            print_board(stdout, &root);
            printf("\" reason=\"%s\" order=", w.fail);
            for (int d = 0; d <= w.faildepth; d++) putchar(KIND_NAME[w.path[d]]);
            printf(" kinds_left=");
            for (int k = 0; k < NK; k++)
                if (w.failS >> k & 1) putchar(KIND_NAME[k]);
            printf(" kind=%c at=\"", KIND_NAME[w.failk]);
            print_board(stdout, &w.failb);
            printf("\"\n");
            return chunk_fail(w.fail, &root, line);
        }
        if (w.pos != w.n) return chunk_fail("extra moves after the walk", &root, line);
        roots++, positions += w.positions, edges += w.edges;
        if (w.maxh > maxh) maxh = w.maxh;
        if (w.maxtop > maxtop) maxtop = w.maxtop;
    }
    for (uint64_t i = 0; i < COUNT; i++)
        if (!seen[i]) return chunk_fail("root missing from the stream", &FAM[START + i], (int64_t)(START + i));
    if (roots != COUNT) return chunk_fail("root count", NULL, 0);
    char out[512];
    snprintf(out, sizeof out,
             "CHUNK_OK start=%llu count=%llu roots=%llu positions=%llu edges=%llu maxh=%d maxtop=%d family_lines=%u "
             "family_digest=%016llx load_secs=%.1f secs=%.1f cpu=%.1f",
             (unsigned long long)START, (unsigned long long)COUNT, (unsigned long long)roots,
             (unsigned long long)positions, (unsigned long long)edges, maxh, maxtop, FAMN, (unsigned long long)FDIGEST,
             tl, now_s() - t0, cpu_s());
    printf("%s\n", out);
    if (LOGF) fprintf(LOGF, "%s\n", out), fclose(LOGF);
    if (START == 0 && COUNT == FAMN) printf("VERIFY_OK roots=%llu (every family board verified exactly once)\n", (unsigned long long)roots);
    return 0;
}

/* ------------------------------------------------------------------ summary */

typedef struct {
    uint64_t start, count, roots, positions, edges;
    int maxh, maxtop;
    double secs, cpu;
} Chunk;

static int cmp_chunk(const void *a, const void *b) {
    const Chunk *x = a, *y = b;
    return x->start < y->start ? -1 : x->start > y->start;
}

static int mode_summary(int argc, char **argv) {
    if (argc < 4) die("usage: summary FAMILY LOG...");
    load_family(argv[2]);
    Chunk *ch = NULL;
    size_t n = 0, cap = 0;
    for (int a = 3; a < argc; a++) {
        FILE *f = fopen(argv[a], "r");
        if (!f) die("cannot read a log");
        char line[1024];
        while (fgets(line, sizeof line, f)) {
            if (strncmp(line, "CHUNK_OK ", 9)) continue;
            Chunk c = {0};
            unsigned fl;
            unsigned long long d, s, cn, r, p, e;
            if (sscanf(line,
                       "CHUNK_OK start=%llu count=%llu roots=%llu positions=%llu edges=%llu maxh=%d maxtop=%d "
                       "family_lines=%u family_digest=%llx",
                       &s, &cn, &r, &p, &e, &c.maxh, &c.maxtop, &fl, &d) != 9)
                die("bad CHUNK_OK line");
            c.start = s, c.count = cn, c.roots = r, c.positions = p, c.edges = e;
            char *x = strstr(line, " secs="), *y = strstr(line, " cpu=");
            if (x) c.secs = atof(x + 6);
            if (y) c.cpu = atof(y + 5);
            if (fl != FAMN || d != FDIGEST) die("a chunk was verified against another family");
            if (c.roots != c.count) die("a chunk did not verify all its roots");
            if (n == cap) ch = realloc(ch, (cap = cap ? 2 * cap : 64) * sizeof *ch);
            ch[n++] = c;
        }
        fclose(f);
    }
    qsort(ch, n, sizeof *ch, cmp_chunk);
    uint64_t next = 0, roots = 0, positions = 0, edges = 0;
    int maxh = 0, maxtop = 0;
    double secs = 0, cpu = 0;
    for (size_t i = 0; i < n; i++) {
        if (ch[i].start != next) {
            printf("VERIFY_INCOMPLETE chunks=%zu covered_from_0=%llu gap_or_overlap_at=%llu\n", n, (unsigned long long)next,
                   (unsigned long long)ch[i].start);
            return 1;
        }
        next += ch[i].count, roots += ch[i].roots, positions += ch[i].positions, edges += ch[i].edges;
        maxh = ch[i].maxh > maxh ? ch[i].maxh : maxh, maxtop = ch[i].maxtop > maxtop ? ch[i].maxtop : maxtop;
        secs += ch[i].secs, cpu += ch[i].cpu;
    }
    printf("SUMMARY chunks=%zu roots=%llu positions=%llu edges=%llu maxh=%d maxtop=%d verifier_secs=%.0f verifier_cpu=%.0f "
           "family_lines=%u\n",
           n, (unsigned long long)roots, (unsigned long long)positions, (unsigned long long)edges, maxh, maxtop, secs, cpu,
           FAMN);
    if (next != FAMN) {
        printf("VERIFY_INCOMPLETE covered=%llu of %u\n", (unsigned long long)next, FAMN);
        return 1;
    }
    printf("VERIFY_OK roots=%llu (every family board verified exactly once)\n", (unsigned long long)roots);
    return 0;
}

/* ------------------------------------------------------------------ engine cross-check */

static uint64_t RS;
static uint64_t rnd(void) {
    RS ^= RS << 13, RS ^= RS >> 7, RS ^= RS << 17;
    return RS;
}
static int rndn(int n) { return (int)(rnd() % (uint64_t)n); }

static int mode_xgen(int argc, char **argv) {
    if (argc < 4) die("usage: xgen SEED N");
    RS = strtoull(argv[2], NULL, 10) * 0x9E3779B97F4A7C15ull + 1;
    long n = atol(argv[3]);
    for (long q = 0; q < n; q++) {
        Board b = {{0}};
        int type = rndn(6);
        if (type == 0) { /* hole-free, any heights up to 20 */
            for (int i = 0; i < COLS; i++) {
                int h = rndn(21);
                b.c[i] = h ? (uint32_t)((1ull << h) - 1) : 0;
            }
        } else if (type == 1) { /* random cells (holes) up to a random height */
            int h = 1 + rndn(20), p = 20 + rndn(70);
            for (int r = 0; r < h; r++)
                for (int i = 0; i < COLS; i++)
                    if (rndn(100) < p) b.c[i] |= 1u << r;
        } else if (type == 2) { /* tall: the top rows near row 20, with holes */
            for (int i = 0; i < COLS; i++) {
                int h = 14 + rndn(7);
                for (int r = 0; r < h; r++)
                    if (r == h - 1 || rndn(100) < 75) b.c[i] |= 1u << r;
            }
        } else if (type == 3) { /* rows full but one cell: line clears, wells, up to row 20 */
            int h = 1 + rndn(20), g = rndn(COLS);
            for (int r = 0; r < h; r++) {
                if (rndn(100) < 30) g = rndn(COLS);
                for (int i = 0; i < COLS; i++)
                    if (i != g) b.c[i] |= 1u << r;
            }
            for (int i = 0; i < COLS; i++) /* some cells on top */
                if (rndn(100) < 30) {
                    int hh = col_height(b.c[i]), e = rndn(3);
                    for (int r = hh; r < hh + e && r < LOSS_ROW; r++) b.c[i] |= 1u << r;
                }
        } else if (type == 4) { /* low hole-free boards, as in the family */
            for (int i = 0; i < COLS; i++) {
                int h = rndn(7);
                b.c[i] = h ? (uint32_t)((1u << h) - 1) : 0;
            }
        } else { /* a single hole column or overhangs high up */
            for (int i = 0; i < COLS; i++) {
                int h = rndn(21);
                b.c[i] = h ? (uint32_t)((1ull << h) - 1) : 0;
                if (h > 1 && rndn(100) < 40) b.c[i] &= ~(1u << rndn(h - 1));
            }
        }
        for (int r = 0; r < 32; r++) { /* no full row: empty one cell of each */
            uint32_t full = ~0u;
            for (int i = 0; i < COLS; i++) full &= b.c[i];
            if (full >> r & 1) b.c[rndn(COLS)] &= ~(1u << r);
        }
        for (int i = 0; i < COLS; i++) b.c[i] &= (1u << LOSS_ROW) - 1;
        printf("%c ", "OISZTLJ"[rndn(7)]);
        print_board(stdout, &b);
        putchar('\n');
    }
    return 0;
}

static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

static int mode_xcmp(int argc, char **argv) {
    if (argc < 3) die("usage: xcmp QUERIES < RUST_OUTPUT");
    FILE *qf = fopen(argv[2], "r");
    if (!qf) die("cannot read the queries");
    static char q[512], rline[1 << 16], mine[1 << 16];
    char tok[64][96];
    char *ptr[64];
    uint64_t pairs = 0, tokens = 0, lost = 0, bad = 0, holey = 0, tall = 0, clears = 0;
    while (fgets(q, sizeof q, qf)) {
        if (!fgets(rline, sizeof rline, stdin)) die("the reference output is shorter than the queries");
        rline[strcspn(rline, "\n")] = 0;
        const char *kp = strchr(KIND_NAME, q[0]);
        Board b;
        if (!kp || q[1] != ' ' || !parse_board(q + 2, &b)) die("bad query");
        int k = (int)(kp - KIND_NAME), nt = 0;
        int hb = board_height(&b), hs = 0;
        for (int i = 0; i < COLS; i++) hs |= __builtin_popcount(b.c[i]) != col_height(b.c[i]);
        holey += hs, tall += hb >= 16;
        for (int r = 0; r < NOR[k]; r++)
            for (int c = 0; c + OR[k][r].width <= COLS; c++) {
                Board nb;
                int top, res = drop(&b, k, r, c, &nb, &top);
                if (res < 0) die("an in-range drop was refused");
                int n = snprintf(tok[nt], sizeof tok[nt], "%c", res ? 'L' : 'P');
                for (int i = 0; i < COLS; i++) n += snprintf(tok[nt] + n, sizeof tok[nt] - n, i ? ",%x" : "%x", nb.c[i]);
                int cells = 0;
                for (int i = 0; i < COLS; i++) cells += __builtin_popcount(nb.c[i]) - __builtin_popcount(b.c[i]);
                clears += cells != 4;
                ptr[nt] = tok[nt], nt++;
            }
        qsort(ptr, nt, sizeof *ptr, cmp_str);
        size_t n = 0;
        int distinct = 0;
        for (int i = 0; i < nt; i++) {
            if (i && !strcmp(ptr[i], ptr[i - 1])) continue;
            n += (size_t)snprintf(mine + n, sizeof mine - n, distinct ? " %s" : "%s", ptr[i]);
            lost += ptr[i][0] == 'L', distinct++;
        }
        tokens += distinct, pairs++;
        if (strcmp(mine, rline)) {
            if (bad < 5) printf("XCHECK_DIFF query=\"%.*s\"\n  this:  %s\n  rust:  %s\n", (int)strcspn(q, "\n"), q, mine, rline);
            bad++;
        }
    }
    if (fgets(rline, sizeof rline, stdin)) die("the reference output is longer than the queries");
    printf("%s pairs=%llu results=%llu losing=%llu drops_with_clears=%llu boards_with_holes=%llu boards_16_rows_or_more=%llu "
           "mismatches=%llu\n",
           bad ? "XCHECK_FAIL" : "XCHECK_OK", (unsigned long long)pairs, (unsigned long long)tokens, (unsigned long long)lost,
           (unsigned long long)clears, (unsigned long long)holey, (unsigned long long)tall, (unsigned long long)bad);
    return bad ? 1 : 0;
}

/* ------------------------------------------------------------------ negative controls */

typedef struct {
    int tag;
    Board root;
    uint64_t n;
    uint8_t *mv;
} Rec;

static int mode_mutate(int argc, char **argv) {
    if (argc < 4) die("usage: mutate illegal|endout|dropmove|droproot|duproot|truncate FAMILY < STREAM > STREAM2");
    const char *m = argv[2];
    load_family(argv[3]);
    IN = stdin;
    Rec *rs = NULL;
    size_t n = 0, cap = 0;
    for (;;) {
        int tag = fgetc(IN);
        if (tag == EOF) die("no end record");
        if (tag == 'Z') break;
        if (n == cap) rs = realloc(rs, (cap = cap ? 2 * cap : 64) * sizeof *rs);
        Rec *r = &rs[n++];
        memset(r, 0, sizeof *r);
        r->tag = tag;
        if (!rd_board(&r->root)) die("truncated");
        if (tag == 'R') {
            if (!rd_u64(&r->n)) die("truncated");
            r->mv = malloc(r->n + 1);
            if (r->n && !rd(r->mv, r->n)) die("truncated");
        }
    }
    size_t target = 0;
    while (target < n && rs[target].tag != 'R') target++;
    if (target == n) die("no won root to mutate");
    Rec *t = &rs[target];
    int skip = -1, dup = -1, trunc = 0;
    if (!strcmp(m, "illegal")) {
        t->mv[0] = 10; /* column 10: no kind fits there */
    } else if (!strcmp(m, "endout")) {
        int done = 0;
        for (size_t i = target; i < n && !done; i++) {
            if (rs[i].tag != 'R') continue;
            Walk w = {0};
            w.mv = rs[i].mv, w.n = rs[i].n, w.endout_pos = -1, w.want_endout = 1;
            seen_reset();
            seen_add(&rs[i].root, 127);
            walk(&w, &rs[i].root, 127);
            if (w.endout_pos >= 0) {
                fprintf(stderr, "endout: root %zu move %lld 0x%02x -> 0x%02x\n", i, (long long)w.endout_pos,
                        rs[i].mv[w.endout_pos], w.endout_byte);
                rs[i].mv[w.endout_pos] = w.endout_byte, done = 1;
            }
        }
        if (!done) die("endout: no terminal move can be replaced");
    } else if (!strcmp(m, "dropmove")) {
        t->n--; /* the last position of the walk loses its move */
    } else if (!strcmp(m, "droproot")) {
        skip = (int)target;
    } else if (!strcmp(m, "duproot")) {
        dup = (int)target;
    } else if (!strcmp(m, "truncate")) {
        trunc = 1;
    } else die("unknown mutation");
    uint64_t written = 0;
    for (size_t i = 0; i < n; i++) {
        for (int c = 0; c < 1 + (dup == (int)i); c++) {
            if ((int)i == skip) continue;
            fputc(rs[i].tag, stdout);
            wr_board(stdout, &rs[i].root);
            if (rs[i].tag == 'R') wr_u64(stdout, rs[i].n), fwrite(rs[i].mv, 1, rs[i].n, stdout);
            written++;
        }
    }
    if (!trunc) fputc('Z', stdout), wr_u64(stdout, written);
    return 0;
}

int main(int argc, char **argv) {
    build_pieces();
    if (argc < 2) die("usage: verify_family run|summary|xgen|xcmp|mutate ...");
    if (!strcmp(argv[1], "run")) return mode_run(argc, argv);
    if (!strcmp(argv[1], "summary")) return mode_summary(argc, argv);
    if (!strcmp(argv[1], "xgen")) return mode_xgen(argc, argv);
    if (!strcmp(argv[1], "xcmp")) return mode_xcmp(argc, argv);
    if (!strcmp(argv[1], "mutate")) return mode_mutate(argc, argv);
    if (!strcmp(argv[1], "pieces")) {
        for (int k = 0; k < NK; k++) {
            printf("%c:", KIND_NAME[k]);
            for (int r = 0; r < NOR[k]; r++) printf(" %04x(w%d,h%d)", OR[k][r].mask, OR[k][r].width, OR[k][r].height);
            printf("\n");
        }
        return 0;
    }
    die("unknown mode");
    return 2;
}
