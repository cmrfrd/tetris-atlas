/*
 * model_trace.c: print every move of PRUNE_STREAM strategy records as text, for the
 * checker-throughput benchmarks of the cheap board model (scripts/model-bench/).
 *
 * The walk is the one of verify_family.c (its pieces, drop, clear and loss code are copied
 * from there unchanged): depth first from (root, all kinds), every position (board, kinds left)
 * entered once per root, kinds left in the order I J L O S T Z, each move followed at once by
 * the walk of its successor. It decides nothing; a record it cannot walk stops the program.
 *
 * Output, one line per record start and one per move (boards are ten decimal column words,
 * bit r of word c is row r of column c):
 *   R b0 .. b9
 *   M kind rank column S  b0 .. b9  c0 .. c9  lines flag
 * kind is 0..6 for I J L O S T Z, S the kinds left before the move (bit k), c the board after
 * the drop and its clears, flag N (a new position, its walk follows), H (a position already
 * walked in this root) or T (the last piece of the bag).
 *
 * Usage: model_trace MAXRECORDS < STREAM > TRACE
 * Build: cc -O3 -std=c11 -o artifacts/w1/model/model_trace proofs-bend/search-c/model_trace.c
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { NK = 7, COLS = 10, LOSS_ROW = 20 };
static const int BASE[NK][4][2] = {
    {{0, 0}, {1, 0}, {2, 0}, {3, 0}}, /* I */
    {{0, 0}, {1, 0}, {2, 0}, {0, 1}}, /* J */
    {{0, 0}, {1, 0}, {2, 0}, {2, 1}}, /* L */
    {{0, 0}, {1, 0}, {0, 1}, {1, 1}}, /* O */
    {{0, 0}, {1, 0}, {1, 1}, {2, 1}}, /* S */
    {{0, 0}, {1, 0}, {2, 0}, {1, 1}}, /* T */
    {{1, 0}, {2, 0}, {0, 1}, {1, 1}}, /* Z */
};

typedef struct {
    uint16_t mask;
    int width, height;
    int bot[4];
    uint32_t col[4];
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
            for (int i = 0; i < 4; i++) {
                int x = cx[i];
                cx[i] = cy[i], cy[i] = -x;
            }
        }
        for (int i = 1; i < n; i++)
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

typedef struct { uint32_t c[COLS]; } Board;

static inline int col_height(uint32_t w) { return w ? 32 - __builtin_clz(w) : 0; }

static inline uint32_t remove_row(uint32_t w, int r) {
    uint32_t below = w & ((1u << r) - 1u);
    return below | ((w >> (r + 1)) << r);
}

static int drop(const Board *in, int k, int rank, int column, Board *out, int *lines) {
    if (k < 0 || k >= NK || rank < 0 || rank >= NOR[k]) return -1;
    const Orient *o = &OR[k][rank];
    if (column < 0 || column + o->width > COLS) return -1;
    int y = 0;
    for (int x = 0; x < o->width; x++) {
        int need = col_height(in->c[column + x]) - o->bot[x];
        if (need > y) y = need;
    }
    if (y + o->height > 31) return -1;
    Board b = *in;
    for (int x = 0; x < o->width; x++) {
        if (b.c[column + x] & (o->col[x] << y)) return -1;
        b.c[column + x] |= o->col[x] << y;
    }
    uint32_t full = ~0u;
    for (int i = 0; i < COLS; i++) full &= b.c[i];
    *lines = __builtin_popcount(full);
    for (int r = 31; r >= 0; r--)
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

static void die(const char *msg) {
    fprintf(stderr, "%s\n", msg);
    exit(2);
}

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

static const uint8_t *MV;
static uint64_t MN, MPOS;

static void print_board(const Board *b) {
    for (int i = 0; i < COLS; i++) printf(" %u", b->c[i]);
}

static void walk(const Board *b, uint32_t S) {
    for (int k = 0; k < NK; k++) {
        if (!(S >> k & 1)) continue;
        if (MPOS >= MN) die("missing move");
        uint8_t m = MV[MPOS++];
        Board nb;
        int lines;
        int r = drop(b, k, m >> 4, m & 15, &nb, &lines);
        if (r != 0) die("illegal or losing move");
        uint32_t S2 = S & ~(1u << k);
        char flag = !S2 ? 'T' : seen_add(&nb, S2) ? 'H' : 'N';
        printf("M %d %d %d %u ", k, m >> 4, m & 15, S);
        print_board(b);
        print_board(&nb);
        printf(" %d %c\n", lines, flag);
        if (flag == 'N') walk(&nb, S2);
    }
}

static int rd(void *p, size_t n) { return fread(p, 1, n, stdin) == n; }

int main(int argc, char **argv) {
    if (argc < 2) die("usage: model_trace MAXRECORDS < STREAM");
    uint64_t maxrec = strtoull(argv[1], NULL, 10), recs = 0;
    build_pieces();
    uint8_t *buf = NULL;
    uint64_t bcap = 0;
    while (recs < maxrec) {
        int tag = fgetc(stdin);
        if (tag == EOF || tag == 'Z') break;
        if (tag != 'R') die("unexpected record tag");
        uint8_t raw[40], len[8];
        if (!rd(raw, 40) || !rd(len, 8)) die("truncated record");
        Board root;
        for (int i = 0; i < COLS; i++)
            root.c[i] = (uint32_t)raw[4 * i] | (uint32_t)raw[4 * i + 1] << 8 | (uint32_t)raw[4 * i + 2] << 16 |
                        (uint32_t)raw[4 * i + 3] << 24;
        uint64_t n = 0;
        for (int i = 7; i >= 0; i--) n = n << 8 | len[i];
        if (n > bcap) buf = realloc(buf, bcap = n);
        if (n && !rd(buf, n)) die("truncated moves");
        MV = buf, MN = n, MPOS = 0;
        seen_reset();
        seen_add(&root, 127);
        printf("R");
        print_board(&root);
        printf("\n");
        walk(&root, 127);
        if (MPOS != MN) die("extra moves after the walk");
        recs++;
    }
    return 0;
}
