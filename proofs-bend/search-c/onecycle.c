/*
 * onecycle.c: single-board handoffs and the search for a cycle of them.
 *
 * A single-board handoff b -> e: from b with a full bag the player (seeing the current piece and
 * the kinds left, nothing else) has a strategy under which every one of the 5,040 orders ends on
 * e or its mirror image. G1(b) is the exact set of all such e (a board and its mirror counted as
 * one). A cycle b0 -> b1 -> .. -> b0 is a closed family of single boards. The real game: 20 rows,
 * 10 columns, any holes, no cap of any kind.
 *
 * Build (from the repository root):
 *   cc -O3 -march=native -std=c11 -pthread proofs-bend/search-c/onecycle.c -o artifacts/worker-2/onecycle/bin/onecycle
 *
 * The engine (drop), the necessary condition `reach`, the board sets and the independent checker
 * (cdrop, creach1, cforce, check_ends) are copied unchanged from width.c (checked there against
 * the Rust engine with `width xcmp`).
 *
 * Forward: G1(b) = F(b, all seven kinds), where F(B, S) is the set of end boards e such that
 * (B, kinds S left) is forced onto {e}:
 *   F(B, {}) = {B},  F(B, S) = intersection over p in S of the union over legal moves m of p of
 *   F(drop(B, m), S - p).
 * At each node the first kind of S is a plain union (the last two pieces: both orders
 * intersected); the boards found form the candidate list of the node, and the other kinds are
 * refined inside it: each child state gets the candidates that pass reach from it, and a memo on
 * (board, kinds left) keeps the candidates asked and the answer (an answer for a list stays exact
 * for any smaller list). Children with two or one kinds left are expanded in full and looked up
 * in the list when that is cheaper. Unions at nodes with at least FK kinds (-k, default 4) go
 * through a sound root filter N(e), cached per board:
 *   N1: for every kind X of the root bag some order ends with X, so e (or its mirror) must be the
 *       drop of an X move from a board P with reach(root, k - 1, P). P runs over the inverse
 *       moves of X (insert 0-4 full rows among the piece rows, remove the piece, confirm by the
 *       forward drop; the method of funnelback.c on the move table of this file).
 *   N2 (-f 2, the root union only): for every pair {X, Y} of root kinds a board Q with
 *       reach(root, k - 2, Q) from which X then Y and Y then X both end on e or its mirror.
 * F(root) lies inside the filter, so the root result is exactly G1. A cut (time limit) is reported
 * as CUT, never as an empty set. Each board of a non-empty G1 is confirmed by the independent
 * checker (check_ends, the board and its mirror). -m MASK runs the same on a sub-bag (the kinds of
 * MASK, bit k = kind k of O I S Z T L J): a cross-check against `width g1 -k MASK`.
 * Cost: about 20 minutes a board on four threads for the full bag (the union over the first
 * kind of every node is a full enumeration of one order, about 1.7e9 drop sequences, and the
 * refinements of the 44,000 nodes with three kinds left dominate).
 *
 * Backward: Pred({t, mirror t}) = every board b that can force a bag onto t or its mirror
 * (funnelback.c `pred`, rewritten on the move table and inverse moves of this file): W(0) =
 * {t, mirror t}; W(mask) = boards B with no full row, below row 20, such that for every kind p of
 * mask some legal move of p from B lands in W(mask - p); masks by increasing size, candidates
 * from the inverse moves of the kind with the smallest W(mask - p); an empty W(mask) empties every
 * larger mask. About 3 s a target on one thread.
 *
 * Modes:
 *   onecycle g1 -b "c0 .. c9" [-t T] [-x SEC] [-f 1|2] [-k FK] [-m MASK] [-o FILE] [-v V]
 *       G1 of one board, with timing and filter counts (-o: the end boards, one per line).
 *   onecycle batch -i LIST -o OUT [-t T] [-s SEC] [-x SEC1] [-f 1|2] [-q 0|1]
 *       G1 of every board of LIST not yet in OUT (resume); one line per board:
 *       "board | g1 N | SEC s | e1; e2; .. | check ..." or "board | cut | SEC s". -s is the wall
 *       limit of the call, -x the limit of one board. -q 1: every end board found is queued too.
 *   onecycle back -i LIST -o OUT [-t T] [-s SEC] [-x SEC1] [-C CAP] [-q 0|1] [-c CMAX] [-W WMAX]
 *       Pred of every board of LIST not yet in OUT (resume), one thread per target; one line per
 *       target: "t | pred N | SEC s | p1; p2; .." (canonical) or "t | pcut | ..." (time, or a
 *       W(mask) above CAP boards). -q 1: predecessors are queued too (breadth first), only those
 *       whose edge clears at most CMAX rows and that have at most WMAX cells (search knobs).
 *   onecycle graph -i OUT[,OUT..] [-o FAMILY] [-c CMAX] [-W WMAX]
 *       the graph b -> e of all edges in the files (forward and backward lines), restricted to
 *       edges clearing at most CMAX rows: forward rates (YES/NO/CUT, mean |G1| over YES boards,
 *       share of their end boards with an exact non-empty G1), backward rates (mean |Pred| over
 *       targets with one, share of their predecessors with an exact non-empty Pred), cell
 *       changes, strongly connected parts up to mirror image and one cycle of each (written to
 *       FAMILY in cycle order, in the bandclose verify format "board | ok 1 | end").
 *   onecycle pairs -i PAIRS -g G1FILE[,..]
 *       sibling convergence from batch lines: each line "e1; e2"; both G1 known exactly and a
 *       common end board.
 *   onecycle prof -b ROOT -q AB -t I [-k FK] [-f L]
 *       one serial F below the root (after the first move of kind A, the I-th of kind B): timing.
 *
 * Board text: ten column words, bit r of word c is the cell in row r (0 = floor) of column c.
 */
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { NK = 7, COLS = 10, LOSS_ROW = 20, FULLMASK = 127 };
static const char KNAME[NK + 1] = "OISZTLJ"; /* Game.Piece order; bag bit of kind k is 1 << k */

typedef struct {
    uint32_t c[COLS];
} Board;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "out of memory (%zu bytes)\n", n);
        exit(2);
    }
    return p;
}
static void *xrealloc(void *p, size_t n) {
    p = realloc(p, n ? n : 1);
    if (!p) {
        fprintf(stderr, "out of memory (%zu bytes)\n", n);
        exit(2);
    }
    return p;
}

/* ================================================================ engine (Game.bend) */

/* Game.bend col_* constants: nibble in bits 28..31 (bit 28 = window row 0), low two bits the
 * window row of the lowest cell. */
#define C1000 2147483651u
#define C1100 3221225474u
#define C0100 1073741826u
#define C1111 4026531840u
#define C0110 1610612737u
#define C1110 3758096385u
#define C0010 536870913u

typedef struct {
    uint32_t w[4];
    int width;
} GShape;

/* Game.shape(piece, rotation) for O I S Z T L J and R0 R90 R180 R270 */
static const GShape GSHAPE[NK][4] = {
    /* O */ {{{C1100, C1100, 0, 0}, 2}, {{C1100, C1100, 0, 0}, 2}, {{C1100, C1100, 0, 0}, 2}, {{C1100, C1100, 0, 0}, 2}},
    /* I */ {{{C1000, C1000, C1000, C1000}, 4}, {{C1111, 0, 0, 0}, 1}, {{C1000, C1000, C1000, C1000}, 4}, {{C1111, 0, 0, 0}, 1}},
    /* S */ {{{C0100, C1100, C1000, 0}, 3}, {{C1100, C0110, 0, 0}, 2}, {{C0100, C1100, C1000, 0}, 3}, {{C1100, C0110, 0, 0}, 2}},
    /* Z */ {{{C1000, C1100, C0100, 0}, 3}, {{C0110, C1100, 0, 0}, 2}, {{C1000, C1100, C0100, 0}, 3}, {{C0110, C1100, 0, 0}, 2}},
    /* T */ {{{C1000, C1100, C1000, 0}, 3}, {{C0100, C1110, 0, 0}, 2}, {{C0100, C1100, C0100, 0}, 3}, {{C1110, C0100, 0, 0}, 2}},
    /* L */ {{{C0100, C0100, C1100, 0}, 3}, {{C1110, C0010, 0, 0}, 2}, {{C1100, C1000, C1000, 0}, 3}, {{C1000, C1110, 0, 0}, 2}},
    /* J */ {{{C1100, C0100, C0100, 0}, 3}, {{C0010, C1110, 0, 0}, 2}, {{C1000, C1000, C1100, 0}, 3}, {{C1110, C1000, 0, 0}, 2}},
};

typedef struct {
    uint8_t kind, rot, col, width;
    uint8_t low[4];   /* row of the lowest piece cell of piece column x, above the piece bottom */
    uint32_t cells[4]; /* piece column x, bit y above the piece bottom */
} Move;

static Move MOVES[NK][40];
static int NMOVES[NK];

static void build_moves(void) {
    for (int k = 0; k < NK; k++) {
        int n = 0;
        for (int r = 0; r < 4; r++) {
            const GShape *s = &GSHAPE[k][r];
            int dup = 0;
            for (int q = 0; q < r; q++)
                if (!memcmp(&GSHAPE[k][q], s, sizeof *s)) dup = 1;
            if (dup) continue;
            uint32_t nib[4] = {0};
            int lo[4] = {0}, minrow = 99;
            for (int x = 0; x < s->width; x++) {
                nib[x] = s->w[x] >> 28;
                lo[x] = (int)(s->w[x] & 3u);
                if (!nib[x] || __builtin_ctz(nib[x]) != lo[x]) {
                    fprintf(stderr, "shape table inconsistent\n");
                    exit(2);
                }
                if (lo[x] < minrow) minrow = lo[x];
            }
            for (int col = 0; col + s->width <= COLS; col++) {
                Move *m = &MOVES[k][n++];
                memset(m, 0, sizeof *m);
                m->kind = (uint8_t)k, m->rot = (uint8_t)r, m->col = (uint8_t)col, m->width = (uint8_t)s->width;
                for (int x = 0; x < s->width; x++) m->cells[x] = nib[x] >> minrow, m->low[x] = (uint8_t)(lo[x] - minrow);
            }
        }
        NMOVES[k] = n;
    }
}

static inline int colh(uint32_t w) { return w ? 32 - __builtin_clz(w) : 0; }

/* returns 1 if the move loses, 0 if it is played; *out is the board after clearing */
static inline int drop(const Board *in, const Move *m, Board *out) {
    int y = 0;
    for (int x = 0; x < m->width; x++) {
        int need = colh(in->c[m->col + x]) - m->low[x];
        if (need > y) y = need;
    }
    *out = *in;
    for (int x = 0; x < m->width; x++) out->c[m->col + x] |= m->cells[x] << y;
    uint32_t full = out->c[0];
    for (int i = 1; i < COLS; i++) full &= out->c[i];
    while (full) { /* Game.clear: the lowest full row first */
        uint32_t keep = (1u << __builtin_ctz(full)) - 1u;
        for (int i = 0; i < COLS; i++) out->c[i] = (out->c[i] & keep) | ((out->c[i] >> 1) & ~keep);
        full = (full & keep) | ((full >> 1) & ~keep);
    }
    uint32_t any = 0;
    for (int i = 0; i < COLS; i++) any |= out->c[i];
    return (any >> LOSS_ROW) != 0;
}

/* ================================================================ boards */

static inline Board mirror(const Board *b) {
    Board m;
    for (int i = 0; i < COLS; i++) m.c[i] = b->c[COLS - 1 - i];
    return m;
}
static inline int bcmp(const Board *a, const Board *b) {
    for (int i = 0; i < COLS; i++)
        if (a->c[i] != b->c[i]) return a->c[i] < b->c[i] ? -1 : 1;
    return 0;
}
static inline Board canon(const Board *b) {
    Board m = mirror(b);
    return bcmp(&m, b) < 0 ? m : *b;
}
static inline uint64_t bhash(const Board *b) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < COLS; i++) {
        h ^= b->c[i] + 0x632BE59BD9B4E019ull + (h << 6) + (h >> 2);
        h *= 0xFF51AFD7ED558CCDull;
    }
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 29;
    return h;
}
static inline int cells(const Board *b) {
    int n = 0;
    for (int i = 0; i < COLS; i++) n += __builtin_popcount(b->c[i]);
    return n;
}
static int bheight(const Board *b) {
    uint32_t a = 0;
    for (int i = 0; i < COLS; i++) a |= b->c[i];
    return colh(a);
}
static int holes(const Board *b) {
    int n = 0;
    for (int i = 0; i < COLS; i++) n += colh(b->c[i]) - __builtin_popcount(b->c[i]);
    return n;
}
static void print_board(FILE *f, const Board *b) {
    for (int i = 0; i < COLS; i++) fprintf(f, i ? " %u" : "%u", b->c[i]);
}
/* parses ten words; returns the pointer after them or NULL */
static const char *parse_board(const char *s, Board *b) {
    for (int i = 0; i < COLS; i++) {
        char *e;
        while (*s == ' ' || *s == '\t' || *s == ',' || *s == '[') s++;
        unsigned long v = strtoul(s, &e, 10);
        if (e == s || v > 0xFFFFFul) return NULL;
        b->c[i] = (uint32_t)v;
        s = e;
    }
    while (*s == ' ' || *s == '\t' || *s == ']') s++;
    return s;
}

/* rows of a board: bit x of row r is column x */
static int board_rows(const Board *b, uint16_t *rows) {
    int h = bheight(b);
    for (int r = 0; r < h; r++) {
        uint16_t v = 0;
        for (int i = 0; i < COLS; i++) v |= (uint16_t)(((b->c[i] >> r) & 1u) << i);
        rows[r] = v;
    }
    return h;
}

/* ================================================================ reach (necessary condition) */

typedef struct {
    Board b;
    uint16_t rows[24];
    int h, cells;
} SrcB; /* a state board prepared for reach */

static inline void prep_src(SrcB *s, const Board *b) {
    s->b = *b;
    s->h = board_rows(b, s->rows);
    s->cells = cells(b);
}

/* DFS over the rows of the source: keep row j at target row j - s, or remove it (s < c). */
static int reach_dfs(const SrcB *s, const uint16_t *tr, int th, int j, int del, int c, uint8_t *kept) {
    if (j == s->h) {
        /* sealing: a new cell of t inside B' must not lie under a surviving cell of B' */
        uint16_t acc = 0;
        for (int q = j - 1; q >= 0; q--) {
            if (!kept[q]) { /* a removed row must fill up: no empty cell under a surviving cell */
                if ((uint16_t)(~s->rows[q] & 0x3FF) & acc) return 0;
                continue;
            }
            int i = q - (int)kept[q + 32]; /* target row */
            uint16_t t = i < th ? tr[i] : 0;
            uint16_t nw = (uint16_t)(t & ~s->rows[q]);
            if (nw & acc) return 0;
            acc |= s->rows[q];
        }
        return 1;
    }
    int i = j - del;
    uint16_t t = i < th ? tr[i] : 0;
    if ((s->rows[j] & ~t) == 0) {
        kept[j] = 1, kept[j + 32] = (uint8_t)del;
        if (reach_dfs(s, tr, th, j + 1, del, c, kept)) return 1;
    }
    if (del < c) {
        kept[j] = 0;
        if (reach_dfs(s, tr, th, j + 1, del + 1, c, kept)) return 1;
    }
    return 0;
}

static int reach1(const SrcB *s, int k, const Board *t, int tcells) {
    int diff = s->cells + 4 * k - tcells;
    if (diff < 0 || diff % 10) return 0;
    if (k == 0) return bcmp(&s->b, t) == 0;
    int c = diff / 10;
    if (c == 0) { /* fast path: B' = B */
        for (int i = 0; i < COLS; i++) {
            uint32_t b = s->b.c[i], low = b ? (0xFFFFFFFFu >> (32 - colh(b))) : 0;
            if ((t->c[i] & low) != b) return 0;
        }
        return 1;
    }
    uint16_t tr[24];
    int th = board_rows(t, tr);
    uint8_t kept[64];
    return reach_dfs(s, tr, th, 0, 0, c, kept);
}

/* t or its mirror */
static inline int reach(const SrcB *s, int k, const Board *t, const Board *tm, int tcells) {
    return reach1(s, k, t, tcells) || reach1(s, k, tm, tcells);
}

/* ================================================================ sorted board sets */

typedef struct {
    uint64_t h;
    Board b;
} Ent;
typedef struct {
    Ent *v;
    size_t n, cap;
} Vec;

static inline void vpush(Vec *v, const Board *b, uint64_t h) {
    if (v->n == v->cap) v->cap = v->cap ? v->cap * 2 : 16, v->v = xrealloc(v->v, v->cap * sizeof(Ent));
    v->v[v->n].h = h, v->v[v->n].b = *b, v->n++;
}
static inline int ecmp(const Ent *a, const Ent *b) {
    if (a->h != b->h) return a->h < b->h ? -1 : 1;
    return bcmp(&a->b, &b->b);
}
static int ecmp_q(const void *a, const void *b) { return ecmp(a, b); }
static void vsortu(Vec *v) {
    if (v->n < 2) return;
    qsort(v->v, v->n, sizeof(Ent), ecmp_q);
    size_t w = 1;
    for (size_t i = 1; i < v->n; i++)
        if (ecmp(&v->v[i], &v->v[w - 1])) v->v[w++] = v->v[i];
    v->n = w;
}
static int vhas(const Vec *v, const Board *b, uint64_t h) {
    size_t lo = 0, hi = v->n;
    Ent key = {h, *b};
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        int c = ecmp(&v->v[mid], &key);
        if (!c) return 1;
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}
static void vfree(Vec *v) {
    free(v->v);
    v->v = NULL, v->n = v->cap = 0;
}

/* small open-addressing set for intersections at the last two pieces */
typedef struct {
    Ent *t;
    uint8_t *used;
    size_t cap;
} HSet;
static void hs_init(HSet *s, size_t cap) {
    s->cap = cap;
    s->t = xmalloc(cap * sizeof(Ent));
    s->used = calloc(cap, 1);
}
static void hs_clear(HSet *s) { memset(s->used, 0, s->cap); }
/* returns 1 if inserted, 0 if present */
static int hs_add(HSet *s, const Board *b, uint64_t h, uint8_t tag) {
    size_t i = h & (s->cap - 1);
    while (s->used[i]) {
        if (s->t[i].h == h && !bcmp(&s->t[i].b, b)) return 0;
        i = (i + 1) & (s->cap - 1);
    }
    s->used[i] = tag, s->t[i].h = h, s->t[i].b = *b;
    return 1;
}
static uint8_t *hs_find(HSet *s, const Board *b, uint64_t h) {
    size_t i = h & (s->cap - 1);
    while (s->used[i]) {
        if (s->t[i].h == h && !bcmp(&s->t[i].b, b)) return &s->used[i];
        i = (i + 1) & (s->cap - 1);
    }
    return NULL;
}

/* ================================================================ independent checker (width.c) */

typedef struct {
    int width, height, bot[4];
    uint32_t col[4];
} COr;
static COr CORS[NK][4];
static int NCOR[NK];
static const int CBASE[NK][4][2] = {
    {{0, 0}, {1, 0}, {0, 1}, {1, 1}}, /* O */
    {{0, 0}, {1, 0}, {2, 0}, {3, 0}}, /* I */
    {{0, 0}, {1, 0}, {1, 1}, {2, 1}}, /* S */
    {{1, 0}, {2, 0}, {0, 1}, {1, 1}}, /* Z */
    {{0, 0}, {1, 0}, {2, 0}, {1, 1}}, /* T */
    {{0, 0}, {1, 0}, {2, 0}, {2, 1}}, /* L */
    {{0, 0}, {1, 0}, {2, 0}, {0, 1}}, /* J */
};
static void build_check_pieces(void) {
    for (int k = 0; k < NK; k++) {
        int cx[4], cy[4], n = 0;
        uint16_t masks[4];
        for (int i = 0; i < 4; i++) cx[i] = CBASE[k][i][0], cy[i] = CBASE[k][i][1];
        for (int turn = 0; turn < 4; turn++) {
            int mx = 99, my = 99;
            for (int i = 0; i < 4; i++) mx = cx[i] < mx ? cx[i] : mx, my = cy[i] < my ? cy[i] : my;
            uint16_t m = 0;
            for (int i = 0; i < 4; i++) m |= (uint16_t)(1u << (4 * (cy[i] - my) + (cx[i] - mx)));
            int dup = 0;
            for (int j = 0; j < n; j++) dup |= masks[j] == m;
            if (!dup) masks[n++] = m;
            for (int i = 0; i < 4; i++) {
                int x = cx[i];
                cx[i] = cy[i], cy[i] = -x;
            }
        }
        NCOR[k] = n;
        for (int r = 0; r < n; r++) {
            COr *o = &CORS[k][r];
            memset(o, 0, sizeof *o);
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
/* -1 illegal (off the board), 1 loses, 0 played */
static int cdrop(const Board *in, int k, int r, int column, Board *out) {
    const COr *o = &CORS[k][r];
    if (column + o->width > COLS) return -1;
    int y = 0;
    for (int x = 0; x < o->width; x++) {
        int need = colh(in->c[column + x]) - o->bot[x];
        if (need > y) y = need;
    }
    Board b = *in;
    for (int x = 0; x < o->width; x++) b.c[column + x] |= o->col[x] << y;
    uint32_t full = ~0u;
    for (int i = 0; i < COLS; i++) full &= b.c[i];
    for (int row = 31; row >= 0; row--)
        if (full >> row & 1)
            for (int i = 0; i < COLS; i++) {
                uint32_t w = b.c[i];
                b.c[i] = (w & ((1u << row) - 1u)) | ((w >> (row + 1)) << row);
            }
    *out = b;
    for (int i = 0; i < COLS; i++)
        if (b.c[i] >> LOSS_ROW) return 1;
    return 0;
}

/* the checker's prune, written independently: every set D of at most c source rows, B with D
 * removed must lie in t and every column of t below the top of that column of B' must equal B'. */
static int creach1(const Board *B, int k, const Board *t) {
    int diff = cells(B) + 4 * k - cells(t);
    if (diff < 0 || diff % 10) return 0;
    int c = diff / 10, h = bheight(B);
    if (k == 0) return !bcmp(B, t);
    for (uint32_t D = 0; D < (1u << h); D++) {
        if (__builtin_popcount(D) > c) continue;
        int ok = 1;
        for (int i = 0; i < COLS && ok; i++) {
            uint32_t w = B->c[i], out = 0;
            int o = 0;
            for (int r = 0; r < h; r++)
                if (!(D >> r & 1)) out |= ((w >> r) & 1u) << o++;
            uint32_t below = out ? (0xFFFFFFFFu >> (32 - colh(out))) : 0;
            if ((t->c[i] & below) != out) ok = 0;
        }
        if (ok) return 1;
    }
    return 0;
}

typedef struct {
    Board *ends;
    int n;
    Vec memo_true, memo_false;
    uint64_t nodes;
    double deadline;
    int cut;
} Chk;

static int cforce(Chk *c, const Board *B, unsigned S) {
    if (!S) {
        for (int i = 0; i < c->n; i++)
            if (!bcmp(B, &c->ends[i])) return 1;
        return 0;
    }
    if ((++c->nodes & 4095) == 0 && now() > c->deadline) c->cut = 1;
    if (c->cut) return 0;
    int k = __builtin_popcount(S), any = 0;
    for (int i = 0; i < c->n && !any; i++) any = creach1(B, k, &c->ends[i]);
    if (!any) return 0;
    Board key = *B;
    key.c[0] |= S << 24;
    uint64_t h = bhash(&key);
    if (vhas(&c->memo_true, &key, h)) return 1;
    if (vhas(&c->memo_false, &key, h)) return 0;
    int res = 1;
    for (int p = 0; p < NK && res; p++) {
        if (!(S >> p & 1)) continue;
        int ok = 0;
        for (int r = 0; r < NCOR[p] && !ok; r++)
            for (int col = 0; col < COLS && !ok; col++) {
                Board nb;
                if (cdrop(B, p, r, col, &nb)) continue;
                ok = cforce(c, &nb, S & ~(1u << p));
            }
        res = ok;
    }
    if (c->cut) return 0;
    Vec *m = res ? &c->memo_true : &c->memo_false;
    /* insertion keeping order (memo sizes stay small: the search is pruned) */
    vpush(m, &key, h);
    for (size_t i = m->n - 1; i > 0 && ecmp(&m->v[i - 1], &m->v[i]) > 0; i--) {
        Ent t = m->v[i];
        m->v[i] = m->v[i - 1], m->v[i - 1] = t;
    }
    return res;
}

/* 1 ok, 0 fail, -1 cut */
static int check_ends(const Board *root, const Board *ends, int n, double seconds, uint64_t *nodes) {
    Chk c;
    memset(&c, 0, sizeof c);
    c.ends = xmalloc(sizeof(Board) * 2 * (size_t)(n ? n : 1));
    for (int i = 0; i < n; i++) c.ends[c.n++] = ends[i], c.ends[c.n++] = mirror(&ends[i]);
    c.deadline = now() + seconds;
    int r = cforce(&c, root, FULLMASK);
    if (nodes) *nodes = c.nodes;
    int cut = c.cut;
    free(c.ends), vfree(&c.memo_true), vfree(&c.memo_false);
    return cut ? -1 : r;
}

/* ================================================================ solve one board */

/* ================================================================ inverse moves */

static int valid_board(const Board *b) {
    uint32_t full = 0xFFFFFu, any = 0;
    for (int i = 0; i < COLS; i++) full &= b->c[i], any |= b->c[i];
    return !full && !(any >> LOSS_ROW);
}

/* inserts a full row (a set bit) at each row y + s, s in S, in increasing order (final rows) */
static inline uint32_t expand_col(uint32_t w, int y, unsigned S) {
    for (int s = 0; s < 4; s++)
        if (S >> s & 1) {
            int pos = y + s;
            uint32_t low = w & ((1u << pos) - 1u);
            w = low | (1u << pos) | ((w >> pos) << (pos + 1));
        }
    return w;
}

/* every board P (no full row, below row 20) and move m of kind k with drop(P, m) = a, played;
 * the cleared rows of the move are piece rows, inserted back as full rows (funnelback.c) */
static int inv_list(const Board *a, int k, Board *out, int maxout) {
    int n = 0, ha[COLS];
    for (int i = 0; i < COLS; i++) ha[i] = colh(a->c[i]);
    for (int mi = 0; mi < NMOVES[k]; mi++) {
        const Move *m = &MOVES[k][mi];
        int c = m->col, wd = m->width, top[4], h = 0, mintop = 4;
        for (int x = 0; x < wd; x++) {
            top[x] = 31 - __builtin_clz(m->cells[x]);
            if (top[x] + 1 > h) h = top[x] + 1;
            if (top[x] < mintop) mintop = top[x];
        }
        for (unsigned S = 0; S < (1u << h); S++) {
            if (S >> (mintop + 1)) continue; /* a full row above a column's top piece cell */
            int ylo = 0, yhi = LOSS_ROW, fixed = 0, agree = 1;
            for (int x = 0; x < wd && agree; x++)
                if (!(S >> top[x] & 1)) { /* this column's top in a is the piece's top cell */
                    int y0 = ha[c + x] - (top[x] + 1) + __builtin_popcount(S & ((1u << top[x]) - 1u));
                    if (fixed && y0 != ylo) agree = 0;
                    ylo = yhi = y0, fixed = 1;
                }
            if (!agree || ylo < 0 || ylo > LOSS_ROW) continue;
            for (int y = ylo; y <= yhi; y++) {
                Board P;
                int ok = 1;
                for (int x = 0; x < wd && ok; x++) {
                    uint32_t w = expand_col(a->c[c + x], y, S);
                    if (((w >> y) & m->cells[x]) != m->cells[x]) ok = 0;
                    P.c[c + x] = w & ~(m->cells[x] << y);
                }
                if (!ok) continue;
                for (int i = 0; i < COLS; i++)
                    if (i < c || i >= c + wd) P.c[i] = expand_col(a->c[i], y, S);
                if (!valid_board(&P)) continue;
                Board chk;
                if (drop(&P, m, &chk) || bcmp(&chk, a)) continue;
                if (n < maxout) out[n++] = P;
                else {
                    fprintf(stderr, "inv_list overflow\n");
                    exit(2);
                }
            }
        }
    }
    return n;
}

/* ================================================================ worker, root filter */

typedef struct {
    Board b;
    uint8_t v; /* bit 0: N1 known, bit 1: N1 passes, bit 2: N2 known, bit 3: N2 passes */
} NEnt;

typedef struct MEnt {
    Board b;
    uint32_t phase, nc, nr;
    uint8_t S;
    uint32_t *lst; /* the candidates asked (nc), then the answer (nr) */
} MEnt;

typedef struct {
    SrcB root;
    unsigned rootS;
    int level;
    NEnt *nc;
    size_t ncap;
    HSet hs;
    double deadline;
    int cut;
    uint64_t nodes, gnodes, ntest, npass, nfree2, nreach, ncons, nnode, nhit;
    struct MEnt *memo;
    size_t mcap;
} W;

static void w_init(W *w, int cachebits) {
    memset(w, 0, sizeof *w);
    w->ncap = (size_t)1 << cachebits;
    w->nc = calloc(w->ncap, sizeof(NEnt));
    if (!w->nc) {
        fprintf(stderr, "out of memory (cache)\n");
        exit(2);
    }
    hs_init(&w->hs, 4096);
    w->mcap = (size_t)1 << 17;
    w->memo = calloc(w->mcap, sizeof(MEnt));
}
static void w_root(W *w, const Board *root, unsigned S, int level, double deadline) {
    prep_src(&w->root, root);
    w->rootS = S, w->level = level, w->deadline = deadline, w->cut = 0;
    w->nodes = w->gnodes = w->ntest = w->npass = w->nfree2 = w->nreach = w->ncons = w->nnode = w->nhit = 0;
    memset(w->nc, 0, w->ncap * sizeof(NEnt));
}
static inline int timeup(W *w) {
    if (w->cut) return 1;
    if ((++w->nodes & 1023) == 0 && now() > w->deadline) w->cut = 1;
    return w->cut;
}

static int brd_cmp_q(const void *a, const void *b) { return bcmp(a, b); }

/* N1: for every root kind X, e or its mirror is an X drop from a board the root can reach */
static int nf1(W *w, const Board *e, const Board *me, Board *buf) {
    int kk = __builtin_popcount(w->rootS) - 1;
    for (int X = 0; X < NK; X++) {
        if (!(w->rootS >> X & 1)) continue;
        int ok = 0;
        for (int t = 0; t < 2 && !ok; t++) {
            int n = inv_list(t ? me : e, X, buf, 512);
            for (int i = 0; i < n && !ok; i++) ok = reach1(&w->root, kk, &buf[i], cells(&buf[i]));
        }
        if (!ok) return 0;
    }
    return 1;
}

/* the boards Q with Q -X-> P -Y-> t for t = e or its mirror */
static int two_back(const Board *e, const Board *me, int X, int Y, Board *out, int maxout) {
    Board p1[512], tmp[512];
    int n = 0;
    for (int t = 0; t < 2; t++) {
        int a = inv_list(t ? me : e, Y, p1, 512);
        for (int i = 0; i < a; i++) {
            int b = inv_list(&p1[i], X, tmp, 512);
            for (int j = 0; j < b && n < maxout; j++) out[n++] = tmp[j];
        }
    }
    return n;
}

/* N2: for every pair {X, Y} of root kinds, a board Q the root can reach with both orders of
 * X and Y ending on e or its mirror */
static int nf2(W *w, const Board *e, const Board *me) {
    int kk = __builtin_popcount(w->rootS) - 2;
    if (kk < 0) return 1;
    enum { M2 = 8192 };
    Board *A = xmalloc(sizeof(Board) * M2), *Bq = xmalloc(sizeof(Board) * M2);
    int res = 1;
    for (int X = 0; X < NK && res; X++) {
        if (!(w->rootS >> X & 1)) continue;
        for (int Y = X + 1; Y < NK && res; Y++) {
            if (!(w->rootS >> Y & 1)) continue;
            int na = two_back(e, me, X, Y, A, M2), nb = two_back(e, me, Y, X, Bq, M2);
            if (na >= M2 || nb >= M2) continue; /* too many to list: no test (sound) */
            qsort(Bq, nb, sizeof(Board), brd_cmp_q);
            int ok = 0;
            for (int i = 0; i < na && !ok; i++)
                if (bsearch(&A[i], Bq, nb, sizeof(Board), brd_cmp_q))
                    ok = reach1(&w->root, kk, &A[i], cells(&A[i]));
            if (!ok) res = 0;
        }
    }
    free(A), free(Bq);
    return res;
}

/* search knobs of `back` and `graph` (no result depends on them; they choose what is explored):
 * an edge p -> t is followed only when its clear count c = (cells(p) + 28 - cells(t)) / 10 is at
 * most CMAX, and a predecessor is queued only when it has at most WMAX cells */
static int CMAX = 99, WMAX = 999;
static inline int edge_ok(const Board *p, const Board *t) { return (cells(p) + 28 - cells(t)) / 10 <= CMAX; }

static int FK = 4; /* -k: the root filter is applied to unconstrained unions at nodes with >= FK kinds */

/* the root filter at level lvl (1: N1, 2: N1 and N2), cached per board */
static int nfilter(W *w, const Board *cb, uint64_t h, int lvl) {
    if (lvl <= 0) return 1;
    NEnt *e = &w->nc[h & (w->ncap - 1)];
    if (!e->v || bcmp(&e->b, cb)) e->b = *cb, e->v = 0;
    Board me = mirror(cb), buf[512];
    if (!(e->v & 1)) {
        w->ntest++;
        int r = nf1(w, cb, &me, buf);
        e->v |= (uint8_t)(1 | (r << 1));
        w->npass += (uint64_t)r;
    }
    if (!(e->v & 2)) return 0;
    if (lvl < 2) return 1;
    if (!(e->v & 4)) {
        int r = nf2(w, cb, &me);
        e->v |= (uint8_t)(4 | (r << 3));
    }
    return (e->v >> 3) & 1;
}

/* ================================================================ G = F(B, S) within C, filtered */

/* the last two pieces, no constraint: (a then b) intersect (b then a) */
static Vec g_last2_free(W *w, const Board *B, unsigned S) {
    Vec r = {0};
    int p = __builtin_ctz(S), q = 31 - __builtin_clz(S);
    HSet *hs = &w->hs;
    size_t need = (size_t)NMOVES[p] * NMOVES[q] * 2 + 16;
    if (hs->cap < need) {
        free(hs->t), free(hs->used);
        size_t cap = 4096;
        while (cap < need) cap *= 2;
        hs_init(hs, cap);
    }
    hs_clear(hs);
    for (int a = 0; a < NMOVES[p]; a++) {
        Board b1;
        if (drop(B, &MOVES[p][a], &b1)) continue;
        for (int b = 0; b < NMOVES[q]; b++) {
            Board b2;
            if (drop(&b1, &MOVES[q][b], &b2)) continue;
            Board cb = canon(&b2);
            hs_add(hs, &cb, bhash(&cb), 1);
        }
    }
    for (int b = 0; b < NMOVES[q]; b++) {
        Board b1;
        if (drop(B, &MOVES[q][b], &b1)) continue;
        for (int a = 0; a < NMOVES[p]; a++) {
            Board b2;
            if (drop(&b1, &MOVES[p][a], &b2)) continue;
            Board cb = canon(&b2);
            uint64_t h = bhash(&cb);
            uint8_t *tag = hs_find(hs, &cb, h);
            if (tag && *tag == 1) {
                *tag = 2;
                vpush(&r, &cb, h);
            }
        }
    }
    w->gnodes += (uint64_t)NMOVES[p] * NMOVES[q] * 2;
    w->nfree2++;
    vsortu(&r);
    return r;
}

/* ================================================================ refinement with a memo */

/* A phase: the candidate end boards of one node (the union over its first kind), sorted. Below
 * it every state (B, S) is asked for F(B, S) within a sorted list of candidate indices (each
 * passing reach from B). The memo keeps per state the list asked and the answer; a later
 * question with a list inside the one asked gets the old answer restricted to the new list,
 * which is exact (F(B, S) does not depend on the path to B). */
typedef struct {
    const Ent *v;
    Board *m;
    int *cells;
    uint32_t n, id;
} Phase;

static atomic_uint PHASE_ID = 1;

static void ph_init(Phase *ph, const Vec *R) {
    ph->v = R->v, ph->n = (uint32_t)R->n;
    ph->m = xmalloc(sizeof(Board) * (R->n + 1));
    ph->cells = xmalloc(sizeof(int) * (R->n + 1));
    for (size_t i = 0; i < R->n; i++) ph->m[i] = mirror(&R->v[i].b), ph->cells[i] = cells(&R->v[i].b);
    ph->id = atomic_fetch_add(&PHASE_ID, 1);
}
static void ph_free(Phase *ph) {
    free(ph->m);
    free(ph->cells);
}

/* a inside b (sorted lists) */
static int sub_sorted(const uint32_t *a, uint32_t na, const uint32_t *b, uint32_t nb) {
    uint32_t j = 0;
    for (uint32_t i = 0; i < na; i++) {
        while (j < nb && b[j] < a[i]) j++;
        if (j == nb || b[j] != a[i]) return 0;
    }
    return 1;
}
static uint32_t isect_sorted(const uint32_t *a, uint32_t na, const uint32_t *b, uint32_t nb, uint32_t *out) {
    uint32_t i = 0, j = 0, n = 0;
    while (i < na && j < nb) {
        if (a[i] < b[j]) i++;
        else if (b[j] < a[i]) j++;
        else out[n++] = a[i], i++, j++;
    }
    return n;
}

static uint32_t node(W *w, const Phase *ph, const Board *B, unsigned S, const uint32_t *cand, uint32_t nc,
                     uint32_t *out);

/* the position in run (sorted indices of ph) of the board cb, or -1 */
static long run_pos(const Phase *ph, const uint32_t *run, uint32_t nrun, const Board *cb, uint64_t h) {
    size_t lo = 0, hi = ph->n;
    Ent key = {h, *cb};
    long idx = -1;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        int c = ecmp(&ph->v[mid], &key);
        if (!c) {
            idx = (long)mid;
            break;
        }
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    if (idx < 0) return -1;
    lo = 0, hi = nrun;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (run[mid] == (uint32_t)idx) return (long)mid;
        if (run[mid] < (uint32_t)idx) lo = mid + 1;
        else hi = mid;
    }
    return -1;
}

/* the kinds `kinds` of state (B, S), one after another, each narrowing run (sorted candidate
 * indices) to the union over its moves of F(child) within run; returns the new size */
static uint32_t kinds_loop(W *w, const Phase *ph, const Board *B, unsigned S, unsigned kinds, uint32_t *run,
                           uint32_t nrun) {
    int k = __builtin_popcount(S);
    uint8_t *cov = xmalloc(nrun + 1);
    uint32_t *cc = xmalloc(4 * (size_t)(nrun + 1)), *co = xmalloc(4 * (size_t)(nrun + 1));
    for (int p = 0; p < NK && nrun; p++) {
        if (!(kinds >> p & 1)) continue;
        memset(cov, 0, nrun);
        uint32_t ncov = 0;
        for (int mi = 0; mi < NMOVES[p] && ncov < nrun; mi++) {
            Board nb;
            if (drop(B, &MOVES[p][mi], &nb)) continue;
            w->gnodes++;
            if (k == 1) {
                Board cb = canon(&nb);
                long a = run_pos(ph, run, nrun, &cb, bhash(&cb));
                if (a >= 0 && !cov[a]) cov[a] = 1, ncov++;
                continue;
            }
            if ((k == 2 && nrun - ncov > 8) || (k == 3 && nrun - ncov > 300)) {
                /* cheaper unconstrained: the child's whole F (its drops, or the last two pieces
                 * both ways), each board looked up in run */
                Vec cr = {0};
                if (k == 2) {
                    int q = __builtin_ctz(S & ~(1u << p));
                    for (int mj = 0; mj < NMOVES[q]; mj++) {
                        Board eb;
                        if (drop(&nb, &MOVES[q][mj], &eb)) continue;
                        Board cb = canon(&eb);
                        vpush(&cr, &cb, bhash(&cb));
                    }
                } else
                    cr = g_last2_free(w, &nb, S & ~(1u << p));
                for (size_t j = 0; j < cr.n; j++) {
                    long a = run_pos(ph, run, nrun, &cr.v[j].b, cr.v[j].h);
                    if (a >= 0 && !cov[a]) cov[a] = 1, ncov++;
                }
                vfree(&cr);
                continue;
            }
            SrcB src;
            prep_src(&src, &nb);
            uint32_t ncc = 0;
            for (uint32_t i = 0; i < nrun; i++)
                if (!cov[i] && reach(&src, k - 1, &ph->v[run[i]].b, &ph->m[run[i]], ph->cells[run[i]]))
                    cc[ncc++] = run[i];
            w->nreach += nrun - ncov;
            if (!ncc) continue;
            uint32_t nco = node(w, ph, &nb, S & ~(1u << p), cc, ncc, co);
            if (w->cut) goto out;
            uint32_t a = 0;
            for (uint32_t j = 0; j < nco; j++) {
                while (run[a] != co[j]) a++;
                if (!cov[a]) cov[a] = 1, ncov++;
            }
        }
        uint32_t n2 = 0;
        for (uint32_t i = 0; i < nrun; i++)
            if (cov[i]) run[n2++] = run[i];
        nrun = n2;
    }
out:
    free(cov), free(cc), free(co);
    return w->cut ? 0 : nrun;
}

/* F(B, S) within cand: the answer in out (room for nc), its size returned */
static uint32_t node(W *w, const Phase *ph, const Board *B, unsigned S, const uint32_t *cand, uint32_t nc,
                     uint32_t *out) {
    if (timeup(w)) return 0;
    w->nnode++;
    uint64_t h = bhash(B) ^ ((uint64_t)S * 0x9E3779B97F4A7C15ull);
    MEnt *e = &w->memo[h & (w->mcap - 1)];
    if (e->lst && e->phase == ph->id && e->S == S && !bcmp(&e->b, B) && sub_sorted(cand, nc, e->lst, e->nc)) {
        w->nhit++;
        return isect_sorted(e->lst + e->nc, e->nr, cand, nc, out);
    }
    memcpy(out, cand, 4 * (size_t)nc);
    uint32_t n = kinds_loop(w, ph, B, S, S, out, nc);
    if (w->cut) return 0;
    e = &w->memo[h & (w->mcap - 1)];
    free(e->lst);
    e->lst = xmalloc(4 * (size_t)(nc + n));
    memcpy(e->lst, cand, 4 * (size_t)nc);
    memcpy(e->lst + nc, out, 4 * (size_t)n);
    e->b = *B, e->S = (uint8_t)S, e->phase = ph->id, e->nc = nc, e->nr = n;
    return n;
}

/* the boards of R whose indices are in run (sorted), as a sorted Vec; frees R */
static Vec pick(Vec *R, const uint32_t *run, uint32_t n) {
    Vec out = {0};
    for (uint32_t i = 0; i < n; i++) vpush(&out, &R->v[run[i]].b, R->v[run[i]].h);
    vfree(R);
    return out;
}

/* the root filter over a set, in place */
static void filter_vec(W *w, Vec *R, int lvl) {
    size_t n = 0;
    for (size_t i = 0; i < R->n; i++)
        if (nfilter(w, &R->v[i].b, R->v[i].h, lvl)) R->v[n++] = R->v[i];
    R->n = n;
}

/* F(B, S) exactly (within the root filter), the first kind of S unconstrained: its union R,
 * then the other kinds refined inside R with the memo */
static Vec G_unc(W *w, const Board *B, unsigned S) {
    Vec r = {0};
    if (timeup(w)) return r;
    int k = __builtin_popcount(S);
    if (k == 0) {
        Board cb = canon(B);
        vpush(&r, &cb, bhash(&cb));
        return r;
    }
    if (k == 2) return g_last2_free(w, B, S);
    int p1 = __builtin_ctz(S);
    for (int mi = 0; mi < NMOVES[p1]; mi++) {
        Board nb;
        if (drop(B, &MOVES[p1][mi], &nb)) continue;
        w->gnodes++;
        if (k == 1) {
            Board cb = canon(&nb);
            vpush(&r, &cb, bhash(&cb));
            continue;
        }
        Vec cr = G_unc(w, &nb, S & ~(1u << p1));
        if (w->cut) {
            vfree(&cr), vfree(&r);
            return r;
        }
        for (size_t i = 0; i < cr.n; i++) vpush(&r, &cr.v[i].b, cr.v[i].h);
        vfree(&cr);
    }
    vsortu(&r);
    if (k >= FK) filter_vec(w, &r, 1);
    if (k == 1 || !r.n) return r;
    Phase ph;
    ph_init(&ph, &r);
    uint32_t *run = xmalloc(4 * (r.n + 1));
    for (uint32_t i = 0; i < (uint32_t)r.n; i++) run[i] = i;
    uint32_t n = kinds_loop(w, &ph, B, S, S & ~(1u << p1), run, (uint32_t)r.n);
    Vec out = {0};
    if (!w->cut) out = pick(&r, run, n);
    else vfree(&r);
    free(run), ph_free(&ph);
    return out;
}

/* ================================================================ parallel root */

typedef struct {
    W *ws;
    int nt;
    atomic_int cut;
} Ctx;

static int VERB = 0; /* -v: progress on stderr */

enum { JOB_UNC, JOB_NODE, JOB_FILTER };
typedef struct {
    Ctx *x;
    int mode, njobs, lvl;
    Board jobs[40];
    unsigned S;
    const Phase *ph;
    const uint32_t *run;
    uint32_t nrun;
    Vec vout[40];
    uint32_t *lout[40], nlout[40];
    Vec *fv;         /* JOB_FILTER: the set, chunk t of njobs */
    uint8_t *fpass;
    atomic_int next;
} Pool;
typedef struct {
    Pool *p;
    int idx;
} PArg;

static void *pool_worker(void *arg) {
    PArg *a = arg;
    Pool *P = a->p;
    W *w = &P->x->ws[a->idx];
    for (;;) {
        int t = atomic_fetch_add(&P->next, 1);
        if (t >= P->njobs) break;
        if (P->mode == JOB_UNC) P->vout[t] = G_unc(w, &P->jobs[t], P->S);
        else if (P->mode == JOB_NODE) {
            int k = __builtin_popcount(P->S);
            SrcB src;
            prep_src(&src, &P->jobs[t]);
            uint32_t *cc = xmalloc(4 * (size_t)(P->nrun + 1)), ncc = 0;
            for (uint32_t i = 0; i < P->nrun; i++) {
                uint32_t j = P->run[i];
                if (reach(&src, k, &P->ph->v[j].b, &P->ph->m[j], P->ph->cells[j])) cc[ncc++] = j;
            }
            P->lout[t] = xmalloc(4 * (size_t)(ncc + 1));
            P->nlout[t] = 0;
            if (ncc) {
                if (k == 0) { /* the job board itself is the end board */
                    Board cb = canon(&P->jobs[t]);
                    for (uint32_t i = 0; i < ncc; i++)
                        if (!bcmp(&P->ph->v[cc[i]].b, &cb)) P->lout[t][P->nlout[t]++] = cc[i];
                } else
                    P->nlout[t] = node(w, P->ph, &P->jobs[t], P->S, cc, ncc, P->lout[t]);
            }
            free(cc);
        } else {
            size_t lo = P->fv->n * (size_t)t / (size_t)P->njobs, hi = P->fv->n * (size_t)(t + 1) / (size_t)P->njobs;
            for (size_t i = lo; i < hi && !w->cut; i++) {
                P->fpass[i] = (uint8_t)nfilter(w, &P->fv->v[i].b, P->fv->v[i].h, P->lvl);
                if ((i & 255) == 0) timeup(w);
            }
        }
        if (w->cut) atomic_store(&P->x->cut, 1);
    }
    return NULL;
}

static void pool_run(Pool *P) {
    atomic_init(&P->next, 0);
    pthread_t th[4];
    PArg args[4];
    for (int i = 0; i < P->x->nt; i++) args[i].p = P, args[i].idx = i, pthread_create(&th[i], NULL, pool_worker, &args[i]);
    for (int i = 0; i < P->x->nt; i++) pthread_join(th[i], NULL);
}

/* the legal moves of kind p from B, one per mirror class of the result */
static int children(const Board *B, int p, Board *out) {
    int n = 0;
    Board seen[40];
    for (int mi = 0; mi < NMOVES[p]; mi++) {
        Board nb;
        if (drop(B, &MOVES[p][mi], &nb)) continue;
        Board cb = canon(&nb);
        int dup = 0;
        for (int i = 0; i < n && !dup; i++) dup = !bcmp(&seen[i], &cb);
        if (dup) continue;
        seen[n] = cb, out[n++] = nb;
    }
    return n;
}

static void par_filter(Ctx *x, Vec *R, int lvl) {
    if (!R->n) return;
    Pool *P = calloc(1, sizeof *P);
    P->x = x, P->mode = JOB_FILTER, P->lvl = lvl, P->fv = R, P->njobs = 32;
    P->fpass = calloc(R->n, 1);
    pool_run(P);
    size_t n = 0;
    for (size_t i = 0; i < R->n; i++)
        if (P->fpass[i]) R->v[n++] = R->v[i];
    R->n = n;
    free(P->fpass), free(P);
}

/* F(B, S) on the workers: level 1 splits each child again, level 2 runs the children as jobs */
static Vec par_unc(Ctx *x, const Board *B, unsigned S, int level, int rootlvl) {
    Vec R = {0};
    int p1 = __builtin_ctz(S), k = __builtin_popcount(S);
    Board kids[40];
    int nk = children(B, p1, kids);
    double t0 = now();
    if (level == 1) {
        for (int i = 0; i < nk; i++) {
            double t1 = now();
            Vec rk = par_unc(x, &kids[i], S & ~(1u << p1), 2, 0);
            if (atomic_load(&x->cut)) {
                vfree(&rk), vfree(&R);
                return R;
            }
            if (VERB > 1) fprintf(stderr, "    child %d/%d: %zu boards (%.1f s)\n", i + 1, nk, rk.n, now() - t1);
            for (size_t j = 0; j < rk.n; j++) vpush(&R, &rk.v[j].b, rk.v[j].h);
            vfree(&rk);
        }
    } else {
        Pool *P = calloc(1, sizeof *P);
        P->x = x, P->mode = JOB_UNC, P->S = S & ~(1u << p1), P->njobs = nk;
        for (int i = 0; i < nk; i++) P->jobs[i] = kids[i];
        pool_run(P);
        for (int i = 0; i < nk; i++) {
            for (size_t j = 0; j < P->vout[i].n; j++) vpush(&R, &P->vout[i].v[j].b, P->vout[i].v[j].h);
            vfree(&P->vout[i]);
        }
        free(P);
        if (atomic_load(&x->cut)) {
            vfree(&R);
            return R;
        }
    }
    vsortu(&R);
    size_t n0 = R.n;
    if (k >= FK) par_filter(x, &R, level == 1 ? rootlvl : 1);
    if (VERB) fprintf(stderr, "  level %d kind %c: %zu boards, %zu after the filter (%.1f s)\n", level, KNAME[p1], n0, R.n, now() - t0);
    if (!R.n || atomic_load(&x->cut)) return R;
    /* the other kinds, refined inside R; each kind's children run as jobs */
    Phase ph;
    ph_init(&ph, &R);
    uint32_t nrun = (uint32_t)R.n, *run = xmalloc(4 * (R.n + 1));
    for (uint32_t i = 0; i < nrun; i++) run[i] = i;
    uint8_t *cov = xmalloc(R.n + 1);
    for (int p = 0; p < NK && nrun; p++) {
        if (p == p1 || !(S >> p & 1)) continue;
        Pool *P = calloc(1, sizeof *P);
        P->x = x, P->mode = JOB_NODE, P->S = S & ~(1u << p), P->ph = &ph, P->run = run, P->nrun = nrun;
        P->njobs = children(B, p, P->jobs);
        pool_run(P);
        memset(cov, 0, nrun);
        for (int t = 0; t < P->njobs; t++) {
            uint32_t a = 0;
            for (uint32_t j = 0; j < P->nlout[t]; j++) {
                while (run[a] != P->lout[t][j]) a++;
                cov[a] = 1;
            }
            free(P->lout[t]);
        }
        free(P);
        if (atomic_load(&x->cut)) break;
        uint32_t n2 = 0;
        for (uint32_t i = 0; i < nrun; i++)
            if (cov[i]) run[n2++] = run[i];
        nrun = n2;
        if (VERB > 2 || (VERB && level == 1))
            fprintf(stderr, "  level %d kind %c: %u boards left (%.1f s)\n", level, KNAME[p], nrun, now() - t0);
    }
    free(cov);
    Vec out = {0};
    if (!atomic_load(&x->cut)) out = pick(&R, run, nrun);
    else vfree(&R);
    free(run), ph_free(&ph);
    return out;
}

typedef struct {
    int status; /* 1 done, -1 cut */
    Vec ends;
    double sec;
    uint64_t gnodes, ntest, npass, nnode, nhit;
    int chk_ok, chk_fail, chk_cut;
} G1R;

/* G1(root) exactly (status 1) or a cut (-1); every board found is confirmed by check_ends */
static unsigned ROOTS = FULLMASK; /* -m: the kinds of the root bag (a cross-check knob; default all seven) */

static G1R g1_root(Ctx *x, const Board *root, int level, double deadline) {
    G1R g;
    memset(&g, 0, sizeof g);
    double t0 = now();
    atomic_store(&x->cut, 0);
    for (int i = 0; i < x->nt; i++) w_root(&x->ws[i], root, ROOTS, level, deadline);
    Vec cur = par_unc(x, root, ROOTS, 1, level);
    for (int i = 0; i < x->nt; i++) {
        W *w = &x->ws[i];
        g.gnodes += w->gnodes, g.ntest += w->ntest, g.npass += w->npass, g.nnode += w->nnode, g.nhit += w->nhit;
    }
    if (atomic_load(&x->cut)) {
        vfree(&cur);
        g.status = -1;
    } else {
        g.status = 1;
        g.ends = cur;
        for (size_t i = 0; i < cur.n; i++) {
            int r = ROOTS == FULLMASK ? check_ends(root, &cur.v[i].b, 1, 120, NULL) : -1;
            if (r == 1) g.chk_ok++;
            else if (r == 0) g.chk_fail++;
            else g.chk_cut++;
        }
    }
    g.sec = now() - t0;
    return g;
}

/* ================================================================ text */

static void usage(void) {
    fprintf(stderr, "usage: onecycle g1 -b \"c0 .. c9\" [-t T] [-x SEC] [-f 0|1|2] [-k FK] [-m MASK] [-o FILE] [-v V]\n"
                    "       onecycle batch -i LIST -o OUT [-t T] [-s SEC] [-x SEC1] [-f 0|1|2] [-q 0|1]\n"
                    "       onecycle back -i LIST -o OUT [-t T] [-s SEC] [-x SEC1] [-C CAP] [-q 0|1] [-c CMAX] [-W WMAX]\n"
                    "       onecycle graph -i OUT[,OUT..] [-o FAMILY] [-c CMAX] [-W WMAX]\n"
                    "       onecycle prof -b ROOT -q AB -t I [-k FK] [-f L]\n"
                    "       onecycle pairs -i PAIRS -g G1FILE[,..]\n");
    exit(2);
}

typedef struct {
    const char *b, *i, *o, *g;
    int t, f, q;
    double s, x;
    size_t cap;
} Opts;

static Opts parse_opts(int argc, char **argv, int from) {
    Opts o = {0};
    o.t = 4, o.f = 2, o.s = 500, o.x = 300;
    for (int a = from; a < argc; a++) {
        const char *f = argv[a];
        if (a + 1 >= argc) usage();
        const char *v = argv[++a];
        if (!strcmp(f, "-b")) o.b = v;
        else if (!strcmp(f, "-i")) o.i = v;
        else if (!strcmp(f, "-o")) o.o = v;
        else if (!strcmp(f, "-g")) o.g = v;
        else if (!strcmp(f, "-t")) o.t = atoi(v);
        else if (!strcmp(f, "-f")) o.f = atoi(v);
        else if (!strcmp(f, "-q")) o.q = atoi(v);
        else if (!strcmp(f, "-s")) o.s = atof(v);
        else if (!strcmp(f, "-x")) o.x = atof(v);
        else if (!strcmp(f, "-v")) VERB = atoi(v);
        else if (!strcmp(f, "-k")) FK = atoi(v);
        else if (!strcmp(f, "-C")) o.cap = (size_t)atol(v);
        else if (!strcmp(f, "-m")) ROOTS = (unsigned)atoi(v);
        else if (!strcmp(f, "-c")) CMAX = atoi(v);
        else if (!strcmp(f, "-W")) WMAX = atoi(v);
        else usage();
    }
    if (o.t < 1) o.t = 1;
    if (o.t > 4) o.t = 4;
    return o;
}

static void ctx_init(Ctx *x, int nt) {
    x->nt = nt;
    x->ws = xmalloc(sizeof(W) * (size_t)nt);
    for (int i = 0; i < nt; i++) w_init(&x->ws[i], 20);
}

static void format_g1(FILE *f, const Board *b, const G1R *g) {
    print_board(f, b);
    if (g->status < 0) {
        fprintf(f, " | cut | %.1f s\n", g->sec);
        return;
    }
    fprintf(f, " | g1 %zu | %.1f s | ", g->ends.n, g->sec);
    for (size_t i = 0; i < g->ends.n; i++) {
        if (i) fputs("; ", f);
        print_board(f, &g->ends.v[i].b);
    }
    fprintf(f, " | check %d ok %d fail %d cut\n", g->chk_ok, g->chk_fail, g->chk_cut);
}

/* one serial G below the root: the state after the first move of kind a and the first of kind b */
static int mode_prof(Opts o) {
    Board b;
    if (!o.b || !parse_board(o.b, &b)) usage();
    W w;
    w_init(&w, 20);
    w_root(&w, &b, FULLMASK, o.f, now() + o.x);
    int ka = o.q / 10, kb = o.q % 10, mi = 0;
    Board b1, b2;
    while (drop(&b, &MOVES[ka][mi], &b1)) mi++;
    mi = o.t;
    while (drop(&b1, &MOVES[kb][mi], &b2)) mi++;
    unsigned S = FULLMASK & ~(1u << ka) & ~(1u << kb);
    double t0 = now();
    Vec r = G_unc(&w, &b2, S);
    printf("prof: %s %zu boards, %.2f s, gnodes %llu, free2 %llu, constrained nodes %llu, reach calls %llu, filter %llu/%llu\n",
           w.cut ? "CUT" : "done", r.n, now() - t0, (unsigned long long)w.gnodes, (unsigned long long)w.nfree2,
           (unsigned long long)w.ncons, (unsigned long long)w.nreach, (unsigned long long)w.npass,
           (unsigned long long)w.ntest);
    return 0;
}

static int mode_g1(Opts o) {
    Board b;
    if (!o.b || !parse_board(o.b, &b)) usage();
    Ctx x;
    ctx_init(&x, o.t);
    G1R g = g1_root(&x, &b, o.f, now() + o.x);
    format_g1(stdout, &b, &g);
    if (o.o && g.status > 0) {
        FILE *f = fopen(o.o, "w");
        for (size_t i = 0; i < g.ends.n; i++) print_board(f, &g.ends.v[i].b), fputc('\n', f);
        fclose(f);
    }
    printf("gnodes %llu, memo nodes %llu hits %llu, filter tests %llu, passed %llu, cells %d\n",
           (unsigned long long)g.gnodes, (unsigned long long)g.nnode, (unsigned long long)g.nhit,
           (unsigned long long)g.ntest, (unsigned long long)g.npass, cells(&b));
    return 0;
}

/* growable hash set of canonical boards */
typedef struct {
    Board *t;
    uint8_t *u;
    size_t cap, n;
} BSet;
static void bs_init(BSet *s) {
    s->cap = 1024, s->n = 0;
    s->t = xmalloc(sizeof(Board) * s->cap);
    s->u = calloc(s->cap, 1);
}
static int bs_has(const BSet *s, const Board *b) {
    size_t i = bhash(b) & (s->cap - 1);
    while (s->u[i]) {
        if (!bcmp(&s->t[i], b)) return 1;
        i = (i + 1) & (s->cap - 1);
    }
    return 0;
}
static int bs_add(BSet *s, const Board *b);
static void bs_grow(BSet *s) {
    BSet n;
    n.cap = s->cap * 2, n.n = 0;
    n.t = xmalloc(sizeof(Board) * n.cap);
    n.u = calloc(n.cap, 1);
    for (size_t i = 0; i < s->cap; i++)
        if (s->u[i]) bs_add(&n, &s->t[i]);
    free(s->t), free(s->u);
    *s = n;
}
static int bs_add(BSet *s, const Board *b) {
    if (2 * (s->n + 1) > s->cap) bs_grow(s);
    size_t i = bhash(b) & (s->cap - 1);
    while (s->u[i]) {
        if (!bcmp(&s->t[i], b)) return 0;
        i = (i + 1) & (s->cap - 1);
    }
    s->u[i] = 1, s->t[i] = *b, s->n++;
    return 1;
}

/* parses a result line: root, status (1 YES/0 NO by count, -1 cut), ends */
typedef struct {
    Board b;
    int status; /* number of ends >= 0, or -1 cut */
    Board *ends;
    int ne;
    double sec;
    int back; /* 1: a backward line (ends are the predecessors) */
} Line;

static int parse_line(const char *s, Line *L) {
    memset(L, 0, sizeof *L);
    const char *p = parse_board(s, &L->b);
    if (!p || *p != '|') return 0;
    p++;
    while (*p == ' ') p++;
    if (!strncmp(p, "cut", 3) || !strncmp(p, "pcut", 4)) {
        L->status = -1;
        L->back = p[0] == 'p';
        const char *q = strchr(p, '|');
        if (q) L->sec = atof(q + 1);
        return 1;
    }
    int n;
    if (!strncmp(p, "pred ", 5)) L->back = 1, n = atoi(p + 5);
    else if (!strncmp(p, "g1 ", 3)) n = atoi(p + 3);
    else return 0;
    L->status = n;
    const char *q = strchr(p, '|');
    if (!q) return 0;
    L->sec = atof(q + 1);
    q = strchr(q + 1, '|');
    if (!q) return 0;
    q++;
    L->ends = xmalloc(sizeof(Board) * (size_t)(n ? n : 1));
    for (int i = 0; i < n; i++) {
        while (*q == ' ' || *q == ';') q++;
        const char *e = parse_board(q, &L->ends[i]);
        if (!e) return 0;
        q = e;
    }
    L->ne = n;
    return 1;
}

static int mode_batch(Opts o) {
    if (!o.i || !o.o) usage();
    double t0 = now(), until = t0 + o.s;
    BSet done, queued;
    bs_init(&done), bs_init(&queued);
    Board *q = NULL;
    size_t nq = 0, capq = 0;
#define QPUSH(bb)                                                                                                      \
    do {                                                                                                               \
        Board cb_ = canon(&(bb));                                                                                      \
        if (bs_add(&queued, &cb_)) {                                                                                   \
            if (nq == capq) capq = capq ? 2 * capq : 1024, q = xrealloc(q, sizeof(Board) * capq);                     \
            q[nq++] = cb_;                                                                                             \
        }                                                                                                              \
    } while (0)
    char *line = xmalloc(1 << 20);
    FILE *f = fopen(o.i, "r");
    if (!f) {
        fprintf(stderr, "cannot read %s\n", o.i);
        return 2;
    }
    while (fgets(line, 1 << 20, f)) {
        Board b;
        if (parse_board(line, &b)) QPUSH(b);
    }
    fclose(f);
    f = fopen(o.o, "r");
    if (f) {
        while (fgets(line, 1 << 20, f)) {
            Line L;
            if (!parse_line(line, &L)) continue;
            Board cb = canon(&L.b);
            bs_add(&done, &cb);
            if (o.q)
                for (int i = 0; i < L.ne; i++) QPUSH(L.ends[i]);
            free(L.ends);
        }
        fclose(f);
    }
    Ctx x;
    ctx_init(&x, o.t);
    FILE *out = fopen(o.o, "a");
    int ran = 0, yes = 0, cuts = 0;
    for (size_t i = 0; i < nq; i++) {
        if (bs_has(&done, &q[i])) continue;
        double t = now();
        if (t > until - 1) break;
        double dl = t + o.x;
        int wall = 0;
        if (dl > until) dl = until, wall = 1;
        G1R g = g1_root(&x, &q[i], o.f, dl);
        if (g.status < 0 && wall) { /* stopped by the call limit: redo on resume */
            fprintf(stderr, "wall limit reached at board %zu\n", i);
            break;
        }
        format_g1(out, &q[i], &g);
        fflush(out);
        bs_add(&done, &q[i]);
        ran++;
        if (g.status < 0) cuts++;
        else if (g.ends.n) {
            yes++;
            if (o.q)
                for (size_t j = 0; j < g.ends.n; j++) QPUSH(g.ends.v[j].b);
        }
        fprintf(stderr, "[%zu/%zu] %s %zu ends %.1f s (filter %llu/%llu)\n", i + 1, nq,
                g.status < 0 ? "CUT" : g.ends.n ? "YES" : "no", g.status < 0 ? 0 : g.ends.n, g.sec,
                (unsigned long long)g.npass, (unsigned long long)g.ntest);
        vfree(&g.ends);
    }
    fclose(out);
    size_t left = 0;
    for (size_t i = 0; i < nq; i++) left += !bs_has(&done, &q[i]);
    printf("batch: %d boards this run (%d YES, %d cut), %zu left in queue, %.0f s\n", ran, yes, cuts, left,
           now() - t0);
    return 0;
}

/* ================================================================ backward: Pred({t, mirror t}) */

/* W(0) = {t, mirror t}; W(mask) = boards B (no full row, below row 20) such that for every kind p
 * of mask some legal move of p from B lands in W(mask - p) (funnelback.c, on the move table and
 * inverse moves of this file). Masks by increasing size; candidates of W(mask) are the inverse
 * moves of one kind p0 (the smallest W(mask - p0)), each confirmed forward for every kind. An
 * empty W(mask) empties every larger mask. Pred = W(all seven kinds). */
typedef struct {
    Board *v;
    size_t n, cap;
    BSet set;
} WSet;

static void ws_add(WSet *s, const Board *b) {
    if (!bs_add(&s->set, b)) return;
    if (s->n == s->cap) s->cap = s->cap ? 2 * s->cap : 64, s->v = xrealloc(s->v, sizeof(Board) * s->cap);
    s->v[s->n++] = *b;
}
static void ws_free(WSet *s) {
    free(s->v), free(s->set.t), free(s->set.u);
    memset(s, 0, sizeof *s);
}

/* 1 exact (Pred in *out, canonical, sorted), 0 cut (time or cap) */
static int pred_exact(const Board *t, double deadline, size_t cap, Vec *out, size_t *maxw) {
    WSet W[128];
    memset(W, 0, sizeof W);
    for (int m = 0; m < 128; m++) bs_init(&W[m].set);
    Board mt = mirror(t);
    ws_add(&W[0], t), ws_add(&W[0], &mt);
    int order[127], no = 0;
    for (int sz = 1; sz <= NK; sz++)
        for (int m = 1; m < 128; m++)
            if (__builtin_popcount(m) == sz) order[no++] = m;
    Board *buf = xmalloc(sizeof(Board) * 512);
    BSet seen;
    bs_init(&seen);
    int ok = 1, empty = 0;
    uint64_t ticks = 0;
    *maxw = 0;
    for (int oi = 0; oi < no && ok && !empty; oi++) {
        int mask = order[oi], p0 = -1;
        size_t best = SIZE_MAX;
        for (int p = 0; p < NK; p++)
            if ((mask >> p & 1) && W[mask ^ (1 << p)].n < best) best = W[mask ^ (1 << p)].n, p0 = p;
        if (!best) {
            empty = 1;
            break;
        }
        free(seen.t), free(seen.u);
        bs_init(&seen);
        const WSet *src = &W[mask ^ (1 << p0)];
        for (size_t i = 0; i < src->n && ok; i++) {
            if ((++ticks & 63) == 0 && now() > deadline) ok = 0;
            int nc = inv_list(&src->v[i], p0, buf, 512);
            for (int c = 0; c < nc; c++) {
                if (!bs_add(&seen, &buf[c])) continue;
                int all = 1;
                for (int p = 0; p < NK && all; p++) {
                    if (p == p0 || !(mask >> p & 1)) continue;
                    const BSet *dst = &W[mask ^ (1 << p)].set;
                    int found = 0;
                    for (int mi = 0; mi < NMOVES[p] && !found; mi++) {
                        Board nb;
                        if (drop(&buf[c], &MOVES[p][mi], &nb)) continue;
                        found = bs_has(dst, &nb);
                    }
                    all = found;
                }
                if (all) ws_add(&W[mask], &buf[c]);
            }
            if (W[mask].n > cap) ok = 0;
        }
        if (W[mask].n > *maxw) *maxw = W[mask].n;
        if (ok && !W[mask].n) empty = 1;
    }
    memset(out, 0, sizeof *out);
    if (ok && !empty)
        for (size_t i = 0; i < W[127].n; i++) {
            Board cb = canon(&W[127].v[i]);
            vpush(out, &cb, bhash(&cb));
        }
    vsortu(out);
    free(buf), free(seen.t), free(seen.u);
    for (int m = 0; m < 128; m++) ws_free(&W[m]);
    return ok;
}

typedef struct {
    pthread_mutex_t mu;
    Board *q;
    size_t nq, capq, next;
    BSet queued, done;
    FILE *out;
    double until, x;
    size_t cap;
    int qmode, ran, yes, cuts, stop;
} BackJob;

static void bj_push(BackJob *j, const Board *b) {
    Board cb = canon(b);
    if (!bs_add(&j->queued, &cb)) return;
    if (j->nq == j->capq) j->capq = j->capq ? 2 * j->capq : 1024, j->q = xrealloc(j->q, sizeof(Board) * j->capq);
    j->q[j->nq++] = cb;
}

static void *back_worker(void *arg) {
    BackJob *j = arg;
    for (;;) {
        pthread_mutex_lock(&j->mu);
        Board t;
        int have = 0;
        while (j->next < j->nq && !j->stop) {
            t = j->q[j->next++];
            if (!bs_has(&j->done, &t)) {
                have = 1;
                break;
            }
        }
        pthread_mutex_unlock(&j->mu);
        if (!have) break;
        double t0 = now(), dl = t0 + j->x;
        int wall = 0;
        if (dl > j->until) dl = j->until, wall = 1;
        if (t0 > j->until - 1) break;
        Vec P;
        size_t maxw = 0;
        int ok = pred_exact(&t, dl, j->cap, &P, &maxw);
        pthread_mutex_lock(&j->mu);
        if (!ok && wall && now() >= j->until) { /* the call limit: redo on resume */
            j->stop = 1;
            pthread_mutex_unlock(&j->mu);
            vfree(&P);
            break;
        }
        bs_add(&j->done, &t);
        print_board(j->out, &t);
        if (!ok) fprintf(j->out, " | pcut | %.1f s | maxW %zu\n", now() - t0, maxw), j->cuts++;
        else {
            fprintf(j->out, " | pred %zu | %.1f s | ", P.n, now() - t0);
            for (size_t i = 0; i < P.n; i++) {
                if (i) fputs("; ", j->out);
                print_board(j->out, &P.v[i].b);
            }
            fputc('\n', j->out);
            if (P.n) j->yes++;
            if (j->qmode)
                for (size_t i = 0; i < P.n; i++)
                    if (edge_ok(&P.v[i].b, &t) && cells(&P.v[i].b) <= WMAX) bj_push(j, &P.v[i].b);
        }
        fflush(j->out);
        j->ran++;
        pthread_mutex_unlock(&j->mu);
        vfree(&P);
    }
    return NULL;
}

static int mode_back(Opts o) {
    if (!o.i || !o.o) usage();
    BackJob j;
    memset(&j, 0, sizeof j);
    pthread_mutex_init(&j.mu, NULL);
    bs_init(&j.queued), bs_init(&j.done);
    j.until = now() + o.s, j.x = o.x, j.cap = o.cap ? o.cap : 4000000, j.qmode = o.q;
    char *line = xmalloc(1 << 22);
    FILE *f = fopen(o.i, "r");
    if (!f) usage();
    while (fgets(line, 1 << 22, f)) {
        Board b;
        if (parse_board(line, &b)) bj_push(&j, &b);
    }
    fclose(f);
    f = fopen(o.o, "r");
    if (f) {
        while (fgets(line, 1 << 22, f)) {
            Line L;
            if (!parse_line(line, &L)) continue;
            Board cb = canon(&L.b);
            bs_add(&j.done, &cb);
            if (o.q && L.back)
                for (int i = 0; i < L.ne; i++)
                    if (edge_ok(&L.ends[i], &L.b) && cells(&L.ends[i]) <= WMAX) bj_push(&j, &L.ends[i]);
            free(L.ends);
        }
        fclose(f);
    }
    free(line);
    j.out = fopen(o.o, "a");
    pthread_t th[4];
    for (int i = 0; i < o.t; i++) pthread_create(&th[i], NULL, back_worker, &j);
    for (int i = 0; i < o.t; i++) pthread_join(th[i], NULL);
    fclose(j.out);
    size_t left = 0;
    for (size_t i = 0; i < j.nq; i++) left += !bs_has(&j.done, &j.q[i]);
    printf("back: %d targets this run (%d with a predecessor, %d cut), %zu left in queue\n", j.ran, j.yes, j.cuts, left);
    return 0;
}

/* ================================================================ graph */

typedef struct {
    Board b;
    int status;  /* forward: -2 unknown, -1 cut, >= 0 |G1| */
    int pstatus; /* backward: -2 unknown, -1 cut, >= 0 |Pred| */
    int *adj, na, ca;
    int idx, low, onst, comp;
} Node;

static void add_edge(Node *n, int to) {
    for (int i = 0; i < n->na; i++)
        if (n->adj[i] == to) return;
    if (n->na == n->ca) n->ca = n->ca ? 2 * n->ca : 4, n->adj = xrealloc(n->adj, sizeof(int) * (size_t)n->ca);
    n->adj[n->na++] = to;
}

typedef struct {
    Node *v;
    size_t n, cap;
    BSet ids; /* parallel: index lookup by linear probe over v */
    size_t *slot;
} Graph;

static int gr_find(Graph *g, const Board *cb) {
    /* hash index into v: slot table sized like ids */
    size_t cap = g->ids.cap;
    size_t i = bhash(cb) & (cap - 1);
    while (g->ids.u[i]) {
        if (!bcmp(&g->ids.t[i], cb)) return (int)g->slot[i];
        i = (i + 1) & (cap - 1);
    }
    return -1;
}
static void gr_rehash(Graph *g) {
    size_t cap = 1024;
    while (cap < 4 * (g->n + 1)) cap *= 2;
    free(g->ids.t), free(g->ids.u), free(g->slot);
    g->ids.cap = cap, g->ids.n = 0;
    g->ids.t = xmalloc(sizeof(Board) * cap);
    g->ids.u = calloc(cap, 1);
    g->slot = xmalloc(sizeof(size_t) * cap);
    for (size_t k = 0; k < g->n; k++) {
        size_t i = bhash(&g->v[k].b) & (cap - 1);
        while (g->ids.u[i]) i = (i + 1) & (cap - 1);
        g->ids.u[i] = 1, g->ids.t[i] = g->v[k].b, g->slot[i] = k, g->ids.n++;
    }
}
static int gr_node(Graph *g, const Board *b) {
    Board cb = canon(b);
    int id = gr_find(g, &cb);
    if (id >= 0) return id;
    if (g->n == g->cap) g->cap = g->cap ? 2 * g->cap : 1024, g->v = xrealloc(g->v, sizeof(Node) * g->cap);
    Node *n = &g->v[g->n];
    memset(n, 0, sizeof *n);
    n->b = cb, n->status = -2, n->pstatus = -2, n->idx = -1;
    g->n++;
    if (4 * g->n > g->ids.cap) gr_rehash(g);
    else {
        size_t cap = g->ids.cap, i = bhash(&cb) & (cap - 1);
        while (g->ids.u[i]) i = (i + 1) & (cap - 1);
        g->ids.u[i] = 1, g->ids.t[i] = cb, g->slot[i] = g->n - 1, g->ids.n++;
    }
    return (int)g->n - 1;
}

static void load_graph(Graph *g, const char *files) {
    char *list = strdup(files), *save = NULL, *line = xmalloc(1 << 20);
    for (char *fn = strtok_r(list, ",", &save); fn; fn = strtok_r(NULL, ",", &save)) {
        FILE *f = fopen(fn, "r");
        if (!f) {
            fprintf(stderr, "cannot read %s\n", fn);
            continue;
        }
        while (fgets(line, 1 << 20, f)) {
            Line L;
            if (!parse_line(line, &L)) continue;
            int id = gr_node(g, &L.b);
            int *st = L.back ? &g->v[id].pstatus : &g->v[id].status;
            if (*st >= 0) { /* already exact */
                free(L.ends);
                continue;
            }
            *st = L.status;
            int kept = 0;
            for (int i = 0; i < L.ne; i++) {
                if (L.back ? !edge_ok(&L.ends[i], &L.b) || cells(&L.ends[i]) > WMAX
                           : !edge_ok(&L.b, &L.ends[i]) || cells(&L.ends[i]) > WMAX)
                    continue;
                kept++;
                int e = gr_node(g, &L.ends[i]);
                if (L.back) add_edge(&g->v[e], id);
                else add_edge(&g->v[id], e);
            }
            *st = L.status < 0 ? L.status : kept;
            free(L.ends);
        }
        fclose(f);
    }
    free(list), free(line);
}

static int TIDX, *TST, TSP, NCOMP;
static void tarjan(Graph *g, int v) {
    Node *n = &g->v[v];
    n->idx = n->low = TIDX++;
    TST[TSP++] = v, n->onst = 1;
    for (int i = 0; i < n->na; i++) {
        int w = n->adj[i];
        if (g->v[w].idx < 0) {
            tarjan(g, w);
            if (g->v[w].low < g->v[v].low) g->v[v].low = g->v[w].low;
        } else if (g->v[w].onst && g->v[w].idx < g->v[v].low)
            g->v[v].low = g->v[w].idx;
    }
    if (g->v[v].low == g->v[v].idx) {
        int w;
        do {
            w = TST[--TSP];
            g->v[w].onst = 0, g->v[w].comp = NCOMP;
        } while (w != v);
        NCOMP++;
    }
}

static int mode_graph(Opts o) {
    if (!o.i) usage();
    Graph g;
    memset(&g, 0, sizeof g);
    gr_rehash(&g);
    load_graph(&g, o.i);
    int nyes = 0, nno = 0, ncut = 0, nunk = 0;
    long sumg = 0;
    int dhist[16] = {0}; /* cell change (+28 - 10c): index c */
    for (size_t i = 0; i < g.n; i++) {
        Node *n = &g.v[i];
        if (n->status == -2) nunk++;
        else if (n->status == -1) ncut++;
        else if (n->status == 0) nno++;
        else nyes++, sumg += n->status;
        for (int j = 0; j < n->na; j++) { /* every known edge, forward or backward */
            int c = (cells(&n->b) + 28 - cells(&g.v[n->adj[j]].b)) / 10;
            if (c >= 0 && c < 16) dhist[c]++;
        }
    }
    /* end boards of YES boards: exact status share */
    BSet ends;
    bs_init(&ends);
    int e_yes = 0, e_no = 0, e_cut = 0, e_unk = 0;
    for (size_t i = 0; i < g.n; i++) {
        Node *n = &g.v[i];
        if (n->status <= 0) continue;
        for (int j = 0; j < n->na; j++) {
            Node *m = &g.v[n->adj[j]];
            if (!bs_add(&ends, &m->b)) continue;
            if (m->status == -2) e_unk++;
            else if (m->status == -1) e_cut++;
            else if (m->status == 0) e_no++;
            else e_yes++;
        }
    }
    double mean = nyes ? (double)sumg / nyes : 0, share = (e_yes + e_no) ? (double)e_yes / (e_yes + e_no) : 0;
    printf("boards %zu: YES %d, NO %d, CUT %d, no result %d\n", g.n, nyes, nno, ncut, nunk);
    printf("mean |G1| over YES boards %.3f (%ld edges)\n", mean, sumg);
    printf("distinct end boards %zu: YES %d, NO %d, CUT %d, no result %d; share YES among exact %.4f\n", ends.n,
           e_yes, e_no, e_cut, e_unk, share);
    printf("product mean*share %.4f\n", mean * share);
    printf("cell change per known edge:");
    for (int c = 0; c < 16; c++)
        if (dhist[c]) printf(" %+d x%d", 28 - 10 * c, dhist[c]);
    printf("\n");
    /* backward: targets with an exact Pred, and their predecessors */
    {
        int pyes = 0, pno = 0, pcut = 0;
        long sump = 0;
        BSet pr;
        bs_init(&pr);
        int q_yes = 0, q_no = 0, q_cut = 0, q_unk = 0;
        for (size_t i = 0; i < g.n; i++) {
            Node *n = &g.v[i];
            if (n->pstatus == -1) pcut++;
            else if (n->pstatus == 0) pno++;
            else if (n->pstatus > 0) pyes++, sump += n->pstatus;
        }
        for (size_t i = 0; i < g.n; i++) { /* predecessors of targets with an exact non-empty Pred */
            Node *n = &g.v[i];
            int pred_of_yes = 0;
            for (int j = 0; j < n->na && !pred_of_yes; j++) pred_of_yes = g.v[n->adj[j]].pstatus > 0;
            if (!pred_of_yes || !bs_add(&pr, &n->b)) continue;
            if (n->pstatus == -2) q_unk++;
            else if (n->pstatus == -1) q_cut++;
            else if (n->pstatus == 0) q_no++;
            else q_yes++;
        }
        double pmean = pyes ? (double)sump / pyes : 0, pshare = (q_yes + q_no) ? (double)q_yes / (q_yes + q_no) : 0;
        printf("backward: targets YES %d, NO %d, CUT %d; mean |Pred| over YES %.3f\n", pyes, pno, pcut, pmean);
        printf("backward: distinct predecessors %zu: YES %d, NO %d, CUT %d, no result %d; share YES among exact %.4f; "
               "product %.4f\n",
               pr.n, q_yes, q_no, q_cut, q_unk, pshare, pmean * pshare);
    }
    /* SCCs */
    TST = xmalloc(sizeof(int) * (g.n + 1));
    TIDX = TSP = NCOMP = 0;
    for (size_t i = 0; i < g.n; i++)
        if (g.v[i].idx < 0) tarjan(&g, (int)i);
    int *csize = calloc((size_t)NCOMP, sizeof(int));
    for (size_t i = 0; i < g.n; i++) csize[g.v[i].comp]++;
    int nontriv = 0;
    FILE *fam = o.o ? fopen(o.o, "w") : NULL;
    for (int c = 0; c < NCOMP; c++) {
        int self = 0;
        if (csize[c] == 1)
            for (size_t i = 0; i < g.n; i++)
                if (g.v[i].comp == c)
                    for (int j = 0; j < g.v[i].na; j++) self |= g.v[i].adj[j] == (int)i;
        if (csize[c] < 2 && !self) continue;
        nontriv++;
        printf("strongly connected part %d: %d boards\n", c, csize[c]);
        /* one cycle: walk inside the part until a board repeats */
        int start = -1;
        for (size_t i = 0; i < g.n && start < 0; i++)
            if (g.v[i].comp == c) start = (int)i;
        int *pos = xmalloc(sizeof(int) * g.n), *path = xmalloc(sizeof(int) * (g.n + 1)), len = 0;
        for (size_t i = 0; i < g.n; i++) pos[i] = -1;
        int v = start;
        while (pos[v] < 0) {
            pos[v] = len, path[len++] = v;
            int nx = -1;
            for (int j = 0; j < g.v[v].na && nx < 0; j++)
                if (g.v[g.v[v].adj[j]].comp == c) nx = g.v[v].adj[j];
            v = nx;
        }
        printf("cycle of %d:", len - pos[v]);
        for (int i = pos[v]; i < len; i++) {
            int a = path[i], b = i + 1 < len ? path[i + 1] : v;
            printf(" %d", cells(&g.v[a].b));
            if (fam) {
                print_board(fam, &g.v[a].b);
                fputs(" | ok 1 | ", fam);
                /* the end board as found (canonical) */
                print_board(fam, &g.v[b].b);
                fputc('\n', fam);
            }
        }
        printf(" (cells)\n");
        free(pos), free(path);
    }
    printf("non-trivial strongly connected parts: %d\n", nontriv);
    if (fam) fclose(fam);
    return 0;
}

/* ================================================================ pairs */

static int mode_pairs(Opts o) {
    if (!o.i || !o.g) usage();
    Graph g;
    memset(&g, 0, sizeof g);
    gr_rehash(&g);
    load_graph(&g, o.g);
    FILE *f = fopen(o.i, "r");
    if (!f) usage();
    char line[4096];
    int npair = 0, undec = 0, anyempty = 0, bothyes = 0, common = 0;
    while (fgets(line, sizeof line, f)) {
        Board a, b;
        const char *p = parse_board(line, &a);
        if (!p) continue;
        while (*p == ';' || *p == ' ') p++;
        if (!parse_board(p, &b)) continue;
        npair++;
        int ia = gr_find(&g, &(Board){0}) * 0 + -1, ib = -1;
        Board ca = canon(&a), cb = canon(&b);
        ia = gr_find(&g, &ca), ib = gr_find(&g, &cb);
        int sa = ia >= 0 ? g.v[ia].status : -2, sb = ib >= 0 ? g.v[ib].status : -2;
        if (sa == 0 || sb == 0) {
            anyempty++;
            continue;
        }
        if (sa < 0 || sb < 0) {
            undec++;
            continue;
        }
        bothyes++;
        int nc = 0;
        for (int i = 0; i < g.v[ia].na; i++)
            for (int j = 0; j < g.v[ib].na; j++) nc += g.v[ia].adj[i] == g.v[ib].adj[j];
        if (nc) {
            common++;
            printf("common %d: ", nc);
            print_board(stdout, &ca);
            fputs(" ; ", stdout);
            print_board(stdout, &cb);
            putchar('\n');
        }
    }
    fclose(f);
    printf("pairs %d: decided %d (some G1 empty %d, both non-empty %d, common end board %d), undecided %d\n",
           npair, npair - undec, anyempty, bothyes, common, undec);
    return 0;
}

int main(int argc, char **argv) {
    build_moves();
    build_check_pieces();
    if (argc < 2) usage();
    const char *mode = argv[1];
    Opts o = parse_opts(argc, argv, 2);
    if (!strcmp(mode, "g1")) return mode_g1(o);
    if (!strcmp(mode, "prof")) return mode_prof(o);
    if (!strcmp(mode, "batch")) return mode_batch(o);
    if (!strcmp(mode, "graph")) return mode_graph(o);
    if (!strcmp(mode, "pairs")) return mode_pairs(o);
    if (!strcmp(mode, "back")) return mode_back(o);
    usage();
    return 2;
}
