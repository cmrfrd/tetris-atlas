/*
 * width.c: how narrow can one bag be made? The width of a bag-boundary board.
 *
 * The width of a board b is the least m such that the player has a one-bag strategy from
 * (b, all seven kinds left) -- a legal non-losing hard drop at every reveal, for every one of
 * the 5,040 orders, seeing only the current piece and the kinds left -- whose end boards over
 * all orders form a set of at most m boards, a board and its left-right mirror counted as one.
 * The real game: 20 rows, 10 columns, any holes, no cap of any kind.
 *
 * Build (from the repository root):
 *   cc -O3 -march=native -std=c11 -pthread proofs-bend/search-c/width.c -o artifacts/worker-2/width/bin/width
 *
 * Modes:
 *   width xtest [N]                      the two engines of this file agree on N random drops
 *   width xcmp QUERIES < RUST_OUTPUT     the Game.bend engine against crates/tetris-game
 *                                        (queries from `verify_family xgen`, output of the
 *                                        drop_sets example)
 *   width solve -b "c0 .. c9" [-m M] [-s SEC] [-r SEED] [-o PREFIX]
 *                                        exact width-1 decision, then a witness search for a
 *                                        small end set (upper bound), then `check` on it
 *   width check -b "c0 .. c9" -e ENDS    independent forward check: every order can be forced
 *                                        into the boards of ENDS ("c0 .. c9; c0 .. c9; ...")
 *   width batch -i LIST -o OUT [-t THREADS] [-s SEC] [-x SEC1] [-m M]
 *                                        every board of LIST (one per line); one result line per
 *                                        board appended to OUT; boards already in OUT are skipped
 *                                        (resume). -s is the wall limit of the whole call, -x the
 *                                        limit of each width-1 decision, -m stops the witness
 *                                        search at an end set of size M or less.
 *
 *   width close -i LIST [-o OUT]         the greatest subset X of LIST whose every board is
 *                                        forced into X in one bag (exact force; any strategy),
 *                                        each survivor then confirmed by the checker
 *   width g1par -b "c0 .. c9" -o DIR     the exact width-1 decision split over workers and
 *                                        resumable (finished parts are files in DIR)
 *
 * Board text: ten column words, bit r of word c is the cell in row r (0 = floor) of column c.
 *
 * The engine (`drop`) is built from the shape constants of proofs-bend/Tetris/Game.bend: the
 * high nibble of a column word holds the piece cells of that column, the low two bits the row of
 * its lowest cell; the piece falls until its lowest cell in some column rests on that column's
 * top (Game.distance / place_window), full rows are removed lowest first (Game.clear), and the
 * move loses when a cell is left at row 20 or above (Game.is_lost). Moves: every distinct
 * rotation at every column where it fits (Game.play_shape), 162 in all. The checker uses a
 * second engine built from the seven cell sets by quarter turns (as verify_family.c); `xtest`
 * compares the two.
 *
 * Methods.
 *
 *   reach(B, k, t): a necessary condition for a state with board B and k pieces still to come in
 *   the bag to end on t. Let c = (cells(B) + 4k - cells(t)) / 10, which must be a whole number
 *   >= 0 (the clears of the rest of the bag). Cells are only added and whole rows only removed,
 *   and the rows below B's top are B's own rows, so some set D of at most c rows of B is cleared
 *   and every other row of B survives in order: B with the rows D removed (B') lies inside t row
 *   by row. A cell of t that is not in B' must be filled later, so it may not lie under a
 *   surviving cell of B' in its column (a hard drop cannot reach under a filled cell). reach
 *   tries every D (rows of B in order, keep or remove) with these two tests, and a third: a
 *   removed row must become full, so none of its empty cells may lie under a surviving cell of
 *   its column. t or its mirror.
 *
 *   force(B, S, A): the exact AND-OR search "every order of the kinds S can be forced into A":
 *   for each kind of S some move whose successor is forced. Pruned by reach (sound), memoised
 *   on (B, S); A is a list of end boards (mirror classes).
 *
 *   G(B, S, A, C): the set of boards t (of C, or of all boards when C is "all") such that the
 *   state is forced into A + {t}. Exact: at the last piece the end boards themselves; for a kind
 *   the union over its moves; over the kinds of S the intersection, each later kind searched
 *   only for the boards still left (C shrinks as it goes). "all" when the state is forced into
 *   A already. G(root, {}, all) is the exact set of boards of width one: the width-1 decision.
 *   Its cost is about one full order of the bag (the first kind searched at each node has no
 *   constraint yet); the rest is constrained by the boards found.
 *
 *   Witness search (upper bounds): grow a strategy depth first, keeping the set T of end boards
 *   used. At a reveal: a move whose successor is forced into T if one exists; else, when at most
 *   LOOK pieces are left after the move, the exact G of each move and the best board of the
 *   union (fewest holes, lowest); else a move by a board score, then recurse. Then shrink: drop
 *   every board of T whose removal keeps the root forced (force, exact), and try swaps: remove
 *   two boards and ask G(root, rest, all) for one board that replaces both (exact). Restarts
 *   with random tie breaks; the smallest set is kept. Every end set reported has passed force
 *   and the independent `check`.
 *
 * What is exact. "width 1: no" is exact (G at the root is empty, uncapped game). A witness of
 * size m is exact as an upper bound (width <= m). Above one, the search for the least m is a
 * heuristic: a set of size m found and no witness of size m - 1 found says only lb <= width <= m,
 * with lb = 2 after an exact width-1 "no". Nothing in this file caps heights or holes.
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
static const int FACTS[8] = {1, 1, 2, 6, 24, 120, 720, 5040};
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
/* lower is better: holes, then height, then roughness */
static int bscore(const Board *b) {
    int h[COLS], bump = 0, mx = 0;
    for (int i = 0; i < COLS; i++) h[i] = colh(b->c[i]), mx = h[i] > mx ? h[i] : mx;
    for (int i = 1; i < COLS; i++) bump += abs(h[i] - h[i - 1]);
    return 40 * holes(b) + 6 * mx + 2 * bump;
}

static void print_board(FILE *f, const Board *b) {
    for (int i = 0; i < COLS; i++) fprintf(f, i ? " %u" : "%u", b->c[i]);
}
static int sprint_board(char *s, const Board *b) {
    int n = 0;
    for (int i = 0; i < COLS; i++) n += sprintf(s + n, i ? " %u" : "%u", b->c[i]);
    return n;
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

/* ================================================================ worker state */

enum { MAXA = 512 };

typedef struct {
    Board b, m; /* class representative (canonical) and its mirror */
    int cells;
} ABoard;

typedef struct {
    Board b;
    uint32_t epoch;
    uint8_t S, res, used;
} MemoE;

typedef struct {
    Board b;
    uint32_t epoch;
    uint16_t val;
    uint8_t S, used;
} MemoC;

typedef struct {
    /* end set A */
    ABoard A[MAXA];
    int na;
    uint32_t epoch, base; /* force memo: entries of `epoch` valid; true entries valid from `base` */
    MemoE *memo;
    size_t memocap;
    HSet hs;
    double deadline;
    int cut;
    uint64_t nodes, gnodes;
    uint64_t rng;
    int look, overflow;
    MemoC *cmemo;
    int verbose;
} W;

static void w_init(W *w, size_t memobits) {
    memset(w, 0, sizeof *w);
    w->memocap = (size_t)1 << memobits;
    w->memo = calloc(w->memocap, sizeof(MemoE));
    if (!w->memo) {
        fprintf(stderr, "out of memory (memo)\n");
        exit(2);
    }
    w->cmemo = NULL;
    hs_init(&w->hs, 4096);
    w->epoch = w->base = 1;
    w->deadline = 1e300;
    w->rng = 0x1234567ull;
    w->look = 3;
}
static void w_free(W *w) {
    free(w->memo);
    free(w->cmemo);
    free(w->hs.t);
    free(w->hs.used);
}
static inline uint64_t rnd(W *w) {
    w->rng ^= w->rng << 13, w->rng ^= w->rng >> 7, w->rng ^= w->rng << 17;
    return w->rng;
}
static inline int timeup(W *w) {
    if (w->cut) return 1;
    if ((++w->nodes & 1023) == 0 && now() > w->deadline) w->cut = 1;
    return w->cut;
}

static int a_find(const W *w, const Board *cb) {
    for (int i = 0; i < w->na; i++)
        if (!bcmp(&w->A[i].b, cb)) return i;
    return -1;
}
/* A only grows: true memo entries stay valid */
static void a_add(W *w, const Board *b) {
    Board cb = canon(b);
    if (a_find(w, &cb) >= 0) return;
    if (w->na == MAXA) { /* too wide for this search: give up this attempt */
        w->cut = 1, w->overflow = 1;
        return;
    }
    ABoard *a = &w->A[w->na++];
    a->b = cb, a->m = mirror(&cb), a->cells = cells(&cb);
    w->epoch++;
}
/* A replaced by an arbitrary list: every memo entry is stale */
static void a_set(W *w, const Board *list, int n) {
    w->na = 0;
    for (int i = 0; i < n; i++) a_add(w, &list[i]);
    w->epoch++;
    w->base = w->epoch;
}

/* ================================================================ force */

static int force_rec(W *w, const Board *B, unsigned S, const uint16_t *al, int an) {
    if (!S) {
        Board cb = canon(B);
        return a_find(w, &cb) >= 0;
    }
    if (timeup(w)) return 0;
    int k = __builtin_popcount(S);
    SrcB src;
    prep_src(&src, B);
    uint16_t nl[MAXA];
    int nn = 0;
    for (int q = 0; q < an; q++) {
        int i = al[q];
        if (reach(&src, k, &w->A[i].b, &w->A[i].m, w->A[i].cells)) nl[nn++] = (uint16_t)i;
    }
    if (!nn) return 0;
    uint64_t h = bhash(B) ^ (S * 0x9E3779B97F4A7C15ull);
    MemoE *e = &w->memo[h & (w->memocap - 1)];
    if (e->used && e->S == S && !bcmp(&e->b, B) &&
        (e->epoch == w->epoch || (e->res && e->epoch >= w->base)))
        return e->res;
    int res = 1;
    for (int p = 0; p < NK && res; p++) {
        if (!(S >> p & 1)) continue;
        int ok = 0;
        for (int mi = 0; mi < NMOVES[p] && !ok; mi++) {
            Board nb;
            if (drop(B, &MOVES[p][mi], &nb)) continue;
            ok = force_rec(w, &nb, S & ~(1u << p), nl, nn);
        }
        if (!ok) res = 0;
    }
    if (w->cut) return 0;
    e->used = 1, e->S = (uint8_t)S, e->b = *B, e->res = (uint8_t)res, e->epoch = w->epoch;
    return res;
}
static int force(W *w, const Board *B, unsigned S) {
    if (!w->na) return 0;
    uint16_t al[MAXA];
    for (int i = 0; i < w->na; i++) al[i] = (uint16_t)i;
    return force_rec(w, B, S, al, w->na);
}

/* strategy table of a forced state: one line per (board, kinds left, kind) reached */
typedef struct {
    Board b;
    uint8_t S;
} Seen;
static void strat_rec(W *w, const Board *B, unsigned S, FILE *f, Vec *seen, uint64_t *lines) {
    if (!S) return;
    uint64_t h = bhash(B) ^ (S * 0x9E3779B97F4A7C15ull);
    Board key = *B;
    key.c[0] ^= S << 24; /* boards stay below bit 20: tag the kinds left into a spare bit range */
    if (vhas(seen, &key, h)) return;
    vpush(seen, &key, h);
    vsortu(seen);
    for (int p = 0; p < NK; p++) {
        if (!(S >> p & 1)) continue;
        for (int mi = 0; mi < NMOVES[p]; mi++) {
            Board nb;
            if (drop(B, &MOVES[p][mi], &nb)) continue;
            if (force(w, &nb, S & ~(1u << p))) {
                const Move *m = &MOVES[p][mi];
                print_board(f, B);
                fprintf(f, " | %u | %c | R%d %d\n", S, KNAME[p], m->rot * 90, m->col);
                (*lines)++;
                strat_rec(w, &nb, S & ~(1u << p), f, seen, lines);
                break;
            }
        }
    }
}

/* ================================================================ G: boards t with state forced into A + {t} */

typedef struct {
    int all; /* the result is the whole input set C (or every board when C is NULL) */
    Vec v;
} Res;

/* the last two pieces, no constraint, A empty: (a then b) intersect (b then a) */
static Res g_last2_free(W *w, const Board *B, unsigned S) {
    Res r = {0, {0}};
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
            if (tag && *tag == 1) *tag = 2, vpush(&r.v, &cb, h);
        }
    }
    w->gnodes += (uint64_t)NMOVES[p] * NMOVES[q] * 2;
    vsortu(&r.v);
    return r;
}

static Res G(W *w, const Board *B, unsigned S, const Vec *C) {
    Res r = {0, {0}};
    if (timeup(w)) return r;
    int k = __builtin_popcount(S);
    if (k == 0) {
        Board cb = canon(B);
        if (a_find(w, &cb) >= 0) {
            r.all = 1;
            return r;
        }
        uint64_t h = bhash(&cb);
        if (!C || vhas(C, &cb, h)) vpush(&r.v, &cb, h);
        return r;
    }
    if (w->na && force(w, B, S)) {
        r.all = 1;
        return r;
    }
    if (w->cut) return r;
    if (k == 2 && !C && !w->na) return g_last2_free(w, B, S);
    Vec filt = {0};
    const Vec *cur = C;
    int owned = 0, replaced = 0;
    if (C && k >= 3) {
        SrcB src;
        prep_src(&src, B);
        for (size_t i = 0; i < C->n; i++) {
            Board m = mirror(&C->v[i].b);
            if (reach(&src, k, &C->v[i].b, &m, cells(&C->v[i].b))) vpush(&filt, &C->v[i].b, C->v[i].h);
        }
        if (!filt.n) {
            vfree(&filt);
            return r;
        }
        cur = &filt, owned = 1;
    }
    for (int p = 0; p < NK; p++) {
        if (!(S >> p & 1)) continue;
        Vec R = {0};
        int allp = 0;
        for (int mi = 0; mi < NMOVES[p]; mi++) {
            Board nb;
            if (drop(B, &MOVES[p][mi], &nb)) continue;
            w->gnodes++;
            if (k == 1) { /* the end board itself */
                Board cb = canon(&nb);
                if (w->na && a_find(w, &cb) >= 0) {
                    allp = 1;
                    break;
                }
                uint64_t h = bhash(&cb);
                if (!cur || vhas(cur, &cb, h)) vpush(&R, &cb, h);
                continue;
            }
            Res cr = G(w, &nb, S & ~(1u << p), cur);
            if (w->cut) {
                vfree(&cr.v), vfree(&R);
                if (owned) vfree(&filt);
                return r;
            }
            if (cr.all) {
                vfree(&cr.v);
                allp = 1;
                break;
            }
            for (size_t i = 0; i < cr.v.n; i++) vpush(&R, &cr.v.v[i].b, cr.v.v[i].h);
            vfree(&cr.v);
        }
        if (allp) {
            vfree(&R);
            continue;
        }
        vsortu(&R);
        if (owned) vfree(&filt);
        filt = R, cur = &filt, owned = 1, replaced = 1;
        if (!R.n) {
            vfree(&filt);
            return r;
        }
    }
    if (!replaced && cur == C) {
        r.all = 1;
        return r;
    }
    r.v = filt; /* owned */
    return r;
}

/* ================================================================ witness search */

/* grow the end set so that (B, S) is forced; returns 0 if some reveal has no non-losing move */
static int grow(W *w, const Board *B, unsigned S) {
    if (!S) {
        a_add(w, B);
        return 1;
    }
    if (force(w, B, S)) return 1;
    if (w->cut) return 0;
    int k = __builtin_popcount(S);
    int order[NK], no = 0;
    for (int p = 0; p < NK; p++)
        if (S >> p & 1) order[no++] = p;
    for (int i = no - 1; i > 0; i--) { /* random kind order */
        int j = (int)(rnd(w) % (uint64_t)(i + 1));
        int t = order[i];
        order[i] = order[j], order[j] = t;
    }
    for (int oi = 0; oi < no; oi++) {
        int p = order[oi];
        unsigned S2 = S & ~(1u << p);
        if (getenv("WDEBUG") && k >= 6)
            fprintf(stderr, "  grow k=%d kind %c: %d end boards, %llu nodes\n", k, KNAME[p], w->na,
                    (unsigned long long)w->nodes);
        Board nb[40];
        int ok[40], n = NMOVES[p], any = 0, done = 0;
        for (int mi = 0; mi < n; mi++) {
            ok[mi] = !drop(B, &MOVES[p][mi], &nb[mi]);
            any |= ok[mi];
        }
        if (!any) return 0;
        for (int mi = 0; mi < n && !done; mi++)
            if (ok[mi] && force(w, &nb[mi], S2)) done = 1;
        if (w->cut) return 0;
        if (done) continue;
        if (k - 1 <= w->look) {
            /* exact: the best single new end board over all moves */
            int best = -1, bestsc = 1 << 30;
            Board bestt;
            for (int mi = 0; mi < n; mi++) {
                if (!ok[mi]) continue;
                Res g = G(w, &nb[mi], S2, NULL);
                if (w->cut) {
                    vfree(&g.v);
                    return 0;
                }
                for (size_t i = 0; i < g.v.n; i++) {
                    int sc = bscore(&g.v.v[i].b) * 16 + (int)(rnd(w) & 15);
                    if (sc < bestsc) bestsc = sc, best = mi, bestt = g.v.v[i].b;
                }
                vfree(&g.v);
            }
            if (best >= 0) {
                a_add(w, &bestt);
                continue;
            }
        }
        /* no single board closes it: a move by board score, then recurse */
        int idx[40], m = 0;
        long sc[40];
        for (int mi = 0; mi < n; mi++)
            if (ok[mi]) {
                int compat = 0;
                SrcB src;
                prep_src(&src, &nb[mi]);
                for (int a = 0; a < w->na; a++)
                    compat += reach(&src, k - 1, &w->A[a].b, &w->A[a].m, w->A[a].cells);
                sc[mi] = (long)bscore(&nb[mi]) * 64 - 200L * compat + (long)(rnd(w) % 48);
                idx[m++] = mi;
            }
        for (int i = 1; i < m; i++)
            for (int j = i; j > 0 && sc[idx[j - 1]] > sc[idx[j]]; j--) {
                int t = idx[j];
                idx[j] = idx[j - 1], idx[j - 1] = t;
            }
        int placed = 0;
        for (int i = 0; i < m && !placed; i++) {
            if (grow(w, &nb[idx[i]], S2)) placed = 1;
            if (w->cut) return 0;
        }
        if (!placed) return 0;
    }
    return 1;
}

/* drop every board whose removal keeps the root forced */
static void shrink(W *w, const Board *root) {
    for (int i = w->na - 1; i >= 0; i--) {
        Board keep[MAXA];
        int n = 0;
        for (int j = 0; j < w->na; j++)
            if (j != i) keep[n++] = w->A[j].b;
        Board all[MAXA];
        int na = w->na;
        for (int j = 0; j < na; j++) all[j] = w->A[j].b;
        a_set(w, keep, n);
        if (!force(w, root, FULLMASK)) a_set(w, all, na);
        if (w->cut) {
            a_set(w, all, na);
            return;
        }
    }
}

/* remove two boards, ask G for one board that replaces both; repeat while it helps */
static int swap2(W *w, const Board *root, double until) {
    int improved = 0;
again:
    for (int i = 0; i < w->na; i++)
        for (int j = i + 1; j < w->na; j++) {
            if (now() > until || w->cut) return improved;
            Board keep[MAXA], all[MAXA];
            int n = 0, na = w->na;
            for (int q = 0; q < na; q++) {
                all[q] = w->A[q].b;
                if (q != i && q != j) keep[n++] = w->A[q].b;
            }
            a_set(w, keep, n);
            double save = w->deadline;
            if (until < w->deadline) w->deadline = until;
            Res g = G(w, root, FULLMASK, NULL);
            int cut = w->cut;
            w->deadline = save;
            if (cut) {
                w->cut = now() > save;
                vfree(&g.v);
                a_set(w, all, na);
                return improved;
            }
            if (g.all) { /* both were removable */
                vfree(&g.v);
                improved = 1;
                goto again;
            }
            if (g.v.n) {
                int best = 0;
                for (size_t q = 1; q < g.v.n; q++)
                    if (bscore(&g.v.v[q].b) < bscore(&g.v.v[best].b)) best = (int)q;
                a_add(w, &g.v.v[best].b);
                w->base = w->epoch; /* conservative */
                vfree(&g.v);
                improved = 1;
                goto again;
            }
            vfree(&g.v);
            a_set(w, all, na);
        }
    return improved;
}


/* ================================================================ bag-state policies */

/* A policy keyed by (kind drawn, kinds left): mv[p][S] is the move of kind p when S (with p in
 * it) is the set of kinds left before the draw. It sees the bag, not the order of the pieces
 * already placed (the five-lane opening is such a policy: it reads one partner bit). Its width
 * is the number of distinct end boards over the 5,040 orders. Simulated annealing over the
 * entries finds narrow policies; the end set found is then handed to the exact force, shrink
 * and swap steps, which may use any strategy. */
typedef struct {
    uint8_t mv[NK][128];
} Policy;

typedef struct {
    Board b;
    uint32_t gen;
    int losses;
    uint8_t S;
} PolMemo;
enum { POLMEMO = 1 << 15 };
static _Thread_local PolMemo *POLM;
static _Thread_local uint32_t POLGEN;

typedef struct {
    int losses;
    HSet *hs;
    int distinct, states, heights;
} PolEval;

/* every order from (B, S) under P; a state (board, kinds left) met again has the same subtree,
 * so its end boards are already counted and its losses are added from the memo */
static int pol_rec(const Policy *P, const Board *B, unsigned S, PolEval *ev) {
    if (!S) {
        Board cb = canon(B);
        if (hs_add(ev->hs, &cb, bhash(&cb), 1)) ev->distinct++, ev->heights += bscore(&cb);
        return 0;
    }
    uint64_t h = bhash(B) ^ (S * 0x9E3779B97F4A7C15ull);
    PolMemo *e = &POLM[h & (POLMEMO - 1)];
    if (e->gen == POLGEN && e->S == S && !bcmp(&e->b, B)) return e->losses;
    int losses = 0;
    ev->states++;
    for (int p = 0; p < NK; p++) {
        if (!(S >> p & 1)) continue;
        Board nb;
        if (drop(B, &MOVES[p][P->mv[p][S]], &nb)) {
            losses += FACTS[__builtin_popcount(S) - 1];
            continue;
        }
        losses += pol_rec(P, &nb, S & ~(1u << p), ev);
    }
    e = &POLM[h & (POLMEMO - 1)];
    e->gen = POLGEN, e->S = (uint8_t)S, e->b = *B, e->losses = losses;
    return losses;
}
static _Thread_local int POLSTATES, POLSCORE;
static double POLW = 0.0005; /* -w: weight of the end boards' score (holes, height, roughness) */
static int pol_eval(W *w, const Policy *P, const Board *root, int *losses) {
    PolEval ev = {0, &w->hs, 0, 0, 0};
    if (w->hs.cap < 16384) {
        free(w->hs.t), free(w->hs.used);
        hs_init(&w->hs, 16384);
    }
    if (!POLM) POLM = calloc(POLMEMO, sizeof(PolMemo));
    POLGEN++;
    hs_clear(&w->hs);
    *losses = pol_rec(P, root, FULLMASK, &ev);
    POLSTATES = ev.states, POLSCORE = ev.heights;
    return ev.distinct;
}
static void pol_ends(W *w, const Policy *P, const Board *root) {
    int l;
    pol_eval(w, P, root, &l);
    Board list[MAXA];
    int n = 0;
    for (size_t i = 0; i < w->hs.cap && n < MAXA; i++)
        if (w->hs.used[i]) list[n++] = w->hs.t[i].b;
    a_set(w, list, n);
}


static double pol_obj(W *w, const Policy *P, const Board *root, int *width) {
    int l, v = pol_eval(w, P, root, &l);
    if (width) *width = l ? (1 << 30) : v;
    return v + 50.0 * l + 0.002 * POLSTATES + POLW * POLSCORE;
}

/* Shared lanes made to converge: for kinds p, q, every (a1, b2, b1, a2) with
 * root + a1 + b2 == root + b1 + a2 (p before q: p plays a1, q then plays b2; q before p: q
 * plays b1, p then plays a2), written into the policy as p split on q and q split on p and
 * scored over all orders; the best change is kept, repeated while it helps. */
static double pol_polish(W *w, const Board *root, Policy *P, double cur, double until) {
    typedef struct {
        uint64_t h;
        Board b;
        uint8_t x, y;
    } Pr;
    Pr *A1 = xmalloc(sizeof(Pr) * 40 * 40), *B1 = xmalloc(sizeof(Pr) * 40 * 40);
    int improved = 1;
    while (improved && now() < until) {
        improved = 0;
        Policy bestP = *P;
        double bestv = cur;
        for (int p = 0; p < NK && now() < until; p++)
            for (int q = p + 1; q < NK; q++) {
                int na = 0, nb = 0;
                for (int a = 0; a < NMOVES[p]; a++) {
                    Board x1;
                    if (drop(root, &MOVES[p][a], &x1)) continue;
                    for (int b = 0; b < NMOVES[q]; b++) {
                        Board x2;
                        if (drop(&x1, &MOVES[q][b], &x2)) continue;
                        A1[na++] = (Pr){bhash(&x2), x2, (uint8_t)a, (uint8_t)b};
                    }
                }
                for (int b = 0; b < NMOVES[q]; b++) {
                    Board x1;
                    if (drop(root, &MOVES[q][b], &x1)) continue;
                    for (int a = 0; a < NMOVES[p]; a++) {
                        Board x2;
                        if (drop(&x1, &MOVES[p][a], &x2)) continue;
                        B1[nb++] = (Pr){bhash(&x2), x2, (uint8_t)b, (uint8_t)a};
                    }
                }
                int tried = 0;
                for (int i = 0; i < na && tried < 4000; i++)
                    for (int j = 0; j < nb && tried < 4000; j++) {
                        if (A1[i].h != B1[j].h || bcmp(&A1[i].b, &B1[j].b)) continue;
                        Policy Q = *P;
                        for (unsigned S = 0; S < 128; S++) {
                            Q.mv[p][S] = (S >> q & 1) ? A1[i].x : B1[j].y;
                            Q.mv[q][S] = (S >> p & 1) ? B1[j].x : A1[i].y;
                        }
                        tried++;
                        double v = pol_obj(w, &Q, root, NULL);
                        if (v < bestv - 1e-9) bestv = v, bestP = Q;
                    }
            }
        if (bestv < cur - 1e-9) *P = bestP, cur = bestv, improved = 1;
    }
    free(A1), free(B1);
    return cur;
}

/* annealing; returns the best width found (losses must be 0), the policy in *best */
static int pol_search(W *w, const Board *root, double until, int target, Policy *best) {
    Policy P;
    int bestv = 1 << 30;
    long iters = 0;
    while (now() < until && bestv > target) {
        /* start: each kind its best-scoring placement on the root, the same for every bag */
        for (int p = 0; p < NK; p++) {
            int pick = (int)(rnd(w) % (uint64_t)NMOVES[p]);
            if (rnd(w) % 2) {
                long bs = 1L << 40;
                for (int mi = 0; mi < NMOVES[p]; mi++) {
                    Board nb;
                    if (drop(root, &MOVES[p][mi], &nb)) continue;
                    long sc = (long)bscore(&nb) * 64 + (long)(rnd(w) % 256);
                    if (sc < bs) bs = sc, pick = mi;
                }
            }
            for (unsigned S = 0; S < 128; S++) P.mv[p][S] = (uint8_t)pick;
        }
        int l, v = pol_eval(w, &P, root, &l);
        double cur = v + 50.0 * l + 0.002 * POLSTATES + POLW * POLSCORE;
        double t0 = now(), span = until - t0;
        if (span > 5) span = 5; /* one annealing run */
        double end = t0 + span;
        double temp = 3.0;
        while (now() < end) {
            for (int rep = 0; rep < 64; rep++, iters++) {
                Policy Q = P;
                int p = (int)(rnd(w) % NK);
                int mvnew = (int)(rnd(w) % (uint64_t)NMOVES[p]);
                int r10 = (int)(rnd(w) % 10);
                int kind = r10 < 3 ? 1 : r10 < 6 ? 4 : r10 < 8 ? 5 : r10 == 8 ? 2 + (int)(rnd(w) % 2) : 0;
                unsigned others = FULLMASK & ~(1u << p);
                if (kind == 5) { /* a shared lane: p split on q and q split on p */
                    int q = (int)(rnd(w) % NK);
                    if (q == p) q = (q + 1) % NK;
                    int m2 = (int)(rnd(w) % (uint64_t)NMOVES[p]);
                    int q1 = (int)(rnd(w) % (uint64_t)NMOVES[q]), q2 = (int)(rnd(w) % (uint64_t)NMOVES[q]);
                    for (unsigned S = 0; S < 128; S++) {
                        Q.mv[p][S] = (uint8_t)((S >> q & 1) ? mvnew : m2);
                        Q.mv[q][S] = (uint8_t)((S >> p & 1) ? q1 : q2);
                    }
                } else if (kind == 0) { /* one bag state */
                    unsigned S = ((unsigned)rnd(w) & others) | (1u << p);
                    Q.mv[p][S] = (uint8_t)mvnew;
                } else if (kind == 1) { /* every bag state */
                    for (unsigned S = 0; S < 128; S++) Q.mv[p][S] = (uint8_t)mvnew;
                } else if (kind == 4) { /* split on partner q: one move with q left, another without */
                    int q = (int)(rnd(w) % NK);
                    if (q == p) q = (q + 1) % NK;
                    int m2 = (int)(rnd(w) % (uint64_t)NMOVES[p]);
                    for (unsigned S = 0; S < 128; S++) Q.mv[p][S] = (uint8_t)((S >> q & 1) ? mvnew : m2);
                } else { /* every bag state with partner q present (kind 2) or absent (kind 3) */
                    int q = (int)(rnd(w) % NK);
                    if (q == p) q = (q + 1) % NK;
                    for (unsigned S = 0; S < 128; S++)
                        if (((S >> q) & 1) == (kind == 2)) Q.mv[p][S] = (uint8_t)mvnew;
                }
                int l2, v2 = pol_eval(w, &Q, root, &l2);
                double nv = v2 + 50.0 * l2 + 0.002 * POLSTATES + POLW * POLSCORE;
                if (nv <= cur || (double)(rnd(w) % 1000000) / 1e6 < __builtin_exp((cur - nv) / temp)) {
                    P = Q, cur = nv;
                    if (!l2 && v2 < bestv) {
                        bestv = v2, *best = P;
                        if (w->verbose) fprintf(stderr, "  policy: width %d after %ld steps\n", v2, iters);
                        if (bestv <= target) break;
                    }
                }
            }
            if (bestv <= target) break;
            double f = (now() - t0) / span;
            if (now() >= end) { /* end of the run: polish shared lanes */
                int pw;
                cur = pol_polish(w, root, &P, cur, until);
                pol_obj(w, &P, root, &pw);
                if (pw < bestv) {
                    bestv = pw, *best = P;
                    if (w->verbose) fprintf(stderr, "  policy: width %d after lane polish\n", pw);
                }
            }
            temp = 3.0 * __builtin_pow(0.01, f);
        }
    }
    return bestv;
}

/* ================================================================ checker (independent) */

/* a second engine: pieces from cell sets by quarter turns, drop by column tops */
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

typedef struct {
    int w1;          /* 1 width one, 0 not (exact), -1 cut */
    double w1_sec;
    uint64_t w1_nodes;
    size_t w1_count; /* boards of width-1 end */
    Board w1_board;
    int ub;          /* size of the best end set found (0: none) */
    Board best[MAXA];
    int nbest;
    int check;       /* 1 ok, 0 fail, -1 cut */
    double ub_sec;
    int restarts;
} Result;

static void solve_board(W *w, const Board *root, double w1_limit, double ub_limit, int target, Result *R,
                        int verbose) {
    memset(R, 0, sizeof *R);
    w->verbose = verbose;
    /* exact width-one decision */
    double t0 = now();
    a_set(w, NULL, 0);
    w->cut = 0, w->deadline = t0 + w1_limit, w->gnodes = 0;
    Res g = G(w, root, FULLMASK, NULL);
    R->w1_sec = now() - t0, R->w1_nodes = w->gnodes;
    if (w->cut) R->w1 = -1;
    else if (g.v.n) {
        R->w1 = 1, R->w1_count = g.v.n;
        int best = 0;
        for (size_t i = 1; i < g.v.n; i++)
            if (bscore(&g.v.v[i].b) < bscore(&g.v.v[best].b)) best = (int)i;
        R->w1_board = g.v.v[best].b;
        R->ub = 1, R->nbest = 1, R->best[0] = R->w1_board;
    } else R->w1 = 0;
    vfree(&g.v);
    if (verbose)
        fprintf(stderr, "width-1: %s (%.1f s, %llu G nodes, %zu boards)\n",
                R->w1 == 1 ? "yes" : R->w1 == 0 ? "no (exact)" : "cut", R->w1_sec,
                (unsigned long long)R->w1_nodes, R->w1_count);
    /* witness search: bag-state policies, then exact shrink and swaps over any strategy */
    double t1 = now(), until = t1 + ub_limit;
    if (R->ub != 1 && ub_limit > 0) {
        w->cut = 0, w->deadline = until + 120;
        Policy P;
        int v = pol_search(w, root, t1 + ub_limit * 0.6, target, &P);
        int n = 0;
        if (v < (1 << 30) && v <= MAXA) {
            pol_ends(w, &P, root);
            n = w->na;
            R->restarts = 1;
        } else { /* no loss-free policy found: grow a strategy */
            a_set(w, NULL, 0);
            grow(w, root, FULLMASK);
            n = w->cut ? 0 : w->na;
            R->restarts = 2;
        }
        if (n) {
            w->cut = 0, w->deadline = now() + 120;
            shrink(w, root);
            w->cut = 0, w->deadline = until + 120;
            if (w->na > 1 && w->na <= 24 && now() < until) swap2(w, root, until);
            w->cut = 0, w->deadline = now() + 120;
            shrink(w, root);
            w->cut = 0, w->deadline = now() + 120;
            if (force(w, root, FULLMASK)) {
                R->ub = w->na, R->nbest = w->na;
                for (int i = 0; i < w->na; i++) R->best[i] = w->A[i].b;
            }
        }
        if (verbose)
            fprintf(stderr, "witness: policy width %d, after shrink and swaps %d end boards\n", v < (1 << 30) ? v : -1,
                    R->ub);
        w->cut = 0;
    }
    R->ub_sec = now() - t1;
    if (R->ub) {
        uint64_t cn = 0;
        R->check = check_ends(root, R->best, R->nbest, 600, &cn);
        if (verbose) fprintf(stderr, "check: %s (%llu nodes)\n", R->check == 1 ? "OK" : R->check ? "CUT" : "FAIL",
                             (unsigned long long)cn);
    }
}

static void format_result(char *s, const Board *root, const Result *R) {
    int n = sprint_board(s, root);
    n += sprintf(s + n, " | w1 %s %.1fs | ", R->w1 == 1 ? "yes" : R->w1 == 0 ? "no" : "cut", R->w1_sec);
    int lb = R->w1 == 1 ? 1 : R->w1 == 0 ? 2 : 1;
    if (R->ub) n += sprintf(s + n, "lb %d ub %d %s | check %s | ", lb, R->ub, R->ub == lb ? "exact" : "bounds",
                            R->check == 1 ? "ok" : R->check ? "cut" : "FAIL");
    else n += sprintf(s + n, "lb %d ub none | check - | ", lb);
    n += sprintf(s + n, "%.1fs %d | ", R->ub_sec, R->restarts);
    for (int i = 0; i < R->nbest; i++) {
        if (i) n += sprintf(s + n, "; ");
        n += sprint_board(s + n, &R->best[i]);
    }
}

/* ================================================================ modes */

static int read_ends(const char *s, Board *out, int max) {
    int n = 0;
    while (*s && n < max) {
        while (*s == ' ' || *s == ';') s++;
        if (!*s) break;
        const char *e = parse_board(s, &out[n]);
        if (!e) return -1;
        n++, s = e;
        while (*s == ' ') s++;
        if (*s == ';') s++;
    }
    return n;
}

static int mode_xtest(int n) {
    uint64_t x = 88172645463325252ull;
    long agree = 0;
    for (int it = 0; it < n; it++) {
        Board b;
        memset(&b, 0, sizeof b);
        int target = (int)(x % 14);
        for (int i = 0; i < COLS; i++) {
            x ^= x << 13, x ^= x >> 7, x ^= x << 17;
            int h = (int)(x % (uint64_t)(target + 3));
            if (h > 19) h = 19;
            uint32_t w = h ? (0xFFFFFFFFu >> (32 - h)) : 0;
            x ^= x << 13, x ^= x >> 7, x ^= x << 17;
            if (h > 1) w &= ~(uint32_t)(x & ((1u << (h - 1)) - 1u)); /* holes below the top */
            b.c[i] = w;
        }
        uint32_t full = ~0u;
        for (int i = 0; i < COLS; i++) full &= b.c[i];
        if (full) continue;
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        int k = (int)(x % NK);
        /* every move of engine 1 against the matching orientation of engine 2 (by cell set) */
        for (int mi = 0; mi < NMOVES[k]; mi++) {
            const Move *m = &MOVES[k][mi];
            int found = -1;
            for (int r = 0; r < NCOR[k]; r++) {
                int same = CORS[k][r].width == m->width;
                for (int c = 0; c < m->width && same; c++) same = CORS[k][r].col[c] == m->cells[c];
                if (same) found = r;
            }
            if (found < 0) {
                fprintf(stderr, "xtest: orientation of %c R%d missing in engine 2\n", KNAME[k], m->rot * 90);
                return 1;
            }
            Board o1, o2;
            int l1 = drop(&b, m, &o1), l2 = cdrop(&b, k, found, m->col, &o2);
            if (l1 != l2 || (!l1 && bcmp(&o1, &o2))) {
                fprintf(stderr, "xtest: engines differ on ");
                print_board(stderr, &b);
                fprintf(stderr, " kind %c move %d\n", KNAME[k], mi);
                return 1;
            }
            agree++;
        }
        /* engine 2 has no move that engine 1 lacks */
        int cnt2 = 0;
        for (int r = 0; r < NCOR[k]; r++) cnt2 += COLS - CORS[k][r].width + 1;
        if (cnt2 != NMOVES[k]) {
            fprintf(stderr, "xtest: move counts differ for %c (%d vs %d)\n", KNAME[k], NMOVES[k], cnt2);
            return 1;
        }
    }
    int tot = 0;
    for (int k = 0; k < NK; k++) tot += NMOVES[k];
    printf("xtest OK: %ld drops agree; %d moves (O %d I %d S %d Z %d T %d L %d J %d)\n", agree, tot, NMOVES[0],
           NMOVES[1], NMOVES[2], NMOVES[3], NMOVES[4], NMOVES[5], NMOVES[6]);
    return 0;
}

static int move_index(int k, int rot, int col) {
    for (int mi = 0; mi < NMOVES[k]; mi++) {
        const Move *m = &MOVES[k][mi];
        const GShape *a = &GSHAPE[k][m->rot], *b = &GSHAPE[k][rot];
        if (m->col == col && !memcmp(a, b, sizeof *a)) return mi;
    }
    return -1;
}

/* the five-lane opening (Tetris/OpeningBoundary.bend) as a bag-state policy: checks pol_eval */
static int mode_opening(void) {
    Policy P;
    enum { O, I, S_, Z, T, L, J };
    for (unsigned S = 0; S < 128; S++) {
        P.mv[O][S] = (uint8_t)move_index(O, 0, 5);
        P.mv[I][S] = (uint8_t)move_index(I, 1, 2);
        P.mv[S_][S] = (uint8_t)move_index(S_, 1, 3);
        P.mv[Z][S] = (uint8_t)move_index(Z, 1, 0);
        P.mv[T][S] = (uint8_t)move_index(T, (S >> Z & 1) ? 1 : 3, 0);
        P.mv[L][S] = (uint8_t)((S >> J & 1) ? move_index(L, 0, 7) : move_index(L, 1, 8));
        P.mv[J][S] = (uint8_t)move_index(J, (S >> L & 1) ? 0 : 1, 7);
    }
    W w;
    w_init(&w, 16);
    Board root;
    memset(&root, 0, sizeof root);
    int l, v = pol_eval(&w, &P, &root, &l);
    printf("opening policy: %d end boards, %d losing orders\n", v, l);
    pol_ends(&w, &P, &root);
    for (int i = 0; i < w.na; i++) print_board(stdout, &w.A[i].b), putchar('\n');
    w_free(&w);
    return 0;
}

static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

/* compare the Game.bend engine (drop) with the canonical Rust engine: QUERIES from
 * `verify_family xgen`, RUST_OUTPUT from crates/tetris-game/examples/drop_sets.rs */
static int mode_xcmp(const char *queries) {
    FILE *qf = fopen(queries, "r");
    if (!qf) {
        perror(queries);
        return 2;
    }
    static char q[512], rline[1 << 16], mine[1 << 16];
    static char tok[64][96];
    char *ptr[64];
    long pairs = 0, bad = 0, clears = 0, lost = 0;
    while (fgets(q, sizeof q, qf)) {
        if (!fgets(rline, sizeof rline, stdin)) {
            fprintf(stderr, "reference output shorter than the queries\n");
            return 2;
        }
        rline[strcspn(rline, "\n")] = 0;
        const char *kp = strchr(KNAME, q[0]);
        Board b;
        if (!kp || !parse_board(q + 2, &b)) {
            fprintf(stderr, "bad query\n");
            return 2;
        }
        int k = (int)(kp - KNAME), nt = 0;
        for (int mi = 0; mi < NMOVES[k]; mi++) {
            Board nb;
            int res = drop(&b, &MOVES[k][mi], &nb);
            int n = snprintf(tok[nt], sizeof tok[nt], "%c", res ? 'L' : 'P');
            for (int i = 0; i < COLS; i++) n += snprintf(tok[nt] + n, sizeof tok[nt] - n, i ? ",%x" : "%x", nb.c[i]);
            clears += cells(&nb) != cells(&b) + 4;
            ptr[nt] = tok[nt], nt++;
        }
        qsort(ptr, (size_t)nt, sizeof *ptr, cmp_str);
        size_t n = 0;
        int distinct = 0;
        for (int i = 0; i < nt; i++) {
            if (i && !strcmp(ptr[i], ptr[i - 1])) continue;
            n += (size_t)snprintf(mine + n, sizeof mine - n, distinct ? " %s" : "%s", ptr[i]);
            lost += ptr[i][0] == 'L', distinct++;
        }
        pairs++;
        if (strcmp(mine, rline)) {
            if (bad < 3) printf("XCMP_DIFF %s  this: %s\n  rust: %s\n", q, mine, rline);
            bad++;
        }
    }
    printf("%s queries=%ld drops_with_clears=%ld losing_results=%ld mismatches=%ld\n", bad ? "XCMP_FAIL" : "XCMP_OK",
           pairs, clears, lost, bad);
    return bad ? 1 : 0;
}

static void usage(void) {
    fprintf(stderr,
            "usage: width xtest [N]\n"
            "       width xcmp QUERIES < RUST_OUTPUT      (queries: verify_family xgen)\n"
            "       width solve -b \"c0 .. c9\" [-m M] [-s SEC] [-x SEC1] [-r SEED] [-L LOOK] [-o PREFIX]\n"
            "       width check -b \"c0 .. c9\" -e \"ENDS\" [-s SEC]\n"
            "       width close -i LIST [-o OUT] [-s SEC]            (greatest closed subset of LIST)\n"
            "       width g1par -b \"c0 .. c9\" -o DIR [-t THREADS] [-s SEC]  (resumable, parallel width-1)\n"
            "       width g1 -b \"c0 .. c9\" [-s SEC] [-o FILE]      (every board of width-1 end)\n"
            "       width batch -i LIST -o OUT [-t THREADS] [-s SEC] [-x SEC1] [-u SEC2] [-m M] [-L LOOK] [-w W]\n"
            "       (-w: weight of the end boards' board score in the policy objective, default 0.0005;\n"
            "        a search knob: the width reported is still the exact size of a checked end set)\n");
    exit(2);
}

typedef struct {
    const char *b, *e, *i, *o;
    int m, t, look, k;
    double s, x, u;
    uint64_t seed;
} Opts;

static Opts parse_opts(int argc, char **argv, int from) {
    Opts o = {0};
    o.m = 1, o.t = 1, o.s = 60, o.x = 600, o.u = 120, o.seed = 1, o.look = 3;
    for (int a = from; a < argc; a++) {
        const char *f = argv[a];
        if (a + 1 >= argc) usage();
        const char *v = argv[++a];
        if (!strcmp(f, "-b")) o.b = v;
        else if (!strcmp(f, "-e")) o.e = v;
        else if (!strcmp(f, "-i")) o.i = v;
        else if (!strcmp(f, "-o")) o.o = v;
        else if (!strcmp(f, "-m")) o.m = atoi(v);
        else if (!strcmp(f, "-t")) o.t = atoi(v);
        else if (!strcmp(f, "-L")) o.look = atoi(v);
        else if (!strcmp(f, "-k")) o.k = atoi(v);
        else if (!strcmp(f, "-w")) POLW = atof(v);
        else if (!strcmp(f, "-s")) o.s = atof(v);
        else if (!strcmp(f, "-x")) o.x = atof(v);
        else if (!strcmp(f, "-u")) o.u = atof(v);
        else if (!strcmp(f, "-r")) o.seed = strtoull(v, NULL, 10);
        else usage();
    }
    if (o.t < 1) o.t = 1;
    if (o.t > 4) o.t = 4;
    return o;
}

/* ---------------------------------------------------------------- batch */

typedef struct {
    Board *boards;
    size_t n;
    atomic_size_t next;
    pthread_mutex_t lock;
    FILE *out;
    double until, x, u;
    int m, look;
    uint64_t seed;
} Batch;

static void *batch_worker(void *arg) {
    Batch *bt = arg;
    W w;
    w_init(&w, 20);
    w.look = bt->look;
    for (;;) {
        size_t i = atomic_fetch_add(&bt->next, 1);
        if (i >= bt->n) break;
        double left = bt->until - now();
        if (left < 5) break;
        w.rng = bt->seed * 0x9E3779B97F4A7C15ull + i + 1;
        double x = bt->x < left ? bt->x : left;
        Result R;
        double t0 = now();
        double u = bt->u < left - x ? bt->u : left - x;
        if (u < 0) u = 0;
        solve_board(&w, &bt->boards[i], x, u, bt->m, &R, 0);
        static _Thread_local char line[1 << 16];
        format_result(line, &bt->boards[i], &R);
        pthread_mutex_lock(&bt->lock);
        fprintf(bt->out, "%s | %.1fs\n", line, now() - t0);
        fflush(bt->out);
        pthread_mutex_unlock(&bt->lock);
    }
    w_free(&w);
    return NULL;
}

static int mode_batch(Opts o) {
    if (!o.i || !o.o) usage();
    double t0 = now();
    FILE *in = fopen(o.i, "r");
    if (!in) {
        perror(o.i);
        return 2;
    }
    /* done boards */
    Vec done = {0};
    FILE *prev = fopen(o.o, "r");
    char line[16384];
    if (prev) {
        while (fgets(line, sizeof line, prev)) {
            Board b;
            if (parse_board(line, &b)) vpush(&done, &b, bhash(&b));
        }
        fclose(prev);
        vsortu(&done);
    }
    Batch bt;
    memset(&bt, 0, sizeof bt);
    size_t cap = 0, total = 0;
    while (fgets(line, sizeof line, in)) {
        Board b;
        if (line[0] == '#' || !parse_board(line, &b)) continue;
        total++;
        if (vhas(&done, &b, bhash(&b))) continue;
        if (bt.n == cap) cap = cap ? cap * 2 : 64, bt.boards = xrealloc(bt.boards, cap * sizeof(Board));
        bt.boards[bt.n++] = b;
    }
    fclose(in);
    fprintf(stderr, "batch: %zu boards listed, %zu done, %zu to do\n", total, done.n, bt.n);
    bt.out = fopen(o.o, "a");
    if (!bt.out) {
        perror(o.o);
        return 2;
    }
    pthread_mutex_init(&bt.lock, NULL);
    atomic_init(&bt.next, 0);
    bt.until = t0 + o.s, bt.x = o.x, bt.u = o.u, bt.m = o.m, bt.seed = o.seed, bt.look = o.look;
    pthread_t th[4];
    for (int i = 0; i < o.t; i++) pthread_create(&th[i], NULL, batch_worker, &bt);
    for (int i = 0; i < o.t; i++) pthread_join(th[i], NULL);
    fclose(bt.out);
    size_t started = atomic_load(&bt.next);
    fprintf(stderr, "batch: stopped after %.0f s; %s\n", now() - t0,
            started >= bt.n ? "all boards done" : "CUT (rerun to resume)");
    vfree(&done);
    free(bt.boards);
    return 0;
}

/* ---------------------------------------------------------------- resumable parallel width-1 */

/* G(root, {}, all) split two levels down: at the root kind by kind, at each root move (a child)
 * kind by kind again, and the grandchildren G of one child kind run in parallel workers. Each
 * finished grandchild is written to DIR/g_<p>_<i>_<q>_<j> and each finished child to
 * DIR/c_<p>_<i> (boards, or ALL); a rerun loads them. Children that are the mirror of an
 * earlier child of the same kind are skipped (their canonical sets are equal). */
typedef struct {
    int n;
    Board gc[40];
    char path[40][512];
    unsigned S;
    const Vec *cur;
    atomic_int next;
    double until;
    atomic_int cut;
} G1Job;

static void write_res(const char *path, const Res *r) {
    char tmp[600];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (r->all) fprintf(f, "ALL\n");
    for (size_t i = 0; i < r->v.n; i++) print_board(f, &r->v.v[i].b), fputc('\n', f);
    fclose(f);
    rename(tmp, path);
}

static void *g1_worker(void *arg) {
    G1Job *j = arg;
    W w;
    w_init(&w, 16);
    for (;;) {
        int t = atomic_fetch_add(&j->next, 1);
        if (t >= j->n) break;
        w.cut = 0, w.deadline = j->until;
        Res r = G(&w, &j->gc[t], j->S, j->cur);
        if (w.cut) atomic_store(&j->cut, 1);
        else write_res(j->path[t], &r);
        vfree(&r.v);
    }
    w_free(&w);
    return NULL;
}

static int load_child(const char *path, Vec *out, int *all) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char line[512];
    *all = 0;
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "ALL", 3)) *all = 1;
        Board b;
        if (parse_board(line, &b)) vpush(out, &b, bhash(&b));
    }
    fclose(f);
    return 1;
}

/* the union over the moves of kind p from B (kinds S, p in S) of G(child, S - p, cur); the
 * children's G run as parallel jobs, or (level 1) are themselves split. Returns -1 on a cut,
 * 1 if some child was ALL, 0 otherwise; the union is appended to *R. */
static int g1_level(Opts *o, const Board *B, unsigned S, int p, const Vec *cur, const char *prefix, int level,
                    double until, Vec *R);

static int g1_node(Opts *o, const Board *B, unsigned S, const Vec *cur, const char *prefix, double until, Res *out) {
    /* G(B, S, cur) with every kind's union computed by g1_level at grandchild level */
    Vec c = {0};
    int have = 0;
    out->all = 0, out->v = (Vec){0};
    for (int q = 0; q < NK; q++) {
        if (!(S >> q & 1)) continue;
        Vec R = {0};
        char pre[512];
        snprintf(pre, sizeof pre, "%s_%d", prefix, q);
        int r = g1_level(o, B, S, q, have ? &c : cur, pre, 2, until, &R);
        if (r < 0) {
            vfree(&R), vfree(&c);
            return -1;
        }
        if (r == 1) {
            vfree(&R);
            continue;
        }
        vsortu(&R);
        vfree(&c);
        c = R, have = 1;
        if (!c.n) break;
    }
    if (!have) {
        out->all = 1;
        return 0;
    }
    out->v = c;
    return 0;
}

static int g1_level(Opts *o, const Board *B, unsigned S, int p, const Vec *cur, const char *prefix, int level,
                    double until, Vec *R) {
    G1Job *j = calloc(1, sizeof *j);
    j->S = S & ~(1u << p), j->cur = cur, j->until = until;
    Vec seen = {0};
    int allp = 0;
    for (int mi = 0; mi < NMOVES[p] && !allp; mi++) {
        Board nb;
        if (drop(B, &MOVES[p][mi], &nb)) continue;
        Board cb = canon(&nb);
        uint64_t h = bhash(&cb);
        if (vhas(&seen, &cb, h)) continue;
        vpush(&seen, &cb, h), vsortu(&seen);
        char path[512];
        snprintf(path, sizeof path, "%s/%s_%d", o->o, prefix, mi);
        int all = 0;
        if (load_child(path, R, &all)) {
            allp |= all;
            continue;
        }
        if (level == 1) { /* split this child further */
            Res r;
            char pre[512];
            snprintf(pre, sizeof pre, "%s_%d", prefix, mi);
            if (g1_node(o, &nb, S & ~(1u << p), cur, pre, until, &r) < 0) {
                vfree(&seen), free(j);
                return -1;
            }
            write_res(path, &r);
            fprintf(stderr, "  child %s: %s %zu boards\n", path, r.all ? "ALL" : "", r.v.n);
            allp |= r.all;
            for (size_t i = 0; i < r.v.n; i++) vpush(R, &r.v.v[i].b, r.v.v[i].h);
            vfree(&r.v);
            continue;
        }
        j->gc[j->n] = nb;
        snprintf(j->path[j->n], sizeof j->path[j->n], "%s", path);
        j->n++;
    }
    vfree(&seen);
    if (j->n && !allp) {
        atomic_init(&j->next, 0), atomic_init(&j->cut, 0);
        pthread_t th[4];
        for (int i = 0; i < o->t; i++) pthread_create(&th[i], NULL, g1_worker, j);
        for (int i = 0; i < o->t; i++) pthread_join(th[i], NULL);
        if (atomic_load(&j->cut)) {
            free(j);
            return -1;
        }
        for (int t = 0; t < j->n; t++) {
            int all = 0;
            load_child(j->path[t], R, &all);
            allp |= all;
        }
    }
    free(j);
    return allp;
}

static int mode_g1par(Opts o, const Board *root) {
    if (!o.o) usage();
    char cmd[4200];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", o.o);
    if (system(cmd)) return 2;
    double t0 = now(), until = t0 + o.s;
    Vec cur = {0};
    int have = 0;
    unsigned S0 = o.k ? (unsigned)o.k : FULLMASK;
    for (int p = 0; p < NK; p++) {
        if (!(S0 >> p & 1)) continue;
        Vec R = {0};
        char pre[64];
        snprintf(pre, sizeof pre, "c_%d", p);
        int r = g1_level(&o, root, S0, p, have ? &cur : NULL, pre, 1, until, &R);
        if (r < 0) {
            printf("g1par CUT at kind %c after %.0f s (rerun to resume)\n", KNAME[p], now() - t0);
            vfree(&R), vfree(&cur);
            return 3;
        }
        if (r == 1) {
            vfree(&R);
            continue;
        }
        vsortu(&R);
        vfree(&cur);
        cur = R, have = 1;
        fprintf(stderr, "kind %c done: %zu boards of width-1 end left (%.0f s)\n", KNAME[p], cur.n, now() - t0);
        if (!cur.n) break;
    }
    printf("g1par done: width 1 %s; %zu boards of width-1 end (%.0f s this run)\n", cur.n ? "YES" : "NO (exact)", cur.n,
           now() - t0);
    for (size_t i = 0; i < cur.n && i < 20; i++) print_board(stdout, &cur.v[i].b), putchar('\n');
    vfree(&cur);
    return 0;
}

/* ---------------------------------------------------------------- closed subset of a list */

/* The greatest X inside LIST with every board of X forced into X in one bag (force, exact):
 * drop the boards that fail, repeat until none fails; then every survivor is re-checked by the
 * independent checker against X. Boards are mirror classes. */
static int mode_close(Opts o) {
    if (!o.i) usage();
    FILE *in = fopen(o.i, "r");
    if (!in) {
        perror(o.i);
        return 2;
    }
    Vec X = {0};
    char line[4096];
    while (fgets(line, sizeof line, in)) {
        Board b;
        if (line[0] == '#' || !parse_board(line, &b)) continue;
        Board cb = canon(&b);
        vpush(&X, &cb, bhash(&cb));
    }
    fclose(in);
    vsortu(&X);
    if (X.n > MAXA) {
        fprintf(stderr, "close: at most %d boards\n", MAXA);
        return 2;
    }
    W w;
    w_init(&w, 21);
    double t0 = now();
    w.deadline = t0 + o.s;
    for (int round = 1;; round++) {
        Board list[MAXA];
        for (size_t i = 0; i < X.n; i++) list[i] = X.v[i].b;
        a_set(&w, list, (int)X.n);
        Vec keep = {0};
        for (size_t i = 0; i < X.n; i++) {
            int ok = force(&w, &X.v[i].b, FULLMASK);
            if (w.cut) {
                printf("close CUT in round %d after %.0f s\n", round, now() - t0);
                return 3;
            }
            if (ok) vpush(&keep, &X.v[i].b, X.v[i].h);
        }
        fprintf(stderr, "round %d: %zu of %zu boards forced into the list\n", round, keep.n, X.n);
        int stable = keep.n == X.n;
        vfree(&X);
        X = keep;
        if (stable || !X.n) break;
    }
    int bad = 0;
    Board list[MAXA];
    for (size_t i = 0; i < X.n; i++) list[i] = X.v[i].b;
    for (size_t i = 0; i < X.n; i++) {
        int r = check_ends(&X.v[i].b, list, (int)X.n, 600, NULL);
        if (r != 1) bad++;
    }
    printf("close done: closed set of %zu boards, independent check %s (%.0f s)\n", X.n,
           bad ? "FAILED" : "OK", now() - t0);
    if (o.o && X.n) {
        FILE *f = fopen(o.o, "w");
        for (size_t i = 0; i < X.n; i++) print_board(f, &X.v[i].b), fputc('\n', f);
        fclose(f);
    }
    return bad ? 1 : 0;
}

int main(int argc, char **argv) {
    build_moves();
    build_check_pieces();
    if (argc < 2) usage();
    const char *mode = argv[1];
    if (!strcmp(mode, "xtest")) return mode_xtest(argc > 2 ? atoi(argv[2]) : 100000);
    if (!strcmp(mode, "opening")) return mode_opening();
    if (!strcmp(mode, "xcmp")) {
        if (argc < 3) usage();
        return mode_xcmp(argv[2]);
    }
    Opts o = parse_opts(argc, argv, 2);
    if (!strcmp(mode, "batch")) return mode_batch(o);
    if (!strcmp(mode, "close")) return mode_close(o);
    Board root;
    if (!o.b || !parse_board(o.b, &root)) usage();
    if (!strcmp(mode, "g1par")) return mode_g1par(o, &root);
    if (!strcmp(mode, "check")) {
        if (!o.e) usage();
        Board ends[MAXA];
        int n = read_ends(o.e, ends, MAXA);
        if (n <= 0) usage();
        uint64_t nodes = 0;
        double t0 = now();
        int r = check_ends(&root, ends, n, o.s > 0 ? o.s : 600, &nodes);
        printf("check %s: %d end boards, %llu nodes, %.2f s\n", r == 1 ? "OK" : r == 0 ? "FAIL" : "CUT", n,
               (unsigned long long)nodes, now() - t0);
        return r == 1 ? 0 : 1;
    }
    W w;
    w_init(&w, 22);
    w.rng = o.seed * 0x9E3779B97F4A7C15ull + 7;
    w.look = o.look;
    if (!strcmp(mode, "g1")) {
        double t0 = now();
        w.deadline = t0 + o.s;
        Res g = G(&w, &root, o.k ? (unsigned)o.k : FULLMASK, NULL);
        printf("g1 %s: %zu boards of width-1 end, %llu G nodes, %.1f s\n", w.cut ? "CUT" : "done", g.v.n,
               (unsigned long long)w.gnodes, now() - t0);
        if (o.o && !w.cut) {
            FILE *f = fopen(o.o, "w");
            for (size_t i = 0; i < g.v.n; i++) print_board(f, &g.v.v[i].b), fputc('\n', f);
            fclose(f);
        }
        return 0;
    }
    if (!strcmp(mode, "solve")) {
        Result R;
        solve_board(&w, &root, o.x, o.s, o.m, &R, 1);
        static _Thread_local char line[1 << 16];
        format_result(line, &root, &R);
        printf("%s\n", line);
        if (R.ub)
            printf("width %s %d%s\n", R.ub <= o.m ? "<=" : "<=", R.ub,
                   R.ub <= o.m ? " (witness, yes)" : " (no witness of size <= M found: undecided)");
        if (o.o && R.ub) {
            char path[4096];
            snprintf(path, sizeof path, "%s.ends", o.o);
            FILE *f = fopen(path, "w");
            for (int i = 0; i < R.nbest; i++) print_board(f, &R.best[i]), fputc('\n', f);
            fclose(f);
            snprintf(path, sizeof path, "%s.strategy", o.o);
            f = fopen(path, "w");
            fprintf(f, "# board | kinds left | kind | rotation column (Game.Rotation, leftmost column)\n");
            a_set(&w, R.best, R.nbest);
            w.cut = 0, w.deadline = 1e300;
            Vec seen = {0};
            uint64_t lines = 0;
            strat_rec(&w, &root, FULLMASK, f, &seen, &lines);
            fclose(f);
            vfree(&seen);
            fprintf(stderr, "strategy: %llu lines\n", (unsigned long long)lines);
        }
        return 0;
    }
    usage();
    return 2;
}
