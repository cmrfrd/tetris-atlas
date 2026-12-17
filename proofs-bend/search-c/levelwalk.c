/*
 * levelwalk.c: grow a family of bag-boundary boards from layer 1 by narrow, level bags.
 *
 * The goal is a closed family: a set F of boards (a board and its left-right mirror are one
 * class) containing z_first = 15 6 7 2 1 1 1 1 7 1 and t_first = 6 15 7 2 1 1 1 1 7 1 such that
 * from every board of F, for every one of the 5,040 orders of the next bag, the player (seeing
 * only the current piece and the kinds left) has a non-losing hard drop at every reveal and the
 * board after the seventh piece is in F or the mirror of a board of F. The real game: 20 rows,
 * 10 columns, any holes, no cap of any kind in that statement.
 *
 * The walk. F starts as {z_first, t_first}, both unresolved (in the queue). Resolving a board b:
 *   1. exact: is (b, all kinds) forced into F? (AND-OR search, memo on (board, kinds left),
 *      pruned by the necessary condition `reach` of width.c; the candidate end boards are the
 *      boards of F that pass reach from b.) If yes, b is resolved with no new board.
 *   2. otherwise a strategy whose end set has few boards outside F, every new end board inside
 *      the LEVEL LIMITS (search knobs, not part of any statement: cells <= C, height <= H,
 *      holes <= K, and not a board found stuck): a bag-state policy search (width.c's annealing
 *      over replies keyed by (kind, kinds left), shared lanes made to converge) whose objective
 *      counts an end board of F as (almost) free, a new end board inside the limits as 1 plus a
 *      weight times its board score (holes, height, roughness), and a board outside the limits as
 *      a large penalty; then the exact steps with any strategy: the end set is F + the new
 *      boards, every new board whose removal keeps b forced is dropped, and pairs of new boards
 *      are replaced by one board inside the limits when the exact G finds one (width.c swap2).
 *      If no policy is found, a depth-first strategy growth (width.c grow) inside the limits.
 *   3. the end boards that the final strategy uses (walked move by move) are recorded as b's
 *      ends; the new ones join F and the queue.
 * A board with no strategy inside the limits within its time budget is STUCK: it leaves F, it is
 * forbidden as an end board, and every board whose recorded ends contain it is re-resolved.
 * A cut is never a proof of anything: stuck means "not found under these knobs".
 *
 * Every resolution is checked on the spot: the strategy's recorded ends are re-checked by the
 * independent checker of width.c (second engine, its own prune) before they are committed.
 *
 * `levelwalk close` is the final exact pass: the greatest subset X of the non-stuck boards of F
 * with every board of X forced into X (force, exact, no time cut; a board whose recorded ends lie
 * in X is kept without a search, which is sound and exact). Each survivor's ends are then walked
 * and re-checked by the independent checker against X. It reports whether z_first and t_first
 * are in X and writes X (layer 1 first) and the ends of each board.
 *
 * Build (from the repository root):
 *   cc -O3 -march=native -std=c11 -pthread proofs-bend/search-c/levelwalk.c -o levelwalk
 *
 * Modes:
 *   levelwalk run -d DIR [-s SEC] [-t THREADS] [-C CELLS] [-H HEIGHT] [-K HOLES] [-u SEC]
 *                 [-w W] [-g TARGET] [-q fifo|low] [-r SEED]
 *       resumable walk; state in DIR/state.txt, progress in DIR/walk.log, stuck boards in
 *       DIR/stuck.txt. -s wall limit of this call, -u time budget per board, -w weight of the board
 *       score of a new end board, -g stop the policy search at this many new boards, -q queue
 *       order (fifo, or low: lowest board score first). The knobs are stored in the state file on
 *       the first run; later runs keep them unless given again.
 *   levelwalk stats -d DIR              the family's counters and shape
 *   levelwalk close -d DIR [-o FILE] [-t THREADS] [-a 1]
 *                                       the exact greatest closed subset (see above); -a 1 starts
 *                                       from every board seen, stuck boards included
 *   levelwalk one -b BOARD [-f FAMILY] [knobs]   resolve one board against a family file (tuning;
 *                                       LW_G=1 times the exact one-new G instead)
 *
 * Board text: ten column words, bit r of word c is the cell in row r (0 = floor) of column c.
 * The engine, reach, the policy search and the checker are copied from width.c (which checks its
 * engine against crates/tetris-game: `width xcmp`).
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


/* ================================================================ board hash map (board -> int) */

typedef struct {
    Board *t;
    uint8_t *used;
    int *val;
    size_t cap, n;
} BSet;
static void bs_init(BSet *s, size_t cap) {
    s->cap = cap, s->n = 0;
    s->t = xmalloc(cap * sizeof(Board));
    s->used = calloc(cap, 1);
    s->val = xmalloc(cap * sizeof(int));
    if (!s->used) {
        fprintf(stderr, "out of memory (set)\n");
        exit(2);
    }
}
static void bs_free(BSet *s) {
    free(s->t), free(s->used), free(s->val);
    memset(s, 0, sizeof *s);
}
static void bs_clear(BSet *s) {
    if (s->n) memset(s->used, 0, s->cap);
    s->n = 0;
}
static int *bs_find(const BSet *s, const Board *b) {
    if (!s->cap || !s->n) return NULL;
    size_t i = bhash(b) & (s->cap - 1);
    while (s->used[i]) {
        if (!bcmp(&s->t[i], b)) return &s->val[i];
        i = (i + 1) & (s->cap - 1);
    }
    return NULL;
}
static int bs_put(BSet *s, const Board *b, int v);
static void bs_grow(BSet *s) {
    BSet ns;
    bs_init(&ns, s->cap * 2);
    for (size_t i = 0; i < s->cap; i++)
        if (s->used[i]) bs_put(&ns, &s->t[i], s->val[i]);
    bs_free(s);
    *s = ns;
}
/* 1 if inserted, 0 if the board was there (its value is replaced) */
static int bs_put(BSet *s, const Board *b, int v) {
    if (!s->cap) bs_init(s, 1024);
    if ((s->n + 1) * 2 > s->cap) bs_grow(s);
    size_t i = bhash(b) & (s->cap - 1);
    while (s->used[i]) {
        if (!bcmp(&s->t[i], b)) {
            s->val[i] = v;
            return 0;
        }
        i = (i + 1) & (s->cap - 1);
    }
    s->used[i] = 1, s->t[i] = *b, s->val[i] = v, s->n++;
    return 1;
}

/* ================================================================ worker state */

typedef struct {
    Board b, m; /* class representative (canonical) and its mirror */
    int cells;
} ABoard;

typedef struct {
    Board b;
    uint32_t epoch;
    uint8_t S, res, used;
} MemoE;

/* a bag-state policy (see the policy section) */
typedef struct {
    uint8_t mv[NK][128];
} Policy;

typedef struct {
    int C, H, K;       /* level limits of a NEW end board (search knobs) */
    double u, w, run;  /* seconds per board, board-score weight, seconds per annealing run */
    int g;             /* stop the policy search at this many new boards */
    int qlow;          /* queue order: 0 fifo, 1 lowest board score first */
    uint64_t seed;
    double wc;         /* weight of a new end board's cell count (level: more rows cleared) */
    int R;             /* retries of a board with no strategy found (budget u * (1 + try)) */
} Knobs;

typedef struct {
    ABoard *A;
    int na, acap;
    BSet aidx;
    uint32_t *ident, *lbuf[9], *gbuf[9];
    uint32_t epoch, base; /* force memo: entries of `epoch` valid; true entries valid from `base` */
    MemoE *memo;
    size_t memocap;
    HSet hs;
    double deadline;
    int cut, overflow, maxnew, nfixed;
    uint64_t nodes, gnodes, rng;
    int look;
    Knobs kn;
    BSet forbid; /* stuck boards: never a new end board */
    BSet pool;   /* candidate new end boards seen in good policies, with counts */
    Policy *lib; /* policies that resolved earlier boards (snapshot) */
    int nlib, libhit;
    Policy last; /* the policy of the last resolution (phase 1) */
    Policy nearP; /* the best loss-free policy with ends outside the limits (repair input) */
    int nearbad;  /* its count of such ends (1 << 30: none) */
    double nearobj;
} W;

static void a_reserve(W *w, int n) {
    if (n <= w->acap) return;
    int cap = w->acap ? w->acap : 256;
    while (cap < n) cap *= 2;
    w->A = xrealloc(w->A, (size_t)cap * sizeof(ABoard));
    w->ident = xrealloc(w->ident, (size_t)cap * sizeof(uint32_t));
    for (int i = 0; i < cap; i++) w->ident[i] = (uint32_t)i;
    for (int d = 0; d < 9; d++) {
        w->lbuf[d] = xrealloc(w->lbuf[d], (size_t)cap * sizeof(uint32_t));
        w->gbuf[d] = xrealloc(w->gbuf[d], (size_t)cap * sizeof(uint32_t));
    }
    w->acap = cap;
}

static void w_init(W *w, size_t memobits) {
    memset(w, 0, sizeof *w);
    w->memocap = (size_t)1 << memobits;
    w->memo = calloc(w->memocap, sizeof(MemoE));
    if (!w->memo) {
        fprintf(stderr, "out of memory (memo)\n");
        exit(2);
    }
    hs_init(&w->hs, 16384);
    bs_init(&w->aidx, 1024);
    bs_init(&w->forbid, 64);
    bs_init(&w->pool, 4096);
    a_reserve(w, 256);
    w->epoch = w->base = 1;
    w->deadline = 1e300;
    w->rng = 0x1234567ull;
    w->look = 3;
    w->maxnew = 64;
}
static void w_free(W *w) {
    free(w->memo), free(w->hs.t), free(w->hs.used), free(w->A), free(w->ident);
    for (int d = 0; d < 9; d++) free(w->lbuf[d]), free(w->gbuf[d]);
    bs_free(&w->aidx), bs_free(&w->forbid), bs_free(&w->pool);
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

/* a new end board must lie inside the level limits and must not be a stuck board */
static int level_ok(const W *w, const Board *cb) {
    if (cells(cb) > w->kn.C || bheight(cb) > w->kn.H || holes(cb) > w->kn.K) return 0;
    return bs_find(&w->forbid, cb) == NULL;
}

static inline int a_find(const W *w, const Board *cb) {
    int *v = bs_find(&w->aidx, cb);
    return v ? *v : -1;
}
/* A only grows: true memo entries stay valid */
static void a_add(W *w, const Board *b) {
    Board cb = canon(b);
    if (a_find(w, &cb) >= 0) return;
    if (w->na - w->nfixed >= w->maxnew) { /* too wide for this search: give up this attempt */
        w->cut = 1, w->overflow = 1;
        return;
    }
    a_reserve(w, w->na + 1);
    ABoard *a = &w->A[w->na];
    a->b = cb, a->m = mirror(&cb), a->cells = cells(&cb);
    bs_put(&w->aidx, &cb, w->na);
    w->na++;
    w->epoch++;
}
/* A replaced by a list: every memo entry is stale. The first `fixed` boards are F (not counted
 * against maxnew). */
static void a_set(W *w, const Board *list, int n, int fixed) {
    w->na = 0, w->nfixed = 0;
    bs_clear(&w->aidx);
    a_reserve(w, n + 1);
    int save = w->maxnew;
    w->maxnew = 1 << 30;
    for (int i = 0; i < n; i++) a_add(w, &list[i]);
    w->maxnew = save;
    w->nfixed = fixed < w->na ? fixed : w->na;
    w->epoch++;
    w->base = w->epoch;
}

/* ================================================================ force */

static int force_rec(W *w, const Board *B, unsigned S, const uint32_t *al, int an) {
    if (!S) {
        Board cb = canon(B);
        return a_find(w, &cb) >= 0;
    }
    if (timeup(w)) return 0;
    int k = __builtin_popcount(S);
    SrcB src;
    prep_src(&src, B);
    uint32_t *nl = w->lbuf[k];
    int nn = 0;
    for (int q = 0; q < an; q++) {
        uint32_t i = al[q];
        if (reach(&src, k, &w->A[i].b, &w->A[i].m, w->A[i].cells)) nl[nn++] = i;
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
    e = &w->memo[h & (w->memocap - 1)];
    e->used = 1, e->S = (uint8_t)S, e->b = *B, e->res = (uint8_t)res, e->epoch = w->epoch;
    return res;
}
static int force(W *w, const Board *B, unsigned S) {
    if (!w->na) return 0;
    return force_rec(w, B, S, w->ident, w->na);
}

/* the end boards of one strategy of a forced state (first forced move at every reveal) */
static void collect_ends(W *w, const Board *B, unsigned S, BSet *seen, BSet *ends) {
    if (!S) {
        Board cb = canon(B);
        bs_put(ends, &cb, 1);
        return;
    }
    Board key = *B;
    key.c[0] |= S << 24; /* boards stay below bit 20 */
    if (bs_find(seen, &key)) return;
    bs_put(seen, &key, 1);
    for (int p = 0; p < NK; p++) {
        if (!(S >> p & 1)) continue;
        for (int mi = 0; mi < NMOVES[p]; mi++) {
            Board nb;
            if (drop(B, &MOVES[p][mi], &nb)) continue;
            if (force(w, &nb, S & ~(1u << p))) {
                collect_ends(w, &nb, S & ~(1u << p), seen, ends);
                break;
            }
        }
    }
}

/* ================================================================ G: boards t (inside the limits) with state forced into A + {t} */

typedef struct {
    int all; /* the result is the whole input set C (or every board when C is NULL) */
    Vec v;
} Res;

/* the last two pieces, no constraint, no board of A reachable: (a then b) intersect (b then a) */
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
            if (!level_ok(w, &cb)) continue;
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

static Res G(W *w, const Board *B, unsigned S, const Vec *C, const uint32_t *al, int an) {
    Res r = {0, {0}};
    if (timeup(w)) return r;
    int k = __builtin_popcount(S);
    if (k == 0) {
        Board cb = canon(B);
        if (a_find(w, &cb) >= 0) {
            r.all = 1;
            return r;
        }
        if (!level_ok(w, &cb)) return r;
        uint64_t h = bhash(&cb);
        if (!C || vhas(C, &cb, h)) vpush(&r.v, &cb, h);
        return r;
    }
    SrcB src;
    prep_src(&src, B);
    uint32_t *nl = w->gbuf[k];
    int nn = 0;
    for (int q = 0; q < an; q++) {
        uint32_t i = al[q];
        if (reach(&src, k, &w->A[i].b, &w->A[i].m, w->A[i].cells)) nl[nn++] = i;
    }
    if (nn && force_rec(w, B, S, nl, nn)) {
        r.all = 1;
        return r;
    }
    if (w->cut) return r;
    if (k == 2 && !C && !nn) return g_last2_free(w, B, S);
    Vec filt = {0};
    const Vec *cur = C;
    int owned = 0, replaced = 0;
    if (C && k >= 3) {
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
                if (nn && a_find(w, &cb) >= 0) {
                    allp = 1;
                    break;
                }
                if (!level_ok(w, &cb)) continue;
                uint64_t h = bhash(&cb);
                if (!cur || vhas(cur, &cb, h)) vpush(&R, &cb, h);
                continue;
            }
            Res cr = G(w, &nb, S & ~(1u << p), cur, nl, nn);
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

/* ================================================================ strategy growth (fallback) */

/* grow the end set so that (B, S) is forced; a new end board must be inside the limits */
static int grow(W *w, const Board *B, unsigned S) {
    if (!S) {
        Board cb = canon(B);
        if (a_find(w, &cb) >= 0) return 1;
        if (!level_ok(w, &cb)) return 0;
        a_add(w, &cb);
        return !w->cut;
    }
    if (force(w, B, S)) return 1;
    if (w->cut) return 0;
    int k = __builtin_popcount(S);
    int order[NK], no = 0;
    for (int p = 0; p < NK; p++)
        if (S >> p & 1) order[no++] = p;
    for (int i = no - 1; i > 0; i--) {
        int j = (int)(rnd(w) % (uint64_t)(i + 1));
        int t = order[i];
        order[i] = order[j], order[j] = t;
    }
    for (int oi = 0; oi < no; oi++) {
        int p = order[oi];
        unsigned S2 = S & ~(1u << p);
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
            int best = -1, bestsc = 1 << 30;
            Board bestt;
            for (int mi = 0; mi < n; mi++) {
                if (!ok[mi]) continue;
                Res g = G(w, &nb[mi], S2, NULL, w->ident, w->na);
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
                if (w->cut) return 0;
                continue;
            }
        }
        int idx[40], m = 0;
        long sc[40];
        for (int mi = 0; mi < n; mi++)
            if (ok[mi]) {
                int compat = 0;
                SrcB src;
                prep_src(&src, &nb[mi]);
                for (int a = 0; a < w->na && compat < 64; a++)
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

/* ================================================================ bag-state policies (F-aware) */

/* A policy keyed by (kind drawn, kinds left): mv[p][S] is the move of kind p when S (with p in
 * it) is the set of kinds left before the draw (width.c). Its end boards over the 5,040 orders
 * are scored against F: a board of F almost free, a new board inside the limits 1 + w * score,
 * a board outside the limits (or stuck) a large penalty. */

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
    W *w;
    HSet *hs;
    int nnew, nF, nbad, score, states, cells;
} PolEval;

static int pol_rec(const Policy *P, const Board *B, unsigned S, PolEval *ev) {
    if (!S) {
        Board cb = canon(B);
        if (hs_add(ev->hs, &cb, bhash(&cb), 1)) {
            if (a_find(ev->w, &cb) >= 0) ev->nF++;
            else if (!level_ok(ev->w, &cb)) ev->nbad++;
            else ev->nnew++, ev->score += bscore(&cb), ev->cells += cells(&cb);
        }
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

enum { LIMPEN = 20 };
static _Thread_local int LAST_LOSS, LAST_BAD;
/* objective (lower is better); *nnew = new boards when valid (no loss, nothing outside the
 * limits), else 1 << 30 */
static double pol_obj(W *w, const Policy *P, const Board *root, int *nnew) {
    PolEval ev = {w, &w->hs, 0, 0, 0, 0, 0, 0};
    if (!POLM) POLM = calloc(POLMEMO, sizeof(PolMemo));
    POLGEN++;
    hs_clear(&w->hs);
    int l = pol_rec(P, root, FULLMASK, &ev);
    if (nnew) *nnew = (l || ev.nbad) ? (1 << 30) : ev.nnew;
    LAST_LOSS = l, LAST_BAD = ev.nbad;
    return ev.nnew + 0.05 * ev.nF + LIMPEN * ev.nbad + 50.0 * l + 0.002 * ev.states + w->kn.w * ev.score +
           w->kn.wc * ev.cells;
}
static int pol_ends(W *w, const Policy *P, const Board *root, Board *list, int max) {
    pol_obj(w, P, root, NULL);
    int n = 0;
    for (size_t i = 0; i < w->hs.cap && n < max; i++)
        if (w->hs.used[i]) list[n++] = w->hs.t[i].b;
    return n;
}

/* shared lanes made to converge (width.c pol_polish) */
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

/* the end boards of the policy just evaluated (in w->hs) that are new and inside the limits join
 * the candidate pool, with a count of the good policies that reached them */
static void pool_take(W *w) {
    for (size_t i = 0; i < w->hs.cap; i++) {
        if (!w->hs.used[i]) continue;
        const Board *b = &w->hs.t[i].b;
        if (a_find(w, b) >= 0 || !level_ok(w, b)) continue;
        int *v = bs_find(&w->pool, b);
        if (v) (*v)++;
        else bs_put(&w->pool, b, 1);
    }
}

/* annealing (width.c pol_search with the F-aware objective); returns the fewest new boards of a
 * valid policy found (1 << 30 if none), the policy in *best */
static int pol_search(W *w, const Board *root, double until, int target, Policy *best) {
    Policy P;
    int bestn = 1 << 30;
    double bestobj = 1e300, bestany = 1e300;
    /* the library of policies that resolved earlier boards: the best few are the first starts */
    enum { NTOP = 4 };
    int top[NTOP], ntop = 0;
    double topv[NTOP];
    for (int i = 0; i < w->nlib && now() < until; i++) {
        int n2;
        double v = pol_obj(w, &w->lib[i], root, &n2);
        pool_take(w);
        if (n2 < bestn || (n2 == bestn && v < bestobj)) bestn = n2, bestobj = v, *best = w->lib[i];
        int pos = ntop < NTOP ? ntop++ : NTOP;
        if (pos == NTOP && v >= topv[NTOP - 1]) continue;
        if (pos == NTOP) pos = NTOP - 1;
        while (pos > 0 && topv[pos - 1] > v) top[pos] = top[pos - 1], topv[pos] = topv[pos - 1], pos--;
        top[pos] = i, topv[pos] = v;
    }
    w->libhit = bestn <= target;
    int run = 0;
    while (now() < until && bestn > target) {
        int fromlib = run < ntop;
        if (fromlib) P = w->lib[top[run]];
        run++;
        for (int p = 0; p < NK && !fromlib; p++) {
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
        double cur = pol_obj(w, &P, root, NULL);
        double t0 = now(), span = until - t0;
        if (span > w->kn.run) span = w->kn.run;
        double end = t0 + span;
        double temp0 = fromlib ? 1.0 : 3.0, temp = temp0;
        while (now() < end) {
            for (int rep = 0; rep < 64; rep++) {
                Policy Q = P;
                int p = (int)(rnd(w) % NK);
                int mvnew = (int)(rnd(w) % (uint64_t)NMOVES[p]);
                int r10 = (int)(rnd(w) % 10);
                int kind = r10 < 3 ? 1 : r10 < 6 ? 4 : r10 < 8 ? 5 : r10 == 8 ? 2 + (int)(rnd(w) % 2) : 0;
                unsigned others = FULLMASK & ~(1u << p);
                if (kind == 5) {
                    int q = (int)(rnd(w) % NK);
                    if (q == p) q = (q + 1) % NK;
                    int m2 = (int)(rnd(w) % (uint64_t)NMOVES[p]);
                    int q1 = (int)(rnd(w) % (uint64_t)NMOVES[q]), q2 = (int)(rnd(w) % (uint64_t)NMOVES[q]);
                    for (unsigned S = 0; S < 128; S++) {
                        Q.mv[p][S] = (uint8_t)((S >> q & 1) ? mvnew : m2);
                        Q.mv[q][S] = (uint8_t)((S >> p & 1) ? q1 : q2);
                    }
                } else if (kind == 0) {
                    unsigned S = ((unsigned)rnd(w) & others) | (1u << p);
                    Q.mv[p][S] = (uint8_t)mvnew;
                } else if (kind == 1) {
                    for (unsigned S = 0; S < 128; S++) Q.mv[p][S] = (uint8_t)mvnew;
                } else if (kind == 4) {
                    int q = (int)(rnd(w) % NK);
                    if (q == p) q = (q + 1) % NK;
                    int m2 = (int)(rnd(w) % (uint64_t)NMOVES[p]);
                    for (unsigned S = 0; S < 128; S++) Q.mv[p][S] = (uint8_t)((S >> q & 1) ? mvnew : m2);
                } else {
                    int q = (int)(rnd(w) % NK);
                    if (q == p) q = (q + 1) % NK;
                    for (unsigned S = 0; S < 128; S++)
                        if (((S >> q) & 1) == (kind == 2)) Q.mv[p][S] = (uint8_t)mvnew;
                }
                int n2;
                double nv = pol_obj(w, &Q, root, &n2);
                if (nv <= cur || (double)(rnd(w) % 1000000) / 1e6 < __builtin_exp((cur - nv) / temp)) {
                    P = Q, cur = nv;
                    if (nv < bestany) bestany = nv, pool_take(w);
                    if (!LAST_LOSS && LAST_BAD &&
                        (LAST_BAD < w->nearbad || (LAST_BAD == w->nearbad && nv < w->nearobj)))
                        w->nearbad = LAST_BAD, w->nearobj = nv, w->nearP = Q;
                    if (n2 < bestn || (n2 == bestn && nv < bestobj)) {
                        bestn = n2, bestobj = nv, *best = P;
                        if (bestn <= target) break;
                    }
                }
            }
            if (bestn <= target) break;
            double f = (now() - t0) / span;
            if (now() >= end) {
                int pn;
                cur = pol_polish(w, root, &P, cur, until);
                double pv = pol_obj(w, &P, root, &pn);
                pool_take(w);
                if (pn < bestn || (pn == bestn && pv < bestobj)) bestn = pn, bestobj = pv, *best = P;
            }
            temp = temp0 * __builtin_pow(0.01, f);
        }
    }
    return bestn;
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


/* ================================================================ resolve one board */

typedef struct {
    int phase;     /* 0 forced into F, 1 policy, 2 growth, 3 pool boards, 4 repair, -1 stuck */
    int polnew;    /* new boards of the policy found (before the exact steps) */
    int nnew;      /* new boards of the final strategy */
    int chk;       /* independent check of the recorded ends: 1 ok, 0 FAIL, -1 cut */
    int libhit;    /* a library policy alone met the target */
    double sec;
} RInfo;

static int cmp_score(const void *a, const void *b) {
    int x = bscore(a), y = bscore(b);
    return x > y ? -1 : x < y; /* worst first */
}

/* fc: the boards of F that pass reach from root (nfc of them). On success *ends holds the
 * canonical end boards of the final strategy (a subset of F + the new boards). */
static int resolve(W *w, const Board *root, const Board *fc, int nfc, BSet *ends, RInfo *ri) {
    double t0 = now(), until = t0 + w->kn.u;
    memset(ri, 0, sizeof *ri);
    ri->phase = -1, ri->polnew = -1, ri->chk = -2;
    bs_clear(ends);
    Board *list = xmalloc(sizeof(Board) * (size_t)(nfc + 600));
    memcpy(list, fc, sizeof(Board) * (size_t)nfc);
    int nnew = 0; /* new boards at list[nfc .. nfc + nnew) */
    int ok = 0;
    /* 1. forced into F? */
    a_set(w, list, nfc, nfc);
    w->cut = 0, w->overflow = 0, w->deadline = t0 + w->kn.u * 0.5;
    if (nfc && force(w, root, FULLMASK)) ok = 1, ri->phase = 0;
    w->cut = 0;
    /* 2. a policy */
    bs_clear(&w->pool);
    w->nearbad = 1 << 30, w->nearobj = 1e300;
    if (!ok) {
        Policy P;
        int v = pol_search(w, root, t0 + w->kn.u * 0.6, w->kn.g, &P);
        if (v < (1 << 30)) {
            Board pe[5040];
            int n = pol_ends(w, &P, root, pe, 5040);
            for (int i = 0; i < n; i++)
                if (a_find(w, &pe[i]) < 0 && nnew < 512) list[nfc + nnew++] = pe[i];
            ri->polnew = nnew, ri->phase = 1, ri->libhit = w->libhit;
            w->last = P;
            ok = 1;
        }
    }
    /* 2c. one or two boards of the pool with F (exact force, any strategy) */
    if (ok && nnew > 1 && w->pool.n && ri->phase == 1) {
        typedef struct {
            Board b;
            int cnt, sc;
        } Cand;
        Cand *cd = xmalloc(sizeof(Cand) * w->pool.n);
        int nc = 0;
        for (size_t i = 0; i < w->pool.cap; i++)
            if (w->pool.used[i]) cd[nc].b = w->pool.t[i], cd[nc].cnt = w->pool.val[i], cd[nc].sc = bscore(&cd[nc].b), nc++;
        /* most often reached first, then lowest score */
        for (int i = 1; i < nc; i++)
            for (int j = i; j > 0 && (cd[j - 1].cnt < cd[j].cnt || (cd[j - 1].cnt == cd[j].cnt && cd[j - 1].sc > cd[j].sc)); j--) {
                Cand t = cd[j];
                cd[j] = cd[j - 1], cd[j - 1] = t;
            }
        double pool_until = t0 + w->kn.u * 0.85;
        int found = 0, M1 = nc < 300 ? nc : 300, M2 = nc < 40 ? nc : 40;
        for (int i = 0; i < M1 && !found && now() < pool_until; i++) {
            list[nfc] = cd[i].b;
            a_set(w, list, nfc + 1, nfc);
            w->cut = 0, w->deadline = now() + 0.5 < pool_until ? now() + 0.5 : pool_until;
            if (force(w, root, FULLMASK) && !w->cut) found = 1, nnew = 1;
        }
        if (!found && nnew > 2)
            for (int i = 0; i < M2 && !found && now() < pool_until; i++)
                for (int j = i + 1; j < M2 && !found && now() < pool_until; j++) {
                    list[nfc] = cd[i].b, list[nfc + 1] = cd[j].b;
                    a_set(w, list, nfc + 2, nfc);
                    w->cut = 0, w->deadline = now() + 0.5 < pool_until ? now() + 0.5 : pool_until;
                    if (force(w, root, FULLMASK) && !w->cut) found = 1, nnew = 2;
                }
        w->cut = 0;
        if (found) ri->phase = 3, ri->polnew = nnew;
        else { /* restore the policy's boards */
            Policy P = w->last;
            Board pe[5040];
            a_set(w, list, nfc, nfc);
            int n = pol_ends(w, &P, root, pe, 5040);
            nnew = 0;
            for (int i = 0; i < n; i++)
                if (a_find(w, &pe[i]) < 0 && nnew < 512) list[nfc + nnew++] = pe[i];
        }
        free(cd);
    }
    /* 2d. repair: the in-limit ends of the best loss-free policy, with the exact force (any
     * strategy may avoid the ends outside the limits), alone or with one pool board */
    if (!ok && w->nearbad < (1 << 30)) {
        Policy P = w->nearP;
        Board pe[5040];
        a_set(w, list, nfc, nfc);
        int n = pol_ends(w, &P, root, pe, 5040);
        nnew = 0;
        for (int i = 0; i < n; i++)
            if (a_find(w, &pe[i]) < 0 && level_ok(w, &pe[i]) && nnew < 500) list[nfc + nnew++] = pe[i];
        double rep_until = t0 + w->kn.u * 0.95;
        a_set(w, list, nfc + nnew, nfc);
        w->cut = 0, w->deadline = rep_until;
        if (force(w, root, FULLMASK) && !w->cut) ok = 1;
        for (size_t i = 0; i < w->pool.cap && !ok && now() < rep_until; i++) {
            if (!w->pool.used[i] || w->pool.val[i] < 2) continue;
            int dup = 0;
            for (int q = 0; q < nnew && !dup; q++) dup = !bcmp(&list[nfc + q], &w->pool.t[i]);
            if (dup) continue;
            list[nfc + nnew] = w->pool.t[i];
            a_set(w, list, nfc + nnew + 1, nfc);
            w->cut = 0, w->deadline = now() + 0.3 < rep_until ? now() + 0.3 : rep_until;
            if (force(w, root, FULLMASK) && !w->cut) ok = 1, nnew++;
        }
        w->cut = 0;
        if (ok) ri->phase = 4, ri->polnew = nnew;
        else nnew = 0;
    }
    /* 2b. growth inside the limits */
    if (!ok) {
        for (int attempt = 0; attempt < 8 && now() < until && !ok; attempt++) {
            a_set(w, list, nfc, nfc);
            w->cut = 0, w->overflow = 0, w->deadline = until;
            w->maxnew = 8; /* growth is wide: give up beyond a few new boards */
            int gr = grow(w, root, FULLMASK);
            w->maxnew = 64;
            if (gr && !w->cut) {
                nnew = 0;
                for (int i = nfc; i < w->na && nnew < 512; i++) list[nfc + nnew++] = w->A[i].b;
                ri->polnew = nnew, ri->phase = 2, ok = 1;
            }
        }
        w->cut = 0;
    }
    if (!ok) goto done;
    /* 3. exact: drop new boards not needed, worst first */
    qsort(list + nfc, (size_t)nnew, sizeof(Board), cmp_score);
    double slack = until + w->kn.u; /* exact steps on a known strategy get extra time */
    a_set(w, list, nfc + nnew, nfc);
    w->cut = 0, w->deadline = slack;
    if (!force(w, root, FULLMASK)) {
        ok = 0, ri->phase = -1; /* cut (or a bug: a policy is a strategy) */
        goto done;
    }
    for (int i = 0; i < nnew;) {
        Board save = list[nfc + i];
        list[nfc + i] = list[nfc + nnew - 1];
        a_set(w, list, nfc + nnew - 1, nfc);
        w->cut = 0, w->deadline = slack;
        if (force(w, root, FULLMASK) && !w->cut) {
            nnew--; /* removed; list[nfc+i] now holds the last one, test it next */
        } else {
            list[nfc + nnew - 1] = list[nfc + i];
            list[nfc + i] = save;
            i++;
        }
    }
    /* 4. two new boards replaced by one inside the limits (exact G) */
    for (int again = 1; again && nnew >= 2 && now() < until;) {
        again = 0;
        for (int i = 0; i < nnew && !again; i++)
            for (int j = i + 1; j < nnew && !again; j++) {
                if (now() > until) break;
                Board *tmp = xmalloc(sizeof(Board) * (size_t)(nfc + nnew));
                int n = 0;
                for (int q = 0; q < nfc + nnew; q++)
                    if (q != nfc + i && q != nfc + j) tmp[n++] = list[q];
                a_set(w, tmp, n, nfc);
                w->cut = 0, w->deadline = until;
                Res g = G(w, root, FULLMASK, NULL, w->ident, w->na);
                int cut = w->cut;
                w->cut = 0;
                if (!cut && (g.all || g.v.n)) {
                    if (!g.all) {
                        int best = 0;
                        for (size_t q = 1; q < g.v.n; q++)
                            if (bscore(&g.v.v[q].b) < bscore(&g.v.v[best].b)) best = (int)q;
                        tmp[n++] = g.v.v[best].b;
                    }
                    memcpy(list, tmp, sizeof(Board) * (size_t)n);
                    nnew = n - nfc;
                    again = 1;
                }
                vfree(&g.v);
                free(tmp);
            }
    }
    /* 5. the final strategy and its ends */
    a_set(w, list, nfc + nnew, nfc);
    w->cut = 0, w->deadline = slack + w->kn.u;
    if (!force(w, root, FULLMASK) || w->cut) {
        ok = 0, ri->phase = -1;
        goto done;
    }
    {
        BSet seen = {0};
        bs_init(&seen, 4096);
        collect_ends(w, root, FULLMASK, &seen, ends);
        bs_free(&seen);
    }
    if (w->cut) {
        ok = 0, ri->phase = -1;
        goto done;
    }
    {
        Board *el = xmalloc(sizeof(Board) * (ends->n + 1));
        int n = 0;
        for (size_t i = 0; i < ends->cap; i++)
            if (ends->used[i]) el[n++] = ends->t[i];
        ri->chk = check_ends(root, el, n, 60, NULL);
        free(el);
        if (ri->chk != 1) ok = 0;
    }
    /* new boards actually used */
    ri->nnew = 0;
    for (size_t i = 0; i < ends->cap; i++)
        if (ends->used[i]) {
            int fi = 0;
            for (int q = 0; q < nfc && !fi; q++) fi = !bcmp(&list[q], &ends->t[i]);
            ri->nnew += !fi;
        }
done:
    free(list);
    ri->sec = now() - t0;
    if (!ok) ri->phase = -1;
    return ok;
}

/* ================================================================ the walk */

typedef struct {
    Board b;
    int cells, h, holes;
    char st; /* P pending, W in work, R resolved, S stuck */
    int parent, phase, nnew, tries;
    int *ends, nends;
} Node;

static struct {
    Node *v;
    int n, cap;
    BSet idx;   /* canonical board -> id */
    BSet stuck; /* canonical stuck boards */
    pthread_mutex_t lock;
    long resolutions, newboards, stuckcount, requeued, zero, checkfail, polfound, growfound, poolfound, retries,
        repaired;
    int *hist;
    long nh, hcap;
    double elapsed0, t0, until;
    int active, closed;
    Policy *lib;
    int nlib, libpos;
    long libhits;
    Knobs kn;
    char dir[3000];
} WK;

enum { LIBCAP = 1024 };
static const char *Z_FIRST = "15 6 7 2 1 1 1 1 7 1", *T_FIRST = "6 15 7 2 1 1 1 1 7 1";

static int add_node(const Board *b, char st, int parent) {
    Board cb = canon(b);
    int *v = bs_find(&WK.idx, &cb);
    if (v) return *v;
    if (WK.n == WK.cap) WK.cap = WK.cap ? WK.cap * 2 : 1024, WK.v = xrealloc(WK.v, (size_t)WK.cap * sizeof(Node));
    Node *nd = &WK.v[WK.n];
    memset(nd, 0, sizeof *nd);
    nd->b = cb, nd->cells = cells(&cb), nd->h = bheight(&cb), nd->holes = holes(&cb);
    nd->st = st, nd->parent = parent, nd->phase = -2;
    bs_put(&WK.idx, &cb, WK.n);
    return WK.n++;
}

static void hist_push(int v) {
    if (WK.nh == WK.hcap) WK.hcap = WK.hcap ? WK.hcap * 2 : 1024, WK.hist = xrealloc(WK.hist, (size_t)WK.hcap * sizeof(int));
    WK.hist[WK.nh++] = v;
}

static void stats_line(FILE *f) {
    int cnt[128] = {0};
    long sc = 0, sh = 0, sho = 0, nf = 0;
    int mxc = 0, mxh = 0, mxho = 0, mnc = 1 << 30;
    int hh[24] = {0}, ch[24] = {0}, hoh[8] = {0};
    for (int i = 0; i < WK.n; i++) {
        Node *nd = &WK.v[i];
        cnt[(int)nd->st]++;
        if (nd->st == 'S') continue;
        nf++, sc += nd->cells, sh += nd->h, sho += nd->holes;
        mxc = nd->cells > mxc ? nd->cells : mxc, mnc = nd->cells < mnc ? nd->cells : mnc;
        mxh = nd->h > mxh ? nd->h : mxh, mxho = nd->holes > mxho ? nd->holes : mxho;
        hh[nd->h < 23 ? nd->h : 23]++, ch[nd->cells / 10 < 23 ? nd->cells / 10 : 23]++, hoh[nd->holes < 7 ? nd->holes : 7]++;
    }
    long win = WK.nh < 300 ? WK.nh : 300, wsum = 0;
    for (long i = WK.nh - win; i < WK.nh; i++) wsum += WK.hist[i];
    fprintf(f,
            "t %.0fs | resolutions %ld (zero-new %ld, policy %ld, pool %ld, repair %ld, grow %ld) | F %ld (R %d P %d W %d) stuck %d | "
            "new/res %.3f, last %ld: %.3f | requeued %ld retries %ld checkfail %ld | library %d, hits %ld\n",
            WK.elapsed0 + now() - WK.t0, WK.resolutions, WK.zero, WK.polfound, WK.poolfound, WK.repaired, WK.growfound, nf, cnt['R'], cnt['P'],
            cnt['W'], cnt['S'], WK.resolutions ? (double)WK.newboards / WK.resolutions : 0.0, win,
            win ? (double)wsum / win : 0.0, WK.requeued, WK.retries, WK.checkfail, WK.nlib, WK.libhits);
    if (nf) {
        fprintf(f, "  F shape: cells %d..%d mean %.1f; height mean %.2f max %d; holes mean %.2f max %d\n", mnc, mxc,
                (double)sc / nf, (double)sh / nf, mxh, (double)sho / nf, mxho);
        fprintf(f, "  height hist:");
        for (int i = 0; i <= mxh && i < 24; i++) fprintf(f, " %d:%d", i, hh[i]);
        fprintf(f, "\n  cells/10 hist:");
        for (int i = 0; i <= mxc / 10 && i < 24; i++) fprintf(f, " %d:%d", i * 10, ch[i]);
        fprintf(f, "\n  holes hist:");
        for (int i = 0; i <= mxho && i < 8; i++) fprintf(f, " %d:%d", i, hoh[i]);
        fprintf(f, "\n");
    }
    fflush(f);
}

static void save_lib(void);
static void save_state(void) {
    char path[3100], tmp[3100];
    snprintf(path, sizeof path, "%s/state.txt", WK.dir);
    snprintf(tmp, sizeof tmp, "%s/state.tmp", WK.dir);
    FILE *f = fopen(tmp, "w");
    if (!f) {
        perror(tmp);
        return;
    }
    Knobs *k = &WK.kn;
    fprintf(f, "levelwalk-state 1\n");
    fprintf(f, "knobs %d %d %d %g %g %g %d %d %llu %g %d\n", k->C, k->H, k->K, k->u, k->w, k->run, k->g, k->qlow,
            (unsigned long long)k->seed, k->wc, k->R);
    fprintf(f, "counters %ld %ld %ld %ld %ld %ld %ld %ld %.1f %ld %ld %ld\n", WK.resolutions, WK.newboards, WK.stuckcount,
            WK.requeued, WK.zero, WK.checkfail, WK.polfound, WK.growfound, WK.elapsed0 + now() - WK.t0, WK.libhits, WK.poolfound, WK.repaired);
    fprintf(f, "hist %ld", WK.nh);
    for (long i = 0; i < WK.nh; i++) fprintf(f, " %d", WK.hist[i]);
    fprintf(f, "\n");
    for (int i = 0; i < WK.n; i++) {
        Node *nd = &WK.v[i];
        char st = nd->st == 'W' ? 'P' : nd->st;
        fprintf(f, "n %d %c %d %d %d %d | ", i, st, nd->parent, nd->phase, nd->nnew, nd->tries);
        print_board(f, &nd->b);
        fprintf(f, " |");
        if (st == 'R')
            for (int e = 0; e < nd->nends; e++) fprintf(f, " %d", nd->ends[e]);
        fprintf(f, "\n");
    }
    fclose(f);
    rename(tmp, path);
    save_lib();
}

static void save_lib(void) {
    char path[3100], tmp[3100];
    snprintf(path, sizeof path, "%s/library.bin", WK.dir);
    snprintf(tmp, sizeof tmp, "%s/library.tmp", WK.dir);
    FILE *f = fopen(tmp, "wb");
    if (!f) return;
    fwrite(&WK.libpos, sizeof(int), 1, f);
    fwrite(WK.lib, sizeof(Policy), (size_t)WK.nlib, f);
    fclose(f);
    rename(tmp, path);
}
static void load_lib(void) {
    char path[3100];
    snprintf(path, sizeof path, "%s/library.bin", WK.dir);
    FILE *f = fopen(path, "rb");
    if (!f) return;
    if (fread(&WK.libpos, sizeof(int), 1, f) == 1) WK.nlib = (int)fread(WK.lib, sizeof(Policy), LIBCAP, f);
    fclose(f);
}

/* returns 1 if a state was loaded */
static int load_state(Knobs *kn) {
    char path[3100];
    snprintf(path, sizeof path, "%s/state.txt", WK.dir);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    size_t cap = 1 << 22;
    char *line = xmalloc(cap);
    while (fgets(line, (int)cap, f)) {
        if (!strncmp(line, "knobs ", 6)) {
            unsigned long long sd;
            sscanf(line + 6, "%d %d %d %lf %lf %lf %d %d %llu %lf %d", &kn->C, &kn->H, &kn->K, &kn->u, &kn->w,
                   &kn->run, &kn->g, &kn->qlow, &sd, &kn->wc, &kn->R);
            kn->seed = sd;
        } else if (!strncmp(line, "counters ", 9)) {
            sscanf(line + 9, "%ld %ld %ld %ld %ld %ld %ld %ld %lf %ld %ld %ld", &WK.resolutions, &WK.newboards, &WK.stuckcount,
                   &WK.requeued, &WK.zero, &WK.checkfail, &WK.polfound, &WK.growfound, &WK.elapsed0, &WK.libhits, &WK.poolfound, &WK.repaired);
        } else if (!strncmp(line, "hist ", 5)) {
            char *s = line + 5, *e;
            long n = strtol(s, &e, 10);
            s = e;
            for (long i = 0; i < n; i++) hist_push((int)strtol(s, &s, 10));
        } else if (!strncmp(line, "n ", 2)) {
            int id, parent, phase, nnew, tries = 0;
            char st;
            if (sscanf(line + 2, "%d %c %d %d %d %d", &id, &st, &parent, &phase, &nnew, &tries) < 5) continue;
            char *bar = strchr(line, '|');
            Board b;
            const char *rest = bar ? parse_board(bar + 1, &b) : NULL;
            if (!rest) continue;
            int got = add_node(&b, st, parent);
            if (got != id) {
                fprintf(stderr, "state file: node ids out of order\n");
                exit(2);
            }
            Node *nd = &WK.v[id];
            nd->phase = phase, nd->nnew = nnew, nd->tries = tries;
            if (st == 'S') bs_put(&WK.stuck, &nd->b, id);
            if (st == 'R') {
                const char *s = strchr(rest, '|');
                s = s ? s + 1 : rest;
                int tmp[100000], ne = 0;
                char *e;
                for (;;) {
                    long v = strtol(s, &e, 10);
                    if (e == s) break;
                    if (ne < 100000) tmp[ne++] = (int)v;
                    s = e;
                }
                nd->ends = xmalloc(sizeof(int) * (size_t)(ne ? ne : 1)), nd->nends = ne;
                memcpy(nd->ends, tmp, sizeof(int) * (size_t)ne);
            }
        }
    }
    free(line);
    fclose(f);
    return 1;
}

static void append_file(const char *name, const char *text) {
    char path[3100];
    snprintf(path, sizeof path, "%s/%s", WK.dir, name);
    FILE *f = fopen(path, "a");
    if (f) fputs(text, f), fclose(f);
}

/* the next board to resolve (under the lock); -1 if none pending */
static int pick(void) {
    int best = -1, bs = 1 << 30;
    for (int i = 0; i < WK.n; i++) {
        if (WK.v[i].st != 'P') continue;
        if (!WK.kn.qlow) return i;
        int s = bscore(&WK.v[i].b);
        if (s < bs) bs = s, best = i;
    }
    return best;
}

static void make_stuck(int id) {
    Node *nd = &WK.v[id];
    nd->st = 'S', nd->phase = -1;
    bs_put(&WK.stuck, &nd->b, id);
    WK.stuckcount++;
    char line[400];
    int n = sprint_board(line, &nd->b);
    snprintf(line + n, sizeof line - (size_t)n, " | id %d parent %d cells %d height %d holes %d\n", id, nd->parent,
             nd->cells, nd->h, nd->holes);
    append_file("stuck.txt", line);
    for (int i = 0; i < WK.n; i++) {
        Node *o = &WK.v[i];
        if (o->st != 'R') continue;
        for (int e = 0; e < o->nends; e++)
            if (o->ends[e] == id) {
                o->st = 'P', WK.requeued++;
                break;
            }
    }
}

static void *walk_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    W *w = xmalloc(sizeof(W));
    w_init(w, 20);
    w->kn = WK.kn;
    w->rng = WK.kn.seed * 0x9E3779B97F4A7C15ull + (uint64_t)tid * 7919 + 1;
    BSet ends = {0};
    bs_init(&ends, 1024);
    Board *fc = NULL;
    size_t fccap = 0;
    w->lib = xmalloc(sizeof(Policy) * LIBCAP);
    for (;;) {
        pthread_mutex_lock(&WK.lock);
        if (now() > WK.until - 1) {
            pthread_mutex_unlock(&WK.lock);
            break;
        }
        int id = pick();
        if (id < 0) {
            if (!WK.active) WK.closed = 1;
            int stop = WK.closed;
            pthread_mutex_unlock(&WK.lock);
            if (stop) break;
            struct timespec ts = {0, 50000000};
            nanosleep(&ts, NULL);
            continue;
        }
        Node *nd = &WK.v[id];
        nd->st = 'W', WK.active++;
        Board root = nd->b;
        int rc = nd->cells;
        w->kn.u = WK.kn.u * (1 + nd->tries); /* a retry gets a larger budget */
        if (fccap < (size_t)WK.n + 1) fccap = (size_t)WK.n * 2 + 16, fc = xrealloc(fc, fccap * sizeof(Board));
        int nfc = 0;
        for (int i = 0; i < WK.n; i++) {
            Node *o = &WK.v[i];
            if (o->st == 'S') continue;
            int diff = rc + 28 - o->cells;
            if (diff < 0 || diff % 10) continue;
            fc[nfc++] = o->b;
        }
        memcpy(w->lib, WK.lib, sizeof(Policy) * (size_t)WK.nlib);
        w->nlib = WK.nlib;
        bs_clear(&w->forbid);
        for (size_t i = 0; i < WK.stuck.cap; i++)
            if (WK.stuck.used[i]) bs_put(&w->forbid, &WK.stuck.t[i], 1);
        pthread_mutex_unlock(&WK.lock);
        /* reach filter */
        SrcB src;
        prep_src(&src, &root);
        int m = 0;
        for (int i = 0; i < nfc; i++) {
            Board mi = mirror(&fc[i]);
            if (reach(&src, 7, &fc[i], &mi, cells(&fc[i]))) fc[m++] = fc[i];
        }
        nfc = m;
        RInfo ri;
        int ok = resolve(w, &root, fc, nfc, &ends, &ri);
        /* commit */
        pthread_mutex_lock(&WK.lock);
        WK.active--;
        nd = &WK.v[id];
        if (ri.chk == 0) WK.checkfail++;
        if (!ok && nd->tries < WK.kn.R + (id < 2 ? 3 : 0)) {
            nd->tries++, nd->st = 'P', WK.retries++;
        } else if (!ok) {
            make_stuck(id);
        } else {
            int conflict = 0;
            for (size_t i = 0; i < ends.cap && !conflict; i++) {
                if (!ends.used[i]) continue;
                int *v = bs_find(&WK.idx, &ends.t[i]);
                if (v && WK.v[*v].st == 'S') conflict = 1;
            }
            if (conflict) {
                nd->st = 'P', WK.requeued++;
            } else {
                int *el = xmalloc(sizeof(int) * (ends.n + 1)), ne = 0, added = 0;
                for (size_t i = 0; i < ends.cap; i++) {
                    if (!ends.used[i]) continue;
                    int before = WK.n;
                    int e = add_node(&ends.t[i], 'P', id);
                    added += WK.n > before;
                    el[ne++] = e;
                }
                nd = &WK.v[id]; /* add_node may move the array */
                free(nd->ends);
                nd->ends = el, nd->nends = ne, nd->st = 'R', nd->phase = ri.phase, nd->nnew = added;
                WK.resolutions++, WK.newboards += added;
                WK.zero += added == 0, WK.polfound += ri.phase == 1, WK.growfound += ri.phase == 2;
                WK.libhits += ri.phase == 1 && ri.libhit;
                WK.poolfound += ri.phase == 3, WK.repaired += ri.phase == 4;
                if (ri.phase == 1 && !ri.libhit) { /* a new policy joins the library */
                    WK.lib[WK.libpos] = w->last;
                    WK.libpos = (WK.libpos + 1) % LIBCAP;
                    if (WK.nlib < LIBCAP) WK.nlib++;
                }
                hist_push(added);
            }
        }
        pthread_mutex_unlock(&WK.lock);
    }
    bs_free(&ends);
    free(fc);
    free(w->lib);
    w_free(w);
    free(w);
    return NULL;
}

static int mode_run(int argc, char **argv) {
    Knobs kn = {50, 8, 2, 6, 0.002, 2.5, 1, 0, 1, 0, 1};
    Knobs given;
    int set[11] = {0}, threads = 1;
    double secs = 60;
    memset(&given, 0, sizeof given);
    for (int a = 2; a + 1 < argc; a += 2) {
        const char *f = argv[a], *v = argv[a + 1];
        if (!strcmp(f, "-d")) snprintf(WK.dir, sizeof WK.dir, "%s", v);
        else if (!strcmp(f, "-s")) secs = atof(v);
        else if (!strcmp(f, "-t")) threads = atoi(v);
        else if (!strcmp(f, "-C")) given.C = atoi(v), set[0] = 1;
        else if (!strcmp(f, "-H")) given.H = atoi(v), set[1] = 1;
        else if (!strcmp(f, "-K")) given.K = atoi(v), set[2] = 1;
        else if (!strcmp(f, "-u")) given.u = atof(v), set[3] = 1;
        else if (!strcmp(f, "-w")) given.w = atof(v), set[4] = 1;
        else if (!strcmp(f, "-a")) given.run = atof(v), set[5] = 1;
        else if (!strcmp(f, "-g")) given.g = atoi(v), set[6] = 1;
        else if (!strcmp(f, "-c")) given.wc = atof(v), set[9] = 1;
        else if (!strcmp(f, "-R")) given.R = atoi(v), set[10] = 1;
        else if (!strcmp(f, "-q")) given.qlow = !strcmp(v, "low"), set[7] = 1;
        else if (!strcmp(f, "-r")) given.seed = strtoull(v, NULL, 10), set[8] = 1;
        else {
            fprintf(stderr, "unknown option %s\n", f);
            return 2;
        }
    }
    if (!WK.dir[0]) {
        fprintf(stderr, "run: -d DIR required\n");
        return 2;
    }
    if (threads < 1) threads = 1;
    if (threads > 4) threads = 4;
    char cmd[3200];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", WK.dir);
    if (system(cmd)) return 2;
    pthread_mutex_init(&WK.lock, NULL);
    bs_init(&WK.idx, 1024), bs_init(&WK.stuck, 64);
    WK.lib = xmalloc(sizeof(Policy) * LIBCAP);
    load_lib();
    int resumed = load_state(&kn);
    if (set[0]) kn.C = given.C;
    if (set[1]) kn.H = given.H;
    if (set[2]) kn.K = given.K;
    if (set[3]) kn.u = given.u;
    if (set[4]) kn.w = given.w;
    if (set[5]) kn.run = given.run;
    if (set[6]) kn.g = given.g;
    if (set[7]) kn.qlow = given.qlow;
    if (set[8]) kn.seed = given.seed;
    if (set[9]) kn.wc = given.wc;
    if (set[10]) kn.R = given.R;
    if (resumed) kn.seed += (uint64_t)WK.resolutions; /* fresh random choices on resume */
    WK.kn = kn;
    if (!resumed) {
        Board z, t;
        parse_board(Z_FIRST, &z), parse_board(T_FIRST, &t);
        add_node(&z, 'P', -1), add_node(&t, 'P', -1);
    }
    for (int i = 0; i < WK.n; i++)
        if (WK.v[i].st == 'W') WK.v[i].st = 'P';
    WK.t0 = now(), WK.until = WK.t0 + secs;
    char hdr[400];
    snprintf(hdr, sizeof hdr,
             "# %s: C %d H %d K %d u %g w %g c %g run %g g %d R %d queue %s seed %llu threads %d secs %g\n",
             resumed ? "resume" : "start", kn.C, kn.H, kn.K, kn.u, kn.w, kn.wc, kn.run, kn.g, kn.R,
             kn.qlow ? "low" : "fifo", (unsigned long long)kn.seed, threads, secs);
    append_file("walk.log", hdr);
    fputs(hdr, stderr);
    pthread_t th[4];
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 64u << 20);
    for (int i = 0; i < threads; i++) pthread_create(&th[i], &at, walk_worker, (void *)(intptr_t)i);
    double last_log = now(), last_save = now();
    for (;;) {
        struct timespec ts = {0, 200000000};
        nanosleep(&ts, NULL);
        pthread_mutex_lock(&WK.lock);
        int closed = WK.closed;
        int over = now() > WK.until;
        if (now() - last_log > 30) {
            char path[3100];
            snprintf(path, sizeof path, "%s/walk.log", WK.dir);
            FILE *f = fopen(path, "a");
            if (f) stats_line(f), fclose(f);
            stats_line(stderr);
            last_log = now();
        }
        if (now() - last_save > 120) save_state(), last_save = now();
        pthread_mutex_unlock(&WK.lock);
        if (closed || over) break;
    }
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    pthread_mutex_lock(&WK.lock);
    save_state();
    char path[3100];
    snprintf(path, sizeof path, "%s/walk.log", WK.dir);
    FILE *f = fopen(path, "a");
    if (f) {
        fprintf(f, "# end of call: %s\n", WK.closed ? "CLOSED (queue empty)" : "cut by -s (rerun to resume)");
        stats_line(f);
        fclose(f);
    }
    stats_line(stdout);
    printf("%s\n", WK.closed ? "walk CLOSED: queue empty" : "walk cut by the time limit (rerun to resume)");
    pthread_mutex_unlock(&WK.lock);
    return 0;
}

static int mode_stats(int argc, char **argv) {
    for (int a = 2; a + 1 < argc; a += 2)
        if (!strcmp(argv[a], "-d")) snprintf(WK.dir, sizeof WK.dir, "%s", argv[a + 1]);
    Knobs kn;
    memset(&kn, 0, sizeof kn);
    bs_init(&WK.idx, 1024), bs_init(&WK.stuck, 64);
    if (!load_state(&kn)) {
        fprintf(stderr, "no state in %s\n", WK.dir);
        return 2;
    }
    WK.t0 = now();
    printf("knobs: C %d H %d K %d u %g w %g run %g g %d queue %s\n", kn.C, kn.H, kn.K, kn.u, kn.w, kn.run, kn.g,
           kn.qlow ? "low" : "fifo");
    stats_line(stdout);
    return 0;
}

/* ================================================================ close: the exact greatest closed subset */

typedef struct {
    int *ids, n;
    char *inX;     /* by node id */
    char *keep;    /* result of this round, by position */
    Board *X;
    int nX;
    atomic_int next;
    atomic_int fails;
} CloseJob;
static CloseJob CJ;

static int ends_inside(const Node *nd) {
    if (nd->st != 'R') return 0;
    for (int e = 0; e < nd->nends; e++)
        if (!CJ.inX[nd->ends[e]]) return 0;
    return 1;
}

static void *close_worker(void *arg) {
    (void)arg;
    W *w = xmalloc(sizeof(W));
    w_init(w, 21);
    w->kn.C = w->kn.H = w->kn.K = 1 << 20;
    a_set(w, CJ.X, CJ.nX, CJ.nX);
    for (;;) {
        int i = atomic_fetch_add(&CJ.next, 1);
        if (i >= CJ.n) break;
        Node *nd = &WK.v[CJ.ids[i]];
        if (ends_inside(nd)) {
            CJ.keep[i] = 1;
            continue;
        }
        w->cut = 0, w->deadline = 1e300;
        CJ.keep[i] = (char)force(w, &nd->b, FULLMASK);
    }
    w_free(w);
    free(w);
    return NULL;
}

static void *verify_worker(void *arg) {
    (void)arg;
    W *w = xmalloc(sizeof(W));
    w_init(w, 21);
    w->kn.C = w->kn.H = w->kn.K = 1 << 20;
    a_set(w, CJ.X, CJ.nX, CJ.nX);
    BSet ends = {0}, seen = {0};
    bs_init(&ends, 1024), bs_init(&seen, 4096);
    for (;;) {
        int i = atomic_fetch_add(&CJ.next, 1);
        if (i >= CJ.n) break;
        Node *nd = &WK.v[CJ.ids[i]];
        bs_clear(&ends), bs_clear(&seen);
        w->cut = 0, w->deadline = 1e300;
        if (!force(w, &nd->b, FULLMASK)) {
            CJ.keep[i] = 0, atomic_fetch_add(&CJ.fails, 1);
            continue;
        }
        collect_ends(w, &nd->b, FULLMASK, &seen, &ends);
        Board *el = xmalloc(sizeof(Board) * (ends.n + 1));
        int n = 0;
        for (size_t q = 0; q < ends.cap; q++)
            if (ends.used[q]) el[n++] = ends.t[q];
        int r = check_ends(&nd->b, el, n, 600, NULL);
        CJ.keep[i] = (char)(r == 1);
        if (r != 1) atomic_fetch_add(&CJ.fails, 1);
        /* the ends, as node ids, for the output */
        free(nd->ends);
        nd->ends = xmalloc(sizeof(int) * (size_t)(n + 1)), nd->nends = n;
        for (int q = 0; q < n; q++) nd->ends[q] = *bs_find(&WK.idx, &el[q]);
        free(el);
    }
    bs_free(&ends), bs_free(&seen);
    w_free(w);
    free(w);
    return NULL;
}

static int mode_close(int argc, char **argv) {
    const char *out = NULL;
    int threads = 1, all = 0; /* -a 1: start from every board seen, stuck ones included */
    for (int a = 2; a + 1 < argc; a += 2) {
        if (!strcmp(argv[a], "-d")) snprintf(WK.dir, sizeof WK.dir, "%s", argv[a + 1]);
        else if (!strcmp(argv[a], "-o")) out = argv[a + 1];
        else if (!strcmp(argv[a], "-t")) threads = atoi(argv[a + 1]);
        else if (!strcmp(argv[a], "-a")) all = atoi(argv[a + 1]);
    }
    if (threads < 1) threads = 1;
    if (threads > 4) threads = 4;
    Knobs kn;
    memset(&kn, 0, sizeof kn);
    bs_init(&WK.idx, 1024), bs_init(&WK.stuck, 64);
    if (!load_state(&kn)) {
        fprintf(stderr, "no state in %s\n", WK.dir);
        return 2;
    }
    double t0 = now();
    CJ.inX = calloc((size_t)WK.n, 1);
    CJ.ids = xmalloc(sizeof(int) * (size_t)WK.n);
    CJ.keep = xmalloc((size_t)WK.n);
    CJ.X = xmalloc(sizeof(Board) * (size_t)WK.n);
    for (int i = 0; i < WK.n; i++) CJ.inX[i] = all || WK.v[i].st != 'S';
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 64u << 20);
    for (int round = 1;; round++) {
        CJ.n = 0, CJ.nX = 0;
        for (int i = 0; i < WK.n; i++)
            if (CJ.inX[i]) CJ.ids[CJ.n++] = i, CJ.X[CJ.nX++] = WK.v[i].b;
        if (!CJ.n) break;
        atomic_init(&CJ.next, 0);
        pthread_t th[4];
        for (int i = 0; i < threads; i++) pthread_create(&th[i], &at, close_worker, NULL);
        for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
        int removed = 0;
        for (int i = 0; i < CJ.n; i++)
            if (!CJ.keep[i]) CJ.inX[CJ.ids[i]] = 0, removed++;
        fprintf(stderr, "round %d: %d of %d boards forced into the set (%.0f s)\n", round, CJ.n - removed, CJ.n,
                now() - t0);
        if (!removed) break;
    }
    /* independent check of every survivor against its walked ends */
    atomic_init(&CJ.next, 0), atomic_init(&CJ.fails, 0);
    if (CJ.n) {
        pthread_t th[4];
        for (int i = 0; i < threads; i++) pthread_create(&th[i], &at, verify_worker, NULL);
        for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    }
    Board z, t;
    parse_board(Z_FIRST, &z), parse_board(T_FIRST, &t);
    Board cz = canon(&z), ct = canon(&t);
    int *iz = bs_find(&WK.idx, &cz), *it = bs_find(&WK.idx, &ct);
    int hz = iz && CJ.inX[*iz], ht = it && CJ.inX[*it];
    int fails = atomic_load(&CJ.fails);
    printf("close: greatest closed subset of the %d %s boards: %d boards; independent check %s (%d fail); "
           "z_first %s, t_first %s (%.0f s)\n",
           all ? WK.n : WK.n - (int)WK.stuck.n, all ? "seen" : "non-stuck", CJ.n, fails ? "FAILED" : "OK", fails, hz ? "IN" : "out", ht ? "IN" : "out",
           now() - t0);
    if (out && CJ.n) {
        FILE *f = fopen(out, "w");
        char path[4200];
        snprintf(path, sizeof path, "%s.ends", out);
        FILE *g = fopen(path, "w");
        int order[2] = {hz ? *iz : -1, ht ? *it : -1};
        for (int pass = 0; pass < 2; pass++)
            for (int i = 0; i < CJ.n; i++) {
                int id = CJ.ids[i];
                int first = id == order[0] || id == order[1];
                if (pass == 0 ? !first : first) continue;
                print_board(f, &WK.v[id].b), fputc('\n', f);
                print_board(g, &WK.v[id].b);
                fprintf(g, " |");
                for (int e = 0; e < WK.v[id].nends; e++) {
                    fprintf(g, e ? "; " : " ");
                    print_board(g, &WK.v[WK.v[id].ends[e]].b);
                }
                fputc('\n', g);
            }
        fclose(f), fclose(g);
        printf("wrote %s and %s\n", out, path);
    }
    return fails ? 1 : 0;
}

/* one board against a family file (debugging and tuning): levelwalk one -b BOARD [-f FAMILY] [knobs] */
static int mode_one(int argc, char **argv) {
    Knobs kn = {50, 8, 2, 6, 0.002, 2.5, 1, 0, 1, 0, 1};
    const char *bs = NULL, *fam = NULL;
    for (int a = 2; a + 1 < argc; a += 2) {
        const char *f = argv[a], *v = argv[a + 1];
        if (!strcmp(f, "-b")) bs = v;
        else if (!strcmp(f, "-f")) fam = v;
        else if (!strcmp(f, "-C")) kn.C = atoi(v);
        else if (!strcmp(f, "-H")) kn.H = atoi(v);
        else if (!strcmp(f, "-K")) kn.K = atoi(v);
        else if (!strcmp(f, "-u")) kn.u = atof(v);
        else if (!strcmp(f, "-w")) kn.w = atof(v);
        else if (!strcmp(f, "-a")) kn.run = atof(v);
        else if (!strcmp(f, "-g")) kn.g = atoi(v);
        else if (!strcmp(f, "-c")) kn.wc = atof(v);
        else if (!strcmp(f, "-r")) kn.seed = strtoull(v, NULL, 10);
    }
    Board root;
    if (!bs || !parse_board(bs, &root)) return 2;
    root = canon(&root);
    Board *fc = xmalloc(sizeof(Board) * 100000);
    int nfc = 0;
    if (fam) {
        FILE *f = fopen(fam, "r");
        char line[4096];
        while (f && fgets(line, sizeof line, f) && nfc < 100000) {
            Board b;
            if (line[0] != '#' && parse_board(line, &b)) fc[nfc++] = canon(&b);
        }
        if (f) fclose(f);
    }
    SrcB src;
    prep_src(&src, &root);
    int m = 0;
    for (int i = 0; i < nfc; i++) {
        Board mi = mirror(&fc[i]);
        if (reach(&src, 7, &fc[i], &mi, cells(&fc[i]))) fc[m++] = fc[i];
    }
    W *w = xmalloc(sizeof(W));
    w_init(w, 20);
    w->kn = kn;
    w->rng = kn.seed * 0x9E3779B97F4A7C15ull + 1;
    BSet ends = {0};
    bs_init(&ends, 1024);
    if (getenv("LW_G")) { /* time the exact one-new G under the limits */
        a_set(w, fc, m, m);
        double t0 = now();
        w->deadline = t0 + kn.u;
        Res g = G(w, &root, FULLMASK, NULL, w->ident, w->na);
        printf("G: %s, all %d, %zu boards, %llu G nodes, %.2f s\n", w->cut ? "CUT" : "done", g.all, g.v.n,
               (unsigned long long)w->gnodes, now() - t0);
        for (size_t i = 0; i < g.v.n && i < 10; i++) {
            print_board(stdout, &g.v.v[i].b);
            printf("   cells %d height %d holes %d\n", cells(&g.v.v[i].b), bheight(&g.v.v[i].b), holes(&g.v.v[i].b));
        }
        return 0;
    }
    RInfo ri;
    int ok = resolve(w, &root, fc, m, &ends, &ri);
    printf("resolve %s: phase %d, policy new %d, final new %d, check %d, %.1f s; %d candidates of F; "
           "best loss-free policy outside the limits: %d boards outside\n",
           ok ? "OK" : "STUCK", ri.phase, ri.polnew, ri.nnew, ri.chk, ri.sec, m, w->nearbad);
    for (size_t i = 0; i < ends.cap; i++)
        if (ends.used[i]) {
            print_board(stdout, &ends.t[i]);
            printf("   cells %d height %d holes %d\n", cells(&ends.t[i]), bheight(&ends.t[i]), holes(&ends.t[i]));
        }
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    build_moves();
    build_check_pieces();
    if (argc < 2) goto usage;
    if (!strcmp(argv[1], "one")) return mode_one(argc, argv);
    if (!strcmp(argv[1], "run")) return mode_run(argc, argv);
    if (!strcmp(argv[1], "stats")) return mode_stats(argc, argv);
    if (!strcmp(argv[1], "close")) return mode_close(argc, argv);
usage:
    fprintf(stderr, "usage: levelwalk run -d DIR [-s SEC] [-t THREADS] [-C CELLS] [-H HEIGHT] [-K HOLES] [-u SEC]\n"
                    "                     [-w W] [-a RUNSEC] [-g TARGET] [-q fifo|low] [-r SEED]\n"
                    "       levelwalk stats -d DIR\n"
                    "       levelwalk close -d DIR [-o FILE] [-t THREADS] [-a 1]\n");
    return 2;
}
