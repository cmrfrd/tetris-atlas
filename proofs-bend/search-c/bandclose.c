/*
 * bandclose.c: is there a small closed set of narrow, level bag-boundary boards?
 *
 * A closed set X (boards up to left-right mirror image) is one where every board of X can force
 * one whole bag -- a legal non-losing hard drop at every reveal, for every one of the 5,040
 * orders, the player seeing only the current piece and the kinds left -- to end on a board of X
 * or the mirror image of one. The real game: 20 rows, 10 columns, any holes, no cap. A closed set
 * that layer 1 (z_first, t_first) can reach closes the open leaves of Proofs/InfinitePlay.bend.
 *
 * Build (from the repository root):
 *   cc -O3 -march=native -std=c11 -pthread proofs-bend/search-c/bandclose.c -o artifacts/worker-2/bandclose/bin/bandclose
 *
 * The engine (drop), the necessary condition `reach`, the policy annealing and the independent
 * checker (cdrop, cforce, check_ends) are copied from width.c; `xtest` compares its two engines.
 *
 * The band. Cells between L and C, height at most H, holes at most K (-L -C -H -K). It is a
 * search knob only: it chooses which boards are collected and which end boards the policy search
 * prefers. No result statement depends on it: `close` decides force exactly in the uncapped game,
 * and `verify` checks a family without it.
 *
 * Modes:
 *   collect -i SEEDS -o OUT [-s SEC] [-t T] [-u SEC] [-n N] [-P PREF] [-e 0|1] [-W BW] [-N NW]
 *       For each board (seeds first, then every in-band end board found, breadth first): a narrow
 *       one-bag strategy by annealing over bag-state policies (width.c), the end boards priced
 *       1 when in the band and already known (or in PREF), 1 + NW when in the band and new,
 *       1 + BW (1 + d) outside the band, d = excess cells / 10 + excess height + excess holes; then the exact shrink (drop every end board whose removal keeps
 *       the root forced) and an exact force of the root into the end set. One line per board:
 *       "board | ok N IN KNOWN | e1; e2; ... | sec" (IN = end boards in the band, KNOWN = end
 *       boards already known when the board was done) or "board | none ||".
 *       Resumable: boards in OUT are done; their in-band ends are queued again.
 *       -R SEC: first the exact force of the board into the known in-band boards (a snapshot of
 *       the roots and ends found so far, rebuilt as it grows), at most SEC seconds; when it holds,
 *       the strategy's end set is shrunk exactly and used (time field marked R), no annealing.
 *       -g SEC: then the exact band oracle bforce (no strategy into the band at all: "noband",
 *       exact) and grow_band, a narrow strategy whose every end board is in the band (marked B),
 *       its end set starting empty, or (-Y 1) from the known boards, or (-Y 2) the oracle only;
 *       at most SEC seconds.
 *       Annealing (-u SEC, 0 = off) only if these fail or are off.
 *       -F 1: queue the end boards of a board only when all of them are in the band (only such
 *       boards can survive `close`, so only their ends are worth expanding).
 *   close -i IN[,IN..] -d DIR [-s SEC] [-x SEC] [-t T] [-A EXTRA]
 *       U = the in-band boards of the collect files (roots and ends) plus EXTRA. The greatest
 *       closed subset of U: round by round, every board not forced into the current set (and the
 *       mirror images) is removed (Jacobi rounds). A board whose recorded end set lies in the
 *       current set is kept without search; otherwise the exact AND-OR force decides, and a
 *       forced board records the end set of the strategy found. A board whose search exceeds -x
 *       seconds is removed (counted as cut): the result is still a closed set, perhaps not the
 *       greatest. Rounds go to DIR/round_R.txt, decisions inside a round to DIR/round_R.part
 *       (resume), the fixed point to DIR/closed.txt.
 *   verify -i FAMILY [-e 0]
 *       (-e 0: the forward check only, no membership) every line "board | ok .. | ends": each end board (or its mirror) is a board of FAMILY
 *       and the independent checker forces the board into its ends. Band-free.
 *   bandforce -i LIST -o OUT [-x SEC] [-t T] BAND
 *       exact: can the board force every order to end inside the band (any width)? The prune
 *       is sound (cells, height and holes that clears can remove at most); "noband" is exact for
 *       that band, "band N" gives the size of the end set of one such strategy.
 *   pair -i PAIRS -o OUT [-u SEC] [-t T] BAND
 *       lines "b0 ; b1" (siblings): end sets found apart, then jointly (each board re-searched with
 *       the other's policy fixed and its end boards free of charge); the two union sizes.
 *   shrink -i CLOSED -o OUT [-r ROOTS]
 *       remove boards one at a time and take the greatest closed subset of the rest (exact),
 *       keeping it while it is non-empty and holds ROOTS.
 *
 * Exact force with tens of thousands of targets: force(B, S, T) is the AND-OR search of width.c
 * with a memo on (board, kinds left). The targets are bucketed by cell count; at the root only
 * the buckets cells(B) + 4k - 10c are scanned with `reach`, and every child filters its parent's
 * surviving list (sound: reach is necessary and inherited). At one piece left the drops are
 * looked up in a hash of the targets. False memo entries stay valid while the target set only
 * shrinks (close rounds); true entries are valid for one target set.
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

enum { MAXE = 512 };

/* ================================================================ band (a search knob) */

typedef struct {
    int L, C, H, K;
} Band;
static Band BAND = {10, 60, 8, 4};

static int inband(const Board *b) {
    int n = cells(b);
    return n >= BAND.L && n <= BAND.C && bheight(b) <= BAND.H && holes(b) <= BAND.K;
}

/* ================================================================ shared insert-only set
 * Adds under a mutex; reads take no lock (a slot is published by a release store of its state). */

typedef struct {
    Board b;
    _Atomic uint32_t state; /* 0 empty, 2 ready */
} SEnt;
typedef struct {
    SEnt *t;
    size_t cap;
    size_t n;
    pthread_mutex_t lock;
} SSet;

static void ss_init(SSet *s, size_t cap) {
    s->cap = cap, s->n = 0;
    s->t = calloc(cap, sizeof(SEnt));
    if (!s->t) {
        fprintf(stderr, "out of memory (set)\n");
        exit(2);
    }
    pthread_mutex_init(&s->lock, NULL);
}
static int ss_has(const SSet *s, const Board *b) {
    size_t i = bhash(b) & (s->cap - 1);
    for (;;) {
        uint32_t st = atomic_load_explicit(&s->t[i].state, memory_order_acquire);
        if (!st) return 0;
        if (!bcmp(&s->t[i].b, b)) return 1;
        i = (i + 1) & (s->cap - 1);
    }
}
/* 1 if inserted */
static int ss_add(SSet *s, const Board *b) {
    pthread_mutex_lock(&s->lock);
    if (ss_has(s, b)) {
        pthread_mutex_unlock(&s->lock);
        return 0;
    }
    if (2 * (s->n + 1) > s->cap) {
        fprintf(stderr, "shared set full\n");
        exit(2);
    }
    size_t i = bhash(b) & (s->cap - 1);
    while (atomic_load_explicit(&s->t[i].state, memory_order_relaxed)) i = (i + 1) & (s->cap - 1);
    s->t[i].b = *b;
    atomic_store_explicit(&s->t[i].state, 2, memory_order_release);
    s->n++;
    pthread_mutex_unlock(&s->lock);
    return 1;
}

/* ================================================================ target sets (many boards) */

typedef struct {
    Board b, m; /* canonical board and its mirror */
    uint16_t rb[24], rm[24];
    uint8_t hb, hm;
    int cells;
} Tgt;

typedef struct {
    Tgt *t;
    int n, cap;
    int *bk[256], bkn[256], bkcap[256];
    int32_t *hidx;
    size_t hcap;
} TSet;

static void ts_free(TSet *T) {
    free(T->t);
    for (int i = 0; i < 256; i++) free(T->bk[i]);
    free(T->hidx);
    memset(T, 0, sizeof *T);
}
static int ts_find(const TSet *T, const Board *cb) {
    if (!T->n) return -1;
    size_t i = bhash(cb) & (T->hcap - 1);
    while (T->hidx[i] >= 0) {
        if (!bcmp(&T->t[T->hidx[i]].b, cb)) return T->hidx[i];
        i = (i + 1) & (T->hcap - 1);
    }
    return -1;
}
static void ts_rehash(TSet *T, size_t cap) {
    free(T->hidx);
    T->hcap = cap;
    T->hidx = xmalloc(sizeof(int32_t) * cap);
    for (size_t i = 0; i < cap; i++) T->hidx[i] = -1;
    for (int q = 0; q < T->n; q++) {
        size_t i = bhash(&T->t[q].b) & (cap - 1);
        while (T->hidx[i] >= 0) i = (i + 1) & (cap - 1);
        T->hidx[i] = q;
    }
}
/* adds the canonical form of b; returns 1 if it was new */
static int ts_add(TSet *T, const Board *b) {
    Board cb = canon(b);
    if (ts_find(T, &cb) >= 0) return 0;
    if (2 * (size_t)(T->n + 1) > T->hcap) ts_rehash(T, T->hcap ? 2 * T->hcap : 64);
    if (T->n == T->cap) T->cap = T->cap ? 2 * T->cap : 64, T->t = xrealloc(T->t, sizeof(Tgt) * (size_t)T->cap);
    Tgt *t = &T->t[T->n];
    t->b = cb, t->m = mirror(&cb), t->cells = cells(&cb);
    t->hb = (uint8_t)board_rows(&t->b, t->rb), t->hm = (uint8_t)board_rows(&t->m, t->rm);
    size_t i = bhash(&cb) & (T->hcap - 1);
    while (T->hidx[i] >= 0) i = (i + 1) & (T->hcap - 1);
    T->hidx[i] = T->n;
    int c = t->cells;
    if (T->bkn[c] == T->bkcap[c])
        T->bkcap[c] = T->bkcap[c] ? 2 * T->bkcap[c] : 16, T->bk[c] = xrealloc(T->bk[c], sizeof(int) * (size_t)T->bkcap[c]);
    T->bk[c][T->bkn[c]++] = T->n++;
    return 1;
}
/* list: any boards (canonical forms taken, duplicates dropped) */
static void ts_build(TSet *T, const Board *list, int n) {
    memset(T, 0, sizeof *T);
    size_t cap = 64;
    while (cap < 2 * (size_t)n + 16) cap *= 2;
    ts_rehash(T, cap);
    for (int q = 0; q < n; q++) ts_add(T, &list[q]);
}

/* reach against a prepared target (rows given) */
static int reach1r(const SrcB *s, int k, const Board *t, const uint16_t *tr, int th, int tcells) {
    int diff = s->cells + 4 * k - tcells;
    if (diff < 0 || diff % 10) return 0;
    if (k == 0) return bcmp(&s->b, t) == 0;
    int c = diff / 10;
    if (c == 0) {
        for (int i = 0; i < COLS; i++) {
            uint32_t b = s->b.c[i], low = b ? (0xFFFFFFFFu >> (32 - colh(b))) : 0;
            if ((t->c[i] & low) != b) return 0;
        }
        return 1;
    }
    uint8_t kept[64];
    return reach_dfs(s, tr, th, 0, 0, c, kept);
}
static inline int reachT(const SrcB *s, int k, const Tgt *t) {
    return reach1r(s, k, &t->b, t->rb, t->hb, t->cells) || reach1r(s, k, &t->m, t->rm, t->hm, t->cells);
}

/* ================================================================ worker state, exact force */

typedef struct {
    Board b;
    uint32_t epoch;
    uint8_t S, res, used;
} MemoE;

typedef struct {
    MemoE *memo;
    size_t memocap;
    uint32_t epoch, tbase, fbase; /* a true memo entry is valid iff its epoch >= tbase, a false one iff >= fbase */
    int *buf[9];
    int bufcap;
    double deadline;
    int cut;
    uint64_t nodes;
    HSet hs;
    uint64_t rng;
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
    hs_init(&w->hs, 16384);
    w->epoch = w->tbase = w->fbase = 1;
    w->deadline = 1e300;
    w->rng = 0x1234567ull;
}
static void w_free(W *w) {
    free(w->memo);
    for (int i = 0; i < 9; i++) free(w->buf[i]);
    free(w->hs.t), free(w->hs.used);
}
/* a new target set. rel: 0 unrelated to the last, 1 a subset of it (false entries stay valid),
 * 2 a superset of it (true entries stay valid) */
static void w_targets(W *w, const TSet *T, int rel) {
    w->epoch++;
    if (rel != 2) w->tbase = w->epoch;
    if (rel != 1) w->fbase = w->epoch;
    if (w->bufcap < T->n) {
        w->bufcap = T->n + 1024;
        for (int i = 0; i < 9; i++) w->buf[i] = xrealloc(w->buf[i], sizeof(int) * (size_t)w->bufcap);
    }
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

static inline MemoE *memo_slot(W *w, const Board *B, unsigned S) {
    uint64_t h = bhash(B) ^ (S * 0x9E3779B97F4A7C15ull);
    return &w->memo[h & (w->memocap - 1)];
}
/* -1 unknown */
static inline int memo_get(W *w, const Board *B, unsigned S) {
    MemoE *e = memo_slot(w, B, S);
    if (e->used && e->S == S && !bcmp(&e->b, B)) {
        if (e->res && e->epoch >= w->tbase) return 1;
        if (!e->res && e->epoch >= w->fbase) return 0;
    }
    return -1;
}

static int last_piece(const TSet *T, const Board *B, int p) {
    for (int mi = 0; mi < NMOVES[p]; mi++) {
        Board nb;
        if (drop(B, &MOVES[p][mi], &nb)) continue;
        Board cb = canon(&nb);
        if (ts_find(T, &cb) >= 0) return 1;
    }
    return 0;
}

static int force_rec(W *w, const TSet *T, const Board *B, unsigned S, const int *list, int n, int depth) {
    if (!S) {
        Board cb = canon(B);
        return ts_find(T, &cb) >= 0;
    }
    int k = __builtin_popcount(S);
    if (k == 1) return last_piece(T, B, __builtin_ctz(S));
    if (timeup(w)) return 0;
    int m = memo_get(w, B, S);
    if (m >= 0) return m;
    SrcB src;
    prep_src(&src, B);
    int *nl = w->buf[depth], nn = 0;
    for (int q = 0; q < n; q++)
        if (reachT(&src, k, &T->t[list[q]])) nl[nn++] = list[q];
    int res = nn > 0;
    for (int p = 0; p < NK && res; p++) {
        if (!(S >> p & 1)) continue;
        int ok = 0;
        for (int mi = 0; mi < NMOVES[p] && !ok; mi++) {
            Board nb;
            if (drop(B, &MOVES[p][mi], &nb)) continue;
            ok = force_rec(w, T, &nb, S & ~(1u << p), nl, nn, depth + 1);
        }
        if (!ok) res = 0;
    }
    if (w->cut) return 0;
    MemoE *e = memo_slot(w, B, S);
    e->used = 1, e->S = (uint8_t)S, e->b = *B, e->res = (uint8_t)res, e->epoch = w->epoch;
    return res;
}

/* every order of the kinds S from B can be forced into T (mirror images included); exact */
static int force(W *w, const TSet *T, const Board *B, unsigned S) {
    if (!T->n) return 0;
    if (!S) {
        Board cb = canon(B);
        return ts_find(T, &cb) >= 0;
    }
    int k = __builtin_popcount(S);
    if (k == 1) return last_piece(T, B, __builtin_ctz(S));
    int m = memo_get(w, B, S);
    if (m >= 0) return m;
    int n = 0, *list = w->buf[8], cb = cells(B) + 4 * k;
    for (int c = 0; 10 * c <= cb; c++) {
        int x = cb - 10 * c;
        if (x < 256)
            for (int i = 0; i < T->bkn[x]; i++) list[n++] = T->bk[x][i];
    }
    return force_rec(w, T, B, S, list, n, 0);
}

/* the end boards of one forced strategy (first winning move at each reveal) */
static void ends_rec(W *w, const TSet *T, const Board *B, unsigned S, HSet *vis, Vec *out) {
    if (!S) {
        Board cb = canon(B);
        vpush(out, &cb, bhash(&cb));
        return;
    }
    Board key = *B;
    key.c[0] ^= S << 24;
    if (!hs_add(vis, &key, bhash(&key), 1)) return;
    for (int p = 0; p < NK; p++) {
        if (!(S >> p & 1)) continue;
        for (int mi = 0; mi < NMOVES[p]; mi++) {
            Board nb;
            if (drop(B, &MOVES[p][mi], &nb)) continue;
            if (force(w, T, &nb, S & ~(1u << p))) {
                ends_rec(w, T, &nb, S & ~(1u << p), vis, out);
                break;
            }
        }
    }
}
static void strategy_ends(W *w, const TSet *T, const Board *root, Vec *out) {
    HSet vis;
    hs_init(&vis, 1 << 16);
    out->n = 0;
    ends_rec(w, T, root, FULLMASK, &vis, out);
    vsortu(out);
    free(vis.t), free(vis.used);
}

/* the targets added after the first n0 are removed again */
static void ts_truncate(TSet *T, int n0) {
    for (int q = T->n - 1; q >= n0; q--) T->bkn[T->t[q].cells]--;
    T->n = n0;
    ts_rehash(T, T->hcap);
}

/* G(B, S, C): the boards t (of C, or any board when C is NULL) such that the state is forced
 * into T + {t}; `all` when it is forced into T already (width.c, with a target set) */
typedef struct {
    int all;
    Vec v;
} Res;

static Res G(W *w, const TSet *T, const Board *B, unsigned S, const Vec *C) {
    Res r = {0, {0}};
    if (timeup(w)) return r;
    int k = __builtin_popcount(S);
    if (k == 0) {
        Board cb = canon(B);
        if (ts_find(T, &cb) >= 0) {
            r.all = 1;
            return r;
        }
        uint64_t h = bhash(&cb);
        if (!C || vhas(C, &cb, h)) vpush(&r.v, &cb, h);
        return r;
    }
    if (force(w, T, B, S)) {
        r.all = 1;
        return r;
    }
    if (w->cut) return r;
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
            if (k == 1) {
                Board cb = canon(&nb);
                if (ts_find(T, &cb) >= 0) {
                    allp = 1;
                    break;
                }
                uint64_t h = bhash(&cb);
                if (!cur || vhas(cur, &cb, h)) vpush(&R, &cb, h);
                continue;
            }
            Res cr = G(w, T, &nb, S & ~(1u << p), cur);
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
    r.v = filt;
    return r;
}

static int GLOOK = 3; /* grow_band: exact G when at most this many pieces are left after a move */

/* ================================================================ exact force into the band
 * bforce(B, S): every order of the kinds S can be forced to end on a board of the band (any
 * width). Exact AND-OR search, memo on (B, S) tagged apart from force's entries. Prune (sound):
 * with k pieces left at most c = (cells + 4k - L) / 10 rows clear; the end height is at least
 * height - c, and the end holes at least the holes of B minus the holes of its c rows with the
 * most holes (a hole leaves only with its row). Moves are tried best board score first. */
static int band_possible(const Board *B, int k) {
    int n = cells(B) + 4 * k;
    if (n < BAND.L) return 1; /* cannot be under the floor at the end unless rows clear: fine */
    int c = (n - BAND.L) / 10;
    int cmin = n > BAND.C ? (n - BAND.C + 9) / 10 : 0;
    if (cmin > c) return 0;
    if (bheight(B) - c > BAND.H) return 0;
    uint16_t rows[24];
    int h = board_rows(B, rows), hr[24];
    for (int r = 0; r < h; r++) { /* holes per row: empty cells under the column top */
        int x = 0;
        for (int i = 0; i < COLS; i++)
            if (!(rows[r] >> i & 1) && colh(B->c[i]) > r) x++;
        hr[r] = x;
    }
    for (int i = 1; i < h; i++) /* descending */
        for (int j = i; j > 0 && hr[j - 1] < hr[j]; j--) {
            int t = hr[j];
            hr[j] = hr[j - 1], hr[j - 1] = t;
        }
    int hk = holes(B);
    for (int i = 0; i < c && i < h; i++) hk -= hr[i];
    return hk <= BAND.K;
}

static int bforce(W *w, const Board *B, unsigned S) {
    if (!S) return inband(B);
    int k = __builtin_popcount(S);
    if (!band_possible(B, k)) return 0;
    if (timeup(w)) return 0;
    unsigned tag = S | 0x80u;
    int m = memo_get(w, B, tag);
    if (m >= 0) return m;
    int res = 1;
    for (int p = 0; p < NK && res; p++) {
        if (!(S >> p & 1)) continue;
        Board nb[40];
        int idx[40], n = 0, sc[40];
        for (int mi = 0; mi < NMOVES[p]; mi++)
            if (!drop(B, &MOVES[p][mi], &nb[mi])) sc[mi] = bscore(&nb[mi]), idx[n++] = mi;
        for (int i = 1; i < n; i++)
            for (int j = i; j > 0 && sc[idx[j - 1]] > sc[idx[j]]; j--) {
                int t = idx[j];
                idx[j] = idx[j - 1], idx[j - 1] = t;
            }
        int ok = 0;
        for (int i = 0; i < n && !ok; i++) ok = bforce(w, &nb[idx[i]], S & ~(1u << p));
        if (!ok) res = 0;
    }
    if (w->cut) return 0;
    MemoE *e = memo_slot(w, B, tag);
    e->used = 1, e->S = (uint8_t)tag, e->b = *B, e->res = (uint8_t)res, e->epoch = w->epoch;
    return res;
}

/* end boards of the band strategy: best-scoring winning move at each reveal */
static void bends_rec(W *w, const Board *B, unsigned S, HSet *vis, Vec *out) {
    if (!S) {
        Board cb = canon(B);
        vpush(out, &cb, bhash(&cb));
        return;
    }
    Board key = *B;
    key.c[0] ^= S << 24;
    if (!hs_add(vis, &key, bhash(&key), 1)) return;
    for (int p = 0; p < NK; p++) {
        if (!(S >> p & 1)) continue;
        Board nb[40];
        int idx[40], n = 0, sc[40];
        for (int mi = 0; mi < NMOVES[p]; mi++)
            if (!drop(B, &MOVES[p][mi], &nb[mi])) sc[mi] = bscore(&nb[mi]), idx[n++] = mi;
        for (int i = 1; i < n; i++)
            for (int j = i; j > 0 && sc[idx[j - 1]] > sc[idx[j]]; j--) {
                int t = idx[j];
                idx[j] = idx[j - 1], idx[j - 1] = t;
            }
        for (int i = 0; i < n; i++)
            if (bforce(w, &nb[idx[i]], S & ~(1u << p))) {
                bends_rec(w, &nb[idx[i]], S & ~(1u << p), vis, out);
                break;
            }
    }
}

/* grow (width.c) restricted to the band: only moves whose successor can still force the bag into
 * the band (bforce, exact) are played, so every end board is in the band whenever bforce holds at
 * the root. Narrowness is sought greedily: a move whose successor is forced into the current end
 * set T if one exists; else, with at most GLOOK pieces left after the move, the exact G of every
 * feasible move and the best new in-band board; else the feasible move of best board score that
 * is compatible with the most boards of T, then recurse. T may start with known boards (reuse). */
static int grow_band(W *w, TSet *T, const Board *B, unsigned S, int *added, int maxadd) {
    if (!S) {
        if (ts_add(T, B)) {
            w_targets(w, T, 2);
            if (++*added > maxadd) w->cut = 1;
        }
        return !w->cut;
    }
    if (T->n && force(w, T, B, S)) return 1;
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
            ok[mi] = !drop(B, &MOVES[p][mi], &nb[mi]) && bforce(w, &nb[mi], S2);
            if (w->cut) return 0;
            any |= ok[mi];
        }
        if (!any) return 0;
        for (int mi = 0; mi < n && !done && T->n; mi++)
            if (ok[mi] && force(w, T, &nb[mi], S2)) done = 1;
        if (w->cut) return 0;
        if (done) continue;
        if (k - 1 <= GLOOK) {
            int best = -1, bestsc = 1 << 30;
            Board bestt;
            for (int mi = 0; mi < n; mi++) {
                if (!ok[mi]) continue;
                Res g = G(w, T, &nb[mi], S2, NULL);
                if (w->cut) {
                    vfree(&g.v);
                    return 0;
                }
                for (size_t i = 0; i < g.v.n; i++) {
                    if (!inband(&g.v.v[i].b)) continue;
                    int sc = bscore(&g.v.v[i].b) * 16 + (int)(rnd(w) & 15);
                    if (sc < bestsc) bestsc = sc, best = mi, bestt = g.v.v[i].b;
                }
                vfree(&g.v);
            }
            if (best >= 0) {
                if (ts_add(T, &bestt)) {
                    w_targets(w, T, 2);
                    if (++*added > maxadd) {
                        w->cut = 1;
                        return 0;
                    }
                }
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
                for (int a = 0; a < T->n && a < 256; a++) compat += reachT(&src, k - 1, &T->t[a]);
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
            if (grow_band(w, T, &nb[idx[i]], S2, added, maxadd)) placed = 1;
            if (w->cut) return 0;
        }
        if (!placed) return 0;
    }
    return 1;
}

/* drop every end board whose removal keeps the root forced */
static int shrink_ends(W *w, const Board *root, Board *E, int n) {
    for (int i = n - 1; i >= 0 && n > 1; i--) {
        Board keep[MAXE];
        int m = 0;
        for (int j = 0; j < n; j++)
            if (j != i) keep[m++] = E[j];
        TSet T;
        ts_build(&T, keep, m);
        w_targets(w, &T, 0);
        int ok = force(w, &T, root, FULLMASK);
        ts_free(&T);
        if (w->cut) return n;
        if (ok) {
            memcpy(E, keep, sizeof(Board) * (size_t)m);
            n = m;
        }
    }
    return n;
}

/* ================================================================ bag-state policies (width.c),
 * with the end boards priced: in the band and in the preferred set 1, in the band only 1 + NEWW,
 * outside the band 1 + BANDW. */

typedef struct Policy_ {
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
static _Thread_local const struct Policy_ *OTHER_P; /* pair mode: the partner's policy and root */
static _Thread_local Board OTHER_B;
static SSet *PREF; /* preferred end boards (canonical) */
static double BANDW = 3.0, NEWW = 0.5, POLW = 0.0005;

typedef struct {
    int losses;
    HSet *hs;
    int distinct, states, heights;
    double cost;
} PolEval;

/* how far a board lies outside the band: excess cells in tens, excess height and holes */
static double band_dist(const Board *b) {
    int n = cells(b), h = bheight(b), k = holes(b);
    double d = 0;
    if (n > BAND.C) d += (n - BAND.C) / 10.0;
    if (n < BAND.L) d += (BAND.L - n) / 10.0;
    if (h > BAND.H) d += h - BAND.H;
    if (k > BAND.K) d += k - BAND.K;
    return d;
}
static double end_cost(const Board *cb) {
    double d = band_dist(cb);
    if (d > 0) return 1.0 + BANDW * (1.0 + d);
    if (PREF && !ss_has(PREF, cb)) return 1.0 + NEWW;
    return 1.0;
}

static int pol_rec(const Policy *P, const Board *B, unsigned S, PolEval *ev) {
    if (!S) {
        Board cb = canon(B);
        if (hs_add(ev->hs, &cb, bhash(&cb), 1)) ev->distinct++, ev->heights += bscore(&cb), ev->cost += end_cost(&cb);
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
/* objective (lower is better); *losses, *width */
static double pol_obj(W *w, const Policy *P, const Board *root, int *losses, int *width) {
    PolEval ev = {0, &w->hs, 0, 0, 0, 0.0};
    if (!POLM) POLM = calloc(POLMEMO, sizeof(PolMemo));
    hs_clear(&w->hs);
    if (OTHER_P) { /* a fixed partner: its end boards are already paid for */
        POLGEN++;
        pol_rec(OTHER_P, &OTHER_B, FULLMASK, &ev);
        ev.cost = 0;
    }
    POLGEN++;
    int l = pol_rec(P, root, FULLMASK, &ev);
    if (losses) *losses = l;
    if (width) *width = ev.distinct;
    return ev.cost + 50.0 * l + 0.002 * ev.states + POLW * ev.heights;
}
static int pol_ends(W *w, const Policy *P, const Board *root, Board *out, int max) {
    pol_obj(w, P, root, NULL, NULL);
    int n = 0;
    for (size_t i = 0; i < w->hs.cap && n < max; i++)
        if (w->hs.used[i]) out[n++] = w->hs.t[i].b;
    return n;
}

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
            for (int q = p + 1; q < NK && now() < until; q++) {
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
                        if ((tried & 63) == 0 && now() > until) break;
                        double v = pol_obj(w, &Q, root, NULL, NULL);
                        if (v < bestv - 1e-9) bestv = v, bestP = Q;
                    }
            }
        if (bestv < cur - 1e-9) *P = bestP, cur = bestv, improved = 1;
    }
    free(A1), free(B1);
    return cur;
}

/* annealing (width.c) on the priced objective; returns the best loss-free objective (1e30: none) */
static double pol_search(W *w, const Board *root, double until, Policy *best) {
    Policy P;
    double bestobj = 1e30;
    long iters = 0;
    while (now() < until - 0.2) {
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
        int l;
        double cur = pol_obj(w, &P, root, &l, NULL);
        double t0 = now(), left = until - t0, span = left * 0.7;
        if (span > 6) span = 6;
        double end = t0 + span, polish_until = t0 + (left < 8.5 ? left : 8.5);
        double temp = 3.0;
        while (now() < end) {
            for (int rep = 0; rep < 64; rep++, iters++) {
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
                int l2;
                double nv = pol_obj(w, &Q, root, &l2, NULL);
                if (nv <= cur || (double)(rnd(w) % 1000000) / 1e6 < __builtin_exp((cur - nv) / temp)) {
                    P = Q, cur = nv;
                    if (!l2 && nv < bestobj) bestobj = nv, *best = P;
                }
            }
            double f = (now() - t0) / span;
            temp = 3.0 * __builtin_pow(0.01, f);
        }
        cur = pol_polish(w, root, &P, cur, polish_until);
        int l3;
        double v = pol_obj(w, &P, root, &l3, NULL);
        if (!l3 && v < bestobj) bestobj = v, *best = P;
    }
    return bestobj;
}

/* ================================================================ io helpers */

static Board *read_board_file(const char *path, int *n) {
    FILE *f = fopen(path, "r");
    if (!f) {
        perror(path);
        exit(2);
    }
    size_t cap = 1024, m = 0;
    Board *v = xmalloc(cap * sizeof(Board));
    char line[1 << 16];
    while (fgets(line, sizeof line, f)) {
        Board b;
        if (line[0] == '#' || !parse_board(line, &b)) continue;
        if (m == cap) cap *= 2, v = xrealloc(v, cap * sizeof(Board));
        v[m++] = b;
    }
    fclose(f);
    *n = (int)m;
    return v;
}

/* a collect line: "board | ok W IN | e; e; ..." or "board | none"; returns the number of ends
 * (-1: none, -2: not a line) */
static int parse_collect_line(const char *line, Board *root, Board *E, int max) {
    const char *s = parse_board(line, root);
    if (!s) return -2;
    const char *bar = strchr(s, '|');
    if (!bar) return -2;
    if (strncmp(bar + 1, " ok", 3)) return -1;
    const char *bar2 = strchr(bar + 1, '|');
    if (!bar2) return -1;
    s = bar2 + 1;
    int n = 0;
    while (*s && n < max) {
        while (*s == ' ' || *s == ';') s++;
        if (!*s || *s == '\n' || *s == '|') break;
        const char *e = parse_board(s, &E[n]);
        if (!e) break;
        n++, s = e;
    }
    return n;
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

/* ================================================================ modes */

static void usage(void) {
    fprintf(stderr,
            "usage: bandclose collect -i SEEDS -o OUT [-s SEC] [-t T] [-u SEC] [-n N] [-P PREF] [-e 0|1] BAND\n"
            "       bandclose close -i IN[,IN...] -d DIR [-s SEC] [-x SEC] [-t T] [-A EXTRA] BAND\n"
            "       bandclose verify -i FAMILY [-t T] [-s SEC]\n"
            "       bandclose shrink -i CLOSED -o OUT [-s SEC] [-r ROOTS]\n"
            "       bandclose xtest [N]\n"
            "BAND: -L cells_min -C cells_max -H height_max -K holes_max; prices -W band -N new\n");
    exit(2);
}

typedef struct {
    const char *i, *o, *d, *P, *A, *r;
    int t, n, e, Y, F;
    double s, u, x, R, g;
    uint64_t seed;
} Opts;

static Opts parse_opts(int argc, char **argv, int from) {
    Opts o = {0};
    o.t = 1, o.s = 60, o.u = 5, o.x = 60, o.n = 1 << 30, o.e = 1, o.seed = 1;
    for (int a = from; a < argc; a++) {
        const char *f = argv[a];
        if (a + 1 >= argc) usage();
        const char *v = argv[++a];
        if (!strcmp(f, "-i")) o.i = v;
        else if (!strcmp(f, "-o")) o.o = v;
        else if (!strcmp(f, "-d")) o.d = v;
        else if (!strcmp(f, "-P")) o.P = v;
        else if (!strcmp(f, "-A")) o.A = v;
        else if (!strcmp(f, "-r")) o.r = v;
        else if (!strcmp(f, "-t")) o.t = atoi(v);
        else if (!strcmp(f, "-n")) o.n = atoi(v);
        else if (!strcmp(f, "-e")) o.e = atoi(v);
        else if (!strcmp(f, "-s")) o.s = atof(v);
        else if (!strcmp(f, "-u")) o.u = atof(v);
        else if (!strcmp(f, "-x")) o.x = atof(v);
        else if (!strcmp(f, "-R")) o.R = atof(v);
        else if (!strcmp(f, "-g")) o.g = atof(v);
        else if (!strcmp(f, "-Y")) o.Y = atoi(v);
        else if (!strcmp(f, "-F")) o.F = atoi(v);
        else if (!strcmp(f, "-S")) o.seed = strtoull(v, NULL, 10);
        else if (!strcmp(f, "-L")) BAND.L = atoi(v);
        else if (!strcmp(f, "-C")) BAND.C = atoi(v);
        else if (!strcmp(f, "-H")) BAND.H = atoi(v);
        else if (!strcmp(f, "-K")) BAND.K = atoi(v);
        else if (!strcmp(f, "-W")) BANDW = atof(v);
        else if (!strcmp(f, "-N")) NEWW = atof(v);
        else usage();
    }
    if (o.t < 1) o.t = 1;
    if (o.t > 4) o.t = 4;
    return o;
}

/* ---------------------------------------------------------------- collect */

typedef struct {
    Board *q;
    size_t qn, qcap, next;
    long processed, limit, active;
    pthread_mutex_t lock;
    SSet *U, *Q;
    FILE *out;
    double until, u, reuse, grow;
    uint64_t seed;
    int expand, seedU, focus;
    long n_ok, n_in, n_none, n_ends, n_newends, n_reuse, n_grow, n_known;
} Coll;

/* a snapshot of a shared set as a target set */
static void ts_from_sset(TSet *T, SSet *s) {
    pthread_mutex_lock(&s->lock);
    Board *list = xmalloc(sizeof(Board) * (s->n + 1));
    int n = 0;
    for (size_t i = 0; i < s->cap; i++)
        if (atomic_load_explicit(&s->t[i].state, memory_order_relaxed)) list[n++] = s->t[i].b;
    pthread_mutex_unlock(&s->lock);
    ts_build(T, list, n);
    free(list);
}

static void q_push(Coll *c, const Board *b) {
    if (c->qn == c->qcap) c->qcap = c->qcap ? c->qcap * 2 : 1024, c->q = xrealloc(c->q, c->qcap * sizeof(Board));
    c->q[c->qn++] = *b;
}

static void *collect_worker(void *arg) {
    Coll *c = arg;
    W w;
    w_init(&w, 20);
    TSet snap;
    memset(&snap, 0, sizeof snap);
    static _Thread_local char line[1 << 16];
    for (;;) {
        pthread_mutex_lock(&c->lock);
        if (c->processed >= c->limit || now() > c->until - 2) {
            pthread_mutex_unlock(&c->lock);
            break;
        }
        if (c->next >= c->qn) {
            int idle = c->active == 0;
            pthread_mutex_unlock(&c->lock);
            if (idle) break;
            struct timespec ts = {0, 100000000};
            nanosleep(&ts, NULL);
            continue;
        }
        size_t idx = c->next++;
        Board b = c->q[idx];
        c->active++, c->processed++;
        pthread_mutex_unlock(&c->lock);

        w.rng = c->seed * 0x9E3779B97F4A7C15ull + bhash(&b);
        double t0 = now(), lim;
        Board E[MAXE];
        int n = 0, ok = 0, reused = 0;
        if (c->reuse > 0 || c->grow > 0) {
            if (!snap.n || c->U->n > (size_t)snap.n + (size_t)snap.n / 10 + 16) {
                ts_free(&snap);
                ts_from_sset(&snap, c->U);
            }
            w_targets(&w, &snap, 0);
        }
        int noband = 0;
        for (int phase = 0; phase < 2 && !ok && !noband; phase++) {
            /* phase 0: exact force into the known boards; phase 1: the band oracle, then a
             * narrow in-band strategy (grow_band), its end set empty or the known boards (-Y) */
            double lim2 = phase ? c->grow : c->reuse;
            if (lim2 <= 0) continue;
            TSet A0;
            memset(&A0, 0, sizeof A0);
            TSet *T = (phase == 0 || c->seedU == 1) ? &snap : &A0;
            int n0 = T->n, added = 0, got;
            w.cut = 0, w.deadline = now() + lim2;
            w_targets(&w, T, 0);
            if (phase == 0) got = force(&w, T, &b, FULLMASK);
            else {
                got = bforce(&w, &b, FULLMASK);
                if (!got && !w.cut) noband = 1;
                if (got && c->seedU == 2) got = 0; /* oracle only */
                else if (got) got = grow_band(&w, T, &b, FULLMASK, &added, 64);
            }
            if (getenv("BCDEBUG"))
                fprintf(stderr, "phase %d: got %d cut %d added %d %.2fs\n", phase, got, w.cut, added, now() - t0);
            if (got && !w.cut) {
                Vec SE = {0};
                w.deadline = 1e300;
                strategy_ends(&w, T, &b, &SE);
                if (SE.n <= MAXE) {
                    n = (int)SE.n;
                    for (int i = 0; i < n; i++) E[i] = SE.v[i].b;
                    w.cut = 0, w.deadline = now() + 30;
                    n = shrink_ends(&w, &b, E, n);
                    TSet T2;
                    ts_build(&T2, E, n);
                    w_targets(&w, &T2, 0);
                    w.cut = 0, w.deadline = now() + 60;
                    ok = !w.cut && force(&w, &T2, &b, FULLMASK);
                    reused = ok ? 1 + phase : 0;
                    ts_free(&T2);
                }
                vfree(&SE);
            }
            if (snap.n != n0 && T == &snap) ts_truncate(&snap, n0);
            ts_free(&A0);
        }
        Policy P;
        lim = now() + c->u;
        if (lim > c->until) lim = c->until;
        double obj = (ok || noband || c->u <= 0) ? 1e30 : pol_search(&w, &b, lim, &P);
        if (obj < 1e29) {
            n = pol_ends(&w, &P, &b, E, MAXE);
            w.cut = 0, w.deadline = now() + 30;
            n = shrink_ends(&w, &b, E, n);
            TSet T;
            ts_build(&T, E, n);
            w_targets(&w, &T, 0);
            w.cut = 0, w.deadline = now() + 60;
            ok = !w.cut && force(&w, &T, &b, FULLMASK);
            ts_free(&T);
        }
        int len = sprint_board(line, &b), nin = 0, nknown = 0;
        for (int i = 0; i < n; i++) {
            Board ce = canon(&E[i]);
            nin += inband(&E[i]), nknown += ss_has(c->U, &ce);
        }
        if (ok) {
            len += sprintf(line + len, " | ok %d %d %d | ", n, nin, nknown);
            for (int i = 0; i < n; i++) {
                if (i) len += sprintf(line + len, "; ");
                len += sprint_board(line + len, &E[i]);
            }
        } else len += sprintf(line + len, noband ? " | noband |" : " | none |");
        len += sprintf(line + len, " | %.1fs%s\n", now() - t0, reused == 1 ? " R" : reused == 2 ? " B" : "");
        pthread_mutex_lock(&c->lock);
        c->n_reuse += reused == 1, c->n_grow += reused == 2;
        fputs(line, c->out);
        fflush(c->out);
        if (ok) {
            c->n_ok++, c->n_known += nknown;
            if (nin == n) c->n_in++;
            for (int i = 0; i < n; i++) {
                c->n_ends++;
                if (!inband(&E[i])) continue;
                Board cb = canon(&E[i]);
                ss_add(c->U, &cb);
                if (c->expand && (!c->focus || nin == n) && ss_add(c->Q, &cb)) q_push(c, &cb), c->n_newends++;
            }
        } else c->n_none++;
        c->active--;
        pthread_mutex_unlock(&c->lock);
    }
    ts_free(&snap);
    w_free(&w);
    return NULL;
}

static int mode_collect(Opts o) {
    if (!o.i || !o.o) usage();
    double t0 = now();
    Coll c;
    memset(&c, 0, sizeof c);
    pthread_mutex_init(&c.lock, NULL);
    SSet U, Q, Pf;
    ss_init(&U, 1 << 22), ss_init(&Q, 1 << 22);
    c.U = &U, c.Q = &Q;
    PREF = &U;
    if (o.P) {
        int np;
        Board *pb = read_board_file(o.P, &np);
        ss_init(&Pf, 1 << 21);
        for (int i = 0; i < np; i++) {
            Board cb = canon(&pb[i]);
            ss_add(&Pf, &cb);
        }
        free(pb);
        PREF = &Pf;
        fprintf(stderr, "collect: %d preferred boards\n", np);
    }
    /* resume: boards already in OUT are done */
    Board *pend = NULL;
    size_t npend = 0, cpend = 0;
    FILE *prev = fopen(o.o, "r");
    long done = 0;
    if (prev) {
        static char line[1 << 16];
        while (fgets(line, sizeof line, prev)) {
            Board r, E[MAXE];
            int n = parse_collect_line(line, &r, E, MAXE);
            if (n == -2) continue;
            Board cr = canon(&r);
            ss_add(&Q, &cr), done++;
            if (inband(&cr)) ss_add(&U, &cr);
            int allin = 1;
            for (int i = 0; i < n; i++) allin &= inband(&E[i]);
            for (int i = 0; i < n; i++) {
                if (!inband(&E[i]) || (o.F && !allin)) continue;
                Board ce = canon(&E[i]);
                ss_add(&U, &ce);
                if (npend == cpend) cpend = cpend ? cpend * 2 : 1024, pend = xrealloc(pend, cpend * sizeof(Board));
                pend[npend++] = ce;
            }
        }
        fclose(prev);
    }
    int ns;
    Board *seeds = read_board_file(o.i, &ns);
    for (int i = 0; i < ns; i++) {
        Board cb = canon(&seeds[i]);
        if (inband(&cb)) ss_add(&U, &cb);
        if (ss_add(&Q, &cb)) q_push(&c, &cb);
    }
    size_t nseed = c.qn;
    if (o.e)
        for (size_t i = 0; i < npend; i++)
            if (ss_add(&Q, &pend[i])) q_push(&c, &pend[i]);
    free(pend), free(seeds);
    fprintf(stderr, "collect: %ld done, %zu seeds to do, %zu pending ends, band L%d C%d H%d K%d\n", done, nseed,
            c.qn - nseed, BAND.L, BAND.C, BAND.H, BAND.K);
    c.out = fopen(o.o, "a");
    if (!c.out) {
        perror(o.o);
        return 2;
    }
    c.until = t0 + o.s, c.u = o.u, c.reuse = o.R, c.grow = o.g, c.seedU = o.Y, c.focus = o.F, c.seed = o.seed, c.limit = o.n, c.expand = o.e;
    pthread_t th[4];
    for (int i = 0; i < o.t; i++) pthread_create(&th[i], NULL, collect_worker, &c);
    for (int i = 0; i < o.t; i++) pthread_join(th[i], NULL);
    fclose(c.out);
    printf("collect: %ld boards this run (%ld with a witness, %ld of them all in band, %ld into known boards, %ld grown into them, "
           "%ld none); end boards %ld, already known %ld, new in band %ld (%.2f per board); %zu still queued; "
           "%zu boards in band known; %.0f s\n",
           c.processed, c.n_ok, c.n_in, c.n_reuse, c.n_grow, c.n_none, c.n_ends, c.n_known, c.n_newends,
           (double)c.n_newends / (c.processed ? c.processed : 1), c.qn - c.next, U.n, now() - t0);
    return 0;
}

/* ---------------------------------------------------------------- close */

typedef struct {
    Board b;
    Board *E;
    int ne;
    int alive;
} Node;

typedef struct {
    Node *v;
    int n, cap;
    int32_t *hidx;
    size_t hcap;
} NodeTab;

static int nt_find(const NodeTab *N, const Board *cb) {
    if (!N->hcap) return -1;
    size_t i = bhash(cb) & (N->hcap - 1);
    while (N->hidx[i] >= 0) {
        if (!bcmp(&N->v[N->hidx[i]].b, cb)) return N->hidx[i];
        i = (i + 1) & (N->hcap - 1);
    }
    return -1;
}
static int nt_add(NodeTab *N, const Board *cb) {
    int f = nt_find(N, cb);
    if (f >= 0) return f;
    if (2 * (size_t)(N->n + 1) > N->hcap) {
        size_t nc = N->hcap ? N->hcap * 2 : 1 << 16;
        free(N->hidx);
        N->hidx = xmalloc(nc * sizeof(int32_t));
        for (size_t i = 0; i < nc; i++) N->hidx[i] = -1;
        N->hcap = nc;
        for (int q = 0; q < N->n; q++) {
            size_t i = bhash(&N->v[q].b) & (nc - 1);
            while (N->hidx[i] >= 0) i = (i + 1) & (nc - 1);
            N->hidx[i] = q;
        }
    }
    if (N->n == N->cap) N->cap = N->cap ? N->cap * 2 : 4096, N->v = xrealloc(N->v, (size_t)N->cap * sizeof(Node));
    Node *x = &N->v[N->n];
    memset(x, 0, sizeof *x);
    x->b = *cb, x->alive = 1;
    size_t i = bhash(cb) & (N->hcap - 1);
    while (N->hidx[i] >= 0) i = (i + 1) & (N->hcap - 1);
    N->hidx[i] = N->n;
    return N->n++;
}
static void node_set_ends(Node *x, const Board *E, int n) {
    free(x->E);
    x->E = xmalloc(sizeof(Board) * (size_t)(n ? n : 1));
    for (int i = 0; i < n; i++) x->E[i] = canon(&E[i]);
    x->ne = n;
}

typedef struct {
    NodeTab *N;
    const TSet *T;
    W *ws;
    atomic_int wid;
    int *todo, ntodo;
    atomic_int next;
    int8_t *res; /* 1 keep, 0 drop, 2 cut */
    double until, x;
    pthread_mutex_t lock;
    FILE *part;
    int subset;
    atomic_long nodes;
} CloseJob;

static void *close_worker(void *arg) {
    CloseJob *j = arg;
    W *w = &j->ws[atomic_fetch_add(&j->wid, 1)];
    w_targets(w, j->T, j->subset);
    static _Thread_local char line[1 << 18];
    Vec E = {0};
    for (;;) {
        int t = atomic_fetch_add(&j->next, 1);
        if (t >= j->ntodo) break;
        if (now() > j->until) {
            j->res[t] = -1;
            continue;
        }
        Node *x = &j->N->v[j->todo[t]];
        w->cut = 0, w->nodes = 0;
        w->deadline = now() + j->x;
        if (w->deadline > j->until) w->deadline = j->until;
        int r = force(w, j->T, &x->b, FULLMASK);
        int cut = w->cut;
        atomic_fetch_add(&j->nodes, (long)w->nodes);
        int len = sprint_board(line, &x->b);
        if (cut) {
            j->res[t] = now() > j->until ? -1 : 2;
            if (j->res[t] == -1) continue;
            len += sprintf(line + len, " | cut |\n");
        } else if (r) {
            w->cut = 0, w->deadline = 1e300;
            strategy_ends(w, j->T, &x->b, &E);
            j->res[t] = 1;
            len += sprintf(line + len, " | ok %zu %zu | ", E.n, E.n);
            for (size_t i = 0; i < E.n; i++) {
                if (i) len += sprintf(line + len, "; ");
                len += sprint_board(line + len, &E.v[i].b);
            }
            len += sprintf(line + len, "\n");
            Board tmp[4096];
            int m = 0;
            for (size_t i = 0; i < E.n && m < 4096; i++) tmp[m++] = E.v[i].b;
            node_set_ends(x, tmp, m);
        } else {
            j->res[t] = 0;
            len += sprintf(line + len, " | drop |\n");
        }
        pthread_mutex_lock(&j->lock);
        fputs(line, j->part);
        fflush(j->part);
        pthread_mutex_unlock(&j->lock);
    }
    vfree(&E);
    return NULL;
}

static void write_round(const char *path, const NodeTab *N) {
    char tmp[4200];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    for (int i = 0; i < N->n; i++) {
        const Node *x = &N->v[i];
        if (!x->alive) continue;
        print_board(f, &x->b);
        fprintf(f, " | ok %d %d | ", x->ne, x->ne);
        for (int q = 0; q < x->ne; q++) {
            if (q) fprintf(f, "; ");
            print_board(f, &x->E[q]);
        }
        fputc('\n', f);
    }
    fclose(f);
    rename(tmp, path);
}

static void load_collect(NodeTab *N, const char *path, int band_only) {
    FILE *f = fopen(path, "r");
    if (!f) {
        perror(path);
        exit(2);
    }
    static char line[1 << 18];
    static Board E[4096];
    while (fgets(line, sizeof line, f)) {
        Board r;
        int n = parse_collect_line(line, &r, E, 4096);
        if (n == -2) continue;
        Board cr = canon(&r);
        if (!band_only || inband(&cr)) {
            int id = nt_add(N, &cr);
            if (n > 0 && !N->v[id].ne) node_set_ends(&N->v[id], E, n);
        }
        for (int i = 0; i < n; i++) {
            Board ce = canon(&E[i]);
            if (!band_only || inband(&ce)) nt_add(N, &ce);
        }
    }
    fclose(f);
}

static int mode_close(Opts o) {
    if (!o.i || !o.d) usage();
    double t0 = now(), until = t0 + o.s;
    char path[4200], cmd[4300];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", o.d);
    if (system(cmd)) return 2;
    NodeTab N;
    memset(&N, 0, sizeof N);
    int round = 0;
    for (int r = 1; r < 10000; r++) { /* the last finished round */
        snprintf(path, sizeof path, "%s/round_%d.txt", o.d, r);
        FILE *f = fopen(path, "r");
        if (!f) break;
        fclose(f);
        round = r;
    }
    if (round) {
        snprintf(path, sizeof path, "%s/round_%d.txt", o.d, round);
        load_collect(&N, path, 0);
        /* the ends of a round file are all members; nothing else is loaded */
    } else {
        char *list = strdup(o.i), *save = NULL;
        for (char *p = strtok_r(list, ",", &save); p; p = strtok_r(NULL, ",", &save)) load_collect(&N, p, 1);
        free(list);
        if (o.A) {
            int na;
            Board *ab = read_board_file(o.A, &na);
            for (int i = 0; i < na; i++) {
                Board cb = canon(&ab[i]);
                nt_add(&N, &cb);
            }
            free(ab);
        }
    }
    fprintf(stderr, "close: %d boards at round %d (band L%d C%d H%d K%d)\n", N.n, round, BAND.L, BAND.C, BAND.H,
            BAND.K);
    int first = 1;
    W *ws = xmalloc(sizeof(W) * 4);
    for (int i = 0; i < o.t; i++) w_init(&ws[i], 21);
    for (;;) {
        round++;
        Board *list = xmalloc(sizeof(Board) * (size_t)(N.n ? N.n : 1));
        int nx = 0;
        for (int i = 0; i < N.n; i++)
            if (N.v[i].alive) list[nx++] = N.v[i].b;
        TSet T;
        ts_build(&T, list, nx);
        free(list);
        /* results already in the part file of this round */
        snprintf(path, sizeof path, "%s/round_%d.part", o.d, round);
        int8_t *pres = calloc((size_t)N.n, 1); /* 0 unknown, 1 keep, 2 drop */
        FILE *pf = fopen(path, "r");
        if (pf) {
            static char line[1 << 18];
            static Board E[4096];
            while (fgets(line, sizeof line, pf)) {
                Board r;
                int n = parse_collect_line(line, &r, E, 4096);
                if (n == -2) continue;
                int id = nt_find(&N, &r);
                if (id < 0) continue;
                if (n >= 0) pres[id] = 1, node_set_ends(&N.v[id], E, n);
                else pres[id] = 2;
            }
            fclose(pf);
        }
        int *todo = xmalloc(sizeof(int) * (size_t)(N.n ? N.n : 1)), ntodo = 0, fast = 0, prev_done = 0;
        for (int i = 0; i < N.n; i++) {
            Node *x = &N.v[i];
            if (!x->alive) continue;
            if (pres[i]) {
                prev_done++;
                continue;
            }
            int in = x->ne > 0;
            for (int q = 0; q < x->ne && in; q++) in = ts_find(&T, &x->E[q]) >= 0;
            if (in) {
                fast++;
                continue;
            }
            todo[ntodo++] = i;
        }
        fprintf(stderr, "round %d: %d boards; %d kept by their recorded strategy, %d done before, %d to search\n", round,
                nx, fast, prev_done, ntodo);
        CloseJob j;
        memset(&j, 0, sizeof j);
        j.N = &N, j.T = &T, j.ws = ws, j.todo = todo, j.ntodo = ntodo, j.until = until, j.x = o.x;
        j.res = calloc((size_t)(ntodo ? ntodo : 1), 1);
        j.subset = !first;
        atomic_init(&j.next, 0);
        atomic_init(&j.wid, 0);
        atomic_init(&j.nodes, 0);
        pthread_mutex_init(&j.lock, NULL);
        j.part = fopen(path, "a");
        double rs = now();
        pthread_t th[4];
        for (int i = 0; i < o.t; i++) pthread_create(&th[i], NULL, close_worker, &j);
        for (int i = 0; i < o.t; i++) pthread_join(th[i], NULL);
        fclose(j.part);
        first = 0;
        int unfinished = 0, kept = 0, dropped = 0, cuts = 0;
        for (int t = 0; t < ntodo; t++) {
            if (j.res[t] == -1) unfinished++;
            else if (j.res[t] == 1) kept++;
            else if (j.res[t] == 0) dropped++;
            else cuts++;
        }
        fprintf(stderr, "round %d: searched %d in %.0f s (%.3f s per board, %ld nodes): %d forced, %d not, %d cut\n",
                round, ntodo - unfinished, now() - rs, (ntodo - unfinished) ? (now() - rs) * o.t / (ntodo - unfinished) : 0,
                (long)atomic_load(&j.nodes), kept, dropped, cuts);
        ts_free(&T);
        if (unfinished) {
            printf("close CUT in round %d: %d boards left (rerun to resume)\n", round, unfinished);
            return 3;
        }
        int removed = 0, removed_prev = 0;
        for (int t = 0; t < ntodo; t++)
            if (j.res[t] == 0 || j.res[t] == 2) N.v[todo[t]].alive = 0, removed++;
        for (int i = 0; i < N.n; i++)
            if (N.v[i].alive && pres[i] == 2) N.v[i].alive = 0, removed_prev++;
        free(todo), free(j.res), free(pres);
        removed += removed_prev;
        snprintf(path, sizeof path, "%s/round_%d.txt", o.d, round);
        write_round(path, &N);
        int alive = 0;
        for (int i = 0; i < N.n; i++) alive += N.v[i].alive;
        printf("round %d: %d removed, %d left (%.0f s)\n", round, removed, alive, now() - t0);
        fflush(stdout);
        if (!removed || !alive) {
            snprintf(path, sizeof path, "%s/closed.txt", o.d);
            write_round(path, &N);
            printf("close done: closed set of %d boards after round %d\n", alive, round);
            return 0;
        }
        if (now() > until) {
            printf("close CUT after round %d (rerun to resume)\n", round);
            return 3;
        }
    }
}

/* ---------------------------------------------------------------- verify */

typedef struct {
    NodeTab *N;
    atomic_int next;
    atomic_int bad_member, bad_check, cut;
    double sec;
    int member;
} VerJob;

static void *verify_worker(void *arg) {
    VerJob *j = arg;
    for (;;) {
        int i = atomic_fetch_add(&j->next, 1);
        if (i >= j->N->n) break;
        Node *x = &j->N->v[i];
        int okm = x->ne > 0;
        for (int q = 0; q < x->ne && j->member; q++)
            if (nt_find(j->N, &x->E[q]) < 0) okm = 0;
        if (!okm) {
            atomic_fetch_add(&j->bad_member, 1);
            fprintf(stderr, "verify: an end board of line %d is not in the family\n", i + 1);
            continue;
        }
        int r = check_ends(&x->b, x->E, x->ne, j->sec, NULL);
        if (r == -1) atomic_fetch_add(&j->cut, 1);
        else if (r == 0) {
            atomic_fetch_add(&j->bad_check, 1);
            fprintf(stderr, "verify: line %d FAILS the forward check\n", i + 1);
        }
    }
    return NULL;
}

/* every board of FAMILY (lines "board | ok .. | ends") has its ends inside FAMILY (mirror images
 * counted as one) and passes the independent forward check against them */
static int mode_verify(Opts o) {
    if (!o.i) usage();
    NodeTab N;
    memset(&N, 0, sizeof N);
    FILE *f = fopen(o.i, "r");
    if (!f) {
        perror(o.i);
        return 2;
    }
    static char line[1 << 18];
    static Board E[4096];
    int lines = 0, none = 0;
    while (fgets(line, sizeof line, f)) {
        Board r;
        int n = parse_collect_line(line, &r, E, 4096);
        if (n == -2) continue;
        lines++;
        Board cr = canon(&r);
        int id = nt_add(&N, &cr);
        if (n > 0) node_set_ends(&N.v[id], E, n);
        else none++;
    }
    fclose(f);
    double t0 = now();
    VerJob j;
    memset(&j, 0, sizeof j);
    j.N = &N, j.sec = o.s > 0 ? o.s : 600, j.member = o.e;
    pthread_t th[4];
    for (int i = 0; i < o.t; i++) pthread_create(&th[i], NULL, verify_worker, &j);
    for (int i = 0; i < o.t; i++) pthread_join(th[i], NULL);
    int bm = atomic_load(&j.bad_member), bc = atomic_load(&j.bad_check), cu = atomic_load(&j.cut);
    printf("verify %s: %d boards (%d lines, %d without ends); %d with an end outside, %d failing the check, %d cut "
           "(%.1f s)\n",
           (bm || bc || cu) ? "FAIL" : "OK", N.n, lines, none, bm, bc, cu, now() - t0);
    return (bm || bc || cu) ? 1 : 0;
}

/* ---------------------------------------------------------------- shrink */

/* From a closed set X (lines "board | ok .. | ends", every end in X): the greatest closed subset
 * of X - {x} for boards x tried one at a time (exact force), kept when it is non-empty and holds
 * the roots (-r, default: none required). Reports the smallest closed set found. */
static int gfp_sub(W *w, Board *X, int n, double until, int *cut) {
    int alive = n;
    for (;;) {
        TSet T;
        ts_build(&T, X, alive);
        w_targets(w, &T, 0);
        int m = 0;
        for (int i = 0; i < alive; i++) {
            w->cut = 0, w->deadline = until;
            int r = force(w, &T, &X[i], FULLMASK);
            if (w->cut) {
                *cut = 1;
                ts_free(&T);
                return 0;
            }
            if (r) X[m++] = X[i];
        }
        ts_free(&T);
        if (m == alive) return m;
        alive = m;
        if (!m) return 0;
    }
}

static int mode_shrink(Opts o) {
    if (!o.i || !o.o) usage();
    double t0 = now(), until = t0 + o.s;
    int n;
    Board *X = read_board_file(o.i, &n);
    for (int i = 0; i < n; i++) X[i] = canon(&X[i]);
    int nr = 0;
    Board *R = o.r ? read_board_file(o.r, &nr) : NULL;
    for (int i = 0; i < nr; i++) R[i] = canon(&R[i]);
    W w;
    w_init(&w, 21);
    Board *Y = xmalloc(sizeof(Board) * (size_t)n);
    int cut = 0;
    for (int pass = 0; pass < 3 && now() < until; pass++) {
        int changed = 0;
        for (int i = n - 1; i >= 0 && now() < until; i--) {
            int isroot = 0;
            for (int q = 0; q < nr; q++) isroot |= !bcmp(&R[q], &X[i]);
            if (isroot) continue;
            int m = 0;
            for (int q = 0; q < n; q++)
                if (q != i) Y[m++] = X[q];
            int c = 0, g = gfp_sub(&w, Y, m, until, &c);
            if (c) {
                cut = 1;
                break;
            }
            int hasroots = g > 0;
            for (int q = 0; q < nr && hasroots; q++) {
                int in = 0;
                for (int z = 0; z < g; z++) in |= !bcmp(&R[q], &Y[z]);
                hasroots = in;
            }
            if (hasroots) {
                memcpy(X, Y, sizeof(Board) * (size_t)g);
                n = g, changed = 1;
                if (i > n) i = n;
                fprintf(stderr, "shrink: %d boards\n", n);
            }
        }
        if (!changed || cut) break;
    }
    FILE *f = fopen(o.o, "w");
    for (int i = 0; i < n; i++) print_board(f, &X[i]), fputc('\n', f);
    fclose(f);
    printf("shrink %s: closed set of %d boards (%.0f s)\n", cut ? "CUT" : "done", n, now() - t0);
    return 0;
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
            if (h > 1) w &= ~(uint32_t)(x & ((1u << (h - 1)) - 1u));
            b.c[i] = w;
        }
        uint32_t full = ~0u;
        for (int i = 0; i < COLS; i++) full &= b.c[i];
        if (full) continue;
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        int k = (int)(x % NK);
        for (int mi = 0; mi < NMOVES[k]; mi++) {
            const Move *m = &MOVES[k][mi];
            int found = -1;
            for (int r = 0; r < NCOR[k]; r++) {
                int same = CORS[k][r].width == m->width;
                for (int c = 0; c < m->width && same; c++) same = CORS[k][r].col[c] == m->cells[c];
                if (same) found = r;
            }
            if (found < 0) return 1;
            Board o1, o2;
            int l1 = drop(&b, m, &o1), l2 = cdrop(&b, k, found, m->col, &o2);
            if (l1 != l2 || (!l1 && bcmp(&o1, &o2))) {
                fprintf(stderr, "xtest: engines differ\n");
                return 1;
            }
            agree++;
        }
    }
    printf("xtest OK: %ld drops agree\n", agree);
    return 0;
}

/* exact: does any strategy keep the bag's end in the band? (any width) */
typedef struct {
    Board *b;
    int n;
    atomic_int next;
    double x;
    FILE *out;
    pthread_mutex_t lock;
    atomic_int yes, no, cut;
} BFJob;
static void *bf_worker(void *arg) {
    BFJob *j = arg;
    W w;
    w_init(&w, 21);
    char line[1 << 16];
    Vec E = {0};
    for (;;) {
        int i = atomic_fetch_add(&j->next, 1);
        if (i >= j->n) break;
        w.cut = 0, w.nodes = 0, w.deadline = now() + j->x;
        w_targets(&w, &(TSet){0}, 0);
        double t0 = now();
        int r = bforce(&w, &j->b[i], FULLMASK);
        int len = sprint_board(line, &j->b[i]);
        if (w.cut) {
            atomic_fetch_add(&j->cut, 1);
            len += sprintf(line + len, " | cut |");
        } else if (r) {
            atomic_fetch_add(&j->yes, 1);
            HSet vis;
            hs_init(&vis, 1 << 16);
            E.n = 0;
            w.deadline = 1e300;
            bends_rec(&w, &j->b[i], FULLMASK, &vis, &E);
            vsortu(&E);
            free(vis.t), free(vis.used);
            len += sprintf(line + len, " | band %zu |", E.n);
            for (size_t q = 0; q < E.n && q < 64; q++) {
                len += sprintf(line + len, q ? "; " : " ");
                len += sprint_board(line + len, &E.v[q].b);
            }
        } else {
            atomic_fetch_add(&j->no, 1);
            len += sprintf(line + len, " | noband |");
        }
        len += sprintf(line + len, " | %.2fs %llu\n", now() - t0, (unsigned long long)w.nodes);
        pthread_mutex_lock(&j->lock);
        fputs(line, j->out);
        fflush(j->out);
        pthread_mutex_unlock(&j->lock);
    }
    vfree(&E);
    w_free(&w);
    return NULL;
}
static int mode_bandforce(Opts o) {
    if (!o.i || !o.o) usage();
    BFJob j;
    memset(&j, 0, sizeof j);
    j.b = read_board_file(o.i, &j.n);
    j.x = o.x;
    j.out = fopen(o.o, "w");
    pthread_mutex_init(&j.lock, NULL);
    double t0 = now();
    pthread_t th[4];
    for (int i = 0; i < o.t; i++) pthread_create(&th[i], NULL, bf_worker, &j);
    for (int i = 0; i < o.t; i++) pthread_join(th[i], NULL);
    fclose(j.out);
    printf("bandforce: %d boards: %d have a strategy into the band, %d have none (exact), %d cut; %.0f s\n", j.n,
           atomic_load(&j.yes), atomic_load(&j.no), atomic_load(&j.cut), now() - t0);
    return 0;
}

/* pair: two sibling boards; their end sets found apart (annealing, shrink) and then jointly
 * (each re-searched with the other's policy fixed and its end boards free), union sizes compared */
static int solve_one(W *w, const Board *b, double u, Policy *P, Board *E) {
    double obj = pol_search(w, b, now() + u, P);
    if (obj > 1e29) return -1;
    const Policy *save = OTHER_P;
    OTHER_P = NULL;
    int n = pol_ends(w, P, b, E, MAXE);
    OTHER_P = save;
    w->cut = 0, w->deadline = now() + 30;
    n = shrink_ends(w, b, E, n);
    TSet T;
    ts_build(&T, E, n);
    w_targets(w, &T, 0);
    w->cut = 0, w->deadline = now() + 60;
    int ok = force(w, &T, b, FULLMASK) && !w->cut;
    ts_free(&T);
    return ok ? n : -1;
}
static int union_size(const Board *A, int na, const Board *B, int nb) {
    TSet T;
    Board *all = xmalloc(sizeof(Board) * (size_t)(na + nb + 1));
    memcpy(all, A, sizeof(Board) * (size_t)na), memcpy(all + na, B, sizeof(Board) * (size_t)nb);
    ts_build(&T, all, na + nb);
    int n = T.n;
    ts_free(&T), free(all);
    return n;
}
typedef struct {
    Board (*pr)[2];
    int n;
    atomic_int next;
    double u;
    FILE *out;
    pthread_mutex_t lock;
} PairJob;
static void *pair_worker(void *arg) {
    PairJob *j = arg;
    W w;
    w_init(&w, 20);
    static _Thread_local Board E0[MAXE], E1[MAXE], F0[MAXE], F1[MAXE];
    for (;;) {
        int i = atomic_fetch_add(&j->next, 1);
        if (i >= j->n) break;
        Board *b = j->pr[i];
        w.rng = 0x9E3779B97F4A7C15ull * (uint64_t)(i + 1);
        Policy P0, P1, Q0, Q1;
        OTHER_P = NULL;
        int n0 = solve_one(&w, &b[0], j->u, &P0, E0), n1 = solve_one(&w, &b[1], j->u, &P1, E1);
        int m0 = -1, m1 = -1, ua = -1, ub = -1;
        if (n0 > 0 && n1 > 0) {
            ua = union_size(E0, n0, E1, n1);
            OTHER_P = &P1, OTHER_B = b[1];
            m0 = solve_one(&w, &b[0], j->u, &Q0, F0);
            OTHER_P = NULL;
            if (m0 > 0) {
                OTHER_P = &Q0, OTHER_B = b[0];
                m1 = solve_one(&w, &b[1], j->u, &Q1, F1);
                OTHER_P = NULL;
                if (m1 > 0) ub = union_size(F0, m0, F1, m1);
            }
        }
        pthread_mutex_lock(&j->lock);
        print_board(j->out, &b[0]), fputs(" ; ", j->out), print_board(j->out, &b[1]);
        fprintf(j->out, " | apart %d %d union %d | joint %d %d union %d\n", n0, n1, ua, m0, m1, ub);
        fflush(j->out);
        pthread_mutex_unlock(&j->lock);
    }
    w_free(&w);
    return NULL;
}
static int mode_pair(Opts o) {
    if (!o.i || !o.o) usage();
    FILE *f = fopen(o.i, "r");
    if (!f) {
        perror(o.i);
        return 2;
    }
    PairJob j;
    memset(&j, 0, sizeof j);
    j.pr = xmalloc(sizeof(Board[2]) * 4096);
    char line[4096];
    while (fgets(line, sizeof line, f) && j.n < 4096) {
        const char *s = parse_board(line, &j.pr[j.n][0]);
        if (!s) continue;
        while (*s == ' ' || *s == ';') s++;
        if (!parse_board(s, &j.pr[j.n][1])) continue;
        j.n++;
    }
    fclose(f);
    j.u = o.u, j.out = fopen(o.o, "w");
    pthread_mutex_init(&j.lock, NULL);
    pthread_t th[4];
    for (int i = 0; i < o.t; i++) pthread_create(&th[i], NULL, pair_worker, &j);
    for (int i = 0; i < o.t; i++) pthread_join(th[i], NULL);
    fclose(j.out);
    printf("pair: %d pairs done\n", j.n);
    return 0;
}

int main(int argc, char **argv) {
    build_moves();
    build_check_pieces();
    if (argc < 2) usage();
    const char *mode = argv[1];
    if (!strcmp(mode, "xtest")) return mode_xtest(argc > 2 ? atoi(argv[2]) : 100000);
    Opts o = parse_opts(argc, argv, 2);
    if (!strcmp(mode, "collect")) return mode_collect(o);
    if (!strcmp(mode, "close")) return mode_close(o);
    if (!strcmp(mode, "verify")) return mode_verify(o);
    if (!strcmp(mode, "shrink")) return mode_shrink(o);
    if (!strcmp(mode, "bandforce")) return mode_bandforce(o);
    if (!strcmp(mode, "pair")) return mode_pair(o);
    usage();
    return 2;
}
