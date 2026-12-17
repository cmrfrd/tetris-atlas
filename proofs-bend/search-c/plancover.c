/*
 * plancover.c: how much of a closed bag-boundary family F is covered by simple one-bag strategies.
 *
 * Build (from the repository root):
 *   cc -O3 -march=native -std=c11 -pthread proofs-bend/search-c/plancover.c -o artifacts/worker-2/plancover/bin/plancover
 *
 * Modes:
 *   plancover place N SEED          N random placements, the same lines as `complete place N SEED`
 *                                   (engine cross-check: cmp the two outputs)
 *   plancover run -f FAMILY -o OUT [-a FROM] [-n COUNT] [-r SEED] [-t THREADS] [-M]
 *                 [-s1 SEC] [-s2 SEC] [-s3 SEC] [-W WMAX] [-m MEMO_LOG2] [-b BOARD] [-L INDICES] [-X] [-P 1|2]
 *                                   boards FROM .. FROM+COUNT-1 of a seeded random permutation of
 *                                   FAMILY (one board a line, ten column words); one result line per
 *                                   board appended to OUT (resume: run the next range to another file)
 *                                   -s1: wall limit of the fixed-plan search until a first plan,
 *                                   -s2: of the branch and bound after it, -s3: of each width w;
 *                                   -W: largest w (the width search for w > 1 runs only for boards
 *                                   without a fixed plan); -b: one root instead of the sample;
 *                                   -L: a file of sample indices (one a line) instead of the range;
 *                                   controls: -X runs every w from 1 for every board, -P 1 / -P 2
 *                                   replace the target by "every hole-free board" / "every board"
 *   plancover summary N FILE..      the tables over sample indices 0 .. N-1 (for an index met twice,
 *                                   the later line counts: give rerun files last)
 *
 * Board text: ten column words, bit r of word c is the cell in row r (0 = floor) of column c.
 * The real game: 20 rows, 10 columns, hard drop, any holes inside the bag, no cap of any kind.
 *
 * The engine (Board, GSHAPE, Move, build_moves, colh, drop and the board helpers) is copied
 * unchanged from width.c (a transcription of Tetris/Game.bend, cross-tested there by `xtest`
 * against a second engine and by `xcmp` against crates/tetris-game). `place` prints the lines of
 * `complete place` so the copy can be compared with complete.c's engine.
 *
 * Target. A board t is "in F" when its line is in FAMILY, or with -M when t or its mirror image is.
 * `run` prints how many boards of FAMILY have their mirror image in FAMILY.
 *
 * alive(S, b): the exact AND-OR test "from board b with the kinds S already used, every order of
 * the remaining kinds can be played into F" (no width or count limit), memoised per root on
 * (S, b). A cheap necessary test first: a board ending in F has no holes, so every row above the
 * lowest hole of a column that holds a cell of that column must be cleared; the empty cells of
 * those rows must fit into the 4 r cells still to come. alive only prunes; it never decides a "yes".
 *
 * Item 1/2, fixed plans. A plan gives each kind one move (rotation, column) whatever the order.
 * boards({}) = {root}, boards(T) = union over j in T of move(j) played on boards(T - j). The plan is
 * valid when no play loses and boards(all) lies in F. Depth-first over the kinds (the kind with the
 * fewest moves compatible with the chosen ones next); choosing kind q computes boards(U + q) for
 * every subset U of the chosen kinds, and a board that loses or is not alive rejects the partial
 * plan (every order of the chosen kinds is a prefix of a full order). Pair tables at the root give
 * forward checking. After the first valid plan the search continues as a branch and bound for the
 * least states (sum |boards(T)|), edges (sum |boards(T)| * (7 - |T|)) and end boards (|boards(all)|),
 * each minimised separately; the bound is "the remaining subsets add at least one board each".
 * Exhausted = exact; cut by -s2 = an upper bound.
 *
 * Item 3/4, width-w strategies. boards(S) is a set of at most w boards for every used-set S,
 * boards({}) = {root}, and every board of boards(S - p) has a move of p into boards(S), with
 * boards(all) in F. The search fills the subsets by size; boards(S) is an inclusion-minimal
 * hitting set (size <= w) of the obligations succ(b, p) (the alive results of p's moves on b) of
 * its predecessors (WLOG, as in lattice.c), and after a fill every superset's obligations from its
 * filled predecessors must still be hittable by w boards. Chronological backtracking, no ranking
 * cut: an uncut "none" is exact. w = 1 is generalisation A (one board per used-set). States and
 * edges of the strategy found are reported, not minimised.
 *
 * Every per-board search has a wall limit; a cut is reported as C and is never a "no".
 * The alive memo is a cache: when full it is emptied and the search goes on (mclear counts it).
 * For a target file of at most 64 boards (controls) alive also uses width.c's reach test.
 *
 * Output line keys: fp (fixed plan Y/N/C), np (valid plans visited), bnb (X exhausted, C cut),
 * mS/mE/mEnd (least states/edges/end boards over the plans visited), f* (the first plan),
 * e* (the plan with least edges), plan/eplan (kind, Game rotation index, leftmost column),
 * w1..w4 (Y/N/C, - not run), wmin/wS/wE/wEnd (the width strategy found), wends (its end boards).
 * plancover_check.py replays fixed plans independently and runs `width check` on width strategies.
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

/* ================================================================ engine (copied from width.c) */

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
    uint8_t low[4];
    uint32_t cells[4];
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

/* ================================================================ place (cross-check with complete.c) */

static uint32_t xs_next(uint32_t *x) {
    uint32_t v = *x;
    v ^= v << 13;
    v ^= v >> 17;
    v ^= v << 5;
    *x = v;
    return v;
}

/* the board generator of `complete place`; the outcome from drop */
static int mode_place(long n, uint32_t seed) {
    uint32_t x = seed ? seed : 1;
    for (long t = 0; t < n; t++) {
        Board b;
        uint32_t base = xs_next(&x) % 21u;
        uint32_t rows = xs_next(&x);
        for (int k = 0; k < 10; k++) {
            uint32_t r = xs_next(&x) % 5u;
            uint32_t h = base + r < 2 ? 0 : base + r - 2;
            if (h > 20) h = 20;
            uint32_t m = h ? (1u << h) - 1u : 0;
            uint32_t top = h ? 1u << (h - 1) : 0;
            b.c[k] = ((xs_next(&x) | rows) & m) | top;
        }
        int piece = (int)(xs_next(&x) % 7u), rot = (int)(xs_next(&x) % 4u), col = (int)(xs_next(&x) % 11u);
        print_board(stdout, &b);
        printf(" %c %d %d :", KNAME[piece], rot, col);
        int mi = -1;
        for (int i = 0; i < NMOVES[piece]; i++) {
            const Move *m = &MOVES[piece][i];
            if (m->col == col && !memcmp(&GSHAPE[piece][m->rot], &GSHAPE[piece][rot], sizeof(GShape))) mi = i;
        }
        if (mi < 0) {
            printf(" I\n");
            continue;
        }
        Board o;
        if (drop(&b, &MOVES[piece][mi], &o)) printf(" T\n");
        else {
            printf(" P %d ", (cells(&b) + 4 - cells(&o)) / 10);
            print_board(stdout, &o);
            printf("\n");
        }
    }
    return 0;
}

/* ================================================================ the family */

static Board *FB;
static uint32_t FN;
static uint32_t *FT;
static uint64_t FTMASK;
static int MIRROR, FHOLEFREE, ALLW, TARGET, SMALLT; /* TARGET 0: the family, 1: every hole-free board, 2: every board */

static int fset_has(const Board *b) {
    uint64_t i = bhash(b) & FTMASK;
    for (;;) {
        uint32_t v = FT[i];
        if (!v) return 0;
        if (!bcmp(&FB[v - 1], b)) return 1;
        i = (i + 1) & FTMASK;
    }
}
static int holes(const Board *b);
static inline int inF(const Board *b) {
    if (TARGET) return TARGET == 2 || holes(b) == 0;
    if (fset_has(b)) return 1;
    if (MIRROR) {
        Board m = mirror(b);
        return fset_has(&m);
    }
    return 0;
}

static int load_family(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) {
        perror(path);
        return 0;
    }
    size_t cap = 1 << 20;
    FB = xmalloc(cap * sizeof(Board));
    char *line = NULL;
    size_t ln = 0;
    while (getline(&line, &ln, f) > 0) {
        Board b;
        if (!parse_board(line, &b)) continue;
        if (FN == cap) cap *= 2, FB = xrealloc(FB, cap * sizeof(Board));
        FB[FN++] = b;
    }
    free(line);
    fclose(f);
    uint64_t tc = 1;
    while (tc < 2ull * FN) tc <<= 1;
    FT = calloc(tc, sizeof(uint32_t));
    FTMASK = tc - 1;
    uint32_t dup = 0;
    for (uint32_t j = 0; j < FN; j++) {
        uint64_t i = bhash(&FB[j]) & FTMASK;
        int seen = 0;
        while (FT[i]) {
            if (!bcmp(&FB[FT[i] - 1], &FB[j])) {
                seen = 1;
                break;
            }
            i = (i + 1) & FTMASK;
        }
        if (seen) dup++;
        else FT[i] = j + 1;
    }
    uint32_t mir = 0, holey = 0;
    for (uint32_t j = 0; j < FN; j++) {
        Board m = mirror(&FB[j]);
        mir += (uint32_t)fset_has(&m);
        holey += holes(&FB[j]) > 0;
    }
    FHOLEFREE = holey == 0 && TARGET != 2;
    SMALLT = FN <= 64 && !TARGET;
    fprintf(stderr, "family %s: %u boards, %u duplicate lines, %u with mirror image in the file, %u with holes\n", path,
            FN, dup, mir, holey);
    return 1;
}

/* ================================================================ reach (copied from width.c)
 * A necessary condition for a state with board B and k pieces to come to end on t; used in
 * alive only for small target files (controls, at most 64 boards), where it replaces the
 * hole test as the cheap filter. See width.c for the argument. */

static int bheight(const Board *b) {
    uint32_t a = 0;
    for (int i = 0; i < COLS; i++) a |= b->c[i];
    return colh(a);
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


static int reach_any(const Board *b, int k) {
    SrcB s;
    prep_src(&s, b);
    for (uint32_t j = 0; j < FN; j++) {
        if (reach1(&s, k, &FB[j], cells(&FB[j]))) return 1;
        if (MIRROR) {
            Board m = mirror(&FB[j]);
            if (reach1(&s, k, &m, cells(&m))) return 1;
        }
    }
    return 0;
}

/* ================================================================ per-root context */

typedef struct {
    Board b;
    uint32_t gen;
    uint8_t S, v;
} MEnt;
typedef struct {
    Board *v;
    int n, cap;
} BL;

enum { HSCAP = 2048, OBLMAX = 28, SUCCMAX = 40 };

typedef struct {
    Board hs[4];
    int n, bad;
} HSet;

typedef struct {
    /* alive memo */
    MEnt *mt;
    uint64_t mmask;
    size_t mn, mlimit;
    uint32_t gen;
    double deadline;
    long nodes;
    int abort, hsover;
    long memofull; /* times the memo was emptied */
    Board root;
    /* fixed plans */
    int dom[NK][SUCCMAX], nd[NK];
    uint8_t pc[NK][SUCCMAX][NK][SUCCMAX];
    int mv[NK];
    BL L[128];
    int found, extend_budget;
    double t_found, s2;
    long nplans;
    int bestS, bestE, bestEnd;
    int fS, fE, fEnd, fW, fplan[NK];
    int eS, eE, eEnd, eplan[NK];
    int w1plan; /* some valid plan has one board per used-set */
    int w1S, w1E;
    /* width strategies */
    BL W[128];
    Board obl[128][OBLMAX][SUCCMAX];
    int onl[128][OBLMAX], no[128];
    HSet *hsl[128];
    int nhs[128];
    Board lob[OBLMAX][SUCCMAX];
    int lnl[OBLMAX];
} Ctx;

static int ORD[128], POS[128];

static void bl_push(BL *l, const Board *b) {
    if (l->n == l->cap) l->cap = l->cap ? l->cap * 2 : 8, l->v = xrealloc(l->v, (size_t)l->cap * sizeof(Board));
    l->v[l->n++] = *b;
}
static int bq(const void *a, const void *b) { return bcmp(a, b); }
static int sort_uniq(Board *v, int n) {
    if (n < 2) return n;
    qsort(v, (size_t)n, sizeof(Board), bq);
    int w = 1;
    for (int i = 1; i < n; i++)
        if (bcmp(&v[i], &v[w - 1])) v[w++] = v[i];
    return w;
}

static inline int tick(Ctx *x) {
    if (x->abort) return 1;
    if ((++x->nodes & 255) == 0 && now() > x->deadline) x->abort = 1;
    return x->abort;
}

static inline uint64_t mkey(int S, const Board *b) { return bhash(b) ^ ((uint64_t)S * 0x9E3779B97F4A7C15ull); }

static MEnt *memo_get(Ctx *x, int S, const Board *b) {
    uint64_t i = mkey(S, b) & x->mmask;
    for (;;) {
        MEnt *e = &x->mt[i];
        if (e->gen != x->gen) return NULL;
        if (e->S == S && !bcmp(&e->b, b)) return e;
        i = (i + 1) & x->mmask;
    }
}
static void memo_put(Ctx *x, int S, const Board *b, int v) {
    if (x->mn >= x->mlimit) { /* a cache: drop every entry and go on */
        x->memofull++;
        x->gen++;
        if (x->gen == 0) {
            for (uint64_t i = 0; i <= x->mmask; i++) x->mt[i].gen = 0;
            x->gen = 1;
        }
        x->mn = 0;
    }
    uint64_t i = mkey(S, b) & x->mmask;
    for (;;) {
        MEnt *e = &x->mt[i];
        if (e->gen != x->gen) {
            e->gen = x->gen, e->S = (uint8_t)S, e->b = *b, e->v = (uint8_t)v;
            x->mn++;
            return;
        }
        if (e->S == S && !bcmp(&e->b, b)) {
            e->v = (uint8_t)v;
            return;
        }
        i = (i + 1) & x->mmask;
    }
}

/* necessary for reaching a hole-free board with r more pieces */
static int hole_ok(const Board *b, int r) {
    uint32_t need_rows = 0;
    for (int c = 0; c < COLS; c++) {
        uint32_t w = b->c[c];
        int h = colh(w);
        uint32_t empty = ~w & (h ? (0xFFFFFFFFu >> (32 - h)) : 0);
        if (!empty) continue;
        int lh = __builtin_ctz(empty);
        need_rows |= w & ~((2u << lh) - 1u);
    }
    if (!need_rows) return 1;
    int fill = 10 * __builtin_popcount(need_rows);
    for (int c = 0; c < COLS; c++) fill -= __builtin_popcount(b->c[c] & need_rows);
    return fill <= 4 * r;
}

typedef struct {
    Board b;
    int s;
} SB;
static int sbq(const void *a, const void *b) {
    const SB *p = a, *q = b;
    return p->s - q->s;
}

/* exact: every order of the kinds outside S can be played from b into F */
static int alive(Ctx *x, int S, const Board *b) {
    if (S == FULLMASK) return inF(b);
    if (tick(x)) return 1;
    MEnt *e = memo_get(x, S, b);
    if (e) return e->v;
    int r = NK - __builtin_popcount((unsigned)S);
    int res = 1;
    if (FHOLEFREE && !hole_ok(b, r)) res = 0;
    else if (SMALLT && !reach_any(b, r)) res = 0;
    else {
        SB su[NK][SUCCMAX];
        int ns[NK];
        /* cheap pass for every kind first: a kind with no plausible move fails at once */
        for (int p = 0; p < NK && res; p++) {
            if (S >> p & 1) continue;
            int T = S | 1 << p, n = 0;
            for (int m = 0; m < NMOVES[p]; m++) {
                Board o;
                if (drop(b, &MOVES[p][m], &o)) continue;
                if (T == FULLMASK ? !inF(&o) : FHOLEFREE && !hole_ok(&o, r - 1)) continue;
                MEnt *f = T == FULLMASK ? NULL : memo_get(x, T, &o);
                if (f && !f->v) continue;
                su[p][n].b = o, su[p][n].s = f ? -1 : bscore(&o), n++;
            }
            ns[p] = n;
            if (!n) res = 0;
        }
        for (int p = 0; p < NK && res; p++) {
            if (S >> p & 1) continue;
            int T = S | 1 << p, ok = 0;
            if (T == FULLMASK) continue; /* filtered by inF above */
            qsort(su[p], (size_t)ns[p], sizeof(SB), sbq);
            for (int i = 0; i < ns[p] && !ok; i++) ok = alive(x, T, &su[p][i].b);
            if (!ok) res = 0;
        }
    }
    if (x->abort) return 1;
    memo_put(x, S, b, res);
    return res;
}

/* ================================================================ fixed plans */

static int paircompat(Ctx *x, int k, int a, int q, int c) {
    uint8_t *p = &x->pc[k][a][q][c];
    if (*p) return *p == 1;
    int T = 1 << k | 1 << q, ok = 1;
    Board b1, b2;
    if (drop(&x->root, &MOVES[k][a], &b1) || drop(&b1, &MOVES[q][c], &b2) || !alive(x, T, &b2)) ok = 0;
    if (ok && (drop(&x->root, &MOVES[q][c], &b1) || drop(&b1, &MOVES[k][a], &b2) || !alive(x, T, &b2))) ok = 0;
    if (x->abort) return 1;
    *p = ok ? 1 : 2;
    x->pc[q][c][k][a] = *p;
    return ok;
}

/* boards(U + q) for every subset U of K; 0 when a play loses or a board is not alive */
static int extend(Ctx *x, int K, int q) {
    int subs[128], ns = 0;
    for (int c = 0; c <= NK; c++) {
        int U = K;
        for (;;) {
            if (__builtin_popcount((unsigned)U) == c) subs[ns++] = U;
            if (!U) break;
            U = (U - 1) & K;
        }
    }
    for (int i = 0; i < ns; i++) {
        int T = subs[i] | 1 << q;
        BL *l = &x->L[T];
        l->n = 0;
        for (int j = 0; j < NK; j++) {
            if (!(T >> j & 1)) continue;
            BL *pl = &x->L[T & ~(1 << j)];
            const Move *m = &MOVES[j][x->mv[j]];
            for (int t = 0; t < pl->n; t++) {
                Board o;
                if (drop(&pl->v[t], m, &o)) return 0;
                bl_push(l, &o);
            }
        }
        l->n = sort_uniq(l->v, l->n);
        for (int t = 0; t < l->n; t++)
            if (T == FULLMASK ? !inF(&l->v[t]) : !alive(x, T, &l->v[t])) return 0;
        if (x->abort) return 0;
    }
    return 1;
}

static void record(Ctx *x, int S, int E) {
    int ends = x->L[FULLMASK].n, mw = 0;
    for (int T = 0; T < 128; T++) mw = x->L[T].n > mw ? x->L[T].n : mw;
    x->nplans++;
    if (!x->found) {
        x->found = 1, x->t_found = now();
        x->fS = S, x->fE = E, x->fEnd = ends, x->fW = mw;
        memcpy(x->fplan, x->mv, sizeof x->fplan);
        x->bestS = S, x->bestE = E, x->bestEnd = ends;
        x->eS = S, x->eE = E, x->eEnd = ends;
        memcpy(x->eplan, x->mv, sizeof x->eplan);
        x->deadline = x->t_found + x->s2;
    }
    if (S < x->bestS) x->bestS = S;
    if (ends < x->bestEnd) x->bestEnd = ends;
    if (E < x->bestE) {
        x->bestE = E;
        x->eS = S, x->eE = E, x->eEnd = ends;
        memcpy(x->eplan, x->mv, sizeof x->eplan);
    }
    if (mw == 1 && !x->w1plan) x->w1plan = 1, x->w1S = S, x->w1E = E;
}

static inline int e0(int k) { return 7 * (1 << k) - (k ? k * (1 << (k - 1)) : 0); }

static void fdfs(Ctx *x, int K, int curS, int curE) {
    if (tick(x)) return;
    if (K == FULLMASK) {
        record(x, curS, curE);
        return;
    }
    int cand[NK][SUCCMAX], nc[NK], best = -1;
    for (int q = 0; q < NK; q++) {
        if (K >> q & 1) continue;
        nc[q] = 0;
        for (int i = 0; i < x->nd[q]; i++) {
            int m = x->dom[q][i], ok = 1;
            for (int k = 0; k < NK && ok; k++)
                if (K >> k & 1) ok = paircompat(x, k, x->mv[k], q, m);
            if (x->abort) return;
            if (ok) cand[q][nc[q]++] = m;
        }
        if (!nc[q]) return;
        if (best < 0 || nc[q] < nc[best]) best = q;
    }
    int K2 = K | 1 << best, k2 = __builtin_popcount((unsigned)K2);
    for (int i = 0; i < nc[best]; i++) {
        x->mv[best] = cand[best][i];
        if (!extend(x, K, best)) {
            if (x->abort) break;
            continue;
        }
        int nS = curS, nE = curE;
        for (int T = 0; T < 128; T++)
            if ((T & K2) == T && (T >> best & 1)) nS += x->L[T].n, nE += x->L[T].n * (NK - __builtin_popcount((unsigned)T));
        int lbS = nS + (128 - (1 << k2)), lbE = nE + 448 - e0(k2);
        if (x->found && x->bestEnd == 1 && lbS >= x->bestS && lbE >= x->bestE) continue;
        fdfs(x, K2, nS, nE);
        if (x->abort) break;
        if (x->found && x->bestEnd == 1 && x->bestS == 128 && x->bestE == 448) break; /* the floor */
    }
    x->mv[best] = -1;
}

/* ================================================================ width-w strategies */

static int succs(Ctx *x, const Board *b, int p, int T, Board *out) {
    int n = 0;
    for (int m = 0; m < NMOVES[p]; m++) {
        Board o;
        if (drop(b, &MOVES[p][m], &o)) continue;
        if (T == FULLMASK ? !inF(&o) : !alive(x, T, &o)) continue;
        out[n++] = o;
    }
    return sort_uniq(out, n);
}

static inline int in_sorted(const Board *v, int n, const Board *b) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) / 2, c = bcmp(&v[mid], b);
        if (!c) return 1;
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}

typedef struct {
    Board (*o)[SUCCMAX];
    int *nl, no, w;
    Board ch[4];
    Board ex[4 * SUCCMAX];
    HSet *out;
    int nout, cap, over, any; /* any: stop at the first hitting set (no minimality needed) */
} HS;

static void hs_rec(HS *h, int nch, int nex) {
    if (h->over || (h->any && h->nout)) return;
    int best = -1, bavail = 1 << 30;
    for (int j = 0; j < h->no; j++) {
        int hit = 0;
        for (int c = 0; c < nch && !hit; c++) hit = in_sorted(h->o[j], h->nl[j], &h->ch[c]);
        if (hit) continue;
        int avail = 0;
        for (int t = 0; t < h->nl[j]; t++) {
            int ex = 0;
            for (int e = 0; e < nex && !ex; e++) ex = !bcmp(&h->ex[e], &h->o[j][t]);
            avail += !ex;
        }
        if (!avail) return;
        if (avail < bavail) bavail = avail, best = j;
    }
    if (best < 0) {
        if (!h->any) /* minimal: every chosen board hits some obligation no other chosen board hits */
            for (int c = 0; c < nch; c++) {
                int essential = 0;
                for (int j = 0; j < h->no && !essential; j++) {
                    if (!in_sorted(h->o[j], h->nl[j], &h->ch[c])) continue;
                    int other = 0;
                    for (int d = 0; d < nch && !other; d++)
                        if (d != c) other = in_sorted(h->o[j], h->nl[j], &h->ch[d]);
                    essential = !other;
                }
                if (!essential) return;
            }
        if (h->nout == h->cap) {
            h->over = 1;
            return;
        }
        HSet *s = &h->out[h->nout++];
        s->n = nch, s->bad = 0;
        for (int c = 0; c < nch; c++) s->hs[c] = h->ch[c], s->bad += bscore(&h->ch[c]);
        return;
    }
    if (nch == h->w) return;
    for (int t = 0; t < h->nl[best]; t++) {
        const Board *e = &h->o[best][t];
        int ex = 0;
        for (int q = 0; q < nex && !ex; q++) ex = !bcmp(&h->ex[q], e);
        if (ex) continue;
        h->ch[nch] = *e;
        hs_rec(h, nch + 1, nex);
        if (h->over || (h->any && h->nout)) return;
        h->ex[nex++] = *e;
    }
}

static int hsq(const void *a, const void *b) {
    const HSet *p = a, *q = b;
    if (p->n != q->n) return p->n - q->n;
    return p->bad - q->bad;
}

/* obligations of T from its filled predecessors (position <= i) into o; -1 when one is empty */
static int obligations(Ctx *x, int T, int i, Board (*o)[SUCCMAX], int *nl) {
    int n = 0;
    for (int p = 0; p < NK; p++) {
        if (!(T >> p & 1)) continue;
        int P = T & ~(1 << p);
        if (POS[P] > i) continue;
        for (int t = 0; t < x->W[P].n; t++) {
            if (n == OBLMAX) {
                fprintf(stderr, "obligation overflow\n");
                exit(2);
            }
            nl[n] = succs(x, &x->W[P].v[t], p, T, o[n]);
            if (!nl[n]) return -1;
            n++;
        }
    }
    return n;
}

static int wdfs(Ctx *x, int i, int w) {
    if (i == 128) return 1;
    if (tick(x)) return 0;
    int S = ORD[i];
    int no = obligations(x, S, i, x->obl[i], x->onl[i]);
    if (no < 0 || x->abort) return 0;
    HS h = {.o = x->obl[i], .nl = x->onl[i], .no = no, .w = w, .out = x->hsl[i], .cap = HSCAP};
    hs_rec(&h, 0, 0);
    if (h.over) {
        x->hsover = 1, x->abort = 1;
        return 0;
    }
    x->nhs[i] = h.nout;
    qsort(x->hsl[i], (size_t)h.nout, sizeof(HSet), hsq);
    for (int c = 0; c < x->nhs[i]; c++) {
        BL *l = &x->W[S];
        l->n = 0;
        for (int t = 0; t < x->hsl[i][c].n; t++) bl_push(l, &x->hsl[i][c].hs[t]);
        int ok = 1;
        for (int q = 0; q < NK && ok; q++) { /* every superset must stay hittable */
            if (S >> q & 1) continue;
            int T = S | 1 << q;
            int nlo = obligations(x, T, i, x->lob, x->lnl);
            if (nlo < 0) ok = 0;
            else {
                HS g = {.o = x->lob, .nl = x->lnl, .no = nlo, .w = w, .out = x->hsl[127], .cap = 1, .any = 1};
                hs_rec(&g, 0, 0);
                ok = g.nout > 0;
            }
            if (x->abort) return 0;
        }
        if (ok && wdfs(x, i + 1, w)) return 1;
        if (x->abort) return 0;
    }
    return 0;
}

/* ================================================================ per board */

typedef struct {
    const char *out;
    long from, count;
    long *list; /* -L: sample indices to run instead of a range */
    uint32_t *perm;
    Board one; /* -b: a single root instead of the sample */
    double s1, s2, s3;
    int wmax, mlog;
    atomic_long next;
    pthread_mutex_t mu;
    FILE *f;
} Job;

static void reset(Ctx *x) {
    x->gen++;
    if (x->gen == 0) { /* wrapped: clear the table */
        for (uint64_t i = 0; i <= x->mmask; i++) x->mt[i].gen = 0;
        x->gen = 1;
    }
    x->mn = 0, x->abort = 0, x->memofull = 0, x->hsover = 0, x->nodes = 0;
}

static void plan_str(char *s, const int *mv) {
    int n = 0;
    for (int k = 0; k < NK; k++) {
        const Move *m = &MOVES[k][mv[k]];
        n += sprintf(s + n, k ? ",%c%d.%d" : "%c%d.%d", KNAME[k], m->rot, m->col);
    }
}

static void do_board(Job *J, Ctx *x, long si) {
    uint32_t bi = J->perm ? J->perm[si] : 0;
    x->root = J->perm ? FB[bi] : J->one;
    reset(x);
    double t0 = now();
    /* --- fixed plans */
    x->deadline = t0 + J->s1;
    x->s2 = J->s2;
    int ra = alive(x, 0, &x->root);
    memset(x->pc, 0, sizeof x->pc);
    x->found = 0, x->nplans = 0, x->w1plan = 0;
    for (int k = 0; k < NK; k++) {
        x->nd[k] = 0, x->mv[k] = -1;
        for (int m = 0; m < NMOVES[k]; m++) {
            Board o;
            if (!drop(&x->root, &MOVES[k][m], &o) && alive(x, 1 << k, &o)) x->dom[k][x->nd[k]++] = m;
        }
    }
    x->L[0].n = 0;
    bl_push(&x->L[0], &x->root);
    if (!x->abort) fdfs(x, 0, 1, NK);
    char fp = x->found ? 'Y' : x->abort ? 'C' : 'N';
    char bnb = x->found ? (x->abort ? 'C' : 'X') : '-';
    double tfix = now() - t0;
    /* --- width strategies */
    char wr[5] = {'-', '-', '-', '-', '-'};
    int ws = 0, we = 0, wend = 0, wmin = 0;
    double tw0 = now();
    int wfrom = 1;
    if (x->w1plan && !ALLW) wr[1] = 'Y', wmin = 1, ws = x->w1S, we = x->w1E, wend = 1, wfrom = 99;
    for (int w = wfrom; w <= J->wmax; w++) {
        if (w > 1 && fp == 'Y' && !ALLW) break; /* item 4 only for boards without a fixed plan */
        x->abort = 0, x->hsover = 0;
        x->deadline = now() + J->s3;
        for (int T = 0; T < 128; T++) x->W[T].n = 0;
        bl_push(&x->W[0], &x->root);
        int r = wdfs(x, 1, w);
        wr[w] = r ? 'Y' : x->abort ? 'C' : 'N';
        if (r) {
            wmin = w, ws = 0, we = 0, wend = x->W[FULLMASK].n;
            for (int T = 0; T < 128; T++) ws += x->W[T].n, we += x->W[T].n * (NK - __builtin_popcount((unsigned)T));
            break;
        }
    }
    double tw = now() - tw0;
    char line[8192], ps[128] = "-", es[128] = "-";
    if (x->found) plan_str(ps, x->fplan), plan_str(es, x->eplan);
    int n = snprintf(line, sizeof line,
                     "i=%ld b=%u alive=%d fp=%c fpt=%.3f np=%ld bnb=%c mS=%d mE=%d mEnd=%d fS=%d fE=%d fEnd=%d fW=%d "
                     "eS=%d eE=%d eEnd=%d plan=%s eplan=%s w1=%c w2=%c w3=%c w4=%c wmin=%d wS=%d wE=%d wEnd=%d wt=%.3f "
                     "memo=%zu mclear=%ld hsover=%d board=",
                     si, bi, ra, fp, tfix, x->nplans, bnb, x->found ? x->bestS : 0, x->found ? x->bestE : 0,
                     x->found ? x->bestEnd : 0, x->found ? x->fS : 0, x->found ? x->fE : 0, x->found ? x->fEnd : 0,
                     x->found ? x->fW : 0, x->found ? x->eS : 0, x->found ? x->eE : 0, x->found ? x->eEnd : 0, ps, es,
                     wr[1], wr[2], wr[3], wr[4], wmin, ws, we, wend, tw, x->mn, x->memofull, x->hsover);
    for (int c = 0; c < COLS; c++) n += snprintf(line + n, sizeof line - n, c ? ",%u" : "%u", x->root.c[c]);
    if (wmin && x->W[FULLMASK].n && wfrom == 1) { /* the end boards of the width strategy found */
        n += snprintf(line + n, sizeof line - n, " wends=");
        for (int t = 0; t < x->W[FULLMASK].n && n < (int)sizeof line - 200; t++)
            for (int c = 0; c < COLS; c++)
                n += snprintf(line + n, sizeof line - n, c ? ",%u" : t ? ";%u" : "%u", x->W[FULLMASK].v[t].c[c]);
    }
    pthread_mutex_lock(&J->mu);
    fprintf(J->f, "%s\n", line);
    fflush(J->f);
    pthread_mutex_unlock(&J->mu);
}

static void *worker(void *arg) {
    Job *J = arg;
    Ctx *x = calloc(1, sizeof(Ctx));
    if (!x) {
        fprintf(stderr, "out of memory (context)\n");
        exit(2);
    }
    uint64_t cap = 1ull << J->mlog;
    x->mt = calloc(cap, sizeof(MEnt));
    if (!x->mt) {
        fprintf(stderr, "out of memory (memo)\n");
        exit(2);
    }
    x->mmask = cap - 1, x->mlimit = cap / 4 * 3;
    for (int i = 0; i < 128; i++) x->hsl[i] = xmalloc(HSCAP * sizeof(HSet));
    for (;;) {
        long k = atomic_fetch_add(&J->next, 1);
        if (k >= J->count) break;
        do_board(J, x, J->list ? J->list[k] : J->from + k);
    }
    return NULL;
}

static uint64_t sm64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static int mode_run(int argc, char **argv) {
    const char *fam = NULL, *out = NULL;
    int single = 0;
    const char *listf = NULL;
    long from = 0, count = 1000;
    uint64_t seed = 20261217;
    int threads = 4;
    Job J;
    memset(&J, 0, sizeof J);
    J.s1 = 2, J.s2 = 1, J.s3 = 2, J.wmax = 4, J.mlog = 21;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "-M")) {
            MIRROR = 1;
            continue;
        }
        if (!strcmp(a, "-X")) { /* control runs: the width search for every board, from w = 1 */
            ALLW = 1;
            continue;
        }
        if (!v) {
            fprintf(stderr, "flag %s needs a value\n", a);
            return 2;
        }
        if (!strcmp(a, "-f")) fam = v;
        else if (!strcmp(a, "-P")) TARGET = atoi(v); /* controls: the target is a predicate, not the file */
        else if (!strcmp(a, "-o")) out = v;
        else if (!strcmp(a, "-L")) listf = v;
        else if (!strcmp(a, "-b")) {
            if (!parse_board(v, &J.one)) {
                fprintf(stderr, "bad board %s\n", v);
                return 2;
            }
            single = 1;
        }
        else if (!strcmp(a, "-a")) from = atol(v);
        else if (!strcmp(a, "-n")) count = atol(v);
        else if (!strcmp(a, "-r")) seed = strtoull(v, NULL, 10);
        else if (!strcmp(a, "-t")) threads = atoi(v);
        else if (!strcmp(a, "-s1")) J.s1 = atof(v);
        else if (!strcmp(a, "-s2")) J.s2 = atof(v);
        else if (!strcmp(a, "-s3")) J.s3 = atof(v);
        else if (!strcmp(a, "-W")) J.wmax = atoi(v);
        else if (!strcmp(a, "-m")) J.mlog = atoi(v);
        else {
            fprintf(stderr, "unknown flag %s\n", a);
            return 2;
        }
        i++;
    }
    if (!fam || !out || threads < 1 || threads > 4 || J.wmax < 1 || J.wmax > 4) {
        fprintf(stderr, "run needs -f FAMILY -o OUT; 1 <= -t <= 4; 1 <= -W <= 4\n");
        return 2;
    }
    build_moves();
    int o = 0; /* subsets by size, then value */
    for (int c = 0; c <= NK; c++)
        for (int S = 0; S < 128; S++)
            if (__builtin_popcount((unsigned)S) == c) POS[S] = o, ORD[o++] = S;
    if (!load_family(fam)) return 2;
    J.perm = xmalloc((size_t)FN * sizeof(uint32_t));
    for (uint32_t i = 0; i < FN; i++) J.perm[i] = i;
    uint64_t s = seed;
    for (uint32_t i = FN - 1; i > 0; i--) {
        uint32_t j = (uint32_t)(sm64(&s) % (uint64_t)(i + 1));
        uint32_t t = J.perm[i];
        J.perm[i] = J.perm[j], J.perm[j] = t;
    }
    if (single) free(J.perm), J.perm = NULL, from = 0, count = 1;
    if (from < 0 || from >= (long)FN) return 2;
    if (from + count > (long)FN) count = (long)FN - from;
    J.from = from, J.count = count;
    if (listf) { /* one sample index a line */
        FILE *lf = fopen(listf, "r");
        if (!lf) {
            perror(listf);
            return 2;
        }
        long cap = 1024, n = 0, v;
        J.list = xmalloc((size_t)cap * sizeof(long));
        while (fscanf(lf, "%ld", &v) == 1) {
            if (v < 0 || v >= (long)FN) continue;
            if (n == cap) cap *= 2, J.list = xrealloc(J.list, (size_t)cap * sizeof(long));
            J.list[n++] = v;
        }
        fclose(lf);
        J.count = count = n;
    }
    J.f = fopen(out, "a");
    if (!J.f) {
        perror(out);
        return 2;
    }
    pthread_mutex_init(&J.mu, NULL);
    atomic_store(&J.next, 0);
    if (TARGET) fprintf(stderr, "target: %s (control run, not the family)\n", TARGET == 1 ? "every hole-free board" : "every board");
    fprintf(stderr, "run: seed %llu, sample %ld..%ld, %d threads, s1 %.1f s2 %.1f s3 %.1f, wmax %d, mirror %d\n",
            (unsigned long long)seed, from, from + count - 1, threads, J.s1, J.s2, J.s3, J.wmax, MIRROR);
    double t0 = now();
    pthread_t th[4];
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 64u << 20);
    for (int i = 0; i < threads; i++) pthread_create(&th[i], &at, worker, &J);
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    fclose(J.f);
    fprintf(stderr, "run done: %ld boards in %.1f s\n", count, now() - t0);
    return 0;
}

/* ================================================================ summary */

typedef struct {
    char fp, bnb, w[5];
    int mS, mE, mEnd, fS, fE, fEnd, fW, wmin, wS, wE, wEnd, mfull, hsover, alive;
    double fpt, wt;
    long np;
} Rec;

static int geti(const char *s, const char *k) {
    const char *p = strstr(s, k);
    return p ? atoi(p + strlen(k)) : 0;
}
static double getd(const char *s, const char *k) {
    const char *p = strstr(s, k);
    return p ? atof(p + strlen(k)) : 0;
}
static char getc_(const char *s, const char *k) {
    const char *p = strstr(s, k);
    return p ? p[strlen(k)] : '?';
}
static int iq(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
static void dist(const char *name, int *v, int n) {
    if (!n) {
        printf("  %-34s n=0\n", name);
        return;
    }
    qsort(v, (size_t)n, sizeof(int), iq);
    double mean = 0;
    for (int i = 0; i < n; i++) mean += v[i];
    printf("  %-34s n=%d min=%d median=%d p90=%d max=%d mean=%.1f\n", name, n, v[0], v[(n - 1) / 2],
           v[(int)((n - 1) * 0.9)], v[n - 1], mean / n);
}

static int mode_summary(int argc, char **argv) {
    long N = atol(argv[2]);
    Rec *R = calloc((size_t)N, sizeof(Rec));
    char *seen = calloc((size_t)N, 1);
    char *line = NULL;
    size_t ln = 0;
    for (int a = 3; a < argc; a++) {
        FILE *f = fopen(argv[a], "r");
        if (!f) {
            perror(argv[a]);
            return 2;
        }
        while (getline(&line, &ln, f) > 0) {
            long i = atol(line + 2);
            if (strncmp(line, "i=", 2) || i < 0 || i >= N) continue; /* a later line replaces an earlier one */
            seen[i] = 1;
            Rec *r = &R[i];
            memset(r, 0, sizeof *r);
            r->alive = geti(line, " alive=");
            r->fp = getc_(line, " fp="), r->bnb = getc_(line, " bnb=");
            r->fpt = getd(line, " fpt="), r->wt = getd(line, " wt=");
            r->np = geti(line, " np=");
            r->mS = geti(line, " mS="), r->mE = geti(line, " mE="), r->mEnd = geti(line, " mEnd=");
            r->fS = geti(line, " fS="), r->fE = geti(line, " fE="), r->fEnd = geti(line, " fEnd="), r->fW = geti(line, " fW=");
            for (int w = 1; w <= 4; w++) {
                char k[8];
                snprintf(k, sizeof k, " w%d=", w);
                r->w[w] = getc_(line, k);
            }
            r->wmin = geti(line, " wmin="), r->wS = geti(line, " wS="), r->wE = geti(line, " wE="), r->wEnd = geti(line, " wEnd=");
            r->mfull = geti(line, " mclear=") > 0, r->hsover = geti(line, " hsover=");
        }
        fclose(f);
    }
    long n = 0, fy = 0, fn = 0, fc = 0, dead = 0, bnbc = 0, w1y = 0, w1n = 0, w1c = 0, mfull = 0, hso = 0;
    int *a1 = malloc(N * sizeof(int)), *a2 = malloc(N * sizeof(int)), *a3 = malloc(N * sizeof(int));
    int *a4 = malloc(N * sizeof(int)), *a5 = malloc(N * sizeof(int)), *a6 = malloc(N * sizeof(int));
    int *a7 = malloc(N * sizeof(int)), *a8 = malloc(N * sizeof(int));
    int n1 = 0;
    double tfp = 0, tw = 0;
    long wmin_cnt[6] = {0}, nofp = 0, nofp_none = 0, nofp_cut = 0, covered = 0, union2 = 0;
    double bytes = 0;
    int *bw = malloc(N * sizeof(int)), *bwS = malloc(N * sizeof(int)), *bwEnd = malloc(N * sizeof(int));
    int nb = 0;
    for (long i = 0; i < N; i++) {
        if (!seen[i]) continue;
        Rec *r = &R[i];
        n++, tfp += r->fpt, tw += r->wt;
        dead += !r->alive, mfull += r->mfull, hso += r->hsover;
        if (r->w[1] == 'Y') w1y++;
        else if (r->w[1] == 'N') w1n++;
        else w1c++;
        if (r->fp == 'Y' || r->w[1] == 'Y' || r->w[2] == 'Y') union2++;
        if (r->fp == 'Y') {
            fy++, bnbc += r->bnb == 'C';
            a1[n1] = r->mS, a2[n1] = r->mE, a3[n1] = r->mEnd, a4[n1] = r->fS, a5[n1] = r->fE, a6[n1] = r->fEnd;
            a7[n1] = (int)(r->np > 2000000000 ? 2000000000 : r->np), a8[n1] = r->fW, n1++;
            covered++, bytes += 7;
            continue;
        }
        if (r->fp == 'N') fn++;
        else fc++;
        nofp++;
        if (r->wmin) {
            wmin_cnt[r->wmin]++, covered++, bytes += r->wE;
            bw[nb] = r->wE, bwS[nb] = r->wS, bwEnd[nb] = r->wEnd, nb++;
        } else {
            int cut = 0;
            for (int w = 1; w <= 4; w++) cut |= r->w[w] == 'C' || r->w[w] == '-';
            if (cut) nofp_cut++;
            else nofp_none++;
        }
    }
    printf("boards: %ld of %ld sample indices present; root not alive (should be 0): %ld; boards whose memo was emptied at least once: %ld; "
           "hitting-set overflow: %ld\n",
           n, N, dead, mfull, hso);
    printf("time: fixed-plan phase %.1f s, width phase %.1f s (summed over boards)\n", tfp, tw);
    printf("item 1 fixed plan: yes %ld (%.2f%%), no %ld (%.2f%%), cut %ld (%.2f%%)\n", fy, 100.0 * fy / n, fn,
           100.0 * fn / n, fc, 100.0 * fc / n);
    printf("item 2 over valid plans (branch and bound; cut %ld of %ld, minima of cut boards are upper bounds):\n", bnbc,
           fy);
    dist("least states", a1, n1);
    dist("least edges", a2, n1);
    dist("least end boards", a3, n1);
    dist("first plan: states", a4, n1);
    dist("first plan: edges", a5, n1);
    dist("first plan: end boards", a6, n1);
    dist("first plan: max boards per used-set", a8, n1);
    dist("valid plans visited (not all if bnb)", a7, n1);
    printf("item 3 one board per used-set (w=1): yes %ld (%.2f%%), no %ld (%.2f%%), cut %ld (%.2f%%)\n", w1y,
           100.0 * w1y / n, w1n, 100.0 * w1n / n, w1c, 100.0 * w1c / n);
    printf("item 4 boards without a fixed plan: %ld (fixed-plan search no %ld, cut %ld)\n", nofp, fn, fc);
    for (int w = 1; w <= 4; w++) {
        long y = 0, no = 0, c = 0, nr = 0;
        for (long i = 0; i < N; i++) {
            if (!seen[i] || R[i].fp == 'Y') continue;
            char v = R[i].w[w];
            y += v == 'Y', no += v == 'N', c += v == 'C', nr += v == '-';
        }
        printf("  w = %d: strategy %ld, exact none %ld, cut %ld, not run (found smaller, or -W) %ld\n", w, y, no, c, nr);
    }
    for (int w = 1; w <= 4; w++) printf("  least w = %d: %ld\n", w, wmin_cnt[w]);
    printf("  no strategy up to the largest w run, every w exact: %ld; some w cut or not run: %ld\n", nofp_none,
           nofp_cut);
    dist("edges of the strategy found", bw, nb);
    dist("states of the strategy found", bwS, nb);
    dist("end boards of the strategy found", bwEnd, nb);
    printf("covered (fixed plan, or width <= 4 strategy): %ld (%.2f%%); fixed plan or w<=2: %ld (%.2f%%)\n", covered,
           100.0 * covered / n, union2, 100.0 * union2 / n);
    printf("item 5 hint bytes (1 byte a placement): mean %.1f over the %ld covered boards; x 2,332,887 = %.0f bytes\n",
           covered ? bytes / covered : 0, covered, covered ? bytes / covered * 2332887.0 : 0);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 4 && !strcmp(argv[1], "place")) {
        build_moves();
        return mode_place(atol(argv[2]), (uint32_t)strtoul(argv[3], NULL, 10));
    }
    if (argc >= 2 && !strcmp(argv[1], "run")) return mode_run(argc, argv);
    if (argc >= 4 && !strcmp(argv[1], "summary")) return mode_summary(argc, argv);
    fprintf(stderr, "usage: plancover place N SEED\n"
                    "       plancover run -f FAMILY -o OUT [-a FROM] [-n COUNT] [-r SEED] [-t THREADS] [-M]\n"
                    "                     [-s1 SEC] [-s2 SEC] [-s3 SEC] [-W WMAX] [-m MEMO_LOG2] [-b BOARD] [-L INDICES]\n"
                    "                     [-X] [-P 1|2]\n"
                    "       plancover summary N FILE..\n");
    return 2;
}
