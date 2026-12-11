/* lattice.c: complete search for width-D bag strategies and their closed families.
 *
 * Build (from the repository root):
 *   cc -O3 -march=native -std=c11 -pthread proofs-bend/search-c/lattice.c -o artifacts/w1/bin/lattice
 *
 * Run:
 *   lattice root   -k MASK -d D -H H [-K HOLES] [-b c0,..,c9] [-t THREADS] [-s SECONDS] [-x] [-n] [-M]
 *   lattice search -k MASK -d D -H H [-K HOLES] [-c CAP] [-t THREADS] [-s SECONDS] [-w SECONDS] [-e SECONDS] [-O 0|1|2] [-r SEED] [-M] -o OUTDIR
 *   lattice place N SEED        print N random placements and their outcomes (engine cross-check)
 *
 * The engine section is copied unchanged from complete.c (a transcription of
 * Tetris/Game.bend); `place` prints the same lines as `complete place`.
 *
 * The class. A bag game with piece set MASK (O=1 I=2 S=4 Z=8 T=16 L=32 J=64)
 * draws every kind of MASK once per bag in any order. For a root board, a
 * width-D strategy assigns a set boards(S) to every subset S of the kinds:
 * boards({}) = {root}; |boards(S)| <= D; for every S, kind p not in S and
 * board b in boards(S), some valid non-losing placement of p on b (any
 * rotation and column, after row clears) lands in boards(S + p); every board
 * has height <= H (a search limit) and every end board (boards(MASK)) has at
 * most HOLES holes. This is exactly a winning one-bag strategy, which may
 * depend on the board and the kinds left in the bag, that never has more than
 * D boards at any point of the bag. Every D-robust plan of complete.c (fixed
 * or partner moves) is one: the boards its plays reach form such sets.
 *
 * The enumeration. Without loss of generality every boards(S) is an
 * inclusion-minimal hitting set of its obligations, the sets succ(b, p) for
 * p in S and b in boards(S - p): shrinking boards(S) to a minimal hitting set
 * inside it keeps every bound and only removes obligations from the
 * supersets, so the end set of the shrunken strategy is a subset of the
 * original one. A depth-first search fills the subsets one at a time; a
 * subset may be filled once every predecessor S - p is filled (it is then
 * "ready"), and the next one filled is the ready subset with the fewest
 * minimal hitting sets (any order that respects predecessors visits the same
 * strategies, since the choice at S depends only on its predecessors). For
 * the chosen subset every minimal hitting set of size <= D is tried
 * (enumerated without repetition by branching on an unhit obligation and
 * excluding the earlier branch elements, then filtered for minimality). After
 * a fill, every superset S + q is checked: if ready, it must have a hitting
 * set of size <= D; if only some predecessors are filled, the obligations of
 * those must already be hittable by D boards (sound: obligations only grow).
 * A branch whose failure is explained by earlier subsets alone returns to
 * the latest of them at once (conflict-directed backjumping: a conflict set
 * is a set of filled subsets whose boards admit no completion; see rec).
 * No ranking, beam or cap prunes anything, so a run that is not cut by time
 * visits every minimal strategy: "none" is exact for the class and the
 * limits. Threads split the branches at one depth by a shared ticket order;
 * the tree is identical in every thread because successor lists, board sets
 * and choices are ordered by board content.
 *
 * root: for D' = 1 .. D (with -n only D' = D), whether a width-D' strategy
 * exists (stops at the first D' that has one; with LATTICE_STRATEGY=FILE in
 * the environment the strategy found is written there as FamilyTable R/E/L
 * rows), then (unless -x) every strategy at D: the number of
 * distinct end sets and of inclusion-minimal end sets, and the smallest
 * width. A closed family only ever needs the minimal end sets.
 *
 * search: closure from the empty board by a depth-first AND-OR search over
 * the minimal end sets, as `complete search -m dfs`: black (exact: every end
 * set holds a black board), gray (on the stack), green (provisional). On
 * success (optionally, -e seconds, more boards are first expanded breadth
 * first outward from the green boards) the greatest closed subset of every
 * discovered non-black board is computed as complete.c does: an unexpanded
 * board stays while some strategy ends inside the live set (a targeted run
 * whose end boards are filtered by membership, stopped at the first such
 * strategy, which is kept as the board's witness). If that takes more than
 * -w seconds (default 120) the closed subset of the expanded boards is used.
 * This only changes the family size. A small closed family containing the
 * empty board is then extracted: greedy, and for D = 1 the shortest lasso
 * inside the closed set (exact within it: d(v) + shortest cycle through v,
 * minimised over v); -O and -r change the child order as in complete.c. family.txt
 * (walk rows "1 c0..c9"), table.txt (FamilyTable R/E/L rows, the strategy of
 * every member re-found by the same enumeration) and plans.txt are written.
 * The outcome line says FOUND, EXHAUSTED (complete: no family of the class
 * under the limits), TIME_CUT or CAPPED (these two prove nothing). -M merges
 * a board with its mirror image (symmetric MASK only); such a family needs
 * mirror landings and cannot be confirmed by the existing prune, so no
 * table.txt is written. Everything here is a producer claim; the exact Bend
 * prune seeded with family.txt confirms a family.
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------ engine (copied from complete.c) */

typedef struct { uint32_t c[10]; } Board;

enum { OUT_INVALID = 0, OUT_TOPOUT = 1, OUT_PLAYED = 2 };

#define C1000 2147483651u
#define C1100 3221225474u
#define C0100 1073741826u
#define C1111 4026531840u
#define C0110 1610612737u
#define C1110 3758096385u
#define C0010 536870913u

typedef struct { uint32_t w[4]; int width; } Shape;

static const char PIECE_NAME[7] = {'O', 'I', 'S', 'Z', 'T', 'L', 'J'};

/* SHAPES[piece][rotation], transcribed from G.shape. */
static const Shape SHAPES[7][4] = {
    {{{C1100, C1100, 0, 0}, 2}, {{C1100, C1100, 0, 0}, 2}, {{C1100, C1100, 0, 0}, 2}, {{C1100, C1100, 0, 0}, 2}},
    {{{C1000, C1000, C1000, C1000}, 4}, {{C1111, 0, 0, 0}, 1}, {{C1000, C1000, C1000, C1000}, 4}, {{C1111, 0, 0, 0}, 1}},
    {{{C0100, C1100, C1000, 0}, 3}, {{C1100, C0110, 0, 0}, 2}, {{C0100, C1100, C1000, 0}, 3}, {{C1100, C0110, 0, 0}, 2}},
    {{{C1000, C1100, C0100, 0}, 3}, {{C0110, C1100, 0, 0}, 2}, {{C1000, C1100, C0100, 0}, 3}, {{C0110, C1100, 0, 0}, 2}},
    {{{C1000, C1100, C1000, 0}, 3}, {{C0100, C1110, 0, 0}, 2}, {{C0100, C1100, C0100, 0}, 3}, {{C1110, C0100, 0, 0}, 2}},
    {{{C0100, C0100, C1100, 0}, 3}, {{C1110, C0010, 0, 0}, 2}, {{C1100, C1000, C1000, 0}, 3}, {{C1000, C1110, 0, 0}, 2}},
    {{{C1100, C0100, C0100, 0}, 3}, {{C0010, C1110, 0, 0}, 2}, {{C1000, C1000, C1100, 0}, 3}, {{C1110, C1000, 0, 0}, 2}},
};

/* Distinct rotations per piece, as Pre.rotations. */
static const int NROT[7] = {1, 2, 2, 2, 4, 4, 4};

static inline int height_of(uint32_t bits) { return bits ? 32 - __builtin_clz(bits) : 0; }

static inline int distance(uint32_t shape, uint32_t bits) {
    if (shape == 0) return 32;
    int d = 28 + (int)(shape & 3u) - height_of(bits);
    return d < 0 ? 0 : d; /* Nat.sub saturates */
}

static inline uint32_t collapse_col(uint32_t bits, uint32_t keep) { return (bits & keep) | ((bits >> 1) & ~keep); }

/* G.play_shape on a live board. */
static int play(const Board *in, int piece, int rot, int column, Board *out, int *lines) {
    const Shape *s = &SHAPES[piece][rot];
    if (column > 10 - s->width) return OUT_INVALID;
    uint32_t win[4];
    for (int k = 0; k < 4; k++) win[k] = column + k < 10 ? in->c[column + k] : 0;
    int shift = 32;
    for (int k = 0; k < 4; k++) {
        int d = distance(s->w[k], win[k]);
        if (d < shift) shift = d;
    }
    Board b = *in;
    for (int k = 0; k < 4; k++)
        if (column + k < 10) b.c[column + k] = win[k] | ((s->w[k] & 0xF0000000u) >> shift);
    uint32_t mask = b.c[0];
    for (int k = 1; k < 10; k++) mask &= b.c[k];
    int count = 0;
    for (int fuel = 4; fuel > 0 && mask != 0; fuel--) {
        uint32_t keep = (1u << __builtin_ctz(mask)) - 1u;
        mask = collapse_col(mask, keep);
        for (int k = 0; k < 10; k++) b.c[k] = collapse_col(b.c[k], keep);
        count++;
    }
    uint32_t any = 0;
    for (int k = 0; k < 10; k++) any |= b.c[k];
    if (any >> 20) return OUT_TOPOUT;
    *out = b;
    *lines = count;
    return OUT_PLAYED;
}

static int board_height(const Board *b) {
    uint32_t any = 0;
    for (int k = 0; k < 10; k++) any |= b->c[k];
    return height_of(any);
}

static int board_holes(const Board *b) {
    int h = 0;
    for (int k = 0; k < 10; k++) h += height_of(b->c[k]) - __builtin_popcount(b->c[k]);
    return h;
}

static int board_cmp(const Board *a, const Board *b) { return memcmp(a, b, sizeof(Board)); }

static uint64_t board_hash(const Board *b) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int k = 0; k < 10; k++) {
        h ^= b->c[k];
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    }
    return h;
}

/* ------------------------------------------------------------------ place (cross-check, copied from complete.c) */

static uint32_t xs_next(uint32_t *x) {
    uint32_t v = *x;
    v ^= v << 13;
    v ^= v >> 17;
    v ^= v << 5;
    *x = v;
    return v;
}

static void print_board(FILE *f, const Board *b) {
    for (int k = 0; k < 10; k++) fprintf(f, k ? " %u" : "%u", b->c[k]);
}

static int run_place(long n, uint32_t seed) {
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
        Board o;
        int lines = 0;
        int r = play(&b, piece, rot, col, &o, &lines);
        print_board(stdout, &b);
        printf(" %c %d %d :", PIECE_NAME[piece], rot, col);
        if (r == OUT_INVALID) printf(" I\n");
        else if (r == OUT_TOPOUT) printf(" T\n");
        else {
            printf(" P %d ", lines);
            print_board(stdout, &o);
            printf("\n");
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ configuration */

#define MAXD 4
#define MAXMOVES 34
#define MAXOBL (7 * MAXD) /* at most 28: obligation sets are bits of a uint32 */
#define NONE32 0xFFFFFFFFu

typedef struct { int rot, col; } Move;

static int NK, NSUB, FULLS, D = 1, HLIM = 8, KHOLES = 1000, MIRROR = 0, THREADS = 1;
static uint32_t KINDS = 127;
static int PIECE[7], NMOV[7];
static Move MOV[7][MAXMOVES];
static double SECONDS = 540, ENRICH = 0, WIDE = 120, T0, DEADLINE;
static int SPLIT_DEPTH = 1;

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void config(void) {
    NK = 0;
    for (int p = 0; p < 7; p++) {
        if (!(KINDS >> p & 1)) continue;
        int i = NK++;
        PIECE[i] = p;
        int m = 0;
        for (int r = 0; r < NROT[p]; r++)
            for (int c = 0; c <= 10 - SHAPES[p][r].width; c++) MOV[i][m++] = (Move){r, c};
        NMOV[i] = m;
    }
    NSUB = 1 << NK;
    FULLS = NSUB - 1;
}

static Board mirror_board(const Board *b) {
    Board m;
    for (int k = 0; k < 10; k++) m.c[k] = b->c[9 - k];
    return m;
}

static Board canon(const Board *b) {
    if (!MIRROR) return *b;
    Board m = mirror_board(b);
    return board_cmp(&m, b) < 0 ? m : *b;
}

/* ------------------------------------------------------------------ per-thread board table and successor cache */

typedef struct {
    Board *b;
    uint8_t *holes;
    uint32_t n, alloc;
    uint32_t *slot;
    uint64_t nslot;
    int64_t *soff; /* per id * 7: offset into pool, -1 unknown */
    uint8_t *slen;
    uint32_t *pool;
    uint64_t plen, palloc;
} Tab;

static void tab_init(Tab *t) {
    memset(t, 0, sizeof *t);
    t->alloc = 1u << 12;
    t->b = malloc(sizeof(Board) * t->alloc);
    t->holes = malloc(t->alloc);
    t->soff = malloc(sizeof(int64_t) * 7 * t->alloc);
    t->slen = malloc(7 * (size_t)t->alloc);
    t->nslot = 1u << 13;
    t->slot = calloc(t->nslot, sizeof(uint32_t));
    t->palloc = 1u << 16;
    t->pool = malloc(sizeof(uint32_t) * t->palloc);
    if (!t->b || !t->holes || !t->soff || !t->slen || !t->slot || !t->pool) { perror("tab"); exit(1); }
}

static void tab_free(Tab *t) {
    free(t->b);
    free(t->holes);
    free(t->soff);
    free(t->slen);
    free(t->slot);
    free(t->pool);
}

static uint32_t tab_id(Tab *t, const Board *b) {
    uint64_t i = board_hash(b) & (t->nslot - 1);
    for (;;) {
        uint32_t s = t->slot[i];
        if (!s) break;
        if (!board_cmp(&t->b[s - 1], b)) return s - 1;
        i = (i + 1) & (t->nslot - 1);
    }
    if (t->n == t->alloc) {
        t->alloc *= 2;
        t->b = realloc(t->b, sizeof(Board) * t->alloc);
        t->holes = realloc(t->holes, t->alloc);
        t->soff = realloc(t->soff, sizeof(int64_t) * 7 * t->alloc);
        t->slen = realloc(t->slen, 7 * (size_t)t->alloc);
        if (!t->b || !t->holes || !t->soff || !t->slen) { perror("tab grow"); exit(1); }
    }
    uint32_t k = t->n++;
    t->b[k] = *b;
    int h = board_holes(b);
    t->holes[k] = (uint8_t)(h > 255 ? 255 : h);
    for (int j = 0; j < 7; j++) t->soff[(uint64_t)k * 7 + j] = -1;
    t->slot[i] = k + 1;
    if ((uint64_t)t->n * 2 > t->nslot) {
        uint64_t nn = t->nslot * 2;
        uint32_t *ns = calloc(nn, sizeof(uint32_t));
        if (!ns) { perror("tab slots"); exit(1); }
        for (uint32_t q = 0; q < t->n; q++) {
            uint64_t j = board_hash(&t->b[q]) & (nn - 1);
            while (ns[j]) j = (j + 1) & (nn - 1);
            ns[j] = q + 1;
        }
        free(t->slot);
        t->slot = ns;
        t->nslot = nn;
    }
    return k;
}

/* Successors of board id under kind position j: every valid, non-losing
 * placement with height <= H, distinct, sorted by board content. */
static void tab_succ(Tab *t, uint32_t id, int j) {
    if (t->soff[(uint64_t)id * 7 + j] >= 0) return;
    Board src = t->b[id], out[MAXMOVES];
    int m = 0;
    for (int k = 0; k < NMOV[j]; k++) {
        Board nb;
        int lines;
        if (play(&src, PIECE[j], MOV[j][k].rot, MOV[j][k].col, &nb, &lines) != OUT_PLAYED) continue;
        if (board_height(&nb) > HLIM) continue;
        int dup = 0;
        for (int q = 0; q < m; q++)
            if (!board_cmp(&out[q], &nb)) { dup = 1; break; }
        if (!dup) out[m++] = nb;
    }
    for (int a = 1; a < m; a++)
        for (int b = a; b > 0 && board_cmp(&out[b - 1], &out[b]) > 0; b--) {
            Board x = out[b];
            out[b] = out[b - 1];
            out[b - 1] = x;
        }
    uint32_t ids[MAXMOVES];
    for (int q = 0; q < m; q++) ids[q] = tab_id(t, &out[q]);
    if (t->plen + m > t->palloc) {
        while (t->plen + m > t->palloc) t->palloc *= 2;
        t->pool = realloc(t->pool, sizeof(uint32_t) * t->palloc);
        if (!t->pool) { perror("tab pool"); exit(1); }
    }
    memcpy(t->pool + t->plen, ids, sizeof(uint32_t) * m);
    t->soff[(uint64_t)id * 7 + j] = (int64_t)t->plen;
    t->slen[(uint64_t)id * 7 + j] = (uint8_t)m;
    t->plen += m;
}

/* ------------------------------------------------------------------ end-set collection (as in complete.c) */

typedef struct {
    Board *b; /* sets stored as MAXD boards each */
    uint8_t *n;
    uint8_t *w; /* smallest strategy width seen with this end set */
    uint64_t *slots;
    uint64_t nslots, count, alloc;
} EndSets;

static void es_init(EndSets *s) {
    memset(s, 0, sizeof *s);
    s->alloc = 256;
    s->b = malloc(sizeof(Board) * MAXD * s->alloc);
    s->n = malloc(s->alloc);
    s->w = malloc(s->alloc);
    s->nslots = 1024;
    s->slots = calloc(s->nslots, sizeof(uint64_t));
}

static void es_free(EndSets *s) {
    free(s->b);
    free(s->n);
    free(s->w);
    free(s->slots);
}

static uint64_t set_hash(const Board *b, int n) {
    uint64_t h = (uint64_t)n * 0x9E3779B97F4A7C15ull;
    for (int k = 0; k < n; k++) h = (h ^ board_hash(&b[k])) * 0xff51afd7ed558ccdull;
    return h ^ (h >> 29);
}

static int64_t es_find(const EndSets *s, const Board *b, int n) {
    uint64_t i = set_hash(b, n) & (s->nslots - 1);
    for (;;) {
        uint64_t v = s->slots[i];
        if (!v) return -1;
        uint64_t k = v - 1;
        if (s->n[k] == n && !memcmp(&s->b[k * MAXD], b, sizeof(Board) * n)) return (int64_t)k;
        i = (i + 1) & (s->nslots - 1);
    }
}

static void es_add(EndSets *s, const Board *b, int n, int w) {
    int64_t f = es_find(s, b, n);
    if (f >= 0) {
        if (w < s->w[f]) s->w[f] = (uint8_t)w;
        return;
    }
    if (s->count == s->alloc) {
        s->alloc *= 2;
        s->b = realloc(s->b, sizeof(Board) * MAXD * s->alloc);
        s->n = realloc(s->n, s->alloc);
        s->w = realloc(s->w, s->alloc);
        if (!s->b || !s->n || !s->w) { perror("endsets"); exit(1); }
    }
    uint64_t k = s->count++;
    memcpy(&s->b[k * MAXD], b, sizeof(Board) * n);
    s->n[k] = (uint8_t)n;
    s->w[k] = (uint8_t)w;
    if (s->count * 2 > s->nslots) {
        uint64_t nn = s->nslots * 2;
        uint64_t *ns = calloc(nn, sizeof(uint64_t));
        if (!ns) { perror("endsets slots"); exit(1); }
        for (uint64_t t = 0; t < s->count; t++) {
            uint64_t j = set_hash(&s->b[t * MAXD], s->n[t]) & (nn - 1);
            while (ns[j]) j = (j + 1) & (nn - 1);
            ns[j] = t + 1;
        }
        free(s->slots);
        s->slots = ns;
        s->nslots = nn;
    } else {
        uint64_t i = set_hash(b, n) & (s->nslots - 1);
        while (s->slots[i]) i = (i + 1) & (s->nslots - 1);
        s->slots[i] = k + 1;
    }
}

static void sort_boards(Board *b, int n) {
    for (int a = 1; a < n; a++)
        for (int c = a; c > 0 && board_cmp(&b[c - 1], &b[c]) > 0; c--) {
            Board x = b[c];
            b[c] = b[c - 1];
            b[c - 1] = x;
        }
}

/* Marks the inclusion-minimal sets (no proper nonempty subset is a set of s). */
static uint64_t es_minimal(const EndSets *s, uint8_t *minimal) {
    uint64_t cnt = 0;
    for (uint64_t k = 0; k < s->count; k++) {
        int n = s->n[k], ok = 1;
        const Board *b = &s->b[k * MAXD];
        for (uint32_t m = 1; m + 1 < (1u << n) && ok; m++) {
            Board sub[MAXD];
            int q = 0;
            for (int i = 0; i < n; i++)
                if (m >> i & 1) sub[q++] = b[i];
            if (es_find(s, sub, q) >= 0) ok = 0;
        }
        minimal[k] = (uint8_t)ok;
        cnt += ok;
    }
    return cnt;
}

/* ------------------------------------------------------------------ strategy enumeration */

typedef struct Ctx Ctx;
typedef int (*LeafFn)(Ctx *c, void *arg); /* returns 1 to stop */

#define MAXLOC (MAXOBL * MAXMOVES)

struct Ctx {
    Tab t;
    int D;
    uint8_t cnt[128];
    uint32_t ids[128][MAXD];
    int64_t rc[128];
    uint32_t *hbuf[130];
    uint64_t hlen[130], hcap[130];
    /* Obligations of one subset over a local universe: element x (board
     * lid[x]) lies in the obligations of bit mask lmask[x]; ol[o] lists the
     * elements of obligation o in content order. */
    int nobl, nloc;
    uint32_t all;
    uint16_t ol[MAXOBL][MAXMOVES];
    uint8_t on[MAXOBL];
    uint32_t lid[MAXLOC], lmask[MAXLOC];
    uint8_t lex[MAXLOC];
    uint32_t *lstamp, stamp;
    uint16_t *lpos;
    uint32_t lalloc;
    uint16_t chosen[MAXD];
    uint64_t hcount, hlimit;
    int hstore, hdepth;
    int part, nparts;
    uint64_t ticket;
    int stop, cut, tid;
    uint64_t nodes, leaves;
    int maxdepth; /* most subsets filled at once (of NSUB - 1 beyond the root) */
    LeafFn leaf;
    void *arg;
    atomic_int *halt; /* set by another thread that found a strategy (existence runs) */
    /* Targeted runs: end boards must pass endok(board) (cached per id for one run). */
    int (*endok)(const Board *b);
    uint32_t *okst, okstamp, okalloc;
    uint8_t *okv;
};

static Ctx *ctx_new(void) {
    Ctx *c = calloc(1, sizeof(Ctx));
    if (!c) { perror("ctx"); exit(1); }
    tab_init(&c->t);
    c->nparts = 1;
    return c;
}

static void ctx_free(Ctx *c) {
    tab_free(&c->t);
    for (int d = 0; d < 130; d++) free(c->hbuf[d]);
    free(c->lstamp);
    free(c->lpos);
    free(c->okst);
    free(c->okv);
    free(c);
}

/* Obligations of subset U from its filled predecessors; -1 if one is empty. */
static int build_obl(Ctx *c, int U) {
    for (int j = 0; j < NK; j++) {
        if (!(U >> j & 1)) continue;
        int P = U & ~(1 << j);
        for (int k = 0; k < c->cnt[P]; k++) tab_succ(&c->t, c->ids[P][k], j);
    }
    if (c->lalloc < c->t.n) {
        uint32_t n = c->lalloc ? c->lalloc : 1024;
        while (n < c->t.n) n *= 2;
        c->lstamp = realloc(c->lstamp, sizeof(uint32_t) * n);
        c->lpos = realloc(c->lpos, sizeof(uint16_t) * n);
        if (!c->lstamp || !c->lpos) { perror("local"); exit(1); }
        memset(c->lstamp + c->lalloc, 0, sizeof(uint32_t) * (n - c->lalloc));
        c->lalloc = n;
    }
    if (c->endok && c->okalloc < c->t.n) {
        uint32_t n2 = c->okalloc ? c->okalloc : 1024;
        while (n2 < c->t.n) n2 *= 2;
        c->okst = realloc(c->okst, sizeof(uint32_t) * n2);
        c->okv = realloc(c->okv, n2);
        if (!c->okst || !c->okv) { perror("endok"); exit(1); }
        memset(c->okst + c->okalloc, 0, sizeof(uint32_t) * (n2 - c->okalloc));
        c->okalloc = n2;
    }
    if (++c->stamp == 0) {
        memset(c->lstamp, 0, sizeof(uint32_t) * c->lalloc);
        c->stamp = 1;
    }
    int n = 0, nl = 0;
    for (int j = 0; j < NK; j++) {
        if (!(U >> j & 1)) continue;
        int P = U & ~(1 << j);
        for (int k = 0; k < c->cnt[P]; k++) {
            uint64_t key = (uint64_t)c->ids[P][k] * 7 + j;
            const uint32_t *e = c->t.pool + c->t.soff[key];
            int m = c->t.slen[key], q = 0;
            for (int i = 0; i < m; i++) {
                uint32_t x = e[i];
                if (U == FULLS && c->t.holes[x] > KHOLES) continue;
                if (U == FULLS && c->endok) {
                    if (c->okst[x] != c->okstamp) {
                        c->okst[x] = c->okstamp;
                        c->okv[x] = (uint8_t)c->endok(&c->t.b[x]);
                    }
                    if (!c->okv[x]) continue;
                }
                if (c->lstamp[x] != c->stamp) {
                    c->lstamp[x] = c->stamp;
                    c->lpos[x] = (uint16_t)nl;
                    c->lid[nl] = x;
                    c->lmask[nl] = 0;
                    c->lex[nl] = 0;
                    nl++;
                }
                uint16_t l = c->lpos[x];
                c->lmask[l] |= 1u << n;
                c->ol[n][q++] = l;
            }
            if (q == 0) return -1;
            c->on[n++] = (uint8_t)q;
        }
    }
    c->nobl = n;
    c->nloc = nl;
    c->all = n == 32 ? 0xFFFFFFFFu : (1u << n) - 1u;
    return n;
}

static void hs_emit(Ctx *c, int k) {
    /* minimality: each chosen board is the only chosen board of some obligation */
    for (int a = 0; a < k; a++) {
        uint32_t others = 0;
        for (int b = 0; b < k; b++)
            if (b != a) others |= c->lmask[c->chosen[b]];
        if (!(c->lmask[c->chosen[a]] & ~others)) return;
    }
    c->hcount++;
    if (!c->hstore) return;
    int d = c->hdepth;
    if (c->hlen[d] + MAXD + 1 > c->hcap[d]) {
        uint64_t n = c->hcap[d] ? c->hcap[d] * 2 : 1024;
        while (c->hlen[d] + MAXD + 1 > n) n *= 2;
        c->hbuf[d] = realloc(c->hbuf[d], sizeof(uint32_t) * n);
        if (!c->hbuf[d]) { perror("hbuf"); exit(1); }
        c->hcap[d] = n;
    }
    uint32_t s[MAXD];
    for (int a = 0; a < k; a++) s[a] = c->lid[c->chosen[a]];
    for (int a = 1; a < k; a++) /* content order */
        for (int b = a; b > 0 && board_cmp(&c->t.b[s[b - 1]], &c->t.b[s[b]]) > 0; b--) {
            uint32_t x = s[b];
            s[b] = s[b - 1];
            s[b - 1] = x;
        }
    uint32_t *dst = c->hbuf[d] + c->hlen[d];
    dst[0] = (uint32_t)k;
    for (int a = 0; a < MAXD; a++) dst[1 + a] = a < k ? s[a] : NONE32;
    c->hlen[d] += MAXD + 1;
}

/* Every hitting set is reached once: branching on an unhit obligation o, the
 * branch of its i-th element excludes elements 0..i-1 of o from the rest. */
static void hs_rec(Ctx *c, int k, uint32_t covered) {
    if (c->hcount >= c->hlimit) return;
    if (covered == c->all) { hs_emit(c, k); return; }
    if (k == c->D) return;
    uint32_t unhit = c->all & ~covered;
    int best = -1, bestc = 1 << 30;
    if (k == c->D - 1) best = __builtin_ctz(unhit); /* the last element must cover everything: any o will do */
    else
        for (uint32_t u = unhit; u; u &= u - 1) {
            int o = __builtin_ctz(u), avail = 0;
            for (int i = 0; i < c->on[o]; i++) avail += !c->lex[c->ol[o][i]];
            if (avail == 0) return;
            if (avail < bestc) { bestc = avail; best = o; }
        }
    uint16_t done[MAXMOVES];
    int nd = 0;
    for (int i = 0; i < c->on[best] && c->hcount < c->hlimit; i++) {
        uint16_t x = c->ol[best][i];
        if (c->lex[x]) continue;
        if (k == c->D - 1 && (covered | c->lmask[x]) != c->all) continue;
        c->chosen[k] = x;
        hs_rec(c, k + 1, covered | c->lmask[x]);
        c->lex[x] = 1;
        done[nd++] = x;
    }
    while (nd) c->lex[done[--nd]] = 0;
}

/* Minimal hitting sets of size <= D of the current obligations, counted up
 * to `limit`; stored in hbuf[depth] when `store`. */
static uint64_t hs_run(Ctx *c, uint64_t limit, int store, int depth) {
    c->hcount = 0;
    c->hlimit = limit;
    c->hstore = store;
    c->hdepth = depth;
    if (store) c->hlen[depth] = 0;
    hs_rec(c, 0, 0);
    return c->hcount;
}

static int all_preds(const Ctx *c, int V) {
    for (int j = 0; j < NK; j++)
        if ((V >> j & 1) && !c->cnt[V & ~(1 << j)]) return 0;
    return 1;
}

#define RC_LIMIT 32 /* counts only order the ready subsets (capped: cheaper); any order is complete */

/* Conflict sets for conflict-directed backjumping: a set of subsets (bit U
 * for subset U) whose current board sets alone already rule out every
 * completion. ALL means "no jump" (a strategy was found below, a branch was
 * left to another thread, or the run stopped). */
typedef struct { uint64_t w[2]; } CSet;

static const CSet CS_ALL = {{~0ull, ~0ull}};
static inline void cs_add(CSet *s, int U) { s->w[U >> 6] |= 1ull << (U & 63); }
static inline void cs_del(CSet *s, int U) { s->w[U >> 6] &= ~(1ull << (U & 63)); }
static inline int cs_has(const CSet *s, int U) { return (int)(s->w[U >> 6] >> (U & 63) & 1); }
static inline int cs_all(const CSet *s) { return s->w[0] == ~0ull && s->w[1] == ~0ull; }
static inline void cs_or(CSet *a, const CSet *b) { a->w[0] |= b->w[0], a->w[1] |= b->w[1]; }

/* The filled predecessors of V: they alone determine V's obligations. */
static CSet filled_preds(const Ctx *c, int V) {
    CSet s = {{0, 0}};
    for (int j = 0; j < NK; j++) {
        if (!(V >> j & 1)) continue;
        int P = V & ~(1 << j);
        if (P && c->cnt[P]) cs_add(&s, P);
    }
    return s;
}

/* After filling U: every superset must stay hittable. On failure *why gets
 * the filled predecessors of the superset that cannot be hit. */
static int propagate(Ctx *c, int U, CSet *why) {
    for (int q = 0; q < NK; q++) {
        if (U >> q & 1) continue;
        int V = U | (1 << q);
        int ok;
        if (build_obl(c, V) < 0) ok = 0;
        else if (all_preds(c, V)) {
            c->rc[V] = (int64_t)hs_run(c, RC_LIMIT, 0, 0);
            ok = c->rc[V] > 0;
        } else ok = hs_run(c, 1, 0, 0) > 0;
        if (!ok) { *why = filled_preds(c, V); return 0; }
    }
    return 1;
}

static void unfill(Ctx *c, int U) {
    c->cnt[U] = 0;
    for (int q = 0; q < NK; q++)
        if (!(U >> q & 1)) c->rc[U | (1 << q)] = -1;
}

static volatile int progress_on = 1;
static double last_progress = 0;

/* Fills the remaining subsets. Returns a conflict set (see CSet). Backjumping
 * is complete: when the conflict of a branch does not contain the subset
 * just filled, no other choice for that subset can help, since the conflict's
 * subsets keep their boards; the node then returns that conflict at once. */
static CSet rec(Ctx *c, int depth) {
    if (c->stop) return CS_ALL;
    if ((++c->nodes & 1023) == 0) {
        double t = now_s();
        if (t > DEADLINE) { c->stop = c->cut = 1; return CS_ALL; }
        if (c->halt && atomic_load(c->halt)) { c->stop = 1; return CS_ALL; }
        if (c->tid == 0 && progress_on && t - last_progress > 30) {
            last_progress = t;
            fprintf(stderr, "progress enum nodes=%llu leaves=%llu boards=%u max_filled=%d/%d secs=%.0f\n",
                    (unsigned long long)c->nodes, (unsigned long long)c->leaves, c->t.n, c->maxdepth, NSUB - 1, t - T0);
            fflush(stderr);
        }
    }
    if (depth > c->maxdepth) c->maxdepth = depth;
    if (c->cnt[FULLS]) {
        c->leaves++;
        if (c->leaf(c, c->arg)) c->stop = 1;
        return CS_ALL;
    }
    int best = -1;
    int64_t bc = INT64_MAX;
    for (int U = 1; U < NSUB; U++)
        if (!c->cnt[U] && c->rc[U] >= 0 && c->rc[U] < bc) { bc = c->rc[U]; best = U; }
    if (best < 0) { fprintf(stderr, "internal: no ready subset\n"); exit(4); }
    CSet conf = filled_preds(c, best); /* they fix the choices for best */
    if (build_obl(c, best) < 0) return conf;
    hs_run(c, UINT64_MAX, 1, depth);
    uint64_t n = c->hlen[depth] / (MAXD + 1);
    /* With threads, nodes at or above the split depth never jump, so every
     * thread walks the same branches there and draws the same tickets. */
    int all = c->nparts > 1 && depth <= SPLIT_DEPTH;
    /* Smaller sets first (fewer obligations later); stable, so the order is
     * still a function of board content and every thread sees the same tree. */
    for (int pass = 1; pass <= c->D; pass++)
        for (uint64_t i = 0; i < n; i++) {
            if (c->stop) return CS_ALL;
            if ((int)c->hbuf[depth][i * (MAXD + 1)] != pass) continue;
            if (depth == SPLIT_DEPTH && c->nparts > 1 && c->ticket++ % (uint64_t)c->nparts != (uint64_t)c->part) {
                all = 1; /* left to another thread: this node may not claim a conflict */
                continue;
            }
            const uint32_t *h = c->hbuf[depth] + i * (MAXD + 1);
            int k = (int)h[0];
            for (int a = 0; a < k; a++) c->ids[best][a] = h[1 + a];
            c->cnt[best] = (uint8_t)k;
            CSet why;
            if (!propagate(c, best, &why)) {
                unfill(c, best);
                cs_or(&conf, &why);
                continue;
            }
            CSet sub = rec(c, depth + 1);
            unfill(c, best);
            if (cs_all(&sub)) { all = 1; continue; }
            if (!all && !cs_has(&sub, best)) return sub; /* backjump */
            cs_or(&conf, &sub);
        }
    if (all) return CS_ALL;
    cs_del(&conf, best);
    return conf;
}

/* Every minimal width-D strategy from root; leaf() sees each one. */
static void enumerate(Ctx *c, const Board *root, int Dv, LeafFn leaf, void *arg) {
    c->D = Dv;
    c->leaf = leaf;
    c->arg = arg;
    c->stop = c->cut = 0;
    c->nodes = c->leaves = 0;
    c->maxdepth = 0;
    c->ticket = 0;
    memset(c->cnt, 0, sizeof c->cnt);
    for (int U = 0; U < 128; U++) c->rc[U] = -1;
    c->cnt[0] = 1;
    c->ids[0][0] = tab_id(&c->t, root);
    CSet why;
    if (!propagate(c, 0, &why)) return;
    rec(c, 0);
}

static int strategy_width(const Ctx *c) {
    int w = 0;
    for (int U = 0; U < NSUB; U++)
        if (c->cnt[U] > w) w = c->cnt[U];
    return w;
}

static int end_set(const Ctx *c, Board *out) {
    int n = c->cnt[FULLS];
    for (int k = 0; k < n; k++) out[k] = canon(&c->t.b[c->ids[FULLS][k]]);
    sort_boards(out, n);
    int m = 0; /* mirror canonicalisation may merge boards */
    for (int k = 0; k < n; k++)
        if (!m || board_cmp(&out[m - 1], &out[k])) out[m++] = out[k];
    return m;
}

static int leaf_collect(Ctx *c, void *arg) {
    Board e[MAXD];
    int n = end_set(c, e);
    es_add((EndSets *)arg, e, n, strategy_width(c));
    return 0;
}

/* The first strategy found by an existence run (root mode keeps it to write it). */
static pthread_mutex_t strat_mu = PTHREAD_MUTEX_INITIALIZER;
static int strat_have = 0;
static uint8_t strat_cnt[128];
static Board strat_b[128][MAXD];

static int leaf_first(Ctx *c, void *arg) {
    (void)arg;
    pthread_mutex_lock(&strat_mu);
    if (!strat_have) {
        strat_have = 1;
        for (int U = 0; U < NSUB; U++) {
            strat_cnt[U] = c->cnt[U];
            for (int k = 0; k < c->cnt[U]; k++) strat_b[U][k] = c->t.b[c->ids[U][k]];
        }
    }
    pthread_mutex_unlock(&strat_mu);
    if (c->halt) atomic_store(c->halt, 1);
    return 1;
}

/* Writes the kept strategy as FamilyTable rows (R, E per board, kind and
 * subset, L per end board); returns the number of E rows or -1. */
static long write_strategy(FILE *f, const Board *root) {
    long rows = 0;
    for (int S = 0; S < FULLS; S++) rows += (long)strat_cnt[S] * (NK - __builtin_popcount((unsigned)S));
    fprintf(f, "R ");
    print_board(f, root);
    fprintf(f, " won lines=%ld leaves=%d nodes=0 plays=0\n", rows, strat_cnt[FULLS]);
    for (int S = 0; S < FULLS; S++) {
        uint32_t played = 0;
        for (int j = 0; j < NK; j++)
            if (S >> j & 1) played |= 1u << PIECE[j];
        uint32_t mask = KINDS & ~played;
        for (int k = 0; k < strat_cnt[S]; k++)
            for (int j = 0; j < NK; j++) {
                if (S >> j & 1) continue;
                int T = S | (1 << j), done = 0;
                for (int m = 0; m < NMOV[j] && !done; m++) {
                    Board nb;
                    int lines;
                    if (play(&strat_b[S][k], PIECE[j], MOV[j][m].rot, MOV[j][m].col, &nb, &lines) != OUT_PLAYED) continue;
                    for (int q = 0; q < strat_cnt[T] && !done; q++)
                        if (!board_cmp(&strat_b[T][q], &nb)) {
                            fprintf(f, "E ");
                            print_board(f, &strat_b[S][k]);
                            fprintf(f, " %u %c %d %d ", mask, PIECE_NAME[PIECE[j]], MOV[j][m].rot, MOV[j][m].col);
                            print_board(f, &nb);
                            fprintf(f, " %u\n", mask & ~(1u << PIECE[j]));
                            done = 1;
                        }
                }
                if (!done) return -1;
            }
    }
    for (int k = 0; k < strat_cnt[FULLS]; k++) {
        fprintf(f, "L ");
        print_board(f, &strat_b[FULLS][k]);
        fprintf(f, "\n");
    }
    return rows;
}

/* ---- parallel enumeration of one root */

typedef struct {
    Board root;
    int D, exist;
    EndSets *parts;
    uint64_t *nodes, *leaves;
    int *cut, *maxd;
    atomic_int next;
    atomic_int found;
} Split;

static void *split_worker(void *arg) {
    Split *sp = arg;
    int id = atomic_fetch_add(&sp->next, 1);
    if (id >= THREADS) return NULL;
    Ctx *c = ctx_new();
    c->tid = id;
    c->part = id;
    c->nparts = THREADS;
    es_init(&sp->parts[id]);
    if (sp->exist) c->halt = &sp->found;
    enumerate(c, &sp->root, sp->D, sp->exist ? leaf_first : leaf_collect, &sp->parts[id]);
    if (sp->exist && c->leaves) atomic_store(&sp->found, 1);
    sp->nodes[id] = c->nodes;
    sp->leaves[id] = c->leaves;
    sp->cut[id] = c->cut;
    sp->maxd[id] = c->maxdepth;
    ctx_free(c);
    return NULL;
}

static void run_parallel(void *(*fn)(void *), void *arg) {
    pthread_t th[64];
    int n = THREADS < 64 ? THREADS : 64;
    if (n == 1) { fn(arg); return; }
    for (int t = 0; t < n; t++) pthread_create(&th[t], NULL, fn, arg);
    for (int t = 0; t < n; t++) pthread_join(th[t], NULL);
}

static int last_maxdepth = 0;

/* Returns -1 when cut. dst gets every distinct end set (exist: none). */
static int collect_root(const Board *root, int Dv, int exist, EndSets *dst, uint64_t *nodes, uint64_t *leaves) {
    Split sp;
    sp.root = *root;
    sp.D = Dv;
    sp.exist = exist;
    sp.parts = calloc(THREADS, sizeof(EndSets));
    sp.nodes = calloc(THREADS, sizeof(uint64_t));
    sp.leaves = calloc(THREADS, sizeof(uint64_t));
    sp.cut = calloc(THREADS, sizeof(int));
    sp.maxd = calloc(THREADS, sizeof(int));
    atomic_init(&sp.next, 0);
    atomic_init(&sp.found, 0);
    run_parallel(split_worker, &sp);
    es_init(dst);
    *nodes = *leaves = 0;
    int cut = 0;
    for (int t = 0; t < THREADS; t++) {
        for (uint64_t k = 0; k < sp.parts[t].count; k++)
            es_add(dst, &sp.parts[t].b[k * MAXD], sp.parts[t].n[k], sp.parts[t].w[k]);
        *nodes += sp.nodes[t];
        *leaves += sp.leaves[t];
        cut |= sp.cut[t];
        if (sp.maxd[t] > last_maxdepth) last_maxdepth = sp.maxd[t];
        es_free(&sp.parts[t]);
    }
    int found = atomic_load(&sp.found);
    free(sp.parts);
    free(sp.nodes);
    free(sp.leaves);
    free(sp.cut);
    free(sp.maxd);
    if (exist && found) return 1; /* a strategy exists, whatever other threads did */
    return cut ? -1 : 0;
}

/* ------------------------------------------------------------------ root mode */

static int LADDER = 1;

static int run_root(const Board *root, int count) {
    printf("ROOT kinds=%u D=%d H=%d K=%d mirror=%d threads=%d root=", KINDS, D, HLIM, KHOLES, MIRROR, THREADS);
    print_board(stdout, root);
    printf("\n");
    fflush(stdout);
    int smallest = -1, unknown = 0;
    for (int d = LADDER ? 1 : D; d <= D; d++) {
        double t0 = now_s();
        T0 = t0;
        DEADLINE = t0 + SECONDS;
        EndSets es;
        uint64_t nodes, leaves;
        last_maxdepth = 0;
        int r = collect_root(root, d, 1, &es, &nodes, &leaves);
        es_free(&es);
        const char *st = r == 1 ? "EXISTS" : r == 0 ? "NONE (exhausted)" : "CUT (time; proves nothing)";
        printf("WIDTH D'=%d status=%s nodes=%llu max_filled=%d/%d secs=%.1f\n", d, st, (unsigned long long)nodes,
               last_maxdepth, NSUB - 1, now_s() - t0);
        fflush(stdout);
        if (r == 1) {
            smallest = d;
            if (getenv("LATTICE_STRATEGY") && strat_have) {
                FILE *f = fopen(getenv("LATTICE_STRATEGY"), "w");
                long rows = f ? write_strategy(f, root) : -1;
                if (f) fclose(f);
                printf("STRATEGY written to %s (%ld E rows%s)\n", getenv("LATTICE_STRATEGY"), rows, rows < 0 ? ": replay FAILED" : "");
            }
            break;
        }
        if (r < 0) unknown = 1;
    }
    if (!LADDER)
        printf("SMALLEST_WIDTH not decided (-n: only width %d checked)\n", D);
    else if (smallest > 0)
        printf("SMALLEST_WIDTH %d%s\n", smallest, unknown ? " (a smaller width was cut: unknown below)" : "");
    else
        printf("SMALLEST_WIDTH none <= %d%s\n", D, unknown ? " (some width cut: UNKNOWN)" : " (exhausted)");
    fflush(stdout);
    if (!count || smallest < 0) return 0;
    double t0 = now_s();
    T0 = t0;
    DEADLINE = t0 + SECONDS;
    EndSets es;
    uint64_t nodes, leaves;
    int r = collect_root(root, D, 0, &es, &nodes, &leaves);
    uint8_t *minimal = malloc(es.count ? es.count : 1);
    uint64_t nmin = es_minimal(&es, minimal);
    int minw = 99, minsize = 99;
    uint64_t bysize[MAXD + 1] = {0};
    for (uint64_t k = 0; k < es.count; k++) {
        if (es.w[k] < minw) minw = es.w[k];
        if (minimal[k]) {
            bysize[es.n[k]]++;
            if (es.n[k] < minsize) minsize = es.n[k];
        }
    }
    printf("COUNT status=%s strategies=%llu nodes=%llu end_sets=%llu minimal_end_sets=%llu by_size(1..%d)=",
           r < 0 ? "CUT (time; counts are lower bounds)" : "EXHAUSTED", (unsigned long long)leaves,
           (unsigned long long)nodes, (unsigned long long)es.count, (unsigned long long)nmin, D);
    for (int s = 1; s <= D; s++) printf(s > 1 ? ",%llu" : "%llu", (unsigned long long)bysize[s]);
    printf(" smallest_width=%d smallest_end_set=%d secs=%.1f\n", minw, minsize, now_s() - t0);
    if (getenv("LATTICE_DUMP")) {
        FILE *f = fopen(getenv("LATTICE_DUMP"), "w");
        for (uint64_t k = 0; f && k < es.count; k++) {
            fprintf(f, "%d %d", es.n[k], minimal[k]);
            for (int u = 0; u < es.n[k]; u++) {
                fprintf(f, " |");
                for (int q = 0; q < 10; q++) fprintf(f, " %u", es.b[k * MAXD + u].c[q]);
            }
            fprintf(f, "\n");
        }
        if (f) fclose(f);
    }
    free(minimal);
    es_free(&es);
    return 0;
}

/* ------------------------------------------------------------------ board memo (as in complete.c) */

typedef struct {
    Board *boards;
    uint32_t *slots;
    uint64_t nslots;
    uint32_t count, cap_alloc;
} Memo;

static Memo MEMO;
static uint32_t CAP = 20000000;

static void memo_init(Memo *m) {
    m->cap_alloc = 1u << 16;
    m->boards = malloc(sizeof(Board) * m->cap_alloc);
    m->nslots = 1u << 17;
    m->slots = calloc(m->nslots, sizeof(uint32_t));
    m->count = 0;
    if (!m->boards || !m->slots) { perror("memo"); exit(1); }
}

static int64_t memo_find(const Memo *m, const Board *b) {
    uint64_t i = board_hash(b) & (m->nslots - 1);
    for (;;) {
        uint32_t s = m->slots[i];
        if (!s) return -1;
        if (!board_cmp(&m->boards[s - 1], b)) return s - 1;
        i = (i + 1) & (m->nslots - 1);
    }
}

static void memo_grow(Memo *m) {
    uint64_t n = m->nslots * 2;
    uint32_t *s = calloc(n, sizeof(uint32_t));
    if (!s) { perror("memo grow"); exit(1); }
    for (uint32_t k = 0; k < m->count; k++) {
        uint64_t i = board_hash(&m->boards[k]) & (n - 1);
        while (s[i]) i = (i + 1) & (n - 1);
        s[i] = k + 1;
    }
    free(m->slots);
    m->slots = s;
    m->nslots = n;
}

static int64_t memo_insert(Memo *m, const Board *b, uint32_t limit) {
    int64_t f = memo_find(m, b);
    if (f >= 0) return f;
    if (m->count >= limit) return -1;
    if (m->count == m->cap_alloc) {
        m->cap_alloc *= 2;
        m->boards = realloc(m->boards, sizeof(Board) * m->cap_alloc);
        if (!m->boards) { perror("memo boards"); exit(1); }
    }
    if ((uint64_t)(m->count + 1) * 2 > m->nslots) memo_grow(m);
    uint32_t k = m->count++;
    m->boards[k] = *b;
    uint64_t i = board_hash(b) & (m->nslots - 1);
    while (m->slots[i]) i = (i + 1) & (m->nslots - 1);
    m->slots[i] = k + 1;
    return k;
}

/* ------------------------------------------------------------------ closure search */

enum { WHITE = 0, GRAY = 1, GREEN = 2, BLACK = 3 };

static uint8_t *color;
static int32_t *chosen;   /* MAXD memo indices per board: the green end set (-1 padded) */
static int64_t *exp_off;  /* per board: offset of its minimal end sets in lists, -1 unexpanded */
static uint32_t *exp_n;   /* per board: number of minimal end sets */
static uint32_t color_alloc;
static int32_t *lists;    /* MAXD memo indices per end set */
static uint64_t lists_len, lists_alloc;
static int capped = 0;

static void color_fit(void) {
    if (MEMO.count <= color_alloc) return;
    uint32_t n = color_alloc ? color_alloc : 1024;
    while (n < MEMO.count) n *= 2;
    color = realloc(color, n);
    chosen = realloc(chosen, sizeof(int32_t) * (size_t)n * MAXD);
    exp_off = realloc(exp_off, sizeof(int64_t) * n);
    exp_n = realloc(exp_n, sizeof(uint32_t) * n);
    if (!color || !chosen || !exp_off || !exp_n) { perror("color"); exit(1); }
    memset(color + color_alloc, 0, n - color_alloc);
    for (uint32_t k = color_alloc; k < n; k++) exp_off[k] = -1, exp_n[k] = 0;
    color_alloc = n;
}

static int board_cells(const Board *b) {
    int n = 0;
    for (int k = 0; k < 10; k++) n += __builtin_popcount(b->c[k]);
    return n;
}

static uint64_t expanded_count = 0, strategies_total = 0;

/* Expand a board: store its minimal end sets as memo indices. Returns 0 when cut. */
static int expand(uint32_t idx) {
    if (exp_off[idx] >= 0) return 1;
    Board root = MEMO.boards[idx];
    EndSets es;
    uint64_t nodes, leaves;
    int r = collect_root(&root, D, 0, &es, &nodes, &leaves);
    if (r < 0) { es_free(&es); return 0; }
    strategies_total += leaves;
    expanded_count++;
    uint8_t *minimal = malloc(es.count ? es.count : 1);
    es_minimal(&es, minimal);
    uint32_t n = 0;
    for (uint64_t t = 0; t < es.count; t++) {
        if (!minimal[t]) continue;
        int32_t e[MAXD];
        int ok = 1;
        for (int u = 0; u < MAXD; u++) e[u] = -1;
        for (int u = 0; u < es.n[t]; u++) {
            int64_t f = memo_insert(&MEMO, &es.b[t * MAXD + u], CAP);
            if (f < 0) { capped = 1; ok = 0; break; }
            e[u] = (int32_t)f;
        }
        color_fit();
        if (!ok) continue;
        if (lists_len + MAXD > lists_alloc) {
            lists_alloc = lists_alloc ? lists_alloc * 2 : 1u << 16;
            lists = realloc(lists, sizeof(int32_t) * lists_alloc);
            if (!lists) { perror("lists"); exit(1); }
        }
        memcpy(lists + lists_len, e, sizeof e);
        lists_len += MAXD;
        n++;
    }
    exp_off[idx] = (int64_t)(lists_len - (uint64_t)n * MAXD);
    exp_n[idx] = n;
    free(minimal);
    es_free(&es);
    return 1;
}

typedef struct { uint32_t idx; uint64_t start; uint32_t n, si, ei; } Frame;
typedef struct { int32_t e[MAXD]; uint64_t key; } SetKey;

static int32_t *pool;

/* Child order (-O, as complete.c): 0 fewest cells, 1 lowest height, 2 fewest
 * holes, each then fewest cells; -r SEED breaks the remaining ties at random.
 * The order changes only which family is found first, never a black mark. */
static int ORDER = 0;
static uint32_t ORDER_SEED = 0;

static uint64_t order_metric(const Board *b) {
    uint64_t cells = (uint64_t)board_cells(b);
    switch (ORDER) {
    case 1: return (uint64_t)board_height(b) * 256 + cells;
    case 2: return (uint64_t)board_holes(b) * 256 + cells;
    default: return cells;
    }
}
static uint64_t pool_len, pool_alloc;

static int setkey_cmp(const void *a, const void *b) {
    const SetKey *x = a, *y = b;
    return x->key < y->key ? -1 : x->key > y->key;
}

/* Order a board's end sets for the depth-first search: sets whose boards are
 * all gray or green first, then sets with some, then by most cells; sets with a
 * black board are dropped. Returns -1 when the expansion was cut. */
static int64_t frame_sets(uint32_t idx) {
    if (!expand(idx)) return -1;
    uint32_t n0 = exp_n[idx];
    SetKey *keys = malloc(sizeof(SetKey) * (n0 ? n0 : 1));
    uint32_t n = 0;
    for (uint32_t t = 0; t < n0; t++) {
        const int32_t *e = lists + exp_off[idx] + (uint64_t)t * MAXD;
        SetKey k;
        int ok = 1, known = 0, size = 0;
        uint64_t worst = 0;
        for (int u = 0; u < MAXD; u++) {
            k.e[u] = e[u];
            if (e[u] < 0) continue;
            size++;
            if (color[e[u]] == BLACK) { ok = 0; break; }
            if (color[e[u]] == GRAY || color[e[u]] == GREEN) known++;
            uint64_t c = order_metric(&MEMO.boards[e[u]]);
            if (c > worst) worst = c;
        }
        if (!ok) continue;
        uint64_t low = (uint64_t)size;
        if (ORDER_SEED) {
            uint32_t x = (uint32_t)(board_hash(&MEMO.boards[e[0]]) ^ ORDER_SEED) | 1u;
            low = xs_next(&x) & 0xFFFFu;
        }
        k.key = ((uint64_t)(known == size ? 0 : known ? 1 : 2) << 56) | (worst << 16) | low;
        keys[n++] = k;
    }
    qsort(keys, n, sizeof(SetKey), setkey_cmp);
    if (pool_len + (uint64_t)n * MAXD > pool_alloc) {
        while (pool_len + (uint64_t)n * MAXD > pool_alloc) pool_alloc = pool_alloc ? pool_alloc * 2 : 1u << 20;
        pool = realloc(pool, sizeof(int32_t) * pool_alloc);
        if (!pool) { perror("pool"); exit(1); }
    }
    for (uint32_t t = 0; t < n; t++)
        for (int u = 0; u < MAXD; u++) pool[pool_len++] = keys[t].e[u];
    free(keys);
    return n;
}

/* One depth-first pass from the empty board: 1 empty green, 0 empty black, -1 cut. */
static int dfs_pass(uint32_t *maxdepth) {
    uint32_t fcap = 1024, depth = 0;
    Frame *st = malloc(sizeof(Frame) * fcap);
    pool_len = 0;
    color[0] = GRAY;
    int64_t n0 = frame_sets(0);
    if (n0 < 0) { free(st); color[0] = WHITE; return -1; }
    st[0] = (Frame){0, 0, (uint32_t)n0, 0, 0};
    depth = 1;
    int result = -2;
    double last = now_s();
    while (depth > 0) {
        Frame *f = &st[depth - 1];
        int done = -1;
        if (f->si == f->n) done = 0;
        else {
            int32_t *set = &pool[f->start + (uint64_t)f->si * MAXD];
            if (f->ei == (uint32_t)MAXD || set[f->ei] < 0) done = 1;
            else {
                int32_t u = set[f->ei];
                if (color[u] == BLACK) { f->si++; f->ei = 0; }
                else if (color[u] == GRAY || color[u] == GREEN) f->ei++;
                else {
                    if (now_s() > DEADLINE) { result = -1; break; }
                    if (now_s() - last > 30) {
                        last = now_s();
                        uint32_t bl = 0, gr = 0;
                        for (uint32_t k = 0; k < MEMO.count; k++) bl += color[k] == BLACK, gr += color[k] == GREEN;
                        fprintf(stderr, "progress expanded=%llu discovered=%u black=%u green=%u depth=%u secs=%.0f\n",
                                (unsigned long long)expanded_count, MEMO.count, bl, gr, depth, last - T0);
                        fflush(stderr);
                    }
                    if (depth == fcap) { fcap *= 2; st = realloc(st, sizeof(Frame) * fcap); f = &st[depth - 1]; }
                    color[u] = GRAY;
                    uint64_t start = pool_len;
                    int64_t n = frame_sets((uint32_t)u);
                    if (n < 0) { color[u] = WHITE; result = -1; break; }
                    st[depth] = (Frame){(uint32_t)u, start, (uint32_t)n, 0, 0};
                    depth++;
                    if (depth > *maxdepth) *maxdepth = depth;
                    continue;
                }
            }
        }
        if (done < 0) continue;
        uint32_t idx = f->idx;
        if (done) {
            color[idx] = GREEN;
            int32_t *set = &pool[f->start + (uint64_t)f->si * MAXD];
            for (int u = 0; u < MAXD; u++) chosen[(uint64_t)idx * MAXD + u] = set[u];
        } else color[idx] = BLACK;
        pool_len = f->start;
        depth--;
        if (depth == 0) { result = done; break; }
        Frame *p = &st[depth - 1];
        if (done) p->ei++;
        else { p->si++; p->ei = 0; }
    }
    if (result == -1)
        for (uint32_t k = 0; k < MEMO.count; k++)
            if (color[k] == GRAY) color[k] = WHITE;
    free(st);
    return result;
}

/* ---- family extraction from the stored end sets */

static uint8_t *alive;
static uint32_t alive_n;
static int32_t *wit; /* per board: MAXD memo indices of one alive end set, for alive unexpanded boards */

static int set_alive(const int32_t *e) {
    for (int u = 0; u < MAXD; u++)
        if (e[u] >= 0 && !alive[e[u]]) return 0;
    return 1;
}

/* The end sets known for board k: all minimal ones if expanded, else its witness. */
static uint32_t board_sets(uint32_t k, const int32_t **out) {
    if (exp_off[k] >= 0) { *out = lists + exp_off[k]; return exp_n[k]; }
    if (wit && wit[(uint64_t)k * MAXD] >= 0) { *out = wit + (uint64_t)k * MAXD; return 1; }
    return 0;
}

static int end_alive(const Board *b) {
    Board cb = canon(b);
    int64_t f = memo_find(&MEMO, &cb);
    return f >= 0 && (uint32_t)f < alive_n && alive[f];
}

typedef struct { int32_t e[MAXD]; int found; } Witness;

static int leaf_witness(Ctx *c, void *arg) {
    Witness *w = arg;
    Board e[MAXD];
    int n = end_set(c, e);
    for (int u = 0; u < MAXD; u++) w->e[u] = u < n ? (int32_t)memo_find(&MEMO, &e[u]) : -1;
    w->found = 1;
    return 1;
}

/* Greatest closed subset of every discovered non-black board, as complete.c
 * computes it: an unexpanded board stays if some strategy has all its end
 * boards alive (a targeted run, stopped at the first such strategy, whose
 * end set is kept as the board's witness). Returns 0 when the deadline
 * passes (the caller then uses the expanded boards only). */
static int closed_subset_wide(uint32_t *live_out) {
    uint32_t n = MEMO.count, live = 0;
    alive_n = n;
    wit = malloc(sizeof(int32_t) * (size_t)n * MAXD);
    for (uint64_t k = 0; k < (uint64_t)n * MAXD; k++) wit[k] = -1;
    for (uint32_t k = 0; k < n; k++) {
        alive[k] = color[k] != BLACK;
        live += alive[k];
    }
    Ctx *c = ctx_new();
    c->endok = end_alive;
    progress_on = 0;
    int ok = 1, rounds = 0;
    double last = now_s();
    for (;;) {
        uint32_t rem = 0;
        rounds++;
        for (uint32_t k = n; k-- > 0;) { /* reverse discovery order: deaths flow back quickly */
            if (!alive[k]) continue;
            int good = 0;
            if (exp_off[k] >= 0) {
                for (uint32_t t = 0; t < exp_n[k] && !good; t++) good = set_alive(lists + exp_off[k] + (uint64_t)t * MAXD);
            } else {
                int32_t *w = wit + (uint64_t)k * MAXD;
                if (w[0] >= 0 && set_alive(w)) good = 1;
                else {
                    if (now_s() > DEADLINE) { ok = 0; break; }
                    if (c->t.n > (1u << 22)) { ctx_free(c); c = ctx_new(); c->endok = end_alive; }
                    Witness ws;
                    ws.found = 0;
                    c->okstamp++;
                    enumerate(c, &MEMO.boards[k], D, leaf_witness, &ws);
                    if (ws.found) { memcpy(w, ws.e, sizeof ws.e); good = 1; }
                    else w[0] = -1;
                }
            }
            if (!good) { alive[k] = 0; rem++; }
            if (now_s() - last > 30) {
                last = now_s();
                fprintf(stderr, "progress wide-closure round=%d live=%u secs=%.0f\n", rounds, live - rem, last - T0);
                fflush(stderr);
            }
        }
        live -= rem;
        if (!ok || !rem) break;
    }
    progress_on = 1;
    ctx_free(c);
    printf("WIDE_CLOSURE status=%s rounds=%d live=%u discovered=%u\n", ok ? "done" : "TIME_CUT (falling back to expanded boards)",
           rounds, live, n);
    fflush(stdout);
    if (!ok) {
        free(wit);
        wit = NULL;
        return 0;
    }
    *live_out = live;
    return 1;
}

static uint32_t closed_subset(void) {
    uint32_t live = 0;
    for (uint32_t k = 0; k < MEMO.count; k++) {
        alive[k] = color[k] != BLACK && exp_off[k] >= 0;
        live += alive[k];
    }
    for (;;) {
        uint32_t rem = 0;
        for (uint32_t k = 0; k < MEMO.count; k++) {
            if (!alive[k]) continue;
            int ok = 0;
            for (uint32_t t = 0; t < exp_n[k] && !ok; t++) ok = set_alive(lists + exp_off[k] + (uint64_t)t * MAXD);
            if (!ok) { alive[k] = 0; rem++; }
        }
        live -= rem;
        if (!rem) break;
    }
    return live;
}

typedef struct { uint32_t idx; int32_t e[MAXD]; } Member;

/* Greedy from the empty board: per member the alive end set with the fewest
 * boards outside the family, then the smallest largest index. */
static Member *extract_greedy(int *count) {
    uint8_t *infam = calloc(MEMO.count, 1);
    uint32_t *queue = malloc(sizeof(uint32_t) * MEMO.count);
    Member *fam = malloc(sizeof(Member) * MEMO.count);
    int n = 0, qh = 0, qt = 0;
    queue[qt++] = 0;
    infam[0] = 1;
    while (qh < qt) {
        uint32_t idx = queue[qh++];
        int best = -1, bfresh = 1 << 30;
        int32_t bkey = 0;
        const int32_t *sets;
        uint32_t ns = board_sets(idx, &sets);
        for (uint32_t t = 0; t < ns; t++) {
            const int32_t *e = sets + (uint64_t)t * MAXD;
            if (!set_alive(e)) continue;
            int fresh = 0;
            int32_t key = 0;
            for (int u = 0; u < MAXD; u++) {
                if (e[u] < 0) continue;
                if (!infam[e[u]]) fresh++;
                if (e[u] > key) key = e[u];
            }
            if (fresh < bfresh || (fresh == bfresh && key < bkey)) { bfresh = fresh; bkey = key; best = (int)t; }
        }
        if (best < 0) { fprintf(stderr, "extract: member %u has no end set into the closed set\n", idx); exit(4); }
        const int32_t *e = sets + (uint64_t)best * MAXD;
        fam[n].idx = idx;
        memcpy(fam[n].e, e, sizeof fam[n].e);
        n++;
        for (int u = 0; u < MAXD; u++)
            if (e[u] >= 0 && !infam[e[u]]) { infam[e[u]] = 1; queue[qt++] = (uint32_t)e[u]; }
    }
    free(infam);
    free(queue);
    *count = n;
    return fam;
}

/* D = 1: a closed family from the empty board is the orbit of one successor
 * choice, a lasso. The smallest lasso inside the closed set: breadth first
 * distances d(v) from the empty board along single-board end sets, and for
 * every reached v the shortest cycle through v (breadth first from v); the
 * minimum of d(v) + cycle(v) is the smallest family of the class inside the
 * set. Above LASSO_LIMIT reached boards only the cycles of the first
 * LASSO_LIMIT boards in distance order are measured. */
#define LASSO_LIMIT 20000

static uint32_t single_next(uint32_t v, uint32_t t, int32_t *out) {
    const int32_t *sets;
    board_sets(v, &sets);
    const int32_t *e = sets + (uint64_t)t * MAXD;
    if (e[1] >= 0 || !alive[e[0]]) return 0;
    *out = e[0];
    return 1;
}

/* Breadth first from src along single-board end sets inside the closed set.
 * Returns the length of the shortest cycle back to target (parent[target]
 * then closes it), or -1; *reached counts the boards in queue. */
static int bfs_from(uint32_t src, int32_t *dist, int32_t *parent, uint32_t *queue, int32_t target, int *reached) {
    int qh = 0, qt = 0, cyc = -1;
    dist[src] = 0;
    queue[qt++] = src;
    while (qh < qt && cyc < 0) {
        uint32_t v = queue[qh++];
        const int32_t *sets;
        uint32_t ns = board_sets(v, &sets);
        for (uint32_t t = 0; t < ns; t++) {
            int32_t f;
            if (!single_next(v, t, &f)) continue;
            if (f == target) { parent[target] = (int32_t)v; cyc = dist[v] + 1; break; }
            if (dist[f] >= 0) continue;
            dist[f] = dist[v] + 1;
            parent[f] = (int32_t)v;
            queue[qt++] = (uint32_t)f;
        }
    }
    *reached = qt;
    return cyc;
}

static Member *extract_lasso(int *count) {
    uint32_t n = MEMO.count;
    int32_t *d0 = malloc(sizeof(int32_t) * n), *p0 = malloc(sizeof(int32_t) * n);
    int32_t *d1 = malloc(sizeof(int32_t) * n), *p1 = malloc(sizeof(int32_t) * n);
    uint32_t *q0 = malloc(sizeof(uint32_t) * n), *q1 = malloc(sizeof(uint32_t) * n);
    for (uint32_t k = 0; k < n; k++) d0[k] = -1, p0[k] = -1, d1[k] = -1, p1[k] = -1;
    int reached = 0, r1 = 0;
    if (alive[0]) bfs_from(0, d0, p0, q0, -1, &reached);
    int best = 1 << 30;
    int32_t bv = -1;
    for (int i = 0; i < reached && i < LASSO_LIMIT; i++) {
        uint32_t v = q0[i];
        if (d0[v] + 1 >= best) break; /* distance order: no better lasso further out */
        int cyc = bfs_from(v, d1, p1, q1, (int32_t)v, &r1);
        for (int k = 0; k < r1; k++) d1[q1[k]] = -1, p1[q1[k]] = -1;
        p1[v] = -1;
        if (cyc > 0 && d0[v] + cyc < best) { best = d0[v] + cyc; bv = (int32_t)v; }
    }
    Member *fam = NULL;
    *count = 0;
    if (bv >= 0) {
        /* Rebuild the cycle of bv, then walk path + cycle assigning successors. */
        int cyc = bfs_from((uint32_t)bv, d1, p1, q1, bv, &r1);
        int32_t *walk = malloc(sizeof(int32_t) * (size_t)(d0[bv] + cyc + 2));
        int len = 0;
        for (int32_t a = bv; a >= 0; a = p0[a]) walk[len++] = a; /* bv back to the empty board */
        for (int i = 0, j = len - 1; i < j; i++, j--) { int32_t x = walk[i]; walk[i] = walk[j]; walk[j] = x; }
        int32_t *cy = malloc(sizeof(int32_t) * (size_t)(cyc + 1));
        int cl = 0;
        for (int32_t a = p1[bv]; a != bv; a = p1[a]) cy[cl++] = a; /* predecessors of bv on its cycle */
        for (int i = cl - 1; i >= 0; i--) walk[len++] = cy[i];
        walk[len++] = bv;
        uint8_t *in = calloc(n, 1);
        fam = malloc(sizeof(Member) * (size_t)len);
        int m = 0;
        for (int i = 0; i + 1 < len; i++) {
            if (in[walk[i]]) break;
            in[walk[i]] = 1;
            fam[m].idx = (uint32_t)walk[i];
            for (int u = 0; u < MAXD; u++) fam[m].e[u] = -1;
            fam[m].e[0] = walk[i + 1];
            m++;
            if (in[walk[i + 1]]) break;
        }
        *count = m;
        free(in);
        free(cy);
        free(walk);
    }
    free(d0);
    free(p0);
    free(d1);
    free(p1);
    free(q0);
    free(q1);
    return fam;
}

/* ---- output */

typedef struct { Board want[MAXD]; int n; int found; uint8_t cnt[128]; uint32_t ids[128][MAXD]; } Find;

static int leaf_find(Ctx *c, void *arg) {
    Find *fd = arg;
    Board e[MAXD];
    int n = end_set(c, e);
    if (n != fd->n || memcmp(e, fd->want, sizeof(Board) * n)) return 0;
    fd->found = 1; /* the search unwinds after the leaf: keep the strategy */
    memcpy(fd->cnt, c->cnt, sizeof fd->cnt);
    memcpy(fd->ids, c->ids, sizeof fd->ids);
    return 1;
}

/* Re-find the member's strategy and write its R/E/L rows; returns E rows or -1. */
static long write_member(FILE *f, const Member *mb, int *width) {
    Ctx *c = ctx_new();
    static Find fd;
    fd.n = 0;
    fd.found = 0;
    for (int u = 0; u < MAXD; u++)
        if (mb->e[u] >= 0) fd.want[fd.n++] = MEMO.boards[mb->e[u]];
    sort_boards(fd.want, fd.n);
    double saved = DEADLINE;
    DEADLINE = now_s() + 1e9;
    progress_on = 0;
    enumerate(c, &MEMO.boards[mb->idx], D, leaf_find, &fd);
    progress_on = 1;
    DEADLINE = saved;
    if (!fd.found) { ctx_free(c); return -1; }
    memcpy(c->cnt, fd.cnt, sizeof c->cnt);
    memcpy(c->ids, fd.ids, sizeof c->ids);
    *width = strategy_width(c);
    long rows = 0;
    for (int S = 0; S < FULLS; S++) rows += (long)c->cnt[S] * (NK - __builtin_popcount((unsigned)S));
    fprintf(f, "R ");
    print_board(f, &MEMO.boards[mb->idx]);
    fprintf(f, " won lines=%ld leaves=%d nodes=0 plays=0\n", rows, c->cnt[FULLS]);
    for (int S = 0; S < FULLS; S++) {
        uint32_t played = 0;
        for (int j = 0; j < NK; j++)
            if (S >> j & 1) played |= 1u << PIECE[j];
        uint32_t mask = KINDS & ~played;
        for (int k = 0; k < c->cnt[S]; k++) {
            const Board *b = &c->t.b[c->ids[S][k]];
            for (int j = 0; j < NK; j++) {
                if (S >> j & 1) continue;
                int T = S | (1 << j), done = 0;
                for (int m = 0; m < NMOV[j] && !done; m++) {
                    Board nb;
                    int lines;
                    if (play(b, PIECE[j], MOV[j][m].rot, MOV[j][m].col, &nb, &lines) != OUT_PLAYED) continue;
                    for (int q = 0; q < c->cnt[T]; q++)
                        if (!board_cmp(&c->t.b[c->ids[T][q]], &nb)) {
                            fprintf(f, "E ");
                            print_board(f, b);
                            fprintf(f, " %u %c %d %d ", mask, PIECE_NAME[PIECE[j]], MOV[j][m].rot, MOV[j][m].col);
                            print_board(f, &nb);
                            fprintf(f, " %u\n", mask & ~(1u << PIECE[j]));
                            done = 1;
                            break;
                        }
                }
                if (!done) { ctx_free(c); return -1; }
            }
        }
    }
    for (int k = 0; k < c->cnt[FULLS]; k++) {
        fprintf(f, "L ");
        print_board(f, &c->t.b[c->ids[FULLS][k]]);
        fprintf(f, "\n");
    }
    ctx_free(c);
    return rows;
}

static int emit_family(const char *outdir) {
    double t2 = now_s();
    int ng = 0, nl = 0;
    Member *greedy = extract_greedy(&ng);
    Member *lasso = D == 1 ? extract_lasso(&nl) : NULL;
    Member *fam = greedy;
    int nf = ng;
    const char *how = "greedy";
    if (lasso && nl > 0 && nl < ng) { fam = lasso; nf = nl; how = "lasso"; }
    char path[4096];
    mkdir(outdir, 0755);
    snprintf(path, sizeof path, "%s/family.txt", outdir);
    FILE *ff = fopen(path, "w");
    snprintf(path, sizeof path, "%s/plans.txt", outdir);
    FILE *fp = fopen(path, "w");
    FILE *ft = NULL;
    if (!MIRROR) {
        snprintf(path, sizeof path, "%s/table.txt", outdir);
        ft = fopen(path, "w");
    }
    if (!ff || !fp || (!MIRROR && !ft)) { perror("output"); return 1; }
    if (ft) fprintf(ft, "# family-lattice kinds=%u D=%d H=%d K=%d members=%d\n", KINDS, D, HLIM, KHOLES, nf);
    long edges = 0;
    for (int m = 0; m < nf; m++) {
        fprintf(ff, "1 ");
        print_board(ff, &MEMO.boards[fam[m].idx]);
        fprintf(ff, "\n");
        int width = 0;
        if (ft) {
            long rows = write_member(ft, &fam[m], &width);
            if (rows < 0) { fprintf(stderr, "replay of member %d failed\n", m); return 4; }
            edges += rows;
        }
        print_board(fp, &MEMO.boards[fam[m].idx]);
        fprintf(fp, " | width %d | ends", width);
        for (int u = 0; u < MAXD; u++)
            if (fam[m].e[u] >= 0) fprintf(fp, " #%d", fam[m].e[u]);
        fprintf(fp, " | h=%d holes=%d\n", board_height(&MEMO.boards[fam[m].idx]), board_holes(&MEMO.boards[fam[m].idx]));
    }
    fclose(ff);
    fclose(fp);
    if (ft) fclose(ft);
    printf("FAMILY size=%d how=%s greedy=%d lasso=%d table_edges=%ld mirror=%d dir=%s secs=%.1f\n", nf, how, ng, nl, edges,
           MIRROR, outdir, now_s() - t2);
    fflush(stdout);
    return 0;
}

/* After a success: expand more boards, breadth first outward from the green
 * boards (the family found) along end sets without black boards, for ENRICH
 * seconds, so that detours of a few bags between family members become
 * visible to the extraction. Only changes the family size. */
static void enrich(void) {
    double t0 = now_s();
    DEADLINE = t0 + ENRICH;
    uint8_t *seen = calloc(MEMO.count, 1);
    uint32_t *queue = malloc(sizeof(uint32_t) * MEMO.count), qalloc = MEMO.count;
    uint32_t qh = 0, qt = 0, newly = 0;
    queue[qt++] = 0;
    seen[0] = 1;
    for (uint32_t k = 1; k < MEMO.count; k++)
        if (color[k] == GREEN) { queue[qt++] = k; seen[k] = 1; }
    while (qh < qt) {
        uint32_t v = queue[qh++];
        if (color[v] == BLACK) continue;
        if (exp_off[v] < 0) {
            if (now_s() > DEADLINE || !expand(v)) break;
            newly++;
        }
        for (uint32_t t = 0; t < exp_n[v]; t++) {
            const int32_t *e = lists + exp_off[v] + (uint64_t)t * MAXD;
            int ok = 1;
            for (int u = 0; u < MAXD; u++)
                if (e[u] >= 0 && color[e[u]] == BLACK) ok = 0;
            if (!ok) continue;
            for (int u = 0; u < MAXD; u++) {
                if (e[u] < 0) continue;
                if ((uint32_t)e[u] >= qalloc || MEMO.count > qalloc) {
                    uint32_t na = qalloc;
                    while (na < MEMO.count) na *= 2;
                    seen = realloc(seen, na);
                    memset(seen + qalloc, 0, na - qalloc);
                    queue = realloc(queue, sizeof(uint32_t) * na);
                    qalloc = na;
                }
                if (!seen[e[u]]) { seen[e[u]] = 1; queue[qt++] = (uint32_t)e[u]; }
            }
        }
    }
    printf("ENRICH expanded=%u reached=%u queue_left=%u secs=%.1f\n", newly, qt, qt - qh, now_s() - t0);
    fflush(stdout);
    free(seen);
    free(queue);
}

static int run_search(const char *outdir) {
    T0 = now_s();
    DEADLINE = T0 + SECONDS;
    memo_init(&MEMO);
    Board empty;
    memset(&empty, 0, sizeof empty);
    memo_insert(&MEMO, &empty, CAP);
    color_fit();
    uint32_t maxdepth = 0;
    int passes = 0, r = 0;
    for (;;) {
        passes++;
        r = dfs_pass(&maxdepth);
        if (r != 1) break;
        /* Cut the greens to their greatest subset closed under the recorded end sets. */
        for (;;) {
            uint32_t cut = 0;
            for (uint32_t k = 0; k < MEMO.count; k++) {
                if (color[k] != GREEN) continue;
                for (int u = 0; u < MAXD; u++) {
                    int32_t v = chosen[(uint64_t)k * MAXD + u];
                    if (v >= 0 && color[v] != GREEN) { color[k] = WHITE; cut++; break; }
                }
            }
            if (!cut) break;
        }
        if (color[0] == GREEN) break;
        if (passes >= 50) { r = -1; break; }
        for (uint32_t k = 0; k < MEMO.count; k++)
            if (color[k] == GREEN) color[k] = WHITE;
        fprintf(stderr, "pass %d: empty board fell out of the provisional greens; rerunning\n", passes);
    }
    uint32_t blacks = 0, greens = 0;
    for (uint32_t k = 0; k < MEMO.count; k++) blacks += color[k] == BLACK, greens += color[k] == GREEN;
    /* A black board is exact only if no end set was lost to the cap. */
    const char *status = r == 1 ? "FOUND" : r == -1 ? "TIME_CUT" : capped ? "CAPPED" : "EXHAUSTED";
    printf("LATTICE_DFS kinds=%u D=%d H=%d K=%d mirror=%d cap=%u expanded=%llu discovered=%u black=%u green=%u "
           "strategies=%llu max_depth=%u passes=%d status=%s secs=%.1f\n",
           KINDS, D, HLIM, KHOLES, MIRROR, CAP, (unsigned long long)expanded_count, MEMO.count, blacks, greens,
           (unsigned long long)strategies_total, maxdepth, passes, status, now_s() - T0);
    if (r == -1 || (r == 0 && capped)) printf("NOTE %s proves nothing\n", status);
    fflush(stdout);
    if (r != 1) return 0;
    if (ENRICH > 0) enrich();
    alive = malloc(MEMO.count);
    alive_n = MEMO.count;
    uint32_t live = 0;
    DEADLINE = now_s() + WIDE;
    if (WIDE <= 0 || !closed_subset_wide(&live)) live = closed_subset();
    printf("CLOSED_SET size=%u (greatest closed subset of the %s non-black boards) empty_in=%s\n", live,
           wit ? "discovered" : "expanded",
           alive[0] ? "yes" : "no");
    fflush(stdout);
    if (!alive[0]) return 4;
    return emit_family(outdir);
}

/* ------------------------------------------------------------------ main */

static void usage(void) {
    fprintf(stderr,
            "usage: lattice root   -k MASK -d D -H H [-K HOLES] [-b c0,..,c9] [-t THREADS] [-s SECONDS] [-x] [-n] [-M]\n"
            "       lattice search -k MASK -d D -H H [-K HOLES] [-c CAP] [-t THREADS] [-s SECONDS] [-w SECONDS] [-e SECONDS] [-O 0|1|2] [-r SEED] [-M] -o OUTDIR\n"
            "       lattice place N SEED\n");
    exit(2);
}

int main(int argc, char **argv) {
    if (argc < 2) usage();
    if (!strcmp(argv[1], "place")) {
        if (argc != 4) usage();
        return run_place(atol(argv[2]), (uint32_t)strtoul(argv[3], NULL, 10));
    }
    int root_mode = !strcmp(argv[1], "root");
    if (strcmp(argv[1], "search") && !root_mode) usage();
    const char *outdir = NULL;
    int count = 1;
    Board root;
    memset(&root, 0, sizeof root);
    for (int a = 2; a < argc; a++) {
        const char *o = argv[a];
        if (!strcmp(o, "-M")) { MIRROR = 1; continue; }
        if (!strcmp(o, "-x")) { count = 0; continue; }
        if (!strcmp(o, "-n")) { LADDER = 0; continue; }
        if (a + 1 >= argc) usage();
        const char *v = argv[++a];
        if (!strcmp(o, "-k")) KINDS = (uint32_t)strtoul(v, NULL, 10);
        else if (!strcmp(o, "-d")) D = atoi(v);
        else if (!strcmp(o, "-H")) HLIM = atoi(v);
        else if (!strcmp(o, "-K")) KHOLES = atoi(v);
        else if (!strcmp(o, "-c")) CAP = (uint32_t)strtoul(v, NULL, 10);
        else if (!strcmp(o, "-t")) THREADS = atoi(v);
        else if (!strcmp(o, "-s")) SECONDS = atof(v);
        else if (!strcmp(o, "-o")) outdir = v;
        else if (!strcmp(o, "-S")) SPLIT_DEPTH = atoi(v);
        else if (!strcmp(o, "-e")) ENRICH = atof(v);
        else if (!strcmp(o, "-w")) WIDE = atof(v);
        else if (!strcmp(o, "-O")) ORDER = atoi(v);
        else if (!strcmp(o, "-r")) ORDER_SEED = (uint32_t)strtoul(v, NULL, 10);
        else if (!strcmp(o, "-b")) {
            char *p = (char *)v;
            for (int k = 0; k < 10; k++) {
                root.c[k] = (uint32_t)strtoul(p, &p, 10);
                if (k < 9) {
                    if (*p != ',') usage();
                    p++;
                }
            }
        } else usage();
    }
    if (root_mode) outdir = "-";
    if (!outdir || KINDS == 0 || KINDS > 127 || D < 1 || D > MAXD || HLIM < 1 || HLIM > 20 || THREADS < 1 || THREADS > 64)
        usage();
    if (MIRROR && (((KINDS >> 2) & 1) != ((KINDS >> 3) & 1) || ((KINDS >> 5) & 1) != ((KINDS >> 6) & 1))) {
        fprintf(stderr, "-M needs a mirror-symmetric MASK (S with Z, L with J)\n");
        return 2;
    }
    config();
    if (root_mode) return run_root(&root, count);
    return run_search(outdir);
}
