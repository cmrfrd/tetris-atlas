/*
 * oneback.c: the backward half of the single-board cycle search. A copy of funnelback.c (engine,
 * inverse moves, Pred, fwd_win and the funnelback modes unchanged) with one added mode, `back`.
 *
 * A single-board handoff b -> e: from b with a full bag some strategy makes every one of the 5,040
 * orders end on e or on its mirror image. So the predecessors of e are Pred({e, mirror(e)}), the
 * W(127) of the funnelback definition below with the mirror pair as target set. That set is closed
 * under the mirror map, and `back` writes one board of each mirror pair (the smaller word list).
 *
 *   oneback back [-t THREADS] [-s SECONDS] [-T PER_TARGET] [-C CAP] [-M CELLS] -o EDGES TARGETS
 *       for every target index not yet in EDGES: Pred({t, mirror t}); lines "e IDX b0..b9" (one
 *       board per mirror pair) and "t IDX STATUS NPRED DEPTH MAXW USEC PASS CELLS HOLES".
 *       STATUS E = empty (exact), N = non-empty (exact), X = cut by CAP, T = stopped after
 *       PER_TARGET seconds. X and T are undecided and are not redone on resume (remove the line
 *       to redo). Threads at most 4. Resumable. -M CELLS: only predecessors with at most CELLS
 *       cells (exact for that slice; see CELL_CAP). A cycle of handoffs whose largest board has
 *       at most CELLS cells lies wholly inside the slice, so the capped backward closure misses
 *       no such cycle.
 *
 * Build: cc -O3 -march=native -std=c11 -pthread -o oneback proofs-bend/search-c/oneback.c
 *
 * The rest of this header is funnelback's (its modes keep their funnelback names).
 */
/*
 * funnelback.c: the exact set of boards that can force one bag to end inside a small target set.
 *
 * For a target set T and a set `mask` of kinds still in the bag:
 *   W(0, T)    = T
 *   W(mask, T) = boards b such that for every kind p in mask some legal hard drop m of p from b
 *                (any orientation, any column; full rows cleared; not a loss) gives a board in
 *                W(mask - p, T).
 *   Pred(T)    = W(all seven kinds, T): the boards from which the player, seeing only the current
 *                piece and the kinds left, forces the bag to end on a board of T.
 * No height or hole cap is part of the definition: boards are any cell sets of the 20 x 10 board
 * with no full row (a board in play never holds one). Bit r of column word c is row r of column c.
 *
 * Engine: the pieces, drop, clear and loss code are copied from verify_family.c (checked there
 * against the canonical Rust engine) and agree with proofs-bend/Tetris/Game.bend: the piece rests
 * on the highest filled cell of the columns it covers, all full rows are removed, the move loses
 * if a cell is at row 20 or above after that. The move set is every orientation at every column.
 *
 * Backward computation (pred_compute). Masks are done by increasing size. For a mask, one kind p0
 * in it with the smallest W(mask - p0) is fixed; the candidates are the inverse moves of p0 from
 * the boards of W(mask - p0): insert 0 to 4 full rows among the piece's rows, remove the piece,
 * keep the result only if the forward drop of that move gives back the board (inv_moves). Each
 * candidate is then confirmed forward for every kind of the mask by a drop into W(mask - p).
 * If some W(mask) is empty then every larger mask is empty (the kinds of the larger mask include
 * one whose successor set is that empty set), so Pred is empty and the run stops there.
 *
 * Independent checks:
 *   fwd_win    a forward AND-OR search with a memo on (board, mask) that does not use the inverse
 *              moves; it prunes with a necessary condition (rows of the board survive into the
 *              target as subsets, at most C rows removed, C fixed by the cell count). Used by
 *              `pred -c` on the output and by `cycle -c` on every reported cycle.
 *   selftest   random boards and every move: the board before the move must be among the inverse
 *              moves of the board after it (completeness of inv_moves).
 *   fcmp       for one target, every board of a universe file decided by fwd_win, compared with
 *              membership in the backward Pred (completeness on a whole universe).
 *
 * Modes:
 *   funnelback pred  [-c N] [-C CAP] [-q "c0..c9"] -o OUT TARGETS     Pred(TARGETS) to OUT;
 *                    -c N checks N output boards (0 = all) forward; -q tests one board's membership
 *   funnelback gen   rows2|low:H:K [-e] -o FILE   universe: boards within two rows (any holes), or
 *                    height <= H with at most K holes; one board of each mirror pair (the smaller
 *                    word list); -e keeps boards with an even cell count only
 *   funnelback graph [-t THREADS] [-s SECONDS] [-C CAP] [-l LO] [-h HI] -o EDGES UNIVERSE
 *                    for every target index in [LO, HI) not yet in EDGES: Pred({t}), appended as
 *                    "e IDX b0..b9" lines and one "t IDX STATUS NPRED DEPTH MAXW USEC PASS" line;
 *                    STATUS E = empty (DEPTH = size of the first empty mask), N = non-empty,
 *                    X = cut by CAP (undecided). Resumable: finished targets are skipped; a target
 *                    still running 30 s past the time limit is dropped and redone on resume.
 *   Passes: pred_compute runs threshold passes (env FUNNEL_K, default "2,8,32,128,1024") and then the
 *   exact pass; FUNNEL_NOSKIP=1 runs the exact pass only. See pred_pass.
 *   funnelback cycle [-c] UNIVERSE EDGES...    census, strongly connected parts and cycles of the
 *                    graph b -> t (a board and its mirror image are one node); -c checks every
 *                    cycle edge with fwd_win
 *   funnelback pairs [-n N] [-r SEED] [-v V] [-s SECONDS] [-t THREADS] -o OUT UNIVERSE EDGES...
 *                    for N targets t with non-empty Pred (and N with empty Pred), V variants t'
 *                    with the same cell count differing in two or four cells: Pred({t, t'})
 *   funnelback selftest [-n N] [-r SEED]       inverse-move completeness on random boards
 *   funnelback fcmp  TARGETS UNIVERSE           fwd_win on every universe board vs backward Pred
 *
 * Build: cc -O3 -march=native -std=c11 -pthread -o funnelback proofs-bend/search-c/funnelback.c
 */
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------ pieces (from verify_family.c) */

enum { NK = 7, COLS = 10, LOSS_ROW = 20, ALL = 127 };
static const char KIND_NAME[NK + 1] = "IJLOSTZ";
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
    int top[4];      /* highest cell row of piece column x */
    uint32_t col[4]; /* cells of piece column x, bit y */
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
            for (int x = 0; x < o->width; x++) {
                o->bot[x] = __builtin_ctz(o->col[x]);
                o->top[x] = 31 - __builtin_clz(o->col[x]);
            }
        }
    }
}

/* ------------------------------------------------------------------ board, drop (from verify_family.c) */

typedef struct { uint32_t c[COLS]; } Board;

static inline int col_height(uint32_t w) { return w ? 32 - __builtin_clz(w) : 0; }

static inline uint32_t remove_row(uint32_t w, int r) {
    uint32_t below = w & ((1u << r) - 1u);
    return below | ((w >> (r + 1)) << r);
}

/* -1 illegal, 1 loses, 0 played; *out is the board after clearing */
static int drop(const Board *in, int k, int rank, int column, Board *out) {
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
    while (full) { /* highest first, so lower row numbers stay valid */
        int r = 31 - __builtin_clz(full);
        full &= ~(1u << r);
        for (int i = 0; i < COLS; i++) b.c[i] = remove_row(b.c[i], r);
    }
    *out = b;
    for (int i = 0; i < COLS; i++)
        if (b.c[i] >> LOSS_ROW) return 1;
    return 0;
}

static inline int beq(const Board *a, const Board *b) { return !memcmp(a, b, sizeof *a); }

static inline uint64_t bhash(const Board *b, uint32_t extra) {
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

static inline int cells(const Board *b) {
    int n = 0;
    for (int i = 0; i < COLS; i++) n += __builtin_popcount(b->c[i]);
    return n;
}

static inline int bheight(const Board *b) {
    uint32_t a = 0;
    for (int i = 0; i < COLS; i++) a |= b->c[i];
    return col_height(a);
}

static inline int valid_board(const Board *b) {
    uint32_t a = 0, f = ~0u;
    for (int i = 0; i < COLS; i++) a |= b->c[i], f &= b->c[i];
    return (a >> LOSS_ROW) == 0 && f == 0;
}

static inline Board mirror(const Board *b) {
    Board m;
    for (int i = 0; i < COLS; i++) m.c[i] = b->c[COLS - 1 - i];
    return m;
}

static inline int bcmp_words(const Board *a, const Board *b) {
    for (int i = 0; i < COLS; i++)
        if (a->c[i] != b->c[i]) return a->c[i] < b->c[i] ? -1 : 1;
    return 0;
}

static inline Board canon(const Board *b) {
    Board m = mirror(b);
    return bcmp_words(&m, b) < 0 ? m : *b;
}

static inline int holes(const Board *b) {
    int n = 0;
    for (int i = 0; i < COLS; i++) n += col_height(b->c[i]) - __builtin_popcount(b->c[i]);
    return n;
}

static void print_board(FILE *f, const Board *b) {
    for (int i = 0; i < COLS; i++) fprintf(f, i ? " %u" : "%u", b->c[i]);
}

static int parse_board(const char *s, Board *b, const char **end) {
    char *e;
    for (int i = 0; i < COLS; i++) {
        unsigned long v = strtoul(s, &e, 10);
        if (e == s || v > 0xFFFFFFFFul) return 0;
        b->c[i] = (uint32_t)v;
        s = e;
    }
    if (end) *end = s;
    return 1;
}

static void draw_board(FILE *f, const Board *b) {
    int h = bheight(b);
    for (int r = h - 1; r >= 0; r--) {
        fputs("    ", f);
        for (int i = 0; i < COLS; i++) fputc(b->c[i] >> r & 1 ? '#' : '.', f);
        fputc('\n', f);
    }
}

static void die(const char *m) {
    fprintf(stderr, "oneback: %s\n", m);
    exit(2);
}

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* ------------------------------------------------------------------ board sets */

typedef struct {
    Board *b;
    uint32_t n, cap;
    uint32_t *tab; /* index + 1, 0 = free */
    uint32_t tmask;
} BSet;

static void bs_init(BSet *s) { memset(s, 0, sizeof *s); }

static void bs_clear(BSet *s) {
    if (s->tab && s->n) memset(s->tab, 0, (size_t)(s->tmask + 1) * sizeof *s->tab);
    s->n = 0;
}

static void bs_free(BSet *s) {
    free(s->b);
    free(s->tab);
    bs_init(s);
}

static void bs_rehash(BSet *s, uint32_t tcap) {
    free(s->tab);
    s->tab = calloc(tcap, sizeof *s->tab);
    if (!s->tab) die("out of memory");
    s->tmask = tcap - 1;
    for (uint32_t i = 0; i < s->n; i++) {
        uint32_t h = (uint32_t)bhash(&s->b[i], 0) & s->tmask;
        while (s->tab[h]) h = (h + 1) & s->tmask;
        s->tab[h] = i + 1;
    }
}

static inline int bs_has(const BSet *s, const Board *b) {
    if (!s->n) return 0;
    uint32_t h = (uint32_t)bhash(b, 0) & s->tmask;
    while (s->tab[h]) {
        if (beq(&s->b[s->tab[h] - 1], b)) return 1;
        h = (h + 1) & s->tmask;
    }
    return 0;
}

/* 1 if added, 0 if present */
static int bs_add(BSet *s, const Board *b) {
    if (!s->tab) bs_rehash(s, 64);
    if ((uint64_t)(s->n + 1) * 2 > (uint64_t)s->tmask + 1) bs_rehash(s, (s->tmask + 1) * 2);
    uint32_t h = (uint32_t)bhash(b, 0) & s->tmask;
    while (s->tab[h]) {
        if (beq(&s->b[s->tab[h] - 1], b)) return 0;
        h = (h + 1) & s->tmask;
    }
    if (s->n == s->cap) {
        s->cap = s->cap ? s->cap * 2 : 64;
        s->b = realloc(s->b, (size_t)s->cap * sizeof *s->b);
        if (!s->b) die("out of memory");
    }
    s->b[s->n] = *b;
    s->tab[h] = ++s->n;
    return 1;
}

/* ------------------------------------------------------------------ inverse moves */

/* inserts a full row at each row y+s, s in S, in increasing order (final positions) */
static inline uint32_t expand_col(uint32_t w, int y, unsigned S) {
    for (int s = 0; s < 4; s++)
        if (S >> s & 1) {
            int pos = y + s;
            uint32_t low = w & ((1u << pos) - 1u);
            w = low | (1u << pos) | ((w >> pos) << (pos + 1));
        }
    return w;
}

/* Every board B with no full row, below row 20, and a move (orientation r, column c) of kind k with
 * drop(B, k, r, c) = a (played, not lost). Writes them to out (dedup left to the caller), returns
 * the count. Each one is confirmed by the forward drop. */
static int inv_moves(const Board *a, int k, Board *out, int maxout) {
    int n = 0;
    int ha[COLS];
    for (int i = 0; i < COLS; i++) ha[i] = col_height(a->c[i]);
    for (int r = 0; r < NOR[k]; r++) {
        const Orient *o = &OR[k][r];
        for (int c = 0; c + o->width <= COLS; c++) {
            for (unsigned S = 0; S < (1u << o->height); S++) {
                /* a full row above some column's top piece cell would be a board cell above the
                 * piece in that column: impossible under a hard drop. */
                int mintop = 4;
                for (int x = 0; x < o->width; x++)
                    if (o->top[x] < mintop) mintop = o->top[x];
                if (S >> (mintop + 1)) continue;
                int ylo, yhi, fixed = 0, y0 = 0;
                for (int x = 0; x < o->width; x++)
                    if (!(S >> o->top[x] & 1)) {
                        y0 = ha[c + x] - (o->top[x] + 1) + __builtin_popcount(S & ((1u << o->top[x]) - 1u));
                        fixed = 1;
                        break;
                    }
                if (fixed) {
                    if (y0 < 0 || y0 > LOSS_ROW) continue;
                    ylo = yhi = y0;
                } else {
                    ylo = 0, yhi = LOSS_ROW;
                }
                for (int y = ylo; y <= yhi; y++) {
                    Board P, B;
                    int ok = 1;
                    for (int x = 0; x < o->width && ok; x++) {
                        uint32_t w = expand_col(a->c[c + x], y, S);
                        if (((w >> y) & o->col[x]) != o->col[x]) ok = 0;
                        P.c[c + x] = w;
                    }
                    if (!ok) continue;
                    for (int i = 0; i < COLS; i++)
                        if (i < c || i >= c + o->width) P.c[i] = expand_col(a->c[i], y, S);
                    B = P;
                    for (int x = 0; x < o->width; x++) B.c[c + x] &= ~(o->col[x] << y);
                    if (!valid_board(&B)) continue;
                    Board chk;
                    if (drop(&B, k, r, c, &chk) != 0 || !beq(&chk, a)) continue;
                    if (n >= maxout) die("inv_moves overflow");
                    out[n++] = B;
                }
            }
        }
    }
    return n;
}

/* ------------------------------------------------------------------ backward Pred */

enum { ST_EMPTY = 'E', ST_NONEMPTY = 'N', ST_CUT = 'X', ST_TIME = 'T' };

typedef struct {
    BSet W[128];
    BSet seen;
    Board *buf;
    int bufcap;
    /* results */
    int status, depth, pass;
    double hard_deadline; /* 0 = none; past it the run stops with ST_TIME (nothing is recorded) */
    uint32_t maxw;
    uint64_t work, ticks;
} Ctx;

static void ctx_init(Ctx *x) {
    memset(x, 0, sizeof *x);
    for (int m = 0; m < 128; m++) bs_init(&x->W[m]);
    bs_init(&x->seen);
    x->bufcap = 8192;
    x->buf = malloc(sizeof(Board) * x->bufcap);
}

static void ctx_free(Ctx *x) {
    for (int m = 0; m < 128; m++) bs_free(&x->W[m]);
    bs_free(&x->seen);
    free(x->buf);
}

/* oneback -M: keep only predecessors with at most CELL_CAP cells. A strategy from such a board
 * passes, with |mask| kinds left, only boards of at most CELL_CAP + 4 (7 - |mask|) cells (a piece
 * adds 4 cells, a clear removes some), so dropping larger boards from W(mask) leaves exactly
 * Pred ∩ {cells <= CELL_CAP}. -1 = no cap. */
static int CELL_CAP = -1;
static int NO_SKIP = 0; /* env FUNNEL_NOSKIP=1: exact pass only (for comparisons) */
static int MASK_ORDER[128];
static void build_mask_order(void) {
    int n = 0;
    for (int sz = 1; sz <= NK; sz++)
        for (int m = 1; m < 128; m++)
            if (__builtin_popcount(m) == sz) MASK_ORDER[n++] = m;
}

/* some move of kind k from b lands in s */
static inline int has_move_into(const Board *b, int k, const BSet *s) {
    for (int r = 0; r < NOR[k]; r++) {
        int w = OR[k][r].width;
        for (int c = 0; c + w <= COLS; c++) {
            Board o;
            if (drop(b, k, r, c, &o) == 0 && bs_has(s, &o)) return 1;
        }
    }
    return 0;
}

/* One pass with threshold K. A mask whose smallest computed successor set is larger than K is
 * skipped ("top": stands for every board). Every computed set then contains the exact W(mask):
 * its candidates come from a superset by complete inverse moves, and the checks against skipped
 * sets are left out. So an empty computed set proves W(mask) empty and Pred empty. With no skipped
 * mask (K = UINT32_MAX) every set is exact. Returns 1 if the pass decided (Pred empty, exact Pred,
 * or cut), 0 if it ended without an empty set while some mask was skipped. */
static int pred_pass(Ctx *x, uint32_t K, uint32_t cap) {
    uint8_t top[128] = {0};
    int skipped = 0;
    for (int oi = 0; oi < 127; oi++) {
        int mask = MASK_ORDER[oi];
        int p0 = -1;
        uint32_t best = UINT32_MAX;
        for (int p = 0; p < NK; p++)
            if ((mask >> p & 1) && !top[mask ^ (1 << p)]) {
                uint32_t n = x->W[mask ^ (1 << p)].n;
                if (n < best) best = n, p0 = p;
            }
        BSet *dst = &x->W[mask];
        bs_clear(dst);
        if (best == 0) {
            x->status = ST_EMPTY;
            x->depth = __builtin_popcount(mask);
            return 1;
        }
        if (p0 < 0 || best > K) {
            top[mask] = 1;
            skipped = 1;
            continue;
        }
        bs_clear(&x->seen);
        const BSet *src = &x->W[mask ^ (1 << p0)];
        /* check the kinds with the smallest successor sets first */
        int ord[NK], no = 0;
        for (int p = 0; p < NK; p++)
            if (p != p0 && (mask >> p & 1) && !top[mask ^ (1 << p)]) ord[no++] = p;
        for (int a = 1; a < no; a++)
            for (int b2 = a; b2 > 0 && x->W[mask ^ (1 << ord[b2 - 1])].n > x->W[mask ^ (1 << ord[b2])].n; b2--) {
                int t = ord[b2];
                ord[b2] = ord[b2 - 1], ord[b2 - 1] = t;
            }
        for (uint32_t i = 0; i < src->n; i++) {
            if (x->hard_deadline > 0 && (++x->ticks & 63) == 0 && now_s() > x->hard_deadline) {
                x->status = ST_TIME;
                return 1;
            }
            int nc = inv_moves(&src->b[i], p0, x->buf, x->bufcap);
            x->work += (uint64_t)nc;
            for (int j = 0; j < nc; j++) {
                const Board *b = &x->buf[j];
                if (CELL_CAP >= 0 && cells(b) > CELL_CAP + 4 * (NK - __builtin_popcount(mask))) continue;
                if (!bs_add(&x->seen, b)) continue;
                int ok = 1;
                for (int a = 0; a < no && ok; a++) ok = has_move_into(b, ord[a], &x->W[mask ^ (1 << ord[a])]);
                if (ok) {
                    bs_add(dst, b);
                    if (dst->n > cap) {
                        x->status = ST_CUT;
                        x->depth = __builtin_popcount(mask);
                        x->maxw = dst->n;
                        return 1;
                    }
                }
            }
        }
        if (dst->n > x->maxw) x->maxw = dst->n;
        if (dst->n == 0) {
            x->status = ST_EMPTY;
            x->depth = __builtin_popcount(mask);
            return 1;
        }
    }
    if (skipped) return 0;
    x->status = ST_NONEMPTY;
    x->depth = 8;
    return 1;
}

static uint32_t PASS_K[8] = {2, 8, 32, 128, 1024, UINT32_MAX};
static int NPASS = 6; /* env FUNNEL_K="k1,k2,...": thresholds of the passes before the exact one */

/* W sets for T (cap: largest W allowed before the run is cut). Pred = x->W[127] when the status
 * is non-empty. x->pass is the pass that decided. */
static void pred_compute(Ctx *x, const Board *T, int nT, uint32_t cap) {
    for (int m = 0; m < 128; m++) bs_clear(&x->W[m]);
    x->maxw = 0;
    x->work = 0;
    for (int i = 0; i < nT; i++) bs_add(&x->W[0], &T[i]);
    for (int k = 0; k < NPASS; k++) {
        x->pass = k;
        if (pred_pass(x, NO_SKIP ? UINT32_MAX : PASS_K[k], cap)) return;
    }
    die("pred_compute: exact pass did not decide");
}

/* ------------------------------------------------------------------ forward AND-OR check */

typedef struct {
    const Board *T;
    int nT;
    int tc[64];          /* cell counts */
    uint16_t trow[64][32]; /* row masks */
    /* memo: open addressing on (board, mask) */
    Board *mb;
    uint8_t *mmask, *mval; /* mval: 0 free, 1 false, 2 true */
    uint64_t mcap, mn;
    uint64_t nodes;
} Fwd;

static void fwd_init(Fwd *f, const Board *T, int nT) {
    memset(f, 0, sizeof *f);
    if (nT > 64) die("fwd: at most 64 targets");
    f->T = T, f->nT = nT;
    for (int i = 0; i < nT; i++) {
        f->tc[i] = cells(&T[i]);
        for (int r = 0; r < 32; r++) {
            uint16_t m = 0;
            for (int c = 0; c < COLS; c++) m |= (uint16_t)((T[i].c[c] >> r & 1) << c);
            f->trow[i][r] = m;
        }
    }
    f->mcap = 1 << 16;
    f->mb = malloc(sizeof(Board) * f->mcap);
    f->mmask = malloc(f->mcap);
    f->mval = calloc(f->mcap, 1);
}

static void fwd_free(Fwd *f) {
    free(f->mb);
    free(f->mmask);
    free(f->mval);
}

static uint64_t fwd_slot(const Fwd *f, const Board *b, int mask) {
    uint64_t h = bhash(b, (uint32_t)mask * 0x9E3779B1u) & (f->mcap - 1);
    while (f->mval[h] && !(f->mmask[h] == mask && beq(&f->mb[h], b))) h = (h + 1) & (f->mcap - 1);
    return h;
}

static void fwd_store(Fwd *f, const Board *b, int mask, int v) {
    if ((f->mn + 1) * 2 > f->mcap) {
        uint64_t oc = f->mcap;
        Board *ob = f->mb;
        uint8_t *om = f->mmask, *ov = f->mval;
        f->mcap *= 2;
        f->mb = malloc(sizeof(Board) * f->mcap);
        f->mmask = malloc(f->mcap);
        f->mval = calloc(f->mcap, 1);
        if (!f->mb || !f->mmask || !f->mval) die("out of memory (fwd memo)");
        for (uint64_t i = 0; i < oc; i++)
            if (ov[i]) {
                uint64_t h = fwd_slot(f, &ob[i], om[i]);
                f->mb[h] = ob[i], f->mmask[h] = om[i], f->mval[h] = ov[i];
            }
        free(ob), free(om), free(ov);
    }
    uint64_t h = fwd_slot(f, b, mask);
    if (!f->mval[h]) f->mn++;
    f->mb[h] = *b, f->mmask[h] = (uint8_t)mask, f->mval[h] = (uint8_t)(v ? 2 : 1);
}

/* Necessary condition for reaching target i from b with j pieces left: the cell count fixes the
 * number C of rows still to clear; every row of b that is not cleared ends inside a target row,
 * moved down by the number of cleared rows of b below it, and at most C rows of b are cleared. */
static int fwd_possible(const Fwd *f, const Board *b, int j, int i) {
    int d = cells(b) + 4 * j - f->tc[i];
    if (d < 0 || d % 10) return 0;
    int C = d / 10;
    int h = bheight(b);
    unsigned reach = 1; /* bit d: d rows deleted so far */
    for (int r = 0; r < h && reach; r++) {
        uint16_t row = 0;
        for (int c = 0; c < COLS; c++) row |= (uint16_t)((b->c[c] >> r & 1) << c);
        unsigned nx = 0;
        for (int dd = 0; dd <= C; dd++)
            if (reach >> dd & 1) {
                if (dd < C) nx |= 1u << (dd + 1);
                if ((row & ~f->trow[i][r - dd]) == 0) nx |= 1u << dd;
            }
        reach = nx;
    }
    return reach != 0;
}

static int fwd_win(Fwd *f, const Board *b, int mask) {
    int j = __builtin_popcount(mask);
    if (j == 0) {
        for (int i = 0; i < f->nT; i++)
            if (beq(b, &f->T[i])) return 1;
        return 0;
    }
    int any = 0;
    for (int i = 0; i < f->nT && !any; i++) any = fwd_possible(f, b, j, i);
    if (!any) return 0;
    uint64_t h = fwd_slot(f, b, mask);
    if (f->mval[h]) return f->mval[h] == 2;
    f->nodes++;
    int win = 1;
    for (int p = 0; p < NK && win; p++) {
        if (!(mask >> p & 1)) continue;
        int found = 0;
        for (int r = 0; r < NOR[p] && !found; r++)
            for (int c = 0; c + OR[p][r].width <= COLS && !found; c++) {
                Board o;
                if (drop(b, p, r, c, &o) == 0 && fwd_win(f, &o, mask ^ (1 << p))) found = 1;
            }
        win = found;
    }
    fwd_store(f, b, mask, win);
    return win;
}

/* ------------------------------------------------------------------ file helpers */

static Board *read_boards(const char *path, uint32_t *n) {
    FILE *fp = fopen(path, "r");
    if (!fp) die("cannot open board file");
    uint32_t cap = 1024, k = 0;
    Board *v = malloc(sizeof(Board) * cap);
    char line[512];
    while (fgets(line, sizeof line, fp)) {
        const char *s = line;
        while (*s == ' ' || *s == '\t') s++;
        if (*s == '#' || *s == '\n' || !*s) continue;
        Board b;
        if (!parse_board(s, &b, NULL)) die("bad board line");
        if (k == cap) cap *= 2, v = realloc(v, sizeof(Board) * cap);
        v[k++] = b;
    }
    fclose(fp);
    *n = k;
    return v;
}

static int opt_board(const char *s, Board *b) { return parse_board(s, b, NULL); }

/* ------------------------------------------------------------------ mode pred */

static int mode_pred(int argc, char **argv) {
    const char *out = NULL;
    long check = -1;
    uint32_t cap = 50000000;
    Board q;
    int hasq = 0, verbose = 0;
    int i = 2;
    for (; i < argc && argv[i][0] == '-'; i++) {
        if (!strcmp(argv[i], "-o")) out = argv[++i];
        else if (!strcmp(argv[i], "-c")) check = atol(argv[++i]);
        else if (!strcmp(argv[i], "-C")) cap = (uint32_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "-q")) hasq = opt_board(argv[++i], &q);
        else if (!strcmp(argv[i], "-v")) verbose = 1;
        else die("pred: unknown option");
    }
    if (i >= argc) die("pred: TARGETS missing");
    uint32_t nT;
    Board *T = read_boards(argv[i], &nT);
    Ctx *x = malloc(sizeof *x);
    ctx_init(x);
    double t0 = now_s();
    pred_compute(x, T, (int)nT, cap);
    double dt = now_s() - t0;
    printf("targets %u status %c depth %d pass %d maxW %u inverse-candidates %llu time %.3f s\n", nT, x->status,
           x->depth, x->pass, x->maxw, (unsigned long long)x->work, dt);
    for (int sz = 1; sz <= NK; sz++) {
        uint64_t tot = 0, mx = 0, mn = UINT64_MAX;
        for (int m = 1; m < 128; m++)
            if (__builtin_popcount(m) == sz) {
                uint64_t n = x->W[m].n;
                tot += n, mx = n > mx ? n : mx, mn = n < mn ? n : mn;
            }
        printf("  |mask|=%d: W sizes min %llu max %llu total %llu\n", sz, (unsigned long long)mn,
               (unsigned long long)mx, (unsigned long long)tot);
    }
    if (verbose)
        for (int oi = 0; oi < 127; oi++) {
            int m = MASK_ORDER[oi];
            printf("  W[");
            for (int p = 0; p < NK; p++)
                if (m >> p & 1) putchar(KIND_NAME[p]);
            printf("] %u\n", x->W[m].n);
        }
    const BSet *P = &x->W[ALL];
    if (x->status != ST_NONEMPTY) P = &x->W[0], printf("Pred is %s\n", x->status == ST_EMPTY ? "EMPTY" : "UNDECIDED (cut)");
    else printf("Pred size %u\n", x->W[ALL].n);
    if (hasq) printf("query board %s Pred\n", x->status == ST_NONEMPTY && bs_has(&x->W[ALL], &q) ? "IN" : "NOT IN");
    if (out && x->status == ST_NONEMPTY) {
        FILE *fp = fopen(out, "w");
        for (uint32_t k = 0; k < P->n; k++) print_board(fp, &P->b[k]), fputc('\n', fp);
        fclose(fp);
    }
    if (check >= 0 && x->status == ST_NONEMPTY) {
        Fwd f;
        fwd_init(&f, T, (int)nT);
        uint32_t n = P->n, step = 1;
        if (check > 0 && (uint32_t)check < n) step = n / (uint32_t)check;
        uint32_t ok = 0, bad = 0;
        for (uint32_t k = 0; k < n; k += step) {
            if (fwd_win(&f, &P->b[k], ALL)) ok++;
            else {
                bad++;
                fprintf(stderr, "FORWARD DISAGREES: ");
                print_board(stderr, &P->b[k]);
                fputc('\n', stderr);
            }
        }
        printf("forward check: %u confirmed, %u refuted (memo nodes %llu)\n", ok, bad, (unsigned long long)f.nodes);
        if (hasq) printf("forward on query: %d\n", fwd_win(&f, &q, ALL));
        fwd_free(&f);
        if (bad) return 1;
    }
    ctx_free(x);
    free(x);
    return 0;
}

/* ------------------------------------------------------------------ mode fcmp */

static int mode_fcmp(int argc, char **argv) {
    if (argc < 4) die("fcmp: TARGETS UNIVERSE");
    uint32_t nT, nU;
    Board *T = read_boards(argv[2], &nT);
    Board *U = read_boards(argv[3], &nU);
    Ctx *x = malloc(sizeof *x);
    ctx_init(x);
    pred_compute(x, T, (int)nT, 50000000);
    if (x->status == ST_CUT) die("fcmp: backward run cut");
    Fwd f;
    fwd_init(&f, T, (int)nT);
    uint32_t inB = 0, inF = 0, dis = 0;
    double t0 = now_s();
    for (uint32_t k = 0; k < nU; k++) {
        int b = x->status == ST_NONEMPTY && bs_has(&x->W[ALL], &U[k]);
        int w = fwd_win(&f, &U[k], ALL);
        inB += b, inF += w;
        if (b != w) {
            dis++;
            fprintf(stderr, "DISAGREE backward %d forward %d: ", b, w);
            print_board(stderr, &U[k]);
            fputc('\n', stderr);
        }
    }
    printf("fcmp: universe %u, backward members %u, forward members %u, disagreements %u, forward nodes %llu, %.1f s\n",
           nU, inB, inF, dis, (unsigned long long)f.nodes, now_s() - t0);
    return dis ? 1 : 0;
}

/* ------------------------------------------------------------------ mode selftest */

static uint64_t RNG = 88172645463325252ull;
static uint64_t rnd(void) {
    RNG ^= RNG << 13;
    RNG ^= RNG >> 7;
    RNG ^= RNG << 17;
    return RNG;
}

static Board random_board(void) {
    Board b;
    int h = (int)(rnd() % 21);
    int style = (int)(rnd() % 3);
    for (;;) {
        for (int c = 0; c < COLS; c++) {
            uint32_t w = 0;
            if (style == 0) { /* random cells, dense */
                for (int r = 0; r < h; r++)
                    if (rnd() % 100 < 85) w |= 1u << r;
            } else if (style == 1) { /* skyline with a few holes */
                int ch = (int)(rnd() % (h + 1));
                w = ch ? (1u << ch) - 1u : 0;
                if (ch && rnd() % 3 == 0) w &= ~(1u << (rnd() % ch));
            } else { /* near-full rows: one gap per row in a random column */
                w = h ? (1u << h) - 1u : 0;
            }
            b.c[c] = w;
        }
        if (style == 2)
            for (int r = 0; r < h; r++) b.c[rnd() % COLS] &= ~(1u << r);
        /* remove full rows by clearing one cell */
        uint32_t f = ~0u;
        for (int c = 0; c < COLS; c++) f &= b.c[c];
        for (int r = 0; r < 32; r++)
            if (f >> r & 1) b.c[rnd() % COLS] &= ~(1u << r);
        if (valid_board(&b)) return b;
    }
}

static int mode_selftest(int argc, char **argv) {
    long n = 200000;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-n")) n = atol(argv[++i]);
        else if (!strcmp(argv[i], "-r")) RNG = strtoull(argv[++i], NULL, 10) | 1;
    }
    Board *buf = malloc(sizeof(Board) * 8192);
    uint64_t moves = 0, clears[5] = {0}, miss = 0, extra = 0;
    for (long it = 0; it < n; it++) {
        Board b = random_board();
        for (int k = 0; k < NK; k++)
            for (int r = 0; r < NOR[k]; r++)
                for (int c = 0; c + OR[k][r].width <= COLS; c++) {
                    Board a;
                    if (drop(&b, k, r, c, &a) != 0) continue;
                    moves++;
                    clears[(cells(&b) + 4 - cells(&a)) / 10]++;
                    int nc = inv_moves(&a, k, buf, 8192), found = 0;
                    for (int j = 0; j < nc; j++) {
                        if (beq(&buf[j], &b)) found = 1;
                        /* soundness: every inverse board drops back to a with some move of k */
                        int back = 0;
                        for (int r2 = 0; r2 < NOR[k] && !back; r2++)
                            for (int c2 = 0; c2 + OR[k][r2].width <= COLS && !back; c2++) {
                                Board z;
                                if (drop(&buf[j], k, r2, c2, &z) == 0 && beq(&z, &a)) back = 1;
                            }
                        if (!back) extra++;
                    }
                    if (!found) {
                        miss++;
                        if (miss < 5) {
                            fprintf(stderr, "MISS kind %c r %d c %d\n", KIND_NAME[k], r, c);
                            draw_board(stderr, &b);
                        }
                    }
                }
    }
    printf("selftest: %llu moves (clears 0:%llu 1:%llu 2:%llu 3:%llu 4:%llu), missing inverses %llu, unsound %llu\n",
           (unsigned long long)moves, (unsigned long long)clears[0], (unsigned long long)clears[1],
           (unsigned long long)clears[2], (unsigned long long)clears[3], (unsigned long long)clears[4],
           (unsigned long long)miss, (unsigned long long)extra);
    return miss || extra;
}

/* ------------------------------------------------------------------ mode gen */

static int mode_gen(int argc, char **argv) {
    const char *out = NULL, *spec = NULL;
    int even = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-o")) out = argv[++i];
        else if (!strcmp(argv[i], "-e")) even = 1;
        else spec = argv[i];
    }
    if (!out || !spec) die("gen: SPEC -o FILE");
    FILE *fp = fopen(out, "w");
    uint64_t n = 0;
    if (!strcmp(spec, "rows2")) {
        for (uint32_t r0 = 0; r0 < 1023; r0++)
            for (uint32_t r1 = 0; r1 < 1023; r1++) {
                Board b;
                for (int c = 0; c < COLS; c++) b.c[c] = (r0 >> c & 1) | (r1 >> c & 1) << 1;
                Board m = mirror(&b);
                if (bcmp_words(&m, &b) < 0) continue;
                if (even && cells(&b) % 2) continue;
                print_board(fp, &b), fputc('\n', fp), n++;
            }
    } else if (!strncmp(spec, "low:", 4)) {
        int H, K;
        if (sscanf(spec + 4, "%d:%d", &H, &K) != 2) die("gen: low:H:K");
        /* column words of height <= H, with their hole counts */
        uint32_t words[1 << 12];
        int wh[1 << 12], nw = 0;
        for (uint32_t w = 0; w < (1u << H); w++) {
            int hh = col_height(w) - __builtin_popcount(w);
            if (hh <= K) words[nw] = w, wh[nw] = hh, nw++;
        }
        int idx[COLS] = {0};
        for (;;) {
            int hs = 0;
            for (int c = 0; c < COLS; c++) hs += wh[idx[c]];
            if (hs <= K) {
                Board b;
                for (int c = 0; c < COLS; c++) b.c[c] = words[idx[c]];
                Board m = mirror(&b);
                if (valid_board(&b) && bcmp_words(&m, &b) >= 0 && (!even || cells(&b) % 2 == 0))
                    print_board(fp, &b), fputc('\n', fp), n++;
            }
            int c = COLS - 1;
            while (c >= 0 && ++idx[c] == nw) idx[c--] = 0;
            if (c < 0) break;
        }
    } else die("gen: unknown SPEC");
    fclose(fp);
    printf("gen %s: %llu boards\n", spec, (unsigned long long)n);
    return 0;
}

/* ------------------------------------------------------------------ mode graph */

typedef struct {
    const Board *U;
    uint32_t lo, hi;
    uint8_t *done;
    atomic_uint next;
    double deadline;
    uint32_t cap;
    FILE *out;
    pthread_mutex_t mu;
    atomic_ulong ndone, nnon, nedges, ncut, ntime;
} Graph;

static void *graph_worker(void *arg) {
    Graph *g = arg;
    Ctx *x = malloc(sizeof *x);
    ctx_init(x);
    size_t bcap = 1 << 16;
    char *buf = malloc(bcap);
    for (;;) {
        if (now_s() > g->deadline) break;
        uint32_t i = atomic_fetch_add(&g->next, 1);
        if (i >= g->hi) break;
        if (g->done[i - g->lo]) continue;
        double t0 = now_s();
        x->hard_deadline = g->deadline + 30;
        pred_compute(x, &g->U[i], 1, g->cap);
        double dt = now_s() - t0;
        if (x->status == ST_TIME) {
            atomic_fetch_add(&g->ntime, 1);
            continue;
        }
        uint32_t np = x->status == ST_NONEMPTY ? x->W[ALL].n : 0;
        size_t need = (size_t)np * 140 + 256;
        if (need > bcap) bcap = need, buf = realloc(buf, bcap);
        size_t len = 0;
        for (uint32_t k = 0; k < np; k++) {
            const Board *b = &x->W[ALL].b[k];
            len += (size_t)sprintf(buf + len, "e %u %u %u %u %u %u %u %u %u %u %u\n", i, b->c[0], b->c[1], b->c[2],
                                   b->c[3], b->c[4], b->c[5], b->c[6], b->c[7], b->c[8], b->c[9]);
        }
        len += (size_t)sprintf(buf + len, "t %u %c %u %d %u %.0f %d\n", i, x->status, np, x->depth, x->maxw, dt * 1e6,
                               x->pass);
        pthread_mutex_lock(&g->mu);
        fwrite(buf, 1, len, g->out);
        fflush(g->out);
        pthread_mutex_unlock(&g->mu);
        atomic_fetch_add(&g->ndone, 1);
        if (np) atomic_fetch_add(&g->nnon, 1), atomic_fetch_add(&g->nedges, np);
        if (x->status == ST_CUT) atomic_fetch_add(&g->ncut, 1);
    }
    ctx_free(x);
    free(x);
    free(buf);
    return NULL;
}

static int mode_graph(int argc, char **argv) {
    const char *out = NULL;
    int threads = 4;
    double secs = 500;
    uint32_t lo = 0, hi = UINT32_MAX, cap = 2000000;
    int i = 2;
    for (; i < argc && argv[i][0] == '-'; i++) {
        if (!strcmp(argv[i], "-o")) out = argv[++i];
        else if (!strcmp(argv[i], "-t")) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-s")) secs = atof(argv[++i]);
        else if (!strcmp(argv[i], "-l")) lo = (uint32_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "-h")) hi = (uint32_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "-C")) cap = (uint32_t)atol(argv[++i]);
        else die("graph: unknown option");
    }
    if (!out || i >= argc) die("graph: -o EDGES UNIVERSE");
    if (threads < 1 || threads > 4) die("graph: 1 to 4 threads");
    Graph g;
    memset(&g, 0, sizeof g);
    uint32_t nU;
    g.U = read_boards(argv[i], &nU);
    if (hi > nU) hi = nU;
    if (lo > hi) lo = hi;
    g.lo = lo, g.hi = hi;
    g.done = calloc(hi - lo + 1, 1);
    g.cap = cap;
    uint64_t prior = 0;
    FILE *in = fopen(out, "r");
    if (in) {
        char line[512];
        while (fgets(line, sizeof line, in))
            if (line[0] == 't') {
                uint32_t idx = (uint32_t)strtoul(line + 2, NULL, 10);
                if (idx >= lo && idx < hi && !g.done[idx - lo]) g.done[idx - lo] = 1, prior++;
            }
        fclose(in);
    }
    g.out = fopen(out, "a");
    if (!g.out) die("graph: cannot open output");
    atomic_init(&g.next, lo);
    g.deadline = now_s() + secs;
    pthread_mutex_init(&g.mu, NULL);
    double t0 = now_s();
    pthread_t th[4];
    for (int k = 0; k < threads; k++) pthread_create(&th[k], NULL, graph_worker, &g);
    for (int k = 0; k < threads; k++) pthread_join(th[k], NULL);
    fclose(g.out);
    uint64_t left = 0;
    /* count what is still missing in [lo, hi) */
    in = fopen(out, "r");
    memset(g.done, 0, hi - lo + 1);
    char line[512];
    while (fgets(line, sizeof line, in))
        if (line[0] == 't') {
            uint32_t idx = (uint32_t)strtoul(line + 2, NULL, 10);
            if (idx >= lo && idx < hi) g.done[idx - lo] = 1;
        }
    fclose(in);
    for (uint32_t k = lo; k < hi; k++) left += !g.done[k - lo];
    printf("graph [%u,%u): %llu done before, %lu done now (%lu non-empty, %lu edges, %lu cut, %lu stopped by time) in %.1f s; "
           "%llu left%s\n",
           lo, hi, (unsigned long long)prior, atomic_load(&g.ndone), atomic_load(&g.nnon), atomic_load(&g.nedges),
           atomic_load(&g.ncut), atomic_load(&g.ntime), now_s() - t0, (unsigned long long)left, left ? "" : " COMPLETE");
    return 0;
}

/* ------------------------------------------------------------------ graph loading (cycle, pairs) */

typedef struct {
    Board *key;
    uint32_t n, cap, *tab, tmask;
} Index; /* canonical board -> node id */

static uint32_t idx_get(Index *x, const Board *b, int add) {
    if (!x->tab) {
        x->tmask = (1u << 20) - 1;
        x->tab = calloc(x->tmask + 1, 4);
    }
    if ((uint64_t)(x->n + 1) * 2 > (uint64_t)x->tmask + 1) {
        free(x->tab);
        x->tmask = x->tmask * 2 + 1;
        x->tab = calloc(x->tmask + 1, 4);
        for (uint32_t i = 0; i < x->n; i++) {
            uint32_t h = (uint32_t)bhash(&x->key[i], 7) & x->tmask;
            while (x->tab[h]) h = (h + 1) & x->tmask;
            x->tab[h] = i + 1;
        }
    }
    uint32_t h = (uint32_t)bhash(b, 7) & x->tmask;
    while (x->tab[h]) {
        if (beq(&x->key[x->tab[h] - 1], b)) return x->tab[h] - 1;
        h = (h + 1) & x->tmask;
    }
    if (!add) return UINT32_MAX;
    if (x->n == x->cap) x->cap = x->cap ? x->cap * 2 : 1 << 16, x->key = realloc(x->key, sizeof(Board) * x->cap);
    x->key[x->n] = *b;
    x->tab[h] = ++x->n;
    return x->n - 1;
}

typedef struct { uint32_t from, to; } Edge;

typedef struct {
    Board *U;
    uint32_t nU;
    char *status; /* per universe index: 0 not done */
    uint32_t *npred;
    uint8_t *depth;
    Index nodes;
    Edge *e;
    uint64_t ne, ecap;
} G;

static void load_graph(G *g, const char *upath, int nfiles, char **files) {
    memset(g, 0, sizeof *g);
    g->U = read_boards(upath, &g->nU);
    g->status = calloc(g->nU, 1);
    g->npred = calloc(g->nU, 4);
    g->depth = calloc(g->nU, 1);
    for (uint32_t i = 0; i < g->nU; i++) {
        Board c = canon(&g->U[i]);
        idx_get(&g->nodes, &c, 1); /* node id of the universe board i is not i in general */
    }
    for (int f = 0; f < nfiles; f++) {
        FILE *fp = fopen(files[f], "r");
        if (!fp) die("cannot open edges file");
        char line[512];
        while (fgets(line, sizeof line, fp)) {
            if (line[0] == 't') {
                uint32_t idx, np;
                char st;
                int dep;
                if (sscanf(line + 2, "%u %c %u %d", &idx, &st, &np, &dep) != 4 || idx >= g->nU) die("bad t line");
                g->status[idx] = st, g->npred[idx] = np, g->depth[idx] = (uint8_t)dep;
            } else if (line[0] == 'e') {
                char *s = line + 2, *e2;
                uint32_t idx = (uint32_t)strtoul(s, &e2, 10);
                Board b;
                if (!parse_board(e2, &b, NULL) || idx >= g->nU) die("bad e line");
                Board cb = canon(&b), ct = canon(&g->U[idx]);
                uint32_t a = idx_get(&g->nodes, &cb, 1), t = idx_get(&g->nodes, &ct, 1);
                if (g->ne == g->ecap) g->ecap = g->ecap ? g->ecap * 2 : 1 << 16, g->e = realloc(g->e, sizeof(Edge) * g->ecap);
                g->e[g->ne++] = (Edge){a, t};
            }
        }
        fclose(fp);
    }
}

/* ------------------------------------------------------------------ mode cycle */

static int cmp_edge(const void *a, const void *b) {
    const Edge *x = a, *y = b;
    if (x->from != y->from) return x->from < y->from ? -1 : 1;
    return x->to < y->to ? -1 : x->to > y->to;
}

static int mode_cycle(int argc, char **argv) {
    int check = 0, i = 2;
    for (; i < argc && argv[i][0] == '-'; i++) {
        if (!strcmp(argv[i], "-c")) check = 1;
        else die("cycle: unknown option");
    }
    if (argc - i < 2) die("cycle: UNIVERSE EDGES...");
    G g;
    load_graph(&g, argv[i], argc - i - 1, argv + i + 1);
    uint64_t done = 0, nonempty = 0, cut = 0, hist[34] = {0}, dhist[9] = {0};
    uint32_t maxp = 0, maxi = 0;
    for (uint32_t k = 0; k < g.nU; k++) {
        if (!g.status[k]) continue;
        done++;
        if (g.status[k] == ST_CUT) cut++;
        dhist[g.depth[k] <= 8 ? g.depth[k] : 0]++;
        if (g.status[k] == ST_NONEMPTY) {
            nonempty++;
            hist[32 - __builtin_clz(g.npred[k])]++;
            if (g.npred[k] > maxp) maxp = g.npred[k], maxi = k;
        }
    }
    printf("universe %u boards; targets done %llu, non-empty Pred %llu, cut %llu; edges %llu; nodes %u\n", g.nU,
           (unsigned long long)done, (unsigned long long)nonempty, (unsigned long long)cut, (unsigned long long)g.ne,
           g.nodes.n);
    printf("first empty mask size (E targets) / 8 = non-empty:");
    for (int d = 1; d <= 8; d++) printf(" %d:%llu", d, (unsigned long long)dhist[d]);
    printf("\nPred size histogram (log2 buckets [2^(k-1), 2^k)):");
    for (int k = 1; k < 34; k++)
        if (hist[k]) printf(" %d:%llu", k, (unsigned long long)hist[k]);
    printf("\n");
    if (nonempty) {
        printf("largest Pred %u at universe index %u: ", maxp, maxi);
        print_board(stdout, &g.U[maxi]);
        printf("\n");
        draw_board(stdout, &g.U[maxi]);
    }
    /* adjacency, deduplicated */
    qsort(g.e, g.ne, sizeof(Edge), cmp_edge);
    uint64_t m = 0;
    for (uint64_t k = 0; k < g.ne; k++)
        if (!m || g.e[k].from != g.e[m - 1].from || g.e[k].to != g.e[m - 1].to) g.e[m++] = g.e[k];
    g.ne = m;
    uint32_t N = g.nodes.n;
    uint64_t *off = calloc(N + 1, 8);
    for (uint64_t k = 0; k < m; k++) off[g.e[k].from + 1]++;
    for (uint32_t v = 0; v < N; v++) off[v + 1] += off[v];
    uint64_t selfl = 0;
    for (uint64_t k = 0; k < m; k++) selfl += g.e[k].from == g.e[k].to;
    /* Tarjan, iterative */
    uint32_t *index = malloc(4ull * N), *low = malloc(4ull * N), *comp = malloc(4ull * N), *stack = malloc(4ull * N);
    uint64_t *it = malloc(8ull * N);
    uint32_t *cs = malloc(4ull * N);
    uint8_t *on = calloc(N, 1);
    for (uint32_t v = 0; v < N; v++) index[v] = UINT32_MAX;
    uint32_t idxc = 0, sp = 0, ncomp = 0;
    for (uint32_t s = 0; s < N; s++) {
        if (index[s] != UINT32_MAX) continue;
        uint32_t csp = 0;
        cs[csp++] = s;
        index[s] = low[s] = idxc++, stack[sp++] = s, on[s] = 1, it[s] = off[s];
        while (csp) {
            uint32_t v = cs[csp - 1];
            if (it[v] < off[v + 1]) {
                uint32_t w = g.e[it[v]++].to;
                if (index[w] == UINT32_MAX) {
                    index[w] = low[w] = idxc++, stack[sp++] = w, on[w] = 1, it[w] = off[w];
                    cs[csp++] = w;
                } else if (on[w] && index[w] < low[v]) low[v] = index[w];
            } else {
                if (low[v] == index[v]) {
                    uint32_t w;
                    do {
                        w = stack[--sp];
                        on[w] = 0;
                        comp[w] = ncomp;
                    } while (w != v);
                    ncomp++;
                }
                csp--;
                if (csp) {
                    uint32_t u = cs[csp - 1];
                    if (low[v] < low[u]) low[u] = low[v];
                }
            }
        }
    }
    uint32_t *csize = calloc(ncomp, 4);
    for (uint32_t v = 0; v < N; v++) csize[comp[v]]++;
    uint32_t big = 0, nontriv = 0;
    for (uint32_t c = 0; c < ncomp; c++) {
        if (csize[c] > 1) nontriv++;
        if (csize[c] > big) big = csize[c];
    }
    printf("strongly connected parts: %u, with more than one node: %u, largest %u, self loops %llu\n", ncomp, nontriv,
           big, (unsigned long long)selfl);
    /* longest chain (in edges) over the condensation; Tarjan numbers components in reverse topological
     * order (a component's successors have smaller numbers) */
    uint32_t *best = calloc(ncomp, 4), *nextc = malloc(4ull * ncomp);
    uint32_t *rep = malloc(4ull * ncomp);
    for (uint32_t c = 0; c < ncomp; c++) nextc[c] = UINT32_MAX;
    uint32_t **members = NULL;
    (void)members;
    for (uint32_t v = 0; v < N; v++) rep[comp[v]] = v;
    /* process components in increasing number = successors first */
    uint32_t *order = malloc(4ull * N);
    {
        uint32_t *cnt = calloc(ncomp + 1, 4);
        for (uint32_t v = 0; v < N; v++) cnt[comp[v] + 1]++;
        for (uint32_t c = 0; c < ncomp; c++) cnt[c + 1] += cnt[c];
        for (uint32_t v = 0; v < N; v++) order[cnt[comp[v]]++] = v;
        free(cnt);
    }
    for (uint32_t k = 0; k < N; k++) {
        uint32_t v = order[k];
        for (uint64_t e = off[v]; e < off[v + 1]; e++) {
            uint32_t w = g.e[e].to;
            if (comp[w] == comp[v]) continue;
            if (best[comp[w]] + 1 > best[comp[v]]) best[comp[v]] = best[comp[w]] + 1, nextc[comp[v]] = w;
        }
    }
    uint32_t lc = 0, lcs = 0;
    for (uint32_t c = 0; c < ncomp; c++)
        if (best[c] > lc) lc = best[c], lcs = c;
    printf("longest forced chain (edges between strongly connected parts): %u\n", lc);
    if (lc) {
        uint32_t c = lcs;
        int step = 0;
        while (c != UINT32_MAX && step <= (int)lc) {
            uint32_t v = rep[c];
            printf("  chain[%d] cells %d holes %d: ", step, cells(&g.nodes.key[v]), holes(&g.nodes.key[v]));
            print_board(stdout, &g.nodes.key[v]);
            printf("\n");
            uint32_t w = nextc[c];
            c = w == UINT32_MAX ? UINT32_MAX : comp[w];
            step++;
        }
    }
    int rc = 0;
    if (nontriv || selfl) {
        printf("CYCLES FOUND\n");
        for (uint32_t c = 0; c < ncomp; c++) {
            if (csize[c] < 2) continue;
            printf("part %u, %u nodes:\n", c, csize[c]);
            uint32_t shown = 0;
            for (uint32_t v = 0; v < N && shown < 50; v++)
                if (comp[v] == c) {
                    printf("  ");
                    print_board(stdout, &g.nodes.key[v]);
                    printf("  cells %d holes %d\n", cells(&g.nodes.key[v]), holes(&g.nodes.key[v]));
                    shown++;
                }
            if (check) {
                /* every edge inside the part, checked forward against the target and its mirror */
                uint64_t ok = 0, bad = 0;
                for (uint32_t v = 0; v < N; v++) {
                    if (comp[v] != c) continue;
                    for (uint64_t e = off[v]; e < off[v + 1]; e++) {
                        uint32_t w = g.e[e].to;
                        if (comp[w] != c) continue;
                        Board T2[2] = {g.nodes.key[w], mirror(&g.nodes.key[w])};
                        Fwd f;
                        fwd_init(&f, T2, 2);
                        if (fwd_win(&f, &g.nodes.key[v], ALL)) ok++;
                        else bad++;
                        fwd_free(&f);
                    }
                }
                printf("  forward check of the part's edges: %llu confirmed, %llu refuted\n", (unsigned long long)ok,
                       (unsigned long long)bad);
                if (bad) rc = 1;
            }
        }
    } else printf("NO CYCLE\n");
    return rc;
}

/* ------------------------------------------------------------------ mode pairs */

typedef struct {
    Board *t;      /* targets */
    uint32_t n;
    int V;
    double deadline;
    atomic_uint next;
    FILE *out;
    pthread_mutex_t mu;
    uint64_t seed;
} Pairs;

static void *pairs_worker(void *arg) {
    Pairs *P = arg;
    Ctx *x = malloc(sizeof *x);
    ctx_init(x);
    for (;;) {
        if (now_s() > P->deadline) break;
        uint32_t i = atomic_fetch_add(&P->next, 1);
        if (i >= P->n) break;
        Board t = P->t[i];
        uint64_t s = P->seed ^ (i * 0x9E3779B97F4A7C15ull);
        pred_compute(x, &t, 1, 2000000);
        uint32_t single = x->status == ST_NONEMPTY ? x->W[ALL].n : 0;
        char st0 = (char)x->status;
        int h = bheight(&t) + 1;
        if (h > 19) h = 19;
        for (int v = 0; v < P->V; v++) {
            /* variant: move one or two cells (remove a filled cell, add an empty cell), keeping
             * the board valid; the cell count stays equal (a pair can share a start only then) */
            Board u;
            int moves = 1 + (v % 2), tries = 0;
            for (;;) {
                u = t;
                for (int mv = 0; mv < moves; mv++) {
                    for (int z = 0; z < 100; z++) {
                        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
                        int c = (int)(s % COLS), r = (int)((s >> 8) % (uint64_t)h);
                        if (u.c[c] >> r & 1) { u.c[c] &= ~(1u << r); break; }
                    }
                    for (int z = 0; z < 100; z++) {
                        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
                        int c = (int)(s % COLS), r = (int)((s >> 8) % (uint64_t)h);
                        if (!(u.c[c] >> r & 1)) { u.c[c] |= 1u << r; break; }
                    }
                }
                if (valid_board(&u) && !beq(&u, &t) && cells(&u) == cells(&t)) break;
                if (++tries > 1000) break;
            }
            if (tries > 1000) continue;
            pred_compute(x, &u, 1, 2000000);
            uint32_t su = x->status == ST_NONEMPTY ? x->W[ALL].n : 0;
            char stu = (char)x->status;
            Board T2[2] = {t, u};
            pred_compute(x, T2, 2, 2000000);
            uint32_t sp = x->status == ST_NONEMPTY ? x->W[ALL].n : 0;
            char stp = (char)x->status;
            /* boards forced onto the pair but onto neither single board */
            pthread_mutex_lock(&P->mu);
            fprintf(P->out, "p %u %d %c %u %c %u %c %u ", i, moves * 2, st0, single, stu, su, stp, sp);
            print_board(P->out, &t);
            fputs(" | ", P->out);
            print_board(P->out, &u);
            fputc('\n', P->out);
            fflush(P->out);
            pthread_mutex_unlock(&P->mu);
        }
    }
    ctx_free(x);
    free(x);
    return NULL;
}

static int mode_pairs(int argc, char **argv) {
    const char *out = NULL;
    int n = 100, V = 10, threads = 4;
    double secs = 500;
    uint64_t seed = 1;
    int i = 2;
    for (; i < argc && argv[i][0] == '-'; i++) {
        if (!strcmp(argv[i], "-o")) out = argv[++i];
        else if (!strcmp(argv[i], "-n")) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-v")) V = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r")) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "-s")) secs = atof(argv[++i]);
        else if (!strcmp(argv[i], "-t")) threads = atoi(argv[++i]);
        else die("pairs: unknown option");
    }
    if (!out || argc - i < 2 || threads < 1 || threads > 4) die("pairs: -o OUT UNIVERSE EDGES...");
    G g;
    load_graph(&g, argv[i], argc - i - 1, argv + i + 1);
    /* group A: n targets with non-empty Pred, or else whose W sets stayed non-empty longest (first
     * empty mask of size >= 6); group B: n targets whose sets died at a mask of size <= 5. Even cell
     * counts only; spread by a stride over the universe. */
    uint32_t nn = 0, ne = 0;
    for (uint32_t k = 0; k < g.nU; k++) {
        if (!g.status[k] || cells(&g.U[k]) % 2) continue;
        int rich = g.status[k] == ST_NONEMPTY || (g.status[k] == ST_EMPTY && g.depth[k] >= 6);
        nn += rich, ne += !rich && g.status[k] == ST_EMPTY;
    }
    Pairs P;
    memset(&P, 0, sizeof P);
    P.t = malloc(sizeof(Board) * 2 * (size_t)n);
    uint32_t sn = nn > (uint32_t)n ? nn / (uint32_t)n : 1, se = ne > (uint32_t)n ? ne / (uint32_t)n : 1;
    uint32_t cn = 0, ce = 0, a = 0, b = 0;
    for (uint32_t k = 0; k < g.nU; k++) {
        if (!g.status[k] || cells(&g.U[k]) % 2) continue;
        int rich = g.status[k] == ST_NONEMPTY || (g.status[k] == ST_EMPTY && g.depth[k] >= 6);
        if (rich && a++ % sn == 0 && cn < (uint32_t)n) P.t[P.n++] = g.U[k], cn++;
    }
    for (uint32_t k = 0; k < g.nU; k++) {
        if (!g.status[k] || cells(&g.U[k]) % 2) continue;
        int rich = g.status[k] == ST_NONEMPTY || (g.status[k] == ST_EMPTY && g.depth[k] >= 6);
        if (!rich && g.status[k] == ST_EMPTY && b++ % se == 0 && ce < (uint32_t)n) P.t[P.n++] = g.U[k], ce++;
    }
    printf("pairs: group A %u targets (of %u: non-empty Pred or sets alive to size 6), group B %u (of %u), %d variants each\n",
           cn, nn, ce, ne, V);
    P.V = V, P.seed = seed, P.deadline = now_s() + secs;
    P.out = fopen(out, "a");
    pthread_mutex_init(&P.mu, NULL);
    atomic_init(&P.next, 0);
    pthread_t th[4];
    for (int k = 0; k < threads; k++) pthread_create(&th[k], NULL, pairs_worker, &P);
    for (int k = 0; k < threads; k++) pthread_join(th[k], NULL);
    fclose(P.out);
    printf("pairs: stopped at target %u of %u\n", atomic_load(&P.next) > P.n ? P.n : atomic_load(&P.next), P.n);
    return 0;
}

/* ------------------------------------------------------------------ mode back (oneback) */

typedef struct {
    const Board *U;
    uint32_t n;
    uint8_t *done;
    atomic_uint next;
    double deadline, per_target;
    uint32_t cap;
    FILE *out;
    pthread_mutex_t mu;
    atomic_ulong ndone, nnon, nedges, ncut, ntime;
} Back;

static void *back_worker(void *arg) {
    Back *g = arg;
    Ctx *x = malloc(sizeof *x);
    ctx_init(x);
    size_t bcap = 1 << 16;
    char *buf = malloc(bcap);
    for (;;) {
        if (now_s() > g->deadline) break;
        uint32_t i = atomic_fetch_add(&g->next, 1);
        if (i >= g->n) break;
        if (g->done[i]) continue;
        Board T[2];
        T[0] = g->U[i];
        T[1] = mirror(&T[0]);
        int nT = beq(&T[0], &T[1]) ? 1 : 2;
        double t0 = now_s();
        double hd = t0 + g->per_target;
        x->hard_deadline = hd < g->deadline + 30 ? hd : g->deadline + 30;
        pred_compute(x, T, nT, g->cap);
        double dt = now_s() - t0;
        int timed = x->status == ST_TIME;
        if (timed && now_s() < hd - 1) { /* stopped by the global limit: leave it for resume */
            atomic_fetch_add(&g->ntime, 1);
            continue;
        }
        uint32_t np = 0;
        size_t len = 0;
        if (x->status == ST_NONEMPTY) {
            const BSet *P = &x->W[ALL];
            size_t need = (size_t)P->n * 140 + 256;
            if (need > bcap) bcap = need, buf = realloc(buf, bcap);
            for (uint32_t k = 0; k < P->n; k++) {
                const Board *b = &P->b[k];
                Board c = canon(b);
                if (!beq(&c, b)) continue;
                np++;
                len += (size_t)sprintf(buf + len, "e %u %u %u %u %u %u %u %u %u %u %u\n", i, b->c[0], b->c[1],
                                       b->c[2], b->c[3], b->c[4], b->c[5], b->c[6], b->c[7], b->c[8], b->c[9]);
            }
        }
        if (len + 256 > bcap) bcap = len + 256, buf = realloc(buf, bcap);
        len += (size_t)sprintf(buf + len, "t %u %c %u %d %u %.0f %d %d %d\n", i, x->status, np, x->depth, x->maxw,
                               dt * 1e6, x->pass, cells(&T[0]), holes(&T[0]));
        pthread_mutex_lock(&g->mu);
        fwrite(buf, 1, len, g->out);
        fflush(g->out);
        pthread_mutex_unlock(&g->mu);
        atomic_fetch_add(&g->ndone, 1);
        if (np) atomic_fetch_add(&g->nnon, 1), atomic_fetch_add(&g->nedges, np);
        if (x->status == ST_CUT) atomic_fetch_add(&g->ncut, 1);
        if (timed) atomic_fetch_add(&g->ntime, 1);
    }
    ctx_free(x);
    free(x);
    free(buf);
    return NULL;
}

static int mode_back(int argc, char **argv) {
    const char *out = NULL;
    int threads = 4;
    double secs = 500, per = 120;
    uint32_t cap = 2000000;
    int i = 2;
    for (; i < argc && argv[i][0] == '-'; i++) {
        if (!strcmp(argv[i], "-o")) out = argv[++i];
        else if (!strcmp(argv[i], "-t")) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-s")) secs = atof(argv[++i]);
        else if (!strcmp(argv[i], "-T")) per = atof(argv[++i]);
        else if (!strcmp(argv[i], "-C")) cap = (uint32_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "-M")) CELL_CAP = atoi(argv[++i]);
        else die("back: unknown option");
    }
    if (!out || i >= argc) die("back: -o EDGES TARGETS");
    if (threads < 1 || threads > 4) die("back: 1 to 4 threads");
    Back g;
    memset(&g, 0, sizeof g);
    g.U = read_boards(argv[i], &g.n);
    g.done = calloc(g.n + 1, 1);
    g.cap = cap, g.per_target = per;
    uint64_t prior = 0;
    FILE *in = fopen(out, "r");
    char line[512];
    if (in) {
        while (fgets(line, sizeof line, in))
            if (line[0] == 't') {
                uint32_t idx = (uint32_t)strtoul(line + 2, NULL, 10);
                if (idx < g.n && !g.done[idx]) g.done[idx] = 1, prior++;
            }
        fclose(in);
    }
    g.out = fopen(out, "a");
    if (!g.out) die("back: cannot open output");
    atomic_init(&g.next, 0);
    g.deadline = now_s() + secs;
    pthread_mutex_init(&g.mu, NULL);
    double t0 = now_s();
    pthread_t th[4];
    for (int k = 0; k < threads; k++) pthread_create(&th[k], NULL, back_worker, &g);
    for (int k = 0; k < threads; k++) pthread_join(th[k], NULL);
    fclose(g.out);
    uint64_t left = g.n - prior - atomic_load(&g.ndone);
    printf("back: %u targets, %llu done before, %lu done now (%lu non-empty, %lu edges, %lu cut, %lu timed out) in %.1f s; "
           "%llu left%s\n",
           g.n, (unsigned long long)prior, atomic_load(&g.ndone), atomic_load(&g.nnon), atomic_load(&g.nedges),
           atomic_load(&g.ncut), atomic_load(&g.ntime), now_s() - t0, (unsigned long long)left,
           left ? "" : " COMPLETE");
    return 0;
}

/* ------------------------------------------------------------------ main */

int main(int argc, char **argv) {
    build_pieces();
    build_mask_order();
    NO_SKIP = getenv("FUNNEL_NOSKIP") && atoi(getenv("FUNNEL_NOSKIP"));
    if (getenv("FUNNEL_K")) {
        char *s = getenv("FUNNEL_K"), *e;
        NPASS = 0;
        while (*s && NPASS < 7) {
            PASS_K[NPASS++] = (uint32_t)strtoul(s, &e, 10);
            s = *e ? e + 1 : e;
        }
        PASS_K[NPASS++] = UINT32_MAX;
    }
    if (argc < 2) die("usage: oneback back|pred|gen|graph|cycle|pairs|selftest|fcmp ...");
    if (!strcmp(argv[1], "pred")) return mode_pred(argc, argv);
    if (!strcmp(argv[1], "back")) return mode_back(argc, argv);
    if (!strcmp(argv[1], "gen")) return mode_gen(argc, argv);
    if (!strcmp(argv[1], "graph")) return mode_graph(argc, argv);
    if (!strcmp(argv[1], "cycle")) return mode_cycle(argc, argv);
    if (!strcmp(argv[1], "pairs")) return mode_pairs(argc, argv);
    if (!strcmp(argv[1], "selftest")) return mode_selftest(argc, argv);
    if (!strcmp(argv[1], "fcmp")) return mode_fcmp(argc, argv);
    die("unknown mode");
    return 2;
}
