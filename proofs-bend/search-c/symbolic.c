/* symbolic.c: the exact safe set of the row-capped bag game, computed with BDDs.
 *
 * Build (from the repository root):
 *   mkdir -p artifacts/w1/bin
 *   cc -O3 -march=native -std=c11 -pthread proofs-bend/search-c/symbolic.c -o artifacts/w1/bin/symbolic
 *
 * Run:
 *   symbolic run   -H ROWS [-W COLS] [-k MASK] [-O ORDER] [-P PERM] [-X 0|1|2] [-M GIB] [-s SECONDS] [-i ITERS] [-v]
 *                  [-j JOBS] [-U 0|1|2] [-S 0|1] [-R 0|1] [-K 0|1] -o OUTDIR
 *   symbolic check [-H ROWS -W COLS | -n LO-HI] [-k MASK] [-O ORDER] [-P PERM] [-M GIB] [-r TRIALS] [-v]
 *   symbolic run -T 1 -H ROWS [-j JOBS] [-M GIB] [-s SECONDS] [-v] -o OUTDIR      (partitioned, see below)
 *   symbolic check -T 1 [...]                    (the partitioned step against enumeration)
 *   symbolic split -H ROWS [-O ORDER] [-P PERM] -q K1,K2 [-c ROW] [-r SAMPLES] -o FILE   (measure parts)
 *   symbolic cmp -H ROWS -o FILE_A FILE_B        (two sets, whole or parts files, compared part by part)
 *   symbolic upgrade -H ROWS FILE...             (rewrite SYMPARTS1 files as SYMPARTS2)
 *   symbolic export -o FILE [-n LIMIT] PARTS     (every board of a parts file, ten columns per line)
 *   symbolic extract -H ROWS -k MASK -o DIR [-b "c0 .. c9"] [-m count|worst] [-x 0|1|2] PARTS
 *                                                (a closed family and its table, see "export and extract")
 *   symbolic prune -H ROWS -k MASK [-t THREADS] [-s SECONDS] [-M GIB] [-y 0|1] [-l ROUNDS] [-e 0|1] -o DIR
 *                  (UNIVERSE.txt | -u rows:B | -u sky:B[,even])
 *                  [-n N -r SEED]               (explicit greatest fixed point over a board list, see "prune")
 *   symbolic close -H ROWS -k MASK -u PRED [-b "c0 .. c9"] [-m count|worst|first] [-x 0|1|2] [-y 0|1] [-s SECONDS]
 *                  [-M GIB] [-v] -o DIR          (exact root-directed closure inside a predicate universe, see "close")
 *   symbolic funnel -H ROWS -k MASK -o DIR [-t THREADS] [-s SECONDS] [-M GIB] [-i ITERS] [-n CHUNK] [-v] UNIVERSE.txt
 *                  (a small closed family grown from the empty board inside a closed list, see "funnel")
 *   symbolic share -H ROWS -k MASK -o DIR [-s SECONDS] [-M GIB] FAMILY.txt
 *                  (states and edges of one shared memoryless certificate for a closed family, see "share")
 *
 *   Partitioned mode (-T 1, row order top only). Every set is kept as its parts by the top-row
 *   pattern (see "partitioned sets" below) in a SYMPARTS2 file; a worker computes one subset
 *   W(S) key by key, reading the few target parts each key needs through an LRU cache (a third
 *   of its memory share), and appends each finished part to OUTDIR/work_<i>/W_<S>.parts.tmp,
 *   flushed per key, so a cut resumes at the next key of the subset. Whole .bdd files (older runs)
 *   are converted to parts when first needed. -M is the resident-memory cap of the whole run:
 *   N workers get -M / N each; every process checks its resident size (task_info) at safe points,
 *   drops its part cache and collects near the cap, and stops with a memory CUT above it. The
 *   node table is reserved once (no realloc copy), which removed the resident overshoot.
 *
 *   -b ROWS (run, and check with -W and -H): bag-boundary boards must lie below row ROWS, boards inside a bag may
 *   use all H rows (see build_valid). Use a separate OUTDIR for each -b value.
 *   -H rows of the cap; -W columns (default 10; narrower only for checks and experiments);
 *   -k bag kinds (default 127, the 7-bag); -M memory cap in GiB (default 8: node table, unique
 *   table, computed cache and memo tables; the run stops with a CUT line before passing it);
 *   -s wall limit in seconds (CUT line); -i iteration limit (CUT line); -v per-layer statistics
 *   on stderr (sizes, timings, the slowest Pre; -v -v also one line per Pre); -o output
 *   directory (resume state).
 *   -O variable order: top (default: row-major, row H-1 at the root), bottom (row-major, floor
 *   at the root), ctop / cbottom (column-major, top or floor first within a column); -P PERM
 *   the order of the columns inside a row (or of the column blocks), e.g. 0918273645.
 *   -X Pre construction: 1 (default) per case, 0 n-ary over all cases of the piece, 2 n-ary per
 *   move then a balanced OR (all three exact; check compares each with enumeration).
 *   -j N: N worker processes per layer (fork). The parent frees its BDD for the layer; every
 *   worker builds a fresh one with cap -M / N, loads the files it needs (B_i, the previous
 *   layer's W_<S>), takes units from a shared counter and writes each result atomically. -M is
 *   therefore the cap of the whole run (N workers of -M / N each; the parent holds nothing).
 *   A worker cut by -s or its memory share exits 3 or 4; when all have exited the parent prints
 *   the CUT line; finished files stay. -U unit: 0 a subset W(S); 1 pairs: every Pre_p(W(S - p))
 *   is a unit (file P_<S>_<p>.bdd), then the AND of each subset; 2 (default) pairs only in a
 *   layer with fewer than 2 N subsets left (the late layers 6 and 7), subsets otherwise.
 *   -S 1 starts each W_{i+1}(S) from W_i(S) (exact: the sets decrease; keeps work_<i>);
 *   -R 1 conjoins each move's union with the running AND before the union across moves; both
 *   exact, both measured without gain (see the doc). -K 1 keeps every work directory.
 *   Every unit appends a line to OUTDIR/subsets.log (iteration, layer, subset, piece for a
 *   pair, seconds, nodes, worker, peak RSS).
 *
 * The game. The engine is the one of lattice.c (copied below from its engine
 * section: boards are column words, bit 0 is the floor; a placement is a
 * rotation and a column, the piece hard-drops onto the column tops, full rows
 * are removed, and the move loses when any cell is left at row 20 or above).
 * The capped game replaces 20 by H (and, for the checks only, 10 columns by
 * W): `play_gen` is lattice.c's `play` with exactly those two constants made
 * parameters, and `check` first confirms play_gen(W=10, H=20) == play on a
 * million random placements. A move that keeps every cell below row H is a
 * move of the real game whose result is also below row H, so a set closed in
 * the capped game is closed in the real game.
 *
 *   Board: W columns by H rows (cells (r, c), r = 0 the floor), no full row.
 *   State: (board, S), S a nonempty subset of the kinds of MASK still in the
 *     bag (O=1 I=2 S=4 Z=8 T=16 L=32 J=64, MASK default 127); after the last
 *     kind of the bag is placed the bag refills to MASK.
 *   Safe set: the largest X with X(b, S) implying that for every p in S some
 *     legal non-losing placement of p on b gives b' with X(b', S - p), where
 *     S - p = {} is read as MASK.
 *   Iteration on bag boundaries: B_0 = all boards; B_{i+1} = W(MASK) where
 *     W({}) = B_i and W(S) = AND over p in S of Pre_p(W(S - p)), computed
 *     layer by layer (subsets of size k from those of size k - 1). B_i is
 *     decreasing and stops at the greatest fixed point B, the boards b with
 *     (b, MASK) safe; W(S) computed from B gives the whole safe set. The run
 *     stops when B_{i+1} = B_i (equal BDD nodes; canonical, so equal sets).
 *
 * Pre_p(T), exact construction. For a rotation, a column, a landing row y of
 * the 4x4 window bottom and a set R of piece rows completed by the piece, the
 * pre-board must satisfy a cube (every cell of a piece column at or above the
 * piece's lowest cell in that column empty; every non-piece cell of a row of
 * R full) and a support disjunction (y + gap_k = 0 for some piece column k,
 * that is the floor, or the cell under the piece's lowest cell in some column
 * filled). Together these say exactly that the engine's drop lands at y and
 * completes at least the rows of R. The post-board is the pre-board with the
 * four piece cells set, rows R removed and the rows above moved down; a case
 * whose post-board has a cell at row >= H loses and is skipped. T composed
 * with this is a substitution of T's variables: post cell (i, c) becomes the
 * constant 1 (piece cell), the constant 0 (source row >= H) or the cube value
 * (source cell fixed by the cube), or else the pre variable (src(i), c), where
 * src is the increasing list of rows not in R. That renaming is strictly
 * increasing in any row-major order (rows ascending or descending, the same
 * column order in every row), so one recursive pass (`rec`) builds
 * cube AND T(post) directly; the support disjunction is then conjoined and
 * the cases are ORed in a balanced tree. Rows of the piece that become full
 * but are not in R are not excluded in the case condition: such a case maps
 * to a post-board with a full row, which is outside T because every target
 * set is a subset of the valid boards (B_0 is, and Pre_p(T) is when T is: a
 * full row of the pre-board is never a piece row, so it survives to the
 * post-board). B_{i+1} is still intersected with the valid boards.
 * Why this construction: every variable order above makes the renaming increasing, so a
 * case is one memoised pass; with the default top-first order every variable below the piece
 * maps to itself, `rec` returns T's own subgraph there at once, and a case costs only the part
 * of T at and above the piece. The cases of a move are ORed first (their landing rows exclude
 * each other), then the moves in a balanced tree. Two alternatives are in the file (-X 0, -X 2):
 * an n-ary recursion that carries the set of live (case, T node, cube position, pending support)
 * branches and conjoins the running AND of W(S) on the fly, building no per-case BDDs. It is
 * faster at H = 3 (26 s against 41 s for the first bag) and slower at H = 4 (layer 3: 62 s
 * against 36 s), where its branch sets average 14 and it makes 2.5 memo entries per result node.
 *
 * Output. One line per iteration:
 *   ITER i nodes=<BDD nodes of B_i> boards=<exact |B_i|> peak_live=<most
 *   nodes reachable from roots at any collection> peak_alloc=<most nodes
 *   allocated (live plus uncollected)> secs=<since start> root=in|out
 * (root = the empty board; B_0 is all valid boards) and at the end
 *   SAFE_RESULT H=<H> EMPTY|NONEMPTY root=<in|out> iterations=<n> W=.. K=..
 * or, when the memory cap (-M, default 8 GiB, hard stop) or the wall limit
 * (-s) stops it,
 *   SAFE_RESULT H=<H> CUT reason=<memory|time|iterations> iterations=<n>: a
 *   cut proves nothing.
 * EMPTY means no board of at most H rows survives forever in the capped game
 * (exact); NONEMPTY root=in means the empty board's whole safe set at the cap
 * H exists and is a closed family of the real game. B_i is written to
 * OUTDIR/B_<i>.bdd after each iteration (node list with (row, column)
 * labels, any variable order can reload it), and inside an iteration every W(S) is written
 * to OUTDIR/work_<i+1>/W_<S>.bdd as it is finished (the files of a layer are removed once the
 * next layer is complete, the directory once B_<i+1> is written). A rerun with the same -H,
 * -W, -k and OUTDIR resumes from the latest B_i and the finished subsets of the running
 * iteration, so the work lost to a cut is at most one W(S). (Checked: a sub-bag run cut 142
 * times wrote byte-identical B_i files to an uninterrupted run.)
 *
 * check: for each configuration (default: a suite of 21, 10x2, 4x4, 5x4, 6x3 and 4x5 boards,
 * the 7-bag and sub-bags, all four orders, permuted columns; or the one given by -W and -H) it
 * enumerates every board explicitly with play_gen, runs the explicit iteration and the symbolic
 * one side by side (default construction; -n LO-HI runs suite entries LO..HI only), and requires equal counts and equal membership of
 * every board at every iteration up to the fixed point; on -r random target sets T (and a
 * random accumulator) it compares Pre_p(T) of every piece from all three constructions with
 * the explicit one. Prints CHECK_OK or CHECK_FAIL with the first differing board.
 *
 * The BDD package (unique table, computed cache, mark and
 * sweep collection at safe points between cases, substitution pass, exact
 * 128-bit model count) is in this file; no library.
 */
#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE
#include <dirent.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <mach/mach.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef unsigned __int128 u128;

/* ------------------------------------------------------------------ engine (copied from lattice.c) */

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

/* G.play_shape on a live board (lattice.c `play`, verbatim). */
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

/* `play` with the width 10 and the loss row 20 made parameters (nothing else changed). */
static int play_gen(const Board *in, int piece, int rot, int column, Board *out, int *lines, int W, int H) {
    const Shape *s = &SHAPES[piece][rot];
    if (column > W - s->width) return OUT_INVALID;
    uint32_t win[4];
    for (int k = 0; k < 4; k++) win[k] = column + k < W ? in->c[column + k] : 0;
    int shift = 32;
    for (int k = 0; k < 4; k++) {
        int d = distance(s->w[k], win[k]);
        if (d < shift) shift = d;
    }
    Board b = *in;
    for (int k = 0; k < 4; k++)
        if (column + k < W) b.c[column + k] = win[k] | ((s->w[k] & 0xF0000000u) >> shift);
    uint32_t mask = b.c[0];
    for (int k = 1; k < W; k++) mask &= b.c[k];
    int count = 0;
    for (int fuel = 4; fuel > 0 && mask != 0; fuel--) {
        uint32_t keep = (1u << __builtin_ctz(mask)) - 1u;
        mask = collapse_col(mask, keep);
        for (int k = 0; k < W; k++) b.c[k] = collapse_col(b.c[k], keep);
        count++;
    }
    uint32_t any = 0;
    for (int k = 0; k < W; k++) any |= b.c[k];
    if (any >> H) return OUT_TOPOUT;
    *out = b;
    *lines = count;
    return OUT_PLAYED;
}

static uint32_t xs_next(uint32_t *x) {
    uint32_t v = *x;
    v ^= v << 13;
    v ^= v >> 17;
    v ^= v << 5;
    *x = v;
    return v;
}

/* ------------------------------------------------------------------ configuration */

static int W = 10, H = 0, NV = 0, ORDER_TOP = 1, ORDER_COL = 0, VERBOSE = 0;
static uint32_t KINDS = 127;
static int COLPOS[10];          /* position of column c inside a row block */
static int LEVEL[32][10];       /* (row, column) -> BDD level */
static int LROW[320], LCOL[320]; /* level -> (row, column) */
static double T0, WALL = 1e18;
static size_t MEMCAP = (size_t)8 << 30;
static int CUR_ITER = 0;
static const char *OUTDIR; /* run mode output directory (defined with the run code) */
static char COLSPEC[16] = "";

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static const char *order_name(void) {
    return ORDER_COL ? (ORDER_TOP ? "ctop" : "cbottom") : (ORDER_TOP ? "top" : "bottom");
}

static void set_order(void) {
    NV = W * H;
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++) {
            int rr = ORDER_TOP ? (H - 1 - r) : r;
            int lv = ORDER_COL ? COLPOS[c] * H + rr : rr * W + COLPOS[c];
            LEVEL[r][c] = lv;
            LROW[lv] = r;
            LCOL[lv] = c;
        }
}

static int IS_CHILD_CUT = 0;
static void cut(const char *reason) {
    if (IS_CHILD_CUT) {
        fprintf(stderr, "  worker %d: CUT reason=%s\n", IS_CHILD_CUT, reason);
        _exit(strcmp(reason, "time") == 0 ? 3 : 4);
    }
    printf("SAFE_RESULT H=%d CUT reason=%s iterations=%d W=%d K=%u (a cut proves nothing)\n", H, reason, CUR_ITER, W,
           KINDS);
    fflush(stdout);
    exit(3);
}

/* ------------------------------------------------------------------ BDD package */

typedef struct { uint32_t var, lo, hi, next; } Node;
typedef struct { uint32_t a, b, c, r; } CEnt;

#define FREEV 0x7FFFFFFFu
#define MARKB 0x80000000u
static Node *ND;
static uint32_t ncap, ntop, nfree, freelist, nlive_peak, nalloc_peak;
static uint32_t *BK;
static uint32_t nbk;
static CEnt *CC;
static uint32_t ncc;
static uint32_t *ROOTS;
static uint32_t nroots, rootcap;
static uint32_t *XR; /* extra roots: part tables and the part cache */
static size_t nxr;
/* Fixed global roots (marked by every collection; 0 is the harmless default). */
#define NGR 1024
static uint32_t GR[NGR];
enum { GR_B = 0, GR_VALID = 1, GR_PREV = 2, GR_CUR = 130, GR_DED = 258, GR_ACC = 1000, GR_P = 1001, GR_T0 = 1002, GR_T1 = 1003, GR_A = 1004 };
static uint64_t ngc;

static inline uint32_t nused(void) { return ntop - nfree; }

static size_t mem_bytes(uint32_t nc, uint32_t nb, uint32_t cc) {
    return (size_t)nc * sizeof(Node) + (size_t)nb * 4 + (size_t)cc * sizeof(CEnt);
}

static inline uint32_t hash3(uint32_t a, uint32_t b, uint32_t c) {
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull ^ (uint64_t)b * 0xC2B2AE3D27D4EB4Full ^
                 (uint64_t)c * 0x165667B19E3779F9ull;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return (uint32_t)h;
}

static void rehash(void) {
    memset(BK, 0, (size_t)nbk * 4);
    for (uint32_t i = 2; i < ntop; i++) {
        if (ND[i].var == FREEV) continue;
        uint32_t h = hash3(ND[i].var, ND[i].lo, ND[i].hi) & (nbk - 1);
        ND[i].next = BK[h];
        BK[h] = i;
    }
}

static void bdd_free(void) {
    free(ND);
    free(BK);
    free(CC);
    free(ROOTS);
    ND = NULL, BK = NULL, CC = NULL, ROOTS = NULL;
}

/* The node array is reserved once for the largest table the cap allows (pages are committed only
 * when touched), so growing never copies it: a realloc copy held the old and the new array at
 * once, about 1.5x the table in resident memory. */
static uint32_t NDMAX;
static void bdd_init(void) {
    bdd_free();
    ncap = 1u << 22;
    nbk = 1u << 22;
    ncc = 1u << 21;
    {
        size_t m = MEMCAP / (sizeof(Node) + 4 + 4);
        if (m > 0x7FFFFFF0u) m = 0x7FFFFFF0u;
        if (m < ncap) m = ncap;
        NDMAX = (uint32_t)m;
    }
    ND = malloc((size_t)NDMAX * sizeof(Node));
    BK = calloc(nbk, 4);
    CC = calloc(ncc, sizeof(CEnt));
    rootcap = 1024;
    ROOTS = malloc(rootcap * 4);
    if (!ND || !BK || !CC || !ROOTS) cut("memory");
    for (uint32_t i = 0; i < ncc; i++) CC[i].c = 0xFFFFFFFFu;
    ND[0] = (Node){(uint32_t)NV, 0, 0, 0};
    ND[1] = (Node){(uint32_t)NV, 1, 1, 0};
    memset(GR, 0, sizeof GR);
    ntop = 2, nfree = 0, freelist = 0, nroots = 0, nlive_peak = 2, nalloc_peak = 2, ngc = 0;
}

static void cache_clear(void) {
    for (uint32_t i = 0; i < ncc; i++) CC[i].c = 0xFFFFFFFFu;
}

static void grow(void) {
    uint32_t nc = ncap * 2;
    if (nc < ncap || nc > 0x7FFFFFF0u) cut("memory");
    uint32_t nb = nbk, cc = ncc;
    while (nb < nc) nb <<= 1;
    while (cc < nc / 4 && cc < (1u << 26)) cc <<= 1;
    if (mem_bytes(nc, nb, cc) > MEMCAP || nc > NDMAX) cut("memory");
    ncap = nc;
    if (nb != nbk) {
        free(BK);
        BK = malloc((size_t)nb * 4);
        if (!BK) cut("memory");
        nbk = nb;
        rehash();
    }
    if (cc != ncc) {
        free(CC);
        CC = malloc((size_t)cc * sizeof(CEnt));
        if (!CC) cut("memory");
        ncc = cc;
        cache_clear();
    }
}

static uint32_t mk(uint32_t v, uint32_t lo, uint32_t hi) {
    if (lo == hi) return lo;
    uint32_t h = hash3(v, lo, hi) & (nbk - 1);
    for (uint32_t i = BK[h]; i; i = ND[i].next)
        if (ND[i].var == v && ND[i].lo == lo && ND[i].hi == hi) return i;
    uint32_t i;
    if (freelist) {
        i = freelist;
        freelist = ND[i].next;
        nfree--;
    } else {
        if (ntop == ncap) {
            grow();
            h = hash3(v, lo, hi) & (nbk - 1);
        }
        i = ntop++;
    }
    ND[i] = (Node){v, lo, hi, BK[h]};
    BK[h] = i;
    uint32_t u = nused();
    if (u > nalloc_peak) nalloc_peak = u;
    return i;
}

static inline uint32_t var_of(uint32_t f) { return ND[f].var; }

static uint32_t root_mark(void) { return nroots; }
static uint32_t root_push(uint32_t x) {
    if (nroots == rootcap) {
        rootcap *= 2;
        ROOTS = realloc(ROOTS, (size_t)rootcap * 4);
        if (!ROOTS) cut("memory");
    }
    ROOTS[nroots] = x;
    return nroots++;
}
static void root_reset(uint32_t m) { nroots = m; }

static void mark_rec(uint32_t f) {
    while (f >= 2 && !(ND[f].var & MARKB)) {
        ND[f].var |= MARKB;
        mark_rec(ND[f].lo);
        f = ND[f].hi;
    }
}

static void gc(void) {
    for (uint32_t i = 0; i < nroots; i++) mark_rec(ROOTS[i]);
    for (uint32_t i = 0; i < NGR; i++) mark_rec(GR[i]);
    for (size_t i = 0; i < nxr; i++) mark_rec(XR[i]);
    freelist = 0;
    nfree = 0;
    for (uint32_t i = ntop; i-- > 2;) {
        if (ND[i].var == FREEV) {
            ND[i].next = freelist;
            freelist = i;
            nfree++;
        } else if (ND[i].var & MARKB) {
            ND[i].var &= ~MARKB;
        } else {
            ND[i].var = FREEV;
            ND[i].next = freelist;
            freelist = i;
            nfree++;
        }
    }
    rehash();
    cache_clear();
    ngc++;
    if (nused() > nlive_peak) nlive_peak = nused();
}

/* Resident memory of this process (all allocations, not only the tables). */
static double rss_now(void) {
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &cnt) != KERN_SUCCESS) return 0;
    return (double)info.resident_size;
}
static double RSS_PEAK = 0;
static void (*PRESSURE_HOOK)(void) = NULL; /* drops caches when resident memory nears the cap */

/* A safe point: no node index is held outside ROOTS. */
static void safe_point(void) {
    static unsigned calls = 0;
    if (now_s() - T0 > WALL) cut("time");
    if ((++calls & 63) == 0) {
        double r = rss_now();
        if (r > RSS_PEAK) RSS_PEAK = r;
        if (r > 0.9 * (double)MEMCAP) {
            if (PRESSURE_HOOK) PRESSURE_HOOK();
            gc();
            if (rss_now() > (double)MEMCAP) cut("memory");
        }
    }
    if (nused() > ncap / 10 * 8) {
        gc();
        if (nused() > ncap / 10 * 4 && mem_bytes(ncap * 2, nbk * 2, ncc * 2) <= MEMCAP / 10 * 7) grow();
    }
}

enum { OP_AND = 1, OP_OR = 2, OP_NOT = 3, OP_REC = 16 };

static inline CEnt *cslot(uint32_t a, uint32_t b, uint32_t c) { return &CC[hash3(a, b, c) & (ncc - 1)]; }

static uint32_t bdd_and(uint32_t f, uint32_t g) {
    if (f == 0 || g == 0) return 0;
    if (f == 1) return g;
    if (g == 1 || f == g) return f;
    if (f > g) {
        uint32_t t = f;
        f = g;
        g = t;
    }
    CEnt *e = cslot(f, g, OP_AND);
    if (e->a == f && e->b == g && e->c == OP_AND) return e->r;
    uint32_t vf = var_of(f), vg = var_of(g), v = vf < vg ? vf : vg;
    uint32_t f0 = vf == v ? ND[f].lo : f, f1 = vf == v ? ND[f].hi : f;
    uint32_t g0 = vg == v ? ND[g].lo : g, g1 = vg == v ? ND[g].hi : g;
    uint32_t lo = bdd_and(f0, g0);
    uint32_t hi = bdd_and(f1, g1);
    uint32_t r = mk(v, lo, hi);
    e = cslot(f, g, OP_AND);
    *e = (CEnt){f, g, OP_AND, r};
    return r;
}

static uint32_t bdd_or(uint32_t f, uint32_t g) {
    if (f == 1 || g == 1) return 1;
    if (f == 0) return g;
    if (g == 0 || f == g) return f;
    if (f > g) {
        uint32_t t = f;
        f = g;
        g = t;
    }
    CEnt *e = cslot(f, g, OP_OR);
    if (e->a == f && e->b == g && e->c == OP_OR) return e->r;
    uint32_t vf = var_of(f), vg = var_of(g), v = vf < vg ? vf : vg;
    uint32_t f0 = vf == v ? ND[f].lo : f, f1 = vf == v ? ND[f].hi : f;
    uint32_t g0 = vg == v ? ND[g].lo : g, g1 = vg == v ? ND[g].hi : g;
    uint32_t lo = bdd_or(f0, g0);
    uint32_t hi = bdd_or(f1, g1);
    uint32_t r = mk(v, lo, hi);
    e = cslot(f, g, OP_OR);
    *e = (CEnt){f, g, OP_OR, r};
    return r;
}

static uint32_t bdd_not(uint32_t f) {
    if (f < 2) return 1 - f;
    CEnt *e = cslot(f, 0, OP_NOT);
    if (e->a == f && e->b == 0 && e->c == OP_NOT) return e->r;
    uint32_t lo = bdd_not(ND[f].lo);
    uint32_t hi = bdd_not(ND[f].hi);
    uint32_t r = mk(var_of(f), lo, hi);
    e = cslot(f, 0, OP_NOT);
    *e = (CEnt){f, 0, OP_NOT, r};
    return r;
}

static uint32_t bdd_var(int lv) { return mk((uint32_t)lv, 0, 1); }

/* Nodes reachable from f (marks then unmarks). */
static uint32_t cnt_mark(uint32_t f) {
    uint32_t n = 0;
    while (f >= 2 && !(ND[f].var & MARKB)) {
        ND[f].var |= MARKB;
        n++;
        n += cnt_mark(ND[f].lo);
        f = ND[f].hi;
    }
    return n;
}
static void unmark(uint32_t f) {
    while (f >= 2 && (ND[f].var & MARKB)) {
        ND[f].var &= ~MARKB;
        unmark(ND[f].lo);
        f = ND[f].hi;
    }
}
static uint32_t bdd_size(uint32_t f) {
    uint32_t n = cnt_mark(f);
    unmark(f);
    return n;
}

/* Open-addressed map node -> value, used by counting and saving. */
typedef struct {
    uint32_t *key;
    u128 *val;
    uint32_t mask;
} NMap;
static void nmap_init(NMap *m, uint32_t n) {
    uint32_t s = 16;
    while (s < 2 * n + 16) s <<= 1;
    m->key = calloc(s, 4);
    m->val = malloc((size_t)s * sizeof(u128));
    if (!m->key || !m->val) cut("memory");
    m->mask = s - 1;
}
static void nmap_free(NMap *m) { free(m->key), free(m->val); }
static u128 *nmap_get(NMap *m, uint32_t k, int *found) {
    uint32_t h = hash3(k, 7, 7) & m->mask;
    while (m->key[h] && m->key[h] != k) h = (h + 1) & m->mask;
    *found = m->key[h] == k;
    m->key[h] = k;
    return &m->val[h];
}

static inline uint32_t lvl(uint32_t f) { return f < 2 ? (uint32_t)NV : var_of(f); }

static u128 count_rec(NMap *m, uint32_t f) {
    if (f < 2) return f;
    int found;
    u128 *v = nmap_get(m, f, &found);
    if (found) return *v;
    uint32_t lo = ND[f].lo, hi = ND[f].hi, l = var_of(f);
    u128 a = count_rec(m, lo) << (lvl(lo) - l - 1);
    u128 b = count_rec(m, hi) << (lvl(hi) - l - 1);
    v = nmap_get(m, f, &found);
    *v = a + b;
    return a + b;
}
static u128 bdd_count(uint32_t f) {
    NMap m;
    nmap_init(&m, bdd_size(f));
    u128 r = count_rec(&m, f) << lvl(f);
    nmap_free(&m);
    return r;
}

static void u128_str(u128 x, char *out) {
    char t[48];
    int n = 0;
    do {
        t[n++] = (char)('0' + (int)(x % 10));
        x /= 10;
    } while (x);
    for (int i = 0; i < n; i++) out[i] = t[n - 1 - i];
    out[n] = 0;
}

/* Membership of the board with cells cell(r, c) = bit r of col[c]. */
static int bdd_eval(uint32_t f, const uint32_t *col) {
    while (f >= 2) {
        int lv = (int)var_of(f);
        f = (col[LCOL[lv]] >> LROW[lv] & 1) ? ND[f].hi : ND[f].lo;
    }
    return (int)f;
}

/* ------------------------------------------------------------------ cases of Pre_p */

#define MAXCUBE 200
typedef struct {
    int16_t *map; /* post level -> pre level, -1 constant 0, -2 constant 1 */
    int ncube;
    int16_t cube_lv[MAXCUBE];
    uint8_t cube_val[MAXCUBE];
    int nsup;          /* support literals (cells that must hold one of them filled); 0 with floor */
    int16_t sup_lv[4];
    int idthr;         /* every level >= idthr maps to itself and holds no cube variable */
    int rot, col, y, rmask;
} Case;

static Case *CASES[7];
static int NCASES[7];

static int cube_cmp(const void *a, const void *b) {
    const int *x = a, *y = b;
    return x[0] - y[0];
}

static void build_cases(void) {
    for (int p = 0; p < 7; p++) {
        free(CASES[p]);
        CASES[p] = NULL;
        NCASES[p] = 0;
    }
    for (int p = 0; p < 7; p++) {
        if (!(KINDS >> p & 1)) continue;
        int cap = 64, n = 0;
        Case *cs = malloc((size_t)cap * sizeof(Case));
        for (int rot = 0; rot < NROT[p]; rot++) {
            const Shape *s = &SHAPES[p][rot];
            int gap[4], top[4], cells[4][4] = {{0}};
            int mingap = 4;
            for (int k = 0; k < s->width; k++) {
                uint32_t bits = s->w[k] >> 28;
                gap[k] = -1, top[k] = -1;
                for (int j = 0; j < 4; j++)
                    if (bits >> j & 1) {
                        cells[k][j] = 1;
                        if (gap[k] < 0) gap[k] = j;
                        top[k] = j;
                    }
                if (gap[k] != (int)(s->w[k] & 3u)) {
                    fprintf(stderr, "shape gap mismatch p=%d rot=%d k=%d\n", p, rot, k);
                    exit(2);
                }
                for (int j = gap[k]; j <= top[k]; j++)
                    if (!cells[k][j]) {
                        fprintf(stderr, "non-contiguous column\n");
                        exit(2);
                    }
                if (gap[k] < mingap) mingap = gap[k];
            }
            int jlo = 4, jhi = -1; /* window rows used by the piece */
            for (int k = 0; k < s->width; k++) {
                if (gap[k] < jlo) jlo = gap[k];
                if (top[k] > jhi) jhi = top[k];
            }
            for (int col = 0; col <= W - s->width; col++) {
                for (int y = -mingap; y + mingap <= H; y++) {
                    int floor = 0;
                    for (int k = 0; k < s->width; k++)
                        if (y + gap[k] == 0) floor = 1;
                    int npr = jhi - jlo + 1;
                    for (int rm = 0; rm < (1 << npr); rm++) {
                        /* rows of R: window rows jlo + bit index */
                        int R[32] = {0}, bad = 0;
                        int piece[36][10] = {{0}};
                        for (int k = 0; k < s->width; k++)
                            for (int j = gap[k]; j <= top[k]; j++) piece[y + j][col + k] = 1;
                        for (int b = 0; b < npr; b++)
                            if (rm >> b & 1) {
                                int r = y + jlo + b;
                                if (r < 0) bad = 1;
                                else if (r >= H) {
                                    /* no board cells there: full only if the piece alone fills the row (W <= 4) */
                                    for (int c = 0; c < W; c++)
                                        if (!piece[r][c]) bad = 1;
                                    R[r] = 1;
                                } else R[r] = 1;
                            }
                        if (bad) continue;
                        /* cell values: -1 free, 0/1 forced */
                        int8_t val[32][10];
                        memset(val, -1, sizeof val);
                        for (int k = 0; k < s->width; k++)
                            for (int r = y + gap[k]; r < H; r++)
                                if (r >= 0) val[r][col + k] = 0;
                        for (int r = 0; r < H; r++) {
                            if (!R[r]) continue;
                            for (int c = 0; c < W; c++) {
                                if (piece[r][c]) continue;
                                if (val[r][c] == 0) bad = 1;
                                val[r][c] = 1;
                            }
                        }
                        if (bad) continue;
                        /* support */
                        int sup = floor, nsup = 0;
                        int16_t slv[4];
                        if (!sup)
                            for (int k = 0; k < s->width; k++) {
                                int r = y + gap[k] - 1;
                                if (r < 0 || r >= H) continue;
                                if (val[r][col + k] == 1) sup = 1;
                                else if (val[r][col + k] == -1) slv[nsup++] = (int16_t)LEVEL[r][col + k];
                            }
                        if (!sup && nsup == 0) continue;
                        if (sup) nsup = 0;
                        /* kept rows and loss */
                        int src[64], nk = 0;
                        for (int r = 0; r < H + 4; r++)
                            if (!(r < 32 && R[r])) src[nk++] = r;
                        for (int i = 0; i < nk; i++)
                            for (int c = 0; c < W; c++)
                                if (src[i] < 36 && piece[src[i]][c] && i >= H) bad = 1;
                        if (bad) continue;
                        if (n == cap) cs = realloc(cs, (size_t)(cap *= 2) * sizeof(Case));
                        Case *cc = &cs[n++];
                        memset(cc, 0, sizeof *cc);
                        cc->rot = rot, cc->col = col, cc->y = y, cc->rmask = rm;
                        cc->map = malloc((size_t)NV * sizeof(int16_t));
                        int idthr = 0;
                        for (int i = 0; i < H; i++)
                            for (int c = 0; c < W; c++) {
                                int pl = LEVEL[i][c], sr = src[i], m;
                                if (sr < 36 && piece[sr][c]) m = -2;
                                else if (sr >= H) m = -1;
                                else if (val[sr][c] >= 0) m = val[sr][c] ? -2 : -1;
                                else m = LEVEL[sr][c];
                                cc->map[pl] = (int16_t)m;
                                if (m != pl && pl + 1 > idthr) idthr = pl + 1;
                            }
                        int tmp[MAXCUBE][2], nc = 0;
                        for (int r = 0; r < H; r++)
                            for (int c = 0; c < W; c++)
                                if (val[r][c] >= 0) {
                                    tmp[nc][0] = LEVEL[r][c], tmp[nc][1] = val[r][c];
                                    nc++;
                                }
                        qsort(tmp, (size_t)nc, sizeof tmp[0], cube_cmp);
                        cc->ncube = nc;
                        for (int i = 0; i < nc; i++) {
                            cc->cube_lv[i] = (int16_t)tmp[i][0];
                            cc->cube_val[i] = (uint8_t)tmp[i][1];
                            if (tmp[i][0] + 1 > idthr) idthr = tmp[i][0] + 1;
                        }
                        cc->nsup = nsup;
                        for (int i = 0; i < nsup; i++) cc->sup_lv[i] = slv[i];
                        cc->idthr = idthr;
                    }
                }
            }
        }
        CASES[p] = cs;
        NCASES[p] = n;
    }
}

/* cube AND T(post) for the current case. RMAP is the case's map; in the partitioned path an entry
 * <= -3 is the pre cell (H-1, -3 - m) of the top row, a constant given by the key PV. */
static const Case *RC;
static const int16_t *RMAP;
static uint32_t PV;
static uint32_t RGEN = 0;
static inline int rmap_const(int m) { return m == -2 ? 1 : m == -1 ? 0 : (int)(PV >> (-3 - m) & 1); }

static uint32_t rec(uint32_t t, int ci) {
    while (t >= 2) {
        int m = RMAP[var_of(t)];
        if (m >= 0) break;
        t = rmap_const(m) ? ND[t].hi : ND[t].lo;
    }
    if (t == 0) return 0;
    if (ci == RC->ncube) {
        if (t == 1) return 1;
        if ((int)var_of(t) >= RC->idthr) return t;
    }
    uint32_t key = OP_REC + RGEN;
    CEnt *e = cslot(t, (uint32_t)ci, key);
    if (e->a == t && e->b == (uint32_t)ci && e->c == key) return e->r;
    int w = t == 1 ? INT_MAX : RMAP[var_of(t)];
    uint32_t r;
    if (ci < RC->ncube && RC->cube_lv[ci] < w) {
        uint32_t sub = rec(t, ci + 1);
        uint32_t lv = (uint32_t)RC->cube_lv[ci];
        r = RC->cube_val[ci] ? mk(lv, 0, sub) : mk(lv, sub, 0);
    } else {
        uint32_t lo = ND[t].lo, hi = ND[t].hi;
        uint32_t a = rec(lo, ci);
        uint32_t b = rec(hi, ci);
        r = mk((uint32_t)w, a, b);
    }
    e = cslot(t, (uint32_t)ci, key);
    *e = (CEnt){t, (uint32_t)ci, key, r};
    return r;
}

static double TM_REC, TM_SUP, TM_OR, TM_OR1;
static uint64_t N_CASES_RUN, N_CASES_NZ;

static uint32_t apply_case(const Case *c, uint32_t T) {
    double t0 = now_s();
    RC = c;
    RMAP = c->map;
    if (++RGEN > 0x7FFFFFF0u) {
        cache_clear();
        RGEN = 1;
    }
    uint32_t r = rec(T, 0);
    double t1 = now_s();
    TM_REC += t1 - t0;
    N_CASES_RUN++;
    N_CASES_NZ += r != 0;
    if (r && c->nsup) {
        uint32_t m = root_mark();
        root_push(r);
        uint32_t s = 0;
        for (int i = 0; i < c->nsup; i++) {
            root_push(s);
            uint32_t v = bdd_var(c->sup_lv[i]);
            s = bdd_or(s, v);
        }
        root_push(s);
        r = bdd_and(r, s);
        root_reset(m);
    }
    TM_SUP += now_s() - t1;
    return r;
}

/* Pre_p(T): boards with a legal non-losing placement of p landing in T (T rooted by the caller,
 * and a subset of the valid boards). */
static void or_tree(uint32_t m) {
    uint32_t n = nroots - m;
    for (uint32_t step = 1; step < n; step *= 2)
        for (uint32_t i = 0; i + step < n; i += 2 * step) {
            safe_point();
            ROOTS[m + i] = bdd_or(ROOTS[m + i], ROOTS[m + i + step]);
        }
    nroots = n ? m + 1 : m;
}

/* Binary-counter OR: equal-rank partial unions are merged as soon as they exist, so at most
 * about log2(n) partial results are live (the balanced tree kept all n until the end). */
typedef struct {
    uint32_t base;
    int n;
    uint8_t rank[64];
} OrAcc;
static void oa_begin(OrAcc *a) { a->base = nroots, a->n = 0; }
static void oa_add(OrAcc *a, uint32_t r) {
    root_push(r);
    a->rank[a->n++] = 0;
    while (a->n >= 2 && a->rank[a->n - 1] == a->rank[a->n - 2]) {
        safe_point();
        ROOTS[a->base + a->n - 2] = bdd_or(ROOTS[a->base + a->n - 2], ROOTS[a->base + a->n - 1]);
        a->rank[a->n - 2]++;
        a->n--;
        nroots--;
    }
}
static uint32_t oa_end(OrAcc *a) {
    while (a->n >= 2) {
        safe_point();
        ROOTS[a->base + a->n - 2] = bdd_or(ROOTS[a->base + a->n - 2], ROOTS[a->base + a->n - 1]);
        a->n--;
        nroots--;
    }
    uint32_t r = a->n ? ROOTS[a->base] : 0;
    nroots = a->base;
    return r;
}

static int RESTRICT = 0; /* -R 1: AND each move's union with acc before the union across moves */

/* Pre_p(T), or with RESTRICT and acc != 1 the subset Pre_p(T) AND acc (T, acc rooted by the caller). */
static uint32_t pre_r(int p, uint32_t T, uint32_t acc) {
    if (T == 0 || acc == 0) return 0;
    OrAcc outer;
    oa_begin(&outer);
    for (int i = 0; i < NCASES[p];) {
        /* the cases of one move (rotation, column): ORed first (their landing rows exclude each other) */
        int j = i;
        OrAcc inner;
        oa_begin(&inner);
        double t0 = now_s(), tc = 0;
        while (j < NCASES[p] && CASES[p][j].rot == CASES[p][i].rot && CASES[p][j].col == CASES[p][i].col) {
            safe_point();
            double tq = now_s();
            uint32_t r = apply_case(&CASES[p][j], T);
            tc += now_s() - tq;
            if (r) oa_add(&inner, r);
            j++;
        }
        uint32_t g = oa_end(&inner);
        if (g && RESTRICT && acc != 1) g = bdd_and(g, acc);
        TM_OR1 += now_s() - t0 - tc;
        t0 = now_s();
        if (g) oa_add(&outer, g);
        TM_OR += now_s() - t0;
        i = j;
    }
    double t0 = now_s();
    uint32_t r = oa_end(&outer);
    TM_OR += now_s() - t0;
    return r;
}

static uint32_t pre(int p, uint32_t T) { return pre_r(p, T, 1); }

/* Pre_p(T) AND acc in one recursion over the pre-board (the default construction).
 * A branch is (case, T node, cube position, pending support literals); at each pre level v every
 * branch is cofactored (its cube literal, its mapped T variable, its support literals), dead
 * branches drop, a branch whose T node reaches 1 with nothing pending makes the whole cofactor
 * equal to acc, and a branch with nothing pending whose T node lies below the case's identity
 * threshold becomes the plain T node (IDENT), so branches of different cases merge there. The
 * result at a set of branches is mk(v, set|v=0, set|v=1), memoised on the sorted set and acc.
 * This is the n-ary OR of the cases' cube AND support AND T(post), conjoined with acc, built
 * without the per-case intermediate BDDs. */
#define IDENTC 0xFFFFu
typedef uint64_t Trip;
#define TR(c, ci, sup, t) (((uint64_t)(c) << 48) | ((uint64_t)(ci) << 40) | ((uint64_t)(sup) << 32) | (uint64_t)(t))
#define TR_C(x) ((uint32_t)((x) >> 48))
#define TR_CI(x) ((int)(((x) >> 40) & 0xFF))
#define TR_SUP(x) ((uint32_t)(((x) >> 32) & 0xFF))
#define TR_T(x) ((uint32_t)(x))
static const Case *PC;

/* 0 dead, 1 true with nothing pending, 2 live (*out set) */
static int tr_norm(Trip *out, uint32_t c, int ci, uint32_t sup, uint32_t t) {
    if (c == IDENTC) {
        if (t < 2) return (int)t;
        *out = TR(c, 0, 0, t);
        return 2;
    }
    const Case *cs = &PC[c];
    while (t >= 2 && cs->map[var_of(t)] < 0) t = cs->map[var_of(t)] == -2 ? ND[t].hi : ND[t].lo;
    if (t == 0) return 0;
    if (ci == cs->ncube && sup == 0) {
        if (t == 1) return 1;
        if ((int)var_of(t) >= cs->idthr) {
            *out = TR(IDENTC, 0, 0, t);
            return 2;
        }
    }
    *out = TR(c, ci, sup, t);
    return 2;
}

static int tr_next(Trip x) {
    uint32_t c = TR_C(x), t = TR_T(x);
    if (c == IDENTC) return (int)var_of(t);
    const Case *cs = &PC[c];
    int v = INT_MAX, ci = TR_CI(x);
    uint32_t sup = TR_SUP(x);
    if (ci < cs->ncube) v = cs->cube_lv[ci];
    if (t >= 2 && cs->map[var_of(t)] < v) v = cs->map[var_of(t)];
    for (int i = 0; i < cs->nsup; i++)
        if ((sup >> i & 1) && cs->sup_lv[i] < v) v = cs->sup_lv[i];
    return v;
}

static int tr_cof(Trip x, int v, int b, Trip *out) {
    uint32_t c = TR_C(x), t = TR_T(x);
    if (c == IDENTC) {
        if ((int)var_of(t) == v) t = b ? ND[t].hi : ND[t].lo;
        return tr_norm(out, c, 0, 0, t);
    }
    const Case *cs = &PC[c];
    int ci = TR_CI(x);
    uint32_t sup = TR_SUP(x);
    if (ci < cs->ncube && cs->cube_lv[ci] == v) {
        if (b != cs->cube_val[ci]) return 0;
        ci++;
    }
    if (t >= 2 && cs->map[var_of(t)] == v) t = b ? ND[t].hi : ND[t].lo;
    for (int i = 0; sup && i < cs->nsup; i++)
        if ((sup >> i & 1) && cs->sup_lv[i] == v) {
            if (b) sup = 0;
            else if (!(sup &= ~(1u << i))) return 0;
        }
    return tr_norm(out, c, ci, sup, t);
}

typedef struct {
    uint64_t h, off;
    uint32_t len, acc, res, gen;
} MEnt;
static MEnt *MT;
static uint64_t mtcap, mtn;
static uint32_t mgen = 1;
static Trip *MA;
static uint64_t macap, man;
static Trip *STK;
static uint64_t stkcap, stktop;
static uint64_t NREC_CALLS, NREC_TRIPS, NREC_HITS;

static size_t extra_bytes(void) { return (size_t)mtcap * sizeof(MEnt) + (size_t)macap * 8 + (size_t)stkcap * 8; }

static void memo_reset(void) {
    mtn = 0;
    man = 0;
    if (++mgen == 0) {
        memset(MT, 0, (size_t)mtcap * sizeof(MEnt));
        mgen = 1;
    }
}

static void mt_grow(void) {
    uint64_t nc = mtcap ? mtcap * 2 : (1u << 16);
    if (mem_bytes(ncap, nbk, ncc) + extra_bytes() + (size_t)nc * sizeof(MEnt) > MEMCAP) cut("memory");
    MEnt *n2 = calloc(nc, sizeof(MEnt));
    if (!n2) cut("memory");
    for (uint64_t i = 0; i < mtcap; i++) {
        if (MT[i].gen != mgen) continue;
        uint64_t j = MT[i].h & (nc - 1);
        while (n2[j].gen == mgen) j = (j + 1) & (nc - 1);
        n2[j] = MT[i];
    }
    free(MT);
    MT = n2;
    mtcap = nc;
}

static uint64_t set_hash(const Trip *s, int n, uint32_t acc) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ acc;
    for (int i = 0; i < n; i++) {
        h ^= s[i];
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    }
    return h | 1;
}

static void sort_trips(Trip *a, int n) {
    for (int i = 1; i < n; i++) {
        Trip x = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > x) a[j + 1] = a[j], j--;
        a[j + 1] = x;
    }
}
static int trip_cmp(const void *a, const void *b) {
    Trip x = *(const Trip *)a, y = *(const Trip *)b;
    return x < y ? -1 : x > y;
}
static int canon_trips(Trip *a, int n) {
    if (n > 24) qsort(a, (size_t)n, sizeof(Trip), trip_cmp);
    else sort_trips(a, n);
    int m = 0;
    for (int i = 0; i < n; i++)
        if (m == 0 || a[m - 1] != a[i]) a[m++] = a[i];
    return m;
}

static uint32_t nrec(const Trip *set, int n, uint32_t acc) {
    if (acc == 0 || n == 0) return 0;
    if (n == 1 && TR_C(set[0]) == IDENTC) return bdd_and(TR_T(set[0]), acc);
    uint64_t h = set_hash(set, n, acc);
    if (mtcap == 0 || (mtn + 1) * 2 > mtcap) mt_grow();
    uint64_t j = h & (mtcap - 1);
    while (MT[j].gen == mgen) {
        if (MT[j].h == h && MT[j].len == (uint32_t)n && MT[j].acc == acc &&
            memcmp(MA + MT[j].off, set, (size_t)n * 8) == 0) {
            NREC_HITS++;
            return MT[j].res;
        }
        j = (j + 1) & (mtcap - 1);
    }
    NREC_TRIPS += (uint64_t)n;
    if ((++NREC_CALLS & 0xFFFF) == 0 && now_s() - T0 > WALL) cut("time");
    int v = acc >= 2 ? (int)var_of(acc) : NV;
    for (int i = 0; i < n; i++) {
        int w = tr_next(set[i]);
        if (w < v) v = w;
    }
    uint32_t res[2];
    if (stktop + (uint64_t)n > stkcap) {
        fprintf(stderr, "branch stack overflow\n");
        cut("memory");
    }
    Trip *ch = STK + stktop;
    stktop += (uint64_t)n;
    for (int b = 0; b < 2; b++) {
        int m = 0, tru = 0;
        for (int i = 0; i < n && !tru; i++) {
            Trip y;
            int k = tr_cof(set[i], v, b, &y);
            if (k == 1) tru = 1;
            else if (k == 2) ch[m++] = y;
        }
        uint32_t accb = (acc >= 2 && (int)var_of(acc) == v) ? (b ? ND[acc].hi : ND[acc].lo) : acc;
        if (tru) res[b] = accb;
        else res[b] = nrec(ch, canon_trips(ch, m), accb);
    }
    stktop -= (uint64_t)n;
    uint32_t r = mk((uint32_t)v, res[0], res[1]);
    /* store */
    if (man + (uint64_t)n > macap) {
        uint64_t nc = macap ? macap * 2 : (1u << 20);
        while (nc < man + (uint64_t)n) nc *= 2;
        if (mem_bytes(ncap, nbk, ncc) + extra_bytes() + (size_t)(nc - macap) * 8 > MEMCAP) cut("memory");
        Trip *m2 = realloc(MA, (size_t)nc * 8);
        if (!m2) cut("memory");
        MA = m2;
        macap = nc;
    }
    memcpy(MA + man, set, (size_t)n * 8);
    if ((mtn + 1) * 2 > mtcap) mt_grow();
    j = h & (mtcap - 1);
    while (MT[j].gen == mgen) j = (j + 1) & (mtcap - 1);
    MT[j] = (MEnt){h, man, (uint32_t)n, acc, r, mgen};
    man += (uint64_t)n;
    mtn++;
    return r;
}

/* Pre_p(T) AND acc (T, acc rooted by the caller, T a subset of the valid boards). */
static uint32_t pre_and(int p, uint32_t T, uint32_t acc) {
    if (T == 0 || acc == 0) return 0;
    safe_point();
    if (!STK) {
        stkcap = 1u << 22;
        STK = malloc((size_t)stkcap * 8);
    }
    PC = CASES[p];
    int n = 0;
    Trip *root = STK;
    stktop = (uint64_t)NCASES[p];
    for (int i = 0; i < NCASES[p]; i++) {
        Trip y;
        uint32_t sup = PC[i].nsup ? (1u << PC[i].nsup) - 1 : 0;
        int k = tr_norm(&y, (uint32_t)i, 0, sup, T);
        if (k == 1) {
            stktop = 0;
            return acc;
        }
        if (k == 2) root[n++] = y;
    }
    n = canon_trips(root, n);
    double t0 = now_s();
    uint32_t r = nrec(root, n, acc);
    TM_REC += now_s() - t0;
    stktop = 0;
    memo_reset();
    return r;
}

/* Hybrid: the n-ary recursion over the cases of one move (rotation, column) at a time, each
 * conjoined with acc, then a balanced OR across the moves. */
static uint32_t pre_moves(int p, uint32_t T, uint32_t acc) {
    if (T == 0 || acc == 0) return 0;
    if (!STK) {
        stkcap = 1u << 22;
        STK = malloc((size_t)stkcap * 8);
    }
    uint32_t m = root_mark();
    for (int i = 0; i < NCASES[p];) {
        int j = i;
        while (j < NCASES[p] && CASES[p][j].rot == CASES[p][i].rot && CASES[p][j].col == CASES[p][i].col) j++;
        safe_point();
        PC = CASES[p];
        int n = 0, tru = 0;
        Trip *root = STK;
        stktop = (uint64_t)(j - i);
        for (int c = i; c < j && !tru; c++) {
            Trip y;
            uint32_t sup = PC[c].nsup ? (1u << PC[c].nsup) - 1 : 0;
            int k = tr_norm(&y, (uint32_t)c, 0, sup, T);
            if (k == 1) tru = 1;
            if (k == 2) root[n++] = y;
        }
        uint32_t r;
        double t0 = now_s();
        if (tru) r = acc;
        else r = nrec(root, canon_trips(root, n), acc);
        TM_REC += now_s() - t0;
        stktop = 0;
        memo_reset();
        if (r) root_push(r);
        i = j;
    }
    double t0 = now_s();
    or_tree(m);
    TM_OR += now_s() - t0;
    uint32_t r = nroots > m ? ROOTS[m] : 0;
    root_reset(m);
    return r;
}

static const char *SPLIT_Q = "10";
static int SPLIT_ROW = -1;
static int SUITE_LO = 0, SUITE_HI = 1000; /* check -n LO-HI: run only these suite entries */
static int USE_CASES = 1; /* -X 1: per-case construction (pre); -X 2: per-move n-ary (pre_moves); 0: n-ary (pre_and) */

static uint32_t pre_any(int p, uint32_t T, uint32_t acc) {
    if (USE_CASES == 0) return pre_and(p, T, acc);
    if (USE_CASES == 2) return pre_moves(p, T, acc);
    uint32_t P = pre_r(p, T, acc);
    if (acc == 1 || RESTRICT) return P;
    return bdd_and(P, acc);
}

/* The boundary universe: boards without a full row and, with -b ROWS, without a cell at
 * row ROWS or above. B_0 is this set and every B_{i+1} is intersected with it, so the
 * iteration stays decreasing and ends at the largest closed set whose bag-boundary boards
 * lie below row ROWS while boards inside a bag may use all H rows. That set is a subset of
 * the safe set of the cap H, so NONEMPTY is still a closed family of the real game; EMPTY
 * then says nothing about the cap H itself. */
static int BCAP = 0;
static uint32_t build_valid(void) {
    uint32_t v = 1;
    for (int r = 0; r < H; r++) {
        uint32_t full = 1;
        for (int c = 0; c < W; c++) full = bdd_and(full, bdd_var(LEVEL[r][c]));
        v = bdd_and(v, bdd_not(full));
    }
    if (BCAP > 0)
        for (int r = BCAP; r < H; r++)
            for (int c = 0; c < W; c++) v = bdd_and(v, bdd_not(bdd_var(LEVEL[r][c])));
    return v;
}

/* ------------------------------------------------------------------ one bag */

static int nkinds(void) { return __builtin_popcount(KINDS); }

typedef struct {
    double secs;
    uint32_t maxW, maxPre;
    int maxWS, maxPreS, maxPreP;
    double slowPre;
    int slowPreS, slowPreP;
} LayerStat;
static LayerStat LSTAT[8];

/* ------------------------------------------------------------------ partitioned sets (-T 1)
 *
 * A set of boards is kept as its parts by the top row: part v (v a top-row pattern, bit c =
 * column c, never the full row) is the cofactor of the set by "row H-1 equals v", a BDD over the
 * rows below. With the top-first row order the top row is the first W levels, so a part is the
 * node a set's BDD reaches after those levels, and the whole is the W-level tree over its parts.
 * For a case (rotation, column, landing row, completed rows) and a pre key v, the post-board's top
 * row is u = (piece cells and cube constants in the post top row) | (v on the columns the post top
 * row copies from the pre top row, when nothing is cleared), so the case reads only the target
 * part u. Pre top-row cells read by the post rows below become constants of v (map entries
 * <= -3); the case's cube and support literals in the top row are checked against v; the rest
 * is the same `rec` pass. Pre_p(T) part v is the OR of its cases; W(S) part v the AND over p.
 * Measured on cap 6 size-five sets: the largest part is 4-10% of the whole and the parts sum to
 * 1.7-1.9x the whole, so a run holds a few parts instead of whole sets. */
static int PART_MODE = 0;
static uint32_t KEYS, FULLKEY;
typedef struct {
    int16_t *map2;
    int ci0;                   /* first cube entry below the top row */
    uint32_t need0, need1;     /* top-row cube: cells that must be empty / filled in v */
    uint32_t uconst, ucopy;    /* post key u = uconst | (v & ucopy) */
    uint32_t suptop;           /* support literals in the top row (bits) */
    int always, nlow;          /* support statically true; support literals below the top row */
    int16_t low[4];
} PCase;
static PCase *PCASES[7];
static int NPCASES[7];

static void build_pcases(void) {
    KEYS = 1u << W;
    FULLKEY = KEYS - 1;
    for (int p = 0; p < 7; p++) {
        if (PCASES[p]) {
            for (int i = 0; i < NPCASES[p]; i++) free(PCASES[p][i].map2);
            free(PCASES[p]);
        }
        PCASES[p] = NULL;
        NPCASES[p] = NCASES[p];
        if (!NCASES[p]) continue;
        PCASES[p] = calloc((size_t)NCASES[p], sizeof(PCase));
        for (int i = 0; i < NCASES[p]; i++) {
            const Case *c = &CASES[p][i];
            PCase *q = &PCASES[p][i];
            q->map2 = malloc((size_t)NV * sizeof(int16_t));
            for (int l = 0; l < NV; l++) {
                int m = c->map[l];
                q->map2[l] = (int16_t)((m >= 0 && LROW[m] == H - 1) ? -3 - LCOL[m] : m);
            }
            q->ci0 = 0;
            while (q->ci0 < c->ncube && LROW[c->cube_lv[q->ci0]] == H - 1) {
                uint32_t bit = 1u << LCOL[c->cube_lv[q->ci0]];
                if (c->cube_val[q->ci0]) q->need1 |= bit;
                else q->need0 |= bit;
                q->ci0++;
            }
            for (int k = q->ci0; k < c->ncube; k++)
                if (LROW[c->cube_lv[k]] == H - 1) {
                    fprintf(stderr, "partitioned mode needs the top row first (-O top)\n");
                    exit(2);
                }
            for (int col = 0; col < W; col++) {
                int m = c->map[LEVEL[H - 1][col]];
                if (m == -2) q->uconst |= 1u << col;
                else if (m >= 0) {
                    if (LROW[m] != H - 1 || LCOL[m] != col) {
                        fprintf(stderr, "unexpected top-row map\n");
                        exit(2);
                    }
                    q->ucopy |= 1u << col;
                }
            }
            q->always = c->nsup == 0;
            for (int k = 0; k < c->nsup; k++) {
                int lv = c->sup_lv[k];
                if (LROW[lv] == H - 1) q->suptop |= 1u << LCOL[lv];
                else q->low[q->nlow++] = (int16_t)lv;
            }
        }
    }
}

static uint32_t apply_pcase(const Case *c, const PCase *q, uint32_t T, uint32_t v) {
    RC = c;
    RMAP = q->map2;
    PV = v;
    if (++RGEN > 0x7FFFFFF0u) {
        cache_clear();
        RGEN = 1;
    }
    double t0 = now_s();
    uint32_t r = rec(T, q->ci0);
    TM_REC += now_s() - t0;
    if (r && !q->always && !(v & q->suptop)) {
        uint32_t m = root_mark();
        root_push(r);
        uint32_t sp = 0;
        for (int i = 0; i < q->nlow; i++) {
            root_push(sp);
            sp = bdd_or(sp, bdd_var(q->low[i]));
        }
        root_push(sp);
        r = bdd_and(r, sp);
        root_reset(m);
    }
    return r;
}

/* the target part u of the set of subset Sp (rooted by the provider until its next call) */
static uint32_t (*GETPART)(int Sp, uint32_t u);

static uint32_t part_pre(int p, int Sp, uint32_t v) {
    OrAcc a;
    oa_begin(&a);
    for (int i = 0; i < NCASES[p]; i++) {
        const PCase *q = &PCASES[p][i];
        if ((v & q->need0) || (~v & q->need1)) continue;
        if (!q->always && !(v & q->suptop) && q->nlow == 0) continue;
        uint32_t u = q->uconst | (v & q->ucopy);
        if (u == FULLKEY) continue;
        safe_point();
        uint32_t Tu = GETPART(Sp, u);
        if (!Tu) continue;
        uint32_t r = apply_pcase(&CASES[p][i], q, Tu, v);
        if (r) oa_add(&a, r);
    }
    return oa_end(&a);
}

/* part v of W(S) = AND over p in S of part v of Pre_p(W(S - p)) */
static uint32_t part_W(int S, uint32_t v) {
    if (v == FULLKEY) return 0;
    uint32_t m = root_mark();
    uint32_t slot = root_push(1);
    for (int p = 0; p < 7 && ROOTS[slot]; p++) {
        if (!(S >> p & 1)) continue;
        uint32_t P = part_pre(p, S & ~(1 << p), v);
        ROOTS[slot] = bdd_and(ROOTS[slot], P);
    }
    uint32_t r = ROOTS[slot];
    root_reset(m);
    return r;
}

static void xr_alloc(size_t n) {
    free(XR);
    XR = calloc(n, 4);
    nxr = n;
}

/* part v of a whole set f (follow v through the top-row levels) */
static uint32_t part_of(uint32_t f, uint32_t v) {
    while ((int)lvl(f) < W) f = (v >> LCOL[var_of(f)] & 1) ? ND[f].hi : ND[f].lo;
    return f;
}
/* the whole set from its parts */
static uint32_t assemble_rec(const uint32_t *parts, int lv, uint32_t v) {
    if (lv == W) return parts[v];
    uint32_t lo = assemble_rec(parts, lv + 1, v);
    uint32_t hi = assemble_rec(parts, lv + 1, v | 1u << LCOL[lv]);
    return mk((uint32_t)lv, lo, hi);
}

/* in-memory partitioned step (check): parts of every W(S) in XR */
static uint32_t *MEM_PREV;
static uint32_t getpart_mem(int Sp, uint32_t u) { return MEM_PREV[(size_t)Sp * KEYS + u]; }

static uint32_t step_parts_mem(void) {
    xr_alloc((size_t)256 * KEYS);
    uint32_t *prev = XR, *cur = XR + (size_t)128 * KEYS;
    MEM_PREV = prev;
    GETPART = getpart_mem;
    for (uint32_t v = 0; v < KEYS; v++) prev[v] = v == FULLKEY ? 0 : part_of(GR[GR_B], v);
    for (int k = 1; k <= nkinds(); k++) {
        for (int S = 1; S < 128; S++) {
            if ((S & ~(int)KINDS) || __builtin_popcount((unsigned)S) != k) continue;
            for (uint32_t v = 0; v < KEYS; v++) cur[(size_t)S * KEYS + v] = part_W(S, v);
        }
        memcpy(prev, cur, (size_t)128 * KEYS * 4);
        memset(cur, 0, (size_t)128 * KEYS * 4);
    }
    uint32_t w = assemble_rec(prev + (size_t)KINDS * KEYS, 0, 0);
    uint32_t r = bdd_and(w, GR[GR_VALID]);
    xr_alloc(0);
    return r;
}

/* ---- parts files (append-only, resumable):
 *   "SYMPARTS2 W= H= K= iter= keys=\n"
 *   one record per key, in key order: varint v + 1, varint kind (0 empty part, 1 full part,
 *   2 same part as key w: varint w, 3 a part: varint n, n nodes in postorder (one byte
 *   row * W + column, lo and hi as varints: 0 and 1 the terminals, k >= 2 the node k - 1 places
 *   earlier), and the root as such a code);
 *   then varint 0, the footer: KEYS offsets (uint64; 0 empty, 1 full, else the position of the
 *   part's n) and KEYS node counts (uint32), uint64 footer position, int32 final flag, "PEND".
 * A worker writes OUT.tmp and flushes after each key; a cut leaves the records of the finished
 * keys, a rerun scans them (dropping a torn last record) and continues at the next key. */
static void put_varint(FILE *f, uint64_t x) {
    while (x >= 0x80) {
        fputc((int)(x & 0x7F) | 0x80, f);
        x >>= 7;
    }
    fputc((int)x, f);
}
static int VARINT_EOF;
static uint64_t get_varint(FILE *f) {
    uint64_t x = 0;
    int sh = 0, c;
    while ((c = fgetc(f)) != EOF) {
        x |= (uint64_t)(c & 0x7F) << sh;
        if (!(c & 0x80)) return x;
        sh += 7;
    }
    VARINT_EOF = 1;
    return x;
}

typedef struct {
    FILE *f;
    char path[4200], tmp[4300];
    uint64_t *off;
    uint32_t *nn;
    uint32_t droot[1024], dkey[1024];
    uint64_t dgc[1024]; /* node ids are reused after a collection: dedupe within one epoch */
    uint32_t nd, next_v;
    int iter, final;
    uint64_t nodes_total, largest;
} PartWriter;

static void pw_header(PartWriter *w) {
    fprintf(w->f, "SYMPARTS2 W=%d H=%d K=%u iter=%d keys=%u\n", W, H, KINDS, w->iter, KEYS);
}

/* scan the records of a partial file; returns the position after the last complete record */
static long pw_scan(PartWriter *w, FILE *f) {
    int ww, hh, it;
    unsigned kk, keys;
    if (fscanf(f, "SYMPARTS2 W=%d H=%d K=%u iter=%d keys=%u", &ww, &hh, &kk, &it, &keys) != 5 || fgetc(f) != '\n' ||
        ww != W || hh != H || kk != KINDS || keys != KEYS)
        return -1;
    long good = ftell(f);
    VARINT_EOF = 0;
    for (;;) {
        uint64_t v1 = get_varint(f);
        if (VARINT_EOF || v1 == 0 || v1 > KEYS) break;
        uint32_t v = (uint32_t)(v1 - 1);
        if (v != w->next_v) break;
        uint64_t kind = get_varint(f);
        if (VARINT_EOF) break;
        uint64_t off = kind, n = 0;
        if (kind == 2) {
            uint64_t k2 = get_varint(f);
            if (VARINT_EOF || k2 >= v) break;
            off = w->off[k2], n = w->nn[k2];
        } else if (kind == 3) {
            off = (uint64_t)ftell(f);
            n = get_varint(f);
            for (uint64_t i = 0; i < n && !VARINT_EOF; i++) {
                if (fgetc(f) == EOF) VARINT_EOF = 1;
                get_varint(f), get_varint(f);
            }
            get_varint(f);
            if (VARINT_EOF) break;
            w->nodes_total += n;
            if (n > w->largest) w->largest = n;
        } else if (kind > 1)
            break;
        w->off[v] = off, w->nn[v] = (uint32_t)n;
        w->next_v = v + 1;
        good = ftell(f);
    }
    return good;
}

static void pw_open(PartWriter *w, const char *path, int iter, int final) {
    memset(w, 0, sizeof *w);
    snprintf(w->path, sizeof w->path, "%s", path);
    snprintf(w->tmp, sizeof w->tmp, "%s.tmp", path);
    w->iter = iter, w->final = final;
    w->off = calloc(KEYS, 8);
    w->nn = calloc(KEYS, 4);
    FILE *f = fopen(w->tmp, "rb");
    long good = -1;
    if (f) {
        good = pw_scan(w, f);
        fclose(f);
    }
    if (good > 0) {
        if (truncate(w->tmp, good) != 0) cut("io");
        w->f = fopen(w->tmp, "ab");
    } else {
        memset(w->off, 0, (size_t)KEYS * 8), memset(w->nn, 0, (size_t)KEYS * 4);
        w->next_v = 0, w->nodes_total = 0, w->largest = 0;
        w->f = fopen(w->tmp, "wb");
        if (w->f) pw_header(w);
    }
    if (!w->f) {
        fprintf(stderr, "cannot write %s\n", w->tmp);
        cut("io");
    }
}

static void pw_rec(NMap *m, uint32_t f, FILE *o, uint32_t *next) {
    if (f < 2) return;
    int found;
    nmap_get(m, f, &found);
    if (found) return;
    uint32_t lo = ND[f].lo, hi = ND[f].hi;
    pw_rec(m, lo, o, next);
    pw_rec(m, hi, o, next);
    uint32_t i = *next;
    uint64_t cl = lo < 2 ? lo : (uint64_t)(i - (uint32_t)*nmap_get(m, lo, &found)) + 1;
    uint64_t ch = hi < 2 ? hi : (uint64_t)(i - (uint32_t)*nmap_get(m, hi, &found)) + 1;
    int lv = (int)var_of(f);
    fputc(LROW[lv] * W + LCOL[lv], o);
    put_varint(o, cl);
    put_varint(o, ch);
    *nmap_get(m, f, &found) = (*next)++;
}

/* parts must be written in key order */
static void pw_part(PartWriter *w, uint32_t v, uint32_t root) {
    put_varint(w->f, (uint64_t)v + 1);
    w->next_v = v + 1;
    if (root < 2) {
        put_varint(w->f, root);
        w->off[v] = root;
        fflush(w->f);
        return;
    }
    for (uint32_t i = 0; i < w->nd; i++)
        if (w->droot[i] == root && w->dgc[i] == ngc) {
            put_varint(w->f, 2);
            put_varint(w->f, w->dkey[i]);
            w->off[v] = w->off[w->dkey[i]], w->nn[v] = w->nn[w->dkey[i]];
            fflush(w->f);
            return;
        }
    put_varint(w->f, 3);
    uint32_t n = bdd_size(root);
    uint64_t pos = (uint64_t)ftell(w->f);
    put_varint(w->f, n);
    NMap m;
    nmap_init(&m, n);
    uint32_t next = 0;
    pw_rec(&m, root, w->f, &next);
    int found;
    put_varint(w->f, (uint64_t)(n - (uint32_t)*nmap_get(&m, root, &found)) + 1);
    nmap_free(&m);
    fflush(w->f);
    w->off[v] = pos, w->nn[v] = n;
    if (w->nd < 1024) w->droot[w->nd] = root, w->dkey[w->nd] = v, w->dgc[w->nd] = ngc, w->nd++;
    w->nodes_total += n;
    if (n > w->largest) w->largest = n;
}

static void pw_close(PartWriter *w) {
    put_varint(w->f, 0);
    uint64_t pos = (uint64_t)ftell(w->f);
    fwrite(w->off, 8, KEYS, w->f);
    fwrite(w->nn, 4, KEYS, w->f);
    int32_t fin = w->final ? 1 : 0;
    fwrite(&pos, 8, 1, w->f);
    fwrite(&fin, 4, 1, w->f);
    fwrite("PEND", 1, 4, w->f);
    if (fclose(w->f) != 0 || rename(w->tmp, w->path) != 0) cut("io");
    free(w->off), free(w->nn);
}

typedef struct {
    FILE *f;
    uint64_t *off;
    uint32_t *nn;
    int iter, final;
} PartReader;

static int pr_open(PartReader *r, const char *path) {
    memset(r, 0, sizeof *r);
    r->f = fopen(path, "rb");
    if (!r->f) return -1;
    int w, h;
    unsigned k, keys;
    if (fscanf(r->f, "SYMPARTS2 W=%d H=%d K=%u iter=%d keys=%u", &w, &h, &k, &r->iter, &keys) != 5 ||
        fgetc(r->f) != '\n' || w != W || h != H || k != KINDS || keys != KEYS) {
        fclose(r->f);
        r->f = NULL;
        return -2;
    }
    uint64_t pos;
    int32_t fin;
    char mg[4];
    if (fseek(r->f, -16, SEEK_END) != 0 || fread(&pos, 8, 1, r->f) != 1 || fread(&fin, 4, 1, r->f) != 1 ||
        fread(mg, 1, 4, r->f) != 4 || memcmp(mg, "PEND", 4) != 0) {
        fclose(r->f);
        r->f = NULL;
        return -3;
    }
    r->final = fin;
    r->off = malloc((size_t)KEYS * 8);
    r->nn = malloc((size_t)KEYS * 4);
    fseek(r->f, (long)pos, SEEK_SET);
    if (fread(r->off, 8, KEYS, r->f) != KEYS || fread(r->nn, 4, KEYS, r->f) != KEYS) return -3;
    setvbuf(r->f, NULL, _IOFBF, 1 << 20);
    return 0;
}
static void pr_close(PartReader *r) {
    if (r->f) fclose(r->f);
    free(r->off), free(r->nn);
    memset(r, 0, sizeof *r);
}
static uint32_t pr_load(PartReader *r, uint32_t u) {
    uint64_t off = r->off[u];
    if (off < 2) return (uint32_t)off;
    fseek(r->f, (long)off, SEEK_SET);
    uint32_t n = (uint32_t)get_varint(r->f);
    uint32_t *id = malloc(((size_t)n + 1) * 4);
    for (uint32_t i = 0; i < n; i++) {
        int rc = fgetc(r->f);
        uint64_t cl = get_varint(r->f), ch = get_varint(r->f);
        uint32_t a = cl < 2 ? (uint32_t)cl : id[i - (uint32_t)(cl - 1)];
        uint32_t b = ch < 2 ? (uint32_t)ch : id[i - (uint32_t)(ch - 1)];
        uint32_t lv = (uint32_t)LEVEL[rc / W][rc % W];
        if (lv < lvl(a) && lv < lvl(b)) id[i] = mk(lv, a, b);
        else {
            uint32_t x = bdd_var((int)lv);
            uint32_t t1 = bdd_and(x, b);
            uint32_t t0 = bdd_and(bdd_not(x), a);
            id[i] = bdd_or(t0, t1);
        }
    }
    uint64_t rc = get_varint(r->f);
    uint32_t root = rc < 2 ? (uint32_t)rc : id[n - (uint32_t)(rc - 1)];
    free(id);
    return root;
}

/* LRU cache of loaded parts (file mode): roots in XR[0 .. PC_MAX) */
#define PC_MAX 16384
static PartReader PREAD[128];
static int PREAD_OPEN[128];
static int32_t *PSLOT;                /* (Sp, u) -> slot or -1 */
static uint32_t PS_KEY[PC_MAX], PS_NODES[PC_MAX];
static uint64_t PS_STAMP[PC_MAX], PS_CLOCK, PS_TOTAL, PS_BUDGET;
static int PS_N;
static const char *PCK; /* directory of the previous layer's files */
static int PLAYER;      /* layer being computed */

static void pcache_reset(void) {
    for (int s = 0; s < 128; s++)
        if (PREAD_OPEN[s]) pr_close(&PREAD[s]), PREAD_OPEN[s] = 0;
    free(PSLOT);
    PSLOT = malloc((size_t)128 * KEYS * 4);
    memset(PSLOT, 0xFF, (size_t)128 * KEYS * 4);
    PS_N = 0, PS_TOTAL = 0, PS_CLOCK = 0;
    xr_alloc(PC_MAX);
}
static void pcache_evict(int i) {
    PSLOT[PS_KEY[i]] = -1;
    PS_TOTAL -= PS_NODES[i];
    int last = --PS_N;
    if (i != last) {
        PS_KEY[i] = PS_KEY[last], PS_NODES[i] = PS_NODES[last], PS_STAMP[i] = PS_STAMP[last], XR[i] = XR[last];
        PSLOT[PS_KEY[i]] = i;
    }
    XR[last] = 0;
}
static void pcache_drop_all(void) {
    while (PS_N) pcache_evict(PS_N - 1);
}
static uint64_t PS_LOADS, PS_LOADED_NODES;
static uint32_t getpart_file(int Sp, uint32_t u) {
    uint32_t key = (uint32_t)Sp * KEYS + u;
    int32_t sl = PSLOT[key];
    if (sl >= 0) {
        PS_STAMP[sl] = ++PS_CLOCK;
        return XR[sl];
    }
    if (!PREAD_OPEN[Sp]) {
        char path[4200];
        if (PLAYER == 1) snprintf(path, sizeof path, "%s/B_%d.parts", OUTDIR, CUR_ITER);
        else snprintf(path, sizeof path, "%s/W_%d.parts", PCK, Sp);
        if (pr_open(&PREAD[Sp], path) != 0) {
            fprintf(stderr, "cannot read %s\n", path);
            cut("io");
        }
        PREAD_OPEN[Sp] = 1;
    }
    uint32_t n = PREAD[Sp].nn[u];
    while (PS_N && (PS_N == PC_MAX || PS_TOTAL + n > PS_BUDGET)) {
        int lru = 0;
        for (int i = 1; i < PS_N; i++)
            if (PS_STAMP[i] < PS_STAMP[lru]) lru = i;
        pcache_evict(lru);
    }
    uint32_t f = pr_load(&PREAD[Sp], u);
    PS_LOADS++, PS_LOADED_NODES += n;
    int i = PS_N++;
    PS_KEY[i] = key, PS_NODES[i] = n, PS_STAMP[i] = ++PS_CLOCK, XR[i] = f;
    PSLOT[key] = i;
    PS_TOTAL += n;
    return f;
}

static int save_bdd_path(const char *path, int iter, int final, uint32_t f);
static int load_bdd(const char *path, uint32_t *out, int *iter, int *final);
static const char *OUTDIR = NULL; /* run mode: per-subset checkpoints under OUTDIR/work_<i> */
static int NJOBS = 1;             /* -j N: N worker processes per layer */
static int SEED = 0;              /* -S 1: start W_{i+1}(S) from W_i(S) (kept on disk) */
static int KEEP = 0;              /* -K 1: keep every work_<i> directory (identity tests) */
static int IS_CHILD = 0;

static int file_exists(const char *p) {
    struct stat st;
    return stat(p, &st) == 0;
}
static int keep_files(void) { return SEED || KEEP; }
static double maxrss_gib(int who) {
    struct rusage ru;
    getrusage(who, &ru);
    return (double)ru.ru_maxrss / (double)(1u << 30); /* bytes on macOS */
}
static void rm_work(const char *dir, int i) {
    char ck[4200], path[4300];
    snprintf(ck, sizeof ck, "%s/work_%d", dir, i);
    for (int S = 1; S < 128; S++) {
        snprintf(path, sizeof path, "%s/W_%d.bdd", ck, S);
        unlink(path);
        snprintf(path, sizeof path, "%s/W_%d.parts", ck, S);
        unlink(path);
    }
    rmdir(ck);
}
static int in_layer(int S, int k) { return !(S & ~(int)KINDS) && __builtin_popcount((unsigned)S) == k; }

/* W(S) = (seed) AND over p in S of Pre_p(W(S - p)), from GR[GR_PREV + S - p]; left in GR[GR_ACC]. */
static void compute_W(int S, LayerStat *ls) {
    GR[GR_ACC] = 1;
    if (SEED && OUTDIR && CUR_ITER >= 1) {
        char path[4200];
        snprintf(path, sizeof path, "%s/work_%d/W_%d.bdd", OUTDIR, CUR_ITER, S);
        uint32_t f;
        int it, fi;
        if (file_exists(path) && load_bdd(path, &f, &it, &fi) == 0) GR[GR_ACC] = f;
    }
    for (int p = 0; p < 7 && GR[GR_ACC]; p++) {
        if (!(S >> p & 1)) continue;
        uint32_t T = GR[GR_PREV + (S & ~(1 << p))];
        double tp = now_s();
        GR[GR_ACC] = pre_any(p, T, GR[GR_ACC]);
        tp = now_s() - tp;
        if (ls && tp > ls->slowPre) ls->slowPre = tp, ls->slowPreS = S, ls->slowPreP = p;
        if (VERBOSE) {
            uint32_t sz = bdd_size(GR[GR_ACC]);
            if (ls && sz > ls->maxPre) ls->maxPre = sz, ls->maxPreS = S, ls->maxPreP = p;
            if (VERBOSE > 1)
                fprintf(stderr, "    pre %c into W(%d): |T|=%u, AND so far %u nodes, %.2fs, allocated %u, %.0fs\n",
                        PIECE_NAME[p], S & ~(1 << p), bdd_size(T), sz, tp, nused(), now_s() - T0);
        }
        safe_point();
    }
}

static void log_unit(int k, int S, int p, double secs, uint32_t nodes);
static void log_subset(int k, int S, double secs, uint32_t nodes) { log_unit(k, S, -1, secs, nodes); }
static void log_unit(int k, int S, int p, double secs, uint32_t nodes) {
    char path[4200];
    snprintf(path, sizeof path, "%s/subsets.log", OUTDIR);
    FILE *f = fopen(path, "a");
    if (!f) return;
    fprintf(f, "iter=%d layer=%d S=%d piece=%c secs=%.2f nodes=%u worker=%d jobs=%d rss=%.2fGiB\n", CUR_ITER + 1, k, S,
            p < 0 ? '-' : PIECE_NAME[p], secs, nodes, IS_CHILD, NJOBS, maxrss_gib(RUSAGE_SELF));
    fclose(f);
}

static int layer_kdone(const char *ck) {
    int kdone = 0;
    for (int k = 1; k <= nkinds(); k++) {
        int all = 1;
        for (int S = 1; S < 128 && all; S++) {
            if (!in_layer(S, k)) continue;
            char path[4200];
            snprintf(path, sizeof path, "%s/W_%d.bdd", ck, S);
            all = file_exists(path);
        }
        if (all) kdone = k;
    }
    return kdone;
}

static void del_layer(const char *ck, int k) {
    if (k < 1 || keep_files()) return;
    for (int S = 1; S < 128; S++) {
        if (!in_layer(S, k)) continue;
        char path[4200];
        snprintf(path, sizeof path, "%s/W_%d.bdd", ck, S);
        unlink(path);
    }
}

/* -j N: one worker process per job takes subsets of the layer from a shared counter, loads the
 * predecessor files it needs into a fresh BDD of its own (memory cap -M / N), computes W(S) and
 * writes it. The parent holds no BDD during the layer, so the N caps are the whole run's cap.
 * A worker stopped by the wall or memory limit exits with code 3 or 4; the parent then prints
 * the CUT line. Files are written atomically, so finished subsets are never lost. */
static int UNITS = 2; /* with -j: -U 0 subsets, 1 pairs (S, p) then the AND per S, 2 (default) pairs in layers
                          with fewer than 2 N subsets left, subsets otherwise */
static int PAIRS = 0;  /* the unit of the running layer */

static void ensure_pred(uint8_t *loaded, int Sp, const char *ck, int k, int id) {
    if (loaded[Sp]) return;
    char path[4200];
    if (k == 1) snprintf(path, sizeof path, "%s/B_%d.bdd", OUTDIR, CUR_ITER);
    else snprintf(path, sizeof path, "%s/W_%d.bdd", ck, Sp);
    uint32_t f;
    int it, fi;
    if (load_bdd(path, &f, &it, &fi) != 0) {
        fprintf(stderr, "  worker %d: cannot load %s\n", id, path);
        _exit(5);
    }
    GR[GR_PREV + Sp] = f;
    loaded[Sp] = 1;
}

/* A unit is S * 8 + p: p < 7 computes Pre_p(W(S - p)) into P_<S>_<p>.bdd (pair mode), p == 7
 * computes W(S) (from the predecessors in subset mode, from the P files in pair mode). */
static _Noreturn void worker(int id, const int *todo, int n, _Atomic int *ctr, const char *ck, int k) {
    IS_CHILD = id;
    IS_CHILD_CUT = id;
    MEMCAP /= (size_t)NJOBS;
    bdd_init();
    uint8_t loaded[128] = {0};
    int done = 0;
    for (;;) {
        int i = atomic_fetch_add(ctr, 1);
        if (i >= n) break;
        int S = todo[i] >> 3, up = todo[i] & 7;
        if (PART_MODE) {
            if (!PSLOT) {
                PCK = ck, PLAYER = k, GETPART = getpart_file;
                pcache_reset();
                PS_BUDGET = MEMCAP / 3 / 24; /* nodes: about a third of the share for cached parts */
                PRESSURE_HOOK = pcache_drop_all;
            }
            double t0 = now_s();
            char path[4200];
            snprintf(path, sizeof path, "%s/W_%d.parts", ck, S);
            PartWriter pw;
            pw_open(&pw, path, CUR_ITER + 1, 0);
            if (pw.next_v && VERBOSE) fprintf(stderr, "    worker %d: W(%d) resumes at key %u\n", id, S, pw.next_v);
            for (uint32_t v = pw.next_v; v < KEYS; v++) {
                uint32_t r = part_W(S, v);
                uint32_t m = root_mark();
                root_push(r);
                pw_part(&pw, v, r);
                root_reset(m);
                if (VERBOSE && (v & 63) == 63)
                    fprintf(stderr, "    worker %d: W(%d) key %u/%u, %.1fs, parts so far %llu nodes (largest %llu), rss %.2f GiB\n",
                            id, S, v + 1, KEYS, now_s() - t0, (unsigned long long)pw.nodes_total,
                            (unsigned long long)pw.largest, rss_now() / (1 << 30));
            }
            pw_close(&pw);
            log_subset(k, S, now_s() - t0, (uint32_t)(pw.nodes_total > 0xFFFFFFFFu ? 0xFFFFFFFFu : pw.nodes_total));
            if (VERBOSE)
                fprintf(stderr, "    worker %d: W(%d) %.1fs, parts %llu nodes (largest %llu), loads %llu (%llu nodes), rss %.2f GiB\n",
                        id, S, now_s() - t0, (unsigned long long)pw.nodes_total, (unsigned long long)pw.largest,
                        (unsigned long long)PS_LOADS, (unsigned long long)PS_LOADED_NODES, rss_now() / (1 << 30));
            done++;
            continue;
        }
        int needed = up < 7 ? (1 << 7) : S; /* predecessor sets this unit reads */
        if (mem_bytes(ncap, nbk, ncc) + extra_bytes() > MEMCAP / 2) {
            for (int Sp = 0; Sp < 128; Sp++) {
                int keep = up < 7 ? Sp == (S & ~(1 << up))
                                  : (!PAIRS && (Sp & S) == Sp && __builtin_popcount((unsigned)(S & ~Sp)) == 1);
                if (loaded[Sp] && !keep) loaded[Sp] = 0, GR[GR_PREV + Sp] = 0;
            }
            gc();
        }
        (void)needed;
        double t0 = now_s();
        char path[4200];
        if (up < 7) {
            ensure_pred(loaded, S & ~(1 << up), ck, k, id);
            safe_point();
            t0 = now_s();
            GR[GR_ACC] = pre_any(up, GR[GR_PREV + (S & ~(1 << up))], 1);
            snprintf(path, sizeof path, "%s/P_%d_%d.bdd", ck, S, up);
            if (save_bdd_path(path, CUR_ITER + 1, 0, GR[GR_ACC]) != 0) _exit(5);
            log_unit(k, S, up, now_s() - t0, bdd_size(GR[GR_ACC]));
        } else if (!PAIRS) {
            for (int p = 0; p < 7; p++)
                if (S >> p & 1) ensure_pred(loaded, S & ~(1 << p), ck, k, id);
            safe_point();
            t0 = now_s();
            compute_W(S, NULL);
        } else {
            /* pair mode: W(S) = (seed) AND of the P files */
            GR[GR_ACC] = 1;
            if (SEED && CUR_ITER >= 1) {
                snprintf(path, sizeof path, "%s/work_%d/W_%d.bdd", OUTDIR, CUR_ITER, S);
                uint32_t f;
                int it, fi;
                if (file_exists(path) && load_bdd(path, &f, &it, &fi) == 0) GR[GR_ACC] = f;
            }
            for (int p = 0; p < 7; p++) {
                if (!(S >> p & 1)) continue;
                snprintf(path, sizeof path, "%s/P_%d_%d.bdd", ck, S, p);
                uint32_t f;
                int it, fi;
                if (load_bdd(path, &f, &it, &fi) != 0) {
                    fprintf(stderr, "  worker %d: cannot load %s\n", id, path);
                    _exit(5);
                }
                GR[GR_P] = f;
                GR[GR_ACC] = bdd_and(GR[GR_ACC], GR[GR_P]);
                GR[GR_P] = 0;
                safe_point();
            }
        }
        if (up == 7) {
            double secs = now_s() - t0;
            snprintf(path, sizeof path, "%s/W_%d.bdd", ck, S);
            if (save_bdd_path(path, CUR_ITER + 1, 0, GR[GR_ACC]) != 0) _exit(5);
            log_subset(k, S, secs, bdd_size(GR[GR_ACC]));
            if (PAIRS)
                for (int p = 0; p < 7; p++) {
                    snprintf(path, sizeof path, "%s/P_%d_%d.bdd", ck, S, p);
                    unlink(path);
                }
        }
        GR[GR_ACC] = 0;
        done++;
    }
    if (VERBOSE)
        fprintf(stderr, "    worker %d: %d units, peak RSS %.2f GiB (sampled %.2f)\n", id, done, maxrss_gib(RUSAGE_SELF),
                RSS_PEAK / (1 << 30));
    _exit(0);
}

/* Runs the units on min(NJOBS, n) workers; returns after all have exited, or ends the run with a CUT line. */
static void run_units(const int *todo, int n, const char *ck, int k, const char *what) {
    if (!n) return;
    double t0 = now_s();
    _Atomic int *ctr = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
    if (ctr == MAP_FAILED) cut("memory");
    atomic_store(ctr, 0);
    int nw = NJOBS < n ? NJOBS : n;
    for (int w = 1; w <= nw; w++) {
        fflush(stdout);
        fflush(stderr);
        pid_t pid = fork();
        if (pid < 0) cut("fork");
        if (pid == 0) worker(w, todo, n, ctr, ck, k);
    }
    int worst = 0;
    double rss_sum = 0, rss_max = 0;
    for (int w = 0; w < nw; w++) {
        int st;
        struct rusage ru;
        if (wait4(-1, &st, 0, &ru) < 0) break;
        double g = (double)ru.ru_maxrss / (double)(1u << 30);
        rss_sum += g;
        if (g > rss_max) rss_max = g;
        int code = WIFEXITED(st) ? WEXITSTATUS(st) : 6;
        if (code > worst) worst = code;
    }
    munmap((void *)ctr, 4096);
    if (VERBOSE || !PART_MODE)
        fprintf(stderr, "  layer %d%s: %.2fs wall, %d units, %d workers, worker peak RSS sum %.2f GiB (max %.2f)\n", k, what,
                now_s() - t0, n, nw, rss_sum, rss_max);
    if (worst) {
        bdd_init();
        cut(worst == 3 ? "time" : worst == 4 ? "memory" : "worker-failed");
    }
}

static uint32_t step_parallel(const char *ck, int kdone) {
    fflush(stdout);
    fflush(stderr);
    bdd_free(); /* the parent holds nothing during the layers */
    for (int k = kdone + 1; k <= nkinds(); k++) {
        int todo[128], n = 0;
        for (int S = 1; S < 128; S++) {
            if (!in_layer(S, k)) continue;
            char path[4200];
            snprintf(path, sizeof path, "%s/W_%d.bdd", ck, S);
            if (!file_exists(path)) todo[n++] = S;
        }
        PAIRS = UNITS == 1 || (UNITS == 2 && n < 2 * NJOBS);
        if (n && PAIRS) {
            int pairs[7 * 128], np = 0;
            for (int i = 0; i < n; i++)
                for (int p = 0; p < 7; p++) {
                    if (!(todo[i] >> p & 1)) continue;
                    char path[4200];
                    snprintf(path, sizeof path, "%s/P_%d_%d.bdd", ck, todo[i], p);
                    if (!file_exists(path)) pairs[np++] = todo[i] * 8 + p;
                }
            run_units(pairs, np, ck, k, " pairs");
        }
        for (int i = 0; i < n; i++) todo[i] = todo[i] * 8 + 7;
        run_units(todo, n, ck, k, PAIRS ? " ANDs" : "");
        del_layer(ck, k - 1);
    }
    bdd_init();
    GR[GR_VALID] = build_valid();
    char path[4200];
    uint32_t f;
    int it, fi;
    snprintf(path, sizeof path, "%s/B_%d.bdd", OUTDIR, CUR_ITER);
    if (load_bdd(path, &f, &it, &fi) != 0) cut("reload-failed");
    GR[GR_B] = f;
    snprintf(path, sizeof path, "%s/W_%u.bdd", ck, KINDS);
    if (load_bdd(path, &f, &it, &fi) != 0) cut("reload-failed");
    GR[GR_T1] = f;
    uint32_t r = bdd_and(GR[GR_T1], GR[GR_VALID]);
    GR[GR_T1] = 0;
    return r;
}

/* One bag: returns W(KINDS) AND VALID from W({}) = GR[GR_B] (rooted). In run mode every W(S)
 * is written to OUTDIR/work_<i+1>/W_<S>.bdd when computed and reloaded on a rerun, so an
 * iteration cut by the wall limit resumes at the subset where it stopped. */
static uint32_t step(void) {
    if (PART_MODE && !OUTDIR) return step_parts_mem();
    for (int S = 0; S < 128; S++) GR[GR_PREV + S] = 0, GR[GR_CUR + S] = 0;
    GR[GR_PREV] = GR[GR_B];
    char ck[4096] = "";
    uint8_t have_ck[128] = {0};
    int kdone = 0; /* highest layer whose every W(S) is on disk */
    if (OUTDIR) {
        snprintf(ck, sizeof ck, "%s/work_%d", OUTDIR, CUR_ITER + 1);
        mkdir(ck, 0777);
        kdone = layer_kdone(ck);
        if (NJOBS > 1 || UNITS == 1) return step_parallel(ck, kdone); /* -j 1 -U 1: one forked worker with the whole cap, loading only the files a unit needs */
    }
    for (int k = 1; k <= nkinds(); k++) {
        double t0 = now_s();
        if (OUTDIR && k < kdone) continue; /* not needed: layer kdone is complete on disk */
        LayerStat *ls = &LSTAT[k];
        memset(ls, 0, sizeof *ls);
        if (OUTDIR) {
            /* reload this layer's finished subsets */
            int loaded = 0;
            for (int S = 1; S < 128; S++) {
                if (!in_layer(S, k)) continue;
                char path[4200];
                snprintf(path, sizeof path, "%s/W_%d.bdd", ck, S);
                uint32_t f;
                int it, fi;
                if (file_exists(path) && load_bdd(path, &f, &it, &fi) == 0) GR[GR_CUR + S] = f, have_ck[S] = 1, loaded = 1;
                else GR[GR_CUR + S] = 0, have_ck[S] = 0;
            }
            if (loaded) fprintf(stderr, "  layer %d: reloaded finished subsets from %s\n", k, ck);
            safe_point();
        }
        for (int S = 1; S < 128; S++) {
            if (!in_layer(S, k)) continue;
            if (OUTDIR && have_ck[S]) continue;
            double ts = now_s();
            compute_W(S, ls);
            GR[GR_CUR + S] = GR[GR_ACC];
            GR[GR_ACC] = 0;
            if (OUTDIR) {
                char path[4200];
                snprintf(path, sizeof path, "%s/W_%d.bdd", ck, S);
                save_bdd_path(path, CUR_ITER + 1, 0, GR[GR_CUR + S]);
                log_subset(k, S, now_s() - ts, bdd_size(GR[GR_CUR + S]));
            }
            if (VERBOSE) {
                uint32_t sz = bdd_size(GR[GR_CUR + S]);
                if (sz > ls->maxW) ls->maxW = sz, ls->maxWS = S;
            }
        }
        for (int S = 0; S < 128; S++) GR[GR_PREV + S] = GR[GR_CUR + S], GR[GR_CUR + S] = 0;
        if (OUTDIR) del_layer(ck, k - 1);
        ls->secs = now_s() - t0;
        if (VERBOSE)
            fprintf(stderr,
                    "  layer %d: %.2fs, largest W(S)=%u nodes (S=%d), largest partial AND=%u nodes (after %c into W(%d)), slowest Pre "
                    "%.2fs (%c, S=%d), allocated=%u, RSS %.2f GiB; cumulative rec %.1fs support %.1fs or-in-move %.1fs or-across %.1fs, gcs %llu\n",
                    k, ls->secs, ls->maxW, ls->maxWS, ls->maxPre, PIECE_NAME[ls->maxPreP],
                    ls->maxPreS & ~(1 << ls->maxPreP), ls->slowPre, PIECE_NAME[ls->slowPreP], ls->slowPreS, nused(),
                    maxrss_gib(RUSAGE_SELF), TM_REC, TM_SUP, TM_OR1, TM_OR, (unsigned long long)ngc);
    }
    GR[GR_T1] = GR[GR_PREV + KINDS];
    for (int S = 0; S < 128; S++) GR[GR_PREV + S] = 0;
    uint32_t r = bdd_and(GR[GR_T1], GR[GR_VALID]);
    GR[GR_T1] = 0;
    return r;
}

/* ------------------------------------------------------------------ save and load */

static void save_rec(NMap *m, uint32_t f, FILE *o, uint32_t *next) {
    if (f < 2) return;
    int found;
    nmap_get(m, f, &found);
    if (found) return;
    uint32_t lo = ND[f].lo, hi = ND[f].hi;
    save_rec(m, lo, o, next);
    save_rec(m, hi, o, next);
    uint32_t li = lo, hii = hi;
    if (lo >= 2) li = (uint32_t)*nmap_get(m, lo, &found);
    if (hi >= 2) hii = (uint32_t)*nmap_get(m, hi, &found);
    int lv = (int)var_of(f);
    uint8_t rc[2] = {(uint8_t)LROW[lv], (uint8_t)LCOL[lv]};
    fwrite(rc, 1, 2, o);
    fwrite(&li, 4, 1, o);
    fwrite(&hii, 4, 1, o);
    *nmap_get(m, f, &found) = (*next)++;
}

static int save_bdd_path(const char *path, int iter, int final, uint32_t f) {
    char tmp[4200];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *o = fopen(tmp, "wb");
    if (!o) {
        fprintf(stderr, "cannot write %s: %s\n", tmp, strerror(errno));
        return -1;
    }
    uint32_t n = bdd_size(f);
    fprintf(o, "SYMBDD1 W=%d H=%d K=%u iter=%d final=%d nodes=%u\n", W, H, KINDS, iter, final, n);
    NMap m;
    nmap_init(&m, n);
    uint32_t next = 2;
    save_rec(&m, f, o, &next);
    int found;
    uint32_t root = f < 2 ? f : (uint32_t)*nmap_get(&m, f, &found);
    fwrite(&root, 4, 1, o);
    nmap_free(&m);
    if (fclose(o) != 0 || rename(tmp, path) != 0) return -1;
    return 0;
}

static int save_bdd(const char *dir, int iter, int final, uint32_t f) {
    char path[4096];
    snprintf(path, sizeof path, "%s/B_%d.bdd", dir, iter);
    return save_bdd_path(path, iter, final, f);
}

static int load_bdd(const char *path, uint32_t *out, int *iter, int *final) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int w, h, it, fi;
    unsigned k, n;
    if (fscanf(f, "SYMBDD1 W=%d H=%d K=%u iter=%d final=%d nodes=%u", &w, &h, &k, &it, &fi, &n) != 6 ||
        fgetc(f) != '\n' || w != W || h != H || k != KINDS) {
        fclose(f);
        fprintf(stderr, "%s: header does not match W=%d H=%d K=%u\n", path, W, H, KINDS);
        return -2;
    }
    uint32_t *id = malloc(((size_t)n + 2) * 4);
    id[0] = 0, id[1] = 1;
    for (uint32_t i = 0; i < n; i++) {
        uint8_t rc[2];
        uint32_t li, hi;
        if (fread(rc, 1, 2, f) != 2 || fread(&li, 4, 1, f) != 1 || fread(&hi, 4, 1, f) != 1 || li >= i + 2 ||
            hi >= i + 2) {
            fclose(f);
            free(id);
            return -3;
        }
        if ((i & 0xFFFFF) == 0 && now_s() - T0 > WALL) cut("time");
        uint32_t lv = (uint32_t)LEVEL[rc[0]][rc[1]], a = id[li], b = id[hi];
        if (lv < lvl(a) && lv < lvl(b)) id[i + 2] = mk(lv, a, b);
        else {
            uint32_t x = bdd_var((int)lv);
            uint32_t t1 = bdd_and(x, b);
            uint32_t t0 = bdd_and(bdd_not(x), a);
            id[i + 2] = bdd_or(t0, t1);
        }
    }
    uint32_t root;
    if (fread(&root, 4, 1, f) != 1 || root >= n + 2) {
        fclose(f);
        free(id);
        return -3;
    }
    *out = id[root];
    *iter = it, *final = fi;
    free(id);
    fclose(f);
    return 0;
}

/* ------------------------------------------------------------------ run */

static void print_iter(int i, uint32_t B) {
    char cs[64];
    u128_str(bdd_count(B), cs);
    uint32_t zero[10] = {0};
    printf("ITER %d nodes=%u boards=%s peak_live=%u peak_alloc=%u secs=%.2f root=%s rss=%.2fGiB\n", i, bdd_size(B), cs,
           nlive_peak, nalloc_peak, now_s() - T0, bdd_eval(B, zero) ? "in" : "out", maxrss_gib(RUSAGE_SELF));
    fflush(stdout);
}

static void print_result(int iters, uint32_t B) {
    uint32_t zero[10] = {0};
    printf("SAFE_RESULT H=%d %s root=%s iterations=%d W=%d K=%u\n", H, B ? "NONEMPTY" : "EMPTY",
           bdd_eval(B, zero) ? "in" : "out", iters, W, KINDS);
    fflush(stdout);
}

/* ---- partitioned run (-T 1): every set on disk as a parts file */
static void convert_whole(const char *src, const char *dst) {
    bdd_init();
    uint32_t f;
    int it, fi;
    if (load_bdd(src, &f, &it, &fi) != 0) {
        fprintf(stderr, "cannot convert %s\n", src);
        cut("io");
    }
    GR[GR_T0] = f;
    PartWriter pw;
    char tmp[4300];
    snprintf(tmp, sizeof tmp, "%s.tmp", dst);
    unlink(tmp);
    pw_open(&pw, dst, it, fi);
    for (uint32_t v = 0; v < KEYS; v++) pw_part(&pw, v, v == FULLKEY ? 0 : part_of(f, v));
    pw_close(&pw);
    fprintf(stderr, "  converted %s to parts (%llu part nodes, largest %llu), rss %.2f GiB\n", src,
            (unsigned long long)pw.nodes_total, (unsigned long long)pw.largest, rss_now() / (1 << 30));
    bdd_free();
}
static int have_W(const char *ck, int S) {
    char a[4200], b[4200];
    snprintf(a, sizeof a, "%s/W_%d.parts", ck, S);
    snprintf(b, sizeof b, "%s/W_%d.bdd", ck, S);
    return file_exists(a) || file_exists(b);
}
static void ensure_parts(const char *ck, int S) {
    char a[4200], b[4200];
    snprintf(a, sizeof a, "%s/W_%d.parts", ck, S);
    snprintf(b, sizeof b, "%s/W_%d.bdd", ck, S);
    if (!file_exists(a) && file_exists(b)) {
        convert_whole(b, a);
        unlink(b); /* a converted file (a link to someone else's state only loses this name) */
    }
}

typedef struct { char boards[64]; uint64_t nodes, largest; int root; } PStats;
static PStats parts_stats(const char *path) {
    PStats st = {"", 0, 0, 0};
    bdd_init();
    PartReader r;
    if (pr_open(&r, path) != 0) cut("io");
    u128 total = 0;
    for (uint32_t v = 0; v < KEYS; v++) {
        uint32_t f = pr_load(&r, v);
        GR[GR_T0] = f;
        total += bdd_count(f) >> W;
        if (v == 0) {
            uint32_t zero[10] = {0};
            st.root = bdd_eval(f, zero);
        }
        st.nodes += r.nn[v];
        if (r.nn[v] > st.largest) st.largest = r.nn[v];
        safe_point();
    }
    /* distinct parts only */
    st.nodes = 0;
    for (uint32_t v = 0; v < KEYS; v++) {
        int dup = 0;
        for (uint32_t w = 0; w < v && !dup; w++) dup = r.off[w] == r.off[v];
        if (!dup) st.nodes += r.nn[v];
    }
    u128_str(total, st.boards);
    pr_close(&r);
    bdd_free();
    return st;
}
static void print_parts_iter(int i, const char *path) {
    PStats st = parts_stats(path);
    struct stat sb;
    stat(path, &sb);
    printf("ITER %d boards=%s part_nodes=%llu largest_part=%llu file=%.1fMB root=%s rss=%.2fGiB peak_rss=%.2fGiB secs=%.1f\n", i,
           st.boards, (unsigned long long)st.nodes, (unsigned long long)st.largest, sb.st_size / 1e6, st.root ? "in" : "out",
           rss_now() / (1 << 30), maxrss_gib(RUSAGE_CHILDREN) > maxrss_gib(RUSAGE_SELF) ? maxrss_gib(RUSAGE_CHILDREN) : maxrss_gib(RUSAGE_SELF),
           now_s() - T0);
    fflush(stdout);
}

static int run_parts(const char *dir, int maxiter) {
    if (!ORDER_TOP || ORDER_COL) {
        fprintf(stderr, "-T 1 needs -O top\n");
        return 2;
    }
    char cmd[4200];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", dir);
    if (system(cmd) != 0) return 2;
    OUTDIR = dir;
    build_cases();
    build_pcases();
    printf("CONFIG W=%d H=%d K=%u order=%s partitioned by the top row (%u keys) memcap=%.1fGiB (resident) jobs=%d wall=%.0fs\n",
           W, H, KINDS, order_name(), KEYS, (double)MEMCAP / (1 << 30), NJOBS, WALL > 1e17 ? 0 : WALL);
    int best = -1;
    DIR *d = opendir(dir);
    struct dirent *e;
    while (d && (e = readdir(d))) {
        int i;
        if (sscanf(e->d_name, "B_%d.", &i) == 1 && i > best) best = i;
    }
    if (d) closedir(d);
    char bp[4200], bb[4200];
    int iter = 0, final = 0;
    if (best >= 0) {
        snprintf(bp, sizeof bp, "%s/B_%d.parts", dir, best);
        snprintf(bb, sizeof bb, "%s/B_%d.bdd", dir, best);
        if (!file_exists(bp)) convert_whole(bb, bp);
        PartReader r;
        if (pr_open(&r, bp) != 0) cut("io");
        iter = best, final = r.final;
        pr_close(&r);
        printf("RESUME from %s\n", bp);
    } else {
        bdd_init();
        GR[GR_VALID] = build_valid();
        snprintf(bp, sizeof bp, "%s/B_0.parts", dir);
        PartWriter pw;
        char tmp[4300];
        snprintf(tmp, sizeof tmp, "%s.tmp", bp);
        unlink(tmp);
        pw_open(&pw, bp, 0, 0);
        for (uint32_t v = 0; v < KEYS; v++) pw_part(&pw, v, v == FULLKEY ? 0 : part_of(GR[GR_VALID], v));
        pw_close(&pw);
        bdd_free();
    }
    CUR_ITER = iter;
    print_parts_iter(iter, bp);
    for (;;) {
        if (final) {
            PStats st = parts_stats(bp);
            printf("SAFE_RESULT H=%d %s root=%s iterations=%d W=%d K=%u\n", H, st.nodes == 0 && strcmp(st.boards, "0") == 0 ? "EMPTY" : "NONEMPTY",
                   st.root ? "in" : "out", iter, W, KINDS);
            return 0;
        }
        if (iter >= maxiter) cut("iterations");
        char ck[4200];
        snprintf(ck, sizeof ck, "%s/work_%d", dir, iter + 1);
        mkdir(ck, 0777);
        int kdone = 0;
        for (int k = 1; k <= nkinds(); k++) {
            int all = 1;
            for (int S = 1; S < 128 && all; S++)
                if (in_layer(S, k)) all = have_W(ck, S);
            if (all) kdone = k;
        }
        for (int k = kdone + 1; k <= nkinds(); k++) {
            int todo[128], n = 0;
            for (int S = 1; S < 128; S++)
                if (in_layer(S, k) && !have_W(ck, S)) todo[n++] = S * 8 + 7;
            if (k > 1)
                for (int S = 1; S < 128; S++)
                    if (in_layer(S, k - 1)) ensure_parts(ck, S);
            run_units(todo, n, ck, k, " parts");
            if (k > 1 && !KEEP)
                for (int S = 1; S < 128; S++)
                    if (in_layer(S, k - 1)) {
                        char a[4200];
                        snprintf(a, sizeof a, "%s/W_%d.parts", ck, S);
                        unlink(a);
                    }
        }
        ensure_parts(ck, (int)KINDS);
        /* B_{i+1} = W(KINDS) AND valid, part by part, compared with B_i */
        bdd_init();
        GR[GR_VALID] = build_valid();
        char wp[4200], np[4200];
        snprintf(wp, sizeof wp, "%s/W_%u.parts", ck, KINDS);
        snprintf(np, sizeof np, "%s/B_%d.parts", dir, iter + 1);
        PartReader rw, rb;
        if (pr_open(&rw, wp) != 0 || pr_open(&rb, bp) != 0) cut("io");
        PartWriter pw;
        char tmp[4300];
        snprintf(tmp, sizeof tmp, "%s.tmp", np);
        unlink(tmp);
        pw_open(&pw, np, iter + 1, 0);
        int same = 1, empty = 1;
        for (uint32_t v = 0; v < KEYS; v++) {
            uint32_t f = v == FULLKEY ? 0 : bdd_and(pr_load(&rw, v), part_of(GR[GR_VALID], v));
            GR[GR_T0] = f;
            uint32_t g = pr_load(&rb, v);
            same &= f == g;
            empty &= f == 0;
            pw_part(&pw, v, f);
            GR[GR_T0] = 0;
            safe_point();
        }
        pw.final = same || empty;
        pw_close(&pw);
        pr_close(&rw), pr_close(&rb);
        bdd_free();
        iter++;
        CUR_ITER = iter;
        final = same || empty;
        if (!KEEP) {
            unlink(wp);
            rm_work(dir, iter);
        }
        snprintf(bp, sizeof bp, "%s/B_%d.parts", dir, iter);
        print_parts_iter(iter, bp);
    }
}

static int run_mode(const char *dir, int maxiter) {
    if (PART_MODE) return run_parts(dir, maxiter);
    char cmd[4200];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", dir);
    if (system(cmd) != 0) return 2;
    OUTDIR = dir;
    bdd_init();
    build_cases();
    GR[GR_VALID] = build_valid();
    int total = 0;
    for (int p = 0; p < 7; p++) total += NCASES[p];
    if (BCAP > 0) printf("BOUNDARY rows=%d (bag-boundary boards below this row; EMPTY says nothing about the cap H)\n", BCAP);
    printf("CONFIG W=%d H=%d K=%u order=%s cols=%s vars=%d cases=%d (O %d I %d S %d Z %d T %d L %d J %d) memcap=%.1fGiB "
           "wall=%.0fs (0: none) construction=%d jobs=%d units=%s seed=%d restrict=%d\n",
           W, H, KINDS, order_name(), COLSPEC[0] ? COLSPEC : "natural", NV, total, NCASES[0], NCASES[1],
           NCASES[2], NCASES[3], NCASES[4], NCASES[5], NCASES[6], (double)MEMCAP / (1 << 30), WALL > 1e17 ? 0 : WALL, USE_CASES, NJOBS, UNITS == 1 ? "pairs" : UNITS == 2 ? "auto" : "subsets", SEED, RESTRICT);
    /* resume */
    int best = -1;
    DIR *d = opendir(dir);
    struct dirent *e;
    while (d && (e = readdir(d))) {
        int i;
        char tail[8];
        if (sscanf(e->d_name, "B_%d.bd%1s", &i, tail) == 2 && strcmp(tail, "d") == 0 && strlen(e->d_name) > 6 &&
            strcmp(e->d_name + strlen(e->d_name) - 4, ".bdd") == 0 && i > best)
            best = i;
    }
    if (d) closedir(d);
    int iter = 0, final = 0;
    if (best >= 0) {
        char path[4200];
        snprintf(path, sizeof path, "%s/B_%d.bdd", dir, best);
        uint32_t B;
        int rc = load_bdd(path, &B, &iter, &final);
        if (rc != 0) {
            fprintf(stderr, "cannot resume from %s (code %d)\n", path, rc);
            return 2;
        }
        GR[GR_B] = B;
        printf("RESUME from %s\n", path);
    } else {
        GR[GR_B] = GR[GR_VALID];
        save_bdd(dir, 0, 0, GR[GR_B]);
    }
    CUR_ITER = iter;
    print_iter(iter, GR[GR_B]);
    if (final) {
        print_result(iter, GR[GR_B]);
        return 0;
    }
    for (;;) {
        if (iter >= maxiter) cut("iterations");
        nalloc_peak = nused();
        nlive_peak = 0;
        uint32_t Bn = step();
        iter++;
        CUR_ITER = iter;
        int done = Bn == GR[GR_B] || Bn == 0;
        GR[GR_B] = Bn;
        gc();
        save_bdd(dir, iter, done, Bn);
        if (KEEP) {
        } else if (SEED) {
            rm_work(dir, iter - 1); /* keep work_<iter>: the seeds of the next iteration */
        } else {
            rm_work(dir, iter);
        }
        print_iter(iter, Bn);
        if (done) {
            print_result(iter, Bn);
            return 0;
        }
    }
}

/* ------------------------------------------------------------------ check */

static int selftest_engine(void) {
    uint32_t x = 12345;
    long bad = 0;
    for (long t = 0; t < 1000000; t++) {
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
        Board o1, o2;
        memset(&o1, 0, sizeof o1), memset(&o2, 0, sizeof o2);
        int l1 = -1, l2 = -1;
        int r1 = play(&b, piece, rot, col, &o1, &l1), r2 = play_gen(&b, piece, rot, col, &o2, &l2, 10, 20);
        if (r1 != r2 || (r1 == OUT_PLAYED && (l1 != l2 || memcmp(&o1, &o2, sizeof o1)))) bad++;
    }
    printf("ENGINE play_gen(W=10,H=20) vs lattice play: 1000000 random placements, %ld differ\n", bad);
    return bad == 0;
}

static inline void idx_cols(uint64_t idx, uint32_t *cols) {
    for (int c = 0; c < 10; c++) cols[c] = 0;
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++)
            if (idx >> (r * W + c) & 1) cols[c] |= 1u << r;
}
static inline uint64_t cols_idx(const uint32_t *cols) {
    uint64_t idx = 0;
    for (int r = 0; r < H; r++)
        for (int c = 0; c < W; c++)
            if (cols[c] >> r & 1) idx |= 1ull << (r * W + c);
    return idx;
}

#define GETB(a, i) ((a)[(i) >> 6] >> ((i) & 63) & 1)
#define SETB(a, i) ((a)[(i) >> 6] |= 1ull << ((i) & 63))

static uint64_t NB;
static uint64_t *EVALID;
static uint64_t *SOFF;  /* (b * 7 + p) -> start in SUCC */
static uint32_t *SUCC;

static uint32_t build_tt_rec(const uint64_t *bits, int lv, uint64_t idx) {
    if (lv == NV) return (uint32_t)GETB(bits, idx);
    int pos = LROW[lv] * W + LCOL[lv];
    uint32_t lo = build_tt_rec(bits, lv + 1, idx);
    uint32_t hi = build_tt_rec(bits, lv + 1, idx | 1ull << pos);
    return mk((uint32_t)lv, lo, hi);
}

static int compare_set(const char *what, uint32_t f, const uint64_t *bits) {
    uint32_t cols[10];
    uint64_t ne = 0, ns = 0, diff = 0, first = UINT64_MAX;
    for (uint64_t b = 0; b < NB; b++) {
        idx_cols(b, cols);
        int s = bdd_eval(f, cols), x = (int)GETB(bits, b);
        ns += (uint64_t)s, ne += (uint64_t)x;
        if (s != x) {
            diff++;
            if (first == UINT64_MAX) first = b;
        }
    }
    char cs[64];
    u128_str(bdd_count(f), cs);
    int ok = diff == 0 && strtoull(cs, NULL, 10) == ne;
    if (!ok || VERBOSE)
        printf("  %s: explicit %llu, symbolic count %s (eval %llu), %llu boards differ%s\n", what,
               (unsigned long long)ne, cs, (unsigned long long)ns, (unsigned long long)diff, ok ? "" : "  MISMATCH");
    if (!ok && first != UINT64_MAX) {
        idx_cols(first, cols);
        printf("  first differing board (columns, bit 0 floor):");
        for (int c = 0; c < W; c++) printf(" %u", cols[c]);
        printf("  explicit=%d symbolic=%d\n", (int)GETB(bits, first), bdd_eval(f, cols));
    }
    return ok;
}

static int check_config(int trials) {
    double t0 = now_s();
    NB = 1ull << (W * H);
    size_t words = (size_t)((NB + 63) / 64);
    EVALID = calloc(words, 8);
    SOFF = malloc(((size_t)NB * 7 + 1) * 8);
    size_t scap = (size_t)NB * 8 + 16, sn = 0;
    SUCC = malloc(scap * 4);
    uint32_t cols[10];
    for (uint64_t b = 0; b < NB; b++) {
        idx_cols(b, cols);
        int ok = 1;
        for (int r = 0; r < H; r++) {
            int full = 1;
            for (int c = 0; c < W; c++) full &= (int)(cols[c] >> r & 1);
            if (full) ok = 0;
        }
        if (ok) SETB(EVALID, b);
        for (int p = 0; p < 7; p++) {
            SOFF[b * 7 + p] = sn;
            if (!ok || !(KINDS >> p & 1)) continue;
            size_t s0 = sn;
            for (int rot = 0; rot < NROT[p]; rot++)
                for (int c = 0; c <= W - SHAPES[p][rot].width; c++) {
                    Board in, out;
                    memset(&in, 0, sizeof in);
                    memcpy(in.c, cols, sizeof cols);
                    int lines;
                    if (play_gen(&in, p, rot, c, &out, &lines, W, H) != OUT_PLAYED) continue;
                    uint32_t ni = (uint32_t)cols_idx(out.c);
                    int dup = 0;
                    for (size_t q = s0; q < sn; q++) dup |= SUCC[q] == ni;
                    if (dup) continue;
                    if (sn == scap) SUCC = realloc(SUCC, (scap *= 2) * 4);
                    SUCC[sn++] = ni;
                }
        }
    }
    SOFF[NB * 7] = sn;
    bdd_init();
    build_cases();
    if (PART_MODE) {
        if (!ORDER_TOP || ORDER_COL) {
            printf("CHECK W=%d H=%d B=%d K=%u order=%s: skipped (the partitioned path needs -O top)\n", W, H, BCAP, KINDS,
                   order_name());
            free(EVALID), free(SOFF), free(SUCC);
            return 1;
        }
        build_pcases();
    }
    GR[GR_VALID] = build_valid();
    /* explicit boundary universe: EVALID, or with -b its boards below row BCAP */
    uint64_t *EB = EVALID;
    if (BCAP > 0) {
        EB = calloc(words, 8);
        for (uint64_t b = 0; b < NB; b++) {
            if (!GETB(EVALID, b)) continue;
            idx_cols(b, cols);
            int low = 1;
            for (int c = 0; c < W; c++) low &= (cols[c] >> BCAP) == 0;
            if (low) SETB(EB, b);
        }
    }
    int ok = compare_set("valid", GR[GR_VALID], EB);
    /* Pre on random targets */
    uint64_t *T = calloc(words, 8), *P = calloc(words, 8), *A = calloc(words, 8);
    uint32_t x = 777u + (uint32_t)(W * 31 + H);
    for (int t = 0; t < trials && ok; t++) {
        uint32_t dens = t % 3 == 0 ? 50 : t % 3 == 1 ? 90 : 99; /* percent of valid boards kept */
        memset(T, 0, words * 8);
        for (uint64_t b = 0; b < NB; b++)
            if (GETB(EVALID, b) && xs_next(&x) % 100u < dens) SETB(T, b);
        GR[GR_T0] = build_tt_rec(T, 0, 0);
        memset(A, 0, words * 8);
        for (uint64_t b = 0; b < NB; b++)
            if (xs_next(&x) % 100u < 60) SETB(A, b);
        GR[GR_A] = build_tt_rec(A, 0, 0);
        for (int p = 0; p < 7 && ok; p++) {
            if (!(KINDS >> p & 1)) continue;
            memset(P, 0, words * 8);
            for (uint64_t b = 0; b < NB; b++)
                for (uint64_t q = SOFF[b * 7 + p]; q < SOFF[b * 7 + p + 1]; q++)
                    if (GETB(T, SUCC[q])) {
                        SETB(P, b);
                        break;
                    }
            char what[96];
            GR[GR_T1] = pre(p, GR[GR_T0]);
            snprintf(what, sizeof what, "per-case Pre_%c(random T, %u%%)", PIECE_NAME[p], dens);
            ok &= compare_set(what, GR[GR_T1], P);
            GR[GR_T1] = pre_and(p, GR[GR_T0], 1);
            snprintf(what, sizeof what, "n-ary Pre_%c(random T, %u%%)", PIECE_NAME[p], dens);
            ok &= compare_set(what, GR[GR_T1], P);
            GR[GR_T1] = pre_moves(p, GR[GR_T0], 1);
            snprintf(what, sizeof what, "per-move Pre_%c(random T, %u%%)", PIECE_NAME[p], dens);
            ok &= compare_set(what, GR[GR_T1], P);
            for (size_t w = 0; w < words; w++) P[w] &= A[w];
            GR[GR_T1] = pre_moves(p, GR[GR_T0], GR[GR_A]);
            snprintf(what, sizeof what, "per-move Pre_%c(random T, %u%%) AND random acc", PIECE_NAME[p], dens);
            ok &= compare_set(what, GR[GR_T1], P);
            GR[GR_T1] = pre_and(p, GR[GR_T0], GR[GR_A]);
            snprintf(what, sizeof what, "n-ary Pre_%c(random T, %u%%) AND random acc", PIECE_NAME[p], dens);
            ok &= compare_set(what, GR[GR_T1], P);
            GR[GR_T1] = 0;
        }
        GR[GR_T0] = 0;
        GR[GR_A] = 0;
    }
    /* the iteration side by side */
    uint64_t *Wb[128];
    for (int S = 0; S < 128; S++) Wb[S] = NULL;
    uint64_t *B = calloc(words, 8);
    memcpy(B, EB, words * 8);
    GR[GR_B] = GR[GR_VALID];
    int it = 0;
    for (; ok; it++) {
        char what[64];
        snprintf(what, sizeof what, "B_%d", it);
        ok &= compare_set(what, GR[GR_B], B);
        if (!ok) break;
        /* explicit step */
        for (int S = 0; S < 128; S++) {
            if (S & ~(int)KINDS) continue;
            if (!Wb[S]) Wb[S] = calloc(words, 8);
        }
        memcpy(Wb[0], B, words * 8);
        for (int k = 1; k <= nkinds(); k++)
            for (int S = 1; S < 128; S++) {
                if ((S & ~(int)KINDS) || __builtin_popcount((unsigned)S) != k) continue;
                memset(Wb[S], 0, words * 8);
                for (uint64_t b = 0; b < NB; b++) {
                    if (!GETB(EVALID, b)) continue;
                    int all = 1;
                    for (int p = 0; p < 7 && all; p++) {
                        if (!(S >> p & 1)) continue;
                        const uint64_t *Tp = Wb[S & ~(1 << p)];
                        int any = 0;
                        for (uint64_t q = SOFF[b * 7 + p]; q < SOFF[b * 7 + p + 1] && !any; q++) any = (int)GETB(Tp, SUCC[q]);
                        all = any;
                    }
                    if (all) SETB(Wb[S], b);
                }
            }
        for (size_t i = 0; i < words; i++) Wb[KINDS][i] &= EB[i];
        int same = memcmp(Wb[KINDS], B, words * 8) == 0;
        memcpy(B, Wb[KINDS], words * 8);
        uint32_t Bn = step();
        int ssame = Bn == GR[GR_B];
        GR[GR_B] = Bn;
        if (same != ssame) {
            printf("  fixed point reached at different iterations\n");
            ok = 0;
        }
        if (same) {
            snprintf(what, sizeof what, "B_%d (fixed)", it + 1);
            ok &= compare_set(what, GR[GR_B], B);
            break;
        }
    }
    uint64_t cnt = 0;
    for (size_t i = 0; i < words; i++) cnt += (uint64_t)__builtin_popcountll(B[i]);
    uint32_t zero[10] = {0};
    printf("CHECK W=%d H=%d B=%d K=%u order=%s cols=%s: %s, %d iterations to the fixed point, safe boards %llu, root=%s, "
           "%zu successor entries, %.1fs\n",
           W, H, BCAP, KINDS, order_name(), COLSPEC[0] ? COLSPEC : "natural", ok ? "agree" : "DISAGREE", it + 1, (unsigned long long)cnt,
           GETB(B, 0) ? "in" : "out", sn, now_s() - t0);
    (void)zero;
    fflush(stdout);
    for (int S = 0; S < 128; S++) free(Wb[S]);
    if (EB != EVALID) free(EB);
    free(B), free(T), free(P), free(A), free(EVALID), free(SOFF), free(SUCC);
    return ok;
}

/* ------------------------------------------------------------------ split (measurement) */

/* Distinct nodes at level >= K reached from f through levels < K (the parts of f under the key
 * made of the first K levels), with the number of key assignments reaching each. */
typedef struct { uint32_t node; double keys; } Front;
static Front *FR;
static uint32_t nfr, frcap;
static void front_rec(uint32_t f, int lv, int K, double mult) {
    if ((int)lvl(f) >= K) {
        mult *= (double)(1ull << (K - lv));
        for (uint32_t i = 0; i < nfr; i++)
            if (FR[i].node == f) {
                FR[i].keys += mult;
                return;
            }
        if (nfr == frcap) FR = realloc(FR, (size_t)(frcap = frcap ? frcap * 2 : 1024) * sizeof(Front));
        FR[nfr++] = (Front){f, mult};
        return;
    }
    int l = (int)var_of(f);
    mult *= (double)(1ull << (l - lv));
    front_rec(ND[f].lo, l + 1, K, mult);
    front_rec(ND[f].hi, l + 1, K, mult);
}

/* f with the cells of row r fixed to the bits of v (cofactor; memo in the computed cache) */
static int COF_ROW = 0;
static uint32_t COF_V = 0, COF_GEN = 0;
static uint32_t cof_rec(uint32_t f) {
    if (f < 2) return f;
    int lv = (int)var_of(f);
    if (LROW[lv] == COF_ROW) return cof_rec((COF_V >> LCOL[lv] & 1) ? ND[f].hi : ND[f].lo);
    uint32_t key = OP_REC + COF_GEN;
    CEnt *e = cslot(f, 0x7FFFFFFF, key);
    if (e->a == f && e->b == 0x7FFFFFFF && e->c == key) return e->r;
    uint32_t lo = ND[f].lo, hi = ND[f].hi;
    uint32_t a = cof_rec(lo);
    uint32_t b = cof_rec(hi);
    uint32_t r = mk((uint32_t)lv, a, b);
    e = cslot(f, 0x7FFFFFFF, key);
    *e = (CEnt){f, 0x7FFFFFFF, key, r};
    return r;
}

static int split_mode(const char *file, const char *prefixes, int cofrow, int samples) {
    bdd_init();
    double t0 = now_s();
    uint32_t f;
    int it, fi;
    int rc = load_bdd(file, &f, &it, &fi);
    if (rc) {
        fprintf(stderr, "load failed %d\n", rc);
        return 2;
    }
    GR[GR_T0] = f;
    char cs[64];
    u128_str(bdd_count(f), cs);
    uint32_t whole = bdd_size(f);
    printf("SPLIT %s order=%s cols=%s nodes=%u boards=%s load=%.1fs rss=%.2fGiB\n", file, order_name(),
           COLSPEC[0] ? COLSPEC : "natural", whole, cs, now_s() - t0, maxrss_gib(RUSAGE_SELF));
    fflush(stdout);
    uint32_t x = 12345;
    for (const char *q = prefixes; q && *q;) {
        int K = atoi(q);
        while (*q && *q != ',') q++;
        if (*q == ',') q++;
        double t1 = now_s();
        nfr = 0;
        front_rec(f, 0, K, 1.0);
        /* sizes: exact when few parts, else the parts of key 0 and of `samples` random keys */
        uint32_t maxp = 0, maxi = 0;
        double sum = 0, sampled = 0;
        int exact = nfr <= (uint32_t)samples;
        uint32_t *pick = malloc((size_t)(exact ? nfr : (uint32_t)samples + 1) * 4), np = 0;
        if (exact) {
            for (uint32_t i = 0; i < nfr; i++) pick[np++] = i;
        } else {
            for (int sidx = 0; sidx <= samples; sidx++) {
                uint32_t g = f;
                while ((int)lvl(g) < K) {
                    int bit = sidx == 0 ? 0 : (int)(xs_next(&x) & 1);
                    g = bit ? ND[g].hi : ND[g].lo;
                }
                for (uint32_t i = 0; i < nfr; i++)
                    if (FR[i].node == g) {
                        pick[np++] = i;
                        break;
                    }
            }
        }
        for (uint32_t j = 0; j < np; j++) {
            uint32_t sz = bdd_size(FR[pick[j]].node);
            sum += sz;
            sampled++;
            if (sz > maxp) maxp = sz, maxi = pick[j];
        }
        double keys0 = 0;
        for (uint32_t i = 0; i < nfr; i++)
            if (FR[i].node == FR[pick[0]].node) keys0 = FR[i].keys;
        printf("  prefix %d levels: %u distinct parts, largest %s %u nodes (%.1f%% of whole, keys %.0f), sum of parts %s "
               "%.0f (%.2fx whole), part of key 0: %u nodes, %.1fs\n",
               K, nfr, exact ? "exact" : "sampled", maxp, 100.0 * maxp / whole, FR[maxi].keys,
               exact ? "exact" : "estimated", exact ? sum : sum / sampled * nfr, (exact ? sum : sum / sampled * nfr) / whole,
               bdd_size(FR[pick[0]].node), now_s() - t1);
        (void)keys0;
        free(pick);
        fflush(stdout);
    }
    if (cofrow >= 0) {
        double t1 = now_s();
        COF_ROW = cofrow;
        uint32_t maxp = 0, maxv = 0;
        double sum = 0;
        int n = 0;
        for (int sidx = 0; sidx <= samples; sidx++) {
            uint32_t v = sidx == 0 ? 0 : xs_next(&x) & ((1u << W) - 1);
            if (v == (1u << W) - 1) continue;
            COF_V = v;
            COF_GEN++;
            GR[GR_T1] = cof_rec(f);
            uint32_t sz = bdd_size(GR[GR_T1]);
            if (sidx == 0) printf("  row %d cofactor, key 0 (empty row): %u nodes\n", cofrow, sz);
            sum += sz, n++;
            if (sz > maxp) maxp = sz, maxv = v;
            GR[GR_T1] = 0;
            safe_point();
        }
        printf("  row %d cofactors: %d sampled keys, largest %u nodes (%.1f%% of whole, key %u), mean %.0f, est. sum of 1023 "
               "parts %.2fx whole, %.1fs\n",
               cofrow, n, maxp, 100.0 * maxp / whole, maxv, sum / n, sum / n * ((1 << W) - 1) / whole, now_s() - t1);
    }
    printf("  rss=%.2fGiB\n", maxrss_gib(RUSAGE_SELF));
    return 0;
}

/* cmp: two sets (parts or whole files) compared part by part in one manager (equal node = equal set) */
static uint32_t load_part_any(PartReader *r, uint32_t *whole, uint32_t v) {
    if (r->f) return pr_load(r, v);
    return v == FULLKEY ? 0 : part_of(*whole, v);
}
static int cmp_mode(const char *a, const char *b) {
    build_cases();
    KEYS = 1u << W, FULLKEY = KEYS - 1;
    bdd_init();
    PartReader ra = {0}, rb = {0};
    uint32_t wa = 0, wb = 0;
    int it, fi;
    if (strstr(a, ".parts")) { if (pr_open(&ra, a)) cut("io"); } else if (load_bdd(a, &wa, &it, &fi)) cut("io");
    GR[GR_T0] = wa;
    if (strstr(b, ".parts")) { if (pr_open(&rb, b)) cut("io"); } else if (load_bdd(b, &wb, &it, &fi)) cut("io");
    GR[GR_T1] = wb;
    uint32_t eq = 0, ne = 0;
    u128 ca = 0, cb = 0;
    uint64_t na = 0, nb = 0;
    for (uint32_t v = 0; v < KEYS; v++) {
        uint32_t m = root_mark();
        uint32_t x = load_part_any(&ra, &wa, v);
        root_push(x);
        uint32_t y = load_part_any(&rb, &wb, v);
        root_push(y);
        if (x == y) eq++;
        else ne++;
        ca += bdd_count(x) >> W, cb += bdd_count(y) >> W;
        na += bdd_size(x), nb += bdd_size(y);
        root_reset(m);
        safe_point();
    }
    char sa[64], sb[64];
    u128_str(ca, sa), u128_str(cb, sb);
    printf("CMP %s vs %s: %u parts equal, %u differ; boards %s vs %s; part nodes %llu vs %llu\n", a, b, eq, ne, sa, sb,
           (unsigned long long)na, (unsigned long long)nb);
    return ne != 0;
}

/* upgrade: rewrite a SYMPARTS1 file (index first, no key records) as SYMPARTS2, in place */
static int upgrade_mode(const char *path) {
    KEYS = 1u << W, FULLKEY = KEYS - 1;
    FILE *f = fopen(path, "rb");
    if (!f) return 2;
    int w, h, it, fi;
    unsigned k, keys;
    if (fscanf(f, "SYMPARTS1 W=%d H=%d K=%u iter=%d final=%d keys=%u", &w, &h, &k, &it, &fi, &keys) != 6 || fgetc(f) != '\n' ||
        w != W || h != H || k != KINDS || keys != KEYS) {
        fclose(f);
        fprintf(stderr, "%s: not a SYMPARTS1 file of this configuration\n", path);
        return 2;
    }
    uint64_t *off = malloc((size_t)KEYS * 8);
    uint32_t *nn = malloc((size_t)KEYS * 4);
    if (fread(off, 8, KEYS, f) != KEYS || fread(nn, 4, KEYS, f) != KEYS) return 2;
    setvbuf(f, NULL, _IOFBF, 1 << 20);
    char out[4300];
    snprintf(out, sizeof out, "%s.v2tmp", path);
    FILE *o = fopen(out, "wb");
    setvbuf(o, NULL, _IOFBF, 1 << 20);
    fprintf(o, "SYMPARTS2 W=%d H=%d K=%u iter=%d keys=%u\n", W, H, KINDS, it, KEYS);
    uint64_t *noff = calloc(KEYS, 8);
    for (uint32_t v = 0; v < KEYS; v++) {
        put_varint(o, (uint64_t)v + 1);
        if (off[v] < 2) {
            put_varint(o, off[v]);
            noff[v] = off[v];
            continue;
        }
        uint32_t same = UINT32_MAX;
        for (uint32_t u = 0; u < v && same == UINT32_MAX; u++)
            if (off[u] == off[v]) same = u;
        if (same != UINT32_MAX) {
            put_varint(o, 2);
            put_varint(o, same);
            noff[v] = noff[same];
            continue;
        }
        put_varint(o, 3);
        noff[v] = (uint64_t)ftell(o);
        fseek(f, (long)off[v], SEEK_SET);
        uint64_t n = get_varint(f);
        put_varint(o, n);
        for (uint64_t i = 0; i < n; i++) {
            fputc(fgetc(f), o);
            put_varint(o, get_varint(f));
            put_varint(o, get_varint(f));
        }
        put_varint(o, get_varint(f));
    }
    put_varint(o, 0);
    uint64_t pos = (uint64_t)ftell(o);
    fwrite(noff, 8, KEYS, o);
    fwrite(nn, 4, KEYS, o);
    int32_t fin = fi;
    fwrite(&pos, 8, 1, o);
    fwrite(&fin, 4, 1, o);
    fwrite("PEND", 1, 4, o);
    fclose(f);
    if (fclose(o) != 0 || rename(out, path) != 0) return 2;
    free(off), free(nn), free(noff);
    return 0;
}

/* ------------------------------------------------------------------ export and extract
 *
 * export -o FILE [-n LIMIT] PARTS
 *   Writes every board of a parts file as one line of ten column words (bit r of word c = cell
 *   (r, c), r = 0 the floor: the board format of lattice.c and family.txt) and prints
 *   EXPORT_OK boards=<n> when the boards written equal the set's exact count (the count the run
 *   printed). W, H and the kinds are read from the file header. Refuses above LIMIT boards
 *   (default 5,000,000).
 *
 * extract -H H -k MASK -o DIR [-b "c0 .. c9"] [-m count|worst] [-x 0|1|2] PARTS
 *   B = the set of PARTS, used only as a membership oracle (the diagram evaluated on one
 *   explicit board). From the start board (default empty) a family F is grown first in first
 *   out: each board of F gets, by explicit exact search over one bag (every kind of MASK in
 *   every order, every placement by `play`, every board inside the bag within H rows), a
 *   strategy, memoryless in (board, kinds left), whose end boards all lie in F or B; its new
 *   end boards join F. No such strategy prints EXTRACT_FAIL with the board (expected when B
 *   is not a fixed point). The strategy is chosen by exact dynamic programming over
 *   (board, kinds left), minimising lexicographically
 *     -m count (default): (orders ending outside F, sum over those orders of key(end board)),
 *     -m worst:           (max over orders of 0 in F / 1 + key(end board), orders outside F),
 *   where key = 32 * cells + height, the global preference among boards (fewer cells, then
 *   lower height); remaining ties go to the move whose successor board is smaller in
 *   (cells, height, columns lexicographically), then to the first move in (rotation, column)
 *   order, so a state's choice depends only on the state and F. Shrink (-x 1, default):
 *   rank F by discovery order, re-solve every board with end boards restricted to F at cost
 *   rank (summed under count, max then sum under worst), keep the boards reachable from the
 *   start board, and repeat until nothing is dropped. -x 2 re-ranks F after every round by
 *   popularity (the start board first, then by the number of family boards whose strategy
 *   lands there) and stops after two rounds without a drop; -x 0 keeps the grown F. Each
 *   round only keeps boards reachable under strategies into the previous F, so every round's
 *   F is closed. Writes DIR/family.txt (the start board
 *   first) and DIR/table.txt (per board an R row, its E rows and L rows, lattice.c's
 *   LATTICE_STRATEGY format, the bag mask counting down from MASK).
 *   Then an independent pass (`xverify`: separate code from the search, rereading both files)
 *   replays every E row with `play`, rejects conflicting rows, and from every family board
 *   follows the table along every order of the bag, requiring every end board in the family:
 *   EXTRACT_OK boards=<n> edges=<distinct (board, mask, piece) rows> or EXTRACT_VERIFY_FAIL.
 *   The verifier checks the real game (row 20); the cap H only limits the search. A closed
 *   family of a sub-bag game (MASK < 127) is a calibration result, not one of the 7-bag game. */

static int set_cols(const char *spec);

static int xparts_header(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int w, h, it;
    unsigned k, keys;
    int ok = fscanf(f, "SYMPARTS2 W=%d H=%d K=%u iter=%d keys=%u", &w, &h, &k, &it, &keys) == 5;
    fclose(f);
    if (!ok || w < 1 || w > 10 || h < 1 || h > 24 || keys != 1u << w) return -2;
    W = w, H = h, KINDS = k;
    return it;
}

/* every part of PARTS in XR[0 .. KEYS) */
static void xload_parts(const char *path) {
    set_cols(NULL);
    ORDER_TOP = 1, ORDER_COL = 0;
    set_order();
    KEYS = 1u << W, FULLKEY = KEYS - 1;
    bdd_init();
    PartReader r;
    if (pr_open(&r, path) != 0) {
        fprintf(stderr, "cannot read %s as a SYMPARTS2 file with W=%d H=%d K=%u\n", path, W, H, KINDS);
        exit(2);
    }
    xr_alloc(KEYS);
    for (uint32_t v = 0; v < KEYS; v++) {
        XR[v] = pr_load(&r, v);
        safe_point();
    }
    pr_close(&r);
}

static u128 xparts_count(void) {
    u128 t = 0;
    for (uint32_t v = 0; v < KEYS; v++) t += bdd_count(XR[v]) >> W;
    return t;
}

static void xprint_board(FILE *f, const Board *b) {
    for (int k = 0; k < 10; k++) fprintf(f, k ? " %u" : "%u", b->c[k]);
}

static uint64_t xenum(uint32_t f, int lv, uint32_t *col, FILE *o) {
    if (f == 0) return 0;
    if (lv == NV) {
        for (int k = 0; k < W; k++) fprintf(o, k ? " %u" : "%u", col[k]);
        fputc('\n', o);
        return 1;
    }
    uint32_t lo = f, hi = f;
    if ((int)lvl(f) == lv) lo = ND[f].lo, hi = ND[f].hi;
    int r = LROW[lv], c = LCOL[lv];
    uint64_t n = xenum(lo, lv + 1, col, o);
    col[c] |= 1u << r;
    n += xenum(hi, lv + 1, col, o);
    col[c] &= ~(1u << r);
    return n;
}

static int export_mode(const char *out, const char *path, uint64_t limit) {
    if (xparts_header(path) < 0) {
        fprintf(stderr, "%s: not a SYMPARTS2 file\n", path);
        return 2;
    }
    xload_parts(path);
    u128 total = xparts_count();
    char cs[64];
    u128_str(total, cs);
    if (total > (u128)limit) {
        printf("EXPORT_REFUSED boards=%s above the limit %llu (-n)\n", cs, (unsigned long long)limit);
        return 1;
    }
    FILE *o = fopen(out, "w");
    if (!o) {
        fprintf(stderr, "cannot write %s\n", out);
        return 2;
    }
    setvbuf(o, NULL, _IOFBF, 1 << 20);
    uint64_t n = 0;
    for (uint32_t v = 0; v < KEYS; v++) {
        uint32_t col[10] = {0};
        for (int c = 0; c < W; c++)
            if (v >> c & 1) col[c] |= 1u << (H - 1);
        n += xenum(XR[v], W, col, o);
    }
    if (fclose(o) != 0) return 2;
    int ok = (u128)n == total;
    printf("%s boards=%llu count=%s W=%d H=%d K=%u file=%s\n", ok ? "EXPORT_OK" : "EXPORT_FAIL", (unsigned long long)n, cs,
           W, H, KINDS, out);
    return ok ? 0 : 1;
}

/* ---- boards: preference, hashing, sets */
static int xcells(const Board *b) {
    int n = 0;
    for (int k = 0; k < 10; k++) n += __builtin_popcount(b->c[k]);
    return n;
}
static int xheight(const Board *b) {
    uint32_t a = 0;
    for (int k = 0; k < 10; k++) a |= b->c[k];
    return height_of(a);
}
static uint64_t xkey(const Board *b) { return (uint64_t)xcells(b) * 32 + (uint64_t)xheight(b); }
static int xboard_cmp(const Board *a, const Board *b) { /* the global preference: smaller first */
    uint64_t ka = xkey(a), kb = xkey(b);
    if (ka != kb) return ka < kb ? -1 : 1;
    for (int k = 0; k < 10; k++)
        if (a->c[k] != b->c[k]) return a->c[k] < b->c[k] ? -1 : 1;
    return 0;
}
static int xboard_qcmp(const void *a, const void *b) { return xboard_cmp(a, b); }
static int u64_cmp(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}
static inline uint64_t xhash(const Board *b, uint32_t S) {
    uint64_t h = 0x9E3779B97F4A7C15ull * (S + 1);
    for (int k = 0; k < 10; k++) {
        h ^= b->c[k];
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    }
    return h;
}
static inline int xwithin(const Board *b) {
    for (int k = 0; k < 10; k++)
        if (b->c[k] >> H) return 0;
    return 1;
}
static int xin_B(const Board *b) {
    if (!xwithin(b)) return 0;
    uint32_t v = 0;
    for (int c = 0; c < 10; c++) v |= (b->c[c] >> (H - 1) & 1u) << c;
    return bdd_eval(XR[v], b->c);
}

typedef struct {
    Board *b;
    uint32_t *slot; /* index + 1, 0 empty */
    uint32_t n, cap, bcap;
} BSet;
static void bset_init(BSet *s) {
    s->n = 0, s->cap = 1024, s->bcap = 512;
    s->slot = calloc(s->cap, 4);
    s->b = malloc((size_t)s->bcap * sizeof(Board));
    if (!s->slot || !s->b) cut("memory");
}
static void bset_free(BSet *s) { free(s->slot), free(s->b), memset(s, 0, sizeof *s); }
static int64_t bset_find(const BSet *s, const Board *b) {
    uint32_t h = (uint32_t)xhash(b, 0) & (s->cap - 1);
    while (s->slot[h]) {
        if (!memcmp(&s->b[s->slot[h] - 1], b, sizeof *b)) return s->slot[h] - 1;
        h = (h + 1) & (s->cap - 1);
    }
    return -1;
}
static int bset_add(BSet *s, const Board *b) { /* 1 when new */
    if (bset_find(s, b) >= 0) return 0;
    if (s->n == s->bcap) {
        s->bcap *= 2;
        s->b = realloc(s->b, (size_t)s->bcap * sizeof(Board));
        if (!s->b) cut("memory");
    }
    if (2 * (s->n + 1) > s->cap) {
        s->cap *= 2;
        free(s->slot);
        s->slot = calloc(s->cap, 4);
        if (!s->slot) cut("memory");
        for (uint32_t i = 0; i < s->n; i++) {
            uint32_t h = (uint32_t)xhash(&s->b[i], 0) & (s->cap - 1);
            while (s->slot[h]) h = (h + 1) & (s->cap - 1);
            s->slot[h] = i + 1;
        }
    }
    s->b[s->n] = *b;
    uint32_t h = (uint32_t)xhash(b, 0) & (s->cap - 1);
    while (s->slot[h]) h = (h + 1) & (s->cap - 1);
    s->slot[h] = ++s->n;
    return 1;
}

/* ---- the one-bag search: memo over (board, kinds left), cleared per root by generation */
#define XINF UINT64_MAX
typedef struct { uint64_t a, x; } XVal;
typedef struct {
    Board b;
    uint32_t gen, wgen;
    uint8_t S, mv[7];
    XVal v;
} XEnt;
static XEnt *XM;
static uint64_t xmcap, xmn, XSTATES;
static uint32_t XGEN = 0, XWGEN = 0;
static int XRULE = 0;  /* 0 count, 1 worst */
static int XPHASE = 0; /* 0 grow (ends in F or B), 1 restrict (ends in F, cost = rank) */
static BSet XF;        /* the family, in discovery order */

static void xmemo_new(void) {
    XGEN++;
    xmn = 0;
    if (!XM) {
        xmcap = 1u << 16;
        XM = calloc(xmcap, sizeof(XEnt));
        if (!XM) cut("memory");
    }
}
static uint64_t xmemo_slot(const Board *b, uint32_t S, int *found) {
    uint64_t h = xhash(b, S) & (xmcap - 1);
    while (XM[h].gen == XGEN) {
        if (XM[h].S == S && !memcmp(&XM[h].b, b, sizeof *b)) {
            *found = 1;
            return h;
        }
        h = (h + 1) & (xmcap - 1);
    }
    *found = 0;
    return h;
}
static void xmemo_grow(void) {
    uint64_t nc = xmcap * 2;
    if ((double)nc * sizeof(XEnt) > 0.6 * (double)MEMCAP) cut("memory");
    XEnt *n = calloc(nc, sizeof(XEnt));
    if (!n) cut("memory");
    for (uint64_t i = 0; i < xmcap; i++)
        if (XM[i].gen == XGEN) {
            uint64_t h = xhash(&XM[i].b, XM[i].S) & (nc - 1);
            while (n[h].gen == XGEN) h = (h + 1) & (nc - 1);
            n[h] = XM[i];
        }
    free(XM);
    XM = n, xmcap = nc;
}

static XVal xleaf(const Board *b) {
    int64_t i = bset_find(&XF, b);
    if (XPHASE == 1) return i < 0 ? (XVal){XINF, XINF} : (XVal){(uint64_t)i, (uint64_t)i};
    if (i >= 0) return (XVal){0, 0};
    if (!xin_B(b)) return (XVal){XINF, XINF};
    uint64_t k = xkey(b);
    return XRULE == 0 ? (XVal){1, k} : (XVal){k + 1, 1};
}
static inline int xless(XVal p, XVal q) { return p.a < q.a || (p.a == q.a && p.x < q.x); }

static XVal xsolve(const Board *b, uint32_t S) {
    int found;
    uint64_t h = xmemo_slot(b, S, &found);
    if (found) return XM[h].v;
    XVal v = {0, 0};
    uint8_t mv[7];
    memset(mv, 255, sizeof mv);
    if (!S) v = xleaf(b);
    else
        for (int p = 0; p < 7; p++) {
            if (!(S >> p & 1)) continue;
            XVal best = {XINF, XINF};
            Board bb = {{0}};
            int bm = 255;
            for (int rot = 0; rot < NROT[p]; rot++)
                for (int col = 0; col < 10; col++) {
                    Board nb;
                    int lines;
                    if (play(b, p, rot, col, &nb, &lines) != OUT_PLAYED || !xwithin(&nb)) continue;
                    XVal c = xsolve(&nb, S & ~(1u << p));
                    if (c.a == XINF) continue;
                    if (bm == 255 || xless(c, best) || (!xless(best, c) && xboard_cmp(&nb, &bb) < 0))
                        best = c, bb = nb, bm = rot * 16 + col;
                }
            if (bm == 255) {
                v = (XVal){XINF, XINF};
                break;
            }
            if (XRULE == 0) v.a += best.a; /* count: sum over the kinds drawn next */
            else if (best.a > v.a) v.a = best.a; /* worst: max */
            v.x += best.x;
            mv[p] = (uint8_t)bm;
        }
    if ((xmn + 1) * 10 > xmcap * 7) xmemo_grow();
    h = xmemo_slot(b, S, &found);
    XM[h].b = *b, XM[h].S = (uint8_t)S, XM[h].gen = XGEN, XM[h].wgen = 0, XM[h].v = v;
    memcpy(XM[h].mv, mv, sizeof mv);
    xmn++, XSTATES++;
    return v;
}

/* Follows the solved strategy from (b, S): adds end boards to *ends, writes E rows to o
 * (when o), counts rows. Every state reached was solved by xsolve. */
static long xwalk(const Board *b, uint32_t S, BSet *ends, FILE *o) {
    if (!S) {
        bset_add(ends, b);
        return 0;
    }
    int found;
    uint64_t h = xmemo_slot(b, S, &found);
    if (!found || XM[h].v.a == XINF) {
        fprintf(stderr, "extract: internal error, unsolved state on a strategy\n");
        exit(4);
    }
    if (XM[h].wgen == XWGEN) return 0;
    XM[h].wgen = XWGEN;
    uint8_t mv[7];
    memcpy(mv, XM[h].mv, sizeof mv);
    long rows = 0;
    for (int p = 0; p < 7; p++) {
        if (!(S >> p & 1)) continue;
        Board nb;
        int lines, rot = mv[p] / 16, col = mv[p] % 16;
        if (play(b, p, rot, col, &nb, &lines) != OUT_PLAYED) {
            fprintf(stderr, "extract: internal error, stored move does not play\n");
            exit(4);
        }
        if (o) {
            fprintf(o, "E ");
            xprint_board(o, b);
            fprintf(o, " %u %c %d %d ", S, PIECE_NAME[p], rot, col);
            xprint_board(o, &nb);
            fprintf(o, " %u\n", S & ~(1u << p));
        }
        rows++;
        rows += xwalk(&nb, S & ~(1u << p), ends, o);
    }
    return rows;
}

/* solve one root against the current F; ends (cleared first) gets its end boards */
static int xroot(const Board *root, BSet *ends, FILE *o) {
    xmemo_new();
    XVal v = xsolve(root, KINDS);
    if (v.a == XINF) return 0;
    XWGEN++;
    ends->n = 0;
    memset(ends->slot, 0, (size_t)ends->cap * 4);
    long rows = 0;
    if (o) {
        /* the R row needs the row count first: walk once without writing */
        rows = xwalk(root, KINDS, ends, NULL);
        fprintf(o, "R ");
        xprint_board(o, root);
        fprintf(o, " won lines=%ld leaves=%u nodes=0 plays=0\n", rows, ends->n);
        XWGEN++;
        ends->n = 0;
        memset(ends->slot, 0, (size_t)ends->cap * 4);
        xwalk(root, KINDS, ends, o);
        for (uint32_t i = 0; i < ends->n; i++) {
            fprintf(o, "L ");
            xprint_board(o, &ends->b[i]);
            fprintf(o, "\n");
        }
    } else
        xwalk(root, KINDS, ends, NULL);
    return 1;
}

/* ---- independent verification of family.txt and table.txt (no search code used) */
typedef struct { Board b; uint8_t mask, piece, rot, col; Board nxt; } VRow;
static int vrow_cmp(const void *x, const void *y) {
    const VRow *a = x, *b = y;
    int c = memcmp(&a->b, &b->b, sizeof(Board));
    if (c) return c;
    if (a->mask != b->mask) return a->mask < b->mask ? -1 : 1;
    if (a->piece != b->piece) return a->piece < b->piece ? -1 : 1;
    return 0;
}
static int vboard_cmp(const void *x, const void *y) { return memcmp(x, y, sizeof(Board)); }
static Board *VFAM;
static size_t VNF;
static VRow *VTAB;
static size_t VNT;
static uint64_t VORDERS;
static int VCAP = 0; /* close: every E row successor must also lie within VCAP rows (0: row 20 only) */
static int vfail(const char *what, const Board *b) {
    printf("EXTRACT_VERIFY_FAIL %s", what);
    if (b) {
        printf(" board ");
        xprint_board(stdout, b);
    }
    printf("\n");
    return 0;
}
static int vfollow(const Board *b, uint32_t mask) {
    if (!mask) {
        VORDERS++;
        return bsearch(b, VFAM, VNF, sizeof(Board), vboard_cmp) ? 1 : vfail("end board outside the family", b);
    }
    for (int p = 0; p < 7; p++) {
        if (!(mask >> p & 1)) continue;
        VRow key;
        memset(&key, 0, sizeof key);
        key.b = *b, key.mask = (uint8_t)mask, key.piece = (uint8_t)p;
        VRow *r = bsearch(&key, VTAB, VNT, sizeof(VRow), vrow_cmp);
        if (!r) return vfail("no table row for a reached state and piece", b);
        if (!vfollow(&r->nxt, mask & ~(1u << p))) return 0;
    }
    return 1;
}
static int xverify(const char *dir, const Board *start) {
    char path[4200];
    snprintf(path, sizeof path, "%s/family.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) return vfail("cannot read family.txt", NULL);
    size_t cap = 1024;
    VFAM = malloc(cap * sizeof(Board)), VNF = 0;
    Board b;
    while (fscanf(f, "%u %u %u %u %u %u %u %u %u %u", &b.c[0], &b.c[1], &b.c[2], &b.c[3], &b.c[4], &b.c[5], &b.c[6],
                  &b.c[7], &b.c[8], &b.c[9]) == 10) {
        if (VNF == cap) VFAM = realloc(VFAM, (cap *= 2) * sizeof(Board));
        VFAM[VNF++] = b;
    }
    fclose(f);
    qsort(VFAM, VNF, sizeof(Board), vboard_cmp);
    for (size_t i = 1; i < VNF; i++)
        if (!memcmp(&VFAM[i - 1], &VFAM[i], sizeof(Board))) return vfail("duplicate family board", &VFAM[i]);
    if (!bsearch(start, VFAM, VNF, sizeof(Board), vboard_cmp)) return vfail("start board not in the family", start);
    snprintf(path, sizeof path, "%s/table.txt", dir);
    f = fopen(path, "r");
    if (!f) return vfail("cannot read table.txt", NULL);
    cap = 4096;
    VTAB = malloc(cap * sizeof(VRow)), VNT = 0;
    char line[512];
    while (fgets(line, sizeof line, f)) {

        if (line[0] != 'E') continue;
        VRow r;
        memset(&r, 0, sizeof r);
        unsigned mask, after;
        int rot, col;
        char pc;
        Board nb;
        if (sscanf(line, "E %u %u %u %u %u %u %u %u %u %u %u %c %d %d %u %u %u %u %u %u %u %u %u %u %u", &r.b.c[0],
                   &r.b.c[1], &r.b.c[2], &r.b.c[3], &r.b.c[4], &r.b.c[5], &r.b.c[6], &r.b.c[7], &r.b.c[8], &r.b.c[9],
                   &mask, &pc, &rot, &col, &nb.c[0], &nb.c[1], &nb.c[2], &nb.c[3], &nb.c[4], &nb.c[5], &nb.c[6],
                   &nb.c[7], &nb.c[8], &nb.c[9], &after) != 25)
            return vfail("unreadable E row", NULL);
        const char *pp = strchr("OISZTLJ", pc);
        int p = pp && pc ? (int)(pp - "OISZTLJ") : -1;
        if (p < 0 || rot < 0 || rot > 3 || col < 0 || col > 9 || mask > 127 || (mask & ~KINDS) || !(mask >> p & 1) ||
            after != (mask & ~(1u << p)))
            return vfail("malformed E row", &r.b);
        Board out;
        int lines;
        if (play(&r.b, p, rot, col, &out, &lines) != OUT_PLAYED) return vfail("E row move does not play", &r.b);
        if (memcmp(&out, &nb, sizeof nb)) return vfail("E row successor differs from play", &r.b);
        for (int k = 0; k < 10 && VCAP; k++)
            if (nb.c[k] >> VCAP) return vfail("E row successor above the row cap", &r.b);
        r.mask = (uint8_t)mask, r.piece = (uint8_t)p, r.rot = (uint8_t)rot, r.col = (uint8_t)col, r.nxt = nb;
        if (VNT == cap) VTAB = realloc(VTAB, (cap *= 2) * sizeof(VRow));
        VTAB[VNT++] = r;
    }
    fclose(f);
    qsort(VTAB, VNT, sizeof(VRow), vrow_cmp);
    size_t m = 0;
    for (size_t i = 0; i < VNT; i++) {
        if (m && !vrow_cmp(&VTAB[m - 1], &VTAB[i])) {
            if (VTAB[m - 1].rot != VTAB[i].rot || VTAB[m - 1].col != VTAB[i].col)
                return vfail("two moves for one decision", &VTAB[i].b);
            continue;
        }
        VTAB[m++] = VTAB[i];
    }
    VNT = m;
    VORDERS = 0;
    for (size_t i = 0; i < VNF; i++)
        if (!vfollow(&VFAM[i], KINDS)) return 0;
    printf("EXTRACT_OK boards=%zu edges=%zu orders=%llu K=%u (every order of the bag from every family board ends in "
           "the family; real game, row 20)\n",
           VNF, VNT, (unsigned long long)VORDERS, KINDS);
    free(VFAM), free(VTAB);
    return 1;
}

static int xparse_board(const char *s, Board *b) {
    memset(b, 0, sizeof *b);
    int k = 0;
    while (*s && k < 10) {
        while (*s == ' ' || *s == ',') s++;
        if (!*s) break;
        char *e;
        unsigned long v = strtoul(s, &e, 0);
        if (e == s) return 0;
        b->c[k++] = (uint32_t)v;
        s = e;
    }
    return k == 10;
}

static int extract_mode(const char *dir, const char *path, const char *startspec, int shrink) {
    int hh = H;
    uint32_t kk = KINDS;
    if (xparts_header(path) < 0) {
        fprintf(stderr, "%s: not a SYMPARTS2 file\n", path);
        return 2;
    }
    if (W != 10 || H != hh || KINDS != kk) {
        fprintf(stderr, "%s holds W=%d H=%d K=%u, not W=10 H=%d K=%u\n", path, W, H, KINDS, hh, kk);
        return 2;
    }
    xload_parts(path);
    char cs[64];
    u128_str(xparts_count(), cs);
    Board start = {{0}};
    if (startspec && !xparse_board(startspec, &start)) {
        fprintf(stderr, "-b needs ten column words\n");
        return 2;
    }
    if (!xwithin(&start)) {
        fprintf(stderr, "the start board is above row H=%d\n", H);
        return 2;
    }
    printf("EXTRACT H=%d K=%u rule=%s shrink=%d |B|=%s start_in_B=%d set=%s\n", H, KINDS, XRULE ? "worst" : "count",
           shrink, cs, xin_B(&start), path);
    char cmd[4300];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", dir);
    if (system(cmd) != 0) return 2;
    BSet ends;
    bset_init(&ends);
    bset_init(&XF);
    bset_add(&XF, &start);
    XPHASE = 0;
    double tlast = now_s();
    for (uint32_t head = 0; head < XF.n; head++) {
        Board r = XF.b[head];
        if (now_s() - T0 > WALL) {
            printf("EXTRACT_CUT reason=time family=%u processed=%u (a cut proves nothing)\n", XF.n, head);
            return 3;
        }
        if (!xroot(&r, &ends, NULL)) {
            printf("EXTRACT_FAIL board ");
            xprint_board(stdout, &r);
            printf(" (no one-bag strategy within H=%d into B or the family; family=%u processed=%u)\n", H, XF.n, head);
            return 1;
        }
        qsort(ends.b, ends.n, sizeof(Board), xboard_qcmp);
        for (uint32_t i = 0; i < ends.n; i++) bset_add(&XF, &ends.b[i]);
        if (now_s() - tlast > 10) {
            tlast = now_s();
            printf("  grow processed=%u family=%u states=%llu secs=%.1f\n", head + 1, XF.n, (unsigned long long)XSTATES,
                   now_s() - T0);
        }
    }
    uint32_t grown = XF.n;
    printf("EXTRACT_GROWN family=%u secs=%.1f\n", grown, now_s() - T0);
    XPHASE = 1;
    uint32_t *pop = NULL;
    for (int round = 1, still = 0; shrink && round <= 64; round++) {
        BSet nf;
        bset_init(&nf);
        bset_add(&nf, &start);
        free(pop);
        pop = calloc(XF.n + 1, 4); /* nf is a subset of XF */
        for (uint32_t head = 0; head < nf.n; head++) {
            Board r = nf.b[head];
            if (now_s() - T0 > WALL) {
                printf("EXTRACT_CUT reason=time in shrink (a cut proves nothing)\n");
                return 3;
            }
            if (!xroot(&r, &ends, NULL)) {
                fprintf(stderr, "extract: internal error, a family board lost its strategy\n");
                return 4;
            }
            qsort(ends.b, ends.n, sizeof(Board), xboard_qcmp);
            for (uint32_t i = 0; i < ends.n; i++) {
                bset_add(&nf, &ends.b[i]);
                pop[bset_find(&nf, &ends.b[i])]++;
            }
        }
        printf("  shrink round=%d family=%u -> %u secs=%.1f\n", round, XF.n, nf.n, now_s() - T0);
        still = nf.n == XF.n ? still + 1 : 0;
        bset_free(&XF);
        if (shrink == 2) {
            /* rank by popularity: the start board first, then by the number of roots landing there */
            uint64_t *ord = malloc((size_t)nf.n * 8);
            for (uint32_t i = 1; i < nf.n; i++) ord[i] = ((uint64_t)(0xFFFFFFFFu - pop[i]) << 32) | i;
            qsort(ord + 1, nf.n - 1, 8, u64_cmp);
            bset_init(&XF);
            bset_add(&XF, &start);
            for (uint32_t i = 1; i < nf.n; i++) bset_add(&XF, &nf.b[(uint32_t)ord[i]]);
            free(ord);
            bset_free(&nf);
        } else
            XF = nf;
        if (still >= (shrink == 2 ? 2 : 1)) break;
    }
    free(pop);
    char fp[4200], tp[4200];
    snprintf(fp, sizeof fp, "%s/family.txt", dir);
    snprintf(tp, sizeof tp, "%s/table.txt", dir);
    FILE *ff = fopen(fp, "w"), *tf = fopen(tp, "w");
    if (!ff || !tf) {
        fprintf(stderr, "cannot write %s\n", dir);
        return 2;
    }
    setvbuf(tf, NULL, _IOFBF, 1 << 20);
    for (uint32_t i = 0; i < XF.n; i++) {
        xprint_board(ff, &XF.b[i]);
        fputc('\n', ff);
        if (!xroot(&XF.b[i], &ends, tf)) {
            fprintf(stderr, "extract: internal error, a family board lost its strategy\n");
            return 4;
        }
    }
    if (fclose(ff) != 0 || fclose(tf) != 0) return 2;
    int maxh = 0, maxc = 0;
    for (uint32_t i = 0; i < XF.n; i++) {
        if (xheight(&XF.b[i]) > maxh) maxh = xheight(&XF.b[i]);
        if (xcells(&XF.b[i]) > maxc) maxc = xcells(&XF.b[i]);
    }
    printf("EXTRACT_FAMILY grown=%u final=%u max_height=%d max_cells=%d states=%llu secs=%.1f dir=%s\n", grown, XF.n,
           maxh, maxc, (unsigned long long)XSTATES, now_s() - T0, dir);
    int ok = xverify(dir, &start);
    printf("EXTRACT_SECS %.1f\n", now_s() - T0);
    return ok ? 0 : 1;
}

/* ------------------------------------------------------------------ prune: explicit greatest fixed point
 *
 *   symbolic prune -H H -k MASK [-t THREADS] [-s SECONDS] [-M GIB] [-y 0|1] [-l ROUNDS] [-e 0|1] -o DIR
 *                  (UNIVERSE.txt | -u rows:B | -u sky:B[,even])
 *   symbolic prune -H H -k MASK -n N [-r SEED] [-t THREADS] [-s SECONDS] [-o DIR] (UNIVERSE.txt | -u ...)   (sample)
 *
 * Decides the largest F inside a finite list U of boards such that from every board of F the
 * player wins one whole bag of the kinds MASK against every order (the player sees the current
 * piece and the kinds left) with every board after a placement within H rows and the end board
 * in F. U is a file of lines of ten column words (the `export` / family.txt format; duplicates
 * are merged) or, with -u rows:B, every board within B rows without a full row (B <= H, B <= 2),
 * or, with -u sky:B[,even] (B <= 8), every hole-free board with column heights <= B and some
 * empty column (no full row), with ",even" only those with an even cell count; it is never
 * listed: the compact layout below indexes it arithmetically (the same boards in the same order
 * as the file of those boards, so the same round files, samples and state files).
 *
 * Rounds (Jacobi): L_0 = U, L_i = the boards of L_{i-1} that win one bag into L_{i-1}; stop when
 * a round removes nothing (then L_i = F). A board is decided by an exact win/lose search over
 * (board, kinds left) with early exit: placements of `play` (the engine above), a per-thread
 * memo over (board, kinds left) with two or more kinds (one kind left is a direct scan), valid
 * for the whole round (the target L_{i-1} is frozen during a round; a full memo is cleared,
 * which loses work, not truth), children already known to win taken first. Kinds are generated
 * one at a time, most refuting first (per-thread counts of the kind that refuted a state with
 * the same kinds left; ordering only); a kind without a candidate loses at once, a kind with
 * at most PEAGER (4) candidates is decided at once (it usually refutes the state, and the other
 * kinds are then never generated); the rest are expanded fewest candidates first, placements by
 * fewest cells then lowest height. Placements are generated incrementally (`pchild`: the
 * column heights, the window, the cell count, the covering cells and the bit-sliced row fills
 * of the child are updated from the parent's; a placement that fills a row falls back to
 * `play`); a -DPBCHECK build compares every generated child with `play` + `pbound` and the
 * old row-by-row cut (`pbound_ref`). Measured on the sky4 sample (-n 1000 -r 1, 2 threads):
 * 36 to about 12 user seconds of search against the commit before (same decisions).
 * Two sound cuts (`pbound`), with hmax the largest height of a board of L_{i-1}: a win from (b, S) needs some number L of rows cleared
 * later with cells(b) + 4|S| - 10 L equal to the cell count of some board of L_{i-1}, and
 * (rows) a nonempty row r of b that survives ends at row r - L or higher, so every nonempty
 * row at r >= hmax + L must be cleared, at most hmax nonempty rows of b survive, at most L
 * rows of b are cleared, and clearing row r takes 10 - fill(r) of the 4|S| new cells. L is
 * tried from (nonempty rows of b) - hmax upward (each clear removes one nonempty row). So
 * with -u rows:2 and seven kinds (hmax = 2, at most 18 + 28 cells, L <= 4) no state with
 * more than six nonempty rows passes the cuts, and from a board without an empty row under
 * a filled one caps H = 6, 8 and 20 search exactly the same states. When every board of
 * L_{i-1} is hole-free (PNOHOLE; in `close`, a universe with sky: or holes:0), every row of b
 * holding a filled cell above the lowest hole of its column counts as a row that must be
 * cleared: a hard drop cannot reach the hole, the hole's row is not full, and the cell stays
 * above the hole until its own row is cleared.
 * More generally (PHOLECOLS), when no target board has a hole in more than K columns, a row
 * with such covering cells in more than K columns must be cleared. When K = 1 (holes in one
 * column, at most J = PHOLEJ of them), a win needs some column E such that every covering row
 * of the other columns, every row with a cell of E above its (J + 1)-th lowest hole, and the
 * rows of E's cells above any hole of E in such a forced row are cleared (`phole1`, proof
 * there; checked by a -DHCCHECK build). Measured with 2 threads (user seconds, same
 * sample.txt): h4e1h-b8 -n 300 -r 1 59.2 to 17.0, h3e1h -n 600 -r 1 37.7 to 15.1.
 * Every one of the L cleared lines is paid for, not only the forced ones and the `need` ones:
 * the other lines cost at least the smallest defs of the remaining nonempty rows, then 10 each
 * (proof at the loop in `pbound_core`).
 * Incremental: a winning root keeps the end boards its strategy reached; in round i + 1 a board
 * is re-decided only when one of them left L_i (otherwise the same strategy still wins into
 * L_i), so every round equals the whole-set round and the live counts per round are exact.
 * Mirror (-y 1, the default, used only when MASK and U are closed under left-right reflection
 * with S <-> Z and L <-> J): every L_i is then mirror closed (the step commutes with the
 * reflection, checked on random boards at startup, MIRROR_CHECK), so only the boards that are
 * not larger than their mirror image are decided and the image copies the result; -y 0 decides
 * every board (same results, checked).
 * Threads: -t N workers take roots from a shared counter; the live set is read only during a
 * round; each worker has its own memo (half of -M split across workers). Decisions are exact,
 * so the live sets do not depend on -t.
 * End lists (-e): with -e 1 every survivor keeps its end boards (above), with -e 0 none are kept
 * and every live board is decided again each round (the same L_i by definition; no per-board
 * offsets, no lists, no strategy replay); the default keeps them while the offsets (13 bytes
 * per index) and the lists (4 bytes per end board) fit in a fifth of -M, and drops them all at
 * the end of the round in which they pass it (PRUNE_ENDS off).
 * Resume: DIR/prune.state (round, live set L_{i-1}, the decisions made in the running round)
 * is written at the end of every round and at a cut; a rerun with the same U, H and MASK
 * continues, incrementally when end lists are kept (they are saved with it). A cut (-s, checked
 * between roots and inside searches) prints PRUNE_CUT and proves nothing. Formats (see `psave`):
 * PRUNE_STATE1 (table layout, no lists: the bytes only; older binaries read it too),
 * PRUNE_STATE2 (table layout with lists, as before) and PRUNE_STATE3 (compact layout, refused by
 * older binaries and by the table layout), PRUNE_STATE4 (3 written at a chaotic cut, with the
 * round's starting live count; refused by binaries before 2026-12-14); 1 and 2 are read into the
 * compact layout as well.
 * Memory: the table layout holds per listed board the Board (40 bytes), hash slots, PALIVE,
 * PSTAT and (mirror) PMIR, and per live board a 64-byte live-table slot; the compact layout
 * holds 4 bits per index ((B + 1)^10 indices: listed, live, 2 status bits), about 1 byte per
 * listed board of sky:6,even, plus the search memory (per-thread memo: half of -M split across
 * the threads, at most 64 MiB per thread in the compact layout unless PRUNE_MEMO_MB is set).
 * Output: ROUND i live=N removed=M decided=D kept=K secs=S per round, then
 *   PRUNE_FIXED_POINT live=N root=in|out H=.. K=.. rounds=.. and DIR/family.txt (the live
 *   boards, sorted by column words). root = the empty board.
 * Sample (-n N): decides N boards of U drawn at random (seed -r) against all of U (round 1
 * only) and prints PRUNE_SAMPLE with the survivors and roots per second per thread. A sample
 * proves nothing about F. With -o DIR a sample also writes DIR/sample.txt: per drawn board the
 * ten column words, 1 (wins) or 0 (loses), and a mask, 0 unless -v -v is given; then, for a
 * losing board, the mask of the first kinds that refute it (every placement of that kind
 * first loses; exact, by the same search, several times the cost of the sample), and
 * PRUNE_REFUTE prints per-kind counts. Kind bits as -k.
 * Chaotic rounds (PRUNE_CHAOTIC=1, compact layout, off by default): a board found losing leaves
 * the live set at once (its live bit and its mirror image's are cleared atomically; workers read
 * the bits with relaxed loads), so later decisions of the same round use the smaller set. A loss
 * is still sound (every set used contains F), a win may use a board removed later in the round
 * (it only keeps the board one more round), and a round that removes nothing ran on one constant
 * set, so the stop is the same greatest fixed point F; the per-round sets are no longer the L_i
 * above (round files and counts differ, F does not). End lists stay valid (each is checked at
 * the start of the next round); a strategy walk that meets a removed board keeps the root this
 * round without a list. At a cut the in-round decisions are kept and the round's starting live
 * count is saved with them (PRUNE_STATE4, ` live0=N`; before 2026-12-14 every in-round
 * decision was dropped and a resume decided every live board again), so a resumed round goes on
 * where it stopped and counts as removed the boards that left before the cut: a round reports
 * removed=0 only when nothing left the live set during the whole round, across cuts, so it ran on
 * one constant set. Checked: the same family.txt as the Jacobi rounds for k103 sky:2,even
 * (4,808), k126 sky:2 (empty), k111 sky:2,even, k99 sky:3,even (349,294) and k19 sky:3,even
 * (230,674); with cuts kept, k103 sky:2,even and k99 sky:3,even sliced by -s cut many times.
 * Rounds (-l K): writes DIR/round_<i>.txt (L_i, family.txt format) after every finished round
 * i and, with K > 0, stops before round K + 1 with PRUNE_STOP (no family.txt; L_K is not a
 * fixed point unless the round removed nothing); a rerun with a larger K continues.
 * Restricted game (PRUNE_INHOLES=K, also for samples and share; unset = the game above, the same
 * results): every board after a placement has at most K holes, K = 0 the flush game (see `PINH`);
 * a state file of another restriction is refused. PRUNE_INHOLES_CHECK=1 with -n decides every
 * drawn board again by plain recursion (`pbf_win`) and compares. Checked 2026-12-14: K = 0, 1
 * on sky:3,even k127 (2,000 roots each), K = 2 on sky:3,even k31 (2,000), K = 0, 1 on rows:2 k31
 * (2,000 each, table layout with holed targets), all agree; a -DPBCHECK build agrees under K = 0,
 * 1, 2. The flush fixed point of sky:3,even k127 is empty (3 rounds, Jacobi and chaotic), and so
 * is the one inside the sky:6,even k127 witness family (4,628,646 boards; chaotic, 4 rounds)
 * Restricted game (PRUNE_ZONES=MASK, also for samples and share; 0 / unset = the game above):
 * bit i (0 to 8) is a wall between columns i and i + 1 and no placement may straddle a wall (see
 * `PZONES`); it combines with PRUNE_INHOLES, and PRUNE_INHOLES_CHECK=1 checks both. */

static Board *PB;          /* the universe, sorted by column words, distinct */
static uint32_t PN;
static uint32_t *PSLOTS;   /* index + 1, 0 empty */
static uint64_t PSCAP;
static uint8_t *PALIVE;    /* L_{i-1}: frozen during a round */
static uint8_t *PSTAT;     /* running round: 0 not live, 1 pending, 2 wins, 3 loses */
static uint32_t *PMIR;     /* mirror image index (mirror mode) */
static int PMIRROR = 0, PTHREADS = 1;
static uint64_t *PDOFF;    /* end boards of the strategy of each survivor */
static uint32_t *PDLEN;
static uint8_t *PDTH;      /* 255: in PDARR, else the arena of that worker */
static uint32_t *PDARR;
static uint64_t PDN;
static _Atomic int PSTOPF;
static uint8_t *PREF;      /* sample with -o: refuting first kinds of each lost root */
static int PLAST = -1;     /* -l K: write round files; K > 0 also stops after round K */
#define PD_UNKNOWN UINT32_MAX
/* Compact hole-free universe (PSKY; -u sky:B[,even], or a file whose boards are all hole-free
 * with heights <= 8 and an index space at most 2^24 or 64 times the list, unless PRUNE_SKY=0;
 * PRUNE_SKY=2 takes it for any such file, e.g. a sub-list of a sky:6 family, so that
 * PRUNE_CHAOTIC applies): a board is its ten column heights h_0 .. h_9, its index
 * the base-(B + 1) number h_0 h_1 .. h_9 (h_0 most significant), so the index order is the order
 * of PB (column words compared from column 0, and a hole-free column word 2^h - 1 grows with h)
 * and the listed boards keep the indices of a file universe in rank order. PN is then the
 * number of indices, PNL the number of listed boards; U, L_{i-1} are bit sets over the indices
 * and PSTAT holds 2 bits per index (atomic updates). No hash table: the live test of a board is
 * a hole-free test, the heights, the index and one bit; the mirror image reverses the digits. */
static int PSKY = 0, PSKYH = 0, PSKYB = 1;
static uint64_t *PLISTW, *PALIVEW, *PSTATW;
static uint32_t PB5 = 1, *PDIG5, *PREV5; /* B^5; per 5-digit value the digits (4 bits each, first = most significant) and its reversal */
static uint8_t *PMAX5, *PSUM5, *PMIN5;
static uint32_t PNL;                     /* listed boards (= PN without PSKY) */
/* End lists (-e): 1 keep, 0 never, -1 (default) keep while they fit in a fifth of -M, then drop them */
static int PENDS = -1;
/* PRUNE_CHAOTIC=1 (rounds, compact layout): a board found losing leaves the live set at once
 * (Gauss-Seidel), see the prune comment */
static int PCHAOS = 0;
static _Atomic uint64_t PCHAOS_N;
/* the live count at the start of the running round, saved at a chaotic cut (state line
 * PRUNE_STATE4 ... live0=N, refused by older binaries) so that a resumed round counts as removed
 * every board that left the live set before the cut: 0 = none saved */
static uint32_t PLIVE0 = 0;
static _Atomic int PEDROP;
static _Atomic uint64_t PEUSED;
static int64_t PEBUDGET;
static inline void psky_board(uint64_t i, Board *b) {
    uint32_t x = PDIG5[i / PB5], y = PDIG5[i % PB5];
    for (int k = 0; k < 5; k++) b->c[k] = (1u << (x >> 4 * k & 15)) - 1, b->c[5 + k] = (1u << (y >> 4 * k & 15)) - 1;
}
/* the index of a hole-free board with heights <= PSKYH, else -1 */
static inline int64_t psky_index(const Board *b) {
    uint64_t x = 0;
    for (int k = 0; k < 10; k++) {
        uint32_t w = b->c[k];
        int h = __builtin_popcount(w);
        if ((w & (w + 1)) || h > PSKYH) return -1;
        x = x * (uint64_t)PSKYB + (uint64_t)h;
    }
    return (int64_t)x;
}
/* relaxed: PRUNE_CHAOTIC clears live bits while other workers read them (a plain load on arm64) */
static inline int pbit(const uint64_t *w, uint64_t i) { return (int)(__atomic_load_n(&w[i >> 6], __ATOMIC_RELAXED) >> (i & 63) & 1); }
static inline int palive(uint64_t i) { return PSKY ? pbit(PALIVEW, i) : PALIVE[i]; }
static inline int plisted(uint64_t i) { return PSKY ? pbit(PLISTW, i) : 1; }
static inline void palive_set(uint64_t i, int v) { /* main thread only */
    if (!PSKY) PALIVE[i] = (uint8_t)v;
    else if (v) PALIVEW[i >> 6] |= 1ull << (i & 63);
    else PALIVEW[i >> 6] &= ~(1ull << (i & 63));
}
static inline int pstat(uint64_t i) {
    return PSKY ? (int)(__atomic_load_n(&PSTATW[i >> 5], __ATOMIC_RELAXED) >> (2 * (i & 31)) & 3) : PSTAT[i];
}
static inline void pstat_set(uint64_t i, int v) {
    if (!PSKY) {
        PSTAT[i] = (uint8_t)v;
        return;
    }
    uint64_t *w = &PSTATW[i >> 5], sh = 2 * (i & 31), o = __atomic_load_n(w, __ATOMIC_RELAXED), n;
    do n = (o & ~(3ull << sh)) | (uint64_t)v << sh;
    while (!__atomic_compare_exchange_n(w, &o, n, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
}
static inline void pboard(uint64_t i, Board *b) {
    if (PSKY) psky_board(i, b);
    else *b = PB[i];
}
static inline uint32_t pmir(uint32_t i) { return PSKY ? PREV5[i % PB5] * PB5 + PREV5[i / PB5] : PMIR[i]; }

static int pboard_cmp(const void *x, const void *y) {
    const Board *a = x, *b = y;
    for (int k = 0; k < 10; k++)
        if (a->c[k] != b->c[k]) return a->c[k] < b->c[k] ? -1 : 1;
    return 0;
}
static int64_t plookup(const Board *b) {
    if (PSKY) {
        int64_t x = psky_index(b);
        return x >= 0 && plisted((uint64_t)x) ? x : -1;
    }
    uint64_t h = xhash(b, 0) & (PSCAP - 1);
    while (PSLOTS[h]) {
        uint32_t i = PSLOTS[h] - 1;
        if (!memcmp(&PB[i], b, sizeof *b)) return i;
        h = (h + 1) & (PSCAP - 1);
    }
    return -1;
}
/* the live set L_{i-1} as its own table with the boards inline (one cache line per probe),
 * rebuilt every round; a board taller than every live board or with a cell count no live
 * board has is rejected before the probe */
typedef struct { Board b; uint32_t idx1, pad[5]; } LSlot; /* 64 bytes, idx1 = index + 1 */
static LSlot *LT;
static uint64_t LTCAP;
static int PHMAX;
static int PNOHOLE = 0; /* every target board is hole-free (no empty cell under a filled one) */
static int PHOLECOLS = 10; /* no target board has a hole in more than this many columns */
static int PHOLEJ = 20;    /* no target board has more than this many holes in one column */
/* PRUNE_INHOLES=K (prune, samples and share; -1 = unset, no limit): a restriction of the game,
 * not a cut. A placement is legal only when the board after the hard drop and its row clears has
 * at most K holes (a hole: an empty cell with a filled cell above it in the same column), so every
 * board inside a bag and every end board obeys it; the roots are the listed boards as given.
 * K = 0 is the flush game: on a hole-free board a move is legal only when the piece's bottom
 * profile fits the surface exactly. The cuts of `pbound_core` / `pcolcut` / the early reject in
 * `pchild` are necessary for a win in the unrestricted game, so for one here too; the memo and
 * the hints live inside one run, and a state file of another restriction is refused (prune:
 * header prefix `PRUNE_INHOLES=K `, which older binaries refuse; share: another magic). Checked
 * by PRUNE_INHOLES_CHECK=1 on samples (`pbf_win`: plain recursion over `play`, no cut, no memo). */
static int PINH = -1;
static inline int pcol_holes(uint32_t w) { return height_of(w) - __builtin_popcount(w); }
static inline int pholes(const Board *b) {
    int n = 0;
    for (int k = 0; k < 10; k++) n += pcol_holes(b->c[k]);
    return n;
}
static inline int pinh_ok(const Board *b) { return PINH < 0 || pholes(b) <= PINH; }
/* PRUNE_ZONES=MASK (prune, samples and share; 0 = unset, no restriction): a restriction of the
 * game, not a cut. Bit i (0 to 8) is a wall between columns i and i + 1; a placement is legal only
 * when all its cells lie between two consecutive walls (the piece straddles no wall). It depends
 * on the move only (kind, orientation, leftmost column: the piece covers columns col .. col +
 * width - 1, every one of them holding a cell), so `pplace` rejects it first and every other
 * placement path (`play` on a clear, the strategy walk, share's rule path, build and replay)
 * tests `pzone_ok`. It combines with PRUNE_INHOLES (both must hold). A mask that is not its own
 * mirror image (bit i <-> bit 8 - i) turns the mirror reduction off. State files carry it (prune:
 * header prefix `PRUNE_ZONES=MASK `; share: the other magic and the mask in the last header
 * word) and a resume of another mask is refused. Checked by PRUNE_INHOLES_CHECK=1 on samples
 * (`pbf_win` tests the walls cell by cell from the shape words, independent of `pzone_ok`). */
static uint32_t PZONES = 0;
static inline int pzone_ok(int p, int rot, int col) {
    return !(PZONES >> col & ((1u << (SHAPES[p][rot].width - 1)) - 1u));
}
static inline uint32_t pzones_mirror(uint32_t m) {
    uint32_t r = 0;
    for (int i = 0; i < 9; i++)
        if (m >> i & 1) r |= 1u << (8 - i);
    return r;
}
static uint64_t PCELLS[4];
static void plive_build(void) {
    if (PSKY) return; /* the live test is the bit of PALIVEW */
    uint64_t n = 0;
    for (uint32_t i = 0; i < PN; i++) n += PALIVE[i];
    free(LT);
    for (LTCAP = 1024; LTCAP < 2 * n; LTCAP *= 2);
    LT = aligned_alloc(64, LTCAP * sizeof(LSlot));
    if (!LT) {
        fprintf(stderr, "prune: out of memory (live table)\n");
        exit(4);
    }
    memset(LT, 0, LTCAP * sizeof(LSlot));
    for (uint32_t i = 0; i < PN; i++)
        if (PALIVE[i]) {
            uint64_t h = xhash(&PB[i], 0) & (LTCAP - 1);
            while (LT[h].idx1) h = (h + 1) & (LTCAP - 1);
            LT[h].b = PB[i], LT[h].idx1 = i + 1;
        }
}
static inline int pfits(const Board *b) {
    uint32_t a = 0;
    int c = 0;
    for (int k = 0; k < 10; k++) a |= b->c[k], c += __builtin_popcount(b->c[k]);
    return height_of(a) <= PHMAX && c < 256 && (PCELLS[c >> 6] >> (c & 63) & 1);
}
static inline int64_t plive_at(const Board *b, uint64_t h) {
    while (LT[h].idx1) {
        if (!memcmp(&LT[h].b, b, sizeof *b)) return (int64_t)LT[h].idx1 - 1;
        h = (h + 1) & (LTCAP - 1);
    }
    return -1;
}
static inline int64_t plive_idx(const Board *b) {
    if (!pfits(b)) return -1;
    if (PSKY) {
        int64_t x = psky_index(b);
        return x >= 0 && pbit(PALIVEW, (uint64_t)x) ? x : -1;
    }
    return plive_at(b, xhash(b, 0) & (LTCAP - 1));
}
static inline int plive(const Board *b) { return plive_idx(b) >= 0; }
static inline Board pmirror(const Board *b) {
    Board m;
    for (int k = 0; k < 10; k++) m.c[k] = b->c[9 - k];
    return m;
}
static const int PMIRP[7] = {0, 1, 3, 2, 4, 6, 5};
static uint32_t pmirror_mask(uint32_t S) {
    uint32_t m = 0;
    for (int p = 0; p < 7; p++)
        if (S >> p & 1) m |= 1u << PMIRP[p];
    return m;
}

/* the sound cut: some number of cleared rows makes height and cell count fit L_{i-1} */
#ifndef PROWS
#define PROWS 1
#endif
#ifdef PBCHECK
static int pbound_ref(const Board *b, uint32_t S) {
    uint32_t a = 0;
    int c = 0;
    for (int k = 0; k < 10; k++) a |= b->c[k], c += __builtin_popcount(b->c[k]);
    /* L starts at (nonempty rows of b) - hmax: a clear removes one nonempty row and at most hmax
     * remain. The height of b is not used here: a board with an empty row under a filled one
     * can lose more height than it clears rows. */
    int h = height_of(a), add = 4 * __builtin_popcount(S), tot = c + add, L = __builtin_popcount(a) - PHMAX;
    if (L < 0) L = 0;
    /* hole-free targets (PNOHOLE): a filled cell above the lowest hole of its column stays above
     * it until its own row is cleared (hard drops cannot reach the hole, and the hole's row is
     * not full), so every row of b holding such a cell must be cleared */
    uint32_t cov = 0;
    if (PNOHOLE && PROWS)
        for (int k = 0; k < 10; k++) {
            uint32_t w = b->c[k], z = ~w & (w + 1);
            if (z < w) cov |= w & ~(z - 1);
        }
    else if (PHOLECOLS < 10 && PROWS) {
        /* targets with at most PHOLECOLS columns that hold a hole: of any PHOLECOLS + 1 columns
         * with a hole one must become hole-free, which clears every row holding one of its
         * covering cells; so a row with covering cells in more than PHOLECOLS columns is cleared */
        uint32_t cv[10];
        int m = 0;
        for (int k = 0; k < 10; k++) {
            uint32_t w = b->c[k], z = ~w & (w + 1);
            cv[k] = z < w ? w & ~(z - 1) : 0;
            m += cv[k] != 0;
        }
        if (m > PHOLECOLS)
            for (int r = 0; r < h; r++) {
                int n = 0;
                for (int k = 0; k < 10; k++) n += cv[k] >> r & 1;
                if (n > PHOLECOLS) cov |= 1u << r;
            }
    }
    if (!PROWS || (h <= PHMAX && !cov)) {
        for (; 10 * L <= tot; L++) {
            int f = tot - 10 * L;
            if (f < 256 && (PCELLS[f >> 6] >> (f & 63) & 1)) return 1;
        }
        return 0;
    }
    /* rows: a nonempty row r that survives ends at r - L or higher, so every nonempty row at
     * r >= hmax + L is cleared, and at most hmax nonempty rows survive; clearing row r takes
     * 10 - fill(r) of the 4|S| new cells */
    int def[20], nr = 0;
    for (int r = 0; r < h; r++) {
        int f = 0;
        for (int k = 0; k < 10; k++) f += b->c[k] >> r & 1;
        def[r] = f ? 10 - f : -1;
        nr += f != 0;
    }
    for (; 10 * L <= tot; L++) {
        int f = tot - 10 * L;
        if (f >= 256 || !(PCELLS[f >> 6] >> (f & 63) & 1)) continue;
        int forced = 0, cost = 0, low[20], nl = 0;
        for (int r = 0; r < h; r++) {
            if (def[r] < 0) continue;
            if (r >= PHMAX + L || (cov >> r & 1)) forced++, cost += def[r];
            else {
                int j = nl++;
                while (j > 0 && low[j - 1] > def[r]) low[j] = low[j - 1], j--;
                low[j] = def[r];
            }
        }
        int need = nr - PHMAX > forced ? nr - PHMAX - forced : 0;
        if (forced + need > L) continue;
        for (int j = 0; j < need; j++) cost += low[j];
        if (cost <= add) return 1;
    }
    return 0;
}

#endif
/* bit-sliced row counts: bit r of P[j] is bit j of the number of words w[k] with bit r set */
static inline void pslice(const uint32_t *w, uint32_t P[4]) {
    uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    for (int k = 0; k < 10; k++) {
        uint32_t c0 = p0 & w[k];
        p0 ^= w[k];
        uint32_t c1 = p1 & c0;
        p1 ^= c0;
        uint32_t c2 = p2 & c1;
        p2 ^= c1;
        p3 |= c2; /* at most 10 words: no carry out of bit 3 */
    }
    P[0] = p0, P[1] = p1, P[2] = p2, P[3] = p3;
}
/* rows whose count is exactly v */
static inline uint32_t peq(const uint32_t P[4], int v) {
    uint32_t m = ~0u;
    for (int j = 0; j < 4; j++) m &= v >> j & 1 ? P[j] : ~P[j];
    return m;
}
/* sum of the counts over the rows of M */
static inline int psum(const uint32_t P[4], uint32_t M) {
    return __builtin_popcount(P[0] & M) + 2 * __builtin_popcount(P[1] & M) + 4 * __builtin_popcount(P[2] & M) +
           8 * __builtin_popcount(P[3] & M);
}
/* the sound cut (see pbound_ref, the plain statement; this is the same function computed on
 * bit-sliced row fills: def(r) = 10 - fill(r), the sum of def over a row set M of nonempty rows is
 * 10 |M| - (sum of fills), and the `need` smallest defs are taken from the fullest rows down) */
/* the cut on the statistics of a board: a = its nonempty rows, c = its cells, cov = the rows that
 * must be cleared (hole rule, computed by the caller), P = its bit-sliced row fills plus the
 * nd words of D (cells added since P was taken) */
static inline void padd(uint32_t P[4], uint32_t w) {
    uint32_t c0 = P[0] & w;
    P[0] ^= w;
    uint32_t c1 = P[1] & c0;
    P[1] ^= c0;
    uint32_t c2 = P[2] & c1;
    P[2] ^= c1;
    P[3] |= c2;
}
/* the column cut (w = the board's columns, or NULL to skip it): every empty cell of a row that must
 * be cleared is filled by a cell of one of the |S| pieces still to come, in the same column (rows
 * are never split and columns never move); a piece spans at most 4 consecutive columns (I), 3
 * (S, Z, T, L, J) or 2 (O), so the columns holding such empty cells are covered by |S| intervals
 * of the widest width in S. Measured on sky3e -n 2000 -r 1, 2 threads: 21.1M to 14.1M states, 29.3
 * to 20.8 user seconds (same sample.txt); an exact cover by the multiset of widths of S gained
 * 0.4% of the states, a column cut on the forced set of every L nothing. A -DCCCHECK build decides
 * every position this cut rejects and the cut without it accepts without it (its own memo) and
 * aborts with `CCCHECK:` if one wins; it prints the count at exit. */
#ifdef CCCHECK
static _Thread_local int PCOLOFF = 0; /* the cut without the column cut (the CCCHECK reference search) */
#else
#define PCOLOFF 0
#endif
static inline int pcolcut(const uint32_t *w, uint32_t F, uint32_t S) {
    uint32_t X = 0;
    for (int k = 0; k < 10; k++) X |= (uint32_t)((F & ~w[k]) != 0) << k;
    int wd = S & 2 ? 4 : S & 124 ? 3 : 2, n = 0, m = __builtin_popcount(S);
    uint32_t bl = (1u << wd) - 1;
    while (X) {
        if (++n > m) return 0;
        X &= ~(bl << __builtin_ctz(X));
    }
    return 1;
}
static __attribute__((always_inline)) inline int pbound_core(uint32_t a, int c, uint32_t cov, const uint32_t P0[4], const uint32_t *D, int nd, uint32_t S, const uint32_t *w) {
    int h = height_of(a), add = 4 * __builtin_popcount(S), tot = c + add, nr = __builtin_popcount(a), L = nr - PHMAX;
    if (L < 0) L = 0;
    if (!PROWS || (h <= PHMAX && !cov)) {
        for (; 10 * L <= tot; L++) {
            int f = tot - 10 * L;
            if (f < 256 && (PCELLS[f >> 6] >> (f & 63) & 1)) return 1;
        }
        return 0;
    }
    uint32_t P[4] = {P0[0], P0[1], P0[2], P0[3]};
    for (int k = 0; k < nd; k++) padd(P, D[k]);
    {   /* the rows forced for every L tried (L <= tot / 10) cost at least this for each of them:
         * when it is already too much, every L below fails (the same answer, earlier) */
        int Lx = tot / 10;
        uint32_t F = a & (cov | (PHMAX + Lx >= 32 ? 0 : ~0u << (PHMAX + Lx)));
        int nf = __builtin_popcount(F);
        if (nf > Lx || 10 * nf - psum(P, F) > add) return 0;
        if (w && !PCOLOFF && !pcolcut(w, F, S)) return 0;
    }
    for (; 10 * L <= tot; L++) {
        int f = tot - 10 * L;
        if (f >= 256 || !(PCELLS[f >> 6] >> (f & 63) & 1)) continue;
        uint32_t hi = PHMAX + L >= 32 ? 0 : ~0u << (PHMAX + L), F = a & (hi | cov), R = a & ~F;
        int forced = __builtin_popcount(F), cost = 10 * forced - psum(P, F);
        int need = nr - PHMAX > forced ? nr - PHMAX - forced : 0;
        if (forced + need > L) continue;
        /* every one of the L cleared lines is paid for: a line of the board is never split, a new
         * cell stays in the line it lands in, so a cleared line that was the nonempty row r of b
         * took def(r) new cells and any other cleared line (empty in b, or entered from the top)
         * took 10; distinct lines take distinct new cells. With the forced rows paid, the other
         * L - forced lines cost at least the smallest defs of the other nonempty rows, then 10
         * each (def <= 10); this choice holds at least `need` nonempty rows (|R| >= need). */
        int more = L - forced;
        for (int v = 10; v >= 1 && more > 0; v--) {
            int k = __builtin_popcount(R & peq(P, v));
            if (k > more) k = more;
            cost += k * (10 - v), more -= k;
        }
        cost += 10 * more;
        if (cost <= add) return 1;
    }
    return 0;
}
static inline uint32_t pcover(uint32_t w) { /* the cells of a column above its lowest hole */
    uint32_t z = ~w & (w + 1);
    return z < w ? w & ~(z - 1) : 0;
}
/* the cells of a column above its (j + 1)-th lowest hole (w | (w + 1) fills the lowest empty
 * cell; a column with at most j holes gives 0) */
static inline uint32_t pcoverj(uint32_t w, int j) {
    for (int i = 0; i < j; i++) w |= w + 1;
    return pcover(w);
}
/* the rows forced by the hole rule given the covering cells of each column */
static inline uint32_t pcov_rows(const uint32_t *cv) {
    uint32_t cov = 0;
    if (PNOHOLE)
        for (int k = 0; k < 10; k++) cov |= cv[k];
    else if (PHOLECOLS < 10) {
        int m = 0;
        for (int k = 0; k < 10; k++) m += cv[k] != 0;
        if (m > PHOLECOLS) {
            uint32_t Q[4];
            pslice(cv, Q);
            for (int v = PHOLECOLS + 1; v <= 10; v++) cov |= peq(Q, v);
        }
    }
    return cov;
}
/* One holed column (PHOLECOLS == 1: no target board has holes in more than one column, and none
 * has more than J = PHOLEJ holes in that column; both are computed from the live boards in
 * `pbounds`, or from holes:K in `close`, where K = 1 gives one column with one hole).
 * Claim: let b be a board met in the search and e the end board of a won bag from b (a target).
 * For a column k of b and a filled cell x of b in column k at row r whose row is never cleared,
 * every empty cell y of b in column k below r stays empty, its row is never cleared, and at the
 * end it lies under x: x stays in its row and its column (rows of b are never split; a clear only
 * moves whole rows down, keeping their order), a hard drop stops above the top filled cell of a
 * column, so nothing enters column k below x while x is there, y's row has the empty cell y so
 * it is never full, and x's row is never cleared. Distinct y lie in distinct rows. So e has at
 * least (empty cells of b in column k below r) holes in column k, whatever new pieces do (holes
 * they make and clear later are not counted: only cells of b are used). Hence, with t_k the
 * number of holes e keeps in column k: (i) if a cell of b above the lowest hole of column k
 * (pcover) survives, t_k >= 1; (ii) if a cell above the (J + 1)-th lowest hole (pcoverj(w, J))
 * survives, t_k >= J + 1 > J. Since e has t_k >= 1 for at most one column, either no column or
 * exactly one column x0 keeps a covering cell, so for E = x0 (or for any E when none does, the
 * forced set below only shrinks with E) every row holding a pcover cell of a column other than
 * E is cleared, and by (ii) so is every row holding a pcoverj(., J) cell of E. Each such forced
 * set feeds the cut of `pbound_core` (whose argument holds for any set of rows that the play
 * clears), and that cut is monotone in its forced set (a larger forced set raises the paid cost
 * and the forced count). So a win needs some column E with pbound_core(cov_E) passing, where
 *   cov_E = (rows of pcover cells of the columns other than E) | (rows of pcoverj cells of E);
 * the case "no column keeps a hole" (all pcover rows) is the largest set, implied by any E.
 * Closure (in `phole1_tail`): if a row r in cov_E holds a hole of E (an empty cell of E under a
 * filled one), clearing r needs that cell filled first, so every cell of b in E above r was
 * cleared before (a drop stops above the top filled cell); their rows join cov_E. For the
 * other columns this adds nothing (all their cells above a hole are in cov_E already), and the
 * added rows hold cells of E, not holes of E, so one step reaches the closure.
 * Monotone: for cov in cov', every L that passes with cov' passes with cov (forced + need =
 * max(nr - hmax, forced) grows with the forced set; the L cheapest lines with the forced ones
 * paid first cost no more when fewer rows are forced, since def <= 10).
 * Rows covered by two or more columns and rows of pcoverj cells (base) are in every cov_E, so
 * the cut fails at once when base fails; a column E without pcover cells has cov_E = all rows,
 * so only columns with pcover cells are tried. With PHOLECOLS == 1 the old rule (rows covered in
 * two or more columns) is contained in base, so this cut is never weaker. A -DHCCHECK build
 * decides every position that this cut rejects and the old rule accepts with the old rule only
 * (its own memo) and aborts with `HCCHECK:` if one wins; it prints the count at exit. */
#ifdef HCCHECK
static _Thread_local int PHOLD = 0; /* use the old hole rule (the HCCHECK reference search) */
#else
#define PHOLD 0
#endif
/* the exempt columns, once base passed (U = all pcover rows, M2 = rows covered in two or more
 * columns, w = the columns of the board) */
static inline int phole1_tail(uint32_t a, int c, const uint32_t *w, const uint32_t *cv, const uint32_t *cv2, uint32_t U, uint32_t M2,
                              uint32_t base, const uint32_t P[4], uint32_t S) {
    for (int k = 0; k < 10; k++) {
        if (!cv[k]) continue;
        uint32_t cov = (U & ~(cv[k] & ~M2)) | cv2[k];
        /* closure: a forced row holding a hole of E (an empty cell of E under a filled one) is
         * full when cleared, so that cell was filled first, which needs every cell of E above it
         * cleared before (a drop stops above the top filled cell of E): their rows are forced.
         * (The other columns add nothing: all their cells above a hole are forced already.) */
        uint32_t m = cov & ~w[k] & ((1u << height_of(w[k])) - 1); /* forced rows with a hole of E */
        if (m) cov |= w[k] & ~((m & -m) - 1);                       /* the cells of E above the lowest */
        if (cov == base || pbound_core(a, c, cov, P, NULL, 0, S, w)) return 1;
    }
    return 0;
}
static inline int phole1(uint32_t a, int c, const uint32_t *w, const uint32_t *cv, const uint32_t *cv2, const uint32_t P[4], uint32_t S) {
    uint32_t U = 0, M2 = 0, base = 0;
    for (int k = 0; k < 10; k++) M2 |= U & cv[k], U |= cv[k], base |= cv2[k];
    base |= M2;
    if (!pbound_core(a, c, base, P, NULL, 0, S, w)) return 0;
    if (base == U) return 1;
    return phole1_tail(a, c, w, cv, cv2, U, M2, base, P, S);
}
/* the cut with the hole rule of the live set: cv = pcover of each column, cv2 = pcoverj(., PHOLEJ)
 * of each column (read only when PHOLECOLS == 1) */
static inline int pcut(uint32_t a, int c, const uint32_t *w, const uint32_t *cv, const uint32_t *cv2, const uint32_t P[4], uint32_t S) {
    if (!PROWS) return pbound_core(a, c, 0, P, NULL, 0, S, w);
    if (PHOLECOLS == 1 && !PHOLD) return phole1(a, c, w, cv, cv2, P, S);
    return pbound_core(a, c, pcov_rows(cv), P, NULL, 0, S, w);
}
#ifdef HCCHECK
/* new cut rejects (b, S), old cut accepts: decide (b, S) with the old rule only, in a separate
 * memo per thread, and abort if it wins */
typedef struct PT PT;
static int pdecide(PT *t, const Board *b, uint32_t S);
static void phcheck(const Board *b, uint32_t S);
#endif
/* Placements from one board, computed incrementally (the same results as `play`, `xwithin`,
 * `pbound` and `pfits` on the child, checked placement by placement in a -DPBCHECK build).
 * A placement changes only the (up to four) columns of its window; `play` drops the piece by
 * the least `distance` over the window, which needs only the column heights. When no row becomes
 * full (the AND of the columns outside the window and of the new window columns is 0) nothing
 * is cleared, the child is the board with the window replaced, its nonempty rows are a | (new
 * window), its cells c + 4, its row fills the old ones plus the new cells, and its covering cells
 * change only in the window. A placement that fills a row goes through `play` itself. */
static inline int pbound(const Board *b, uint32_t S);
typedef struct {
    uint32_t ht[10], pre[11], suf[11], a, cv[10], cv2[10], cvpre[11], cvsuf[11], P[4];
    uint32_t pu[11], pm[11], pb[11], su[11], sm[11], sb[11]; /* PHOLECOLS == 1: prefix / suffix U, M2, cv2 rows */
    uint32_t T; /* rows forced in every child without a clear (see pst_init) */
    int c, tneed;
    int hl; /* holes of the board (PRUNE_INHOLES only) */
} PSt;
/* full: also the covering cells and, for the children (kinds left S minus one), the early reject of
 * `pchild`. A child without a clear has the same total tot = cells + 4 |kinds left| as b, so the
 * same Lx = tot / 10 and the same high rows (>= hmax + Lx) in the first test of `pbound_core`;
 * its nonempty rows and covering cells (holes stay under the cells above them; every hole rule
 * here is monotone in the covering cells: the union, the rows covered in more than K columns,
 * and base = M2 | cv2 rows) contain those of b. So its forced set there contains T = a & (cov |
 * high rows) of b, and each row of T costs def(r) minus the new cells in r: a child that puts
 * fewer than tneed = cost(T) - 4 (|S| - 1) new cells into the rows of T fails that test. */
static inline void pst_init(const Board *b, PSt *s, int full, uint32_t S) {
    s->a = 0, s->c = 0, s->pre[0] = ~0u, s->suf[10] = ~0u;
    for (int k = 0; k < 10; k++) {
        uint32_t w = b->c[k];
        s->ht[k] = (uint32_t)height_of(w), s->a |= w, s->c += __builtin_popcount(w);
        s->pre[k + 1] = s->pre[k] & w;
    }
    for (int k = 9; k >= 0; k--) s->suf[k] = s->suf[k + 1] & b->c[k];
    if (PINH >= 0) s->hl = pholes(b);
    if (!full) return;
    s->cvpre[0] = 0, s->cvsuf[10] = 0;
    for (int k = 0; k < 10; k++) s->cv[k] = pcover(b->c[k]), s->cvpre[k + 1] = s->cvpre[k] | s->cv[k];
    for (int k = 9; k >= 0; k--) s->cvsuf[k] = s->cvsuf[k + 1] | s->cv[k];
    if (PHOLECOLS == 1) {
        s->pu[0] = s->pm[0] = s->pb[0] = s->su[10] = s->sm[10] = s->sb[10] = 0;
        for (int k = 0; k < 10; k++) {
            s->cv2[k] = pcoverj(b->c[k], PHOLEJ);
            s->pm[k + 1] = s->pm[k] | (s->pu[k] & s->cv[k]), s->pu[k + 1] = s->pu[k] | s->cv[k], s->pb[k + 1] = s->pb[k] | s->cv2[k];
        }
        for (int k = 9; k >= 0; k--)
            s->sm[k] = s->sm[k + 1] | (s->su[k + 1] & s->cv[k]), s->su[k] = s->su[k + 1] | s->cv[k], s->sb[k] = s->sb[k + 1] | s->cv2[k];
    }
    pslice(b->c, s->P);
    s->T = 0, s->tneed = INT32_MIN;
    if (!PROWS || !S) return;
    int add = 4 * __builtin_popcount(S), Lx = (s->c + add) / 10;
    uint32_t cov = PNOHOLE ? s->cvpre[10] : PHOLECOLS == 1 ? (PHOLD ? 0 : s->pm[10] | s->pb[10]) : pcov_rows(s->cv);
    s->T = s->a & (cov | (PHMAX + Lx >= 32 ? 0 : ~0u << (PHMAX + Lx)));
    s->tneed = 10 * __builtin_popcount(s->T) - psum(s->P, s->T) - (add - 4);
}
/* 0: not played or above H; 1: played without a clear, new window columns in nw[0..*nk);
 * 2: a row was filled (the caller uses `play`) */
/* pplace, pchild and pbound_core are forced inline (clang kept them as calls): one straight path
 * per placement in pgen; measured sky5e -n 1500 6.20 to 5.39 user s, sky3e -n 2000 10.58/10.49 to
 * 9.21/9.21, one-hole -n 300 2.30/2.30 to 2.05/2.04 (inlining pplace alone 5.89, with pchild 5.61) */
#define PINL __attribute__((always_inline)) inline
static PINL int pplace(const Board *b, const PSt *s, int p, int rot, int col, uint32_t nw[4], int *nk) {
    const Shape *sh = &SHAPES[p][rot];
    if (col > 10 - sh->width) return 0;
    if (PZONES >> col & ((1u << (sh->width - 1)) - 1u)) return 0; /* PRUNE_ZONES: straddles a wall */
    int shift = 32;
    for (int k = 0; k < 4; k++) {
        if (!sh->w[k]) continue;
        int d = 28 + (int)(sh->w[k] & 3u) - (col + k < 10 ? (int)s->ht[col + k] : 0);
        if (d < 0) d = 0;
        if (d < shift) shift = d;
    }
    int n = 10 - col < 4 ? 10 - col : 4;
    uint32_t m = s->pre[col] & s->suf[col + n], o = 0;
    for (int k = 0; k < n; k++) {
        nw[k] = b->c[col + k] | ((sh->w[k] & 0xF0000000u) >> shift);
        m &= nw[k], o |= nw[k];
    }
    *nk = n;
    if (m) return 2;
    if ((s->a | o) >> 20 || (s->a | o) >> H) return 0;
    if (PINH >= 0) { /* PRUNE_INHOLES: no clear, so only the window columns change their holes */
        int d = s->hl;
        for (int k = 0; k < n; k++) d += pcol_holes(nw[k]) - pcol_holes(b->c[col + k]);
        if (d > PINH) return 0;
    }
    return 1;
}
/* 1 iff (p, rot, col) is played from b within H rows and the child passes pbound(child, S2);
 * the child is written to nb */
#ifdef CCCHECK
static void pccheck(const Board *b, uint32_t S);
#define pchild pchild_
#endif
static PINL int pchild(const Board *b, const PSt *s, int p, int rot, int col, uint32_t S2, Board *nb) {
    uint32_t nw[4], D[4];
    int nk, r = pplace(b, s, p, rot, col, nw, &nk);
    if (!r) return 0;
    if (r == 2) {
        int lines;
        return play(b, p, rot, col, nb, &lines) == OUT_PLAYED && xwithin(nb) && pinh_ok(nb) && pbound(nb, S2);
    }
    uint32_t o = 0, cov = 0;
    int inT = 0;
    for (int k = 0; k < nk; k++) o |= nw[k], D[k] = nw[k] & ~b->c[col + k], inT += __builtin_popcount(D[k] & s->T);
    if (inT < s->tneed) return 0; /* fails the first test of pbound_core (see pst_init) */
    if (PROWS && PHOLECOLS == 1) {
        /* `phole1` on the child, with U, M2 and base from the parent's prefix / suffix rows outside
         * the window and the new window columns; the exempt columns only when base passes */
        uint32_t P[4] = {s->P[0], s->P[1], s->P[2], s->P[3]}, ncv[4], ncv2[4], pu = s->pu[col], su = s->su[col + nk];
        uint32_t U = pu | su, M2 = s->pm[col] | s->sm[col + nk] | (pu & su), B = s->pb[col] | s->sb[col + nk];
        for (int k = 0; k < nk; k++) {
            ncv[k] = pcover(nw[k]), ncv2[k] = pcoverj(nw[k], PHOLEJ), padd(P, D[k]);
            M2 |= U & ncv[k], U |= ncv[k], B |= ncv2[k];
        }
        uint32_t base = M2 | B, a2 = s->a | o;
        int r;
        *nb = *b;
        for (int k = 0; k < nk; k++) nb->c[col + k] = nw[k];
        if (PHOLD) r = 0;
        else r = pbound_core(a2, s->c + 4, base, P, NULL, 0, S2, nb->c);
        if (r && base != U) {
            uint32_t cv[10], cv2[10];
            memcpy(cv, s->cv, sizeof cv), memcpy(cv2, s->cv2, sizeof cv2);
            for (int k = 0; k < nk; k++) cv[col + k] = ncv[k], cv2[col + k] = ncv2[k];
            r = phole1_tail(a2, s->c + 4, nb->c, cv, cv2, U, M2, base, P, S2);
        }
#ifdef HCCHECK
        if (!r) {
            uint32_t cv[10];
            memcpy(cv, s->cv, sizeof cv);
            for (int k = 0; k < nk; k++) cv[col + k] = ncv[k];
            int old = pbound_core(a2, s->c + 4, pcov_rows(cv), P, NULL, 0, S2, NULL);
            if (PHOLD) r = old;
            else if (old) {
                Board cb = *b;
                for (int k = 0; k < nk; k++) cb.c[col + k] = nw[k];
                phcheck(&cb, S2);
            }
        }
#endif
        if (!r) return 0;
    } else {
        if (PROWS && PNOHOLE) {
            cov = s->cvpre[col] | s->cvsuf[col + nk];
            for (int k = 0; k < nk; k++) cov |= pcover(nw[k]);
        } else if (PROWS && PHOLECOLS < 10) {
            uint32_t cv[10];
            memcpy(cv, s->cv, sizeof cv);
            for (int k = 0; k < nk; k++) cv[col + k] = pcover(nw[k]);
            cov = pcov_rows(cv);
        }
        *nb = *b;
        for (int k = 0; k < nk; k++) nb->c[col + k] = nw[k];
        return pbound_core(s->a | o, s->c + 4, cov, s->P, D, nk, S2, nb->c);
    }
    *nb = *b;
    for (int k = 0; k < nk; k++) nb->c[col + k] = nw[k];
    return 1;
}
#ifdef CCCHECK
#undef pchild
/* a child the cut rejects that the cut without the column cut accepts is decided without it */
static inline int pchild(const Board *b, const PSt *s, int p, int rot, int col, uint32_t S2, Board *nb) {
    int r = pchild_(b, s, p, rot, col, S2, nb), lines;
    Board rb;
    if (!r && !PCOLOFF && play(b, p, rot, col, &rb, &lines) == OUT_PLAYED && xwithin(&rb) && pinh_ok(&rb) && pzone_ok(p, rot, col)) {
        PCOLOFF = 1;
        int old = pbound(&rb, S2);
        PCOLOFF = 0;
        if (old) pccheck(&rb, S2);
    }
    return r;
}
#endif
static inline int pfits_ac(uint32_t a, int c) {
    return height_of(a) <= PHMAX && c < 256 && (PCELLS[c >> 6] >> (c & 63) & 1);
}
/* 1 iff (p, rot, col) is played from b within H rows and pfits(child); the child is written to nb */
static inline int pleaf(const Board *b, const PSt *s, int p, int rot, int col, Board *nb) {
    uint32_t nw[4];
    int nk, r = pplace(b, s, p, rot, col, nw, &nk);
    if (!r) return 0;
    if (r == 2) {
        int lines;
        return play(b, p, rot, col, nb, &lines) == OUT_PLAYED && xwithin(nb) && pinh_ok(nb) && pfits(nb);
    }
    uint32_t o = 0;
    for (int k = 0; k < nk; k++) o |= nw[k];
    if (!pfits_ac(s->a | o, s->c + 4)) return 0;
    *nb = *b;
    for (int k = 0; k < nk; k++) nb->c[col + k] = nw[k];
    return 1;
}
static inline int pbound(const Board *b, uint32_t S) {
    uint32_t a = 0;
    int c = 0;
    for (int k = 0; k < 10; k++) a |= b->c[k], c += __builtin_popcount(b->c[k]);
    uint32_t cv[10], cv2[10], P[4];
    for (int k = 0; k < 10; k++) cv[k] = pcover(b->c[k]), cv2[k] = PHOLECOLS == 1 ? pcoverj(b->c[k], PHOLEJ) : 0;
    pslice(b->c, P);
    int r = pcut(a, c, b->c, cv, cv2, P, S);
#ifdef HCCHECK
    if (!r && PROWS && PHOLECOLS == 1 && !PHOLD && pbound_core(a, c, pcov_rows(cv), P, NULL, 0, S, NULL)) phcheck(b, S);
#endif
    return r;
}

typedef struct {
    Board b;
    uint32_t gen, wgen;
    uint8_t S, win, mv[7], pad[7];
} PEnt; /* 64 bytes: one cache line */
typedef struct PT {
    int id;
    PEnt *m;
    uint64_t cap, capmax, n;
    uint32_t gen, wgen;
    uint32_t *ekey, *egen, *elist, ecap, en, egn;
    uint32_t *ar;
    uint64_t an, acap;
    uint64_t states, singles, roots, won, clears, nst;
    uint64_t kfw, kfl, lvl[8], lwin[8], lgen[8], lrec[8], lzero[8], ltp, plays, shits, mhits; /* -v counters only */
    const uint32_t *todo;
    uint64_t ntodo;
    const uint64_t *tgt; /* funnel: the target bit set of this table (NULL: PALIVEW) */
    _Atomic uint64_t *ctr;
    int bad;
    uint8_t kord[128][7];  /* kinds in the order they are generated at (., S): most refutations first */
    uint32_t kcnt[128][7]; /* refutations by each kind at kinds left S (ordering only) */
} PT;

static uint64_t pm_find_at(PT *t, const Board *b, uint32_t S, uint64_t h, int *found) {
    while (t->m[h].gen == t->gen) {
        if (t->m[h].S == S && !memcmp(&t->m[h].b, b, sizeof *b)) {
            *found = 1;
            return h;
        }
        h = (h + 1) & (t->cap - 1);
    }
    *found = 0;
    return h;
}
static inline uint64_t pm_find(PT *t, const Board *b, uint32_t S, int *found) {
    return pm_find_at(t, b, S, xhash(b, S) & (t->cap - 1), found);
}
static void pm_store(PT *t, const Board *b, uint32_t S, int win, const uint8_t *mv) {
    if ((t->n + 1) * 10 > t->cap * 7) {
        if (t->cap < t->capmax) {
            uint64_t nc = t->cap * 2;
            PEnt *n = aligned_alloc(64, nc * sizeof(PEnt));
            if (n) memset(n, 0, nc * sizeof(PEnt));
            if (!n) {
                fprintf(stderr, "prune: out of memory (memo)\n");
                exit(4);
            }
            for (uint64_t i = 0; i < t->cap; i++)
                if (t->m[i].gen == t->gen) {
                    uint64_t h = xhash(&t->m[i].b, t->m[i].S) & (nc - 1);
                    while (n[h].gen == t->gen) h = (h + 1) & (nc - 1);
                    n[h] = t->m[i];
                }
            free(t->m);
            t->m = n, t->cap = nc;
        } else {
            /* full: forget everything (every stored value stays true; only work is lost) */
            t->gen++, t->n = 0, t->clears++;
        }
    }
    int found;
    uint64_t h = pm_find(t, b, S, &found);
    PEnt *e = &t->m[h];
    e->b = *b, e->S = (uint8_t)S, e->win = (uint8_t)win, e->wgen = 0;
    memcpy(e->mv, mv, 7);
    if (!found) e->gen = t->gen, t->n++;
}

/* a kind with at most PEAGER candidates is decided as soon as it is generated (from states
 * with at least PEAGER_MIN kinds left); measured on sky4 samples, 4 and 2 are best */
#ifndef PEAGER
#define PEAGER 4
#endif
#ifndef PEAGER_MIN
#define PEAGER_MIN 2
#endif
/* kind p refuted a state with kinds left S: move it ahead of kinds with fewer refutations */
static inline void pkill(PT *t, uint32_t S, int p) {
    uint32_t *c = t->kcnt[S];
    uint8_t *o = t->kord[S];
    if (++c[p] >= 1u << 30)
        for (int q = 0; q < 7; q++) c[q] >>= 1;
    int i = 0;
    while (o[i] != p) i++;
    for (; i > 0 && c[o[i - 1]] < c[p]; i--) o[i] = o[i - 1], o[i - 1] = (uint8_t)p;
}

/* the order in which `ptry` decides the candidates of a kind (smaller first): fewest cells (line
 * clears), then fewest holes (a hole must be cleared under a hole-free target, and holey children
 * lose far more often), then the least bumpiness and height. Ordering only. Measured against
 * pscore (cells, height), 2 threads, user s: sky3e -n 2000 13.03/13.12 to 10.43/10.41, sky5e
 * -n 1500 7.84 to 6.08, one-hole -n 300 2.36/2.39 to 2.29/2.31, sky4 round-2 set -n 300 4.15 to
 * 2.85 (3.15M to 2.00M states); holes alone (weight 16 to 2048) gave most of it, bumpiness 2 a
 * further 1.5 to 6%, cell weights 4 and 8 the same. */
static inline int ptscore(const Board *b) {
    uint32_t a = 0;
    int c = 0, holes = 0, bump = 0;
    for (int k = 0; k < 10; k++) a |= b->c[k], c += __builtin_popcount(b->c[k]), holes += height_of(b->c[k]) - __builtin_popcount(b->c[k]);
    for (int k = 0; k < 9; k++) bump += abs(height_of(b->c[k]) - height_of(b->c[k + 1]));
    return c * 32 + holes * 64 + 2 * bump + height_of(a);
}
static inline int pscore(const Board *b) {
    uint32_t a = 0;
    int c = 0;
    for (int k = 0; k < 10; k++) a |= b->c[k], c += __builtin_popcount(b->c[k]);
    return c * 32 + height_of(a);
}

/* exact: 1 iff the player wins (b, S) into PALIVE with every board within H rows */
/* Move hints (ordering only): hn[p] is a placement (rot * 16 + col) of kind p to try first. A
 * state passes to each child the moves it has chosen so far for its other kinds, and after a
 * child wins it takes the moves that child chose for the kinds still left. Placements in
 * columns apart commute, so the orders p then q and q then p then reach the same (board, kinds
 * left), which the memo already holds: a won bag costs far fewer states. */
static int pdecide_h(PT *t, const Board *b, uint32_t S, const uint8_t *hin);
static int pdecide(PT *t, const Board *b, uint32_t S) { return pdecide_h(t, b, S, NULL); }
/* the hints of a won child (c, S2) for the kinds of S2 (its memo entry, if any) */
static inline void plearn(PT *t, const Board *c, uint32_t S2, uint8_t *hn) {
    if (!(S2 & (S2 - 1))) return;
    int f;
    uint64_t x = pm_find(t, c, S2, &f);
    if (!f || !t->m[x].win) return;
    for (int q = 0; q < 7; q++)
        if (S2 >> q & 1 && t->m[x].mv[q] != 255) hn[q] = t->m[x].mv[q];
}
/* puts the candidate with move hint (if any) first in ord[0..n) */
static inline void phint_first(const uint8_t *cm, int *ord, int n, uint8_t hint) {
    if (hint == 255) return;
    for (int j = 0; j < n; j++)
        if (cm[ord[j]] == hint) {
            int x = ord[j];
            for (; j > 0; j--) ord[j] = ord[j - 1];
            ord[0] = x;
            return;
        }
}
/* the candidates of kind p at (b, S) (S2 = S minus p) other than placement `skip`: the children
 * that pass the cut, minus those the memo knows; -1 when the memo knows one wins (mv[p] and the
 * hints are then set from it) */
static int pgen(PT *t, const Board *b, const PSt *st, int p, uint32_t S2, Board *cand, uint8_t *cmv, uint8_t skip,
                uint8_t *mv, uint8_t *hn) {
    int n = 0, ls = __builtin_popcount(S2) + 1;
    uint64_t hs[40];
    for (int rot = 0; rot < NROT[p]; rot++)
        for (int col = 0; col < 10; col++) {
            int lines;
            Board *nb = &cand[n];
            t->plays++;
#ifdef PBCHECK
            {
                Board rb;
                int x = play(b, p, rot, col, &rb, &lines) == OUT_PLAYED && xwithin(&rb) && pinh_ok(&rb) && pzone_ok(p, rot, col) && pbound(&rb, S2);
                int y = pchild(b, st, p, rot, col, S2, nb);
                if (x != y || (x && memcmp(&rb, nb, sizeof rb)) || (x && !pbound_ref(&rb, S2))) {
                    fprintf(stderr, "PBCHECK mismatch\n");
                    exit(9);
                }
            }
#endif
            (void)lines;
            if (rot * 16 + col == skip || !pchild(b, st, p, rot, col, S2, nb)) continue;
            t->lgen[ls]++;
            cmv[n] = (uint8_t)(rot * 16 + col);
            if (S2 & (S2 - 1)) hs[n] = xhash(nb, S2) & (t->cap - 1), __builtin_prefetch(&t->m[hs[n]]);
            n++;
        }
    if (!(S2 & (S2 - 1))) return n; /* singles are not memoised */
    int m = 0;
    for (int j = 0; j < n; j++) {
        int f2;
        uint64_t h2 = pm_find_at(t, &cand[j], S2, hs[j], &f2);
        if (f2) {
            if (t->m[h2].win) {
                t->kfw++;
                mv[p] = hn[p] = cmv[j];
                for (int q = 0; q < 7; q++)
                    if (S2 >> q & 1 && t->m[h2].mv[q] != 255) hn[q] = t->m[h2].mv[q];
                return -1;
            }
            t->kfl++;
            continue;
        }
        cand[m] = cand[j], cmv[m++] = cmv[j];
    }
    return m;
}
/* decides the n candidates of kind p (fewest cells, then lowest height, the hinted one first)
 * until one wins: 1 (mv[p] and the hints set), else 0 */
static int ptry(PT *t, const Board *cand, const uint8_t *cmv, int n, int p, uint32_t S2, uint8_t *mv, uint8_t *hn) {
    int ord[40], sc[40], ls = __builtin_popcount(S2) + 1;
    for (int j = 0; j < n; j++) {
        sc[j] = ptscore(&cand[j]), ord[j] = j;
        for (int k = j; k > 0 && sc[ord[k]] < sc[ord[k - 1]]; k--) {
            int x = ord[k];
            ord[k] = ord[k - 1], ord[k - 1] = x;
        }
    }
    phint_first(cmv, ord, n, hn[p]);
    for (int j = 0; j < n; j++) {
        t->lrec[ls]++;
        int r = pdecide_h(t, &cand[ord[j]], S2, hn);
        if (atomic_load_explicit(&PSTOPF, memory_order_relaxed)) return 0;
        if (r) {
            mv[p] = hn[p] = cmv[ord[j]], plearn(t, &cand[ord[j]], S2, hn);
            return 1;
        }
    }
    return 0;
}
static int pdecide_h(PT *t, const Board *b, uint32_t S, const uint8_t *hin) {
    if (!S) return plive(b);
    int found;
    if (!(S & (S - 1))) { /* one kind left: some placement ends in L_{i-1} (not memoised) */
        int p = __builtin_ctz(S), win = 0, n = 0;
        uint8_t mv[7], cm[40];
        Board nbs[40];
        uint64_t hs[40];
        memset(mv, 255, sizeof mv);
        PSt st;
        pst_init(b, &st, 0, 0);
        for (int rot = 0; rot < NROT[p]; rot++)
            for (int col = 0; col < 10; col++) {
#ifdef PBCHECK
                {
                    Board rb, fb;
                    int lines, x = play(b, p, rot, col, &rb, &lines) == OUT_PLAYED && xwithin(&rb) && pinh_ok(&rb) && pzone_ok(p, rot, col) && pfits(&rb);
                    int y = pleaf(b, &st, p, rot, col, &fb);
                    if (x != y || (x && memcmp(&rb, &fb, sizeof rb))) {
                        fprintf(stderr, "PBCHECK leaf mismatch\n");
                        exit(9);
                    }
                }
#endif
                if (pleaf(b, &st, p, rot, col, &nbs[n])) {
                    if (PSKY) { /* the index and one bit: no probe */
                        int64_t x = psky_index(&nbs[n]);
                        t->ltp++;
                        if (x >= 0 && pbit(t->tgt ? t->tgt : PALIVEW, (uint64_t)x)) {
                            t->singles++;
                            return 1;
                        }
                        continue;
                    }
                    hs[n] = xhash(&nbs[n], 0) & (LTCAP - 1), cm[n] = (uint8_t)(rot * 16 + col);
                    __builtin_prefetch(&LT[hs[n]]);
                    n++;
                }
            }
        for (int j = 0; j < n; j++)
            if (t->ltp++, plive_at(&nbs[j], hs[j]) >= 0) {
                mv[p] = cm[j], win = 1;
                break;
            }
        t->singles++;
        (void)mv;
        return win;
    }
    if (atomic_load_explicit(&PSTOPF, memory_order_relaxed)) return 0;
    PSt st;
    pst_init(b, &st, 1, S);
#if defined(HCCHECK) || defined(CCCHECK)
    if (!pcut(st.a, st.c, b->c, st.cv, st.cv2, st.P, S)) { /* pbound(b, S) */
#else
    /* a child of a search state (hints given) passed this cut in pchild already */
    if (!hin && !pcut(st.a, st.c, b->c, st.cv, st.cv2, st.P, S)) { /* pbound(b, S) */
#endif
#ifdef CCCHECK
        if (!PCOLOFF) {
            PCOLOFF = 1;
            int old = pcut(st.a, st.c, b->c, st.cv, st.cv2, st.P, S);
            PCOLOFF = 0;
            if (old) pccheck(b, S);
        }
#endif
#ifdef HCCHECK
        if (PROWS && PHOLECOLS == 1 && !PHOLD && pbound_core(st.a, st.c, pcov_rows(st.cv), st.P, NULL, 0, S, NULL)) phcheck(b, S);
#endif
        return 0;
    }
    uint64_t h = pm_find(t, b, S, &found);
    if (found) return t->mhits++, t->m[h].win;
    if ((++t->nst & 0x3FFF) == 0 && now_s() - T0 > WALL) {
        atomic_store(&PSTOPF, 1);
        return 0;
    }
    t->states++, t->lvl[__builtin_popcount(S)]++;
    int ls = __builtin_popcount(S);
    Board cand[7][40], hb[7];
    uint8_t cmv[7][40];
    int nc[7], need[7], nneed = 0, hk[7], nhk = 0;
    uint8_t mv[7], hn[7], hmv[7];
    memset(mv, 255, sizeof mv);
    if (hin) memcpy(hn, hin, 7);
    else memset(hn, 255, 7);
    for (int oi = 0; oi < 7; oi++) { /* stops at the first kind without a candidate */
        int p = t->kord[S][oi];
        if (!(S >> p & 1)) continue;
        uint32_t S2 = S & ~(1u << p);
        if (hn[p] != 255 && pchild(b, &st, p, hn[p] / 16, hn[p] % 16, S2, &hb[p])) {
            hk[nhk++] = p, hmv[p] = hn[p]; /* a hinted placement that passes the cut: this kind goes last */
            continue;
        }
        int n = pgen(t, b, &st, p, S2, cand[p], cmv[p], 255, mv, hn);
        if (n < 0) continue;
        nc[p] = n;
        if (!n) {
            t->lzero[ls]++;
            pkill(t, S, p);
            pm_store(t, b, S, 0, mv);
            return 0;
        }
        if (n <= PEAGER && ls >= PEAGER_MIN) {
            /* a kind with very few candidates is decided at once (it often refutes the state,
             * and then the other kinds need not be generated) */
            int ok = ptry(t, cand[p], cmv[p], n, p, S2, mv, hn);
            if (atomic_load_explicit(&PSTOPF, memory_order_relaxed)) return 0;
            if (!ok) {
                pkill(t, S, p);
                pm_store(t, b, S, 0, mv);
                return 0;
            }
            continue;
        }
        need[nneed++] = p;
    }
    /* hinted kinds: the hinted placement first (its child alone: when it wins, the other
     * placements of the kind are never generated), then the others as above */
    for (int i = 0; i < nhk; i++) {
        int p = hk[i], ok = 0;
        uint32_t S2 = S & ~(1u << p);
        uint8_t hm = hmv[p];
        t->lrec[ls]++;
        int r = pdecide_h(t, &hb[p], S2, hn);
        if (atomic_load_explicit(&PSTOPF, memory_order_relaxed)) return 0;
        if (r) {
            mv[p] = hm, plearn(t, &hb[p], S2, hn);
            continue;
        }
        int n = pgen(t, b, &st, p, S2, cand[p], cmv[p], hm, mv, hn);
        if (n < 0) continue;
        if (n) ok = ptry(t, cand[p], cmv[p], n, p, S2, mv, hn);
        else t->lzero[ls]++;
        if (atomic_load_explicit(&PSTOPF, memory_order_relaxed)) return 0;
        if (!ok) {
            pkill(t, S, p);
            pm_store(t, b, S, 0, mv);
            return 0;
        }
    }
    int bsc[7];
    for (int i = 0; i < nneed; i++) {
        int p = need[i], m = INT32_MAX;
        for (int j = 0; j < nc[p]; j++) {
            int x = ptscore(&cand[p][j]);
            if (x < m) m = x;
        }
        bsc[p] = m;
    }
    /* the kinds with more than PEAGER candidates are tried worst first: by their best candidate's
     * ptscore, highest first (the kind whose best placement looks worst most likely refutes the
     * state; at a won state the order does not matter). Ordering only. Measured against fewest
     * candidates first, 2 threads, user s: sky3e -n 2000 8.88/8.84 to 7.76/7.87, sky5e -n 1500
     * 5.23/5.23 to 4.55/4.53, one-hole -n 300 1.98/1.99 to 1.79/1.69, sky4 round-2 set -n 300
     * 2.55/2.48 to 2.33/2.34. */
    for (int i = 1; i < nneed; i++)
        for (int j = i; j > 0 && bsc[need[j]] > bsc[need[j - 1]]; j--) {
            int x = need[j];
            need[j] = need[j - 1], need[j - 1] = x;
        }
    for (int i = 0; i < nneed; i++) {
        int p = need[i], ok = ptry(t, cand[p], cmv[p], nc[p], p, S & ~(1u << p), mv, hn);
        if (atomic_load_explicit(&PSTOPF, memory_order_relaxed)) return 0;
        if (!ok) {
            pkill(t, S, p);
            pm_store(t, b, S, 0, mv);
            return 0;
        }
    }
    t->lwin[ls]++;
    pm_store(t, b, S, 1, mv);
    return 1;
}

static void pend_add(PT *t, uint32_t i) {
    if (2 * (t->en + 1) > t->ecap) {
        uint32_t nc = t->ecap * 2;
        free(t->ekey), free(t->egen);
        t->ekey = malloc((size_t)nc * 4), t->egen = calloc(nc, 4);
        t->elist = realloc(t->elist, (size_t)nc * 4);
        if (!t->ekey || !t->egen || !t->elist) {
            fprintf(stderr, "prune: out of memory (ends)\n");
            exit(4);
        }
        t->ecap = nc;
        for (uint32_t j = 0; j < t->en; j++) {
            uint32_t h = (uint32_t)(t->elist[j] * 2654435761u) & (nc - 1);
            while (t->egen[h] == t->egn) h = (h + 1) & (nc - 1);
            t->ekey[h] = t->elist[j], t->egen[h] = t->egn;
        }
    }
    uint32_t h = (uint32_t)(i * 2654435761u) & (t->ecap - 1);
    while (t->egen[h] == t->egn) {
        if (t->ekey[h] == i) return;
        h = (h + 1) & (t->ecap - 1);
    }
    t->ekey[h] = i, t->egen[h] = t->egn, t->elist[t->en++] = i;
}

/* funnel only (compact layout): a preference rank per index, lower first; at the last piece of a
 * walk the live end board of least rank is taken (NULL: the first live one). It changes which
 * end board the walk records, never a decision. */
static uint32_t *FRANK;

/* follows the found strategy from a won (b, S), collecting end boards; 0 on a stop */
static int pwalk(PT *t, const Board *b, uint32_t S) {
    if (!S) {
        int64_t i = plive_idx(b);
        if (i < 0 || !palive((uint64_t)i)) t->bad = 1;
        else pend_add(t, (uint32_t)i);
        return 1;
    }
    if (!(S & (S - 1))) {
        int p = __builtin_ctz(S);
        Board best;
        uint32_t br = UINT32_MAX;
        int any = 0;
        for (int rot = 0; rot < NROT[p]; rot++)
            for (int col = 0; col < 10; col++) {
                Board nb;
                int lines;
                if (play(b, p, rot, col, &nb, &lines) != OUT_PLAYED || !xwithin(&nb) || !pinh_ok(&nb) || !pzone_ok(p, rot, col)) continue;
                int64_t x = plive_idx(&nb);
                if (x < 0) continue;
                if (!FRANK) return pwalk(t, &nb, 0);
                if (!any || FRANK[x] < br) best = nb, br = FRANK[x], any = 1;
            }
        if (any) return pwalk(t, &best, 0);
        t->bad = 1;
        return 1;
    }
    int found;
    uint64_t h = pm_find(t, b, S, &found);
    if (!found) { /* forgotten by a memo reset: decide again (exact, so it wins again) */
        int r = pdecide(t, b, S);
        if (atomic_load(&PSTOPF)) return 0;
        h = pm_find(t, b, S, &found);
        if (!r || !found) {
            t->bad = 1;
            return 1;
        }
    }
    if (!t->m[h].win) {
        t->bad = 1;
        return 1;
    }
    if (t->m[h].wgen == t->wgen) return 1;
    t->m[h].wgen = t->wgen;
    uint8_t mv[7];
    memcpy(mv, t->m[h].mv, 7);
    for (int p = 0; p < 7; p++) {
        if (!(S >> p & 1)) continue;
        Board nb;
        int lines;
        if (mv[p] == 255 || play(b, p, mv[p] / 16, mv[p] % 16, &nb, &lines) != OUT_PLAYED || !xwithin(&nb) || !pinh_ok(&nb) ||
            !pzone_ok(p, mv[p] / 16, mv[p] % 16)) {
            t->bad = 1;
            return 1;
        }
        if (!pwalk(t, &nb, S & ~(1u << p))) return 0;
    }
    return 1;
}

/* PRUNE_STREAM=FILE (sample only): for each decided root, the moves of the strategy found, for
 * the independent checker search-c/verify_family.c (its header defines the format and the walk
 * order: depth first, each (board, kinds left) once per root, kinds in the order I J L O S T Z,
 * a move byte = orientation rank * 16 + leftmost column, the rank of the orientation's cell mask
 * among the kind's sorted distinct masks). Read only after a root is decided; never changes a
 * decision. A lost root is an 'L' record, a failed walk an 'X' record. */
static FILE *PSTREAM;
static pthread_mutex_t PSTREAM_MU = PTHREAD_MUTEX_INITIALIZER;
static uint64_t PSTREAM_RECS;
static const int PS_PIECE[7] = {1, 6, 5, 0, 2, 4, 3}; /* stream kind I J L O S T Z -> piece */
static uint8_t PS_RANK[7][4];                       /* (piece, rot) -> orientation rank */
typedef struct {
    Board b;
    uint32_t S, gen;
} PSSeen;
typedef struct {
    PSSeen *t;
    uint64_t cap, n;
    uint32_t gen;
    uint8_t *buf;
    uint64_t bn, bcap;
} PSCtx;
static PSCtx *PSC;

static void ps_init_ranks(void) {
    for (int p = 0; p < 7; p++) {
        uint16_t mk[4];
        for (int r = 0; r < NROT[p]; r++) {
            Board e = {{0}}, nb;
            int lines;
            if (play(&e, p, r, 0, &nb, &lines) != OUT_PLAYED) exit(5);
            mk[r] = 0;
            for (int c = 0; c < 4; c++)
                for (int y = 0; y < 4; y++)
                    if (nb.c[c] >> y & 1) mk[r] |= (uint16_t)(1u << (4 * y + c));
        }
        for (int r = 0; r < NROT[p]; r++) {
            PS_RANK[p][r] = 0;
            for (int q = 0; q < NROT[p]; q++) PS_RANK[p][r] += mk[q] < mk[r];
        }
    }
}
static int ps_seen(PSCtx *c, const Board *b, uint32_t S) {
    if (2 * (c->n + 1) > c->cap) {
        uint64_t nc = c->cap ? c->cap * 2 : 1u << 14;
        PSSeen *n = calloc(nc, sizeof *n);
        if (!n) exit(4);
        for (uint64_t i = 0; i < c->cap; i++)
            if (c->t[i].gen == c->gen) {
                uint64_t h = xhash(&c->t[i].b, c->t[i].S) & (nc - 1);
                while (n[h].gen == c->gen) h = (h + 1) & (nc - 1);
                n[h] = c->t[i];
            }
        free(c->t);
        c->t = n, c->cap = nc;
    }
    uint64_t h = xhash(b, S) & (c->cap - 1);
    while (c->t[h].gen == c->gen) {
        if (c->t[h].S == S && !memcmp(&c->t[h].b, b, sizeof *b)) return 1;
        h = (h + 1) & (c->cap - 1);
    }
    c->t[h].b = *b, c->t[h].S = S, c->t[h].gen = c->gen, c->n++;
    return 0;
}
static void ps_emit(PSCtx *c, uint8_t m) {
    if (c->bn == c->bcap) {
        c->bcap = c->bcap ? c->bcap * 2 : 1u << 16;
        c->buf = realloc(c->buf, c->bcap);
        if (!c->buf) exit(4);
    }
    c->buf[c->bn++] = m;
}
/* the strategy from a won (b, S) in the checker's walk order; 0 on a stop or a failure */
static int ps_walk(PT *t, PSCtx *c, const Board *b, uint32_t S) {
    uint8_t mv[7];
    if (!(S & (S - 1))) {
        int p = __builtin_ctz(S);
        for (int rot = 0; rot < NROT[p]; rot++)
            for (int col = 0; col < 10; col++) {
                Board nb;
                int lines;
                if (play(b, p, rot, col, &nb, &lines) != OUT_PLAYED || !xwithin(&nb) || plive_idx(&nb) < 0 || !pinh_ok(&nb) ||
                    !pzone_ok(p, rot, col))
                    continue;
                ps_emit(c, (uint8_t)(PS_RANK[p][rot] * 16 + col));
                return 1;
            }
        return 0;
    }
    int found;
    uint64_t h = pm_find(t, b, S, &found);
    if (!found) { /* forgotten by a memo reset: decide again (exact, so it wins again) */
        int r = pdecide(t, b, S);
        if (atomic_load(&PSTOPF)) return 0;
        h = pm_find(t, b, S, &found);
        if (!r || !found) return 0;
    }
    if (!t->m[h].win) return 0;
    memcpy(mv, t->m[h].mv, 7);
    for (int k = 0; k < 7; k++) {
        int p = PS_PIECE[k];
        if (!(S >> p & 1)) continue;
        Board nb;
        int lines;
        if (mv[p] == 255 || play(b, p, mv[p] / 16, mv[p] % 16, &nb, &lines) != OUT_PLAYED || !xwithin(&nb)) return 0;
        ps_emit(c, (uint8_t)(PS_RANK[p][mv[p] / 16] * 16 + mv[p] % 16));
        uint32_t S2 = S & ~(1u << p);
        if (!S2) {
            if (plive_idx(&nb) < 0) return 0;
        } else if (!ps_seen(c, &nb, S2) && !ps_walk(t, c, &nb, S2))
            return 0;
    }
    return 1;
}
static void ps_write(int tag, const Board *b, const uint8_t *mv, uint64_t n) {
    uint8_t hd[49];
    hd[0] = (uint8_t)tag;
    for (int k = 0; k < 10; k++)
        for (int j = 0; j < 4; j++) hd[1 + 4 * k + j] = (uint8_t)(b->c[k] >> (8 * j));
    for (int j = 0; j < 8; j++) hd[41 + j] = (uint8_t)(n >> (8 * j));
    pthread_mutex_lock(&PSTREAM_MU);
    fwrite(hd, 1, tag == 'R' ? 49 : 41, PSTREAM);
    if (tag == 'R') fwrite(mv, 1, n, PSTREAM);
    PSTREAM_RECS++;
    pthread_mutex_unlock(&PSTREAM_MU);
}
static void ps_root(PT *t, const Board *b, int won) {
    if (!won) {
        ps_write('L', b, NULL, 0);
        return;
    }
    PSCtx *c = &PSC[t->id];
    c->gen++, c->n = 0, c->bn = 0;
    if (!c->gen) c->gen = 1, memset(c->t, 0, c->cap * sizeof *c->t);
    ps_seen(c, b, KINDS);
    if (ps_walk(t, c, b, KINDS)) ps_write('R', b, c->buf, c->bn);
    else if (!atomic_load(&PSTOPF)) ps_write('X', b, NULL, 0);
}

/* the first kinds p such that every placement of p first loses (b lost against all kinds) */
static uint8_t prefute(PT *t, const Board *b) {
    uint8_t m = 0;
    PSt st;
    pst_init(b, &st, 1, KINDS);
    for (int p = 0; p < 7; p++) {
        if (!(KINDS >> p & 1)) continue;
        uint32_t S2 = KINDS & ~(1u << p);
        int any = 0;
        for (int rot = 0; rot < NROT[p] && !any; rot++)
            for (int col = 0; col < 10 && !any; col++) {
                Board nb;
                if (!pchild(b, &st, p, rot, col, S2, &nb)) continue;
                any = pdecide(t, &nb, S2);
            }
        if (!any) m |= (uint8_t)(1u << p);
    }
    return m;
}

/* decides root i; its end list and refutation go to slot `slot` of PDOFF / PDLEN / PDTH / PREF
 * (i in a round, the position in the draw in a sample) */
static void proot(PT *t, uint32_t i, uint32_t slot, int keep_ends) {
    t->roots++;
    Board b;
    pboard(i, &b);
    int r = pdecide(t, &b, KINDS);
    if (atomic_load(&PSTOPF)) return;
    if (PSTREAM) ps_root(t, &b, r);
    if (!r) {
        if (PREF) PREF[slot] = prefute(t, &b);
        pstat_set(i, 3);
        if (PCHAOS) { /* the board and its mirror image leave the live set now */
            uint32_t j = PMIRROR ? pmir(i) : i;
            __atomic_fetch_and(&PALIVEW[i >> 6], ~(1ull << (i & 63)), __ATOMIC_RELAXED);
            if (j != i) pstat_set(j, 3), __atomic_fetch_and(&PALIVEW[j >> 6], ~(1ull << (j & 63)), __ATOMIC_RELAXED);
            atomic_fetch_add(&PCHAOS_N, 1);
        }
        return;
    }
    t->won++;
    if (keep_ends) {
        t->wgen++, t->egn++, t->en = 0;
        if (!pwalk(t, &b, KINDS)) return;
        if (PCHAOS && t->bad) {
            /* chaotic: the strategy (or a memo entry it used) reached a board removed after it was
             * found; the board stays live this round without a list and is decided again next round */
            t->bad = 0;
            pstat_set(i, 2);
            return;
        }
        /* -e auto: the lists would pass their share of -M; every list is dropped at the end of
         * the round (every live board is then decided again each round: the same L_i) */
        if (PENDS < 0 && (int64_t)(atomic_fetch_add(&PEUSED, t->en) + t->en) * 4 > PEBUDGET) atomic_store(&PEDROP, 1);
        if (atomic_load(&PEDROP)) {
            pstat_set(i, 2);
            return;
        }
        if (t->an + t->en > t->acap) {
            while (t->an + t->en > t->acap) t->acap = t->acap ? t->acap * 2 : 1u << 20;
            t->ar = realloc(t->ar, t->acap * 4);
            if (!t->ar) {
                fprintf(stderr, "prune: out of memory (end lists)\n");
                exit(4);
            }
        }
        memcpy(t->ar + t->an, t->elist, (size_t)t->en * 4);
        PDTH[slot] = (uint8_t)t->id, PDOFF[slot] = t->an, PDLEN[slot] = t->en;
        t->an += t->en;
    }
    pstat_set(i, 2);
}

static int PKEEP = 1;
/* with a todo list (a sample): its entries, slot = position; without (a round): every index i
 * with PSTAT 1 that is decided (not the larger image of a mirror pair), slot = i */
static void *pworker(void *arg) {
    PT *t = arg;
    uint64_t ch = t->todo ? 64 : 256;
    for (;;) {
        uint64_t s = atomic_fetch_add(t->ctr, ch);
        if (s >= t->ntodo || atomic_load(&PSTOPF)) break;
        for (uint64_t j = s; j < s + ch && j < t->ntodo; j++) {
            uint32_t i = t->todo ? t->todo[j] : (uint32_t)j;
            if (!t->todo && (pstat(i) != 1 || (PMIRROR && pmir(i) < i))) continue;
            if (now_s() - T0 > WALL) atomic_store(&PSTOPF, 1);
            if (atomic_load(&PSTOPF)) break;
            proot(t, i, (uint32_t)j, PKEEP && !atomic_load_explicit(&PEDROP, memory_order_relaxed));
        }
    }
    return NULL;
}

static PT *PTS;
static void pthreads_init(int prune) {
    PTS = calloc((size_t)PTHREADS, sizeof(PT));
    uint64_t share = (uint64_t)(0.5 * (double)MEMCAP / PTHREADS), cm = 1u << 16;
    /* the memo is nearly useless on hole-free universes (sky3e -n 2000 -r 1, 2 threads: 549
     * hits in 21M states; 29.3 user seconds with 16 MiB per thread, 31.1 with 512 MiB), so the
     * compact layout capped it at 64 MiB per thread. With move hints its hits are transpositions
     * inside one root, which a small table keeps: prune caps it at 8 MiB per thread in both
     * layouts (sky5e -n 1500 -r 1, 2 threads: 7.62/7.50 user s against 7.89/7.95 with 64 MiB,
     * peak 61 against 296 MB; one-hole h2e1h -n 300 -r 3: 2.48/2.44 against 2.59/2.56, peak 51
     * against 286 MB); share too except with SHARE_STRAT=first, whose certificate takes the memo's
     * moves (same and reuse only check moves with it: k126 sky3e family SHARE_ROOTS=8000, same,
     * 33.66 against 32.92 user s, peak 311 against 205 MB). PRUNE_MEMO_MB=X sets the cap (MiB per
     * thread) */
    const char *mm = getenv("PRUNE_MEMO_MB");
    uint64_t mcap = mm ? (uint64_t)(atof(mm) * (double)(1u << 20)) : prune ? 8ull << 20 : PSKY ? 64ull << 20 : UINT64_MAX;
    if (share > mcap) share = mcap;
    while (cm * 2 * sizeof(PEnt) <= share) cm *= 2;
    for (int i = 0; i < PTHREADS; i++) {
        PT *t = &PTS[i];
        t->id = i, t->cap = 1u << 16, t->capmax = cm, t->gen = 1;
        for (int S = 0; S < 128; S++)
            for (int q = 0; q < 7; q++) t->kord[S][q] = (uint8_t)q;
        t->m = aligned_alloc(64, t->cap * sizeof(PEnt));
        if (t->m) memset(t->m, 0, t->cap * sizeof(PEnt));
        t->ecap = 1u << 12;
        t->ekey = malloc(t->ecap * 4), t->egen = calloc(t->ecap, 4), t->elist = malloc(t->ecap * 4);
        if (!t->m || !t->ekey || !t->egen || !t->elist) {
            fprintf(stderr, "prune: out of memory\n");
            exit(4);
        }
    }
}
#ifdef HCCHECK
static _Atomic uint32_t PHROUND = 1;
#endif
#ifdef CCCHECK
static _Atomic uint32_t PHROUND_CC = 1;
#endif
static void pthreads_newround(void) {
    for (int i = 0; i < PTHREADS; i++) PTS[i].gen++, PTS[i].n = 0, PTS[i].an = 0;
#ifdef CCCHECK
    PHROUND_CC++; /* the live set changes: the reference memos are dropped */
#endif
#ifdef HCCHECK
    PHROUND++; /* the live set changes: the reference memos are dropped */
#endif
}
#ifdef HCCHECK
static _Thread_local PT *PHCT;
static _Thread_local uint32_t PHCTROUND;
static _Atomic uint64_t PHCHECKS, PHCHECKWINS;
static void phcheck_report(void) {
    fprintf(stderr, "HCCHECK checks=%llu wins=%llu (positions the new hole cut rejected and the old accepted, each decided with the old cut)\n",
            (unsigned long long)PHCHECKS, (unsigned long long)PHCHECKWINS);
}
static void phcheck(const Board *b, uint32_t S) {
    static _Atomic int reg = 0;
    if (!atomic_exchange(&reg, 1)) atexit(phcheck_report);
    if (!PHCT) {
        PT *t = calloc(1, sizeof(PT));
        t->id = 255, t->cap = 1u << 16, t->capmax = 1u << 20, t->gen = 1;
        for (int S2 = 0; S2 < 128; S2++)
            for (int q = 0; q < 7; q++) t->kord[S2][q] = (uint8_t)q;
        t->m = aligned_alloc(64, t->cap * sizeof(PEnt));
        if (!t->m) exit(4);
        memset(t->m, 0, t->cap * sizeof(PEnt));
        PHCT = t, PHCTROUND = PHROUND;
    }
    if (PHCTROUND != PHROUND) PHCT->gen++, PHCT->n = 0, PHCTROUND = PHROUND;
    PHOLD = 1;
    int r = pdecide(PHCT, b, S);
    PHOLD = 0;
    PHCHECKS++;
    if (r && !atomic_load(&PSTOPF)) {
        PHCHECKWINS++;
        fprintf(stderr, "HCCHECK: the new hole cut rejected a position that wins (S=%u):", S);
        for (int k = 0; k < 10; k++) fprintf(stderr, " %u", b->c[k]);
        fprintf(stderr, "\n");
        exit(9);
    }
}
#endif
#ifdef CCCHECK
static _Thread_local PT *PCCT;
static _Thread_local uint32_t PCCTROUND;
static _Atomic uint64_t PCCHECKS;
static void pccheck_report(void) {
    fprintf(stderr, "CCCHECK checks=%llu wins=0 (positions the column cut rejected and the cut without it accepted, each decided without it)\n",
            (unsigned long long)PCCHECKS);
}
static void pccheck(const Board *b, uint32_t S) {
    static _Atomic int reg = 0;
    if (!atomic_exchange(&reg, 1)) atexit(pccheck_report);
    if (!PCCT) {
        PT *t = calloc(1, sizeof(PT));
        t->id = 254, t->cap = 1u << 16, t->capmax = 1u << 20, t->gen = 1;
        for (int S2 = 0; S2 < 128; S2++)
            for (int q = 0; q < 7; q++) t->kord[S2][q] = (uint8_t)q;
        t->m = aligned_alloc(64, t->cap * sizeof(PEnt));
        if (!t->m) exit(4);
        memset(t->m, 0, t->cap * sizeof(PEnt));
        PCCT = t, PCCTROUND = PHROUND_CC;
    }
    if (PCCTROUND != PHROUND_CC) PCCT->gen++, PCCT->n = 0, PCCTROUND = PHROUND_CC;
    PCOLOFF = 1;
    int r = pdecide(PCCT, b, S);
    PCOLOFF = 0;
    PCCHECKS++;
    if (r && !atomic_load(&PSTOPF)) {
        fprintf(stderr, "CCCHECK: the column cut rejected a position that wins (S=%u):", S);
        for (int k = 0; k < 10; k++) fprintf(stderr, " %u", b->c[k]);
        fprintf(stderr, "\n");
        exit(9);
    }
}
#endif
static void prun_todo(const uint32_t *todo, uint64_t n) {
    _Atomic uint64_t ctr = 0;
    pthread_t th[64];
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, (size_t)16 << 20);
    for (int i = 0; i < PTHREADS; i++) {
        PTS[i].todo = todo, PTS[i].ntodo = n, PTS[i].ctr = &ctr;
        if (pthread_create(&th[i], &at, pworker, &PTS[i]) != 0) {
            fprintf(stderr, "prune: cannot start a thread\n");
            exit(2);
        }
    }
    for (int i = 0; i < PTHREADS; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < PTHREADS; i++)
        if (PTS[i].bad) {
            fprintf(stderr, "prune: internal error, a won strategy did not replay\n");
            exit(4);
        }
}

static void pbounds(void) {
    PHMAX = 0, PHOLECOLS = 0, PHOLEJ = 0;
    memset(PCELLS, 0, sizeof PCELLS);
    if (PSKY) { /* hole-free: the heights and cell counts from the two 5-digit halves */
        uint8_t seenh[16] = {0};
        for (uint64_t w = 0; w < ((uint64_t)PN + 63) / 64; w++)
            for (uint64_t m = PALIVEW[w]; m; m &= m - 1) {
                uint64_t i = w * 64 + (uint64_t)__builtin_ctzll(m);
                uint32_t x = (uint32_t)(i / PB5), y = (uint32_t)(i % PB5);
                int h = PMAX5[x] > PMAX5[y] ? PMAX5[x] : PMAX5[y], c = PSUM5[x] + PSUM5[y];
                seenh[h] = 1;
                PCELLS[c >> 6] |= 1ull << (c & 63);
            }
        for (int h = 0; h < 16; h++)
            if (seenh[h]) PHMAX = h;
        PNOHOLE = 1;
        return;
    }
    for (uint32_t i = 0; i < PN; i++) {
        if (!PALIVE[i]) continue;
        int c = xcells(&PB[i]), h = xheight(&PB[i]), hc = 0;
        for (int k = 0; k < 10; k++) {
            uint32_t w = PB[i].c[k];
            int j = height_of(w) - __builtin_popcount(w); /* holes in this column */
            hc += j != 0;
            if (j > PHOLEJ) PHOLEJ = j;
        }
        if (hc > PHOLECOLS) PHOLECOLS = hc;
        if (h > PHMAX) PHMAX = h;
        if (c < 256) PCELLS[c >> 6] |= 1ull << (c & 63);
    }
    PNOHOLE = PHOLECOLS == 0;
}

static uint64_t puniverse_hash(void) { /* over the listed boards in index order (the same value in both layouts) */
    uint64_t h = 1469598103934665603ull;
    if (PSKY) {
        for (uint64_t w = 0; w < ((uint64_t)PN + 63) / 64; w++)
            for (uint64_t m = PLISTW[w]; m; m &= m - 1) {
                Board b;
                psky_board(w * 64 + (uint64_t)__builtin_ctzll(m), &b);
                for (int k = 0; k < 10; k++) h = (h ^ b.c[k]) * 1099511628211ull;
            }
        return h;
    }
    for (uint32_t i = 0; i < PN; i++)
        for (int k = 0; k < 10; k++) h = (h ^ PB[i].c[k]) * 1099511628211ull;
    return h;
}

/* the compact layout for heights <= B (B <= 8, so that the (B + 1)^10 indices fit 32 bits) */
static void psky_setup(int B) {
    PSKY = 1, PSKYH = B, PSKYB = B + 1, PB5 = 1;
    for (int k = 0; k < 5; k++) PB5 *= (uint32_t)PSKYB;
    PN = PB5 * PB5;
    PDIG5 = malloc((size_t)PB5 * 4), PREV5 = malloc((size_t)PB5 * 4);
    PMAX5 = malloc(PB5), PSUM5 = malloc(PB5), PMIN5 = malloc(PB5);
    PLISTW = calloc(((uint64_t)PN + 63) / 64, 8);
    if (!PDIG5 || !PREV5 || !PMAX5 || !PSUM5 || !PMIN5 || !PLISTW) {
        fprintf(stderr, "prune: out of memory (universe)\n");
        exit(4);
    }
    for (uint32_t v = 0; v < PB5; v++) {
        uint32_t d[5], y = v, packed = 0, rev = 0;
        for (int k = 4; k >= 0; k--) d[k] = y % (uint32_t)PSKYB, y /= (uint32_t)PSKYB; /* d[0] most significant */
        int mx = 0, mn = 15, sm = 0;
        for (int k = 0; k < 5; k++) {
            packed |= d[k] << 4 * k, rev = rev * (uint32_t)PSKYB + d[4 - k], sm += (int)d[k];
            if ((int)d[k] > mx) mx = (int)d[k];
            if ((int)d[k] < mn) mn = (int)d[k];
        }
        PDIG5[v] = packed, PREV5[v] = rev, PMAX5[v] = (uint8_t)mx, PSUM5[v] = (uint8_t)sm, PMIN5[v] = (uint8_t)mn;
    }
}

static int pload_universe(const char *spec) {
    uint64_t cap = 1u << 16;
    PB = NULL, PN = 0;
    const char *env = getenv("PRUNE_SKY");
    int skyok = !env || atoi(env) != 0, skyforce = env && atoi(env) == 2;
    if (!strncmp(spec, "sky:", 4)) {
        /* every hole-free board with heights <= B and some empty column (no full row); ",even":
         * an even cell count */
        int B = atoi(spec + 4), even = strstr(spec, ",even") != NULL;
        if (B < 1 || B > 8) {
            fprintf(stderr, "-u sky:B[,even] needs 1 <= B <= 8\n");
            return 0;
        }
        psky_setup(B);
        for (uint32_t x = 0; x < PB5; x++)
            for (uint32_t y = 0; y < PB5; y++)
                if ((!PMIN5[x] || !PMIN5[y]) && (!even || !((PSUM5[x] + PSUM5[y]) & 1))) {
                    uint64_t i = (uint64_t)x * PB5 + y;
                    PLISTW[i >> 6] |= 1ull << (i & 63);
                }
    } else if (!strncmp(spec, "rows:", 5)) {
        PB = malloc(cap * sizeof(Board));
        int B = atoi(spec + 5);
        if (B < 0 || B > 2 || B > H) {
            fprintf(stderr, "-u rows:B needs 0 <= B <= 2 and B <= H\n");
            return 0;
        }
        uint64_t n = 1;
        for (int r = 0; r < B; r++) n *= 1023;
        PB = realloc(PB, n * sizeof(Board));
        for (uint64_t x = 0; x < n; x++) {
            Board b = {{0}};
            uint64_t y = x;
            for (int r = 0; r < B; r++, y /= 1023)
                for (int k = 0; k < 10; k++) b.c[k] |= (uint32_t)((y % 1023) >> k & 1) << r;
            PB[PN++] = b;
        }
    } else {
        FILE *f = fopen(spec, "r");
        if (!f) {
            fprintf(stderr, "cannot read %s\n", spec);
            return 0;
        }
        /* while every board is hole-free with heights <= 8, keep only the heights (4 bits each,
         * column 0 in the top nibble); the first other board turns the list into column words */
        uint64_t *hv = skyok ? malloc(cap * 8) : NULL;
        int hmax = 0;
        if (!hv) PB = malloc(cap * sizeof(Board));
        char line[512];
        while (fgets(line, sizeof line, f)) {
            Board b;
            if (line[0] == '#' || line[0] == '\n') continue;
            if (!xparse_board(line, &b)) {
                fprintf(stderr, "%s: a line is not ten column words: %s", spec, line);
                fclose(f);
                return 0;
            }
            if (hv) {
                uint64_t v = 0;
                int ok = 1;
                for (int k = 0; k < 10 && ok; k++) {
                    uint32_t w = b.c[k];
                    int h = __builtin_popcount(w);
                    ok = !(w & (w + 1)) && h <= 8;
                    if (h > hmax) hmax = h;
                    v = v << 4 | (uint64_t)h;
                }
                if (ok) {
                    if (PN == cap) hv = realloc(hv, (cap *= 2) * 8);
                    if (!hv) return 0;
                    hv[PN++] = v;
                    continue;
                }
                PB = malloc(cap * sizeof(Board));
                if (!PB) return 0;
                for (uint32_t i = 0; i < PN; i++)
                    for (int k = 0; k < 10; k++) PB[i].c[k] = (1u << (hv[i] >> 4 * (9 - k) & 15)) - 1;
                free(hv), hv = NULL;
            }
            if (PN == cap) PB = realloc(PB, (cap *= 2) * sizeof(Board));
            if (!PB) return 0;
            PB[PN++] = b;
        }
        fclose(f);
        if (hv) {
            uint64_t space = 1;
            for (int k = 0; k < 10; k++) space *= (uint64_t)(hmax + 1);
            if (space <= (1ull << 24) || space <= 64ull * PN || skyforce) {
                uint32_t n = PN;
                psky_setup(hmax);
                for (uint32_t j = 0; j < n; j++) {
                    uint64_t i = 0;
                    for (int k = 0; k < 10; k++) i = i * (uint64_t)PSKYB + (hv[j] >> 4 * (9 - k) & 15);
                    PLISTW[i >> 6] |= 1ull << (i & 63);
                }
                free(hv), hv = NULL;
            } else {
                PB = malloc((PN ? PN : 1) * sizeof(Board));
                if (!PB) return 0;
                for (uint32_t i = 0; i < PN; i++)
                    for (int k = 0; k < 10; k++) PB[i].c[k] = (1u << (hv[i] >> 4 * (9 - k) & 15)) - 1;
                free(hv), hv = NULL;
            }
        }
    }
    if (PSKY) {
        uint64_t n = 0;
        for (uint64_t w = 0; w < ((uint64_t)PN + 63) / 64; w++) n += (uint64_t)__builtin_popcountll(PLISTW[w]);
        PNL = (uint32_t)n;
        return 1;
    }
    qsort(PB, PN, sizeof(Board), pboard_cmp);
    uint32_t m = 0;
    for (uint32_t i = 0; i < PN; i++)
        if (!m || pboard_cmp(&PB[m - 1], &PB[i])) PB[m++] = PB[i];
    PN = m, PNL = m;
    for (PSCAP = 1024; PSCAP < 2ull * PN; PSCAP *= 2);
    PSLOTS = calloc(PSCAP, 4);
    for (uint32_t i = 0; i < PN; i++) {
        uint64_t h = xhash(&PB[i], 0) & (PSCAP - 1);
        while (PSLOTS[h]) h = (h + 1) & (PSCAP - 1);
        PSLOTS[h] = i + 1;
    }
    return 1;
}

/* the reflection commutes with the engine: successor sets of (mirror b, mirror p) are the
 * mirror images of those of (b, p), on random boards, every kind */
static int pmirror_check(int trials) {
    uint32_t x = 12345;
    for (int tr = 0; tr < trials; tr++) {
        Board b;
        int rows = 1 + (int)(xs_next(&x) % 8);
        for (int k = 0; k < 10; k++) b.c[k] = xs_next(&x) & ((1u << rows) - 1) & xs_next(&x);
        Board mb = pmirror(&b);
        for (int p = 0; p < 7; p++) {
            Board s1[40], s2[40];
            int n1 = 0, n2 = 0, q = PMIRP[p];
            for (int rot = 0; rot < NROT[p]; rot++)
                for (int col = 0; col < 10; col++) {
                    Board nb;
                    int lines;
                    if (play(&b, p, rot, col, &nb, &lines) == OUT_PLAYED) s1[n1++] = pmirror(&nb);
                }
            for (int rot = 0; rot < NROT[q]; rot++)
                for (int col = 0; col < 10; col++) {
                    Board nb;
                    int lines;
                    if (play(&mb, q, rot, col, &nb, &lines) == OUT_PLAYED) s2[n2++] = nb;
                }
            qsort(s1, n1, sizeof(Board), pboard_cmp), qsort(s2, n2, sizeof(Board), pboard_cmp);
            int m1 = 0, m2 = 0;
            for (int i = 0; i < n1; i++)
                if (!m1 || pboard_cmp(&s1[m1 - 1], &s1[i])) s1[m1++] = s1[i];
            for (int i = 0; i < n2; i++)
                if (!m2 || pboard_cmp(&s2[m2 - 1], &s2[i])) s2[m2++] = s2[i];
            if (m1 != m2 || memcmp(s1, s2, (size_t)m1 * sizeof(Board))) return 0;
        }
    }
    return 1;
}

/* State files. PRUNE_STATE1 (no end lists) and PRUNE_STATE2 (with them): bytes PALIVE and PSTAT
 * per listed board in index order, then (2) per board the length and indices of its end list.
 * PRUNE_STATE3 (compact layout only, `layout=sky:B ends=0|1`): the bit set PALIVEW and the 2-bit
 * PSTATW as 64-bit words, then with ends=1 the lists per index as in 2. N is the number of
 * listed boards and hash the universe hash, the same in both layouts, so a state written in one
 * layout is read by the other (from 1 / 2 into the compact layout the lists are not read: they
 * name ranks, not indices; a dropped list only costs a decision). */
static int psave(const char *dir, int round) {
    char p[4200], q[4200];
    snprintf(p, sizeof p, "%s/prune.state.tmp", dir);
    snprintf(q, sizeof q, "%s/prune.state", dir);
    FILE *f = fopen(p, "wb");
    if (!f) return 0;
    int ends = PDLEN != NULL, ok;
    /* PRUNE_INHOLES=K: the header starts with `PRUNE_INHOLES=K ` (older binaries refuse it) */
    if (PINH >= 0) fprintf(f, "PRUNE_INHOLES=%d ", PINH);
    /* PRUNE_ZONES=MASK: then `PRUNE_ZONES=MASK ` (older binaries refuse it) */
    if (PZONES) fprintf(f, "PRUNE_ZONES=%u ", PZONES);
    if (PSKY) {
        /* a chaotic cut writes PRUNE_STATE4 (= 3 plus live0), which older binaries refuse: they
         * would resume the round without counting the boards removed before the cut */
        fprintf(f, "PRUNE_STATE%d H=%d K=%u N=%u hash=%016llx round=%d layout=sky:%d ends=%d", PLIVE0 ? 4 : 3, H, KINDS, PNL,
                (unsigned long long)puniverse_hash(), round, PSKYH, ends);
        if (PLIVE0) fprintf(f, " live0=%u", PLIVE0);
        fputc('\n', f);
        uint64_t na = ((uint64_t)PN + 63) / 64, ns = ((uint64_t)PN + 31) / 32;
        ok = fwrite(PALIVEW, 8, na, f) == na && fwrite(PSTATW, 8, ns, f) == ns;
    } else {
        fprintf(f, "PRUNE_STATE%d H=%d K=%u N=%u hash=%016llx round=%d\n", ends ? 2 : 1, H, KINDS, PN,
                (unsigned long long)puniverse_hash(), round);
        ok = fwrite(PALIVE, 1, PN, f) == PN && fwrite(PSTAT, 1, PN, f) == PN;
    }
    /* the end boards of every decided survivor (so a resume stays incremental) */
    for (uint32_t i = 0; i < PN && ok && ends; i++) {
        uint32_t len = PDLEN[i];
        ok = fwrite(&len, 4, 1, f) == 1;
        if (ok && len != PD_UNKNOWN && len) {
            const uint32_t *src = PDTH[i] == 255 ? PDARR + PDOFF[i] : PTS[PDTH[i]].ar + PDOFF[i];
            ok = fwrite(src, 4, len, f) == len;
        }
    }
    ok &= fclose(f) == 0;
    return ok && rename(p, q) == 0;
}
static int pload(const char *dir, int *round) {
    char p[4200];
    snprintf(p, sizeof p, "%s/prune.state", dir);
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    int h, r, lay = -1, fe = 0;
    unsigned k, n;
    unsigned long long hs;
    char buf[256], *line = buf;
    int ver = 0, inh = -1;
    unsigned zon = 0;
    if (fgets(buf, sizeof buf, f)) {
        int v34 = 0;
        if (!strncmp(line, "PRUNE_INHOLES=", 14)) { /* a restricted run (PRUNE_INHOLES=K) */
            inh = atoi(line + 14);
            line = strchr(line, ' ');
            line = line ? line + 1 : buf + strlen(buf);
        }
        if (!strncmp(line, "PRUNE_ZONES=", 12)) { /* a restricted run (PRUNE_ZONES=MASK) */
            zon = (unsigned)strtoul(line + 12, NULL, 10);
            line = strchr(line, ' ');
            line = line ? line + 1 : buf + strlen(buf);
        }
        if (sscanf(line, "PRUNE_STATE%d H=%d K=%u N=%u hash=%llx round=%d layout=sky:%d ends=%d", &v34, &h, &k, &n, &hs, &r, &lay, &fe) ==
                8 &&
            (v34 == 3 || v34 == 4)) {
            ver = 3;
            const char *l0 = strstr(line, " live0=");
            PLIVE0 = v34 == 4 && l0 ? (uint32_t)strtoul(l0 + 7, NULL, 10) : 0;
        }
        else if (sscanf(line, "PRUNE_STATE2 H=%d K=%u N=%u hash=%llx round=%d", &h, &k, &n, &hs, &r) == 5) ver = 2, fe = 1;
        else if (sscanf(line, "PRUNE_STATE1 H=%d K=%u N=%u hash=%llx round=%d", &h, &k, &n, &hs, &r) == 5) ver = 1;
    }
    if (!ver || (ver == 3 && (!PSKY || lay != PSKYH || (fe != 0 && fe != 1)))) {
        fclose(f);
        fprintf(stderr, "%s: not a prune state of this layout (%s)\n", p, PSKY ? "compact" : "table");
        return -1;
    }
    if (ver && inh != PINH) {
        fclose(f);
        fprintf(stderr, "%s was written with PRUNE_INHOLES %d, this run has %d (-1: unset); refused\n", p, inh, PINH);
        return -1;
    }
    if (ver && zon != PZONES) {
        fclose(f);
        fprintf(stderr, "%s was written with PRUNE_ZONES %u, this run has %u (0: unset); refused\n", p, zon, PZONES);
        return -1;
    }
    if (h != H || k != KINDS || n != PNL || hs != puniverse_hash()) {
        fclose(f);
        fprintf(stderr, "%s holds H=%d K=%u N=%u, another prune (this one: H=%d K=%u N=%u)\n", p, h, k, n, H, KINDS, PNL);
        return -1;
    }
    int ok = 1;
    if (ver == 3) {
        uint64_t na = ((uint64_t)PN + 63) / 64, ns = ((uint64_t)PN + 31) / 32;
        ok = fread(PALIVEW, 8, na, f) == na && fread(PSTATW, 8, ns, f) == ns;
        for (uint64_t w = 0; w < na && ok; w++) ok = !(PALIVEW[w] & ~PLISTW[w]); /* live boards are listed */
    } else if (!PSKY) {
        ok = fread(PALIVE, 1, PN, f) == PN && fread(PSTAT, 1, PN, f) == PN;
        for (uint32_t i = 0; i < PN && ok; i++) ok = PALIVE[i] <= 1 && PSTAT[i] <= 3;
    } else { /* bytes per listed board, in index order, into the bit sets */
        uint8_t buf[1 << 16];
        for (int pass = 0; pass < 2 && ok; pass++) {
            uint64_t i = 0;
            for (uint32_t done = 0; done < PNL && ok;) {
                uint32_t m = PNL - done < sizeof buf ? PNL - done : (uint32_t)sizeof buf;
                ok = fread(buf, 1, m, f) == m;
                for (uint32_t j = 0; j < m && ok; j++, i++) {
                    while (!pbit(PLISTW, i)) i++;
                    ok = buf[j] <= (pass ? 3 : 1);
                    if (pass) pstat_set(i, buf[j]);
                    else palive_set(i, buf[j]);
                }
                done += m;
            }
        }
        fe = 0;
    }
    uint64_t cap = 1u << 20, o = 0;
    if (fe && PDLEN) { /* the lists are read only when this run keeps lists */
        free(PDARR);
        PDARR = malloc(cap * 4);
        for (uint32_t i = 0; i < PN && ok; i++) {
            uint32_t len;
            ok = fread(&len, 4, 1, f) == 1;
            PDTH[i] = 255, PDLEN[i] = PD_UNKNOWN;
            if (!ok || len == PD_UNKNOWN) continue;
            while (o + len > cap) PDARR = realloc(PDARR, (cap *= 2) * 4);
            ok = !PDARR ? 0 : fread(PDARR + o, 4, len, f) == len;
            for (uint32_t j = 0; j < len && ok; j++) ok = PDARR[o + j] < PN;
            PDOFF[i] = o, PDLEN[i] = len, o += len;
        }
    }
    PDN = o;
    fclose(f);
    if (!ok) {
        fprintf(stderr, "%s: a truncated or invalid prune state\n", p);
        return -1;
    }
    *round = r;
    return 1;
}

static void pstats_line(double secs, uint32_t n) {
    uint64_t st = 0, cl = 0, sg = 0, lv[8] = {0}, lp = 0, sh = 0, mh = 0;
    for (int i = 0; i < PTHREADS; i++) {
        st += PTS[i].states, cl += PTS[i].clears, sg += PTS[i].singles, lp += PTS[i].ltp, sh += PTS[i].shits,
            mh += PTS[i].mhits;
        for (int j = 0; j < 8; j++) lv[j] += PTS[i].lvl[j];
    }
    uint64_t pl = 0;
    for (int i = 0; i < PTHREADS; i++) pl += PTS[i].plays;
    uint64_t fw = 0, fl = 0;
    for (int i = 0; i < PTHREADS; i++) fw += PTS[i].kfw, fl += PTS[i].kfl;
    fprintf(stderr, "  plays=%llu child_memo_win=%llu child_memo_loss=%llu\n", (unsigned long long)pl,
            (unsigned long long)fw, (unsigned long long)fl);
    for (int j = 2; j < 8; j++) {
        uint64_t w = 0, g = 0, r = 0, z = 0;
        for (int i = 0; i < PTHREADS; i++) w += PTS[i].lwin[j], g += PTS[i].lgen[j], r += PTS[i].lrec[j], z += PTS[i].lzero[j];
        fprintf(stderr, "  kinds_left=%d states=%llu won=%llu kids_after_cut=%llu recursed=%llu zero_kind_loss=%llu\n", j,
                (unsigned long long)lv[j], (unsigned long long)w, (unsigned long long)g, (unsigned long long)r, (unsigned long long)z);
    }
    fprintf(stderr, "  roots=%u states=%llu singles=%llu memo_resets=%llu roots_per_sec_per_thread=%.1f\n", n,
            (unsigned long long)st, (unsigned long long)sg, (unsigned long long)cl, secs > 0 ? n / secs / PTHREADS : 0.0);
    fprintf(stderr, "  by_kinds_left 2..7: %llu %llu %llu %llu %llu %llu live_probes=%llu single_hits=%llu memo_hits=%llu\n",
            (unsigned long long)lv[2], (unsigned long long)lv[3], (unsigned long long)lv[4], (unsigned long long)lv[5],
            (unsigned long long)lv[6], (unsigned long long)lv[7], (unsigned long long)lp, (unsigned long long)sh,
            (unsigned long long)mh);
}

/* the n draws of a sample: the partial Fisher-Yates shuffle of the ranks 0 .. PNL - 1 (idx[i] <->
 * idx[i + r]) of the dense version, kept in a small map, then rank -> index */
static uint32_t *pdraw(long n, uint32_t seed) {
    uint64_t cap = 16;
    while (cap < 4 * (uint64_t)n) cap *= 2;
    uint32_t *key = malloc(cap * 4), *val = malloc(cap * 4), *out = malloc((size_t)(n ? n : 1) * 4);
    uint8_t *used = calloc(cap, 1);
    if (!key || !val || !out || !used) {
        fprintf(stderr, "prune: out of memory (sample)\n");
        exit(4);
    }
#define PDSLOT(K) ({ uint64_t h_ = ((uint64_t)(K) * 0x9E3779B97F4A7C15ull >> 20) & (cap - 1); \
                     while (used[h_] && key[h_] != (K)) h_ = (h_ + 1) & (cap - 1); h_; })
    uint32_t x = seed ? seed : 1;
    for (long i = 0; i < n; i++) {
        uint32_t r = (uint32_t)(((uint64_t)xs_next(&x) << 32 | xs_next(&x)) % (PNL - i));
        uint32_t pi = (uint32_t)i, pj = (uint32_t)i + r;
        uint64_t si = PDSLOT(pi), sj = PDSLOT(pj);
        uint32_t a = used[si] ? val[si] : pi, b = used[sj] ? val[sj] : pj;
        used[si] = 1, key[si] = pi, val[si] = b;
        sj = PDSLOT(pj); /* the insert above may have taken its slot */
        used[sj] = 1, key[sj] = pj, val[sj] = a;
        out[i] = b;
    }
#undef PDSLOT
    free(key), free(val), free(used);
    if (PSKY) { /* rank -> index: count listed boards per word, then search */
        uint64_t na = ((uint64_t)PN + 63) / 64;
        uint32_t *pre = malloc((na + 1) * 4);
        pre[0] = 0;
        for (uint64_t w = 0; w < na; w++) pre[w + 1] = pre[w] + (uint32_t)__builtin_popcountll(PLISTW[w]);
        for (long i = 0; i < n; i++) {
            uint64_t lo = 0, hi = na; /* the last word w with pre[w] <= rank */
            while (hi - lo > 1) {
                uint64_t mid = (lo + hi) / 2;
                if (pre[mid] <= out[i]) lo = mid;
                else hi = mid;
            }
            uint64_t m = PLISTW[lo];
            for (uint32_t s = out[i] - pre[lo]; s; s--) m &= m - 1;
            out[i] = (uint32_t)(lo * 64 + (uint64_t)__builtin_ctzll(m));
        }
        free(pre);
    }
    return out;
}

/* 2-bit fields 01 where a bit of the low 32 bits of x is set */
static inline uint64_t pspread(uint64_t x) {
    x &= 0xFFFFFFFFull;
    x = (x | x << 16) & 0x0000FFFF0000FFFFull;
    x = (x | x << 8) & 0x00FF00FF00FF00FFull;
    x = (x | x << 4) & 0x0F0F0F0F0F0F0F0Full;
    x = (x | x << 2) & 0x3333333333333333ull;
    x = (x | x << 1) & 0x5555555555555555ull;
    return x;
}
/* PSTAT = 1 on live boards, 0 elsewhere (keep = 1: keep the status of live boards) */
static void pstat_from_alive(int keep) {
    if (PSKY) {
        for (uint64_t w = 0; w < ((uint64_t)PN + 31) / 32; w++) {
            uint64_t s = pspread(PALIVEW[w >> 1] >> (32 * (w & 1)));
            PSTATW[w] = keep ? PSTATW[w] & (s | s << 1) : s;
        }
        return;
    }
    for (uint32_t i = 0; i < PN; i++) PSTAT[i] = !PALIVE[i] ? 0 : keep ? PSTAT[i] : 1;
}
static uint64_t pcount_alive(void) {
    uint64_t n = 0;
    if (PSKY)
        for (uint64_t w = 0; w < ((uint64_t)PN + 63) / 64; w++) n += (uint64_t)__builtin_popcountll(PALIVEW[w]);
    else
        for (uint32_t i = 0; i < PN; i++) n += PALIVE[i];
    return n;
}
/* the next live index at or after i (PN if none) */
static inline uint64_t pnext_alive(uint64_t i) {
    if (!PSKY) {
        while (i < PN && !PALIVE[i]) i++;
        return i;
    }
    if (i >= PN) return PN;
    uint64_t w = i >> 6, m = PALIVEW[w] & (~0ull << (i & 63));
    while (!m) {
        if (++w >= ((uint64_t)PN + 63) / 64) return PN;
        m = PALIVEW[w];
    }
    return w * 64 + (uint64_t)__builtin_ctzll(m);
}
#define PFOR_ALIVE(i) for (uint64_t i = pnext_alive(0); i < PN; i = pnext_alive(i + 1))
static void pdrop_ends(void) {
    free(PDARR), free(PDOFF), free(PDLEN), free(PDTH);
    PDARR = NULL, PDOFF = NULL, PDLEN = NULL, PDTH = NULL, PDN = 0;
    for (int i = 0; i < PTHREADS; i++) free(PTS[i].ar), PTS[i].ar = NULL, PTS[i].an = PTS[i].acap = 0;
    PKEEP = 0, PENDS = 0;
    printf("PRUNE_ENDS off (the end lists passed a fifth of -M; every live board is decided again each round)\n");
}
static void pwrite_live(FILE *f) {
    setvbuf(f, NULL, _IOFBF, 1 << 20);
    PFOR_ALIVE(i) {
        Board b;
        pboard(i, &b);
        xprint_board(f, &b), fputc('\n', f);
    }
}

static const uint32_t *FPOP;
static int fpop_cmp(const void *x, const void *y);
/* PRUNE_SHRINK=F (experimental, compact layout, -y 0, end lists on): after a fixed point with the
 * empty board in, keep only the boards reachable from it through the saved end lists (they are
 * closed under those strategies), rank them by in-degree (how many of them end on the board) and
 * take the bottom fraction F (never the empty board) out of the live set; the rounds then go on
 * to the next fixed point, the boards that lost an end board searching again, preferring end
 * boards of high in-degree at the last piece. A fixed point with the empty board in is kept
 * (DIR/shrink_best.txt, SHRINK_OK); one without it is undone (the live set and lists of the last
 * kept fixed point come back) and F is halved (SHRINK_UNDO). Stops when F times the family is
 * below one board. Every fixed point here is exact for its live set; the choice of what to take
 * out is a heuristic. The snapshot lives in memory only: after a -s cut the resumed run keeps
 * shrinking but cannot undo the step that was running; DIR/shrink_best.txt stays the last kept
 * family. Measured on the 221,514-board six-kind family (mask 126, F = 0.3, 2026-12-13): the
 * first fixed point keeps 215,278 reachable boards; taking out 64,583 gave a fixed point whose
 * reachable part is 136,697 boards with the empty board in (16 rounds); the second step
 * (41,009 out) was still losing about 7% a round when stopped. */
static double SHR_F = 0.0;
static uint64_t *SHR_LIVE;
static uint32_t *SHR_ARR, *SHR_LEN, *SHR_ORD, SHR_N, SHR_BEST = UINT32_MAX;
static uint64_t *SHR_OFF, SHR_ARRN;
static int SHR_FAILS;
static int pshrink_next(const char *dir, int64_t root) {
    if (SHR_F <= 0.0 || !PSKY || !PDLEN || root < 0) return 0;
    uint64_t na = ((uint64_t)PN + 63) / 64;
    if (!palive((uint64_t)root)) {
        if (!SHR_LIVE) return 0;
        memcpy(PALIVEW, SHR_LIVE, na * 8);
        free(PDARR);
        PDARR = malloc((SHR_ARRN ? SHR_ARRN : 1) * 4), PDN = SHR_ARRN;
        memcpy(PDARR, SHR_ARR, SHR_ARRN * 4);
        for (uint32_t i = 0; i < PN; i++) PDLEN[i] = SHR_LEN[i], PDOFF[i] = SHR_OFF[i], PDTH[i] = 255;
        SHR_F /= 2, SHR_FAILS++;
        printf("SHRINK_UNDO back_to=%u next_fraction=%.4f\n", SHR_N, SHR_F);
        if (SHR_F * SHR_N < 1.0) return 0;
    } else {
        /* the reachable part of the fixed point and its in-degrees */
        uint32_t *deg = calloc(PN, 4), *qq = malloc((size_t)PN * 4);
        uint64_t *rw = calloc(na, 8);
        uint32_t qh = 0, qt = 0;
        rw[root >> 6] |= 1ull << (root & 63), qq[qt++] = (uint32_t)root;
        while (qh < qt) {
            uint32_t i = qq[qh++];
            if (PDLEN[i] == PD_UNKNOWN) {
                fprintf(stderr, "prune: shrink: a live board has no end list\n");
                exit(4);
            }
            for (uint32_t j = 0; j < PDLEN[i]; j++) {
                uint32_t y = PDARR[PDOFF[i] + j];
                deg[y]++;
                if (!pbit(rw, y)) rw[y >> 6] |= 1ull << (y & 63), qq[qt++] = y;
            }
        }
        memcpy(PALIVEW, rw, na * 8);
        SHR_N = qt;
        char fp[4200];
        snprintf(fp, sizeof fp, "%s/shrink_best.txt", dir);
        FILE *f = fopen(fp, "w");
        if (!f) return 0;
        pwrite_live(f);
        if (fclose(f) != 0) return 0;
        if (qt < SHR_BEST) SHR_BEST = qt;
        printf("SHRINK_OK family=%u (reachable from the empty board under the kept strategies, closed) file=%s secs=%.1f\n", qt,
               fp, now_s() - T0);
        /* snapshot */
        if (!SHR_LIVE) SHR_LIVE = malloc(na * 8), SHR_LEN = malloc((size_t)PN * 4), SHR_OFF = malloc((size_t)PN * 8);
        memcpy(SHR_LIVE, PALIVEW, na * 8);
        free(SHR_ARR);
        SHR_ARR = malloc((PDN ? PDN : 1) * 4), SHR_ARRN = PDN;
        memcpy(SHR_ARR, PDARR, PDN * 4);
        for (uint32_t i = 0; i < PN; i++) SHR_LEN[i] = PDLEN[i], SHR_OFF[i] = PDOFF[i];
        /* rank by in-degree, ascending (the empty board last) */
        deg[root] = UINT32_MAX;
        free(SHR_ORD);
        SHR_ORD = qq;
        FPOP = deg;
        if (!FRANK) FRANK = malloc((size_t)PN * 4);
        for (uint32_t j = 0; j < qt; j++) FRANK[qq[j]] = qq[j];
        qsort(qq, qt, 4, fpop_cmp); /* descending in-degree */
        for (uint32_t j = 0; j < qt; j++) FRANK[qq[j]] = j;
        free(deg), free(rw);
        SHR_FAILS = 0;
    }
    uint32_t k = (uint32_t)(SHR_F * SHR_N);
    if (k < 1) return 0;
    for (uint32_t j = 0; j < k && j + 1 < SHR_N; j++) palive_set(SHR_ORD[SHR_N - 1 - j], 0);
    printf("SHRINK_TRY remove=%u of %u fraction=%.4f\n", k, SHR_N, SHR_F);
    return 1;
}

/* PRUNE_INHOLES_CHECK=1 (a sample, -n): after the sample every drawn board is decided again by
 * `pbf_win`, plain recursion over `play` (every placement, the restriction by `pbf_holes`, the
 * end board looked up in the target set), no cut, no memo, no hints, no incremental placement,
 * and the decision must equal the sample's. Prints PRUNE_INHOLES_CHECK; exit 1 on a disagreement.
 * It works with PRUNE_INHOLES unset too (then it checks the unrestricted search). */
static int pbf_holes(const Board *b) { /* cell by cell, independent of `pholes` */
    int n = 0;
    for (int k = 0; k < 10; k++)
        for (int r = 31, above = 0; r >= 0; r--) {
            if (b->c[k] >> r & 1) above = 1;
            else n += above;
        }
    return n;
}
/* PRUNE_ZONES from the shape words, column by column, independent of `pzone_ok` */
static int pbf_zone_ok(int p, int rot, int col) {
    int lo = 99, hi = -1;
    for (int k = 0; k < 4; k++)
        if (SHAPES[p][rot].w[k] & 0xF0000000u) {
            if (col + k < lo) lo = col + k;
            if (col + k > hi) hi = col + k;
        }
    for (int c = lo; c < hi; c++)
        if (PZONES >> c & 1) return 0;
    return 1;
}
static int pbf_win(const Board *b, uint32_t S, uint64_t *nodes) {
    ++*nodes;
    if (!S) {
        int64_t x = plookup(b);
        return x >= 0 && palive((uint64_t)x);
    }
    for (int p = 0; p < 7; p++) {
        if (!(S >> p & 1)) continue;
        int any = 0;
        for (int rot = 0; rot < NROT[p] && !any; rot++)
            for (int col = 0; col < 10 && !any; col++) {
                Board nb;
                int lines;
                if (play(b, p, rot, col, &nb, &lines) != OUT_PLAYED || !xwithin(&nb)) continue;
                if (PINH >= 0 && pbf_holes(&nb) > PINH) continue;
                if (!pbf_zone_ok(p, rot, col)) continue;
                any = pbf_win(&nb, S & ~(1u << p), nodes);
            }
        if (!any) return 0;
    }
    return 1;
}
typedef struct {
    const uint32_t *idx;
    long n;
    _Atomic long *ctr;
    _Atomic uint64_t *nodes, *agree, *disagree, *won, *done;
    _Atomic long *first_bad;
} PBFArg;
static void *pbf_worker(void *arg) {
    PBFArg *a = arg;
    for (;;) {
        long i = atomic_fetch_add(a->ctr, 1);
        if (i >= a->n || now_s() - T0 > WALL) break;
        Board b;
        pboard(a->idx[i], &b);
        uint64_t nodes = 0;
        int r = pbf_win(&b, KINDS, &nodes), f = pstat(a->idx[i]) == 2;
        atomic_fetch_add(a->nodes, nodes), atomic_fetch_add(a->done, 1);
        if (r) atomic_fetch_add(a->won, 1);
        if (r == f) atomic_fetch_add(a->agree, 1);
        else {
            atomic_fetch_add(a->disagree, 1);
            long e = -1;
            atomic_compare_exchange_strong(a->first_bad, &e, i);
        }
    }
    return NULL;
}
static int pbf_check(const uint32_t *idx, long n) {
    _Atomic long ctr = 0, first_bad = -1;
    _Atomic uint64_t nodes = 0, agree = 0, disagree = 0, won = 0, done = 0;
    PBFArg a = {idx, n, &ctr, &nodes, &agree, &disagree, &won, &done, &first_bad};
    pthread_t th[64];
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, (size_t)16 << 20);
    double t0 = now_s();
    for (int i = 0; i < PTHREADS; i++)
        if (pthread_create(&th[i], &at, pbf_worker, &a) != 0) return fprintf(stderr, "prune: cannot start a thread\n"), 2;
    for (int i = 0; i < PTHREADS; i++) pthread_join(th[i], NULL);
    printf("PRUNE_INHOLES_CHECK inholes=%d zones=%u roots=%llu of %ld agree=%llu disagree=%llu won=%llu nodes=%llu secs=%.1f %s\n", PINH, PZONES,
           (unsigned long long)done, n, (unsigned long long)agree, (unsigned long long)disagree, (unsigned long long)won,
           (unsigned long long)nodes, now_s() - t0, disagree ? "CHECK_FAIL" : done < (uint64_t)n ? "CHECK_CUT" : "CHECK_OK");
    if (first_bad >= 0) {
        Board b;
        pboard(idx[first_bad], &b);
        printf("PRUNE_INHOLES_CHECK first disagreement: ");
        xprint_board(stdout, &b);
        printf(" fast=%d\n", pstat(idx[first_bad]) == 2);
    }
    return disagree ? 1 : done < (uint64_t)n ? 3 : 0;
}

static int prune_mode(const char *dir, const char *uspec, int ymirror, long sample, uint32_t seed) {
    double tl = now_s();
    if (!pload_universe(uspec)) return 2;
    if (PSKY) {
        uint64_t na = ((uint64_t)PN + 63) / 64;
        PALIVEW = malloc(na * 8), PSTATW = calloc(((uint64_t)PN + 31) / 32, 8);
        if (!PALIVEW || !PSTATW) return fprintf(stderr, "prune: out of memory\n"), 4;
        memcpy(PALIVEW, PLISTW, na * 8);
    } else {
        PALIVE = malloc(PN ? PN : 1), PSTAT = malloc(PN ? PN : 1);
        memset(PALIVE, 1, PN);
    }
    int empty_in = 0;
    {
        Board e = {{0}};
        empty_in = plookup(&e) >= 0;
    }
    int above = 0;
    if (!PSKY || PSKYH > H)
        for (uint64_t i = 0; i < PN; i++)
            if (plisted(i)) {
                Board b;
                pboard(i, &b);
                above += !xwithin(&b);
            }
    printf("PRUNE H=%d K=%u universe=%u (%s) above_H=%d empty_in_U=%d threads=%d load_secs=%.1f\n", H, KINDS, PNL, uspec,
           above, empty_in, PTHREADS, now_s() - tl);
    if (PSKY) printf("PRUNE_LAYOUT compact heights<=%d indices=%u (hole-free; 4 bits per index)\n", PSKYH, PN);
    if (PINH >= 0)
        printf("PRUNE_INHOLES K=%d (a restricted game: every board after a placement has at most K holes; 0 = the flush game)\n",
               PINH);
    if (PZONES)
        printf("PRUNE_ZONES mask=%u (a restricted game: no placement straddles a wall; mirror %s)\n", PZONES,
               pzones_mirror(PZONES) == PZONES ? "symmetric" : "asymmetric, the mirror reduction is off");
    pthreads_init(1);
    PMIR = NULL, PMIRROR = 0;
    int ksym = pmirror_mask(KINDS) == KINDS;
    if (ymirror && ksym && pzones_mirror(PZONES) == PZONES) {
        int usym = 1;
        if (PSKY) {
            for (uint64_t w = 0; w < ((uint64_t)PN + 63) / 64 && usym; w++)
                for (uint64_t m = PLISTW[w]; m && usym; m &= m - 1)
                    usym = plisted(pmir((uint32_t)(w * 64 + (uint64_t)__builtin_ctzll(m))));
        } else {
            PMIR = malloc((size_t)PN * 4);
            for (uint32_t i = 0; i < PN && usym; i++) {
                Board m = pmirror(&PB[i]);
                int64_t j = plookup(&m);
                if (j < 0) usym = 0;
                else PMIR[i] = (uint32_t)j;
            }
        }
        int eq = usym && pmirror_check(20000);
        printf("MIRROR_CHECK kinds_closed=1 universe_closed=%d engine_commutes=%s\n", usym, usym ? (eq ? "yes" : "NO") : "-");
        if (usym && eq) PMIRROR = 1;
        else free(PMIR), PMIR = NULL;
    }
    printf("PRUNE_MIRROR %s\n", PMIRROR ? "on (decides boards not larger than their mirror image)" : "off");
    if (sample > 0) {
        if ((uint64_t)sample > PNL) sample = PNL;
        uint32_t *idx = pdraw(sample, seed);
        /* PRUNE_ROOTS=FILE: decide exactly the listed boards (each must be in the universe) instead
         * of a random draw; -n must still be positive. */
        const char *rf = getenv("PRUNE_ROOTS");
        if (rf) {
            FILE *f = fopen(rf, "r");
            if (!f) return fprintf(stderr, "cannot read %s\n", rf), 2;
            char line[512];
            long m = 0, cap = sample;
            while (fgets(line, sizeof line, f) && (uint64_t)m < PNL) {
                Board b;
                if (!xparse_board(line, &b)) continue;
                int64_t j = plookup(&b);
                if (j < 0) return fprintf(stderr, "PRUNE_ROOTS board not in universe: %s", line), 2;
                if (m == cap) idx = realloc(idx, (size_t)(cap *= 2) * 4);
                idx[m++] = (uint32_t)j;
            }
            fclose(f);
            sample = m;
            /* PRUNE_ROOTS_OUT=1: the listed boards are roots only, not end boards (targets = U minus them) */
            const char *ro = getenv("PRUNE_ROOTS_OUT");
            if (ro && atoi(ro)) {
                for (long i = 0; i < m; i++) palive_set(idx[i], 0);
                printf("PRUNE_ROOTS_OUT targets=%u\n", PNL - (uint32_t)m);
            }
        }
        if (PSKY) memset(PSTATW, 0x55, (((uint64_t)PN + 31) / 32) * 8);
        else memset(PSTAT, 1, PN);
        if (dir && VERBOSE >= 2) PREF = calloc((size_t)sample + 1, 1);
        pbounds();
        plive_build();
        /* with -o DIR keep each survivor's end boards (of the ONE strategy found) for ends.txt;
         * per position in the draw */
        PKEEP = dir != NULL, PENDS = 1, PEBUDGET = INT64_MAX;
        if (PKEEP) {
            PDOFF = calloc((size_t)sample + 1, 8), PDLEN = malloc(((size_t)sample + 1) * 4), PDTH = malloc((size_t)sample + 1);
            for (long i = 0; i < sample; i++) PDLEN[i] = PD_UNKNOWN, PDTH[i] = 255;
        }
        const char *sf = getenv("PRUNE_STREAM");
        if (sf) { /* the strategy of every decided root, for search-c/verify_family.c */
            if (KINDS != 127) return fprintf(stderr, "PRUNE_STREAM needs -k 127\n"), 2;
            if (!(PSTREAM = fopen(sf, "wb"))) return fprintf(stderr, "cannot write %s\n", sf), 2;
            setvbuf(PSTREAM, NULL, _IOFBF, 1 << 22);
            PSC = calloc((size_t)PTHREADS, sizeof *PSC);
            ps_init_ranks();
        }
        double t0 = now_s();
        prun_todo(idx, (uint64_t)sample);
        double secs = now_s() - t0;
        if (PSTREAM) {
            if (!PSTOPF) {
                uint8_t z[9] = {'Z'};
                for (int j = 0; j < 8; j++) z[1 + j] = (uint8_t)(PSTREAM_RECS >> (8 * j));
                fwrite(z, 1, 9, PSTREAM);
            }
            if (fclose(PSTREAM) != 0) return fprintf(stderr, "PRUNE_STREAM write failed\n"), 2;
            PSTREAM = NULL;
            printf("PRUNE_STREAM records=%llu file=%s%s\n", (unsigned long long)PSTREAM_RECS, sf, PSTOPF ? " (cut: no end record)" : "");
        }
        if (VERBOSE) pstats_line(secs, (uint32_t)sample);
        uint32_t won = 0, lost = 0;
        for (long i = 0; i < sample; i++) won += pstat(idx[i]) == 2, lost += pstat(idx[i]) == 3;
        uint64_t st = 0;
        for (int i = 0; i < PTHREADS; i++) st += PTS[i].states;
        printf("%s n=%ld decided=%u won=%u lost=%u survival=%.4f secs=%.2f roots_per_sec_per_thread=%.2f states=%llu "
               "H=%d K=%u seed=%u (a sample proves nothing)\n",
               PSTOPF ? "PRUNE_CUT sample" : "PRUNE_SAMPLE", sample, won + lost, won, lost,
               won + lost ? (double)won / (won + lost) : 0.0, secs, secs > 0 ? (won + lost) / secs / PTHREADS : 0.0,
               (unsigned long long)st, H, KINDS, seed);
        {
            const char *ck = getenv("PRUNE_INHOLES_CHECK");
            if (ck && atoi(ck) && !PSTOPF) {
                int rc = pbf_check(idx, sample);
                if (rc) return rc;
            }
        }
        if (dir && !PSTOPF) {
            char cmd[4300], fp[4200];
            snprintf(cmd, sizeof cmd, "mkdir -p '%s'", dir);
            snprintf(fp, sizeof fp, "%s/sample.txt", dir);
            FILE *f = system(cmd) == 0 ? fopen(fp, "w") : NULL;
            if (!f) return 2;
            uint32_t kc[7] = {0}, none = 0;
            for (long i = 0; i < sample; i++) {
                uint32_t j = idx[i];
                int s = pstat(j);
                Board b;
                pboard(j, &b);
                xprint_board(f, &b);
                fprintf(f, " %d %u\n", s == 2, s == 3 && PREF ? PREF[i] : 0u);
                if (s == 3 && PREF) {
                    none += PREF[i] == 0;
                    for (int p = 0; p < 7; p++) kc[p] += PREF[i] >> p & 1;
                }
            }
            if (fclose(f) != 0) return 2;
            /* DIR/ends.txt: per won board "R board n", then its n end boards "E board" (one strategy) */
            snprintf(fp, sizeof fp, "%s/ends.txt", dir);
            f = fopen(fp, "w");
            if (!f) return 2;
            for (long i = 0; i < sample; i++) {
                uint32_t j = idx[i];
                if (pstat(j) != 2 || PDLEN[i] == PD_UNKNOWN) continue;
                const uint32_t *src = PTS[PDTH[i]].ar + PDOFF[i];
                Board b;
                pboard(j, &b);
                fputs("R ", f), xprint_board(f, &b), fprintf(f, " %u\n", PDLEN[i]);
                for (uint32_t e = 0; e < PDLEN[i]; e++) pboard(src[e], &b), fputs("E ", f), xprint_board(f, &b), fputc('\n', f);
            }
            if (fclose(f) != 0) return 2;
            if (PREF) printf("PRUNE_REFUTE lost=%u O=%u I=%u S=%u Z=%u T=%u L=%u J=%u no_single_first_kind=%u file=%s\n", lost,
                   kc[0], kc[1], kc[2], kc[3], kc[4], kc[5], kc[6], none, fp);
        }
        return PSTOPF ? 3 : 0;
    }
    if (!dir) return 2;
    char cmd[4300];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", dir);
    if (system(cmd) != 0) return 2;
    /* end lists: 13 bytes per index for the offsets, then 4 per end board; -e auto keeps them
     * while all of it fits in a fifth of -M */
    PEBUDGET = (int64_t)(MEMCAP / 5) - 13 * (int64_t)PN;
    if (PENDS < 0 && PEBUDGET < 16 * (int64_t)PN) PENDS = 0;
    {
        const char *gs = getenv("PRUNE_CHAOTIC");
        PCHAOS = gs && atoi(gs);
        if (PCHAOS && (!PSKY || getenv("PRUNE_SHRINK"))) {
            fprintf(stderr, "PRUNE_CHAOTIC needs the compact layout and no PRUNE_SHRINK\n");
            return 2;
        }
        if (PCHAOS) printf("PRUNE_CHAOTIC on (a losing board leaves the live set at once; rounds differ from L_i)\n");
    }
    PKEEP = PENDS != 0;
    if (PKEEP) {
        PDOFF = calloc(PN ? PN : 1, 8), PDLEN = malloc((size_t)(PN ? PN : 1) * 4), PDTH = malloc(PN ? PN : 1);
        if (!PDOFF || !PDLEN || !PDTH) return fprintf(stderr, "prune: out of memory (end lists)\n"), 4;
        for (uint32_t i = 0; i < PN; i++) PDLEN[i] = PD_UNKNOWN, PDTH[i] = 255;
    }
    printf("PRUNE_ENDS %s\n", PENDS > 0 ? "on (-e 1)" : PENDS < 0 ? "on while they fit in a fifth of -M (-e auto)"
                                                               : "off (every live board is decided again each round)");
    PDARR = NULL, PDN = 0;
    {
        const char *sh = getenv("PRUNE_SHRINK");
        SHR_F = sh ? atof(sh) : 0.0;
        if (SHR_F > 0.0 && (!PSKY || PMIRROR || !PKEEP)) {
            fprintf(stderr, "PRUNE_SHRINK needs the compact layout, -y 0 and end lists\n");
            return 2;
        }
    }
    int round = 1, rs = pload(dir, &round);
    if (rs < 0) return 2;
    int resumed = rs == 1;
    if (resumed) printf("PRUNE_RESUME round=%d\n", round);
    int done_rounds = round - 1;
    for (;; round++) {
        double tr = now_s();
        uint32_t live0 = (uint32_t)pcount_alive(), kept = 0, nt = 0;
        /* a round resumed after a chaotic cut: the losers found before the cut already left the
         * live set, so the round's removals are counted from its saved starting count */
        int saved0 = resumed && PLIVE0 >= live0 && PLIVE0 > 0;
        if (saved0) live0 = PLIVE0;
        PLIVE0 = 0;
        pstat_from_alive(resumed);
        /* a survivor of the last round whose end boards all stay live keeps its strategy */
        if (PDLEN)
            PFOR_ALIVE(i) {
                if (pstat(i) != 1 || PDLEN[i] == PD_UNKNOWN) continue;
                int ok = 1;
                for (uint32_t j = 0; j < PDLEN[i] && ok; j++) ok = palive(PDARR[PDOFF[i] + j]);
                if (ok) pstat_set(i, 2), PDTH[i] = 255;
                else PDLEN[i] = PD_UNKNOWN;
            }
        resumed = 0;
        PFOR_ALIVE(i) {
            int s = pstat(i);
            if (s == 2) kept++;
            if (s == 1 && (!PMIRROR || pmir((uint32_t)i) >= i)) nt++;
        }
        if (live0 == 0) {
            Board e0 = {{0}};
            if (pshrink_next(dir, plookup(&e0))) continue;
            break;
        }
        if (PLAST > 0 && round > PLAST) {
            printf("PRUNE_STOP after_round=%d live=%u H=%d K=%u (L_%d is not a fixed point; rerun with a larger -l to "
                   "continue)\n", round - 1, live0, H, KINDS, round - 1);
            return 0;
        }
        pbounds();
        plive_build();
        pthreads_newround();
        atomic_store(&PEUSED, PDN);
        double td = now_s();
        prun_todo(NULL, PN);
        if (VERBOSE) pstats_line(now_s() - td, nt);
        if (atomic_load(&PEDROP)) pdrop_ends();
        if (PSTOPF) {
            uint32_t left = 0;
            PFOR_ALIVE(i) left += pstat(i) == 1 && (!PMIRROR || pmir((uint32_t)i) >= i);
            /* chaotic: the decisions of this round are kept (a win may have used a board removed
             * since, as within a round: it only keeps the board one more round) and the round's
             * starting live count is saved with them, so the resumed round counts as removed every
             * board that left the live set before the cut and stops only when the whole round,
             * across cuts, removed nothing (then it ran on one constant set) */
            if (PCHAOS || saved0) PLIVE0 = live0;
            int ok = psave(dir, round);
            PLIVE0 = 0;
            printf("PRUNE_CUT round=%d live_before=%u undecided=%u of %u saved=%d secs=%.1f H=%d K=%u (a cut proves "
                   "nothing; rerun to continue)\n",
                   round, live0, left, nt, ok, now_s() - T0, H, KINDS);
            return 3;
        }
        if (PMIRROR)
            PFOR_ALIVE(i) {
                uint32_t j = pmir((uint32_t)i);
                if (j < i) pstat_set(i, pstat(j));
            }
        if (PDLEN) { /* the new end-board lists: kept ones from PDARR, new ones from the worker arenas */
            uint64_t tot = 0;
            for (uint32_t i = 0; i < PN; i++)
                if (PDLEN[i] != PD_UNKNOWN && pstat(i) == 2) tot += PDLEN[i];
            uint32_t *na = malloc((tot ? tot : 1) * 4);
            uint64_t o = 0;
            for (uint32_t i = 0; i < PN; i++) {
                if (PDLEN[i] == PD_UNKNOWN || pstat(i) != 2) {
                    PDLEN[i] = PD_UNKNOWN;
                    continue;
                }
                const uint32_t *src = PDTH[i] == 255 ? PDARR + PDOFF[i] : PTS[PDTH[i]].ar + PDOFF[i];
                memcpy(na + o, src, (size_t)PDLEN[i] * 4);
                PDOFF[i] = o, PDTH[i] = 255, o += PDLEN[i];
            }
            free(PDARR);
            PDARR = na, PDN = o;
        }
        uint32_t live = 0, removed = 0;
        PFOR_ALIVE(i) {
            int s = pstat(i);
            removed += s == 3;
            if (s != 2) palive_set(i, 0);
            else live++;
        }
        if (PCHAOS || saved0) removed = live0 - live; /* the losers left the live set during the round */
        done_rounds = round;
        printf("ROUND %d live=%u removed=%u decided=%u kept=%u ends=%llu secs=%.1f\n", round, live, removed, nt, kept,
               (unsigned long long)PDN, now_s() - tr);
        pstat_from_alive(0);
        if (!psave(dir, round + 1)) fprintf(stderr, "prune: cannot write %s/prune.state\n", dir);
        if (PLAST >= 0) {
            char rp[4200];
            snprintf(rp, sizeof rp, "%s/round_%d.txt", dir, round);
            FILE *rf = fopen(rp, "w");
            if (!rf) return 2;
            pwrite_live(rf);
            if (fclose(rf) != 0) return 2;
        }
        if (removed == 0) {
            Board e0 = {{0}};
            if (pshrink_next(dir, plookup(&e0))) continue;
            break;
        }
    }
    uint32_t live = (uint32_t)pcount_alive();
    char fp[4200];
    snprintf(fp, sizeof fp, "%s/family.txt", dir);
    FILE *f = fopen(fp, "w");
    if (!f) return 2;
    pwrite_live(f);
    if (fclose(f) != 0) return 2;
    Board e = {{0}};
    int64_t ei = plookup(&e);
    printf("PRUNE_FIXED_POINT live=%u root=%s H=%d K=%u rounds=%d secs=%.1f family=%s", live,
           ei >= 0 && palive((uint64_t)ei) ? "in" : "out", H, KINDS, done_rounds, now_s() - T0, fp);
    if (PINH >= 0) printf(" inholes=%d", PINH);
    if (PZONES) printf(" zones=%u", PZONES);
    printf("\n");
    return 0;
}

/* ------------------------------------------------------------------ funnel: a small closed family inside a closed one
 *
 *   symbolic funnel -H H -k MASK -o DIR [-t THREADS] [-s SECONDS] [-M GIB] [-i ITERS] [-n CHUNK] [-v] UNIVERSE.txt
 *
 * UNIVERSE is a list of hole-free boards (compact layout) that should be closed (a prune fixed
 * point) and holds the empty board. A ranking orders the universe: FUNNEL_POP=FILE (lines of a
 * board, optionally followed by a count; listed boards first, in file order), the rest by fewer
 * cells, then lower height. Each iteration grows a family F from the empty board, CHUNK queued
 * boards at a time (default 64, first in first out); each queued board is decided and given a
 * strategy by the tiered walk (`fwalk`, above): tier 0 is F, tier j the first k_j ranked boards
 * with F for each k_j of FUNNEL_TIERS below the universe size (comma-separated, increasing;
 * default 64,512,4096,32768), the last tier the whole universe of the iteration; FUNNEL_SKIPF=1
 * searches no F-only tier (F is then only preferred at the last piece). The end boards of each
 * strategy join F. When the queue is empty every board of F has won a bag against a target
 * inside the final F, so F is closed. A board that loses every tier stops the run with
 * FUNNEL_DEAD (the universe is not closed). The next iteration's universe is F (closed), ranked
 * by popularity (the number of family boards whose strategy ends on it; the empty board first).
 * Stops after ITERS iterations (default 8) or when the family size repeats. Writes
 * DIR/family_<i>.txt and DIR/pop_<i>.txt (by popularity, with counts) per iteration and
 * DIR/family.txt (the smallest); a -s cut writes DIR/funnel.state (the same command resumes the
 * iteration from its last finished chunk) and DIR/pop_cut.txt, and prints FUNNEL_CUT, which
 * proves nothing. The decisions are those of prune; tiers and ranking only choose strategies.
 * Measured on the 221,514-board six-kind family (mask 126), 2026-12-13: the families grown from
 * the empty board reach most of the universe (212,356 boards and still growing with a plain
 * search; the root alone has 160 end boards under the tiered walk), so this mode did not find a
 * small family; `PRUNE_SHRINK` (see prune) did better. Every family must still be
 * confirmed by `prune` (one round, every board kept). */
static int fpop_cmp(const void *x, const void *y) {
    uint32_t a = *(const uint32_t *)x, b = *(const uint32_t *)y;
    if (FPOP[a] != FPOP[b]) return FPOP[a] > FPOP[b] ? -1 : 1;
    return FRANK[a] < FRANK[b] ? -1 : FRANK[a] > FRANK[b];
}
static void fwrite_list(const char *path, const uint32_t *ix, uint32_t n, const uint32_t *cnt) {
    FILE *f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "funnel: cannot write %s\n", path);
        exit(2);
    }
    for (uint32_t j = 0; j < n; j++) {
        Board b;
        pboard(ix[j], &b);
        xprint_board(f, &b);
        if (cnt) fprintf(f, " %u", cnt[ix[j]]);
        fputc('\n', f);
    }
    if (fclose(f) != 0) exit(2);
}
/* The funnel walk. Tier j has the target bit set FTGT[j] (0: F; 1 .. FNT - 2: F and a prefix of
 * the ranking; FNT - 1: F and the universe; nested) and per thread its own search table. The
 * level of a position is the least j whose exact search wins it. The walk decides a root and
 * builds its strategy at once: at every position (b, S) with two or more kinds left, for every
 * kind it takes the placement whose child has the least level (ties: fewer cells, lower height,
 * as prune), so every part of the bag that can end in F does; at the last kind the end board of
 * least (level, rank). A root wins iff every kind of every reached position has a child of some
 * level, which is the exact search against the largest target; the levels only choose. */
typedef struct { Board b; uint32_t gen; uint32_t S; } FVis;
typedef struct {
    PT *tt[34];
    FVis *vis;
    uint64_t vcap, vn;
    uint32_t vgen;
    int bad;
    const uint32_t *todo;
    uint64_t ntodo;
    _Atomic uint64_t *ctr;
} FT;
static int FNT, FJ0; /* tiers; the first tier searched (1 with FUNNEL_SKIPF=1: F is only preferred at the last piece) */
static uint64_t *FTGT[34];
static uint8_t *FLEVEL; /* per index: the least tier whose target holds the board, 255 outside U */
static FT *FTS;
static int fvisit(FT *f, const Board *b, uint32_t S) { /* 1 if (b, S) was already walked for this root */
    if ((f->vn + 1) * 10 > f->vcap * 7) {
        uint64_t nc = f->vcap * 2;
        FVis *n = calloc(nc, sizeof(FVis));
        if (!n) {
            fprintf(stderr, "funnel: out of memory (walk)\n");
            exit(4);
        }
        for (uint64_t i = 0; i < f->vcap; i++)
            if (f->vis[i].gen == f->vgen) {
                uint64_t h = xhash(&f->vis[i].b, f->vis[i].S) & (nc - 1);
                while (n[h].gen == f->vgen) h = (h + 1) & (nc - 1);
                n[h] = f->vis[i];
            }
        free(f->vis);
        f->vis = n, f->vcap = nc;
    }
    uint64_t h = xhash(b, S) & (f->vcap - 1);
    while (f->vis[h].gen == f->vgen) {
        if (f->vis[h].S == S && !memcmp(&f->vis[h].b, b, sizeof *b)) return 1;
        h = (h + 1) & (f->vcap - 1);
    }
    f->vis[h].b = *b, f->vis[h].S = S, f->vis[h].gen = f->vgen, f->vn++;
    return 0;
}
static int fwalk(FT *f, const Board *b, uint32_t S) {
    PT *t0 = f->tt[0];
    if (!S) {
        int64_t x = psky_index(b);
        if (x < 0 || FLEVEL[x] == 255) f->bad = 1;
        else pend_add(t0, (uint32_t)x);
        return 1;
    }
    if (fvisit(f, b, S)) return 1;
    if (!(S & (S - 1))) {
        int p = __builtin_ctz(S);
        Board best;
        uint64_t bk = UINT64_MAX;
        for (int rot = 0; rot < NROT[p]; rot++)
            for (int col = 0; col < 10; col++) {
                Board nb;
                int lines;
                if (play(b, p, rot, col, &nb, &lines) != OUT_PLAYED || !xwithin(&nb)) continue;
                int64_t x = psky_index(&nb);
                if (x < 0 || FLEVEL[x] == 255) continue;
                uint64_t k = (uint64_t)FLEVEL[x] << 32 | FRANK[x];
                if (k < bk) bk = k, best = nb;
            }
        if (bk == UINT64_MAX) {
            f->bad = 1;
            return 1;
        }
        return fwalk(f, &best, 0);
    }
    PSt st;
    pst_init(b, &st, 1, S);
    for (int p = 0; p < 7; p++) {
        if (!(S >> p & 1)) continue;
        uint32_t S2 = S & ~(1u << p);
        Board cand[40];
        int n = 0, ord[40], sc[40];
        for (int rot = 0; rot < NROT[p]; rot++)
            for (int col = 0; col < 10; col++)
                if (pchild(b, &st, p, rot, col, S2, &cand[n])) {
                    sc[n] = pscore(&cand[n]), ord[n] = n;
                    for (int k = n; k > 0 && sc[ord[k]] < sc[ord[k - 1]]; k--) {
                        int x = ord[k];
                        ord[k] = ord[k - 1], ord[k - 1] = x;
                    }
                    n++;
                }
        int bj = FNT, bc = -1;
        for (int i = 0; i < n && bj > FJ0; i++)
            for (int j = FJ0; j < bj; j++) {
                int r = pdecide(f->tt[j], &cand[ord[i]], S2);
                if (atomic_load_explicit(&PSTOPF, memory_order_relaxed)) return 0;
                if (r) {
                    bj = j, bc = ord[i];
                    break;
                }
            }
        if (bc < 0) {
            f->bad = 1; /* this kind has no winning placement: the root loses */
            return 1;
        }
        if (!fwalk(f, &cand[bc], S2)) return 0;
        if (f->bad) return 1;
    }
    return 1;
}
static void *fworker(void *arg) {
    FT *f = arg;
    PT *t0 = f->tt[0];
    for (;;) {
        uint64_t j = atomic_fetch_add(f->ctr, 1);
        if (j >= f->ntodo || atomic_load(&PSTOPF)) break;
        if (now_s() - T0 > WALL) atomic_store(&PSTOPF, 1);
        if (atomic_load(&PSTOPF)) break;
        uint32_t i = f->todo[j];
        Board b;
        pboard(i, &b);
        f->bad = 0, f->vgen++, f->vn = 0, t0->egn++, t0->en = 0;
        int ok = fwalk(f, &b, KINDS);
        if (!ok) break;
        if (f->bad) {
            pstat_set(i, 3);
            continue;
        }
        if (t0->an + t0->en > t0->acap) {
            while (t0->an + t0->en > t0->acap) t0->acap = t0->acap ? t0->acap * 2 : 1u << 20;
            t0->ar = realloc(t0->ar, t0->acap * 4);
            if (!t0->ar) {
                fprintf(stderr, "funnel: out of memory (end lists)\n");
                exit(4);
            }
        }
        memcpy(t0->ar + t0->an, t0->elist, (size_t)t0->en * 4);
        PDTH[j] = (uint8_t)t0->id, PDOFF[j] = t0->an, PDLEN[j] = t0->en;
        t0->an += t0->en;
        pstat_set(i, 2);
    }
    return NULL;
}
static void ftiers_init(int ntier) {
    FNT = ntier;
    FTS = calloc((size_t)PTHREADS, sizeof(FT));
    uint64_t cm = 1u << 16, share = (uint64_t)(0.4 * (double)MEMCAP / PTHREADS / ntier);
    if (share > (64ull << 20)) share = 64ull << 20;
    while (cm * 2 * sizeof(PEnt) <= share) cm *= 2;
    for (int i = 0; i < PTHREADS; i++) {
        FT *f = &FTS[i];
        f->vcap = 1u << 14, f->vis = calloc(f->vcap, sizeof(FVis));
        for (int j = 0; j < ntier; j++) {
            PT *t = calloc(1, sizeof(PT));
            t->id = i, t->cap = 1u << 16, t->capmax = cm, t->gen = 1;
            for (int S = 0; S < 128; S++)
                for (int q = 0; q < 7; q++) t->kord[S][q] = (uint8_t)q;
            t->m = aligned_alloc(64, t->cap * sizeof(PEnt));
            if (t->m) memset(t->m, 0, t->cap * sizeof(PEnt));
            t->ecap = 1u << 12;
            t->ekey = malloc(t->ecap * 4), t->egen = calloc(t->ecap, 4), t->elist = malloc(t->ecap * 4);
            if (!t->m || !t->ekey || !t->egen || !t->elist || !f->vis) {
                fprintf(stderr, "funnel: out of memory\n");
                exit(4);
            }
            f->tt[j] = t;
        }
    }
}
static void frun(const uint32_t *todo, uint64_t n) {
    _Atomic uint64_t ctr = 0;
    pthread_t th[64];
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, (size_t)16 << 20);
    for (int i = 0; i < PTHREADS; i++) {
        FT *f = &FTS[i];
        for (int j = 0; j < FNT; j++) f->tt[j]->gen++, f->tt[j]->n = 0;
        f->tt[0]->an = 0, f->todo = todo, f->ntodo = n, f->ctr = &ctr;
        if (pthread_create(&th[i], &at, fworker, f) != 0) {
            fprintf(stderr, "funnel: cannot start a thread\n");
            exit(2);
        }
    }
    for (int i = 0; i < PTHREADS; i++) pthread_join(th[i], NULL);
}

/* DIR/funnel.state: the running iteration (family, queue, counts, ranking); atomic rename */
typedef struct {
    uint64_t magic, uhash, it, nF, qh, qt, no, best, prevn, ends, won[34];
    uint32_t H, K, nt, pad;
} FState;
static int fsave(const char *dir, FState *h, const uint64_t *Fw, const uint32_t *q, const uint32_t *pop, const uint32_t *order,
                 uint64_t na) {
    char fp[4200], tp[4300];
    snprintf(fp, sizeof fp, "%s/funnel.state", dir), snprintf(tp, sizeof tp, "%s.tmp", fp);
    FILE *f = fopen(tp, "wb");
    if (!f) return 0;
    int ok = fwrite(h, sizeof *h, 1, f) == 1 && fwrite(Fw, 8, na, f) == na && fwrite(q, 4, h->qt, f) == h->qt &&
             fwrite(pop, 4, PN, f) == PN && fwrite(order, 4, h->no, f) == h->no;
    ok &= fclose(f) == 0;
    return ok && rename(tp, fp) == 0;
}
static int fload(const char *dir, FState *h, uint64_t *Fw, uint32_t *q, uint32_t *pop, uint32_t *order, uint64_t na, uint64_t uh) {
    char fp[4200];
    snprintf(fp, sizeof fp, "%s/funnel.state", dir);
    FILE *f = fopen(fp, "rb");
    if (!f) return 0;
    FState x;
    int ok = fread(&x, sizeof x, 1, f) == 1 && x.magic == 0x464e4c31ull && x.uhash == uh && x.H == (uint32_t)H &&
             x.K == KINDS && x.no <= PNL && x.qt <= PNL;
    ok = ok && fread(Fw, 8, na, f) == na && fread(q, 4, x.qt, f) == x.qt && fread(pop, 4, PN, f) == PN &&
         fread(order, 4, x.no, f) == x.no;
    fclose(f);
    if (!ok) return fprintf(stderr, "funnel: %s does not match this universe and options\n", fp), -1;
    *h = x;
    return 1;
}
static int funnel_mode(const char *dir, const char *uspec, int iters, long chunk) {
    double tl = now_s();
    if (!pload_universe(uspec)) return 2;
    if (!PSKY || PN > (1u << 28)) return fprintf(stderr, "funnel: needs a hole-free list (compact layout, small heights)\n"), 2;
    uint64_t na = ((uint64_t)PN + 63) / 64;
    Board e = {{0}};
    int64_t root = plookup(&e);
    if (root < 0) return fprintf(stderr, "funnel: the empty board is not in the universe\n"), 2;
    long tiers[32];
    int nt = 0;
    {
        const char *ts = getenv("FUNNEL_TIERS");
        if (!ts) ts = "64,512,4096,32768";
        for (const char *c = ts; *c && nt < 32;) {
            long k = strtol(c, (char **)&c, 10);
            if (k > 0) tiers[nt++] = k;
            while (*c == ',' || *c == ' ') c++;
            if (*c && (*c < '0' || *c > '9')) break;
        }
    }
    if (chunk <= 0) chunk = 64;
    PALIVEW = malloc(na * 8), PSTATW = calloc(((uint64_t)PN + 31) / 32, 8);
    uint64_t *Fw = calloc(na, 8), *Nw = calloc(na, 8);
    uint32_t *pop = calloc(PN, 4), *q = malloc((size_t)PNL * 4), *pend = malloc((size_t)PNL * 4), *lose = malloc((size_t)PNL * 4);
    uint32_t *order = malloc((size_t)PNL * 4), *tmp = malloc((size_t)PNL * 4);
    FRANK = malloc((size_t)PN * 4);
    PDOFF = calloc((size_t)PNL + 1, 8), PDLEN = malloc(((size_t)PNL + 1) * 4), PDTH = malloc((size_t)PNL + 1);
    if (!PALIVEW || !PSTATW || !Fw || !Nw || !pop || !q || !pend || !lose || !order || !tmp || !FRANK || !PDOFF || !PDLEN || !PDTH)
        return fprintf(stderr, "funnel: out of memory\n"), 4;
    /* the first ranking: FUNNEL_POP boards in file order, then fewer cells, lower height */
    uint32_t no = 0, nfile = 0;
    for (uint64_t i = 0; i < PN; i++) FRANK[i] = UINT32_MAX;
    {
        const char *pf = getenv("FUNNEL_POP");
        if (pf) {
            FILE *f = fopen(pf, "r");
            if (!f) return fprintf(stderr, "cannot read %s\n", pf), 2;
            char line[512];
            while (fgets(line, sizeof line, f)) {
                Board b;
                if (!xparse_board(line, &b)) continue;
                int64_t j = plookup(&b);
                if (j < 0 || FRANK[j] != UINT32_MAX) continue;
                FRANK[j] = no, order[no++] = (uint32_t)j;
            }
            fclose(f);
            nfile = no;
        }
        uint32_t m = 0;
        for (uint64_t i = 0; i < PN; i++)
            if (plisted(i) && FRANK[i] == UINT32_MAX) {
                Board b;
                pboard(i, &b);
                FRANK[i] = (1u << 30) + (uint32_t)pscore(&b), tmp[m++] = (uint32_t)i;
            }
        memset(pop, 0, (size_t)PN * 4), FPOP = pop;
        qsort(tmp, m, 4, fpop_cmp);
        memcpy(order + no, tmp, (size_t)m * 4), no += m;
    }
    printf("FUNNEL H=%d K=%u universe=%u (%s) threads=%d chunk=%ld ranked_from_file=%u tiers=", H, KINDS, PNL, uspec, PTHREADS,
           chunk, nfile);
    for (int i = 0; i < nt; i++) printf("%s%ld", i ? "," : "", tiers[i]);
    printf(" load_secs=%.1f\n", now_s() - tl);
    PMIRROR = 0, PKEEP = 1, PENDS = 1, PEBUDGET = INT64_MAX;
    memcpy(PALIVEW, PLISTW, na * 8);
    pbounds(); /* the cuts of the largest target hold for every smaller one */
    int nmid = 0;
    long mids[32];
    for (int i = 0; i < nt; i++)
        if ((uint64_t)tiers[i] < no) mids[nmid++] = tiers[i];
    (void)nmid, (void)mids;
    uint64_t *Uw = malloc(na * 8); /* this iteration's universe: the previous family (closed), at first the list */
    for (int j = 1; j <= nt; j++) FTGT[j] = malloc(na * 8);
    FLEVEL = malloc(PN);
    if (!FLEVEL || !Uw) return fprintf(stderr, "funnel: out of memory\n"), 4;
    ftiers_init(nt + 2);
    {
        const char *sk = getenv("FUNNEL_SKIPF");
        FJ0 = sk && atoi(sk) ? 1 : 0;
    }
    char cmd[4300], fp[4200];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", dir);
    if (system(cmd) != 0) return 2;
    uint32_t best = UINT32_MAX, prevn = UINT32_MAX;
    uint64_t uh = puniverse_hash(), ncb = 0, capcb = 1u << 16;
    uint32_t *cb = malloc(capcb * 4);
    FState st;
    int rs = fload(dir, &st, Fw, q, pop, order, na, uh), it0 = 0;
    if (rs < 0) return 2;
    if (rs) {
        it0 = (int)st.it, best = (uint32_t)st.best, prevn = (uint32_t)st.prevn, no = (uint32_t)st.no;
        printf("FUNNEL_RESUME iter=%d family=%llu decided=%llu queued=%llu\n", it0, (unsigned long long)st.nF,
               (unsigned long long)st.qh, (unsigned long long)(st.qt - st.qh));
    }
    for (int it = it0; it < iters; it++) {
        double ti = now_s();
        for (uint32_t j = 0; j < no; j++) FRANK[order[j]] = 1 + j;
        uint32_t nF = 1, qh = 0, qt = 0;
        uint64_t won[34] = {0}, ends = 0;
        if (rs) {
            nF = (uint32_t)st.nF, qh = (uint32_t)st.qh, qt = (uint32_t)st.qt, ends = st.ends;
            memcpy(won, st.won, sizeof won);
            for (uint64_t k = 0; k < na; k++)
                for (uint64_t m = Fw[k]; m; m &= m - 1) FRANK[k * 64 + (uint64_t)__builtin_ctzll(m)] = 0;
            rs = 0;
        } else {
            memset(Fw, 0, na * 8), memset(pop, 0, (size_t)PN * 4);
            Fw[root >> 6] |= 1ull << (root & 63), FRANK[root] = 0, q[qt++] = (uint32_t)root;
        }
        /* the universe of this iteration (the ranked boards), the tier targets and levels of its
         * ranking, with F inside every target */
        memset(Uw, 0, na * 8);
        for (uint32_t j = 0; j < no; j++) Uw[order[j] >> 6] |= 1ull << (order[j] & 63);
        nmid = 0;
        for (int i = 0; i < nt; i++)
            if ((uint64_t)tiers[i] < no) mids[nmid++] = tiers[i];
        FNT = nmid + 2, FTGT[0] = Fw, FTGT[nmid + 1] = Uw;
        for (int i = 0; i < PTHREADS; i++)
            for (int j = 0; j < FNT; j++) FTS[i].tt[j]->tgt = FTGT[j];
        if (FJ0 >= FNT) FJ0 = FNT - 1;
        memset(FLEVEL, 255, PN);
        for (uint32_t j = 0; j < no; j++) FLEVEL[order[j]] = (uint8_t)(nmid + 1);
        for (int t = nmid; t >= 1; t--) {
            memcpy(FTGT[t], Fw, na * 8);
            for (long j = 0; j < mids[t - 1]; j++) FTGT[t][order[j] >> 6] |= 1ull << (order[j] & 63), FLEVEL[order[j]] = (uint8_t)t;
        }
        for (uint64_t k = 0; k < na; k++)
            for (uint64_t m = Fw[k]; m; m &= m - 1) FLEVEL[k * 64 + (uint64_t)__builtin_ctzll(m)] = 0;
        while (qh < qt) {
            uint32_t qh0 = qh;
            uint64_t wonc[34] = {0};
            ncb = 0;
            uint32_t np = 0, nn = 0;
            while (qh < qt && np < (uint32_t)chunk) pend[np++] = q[qh++];
            for (int pass = 0; pass < 1 && np; pass++) {
                for (uint32_t j = 0; j < np; j++) PDLEN[j] = PD_UNKNOWN, PDTH[j] = 255, pstat_set(pend[j], 1);
                frun(pend, np);
                if (PSTOPF) {
                    memset(&st, 0, sizeof st);
                    st.magic = 0x464e4c31ull, st.uhash = uh, st.it = (uint64_t)it, st.nF = nF, st.qh = qh0, st.qt = qt,
                    st.no = no, st.best = best, st.prevn = prevn, st.ends = ends, st.H = (uint32_t)H, st.K = KINDS;
                    memcpy(st.won, won, sizeof won);
                    /* the chunk restarts from its first board; its counts were not added */
                    int saved = fsave(dir, &st, Fw, q, pop, order, na);
                    uint32_t m = 0;
                    for (uint64_t i = 0; i < PN; i++)
                        if (pop[i] || pbit(Fw, i)) tmp[m++] = (uint32_t)i;
                    FPOP = pop;
                    qsort(tmp, m, 4, fpop_cmp);
                    snprintf(fp, sizeof fp, "%s/pop_cut.txt", dir);
                    fwrite_list(fp, tmp, m, pop);
                    printf("FUNNEL_CUT iter=%d family=%u queued=%u won_per_tier=", it, nF, qt - qh + np);
                    for (int i = 0; i < FNT; i++) printf("%s%llu", i ? "/" : "", (unsigned long long)won[i]);
                    printf(" secs=%.1f pop=%s saved=%d (proves nothing; the same command resumes)\n", now_s() - T0, fp, saved);
                    return 3;
                }
                uint32_t nl = 0;
                for (uint32_t j = 0; j < np; j++) {
                    uint32_t i = pend[j];
                    if (pstat(i) != 2 || PDLEN[j] == PD_UNKNOWN) {
                        lose[nl++] = i;
                        continue;
                    }
                    const uint32_t *src = FTS[PDTH[j]].tt[0]->ar + PDOFF[j];
                    int lv = 0;
                    for (uint32_t x = 0; x < PDLEN[j]; x++)
                        if (FLEVEL[src[x]] > lv) lv = FLEVEL[src[x]];
                    wonc[lv]++;
                    if (ncb + PDLEN[j] > capcb) {
                        while (ncb + PDLEN[j] > capcb) capcb *= 2;
                        cb = realloc(cb, capcb * 4);
                        if (!cb) return fprintf(stderr, "funnel: out of memory\n"), 4;
                    }
                    for (uint32_t x = 0; x < PDLEN[j]; x++) {
                        uint32_t y = src[x];
                        cb[ncb++] = y;
                        if (pbit(Fw, y) || pbit(Nw, y)) continue;
                        Nw[y >> 6] |= 1ull << (y & 63), nn++;
                    }
                }
                memcpy(pend, lose, (size_t)nl * 4), np = nl;
            }
            if (np) {
                Board b;
                pboard(pend[0], &b);
                printf("FUNNEL_DEAD iter=%d losers=%u first=", it, np);
                xprint_board(stdout, &b);
                printf(" (the universe is not closed)\n");
                return 3;
            }
            /* the chunk is complete: its counts join */
            for (uint64_t x = 0; x < ncb; x++) pop[cb[x]]++;
            for (int i = 0; i < 34; i++) won[i] += wonc[i];
            ends += ncb;
            for (uint64_t k = 0; k < na; k++)
                for (uint64_t m = Nw[k]; m; m &= m - 1) {
                    uint32_t y = (uint32_t)(k * 64 + (uint64_t)__builtin_ctzll(m));
                    q[qt++] = y, FRANK[y] = 0, FLEVEL[y] = 0;
                    for (int j = 1; j < FNT - 1; j++) FTGT[j][y >> 6] |= 1ull << (y & 63);
                }
            for (uint64_t k = 0; k < na; k++) Fw[k] |= Nw[k], Nw[k] = 0;
            nF += nn;
            if (VERBOSE >= 2 || (VERBOSE && (qh / (uint32_t)chunk) % 32 == 0)) {
                printf("FUNNEL_STEP iter=%d family=%u decided=%u queued=%u won_per_tier=", it, nF, qh, qt - qh);
                for (int i = 0; i < FNT; i++) printf("%s%llu", i ? "/" : "", (unsigned long long)won[i]);
                printf(" secs=%.1f\n", now_s() - T0);
            }
        }
        /* the family by popularity (the empty board first), then the rest of the old order */
        for (uint32_t j = 0; j < no; j++) FRANK[order[j]] = 1 + j;
        uint32_t n = 0, m = 0;
        for (uint32_t j = 0; j < no; j++) {
            if (pbit(Fw, order[j])) tmp[n++] = order[j];
            else lose[m++] = order[j];
        }
        pop[root] = UINT32_MAX;
        FPOP = pop;
        qsort(tmp, n, 4, fpop_cmp);
        pop[root] = 0;
        snprintf(fp, sizeof fp, "%s/family_%d.txt", dir, it);
        fwrite_list(fp, tmp, n, NULL);
        printf("FUNNEL_ITER %d family=%u ends=%llu won_per_tier=", it, nF, (unsigned long long)ends);
        for (int i = 0; i < FNT; i++) printf("%s%llu", i ? "/" : "", (unsigned long long)won[i]);
        printf(" secs=%.1f file=%s\n", now_s() - ti, fp);
        snprintf(fp, sizeof fp, "%s/pop_%d.txt", dir, it);
        fwrite_list(fp, tmp, n, pop);
        if (nF < best) {
            best = nF;
            snprintf(fp, sizeof fp, "%s/family.txt", dir);
            fwrite_list(fp, tmp, n, NULL);
        }
        memcpy(order, tmp, (size_t)n * 4), no = n; /* the family is closed: the next universe */
        (void)m;
        if (nF == prevn) break;
        prevn = nF;
    }
    snprintf(fp, sizeof fp, "%s/funnel.state", dir);
    remove(fp);
    printf("FUNNEL_BEST family=%u file=%s/family.txt secs=%.1f H=%d K=%u (confirm with prune)\n", best, dir, now_s() - T0, H, KINDS);
    return 0;
}

/* ------------------------------------------------------------------ share: one memoryless certificate for a closed family
 *
 *   symbolic share -H H -k MASK -o DIR [-s SECONDS] [-M GIB] FAMILY.txt
 *     SHARE_STRAT=first|reuse|same|low (default reuse)  SHARE_ORDER=bfs|file (default bfs)  SHARE_ROOTS=N
 *     SHARE_DIAG=1 [SHARE_DIAG_ORDER=lr,rl,co] [SHARE_DIAG_ROWS=1] [SHARE_DIAG_CHECK=1]  (see "diagrams")
 *
 * A measurement; it decides nothing new. FAMILY should be closed (a prune fixed point). One
 * global table maps a state (board, kinds left S, S nonempty) to one move per kind of S, fixed
 * once chosen (memoryless), so a state met from several roots or orders is stored once; a state
 * with S empty is an end board, which must be in FAMILY. Every chosen move is checked by the
 * exact search of prune (`pdecide`, target FAMILY): its child wins. An edge is one state and one
 * kind of S, so a state at level |S| has |S| edges.
 * Strategies (the move of kind p at a new state (b, S)): first = the move `pdecide` found first
 * (its memo); reuse = a placement whose child state is already in the table, else the first
 * winning one by fewest cells, then lowest height (prune's order); same = as reuse, but before the
 * first winning one, a move that p already plays from b at another S (placements that do not
 * depend on what else is left make orders meet again); low = the lowest move id rot*16+col whose
 * child wins (a function of (b, S, p) alone, no table preference). With reuse and same, the kinds of a state
 * are chosen one at a time after the previous kind's subtree is built, and the last piece prefers
 * an end board already in the certificate. A state enters the table after its whole subtree
 * (post-order), so the table only ever holds complete strategies.
 * Root order: bfs starts at the empty board and queues every new end board (when the queue first
 * empties, the roots so far are a closed sub-family holding the empty board: SHARE_CLOSURE),
 * then takes the remaining family boards in file order; file takes the family in file order.
 * SHARE_ROOTS=N stops after N roots: those roots' strategies, not a closed certificate.
 * Replay (the check, after the build): the family is read again into a sorted array; from the
 * empty board the closure is followed through the table (each state once), then from every
 * family board every order is played (no sharing, the whole tree of orders) with `play`, each
 * state looked up in the table, each board within H <= 20 rows, each end board in the array.
 * It counts the states each replay reached per level; the full replay must reach exactly the
 * table. A -s cut writes DIR/share.state (the same command resumes; the root in progress is
 * redone) and proves nothing. */
typedef struct { uint64_t lo, hi; uint8_t mv[7], flag; } SEnt; /* 24 bytes; 120-bit board + S; flag 1 used */
typedef struct { Board b; uint32_t S; uint8_t mv[7], flag; } SBig; /* a column above 12 rows */
static SEnt *SG;
static uint64_t SGCAP, SGN;
static SBig *SO;
static uint64_t SOCAP, SON;
static PT *ST;
static int SSTRAT = 1, SBFS = 1, SBAD;
static uint64_t *SSEEN, *SENDW, SLVL[8], SENDN, SPDEC;
static uint32_t *SQ;
static uint64_t SQH, SQT;
static inline int spack(const Board *b, uint32_t S, uint64_t *lo, uint64_t *hi) {
    u128 x = (u128)S << 120;
    for (int k = 0; k < 10; k++) {
        if (b->c[k] >> 12) return 0;
        x |= (u128)b->c[k] << (12 * k);
    }
    *lo = (uint64_t)x, *hi = (uint64_t)(x >> 64);
    return 1;
}
static inline uint64_t shash(uint64_t lo, uint64_t hi) {
    uint64_t h = (lo ^ (hi * 0x9E3779B97F4A7C15ull)) * 0xBF58476D1CE4E5B9ull;
    h ^= h >> 31, h *= 0x94D049BB133111EBull, h ^= h >> 29;
    return h;
}
/* the entry of (b, S): mv[0..6], then the flag byte; NULL if absent */
static uint8_t *sget(const Board *b, uint32_t S) {
    uint64_t lo, hi;
    if (spack(b, S, &lo, &hi)) {
        uint64_t h = shash(lo, hi) & (SGCAP - 1);
        while (SG[h].flag) {
            if (SG[h].lo == lo && SG[h].hi == hi) return SG[h].mv;
            h = (h + 1) & (SGCAP - 1);
        }
        return NULL;
    }
    if (!SOCAP) return NULL;
    uint64_t h = xhash(b, S) & (SOCAP - 1);
    while (SO[h].flag) {
        if (SO[h].S == S && !memcmp(&SO[h].b, b, sizeof *b)) return SO[h].mv;
        h = (h + 1) & (SOCAP - 1);
    }
    return NULL;
}
static void sins_small(SEnt *t, uint64_t cap, const SEnt *e) {
    uint64_t h = shash(e->lo, e->hi) & (cap - 1);
    while (t[h].flag) h = (h + 1) & (cap - 1);
    t[h] = *e;
}
static void sins_big(SBig *t, uint64_t cap, const SBig *e) {
    uint64_t h = xhash(&e->b, e->S) & (cap - 1);
    while (t[h].flag) h = (h + 1) & (cap - 1);
    t[h] = *e;
}
/* a one-hash filter over the small states (4 bits per table slot, rebuilt with the table): a clear
 * bit means (b, S) is absent, so SHARE_STRAT=same skips most of its lookups of (b, T) for every
 * subset T (a set bit only sends the lookup to the table: same results) */
static uint64_t *SFL;
static uint64_t SFLBITS;
static inline uint64_t sfl_bit(uint64_t h) { return (h >> 24) & (SFLBITS - 1); }
static void sfl_build(void) {
    free(SFL);
    SFLBITS = SGCAP * 4;
    SFL = calloc(SFLBITS / 64, 8);
    if (!SFL) fprintf(stderr, "share: out of memory\n"), exit(4);
    for (uint64_t i = 0; i < SGCAP; i++)
        if (SG[i].flag) {
            uint64_t x = sfl_bit(shash(SG[i].lo, SG[i].hi));
            SFL[x >> 6] |= 1ull << (x & 63);
        }
}
static void sgrow(uint64_t nc) {
    if (nc * sizeof(SEnt) + SGCAP * sizeof(SEnt) > MEMCAP * 3 / 4) {
        fprintf(stderr, "SHARE_FULL the table needs %llu slots (%.2f GiB); raise -M\n", (unsigned long long)nc,
                (double)(nc * sizeof(SEnt)) / (1ull << 30));
        exit(4);
    }
    SEnt *n = calloc(nc, sizeof(SEnt));
    if (!n) fprintf(stderr, "share: out of memory\n"), exit(4);
    for (uint64_t i = 0; i < SGCAP; i++)
        if (SG[i].flag) sins_small(n, nc, &SG[i]);
    free(SG), SG = n, SGCAP = nc;
    if (SFL) sfl_build();
}
static void sput(const Board *b, uint32_t S, const uint8_t *mv) { /* (b, S) absent */
    SEnt e;
    if (spack(b, S, &e.lo, &e.hi)) {
        if ((SGN + 1) * 10 > SGCAP * 7) sgrow(SGCAP * 2);
        memcpy(e.mv, mv, 7), e.flag = 1;
        sins_small(SG, SGCAP, &e), SGN++;
        if (SFL) {
            uint64_t x = sfl_bit(shash(e.lo, e.hi));
            SFL[x >> 6] |= 1ull << (x & 63);
        }
        return;
    }
    if ((SON + 1) * 10 > SOCAP * 7) {
        uint64_t nc = SOCAP ? SOCAP * 2 : 1024;
        SBig *n = calloc(nc, sizeof(SBig));
        if (!n) fprintf(stderr, "share: out of memory\n"), exit(4);
        for (uint64_t i = 0; i < SOCAP; i++)
            if (SO[i].flag) sins_big(n, nc, &SO[i]);
        free(SO), SO = n, SOCAP = nc;
    }
    SBig g;
    memset(&g, 0, sizeof g);
    g.b = *b, g.S = S, memcpy(g.mv, mv, 7), g.flag = 1;
    sins_big(SO, SOCAP, &g), SON++;
}
static inline void sbit_set(uint64_t *w, uint64_t i) { w[i >> 6] |= 1ull << (i & 63); }
static void senqueue(uint64_t x) {
    if (pbit(SSEEN, x)) return;
    sbit_set(SSEEN, x), SQ[SQT++] = (uint32_t)x;
}
/* (c, S2) wins into the family */
static int swin(const Board *c, uint32_t S2) {
    if (!S2) return plive(c);
    if (sget(c, S2)) return 1;
    SPDEC++;
    return pdecide(ST, c, S2);
}
/* ---- rules (SHARE_RULE=a|an|b|c|k, a measurement of how far the chosen moves compress)
 * A signature is a small description of a decision (board, kinds left S, kind p); the rule
 * table maps a signature to one move, written in the signature's own frame. While the
 * certificate is built, the move of kind p at a new state is the rule's move if the signature is
 * stored and that move's child wins (checked exactly, as every chosen move); else the move share
 * would choose. A new signature stores the chosen move; a stored move that loses here is a
 * conflict (the rule keeps it, the certificate plays the winning one). Heights are surface
 * heights (top filled cell), so holes inside a bag never change a, an or c; b has a hole bit.
 *   a:  p, S, the ten heights minus the lowest; move = (rot, col)
 *   an: p, |S|, the ten heights minus the lowest; move = (rot, col)
 *   b:  p, |S|, the heights of RULE_WIN (3..7, default 5) columns around the anchor (the leftmost
 *       lowest column; walls marked) minus the anchor's, the highest column, a hole bit;
 *       move = (rot, col - anchor)
 *   c:  p, |S|, the sorted nine adjacent height steps, mirror-canonical (the smaller of the
 *       sorted steps and the sorted steps of the mirror image; the mirror frame plays the mirror
 *       kind); move = (rot, the footprint's height steps, which match from the left), in that
 *       frame; a mirrored move is mapped back by its child board.
 *   k:  p, |S|, the ten heights minus the lowest, each cut at RULE_WIN (1..7); move = (rot, col)
 * The replay recomputes the rule move of every edge of the certificate: the edges whose stored
 * move differs from it are the conflicts of the final strategy (rule plus exception list). */
typedef struct { uint64_t key; uint32_t mv, flag; } REnt; /* flag 1 used, 2 seen in replay, 4 disagreed in replay */
static REnt *RT;
static uint64_t RTCAP, RTN;
static int RSIG, RWIN = 5;
static uint64_t RHIT, RNEW, RCONF, RDEC; /* build counters (a cut root is counted twice) */
static const char *RSN[6] = {"none", "a", "an", "b", "c", "k"};
static inline uint64_t rhash(uint64_t k) {
    k ^= k >> 33, k *= 0xff51afd7ed558ccdull, k ^= k >> 33, k *= 0xc4ceb9fe1a85ec53ull, k ^= k >> 33;
    return k;
}
static REnt *rget(uint64_t key) {
    uint64_t h = rhash(key) & (RTCAP - 1);
    while (RT[h].flag) {
        if (RT[h].key == key) return &RT[h];
        h = (h + 1) & (RTCAP - 1);
    }
    return NULL;
}
static void rins(REnt *t, uint64_t cap, const REnt *e) {
    uint64_t h = rhash(e->key) & (cap - 1);
    while (t[h].flag) h = (h + 1) & (cap - 1);
    t[h] = *e;
}
static void rput(uint64_t key, uint32_t mv) {
    if ((RTN + 1) * 10 > RTCAP * 7) {
        uint64_t nc = RTCAP * 2;
        if ((nc + RTCAP) * sizeof(REnt) > MEMCAP * 3 / 8) {
            fprintf(stderr, "RULE_FULL the rule table needs %llu slots; raise -M\n", (unsigned long long)nc);
            exit(4);
        }
        REnt *n = calloc(nc, sizeof(REnt));
        if (!n) fprintf(stderr, "rules: out of memory\n"), exit(4);
        for (uint64_t i = 0; i < RTCAP; i++)
            if (RT[i].flag) rins(n, nc, &RT[i]);
        free(RT), RT = n, RTCAP = nc;
    }
    REnt e = {key, mv, 1};
    rins(RT, RTCAP, &e), RTN++;
}
static inline void rheights(const Board *b, int *h, int *hole) {
    *hole = 0;
    for (int k = 0; k < 10; k++) h[k] = height_of(b->c[k]), *hole |= __builtin_popcount(b->c[k]) != h[k];
}
static int ru32_cmp(const void *x, const void *y) { return *(const int *)x - *(const int *)y; }
/* the signature of (b, S, p); *mir = 1 when it is read in the mirror frame (c only) */
static uint64_t rsig(const Board *b, uint32_t S, int p, int *mir) {
    int h[10], hole, mn = 99, mx = 0, an = 0;
    uint64_t nk = (uint64_t)__builtin_popcount(S), k = 0;
    rheights(b, h, &hole);
    for (int i = 0; i < 10; i++) {
        if (h[i] < mn) mn = h[i], an = i;
        if (h[i] > mx) mx = h[i];
    }
    *mir = 0;
    if (RSIG == 1 || RSIG == 2 || RSIG == 5) {
        k = (uint64_t)p | (RSIG == 1 ? (uint64_t)S << 3 : nk << 3);
        for (int i = 0; i < 10; i++) {
            int d = h[i] - mn;
            if (RSIG == 5 && d > RWIN) d = RWIN;
            k |= (uint64_t)d << (10 + 5 * i);
        }
        return k;
    }
    if (RSIG == 3) {
        k = (uint64_t)p | nk << 3 | (uint64_t)mx << 6 | (uint64_t)hole << 11;
        int left = an - (RWIN - 1) / 2;
        for (int i = 0; i < RWIN; i++) {
            int c = left + i;
            k |= (uint64_t)(c < 0 || c > 9 ? 31 : h[c] - mn) << (12 + 5 * i);
        }
        return k;
    }
    int d[9], m[9];
    for (int i = 0; i < 9; i++) d[i] = h[i + 1] - h[i] + 20, m[i] = 40 - d[i];
    qsort(d, 9, sizeof(int), ru32_cmp), qsort(m, 9, sizeof(int), ru32_cmp);
    int c = 0; /* the mirror frame when its sorted steps come first */
    for (int i = 0; i < 9; i++)
        if (m[i] != d[i]) {
            c = m[i] < d[i];
            break;
        }
    *mir = c;
    k = (uint64_t)(c ? PMIRP[p] : p) | nk << 3;
    for (int i = 0; i < 9; i++) k |= (uint64_t)(c ? m[i] : d[i]) << (6 + 6 * i);
    return k;
}
/* c: the footprint pattern of (rot, col) on heights h (steps + 32, 6 bits each) */
static inline uint32_t rpat(const int *h, int w, int col) {
    uint32_t x = 0;
    for (int k = 1; k < w; k++) x |= (uint32_t)(h[col + k] - h[col] + 32) << (6 * (k - 1));
    return x;
}
/* the (rot, col) of the same child board in the other frame; -1 if none */
static int rmapmove(const Board *b, int p, int rot, int col, const Board *ob, int op) {
    Board ch, oc;
    int lines;
    if (play(b, p, rot, col, &ch, &lines) != OUT_PLAYED) return -1;
    Board tg = pmirror(&ch);
    for (int r = 0; r < NROT[op]; r++)
        for (int c = 0; c <= 10 - SHAPES[op][r].width; c++)
            if (play(ob, op, r, c, &oc, &lines) == OUT_PLAYED && !memcmp(&oc, &tg, sizeof tg)) return r * 16 + c;
    return -1;
}
/* the rule code of move (rot, col) of kind p at b (signature read with mir) */
static uint32_t rencode(const Board *b, int p, int rot, int col, int mir) {
    int h[10], hole, mn = 99, an = 0;
    rheights(b, h, &hole);
    for (int i = 0; i < 10; i++)
        if (h[i] < mn) mn = h[i], an = i;
    if (RSIG == 1 || RSIG == 2 || RSIG == 5) return (uint32_t)(rot * 16 + col);
    if (RSIG == 3) return (uint32_t)rot << 5 | (uint32_t)(col - an + 16);
    Board fb = *b;
    int fp = p;
    if (mir) {
        fb = pmirror(b), fp = PMIRP[p];
        int m = rmapmove(b, p, rot, col, &fb, fp);
        if (m < 0) return 0xFFFFFFFFu;
        rot = m / 16, col = m % 16;
        rheights(&fb, h, &hole);
    }
    int w = SHAPES[fp][rot].width, ord = 0;
    uint32_t pt = rpat(h, w, col);
    for (int c = 0; c < col; c++) ord += rpat(h, w, c) == pt;
    return (uint32_t)rot | pt << 2 | (uint32_t)ord << 20;
}
/* the move (rot * 16 + col) the rule code gives at b; -1 if none */
static int rdecode(const Board *b, int p, uint32_t code, int mir) {
    int h[10], hole, mn = 99, an = 0;
    rheights(b, h, &hole);
    for (int i = 0; i < 10; i++)
        if (h[i] < mn) mn = h[i], an = i;
    if (code == 0xFFFFFFFFu) return -1;
    if (RSIG == 1 || RSIG == 2 || RSIG == 5) return (int)code;
    if (RSIG == 3) {
        int rot = (int)(code >> 5), col = an + (int)(code & 31) - 16;
        if (rot >= NROT[p] || col < 0 || col > 10 - SHAPES[p][rot].width) return -1;
        return rot * 16 + col;
    }
    Board fb = *b;
    int fp = p;
    if (mir) fb = pmirror(b), fp = PMIRP[p], rheights(&fb, h, &hole);
    int rot = (int)(code & 3), ord = (int)(code >> 20), col = -1;
    uint32_t pt = code >> 2 & 0x3FFFF;
    if (rot >= NROT[fp]) return -1;
    int w = SHAPES[fp][rot].width;
    for (int c = 0; c <= 10 - w; c++)
        if (rpat(h, w, c) == pt && ord-- == 0) {
            col = c;
            break;
        }
    if (col < 0) return -1;
    if (!mir) return rot * 16 + col;
    return rmapmove(&fb, fp, rot, col, b, p);
}
/* the move of kind p at (b, S) by SSTRAT (reuse / same; first only at the last piece) */
static int schoose1_base(const Board *b, uint32_t S, int p, uint8_t *out);
static int schoose1(const Board *b, uint32_t S, int p, uint8_t *out) {
    if (!RSIG) return schoose1_base(b, S, p, out);
    int mir;
    uint64_t key = rsig(b, S, p, &mir);
    REnt *e = rget(key);
    RDEC++;
    if (e) {
        int m = rdecode(b, p, e->mv, mir);
        if (m >= 0) {
            uint32_t S2 = S & ~(1u << p);
            Board nb;
            int lines;
            if (play(b, p, m / 16, m % 16, &nb, &lines) == OUT_PLAYED && xwithin(&nb) && pinh_ok(&nb) && pzone_ok(p, m / 16, m % 16) && (S2 ? swin(&nb, S2) : plive(&nb)))
                return *out = (uint8_t)m, RHIT++, 1;
            if (atomic_load(&PSTOPF)) return 0;
        }
        RCONF++;
        return schoose1_base(b, S, p, out);
    }
    if (!schoose1_base(b, S, p, out)) return 0;
    rput(key, rencode(b, p, *out / 16, *out % 16, mir)), RNEW++;
    return 1;
}
static int schoose1_base(const Board *b, uint32_t S, int p, uint8_t *out) {
    uint32_t S2 = S & ~(1u << p);
    Board cand[40];
    uint8_t cm[40];
    int n = 0, ord[40], sc[40];
    PSt st; /* incremental placements: pchild = play, within H, pbound; pleaf = play, within H, pfits */
    pst_init(b, &st, S2 != 0, S);
    for (int rot = 0; rot < NROT[p]; rot++)
        for (int col = 0; col < 10; col++) {
            Board nb;
            if (S2 ? !pchild(b, &st, p, rot, col, S2, &nb) : !pleaf(b, &st, p, rot, col, &nb) || !plive(&nb)) continue;
            if (!S2 && SSTRAT == 0) return *out = (uint8_t)(rot * 16 + col), 1; /* pwalk's choice */
            cand[n] = nb, cm[n] = (uint8_t)(rot * 16 + col), sc[n] = pscore(&nb), ord[n] = n;
            for (int k = n; k > 0 && sc[ord[k]] < sc[ord[k - 1]]; k--) {
                int x = ord[k];
                ord[k] = ord[k - 1], ord[k - 1] = x;
            }
            n++;
        }
    if (!n) return 0;
    if (SSTRAT == 3) { /* low: the lowest move id (rot*16+col, the generation order) whose child wins into the family */
        for (int j = 0; j < n; j++) {
            if (!S2 || swin(&cand[j], S2)) return *out = cm[j], 1;
            if (atomic_load(&PSTOPF)) return 0;
        }
        return 0;
    }
    if (!S2) { /* every candidate ends in the family: one already in the certificate, else the first */
        for (int j = 0; j < n; j++) {
            int64_t x = plive_idx(&cand[ord[j]]);
            if (pbit(SSEEN, (uint64_t)x) || pbit(SENDW, (uint64_t)x)) return *out = cm[ord[j]], 1;
        }
        return *out = cm[ord[0]], 1;
    }
    for (int j = 0; j < n; j++)
        if (sget(&cand[ord[j]], S2)) return *out = cm[ord[j]], 1;
    uint64_t lo0, hi0;
    int small = SFL && spack(b, 0, &lo0, &hi0);
    if (SSTRAT == 2) /* a move p already plays from b at another kinds-left set */
        for (uint32_t T = KINDS;; T = (T - 1) & KINDS) {
            if ((T >> p & 1) && T != S) {
                uint64_t x = small ? sfl_bit(shash(lo0, hi0 | (uint64_t)T << 56)) : 0;
                uint8_t *e = small && !(SFL[x >> 6] >> (x & 63) & 1) ? NULL : sget(b, T);
                if (e && e[p] != 255)
                    for (int j = 0; j < n; j++)
                        if (cm[j] == e[p]) {
                            if (swin(&cand[j], S2)) return *out = cm[j], 1;
                            if (atomic_load(&PSTOPF)) return 0;
                            break;
                        }
            }
            if (!T) break;
        }
    for (int j = 0; j < n; j++) {
        if (swin(&cand[ord[j]], S2)) return *out = cm[ord[j]], 1;
        if (atomic_load(&PSTOPF)) return 0;
    }
    return 0;
}
/* builds the certificate below (b, S); 0 on a stop, SBAD on a failure */
static int sbuild(const Board *b, uint32_t S) {
    if (!S) {
        int64_t x = plive_idx(b);
        if (x < 0) return SBAD = 1, 1;
        if (!pbit(SENDW, (uint64_t)x)) sbit_set(SENDW, (uint64_t)x), SENDN++;
        if (SBFS) senqueue((uint64_t)x);
        return 1;
    }
    if (sget(b, S)) return 1;
    uint8_t mv[7];
    memset(mv, 255, sizeof mv);
    if (SSTRAT == 0 && (S & (S - 1))) { /* the moves the search found first */
        SPDEC++;
        int r = pdecide(ST, b, S), f = 0;
        if (atomic_load(&PSTOPF)) return 0;
        uint64_t h = r ? pm_find(ST, b, S, &f) : 0;
        if (!r || !f) return SBAD = 1, 1;
        memcpy(mv, ST->m[h].mv, 7);
    }
    for (int p = 0; p < 7; p++) {
        if (!(S >> p & 1)) continue;
        if ((SSTRAT != 0 || !(S & (S - 1))) && !schoose1(b, S, p, &mv[p])) {
            if (atomic_load(&PSTOPF)) return 0;
            return SBAD = 1, 1;
        }
        Board nb;
        int lines;
        if (mv[p] == 255 || play(b, p, mv[p] / 16, mv[p] % 16, &nb, &lines) != OUT_PLAYED || !xwithin(&nb) || !pinh_ok(&nb) ||
            !pzone_ok(p, mv[p] / 16, mv[p] % 16))
            return SBAD = 1, 1;
        if (!sbuild(&nb, S & ~(1u << p))) return 0;
        if (SBAD) return 1;
    }
    sput(b, S, mv), SLVL[__builtin_popcount(S)]++;
    return 1;
}
/* replay (independent of the build: the family as a sorted array, `play`, table lookups only) */
static Board *SFAM;
static uint64_t SFAMN, RMISS, RBAD, RBADEND, RLVL[8], RNODES, RQH, RQT;
static uint32_t *RQ;
static uint8_t *RSEEN;
static int sfam_idx(const Board *b) {
    uint64_t lo = 0, hi = SFAMN;
    while (lo < hi) {
        uint64_t m = (lo + hi) / 2;
        int c = pboard_cmp(&SFAM[m], b);
        if (!c) return (int)m;
        if (c < 0) lo = m + 1;
        else hi = m;
    }
    return -1;
}
/* the rule's move for edge (b, S, p) against the stored move's child nb: agree when both give
 * the same child board */
static uint64_t RAGREE, RDIS, RNOSIG;
static void rcheck(const Board *b, uint32_t S, int p, const Board *nb) {
    int mir;
    REnt *r = rget(rsig(b, S, p, &mir));
    if (!r) {
        RNOSIG++;
        return;
    }
    r->flag |= 2;
    int m = rdecode(b, p, r->mv, mir), lines;
    Board rb;
    if (m >= 0 && play(b, p, m / 16, m % 16, &rb, &lines) == OUT_PLAYED && !memcmp(&rb, nb, sizeof rb)) RAGREE++;
    else RDIS++, r->flag |= 4;
}
/* bit 2: the closure walk (each state once, ends queued); bit 4: every order, no sharing */
static void sreplay(const Board *b, uint32_t S, uint8_t bit) {
    RNODES++;
    if (!S) {
        int x = sfam_idx(b);
        if (x < 0) RBADEND++;
        else if (!RSEEN[x]) RSEEN[x] = 1, RQ[RQT++] = (uint32_t)x;
        return;
    }
    uint8_t *e = sget(b, S);
    if (!e) {
        RMISS++;
        return;
    }
    int first = !(e[7] & bit);
    if (!first) {
        if (bit == 2) return;
    } else e[7] |= bit, RLVL[__builtin_popcount(S)]++;
    for (int p = 0; p < 7; p++) {
        if (!(S >> p & 1)) continue;
        Board nb;
        int lines;
        if (e[p] == 255 || play(b, p, e[p] / 16, e[p] % 16, &nb, &lines) != OUT_PLAYED || !xwithin(&nb) || H > 20 ||
            (PINH >= 0 && pbf_holes(&nb) > PINH) || !pbf_zone_ok(p, e[p] / 16, e[p] % 16)) {
            RBAD++;
            continue;
        }
        if (RSIG && first && bit == 4) rcheck(b, S, p, &nb);
        sreplay(&nb, S & ~(1u << p), bit);
    }
}
static void slevels(const char *tag, const uint64_t *lv, uint64_t ends) {
    uint64_t st = 0, ed = 0;
    for (int k = 1; k < 8; k++) st += lv[k], ed += (uint64_t)k * lv[k];
    printf("%s states=%llu edges=%llu ends=%llu", tag, (unsigned long long)st, (unsigned long long)ed, (unsigned long long)ends);
    for (int k = 7; k >= 1; k--)
        if (lv[k] || k <= __builtin_popcount(KINDS)) printf(" L%d=%llu", k, (unsigned long long)lv[k]);
    printf(" L0=%llu\n", (unsigned long long)ends);
}
static int su128_cmp(const void *x, const void *y) {
    u128 a = *(const u128 *)x, b = *(const u128 *)y;
    return a < b ? -1 : a > b;
}
/* table slots by board, then kinds left; empty slots last */
static int sent_board_cmp(const void *x, const void *y) {
    const SEnt *a = x, *b = y;
    if (!a->flag || !b->flag) return (int)!a->flag - (int)!b->flag;
    uint64_t m = (1ull << 56) - 1, ah = a->hi & m, bh = b->hi & m;
    if (ah != bh) return ah < bh ? -1 : 1;
    if (a->lo != b->lo) return a->lo < b->lo ? -1 : 1;
    return (a->hi >> 56) < (b->hi >> 56) ? -1 : (a->hi >> 56) > (b->hi >> 56);
}
static int ssave(const char *dir, uint64_t uh, uint64_t fcur) {
    char fp[4200], tp[4300];
    snprintf(fp, sizeof fp, "%s/share.state", dir), snprintf(tp, sizeof tp, "%s.tmp", fp);
    FILE *f = fopen(tp, "wb");
    if (!f) return 0;
    uint64_t na = ((uint64_t)PN + 63) / 64;
    /* PRUNE_INHOLES=K or PRUNE_ZONES=MASK: another magic (older binaries refuse it) and K + 1 | MASK << 32
     * in the last word */
    uint64_t hd[12] = {PINH >= 0 || PZONES ? 0x53484152453156ull : 0x53484152453155ull, uh, (uint64_t)H, KINDS, (uint64_t)SSTRAT,
                       (uint64_t)SBFS, SQH, SQT, fcur, SGN, SON, (uint64_t)(PINH + 1) | (uint64_t)PZONES << 32};
    int ok = fwrite(hd, 8, 12, f) == 12 && fwrite(SQ, 4, SQT, f) == SQT && fwrite(SSEEN, 8, na, f) == na && fwrite(SENDW, 8, na, f) == na;
    for (uint64_t i = 0; i < SGCAP && ok; i++)
        if (SG[i].flag) ok = fwrite(&SG[i], sizeof(SEnt), 1, f) == 1;
    for (uint64_t i = 0; i < SOCAP && ok; i++)
        if (SO[i].flag) ok = fwrite(&SO[i], sizeof(SBig), 1, f) == 1;
    ok &= fclose(f) == 0;
    if (ok && RSIG) { /* DIR/rules.state first: share.state is the commit point */
        char rp[4200], rtp[4300];
        snprintf(rp, sizeof rp, "%s/rules.state", dir), snprintf(rtp, sizeof rtp, "%s.tmp", rp);
        FILE *g = fopen(rtp, "wb");
        uint64_t rh[8] = {0x52554C4553ull, (uint64_t)RSIG, (uint64_t)RWIN, RTN, RHIT, RNEW, RCONF, RDEC};
        ok = g && fwrite(rh, 8, 8, g) == 8;
        for (uint64_t i = 0; i < RTCAP && ok; i++)
            if (RT[i].flag) ok = fwrite(&RT[i], sizeof(REnt), 1, g) == 1;
        if (g) ok &= fclose(g) == 0;
        ok = ok && rename(rtp, rp) == 0;
    }
    return ok && rename(tp, fp) == 0;
}
static int rload(const char *dir) {
    char rp[4200];
    snprintf(rp, sizeof rp, "%s/rules.state", dir);
    FILE *g = fopen(rp, "rb");
    uint64_t rh[8];
    if (!g || fread(rh, 8, 8, g) != 8 || rh[0] != 0x52554C4553ull || rh[1] != (uint64_t)RSIG || rh[2] != (uint64_t)RWIN) {
        if (g) fclose(g);
        return fprintf(stderr, "share: %s is missing or does not match SHARE_RULE\n", rp), 0;
    }
    uint64_t n = rh[3];
    RHIT = rh[4], RNEW = rh[5], RCONF = rh[6], RDEC = rh[7];
    while (n * 10 > RTCAP * 7) RTCAP *= 2;
    free(RT), RT = calloc(RTCAP, sizeof(REnt)), RTN = 0;
    int ok = RT != NULL;
    for (uint64_t i = 0; i < n && ok; i++) {
        REnt e;
        ok = fread(&e, sizeof e, 1, g) == 1;
        if (ok) rins(RT, RTCAP, &e), RTN++;
    }
    fclose(g);
    return ok;
}
static int sload(const char *dir, uint64_t uh, uint64_t *fcur) {
    char fp[4200];
    snprintf(fp, sizeof fp, "%s/share.state", dir);
    FILE *f = fopen(fp, "rb");
    if (!f) return 0;
    uint64_t na = ((uint64_t)PN + 63) / 64, hd[12];
    int ok = fread(hd, 8, 12, f) == 12 && hd[0] == (PINH >= 0 || PZONES ? 0x53484152453156ull : 0x53484152453155ull) && hd[1] == uh &&
             hd[2] == (uint64_t)H && hd[3] == KINDS && hd[4] == (uint64_t)SSTRAT && hd[5] == (uint64_t)SBFS && hd[7] <= PNL &&
             hd[11] == ((uint64_t)(PINH + 1) | (uint64_t)PZONES << 32);
    if (!ok) return fclose(f), fprintf(stderr, "share: %s does not match this family and options\n", fp), -1;
    SQH = hd[6], SQT = hd[7], *fcur = hd[8];
    uint64_t ng = hd[9], no = hd[10];
    ok = fread(SQ, 4, SQT, f) == SQT && fread(SSEEN, 8, na, f) == na && fread(SENDW, 8, na, f) == na;
    uint64_t nc = SGCAP;
    while (ng * 10 > nc * 7) nc *= 2;
    if (nc != SGCAP) free(SG), SG = calloc(nc, sizeof(SEnt)), SGCAP = nc;
    for (uint64_t i = 0; i < ng && ok; i++) {
        SEnt e;
        ok = fread(&e, sizeof e, 1, f) == 1;
        if (ok) sins_small(SG, SGCAP, &e), SGN++, SLVL[__builtin_popcount((uint32_t)(e.hi >> 56))]++;
    }
    for (uint64_t i = 0; i < no && ok; i++) {
        SBig g;
        ok = fread(&g, sizeof g, 1, f) == 1;
        if (ok) {
            Board b = g.b;
            sput(&b, g.S, g.mv), SLVL[__builtin_popcount(g.S)]++;
        }
    }
    fclose(f);
    if (!ok) return fprintf(stderr, "share: %s is truncated\n", fp), -1;
    if (RSIG && !rload(dir)) return -1;
    for (uint64_t w = 0; w < na; w++) SENDN += (uint64_t)__builtin_popcountll(SENDW[w]);
    return 1;
}
/* ---- diagrams (SHARE_DIAG=1, after a successful replay; a measurement, nothing here is a proof)
 * The certificate written as sets of boards. For every set U of kinds used (S = KINDS minus U
 * left): L_U = the boards of the table with kinds left S, and L of the full U = the end boards the
 * moves of the one-kind states reach; P(U, p, m) = the part of L_U on which kind p plays m. Each
 * set is a reduced ordered decision diagram, built bottom-up from its sorted boards and hash-consed
 * level by level in one table per pass: one level per column in an order (SHARE_DIAG_ORDER, a
 * comma list of lr, rl, co (centre out: 4 5 3 6 2 7 1 8 0 9) or ten digits; default lr,rl,co), the
 * symbol the whole column word (height and holes); or (SHARE_DIAG_ROWS=1, L sets only) one level
 * per row, bottom up and top down, the symbol the row's ten cells. A set's size is the number of
 * distinct nodes of its own diagram (the accept terminal not counted); each pass also prints the
 * size of the shared forest of all its sets. SHARE_DIAG_CHECK=1 (left-to-right order) expands every
 * P diagram to boards, checks each lies in the L_U diagram with the stored move m for p and that the
 * parts over m cover L_U exactly once, plays m with `play` and checks the child against the
 * L_{U+p} diagram and the sorted list (and, at the last kind, the family). */
typedef struct { uint32_t c[10]; uint8_t S, mv[7]; } DRec; /* c in the current column order */
typedef struct { uint64_t off, h; uint32_t cnt, stamp; uint8_t lev; } DNode;
static DRec *DR;
static uint64_t DRN;
static int DMODE, DK = 10, DPERM[10]; /* DMODE 0 columns (DR.c already permuted), 1 rows bottom up, 2 rows top down */
static DNode *DN;
static uint64_t DNN, DNCAP, *DE, DEN, DECAP, DHCAP;
static uint32_t *DHT, DSTAMP;
static uint64_t DARCS; /* arcs (edges) of the nodes counted by dbuild, the accept arcs included */
static uint64_t *DGF;
static uint32_t *DGC;
static uint8_t *DGL;
static size_t DBUDGET;
static int DFULL;
static inline uint32_t dsym(const DRec *r, int k) {
    if (DMODE == 0) return r->c[k];
    int row = DMODE == 1 ? k : 19 - k;
    uint32_t s = 0;
    for (int j = 0; j < 10; j++) s |= (r->c[DPERM[j]] >> row & 1u) << j;
    return s;
}
static int dcmp_rows(const DRec *a, const DRec *b) {
    for (int k = 0; k < DK; k++) {
        uint32_t x = dsym(a, k), y = dsym(b, k);
        if (x != y) return x < y ? -1 : 1;
    }
    return 0;
}
static int drec_cmp(const void *x, const void *y) {
    const DRec *a = x, *b = y;
    if (a->S != b->S) return a->S < b->S ? -1 : 1;
    return dcmp_rows(a, b);
}
static size_t dbytes(void) { return DNCAP * sizeof(DNode) + DECAP * 8 + DHCAP * 4; }
static void dreset(void) {
    free(DN), free(DE), free(DHT);
    DNCAP = 1u << 16, DECAP = 1u << 18, DHCAP = 1u << 17;
    DN = calloc(DNCAP, sizeof(DNode)), DE = malloc(DECAP * 8), DHT = calloc(DHCAP, 4);
    if (!DN || !DE || !DHT) fprintf(stderr, "diag: out of memory\n"), exit(4);
    DNN = 1, DEN = 0; /* node 0: the accept terminal */
}
static int dgrow_ok(size_t extra) {
    if (dbytes() + extra > DBUDGET) return DFULL = 1, 0;
    return 1;
}
/* the node (lev, edges DE[base .. base+cnt)); the edges are dropped from the pool if it exists */
static uint32_t dintern(uint8_t lev, uint64_t base, uint32_t cnt) {
    uint64_t h = 0x9E3779B97F4A7C15ull * (lev + 1) ^ cnt;
    for (uint32_t i = 0; i < cnt; i++) h = (h ^ DE[base + i]) * 0xBF58476D1CE4E5B9ull, h ^= h >> 29;
    uint64_t s = h & (DHCAP - 1);
    while (DHT[s]) {
        DNode *n = &DN[DHT[s]];
        if (n->h == h && n->lev == lev && n->cnt == cnt && !memcmp(&DE[n->off], &DE[base], cnt * 8ull)) {
            DEN = base;
            return DHT[s];
        }
        s = (s + 1) & (DHCAP - 1);
    }
    if (DNN == DNCAP) {
        if (!dgrow_ok(DNCAP * sizeof(DNode))) return 0;
        DN = realloc(DN, 2 * DNCAP * sizeof(DNode)), DNCAP *= 2;
        if (!DN) fprintf(stderr, "diag: out of memory\n"), exit(4);
    }
    uint32_t id = (uint32_t)DNN++;
    DN[id] = (DNode){base, h, cnt, 0, lev};
    DHT[s] = id;
    if (DNN * 10 > DHCAP * 7) {
        if (!dgrow_ok(DHCAP * 4)) return id;
        free(DHT), DHCAP *= 2, DHT = calloc(DHCAP, 4);
        if (!DHT) fprintf(stderr, "diag: out of memory\n"), exit(4);
        for (uint32_t i = 1; i < DNN; i++) {
            uint64_t t = DN[i].h & (DHCAP - 1);
            while (DHT[t]) t = (t + 1) & (DHCAP - 1);
            DHT[t] = i;
        }
    }
    return id;
}
static int dpush(uint64_t e) {
    if (DEN == DECAP) {
        if (!dgrow_ok(DECAP * 8)) return 0;
        DE = realloc(DE, 2 * DECAP * 8), DECAP *= 2;
        if (!DE) fprintf(stderr, "diag: out of memory\n"), exit(4);
    }
    DE[DEN++] = e;
    return 1;
}
/* the diagram of the distinct sorted rows R[0..n); returns its root and adds its own node count */
static uint32_t dbuild(DRec **R, uint64_t n, uint64_t *cnt) {
    if (!n || DFULL) return 0;
    DSTAMP++;
    for (uint64_t i = 0; i < n; i++) {
        int l = 0;
        if (i)
            while (l < DK && dsym(R[i - 1], l) == dsym(R[i], l)) l++;
        DGF[i] = i, DGC[i] = 0, DGL[i] = (uint8_t)l;
    }
    uint64_t ng = n;
    for (int d = DK - 1; d >= 0; d--) {
        uint64_t nn = 0;
        for (uint64_t g = 0; g < ng;) {
            uint64_t h = g + 1;
            while (h < ng && DGL[h] >= d) h++;
            uint64_t base = DEN;
            for (uint64_t x = g; x < h; x++)
                if (!dpush((uint64_t)dsym(R[DGF[x]], d) << 32 | DGC[x])) return 0;
            uint32_t id = dintern((uint8_t)d, base, (uint32_t)(h - g));
            if (DFULL) return 0;
            if (DN[id].stamp != DSTAMP) DN[id].stamp = DSTAMP, ++*cnt, DARCS += DN[id].cnt;
            DGF[nn] = DGF[g], DGC[nn] = id, DGL[nn] = DGL[g], nn++;
            g = h;
        }
        ng = nn;
    }
    return DGC[0];
}
static int dmember(uint32_t root, const DRec *r) {
    uint32_t v = root;
    if (!v) return 0;
    for (int k = 0; k < DK; k++) {
        const DNode *n = &DN[v];
        uint32_t s = dsym(r, k), lo = 0, hi = n->cnt;
        while (lo < hi) {
            uint32_t m = (lo + hi) / 2;
            if ((uint32_t)(DE[n->off + m] >> 32) < s) lo = m + 1;
            else hi = m;
        }
        if (lo == n->cnt || (uint32_t)(DE[n->off + lo] >> 32) != s) return 0;
        v = (uint32_t)DE[n->off + lo];
    }
    return v == 0;
}
static void dpermute(const int *perm) { /* DR.c from the order DPERM to the order perm */
    for (uint64_t i = 0; i < DRN; i++) {
        uint32_t c[10];
        for (int k = 0; k < 10; k++) c[DPERM[k]] = DR[i].c[k];
        for (int k = 0; k < 10; k++) DR[i].c[k] = c[perm[k]];
    }
    memcpy(DPERM, perm, sizeof DPERM);
}
static uint64_t drange(uint32_t S, uint64_t *end) { /* DR sorted: the rows with kinds left S */
    uint64_t lo = 0, hi = DRN;
    while (lo < hi) {
        uint64_t m = (lo + hi) / 2;
        if (DR[m].S < S) lo = m + 1;
        else hi = m;
    }
    uint64_t e = lo;
    while (e < DRN && DR[e].S == S) e++;
    *end = e;
    return lo;
}
static int64_t dfind(uint64_t a, uint64_t b, const DRec *r) { /* r's index among DR[a..b) (same S, sorted), or -1 */
    while (a < b) {
        uint64_t m = (a + b) / 2;
        int c = dcmp_rows(&DR[m], r);
        if (!c) return (int64_t)m;
        if (c < 0) a = m + 1;
        else b = m;
    }
    return -1;
}
/* the boards of diagram v below level k (prefix in cur), each passed to fn */
static DRec DXCUR;
static void dexpand(uint32_t v, int k, void (*fn)(const DRec *)) {
    if (k == DK) {
        fn(&DXCUR);
        return;
    }
    const DNode *n = &DN[v];
    for (uint32_t i = 0; i < n->cnt; i++) DXCUR.c[k] = (uint32_t)(DE[n->off + i] >> 32), dexpand((uint32_t)DE[n->off + i], k + 1, fn);
}
static uint32_t DXROOT[128];
static uint64_t DXS, DXP, DXM, DXA, DXB, DXN, DXIN, DXMV, DXDUP, DXPLAY, DXTGT, DXARR, DXFAM;
static uint8_t *DXMARK;
static void dxvisit(const DRec *r) {
    DXN++;
    int64_t i = dfind(DXA, DXB, r);
    if (i >= 0 && dmember(DXROOT[DXS], r)) DXIN++;
    if (i < 0) return;
    DXMV += DR[i].mv[DXP] == DXM;
    if (DXMARK[i - (int64_t)DXA]) DXDUP++;
    DXMARK[i - (int64_t)DXA] = 1;
    Board b, nb;
    for (int k = 0; k < 10; k++) b.c[DPERM[k]] = r->c[k];
    int lines;
    if (play(&b, (int)DXP, (int)DXM / 16, (int)DXM % 16, &nb, &lines) != OUT_PLAYED || !xwithin(&nb)) return;
    DXPLAY++;
    DRec t;
    memset(&t, 0, sizeof t);
    uint32_t S2 = (uint32_t)DXS & ~(1u << DXP);
    for (int k = 0; k < 10; k++) t.c[k] = nb.c[DPERM[k]];
    t.S = (uint8_t)S2;
    DXTGT += dmember(DXROOT[S2], &t);
    uint64_t e2, a2 = drange(S2, &e2);
    DXARR += dfind(a2, e2, &t) >= 0;
    if (!S2) DXFAM += plive_idx(&nb) >= 0;
}
static void sdiagram(void) {
    double t0 = now_s();
    const char *e;
    int nk = __builtin_popcount(KINDS);
    DBUDGET = MEMCAP / 2;
    uint64_t cap = SGN + SON + 1;
    for (int k = 0; k < 10; k++) DPERM[k] = k;
    DR = malloc(cap * 2 * sizeof(DRec)); /* the table states, then the end boards */
    if (!DR) return (void)printf("DIAG_FULL records\n");
    for (uint64_t i = 0; i < SGCAP + SOCAP; i++) {
        DRec r;
        memset(&r, 0, sizeof r);
        if (i < SGCAP) {
            if (!SG[i].flag) continue;
            u128 x = (u128)SG[i].hi << 64 | SG[i].lo;
            for (int k = 0; k < 10; k++) r.c[k] = (uint32_t)(x >> (12 * k)) & 4095u;
            r.S = (uint8_t)(SG[i].hi >> 56), memcpy(r.mv, SG[i].mv, 7);
        } else {
            if (!SO[i - SGCAP].flag) continue;
            memcpy(r.c, SO[i - SGCAP].b.c, 40), r.S = (uint8_t)SO[i - SGCAP].S, memcpy(r.mv, SO[i - SGCAP].mv, 7);
        }
        DR[DRN++] = r;
    }
    uint64_t nt = DRN;
    for (uint64_t i = 0; i < nt; i++) {
        if (__builtin_popcount(DR[i].S) != 1) continue;
        int p = __builtin_ctz(DR[i].S), lines;
        Board b, nb;
        memcpy(b.c, DR[i].c, 40);
        if (play(&b, p, DR[i].mv[p] / 16, DR[i].mv[p] % 16, &nb, &lines) != OUT_PLAYED) continue;
        DRec r;
        memset(&r, 0, sizeof r);
        memcpy(r.c, nb.c, 40), memset(r.mv, 255, 7);
        DR[DRN++] = r;
    }
    DMODE = 0, DK = 10;
    qsort(DR, DRN, sizeof(DRec), drec_cmp);
    { /* the end boards: distinct */
        uint64_t m = 0;
        for (uint64_t i = 0; i < DRN; i++)
            if (!m || drec_cmp(&DR[m - 1], &DR[i])) DR[m++] = DR[i];
        DRN = m;
    }
    uint64_t mx = 0;
    for (uint64_t i = 0, j; i < DRN; i = j) {
        for (j = i; j < DRN && DR[j].S == DR[i].S;) j++;
        mx = j - i > mx ? j - i : mx;
    }
    DGF = malloc((mx + 1) * 8), DGC = malloc((mx + 1) * 4), DGL = malloc(mx + 1);
    DRec **PR = malloc((mx + 1) * sizeof(DRec *)), **PB = malloc((mx + 1) * sizeof(DRec *));
    if (!DGF || !DGC || !DGL || !PR || !PB) return (void)printf("DIAG_FULL work arrays\n");
    printf("DIAG records=%llu (table states %llu, end boards %llu) largest_set=%llu secs=%.1f\n", (unsigned long long)DRN,
           (unsigned long long)nt, (unsigned long long)(DRN - nt), (unsigned long long)mx, now_s() - t0);
    char ords[256];
    snprintf(ords, sizeof ords, "%s", (e = getenv("SHARE_DIAG_ORDER")) && *e ? e : "lr,rl,co");
    for (char *tok = strtok(ords, ","); tok; tok = strtok(NULL, ",")) {
        int perm[10];
        if (!strcmp(tok, "lr"))
            for (int k = 0; k < 10; k++) perm[k] = k;
        else if (!strcmp(tok, "rl"))
            for (int k = 0; k < 10; k++) perm[k] = 9 - k;
        else if (!strcmp(tok, "co")) {
            static const int co[10] = {4, 5, 3, 6, 2, 7, 1, 8, 0, 9};
            memcpy(perm, co, sizeof perm);
        } else if (strlen(tok) == 10) {
            int seen = 0;
            for (int k = 0; k < 10; k++) perm[k] = tok[k] - '0', seen |= (perm[k] >= 0 && perm[k] <= 9) << perm[k];
            if (seen != 1023) return (void)printf("DIAG bad order %s\n", tok);
        } else return (void)printf("DIAG bad order %s\n", tok);
        double t1 = now_s();
        DMODE = 0, DK = 10;
        dpermute(perm);
        qsort(DR, DRN, sizeof(DRec), drec_cmp);
        uint64_t ns[8] = {0}, ne[8] = {0}, dl[8] = {0}, dc[8] = {0}, np[8] = {0}, sh_l, sh_c;
        dreset(), DFULL = 0, DARCS = 0;
        for (uint64_t i = 0, j; i < DRN; i = j) {
            for (j = i; j < DRN && DR[j].S == DR[i].S;) j++;
            int dep = nk - __builtin_popcount(DR[i].S);
            for (uint64_t x = i; x < j; x++) PR[x - i] = &DR[x];
            ns[dep] += j - i, ne[dep] += (j - i) * (uint64_t)(nk - dep);
            dbuild(PR, j - i, &dl[dep]);
        }
        sh_l = DNN - 1;
        uint64_t arcs_l = DARCS;
        DARCS = 0;
        dreset();
        for (uint64_t i = 0, j; i < DRN && !DFULL; i = j) {
            for (j = i; j < DRN && DR[j].S == DR[i].S;) j++;
            int dep = nk - __builtin_popcount(DR[i].S);
            for (int p = 0; p < 7; p++) {
                if (!(DR[i].S >> p & 1)) continue;
                uint64_t c[257] = {0};
                for (uint64_t x = i; x < j; x++) c[DR[x].mv[p] + 1]++;
                for (int m = 0; m < 256; m++) c[m + 1] += c[m];
                for (uint64_t x = i; x < j; x++) PB[c[DR[x].mv[p]]++] = &DR[x]; /* stable: each part stays sorted */
                for (uint64_t a = 0, b; a < j - i; a = b) {
                    for (b = a; b < j - i && PB[b]->mv[p] == PB[a]->mv[p];) b++;
                    np[dep]++;
                    dbuild(PB + a, b - a, &dc[dep]);
                }
            }
        }
        sh_c = DNN - 1;
        if (DFULL) {
            printf("DIAG_FULL order=%s (diagram tables passed -M/2)\n", tok);
            continue;
        }
        uint64_t S0 = 0, E0 = 0, L0 = 0, C0 = 0, P0 = 0;
        for (int d = 0; d <= nk; d++) {
            printf("DIAG_DEPTH order=%s used=%d N_states=%llu N_edges=%llu D_sets=%llu D_cert=%llu parts=%llu states_per_node=%.2f "
                   "edges_per_node=%.2f\n",
                   tok, d, (unsigned long long)ns[d], (unsigned long long)ne[d], (unsigned long long)dl[d], (unsigned long long)dc[d],
                   (unsigned long long)np[d], dl[d] ? (double)ns[d] / dl[d] : 0.0, dc[d] ? (double)ne[d] / dc[d] : 0.0);
            S0 += ns[d], E0 += ne[d], L0 += dl[d], C0 += dc[d], P0 += np[d];
        }
        printf("DIAG_TOTAL order=%s N_states=%llu (table %llu + ends %llu) N_edges=%llu D_sets=%llu D_cert=%llu parts=%llu "
               "N_states/D_sets=%.2f N_edges/D_cert=%.2f shared_sets=%llu shared_cert=%llu N_edges/shared_cert=%.2f arcs_sets=%llu "
               "arcs_cert=%llu secs=%.1f\n",
               tok, (unsigned long long)S0, (unsigned long long)(S0 - ns[nk]), (unsigned long long)ns[nk], (unsigned long long)E0,
               (unsigned long long)L0, (unsigned long long)C0, (unsigned long long)P0, L0 ? (double)S0 / L0 : 0.0,
               C0 ? (double)E0 / C0 : 0.0, (unsigned long long)sh_l, (unsigned long long)sh_c, sh_c ? (double)E0 / sh_c : 0.0,
               (unsigned long long)arcs_l, (unsigned long long)DARCS, now_s() - t1);
    }
    if ((e = getenv("SHARE_DIAG_ROWS")) && atoi(e)) {
        static const int id[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        dpermute(id);
        for (DMODE = 1; DMODE <= 2; DMODE++) {
            double t1 = now_s();
            DK = 20;
            qsort(DR, DRN, sizeof(DRec), drec_cmp);
            uint64_t ns[8] = {0}, dl[8] = {0}, S0 = 0, L0 = 0;
            dreset(), DFULL = 0;
            for (uint64_t i = 0, j; i < DRN; i = j) {
                for (j = i; j < DRN && DR[j].S == DR[i].S;) j++;
                int dep = nk - __builtin_popcount(DR[i].S);
                for (uint64_t x = i; x < j; x++) PR[x - i] = &DR[x];
                ns[dep] += j - i;
                dbuild(PR, j - i, &dl[dep]);
            }
            for (int d = 0; d <= nk; d++) S0 += ns[d], L0 += dl[d];
            printf("DIAG_ROWS order=%s N_states=%llu D_sets=%llu N_states/D_sets=%.2f shared_sets=%llu%s secs=%.1f per_depth", DMODE == 1 ? "bottom_up" : "top_down",
                   (unsigned long long)S0, (unsigned long long)L0, L0 ? (double)S0 / L0 : 0.0, (unsigned long long)(DNN - 1),
                   DFULL ? " FULL" : "", now_s() - t1);
            for (int d = 0; d <= nk; d++) printf(" %d:%llu/%llu", d, (unsigned long long)ns[d], (unsigned long long)dl[d]);
            printf("\n");
        }
        DMODE = 0, DK = 10;
    }
    if ((e = getenv("SHARE_DIAG_CHECK")) && atoi(e)) {
        double t1 = now_s();
        static const int id[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        DMODE = 0, DK = 10;
        dpermute(id);
        qsort(DR, DRN, sizeof(DRec), drec_cmp);
        dreset(), DFULL = 0;
        uint64_t junk = 0, sets = 0, parts = 0, bad_cover = 0, rows = 0;
        memset(DXROOT, 0, sizeof DXROOT);
        for (uint64_t i = 0, j; i < DRN; i = j) {
            for (j = i; j < DRN && DR[j].S == DR[i].S;) j++;
            for (uint64_t x = i; x < j; x++) PR[x - i] = &DR[x];
            DXROOT[DR[i].S] = dbuild(PR, j - i, &junk), sets++;
        }
        uint64_t lsize = DNN; /* the P diagrams go after the L diagrams in the same table */
        DXMARK = malloc(mx + 1);
        DXN = DXIN = DXMV = DXDUP = DXPLAY = DXTGT = DXARR = DXFAM = 0;
        uint64_t ends_checked = 0;
        for (uint64_t i = 0, j; i < DRN && !DFULL; i = j) {
            for (j = i; j < DRN && DR[j].S == DR[i].S;) j++;
            DXS = DR[i].S, DXA = i, DXB = j;
            for (int p = 0; p < 7; p++) {
                if (!(DR[i].S >> p & 1)) continue;
                memset(DXMARK, 0, j - i), DXP = (uint64_t)p, rows += j - i;
                if (!(DR[i].S & ~(1u << p))) ends_checked += j - i;
                uint64_t c[257] = {0};
                for (uint64_t x = i; x < j; x++) c[DR[x].mv[p] + 1]++;
                for (int m = 0; m < 256; m++) c[m + 1] += c[m];
                for (uint64_t x = i; x < j; x++) PB[c[DR[x].mv[p]]++] = &DR[x];
                for (uint64_t a = 0, b; a < j - i; a = b) {
                    for (b = a; b < j - i && PB[b]->mv[p] == PB[a]->mv[p];) b++;
                    DXM = PB[a]->mv[p], parts++;
                    uint32_t r = dbuild(PB + a, b - a, &junk);
                    if (!DFULL) dexpand(r, 0, dxvisit);
                }
                for (uint64_t x = 0; x < j - i; x++) bad_cover += !DXMARK[x];
            }
        }
        printf("DIAG_CHECK order=lr L_sets=%llu parts=%llu L_nodes=%llu P_nodes=%llu rows=%llu expanded=%llu in_L=%llu stored_move=%llu "
               "duplicates=%llu uncovered=%llu played=%llu child_in_L_diagram=%llu child_in_list=%llu last_kind_rows=%llu "
               "last_kind_in_family=%llu secs=%.1f %s\n",
               (unsigned long long)sets, (unsigned long long)parts, (unsigned long long)(lsize - 1), (unsigned long long)(DNN - lsize),
               (unsigned long long)rows, (unsigned long long)DXN, (unsigned long long)DXIN, (unsigned long long)DXMV,
               (unsigned long long)DXDUP, (unsigned long long)bad_cover, (unsigned long long)DXPLAY, (unsigned long long)DXTGT,
               (unsigned long long)DXARR, (unsigned long long)ends_checked, (unsigned long long)DXFAM, now_s() - t1,
               !DFULL && DXN == rows && DXIN == rows && DXMV == rows && !DXDUP && !bad_cover && DXPLAY == rows && DXTGT == rows &&
                       DXARR == rows && DXFAM == ends_checked
                   ? "DIAG_CHECK_OK"
                   : "DIAG_CHECK_FAIL");
        free(DXMARK);
    }
    free(DGF), free(DGC), free(DGL), free(PR), free(PB), free(DR), free(DN), free(DE), free(DHT);
    DR = NULL, DN = NULL, DE = NULL, DHT = NULL;
    printf("DIAG_DONE secs=%.1f\n", now_s() - t0);
}
static int share_mode(const char *dir, const char *fam) {
    double tl = now_s();
    const char *e;
    if ((e = getenv("SHARE_STRAT"))) SSTRAT = !strcmp(e, "first") ? 0 : !strcmp(e, "same") ? 2 : !strcmp(e, "low") ? 3 : 1;
    if ((e = getenv("SHARE_ORDER"))) SBFS = strcmp(e, "file") != 0;
    uint64_t limit = (e = getenv("SHARE_ROOTS")) ? strtoull(e, NULL, 0) : 0;
    if ((e = getenv("SHARE_RULE")) && *e) {
        for (int i = 1; i < 6; i++)
            if (!strcmp(e, RSN[i])) RSIG = i;
        if (!RSIG || SSTRAT == 0) return fprintf(stderr, "share: SHARE_RULE is a, an, b, c or k, with SHARE_STRAT reuse or same\n"), 2;
        if ((e = getenv("RULE_WIN"))) RWIN = atoi(e);
        if (RWIN < (RSIG == 3 ? 3 : 1) || RWIN > 7) return fprintf(stderr, "share: RULE_WIN is 3 to 7 (b) or 1 to 7 (k)\n"), 2;
        RTCAP = 1u << 20, RT = calloc(RTCAP, sizeof(REnt));
        if (!RT) return 4;
    }
    if (!pload_universe(fam)) return 2;
    uint64_t na = ((uint64_t)PN + 63) / 64;
    if (PSKY) {
        PALIVEW = malloc(na * 8), PSTATW = calloc(((uint64_t)PN + 31) / 32, 8);
        if (!PALIVEW || !PSTATW) return 4;
        memcpy(PALIVEW, PLISTW, na * 8);
    } else {
        PALIVE = malloc(PN ? PN : 1), PSTAT = calloc(PN ? PN : 1, 1);
        memset(PALIVE, 1, PN);
    }
    PTHREADS = 1, PMIRROR = 0;
    pthreads_init(SSTRAT != 0); /* the small memo of prune, except for first (which takes the memo's moves) */
    ST = &PTS[0];
    pbounds();
    plive_build();
    SSEEN = calloc(na, 8), SENDW = calloc(na, 8), SQ = malloc(((size_t)PNL + 1) * 4);
    SGCAP = 1u << 20, SG = calloc(SGCAP, sizeof(SEnt));
    if (!SSEEN || !SENDW || !SQ || !SG) return fprintf(stderr, "share: out of memory\n"), 4;
    char cmd[4300];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", dir);
    if (system(cmd) != 0) return 2;
    uint64_t uh = puniverse_hash(), fcur = 0;
    Board e0 = {{0}};
    int64_t root = plookup(&e0);
    int rs = sload(dir, uh, &fcur);
    if (rs < 0) return 2;
    if (SSTRAT == 2) sfl_build();
    static const char *SN[4] = {"first", "reuse", "same", "low"};
    printf("SHARE H=%d K=%u family=%u (%s) strat=%s order=%s roots_limit=%llu empty_in=%d load_secs=%.1f%s\n", H, KINDS, PNL, fam,
           SN[SSTRAT], SBFS ? "bfs" : "file", (unsigned long long)limit, root >= 0, now_s() - tl, rs ? " RESUMED" : "");
    if (PINH >= 0) printf("SHARE_INHOLES K=%d (every board after a placement has at most K holes; 0 = the flush game)\n", PINH);
    if (PZONES) printf("SHARE_ZONES mask=%u (no placement straddles a wall)\n", PZONES);
    if (!rs && SBFS && root >= 0) senqueue((uint64_t)root);
    int closure_done = !SBFS || root < 0 || rs;
    uint64_t target = limit && limit < PNL ? limit : PNL, step = target / 20 ? target / 20 : 1, next = (SQH / step + 1) * step;
    double tb = now_s();
    while (SQH < target) {
        if (SQH == SQT) {
            if (!closure_done) {
                closure_done = 1;
                slevels("SHARE_CLOSURE_BUILD", SLVL, SENDN);
                printf("SHARE_CLOSURE roots=%llu (a closed sub-family holding the empty board) secs=%.1f\n", (unsigned long long)SQH,
                       now_s() - tb);
            }
            fcur = pnext_alive(fcur);
            while (fcur < PN && pbit(SSEEN, fcur)) fcur = pnext_alive(fcur + 1);
            if (fcur >= PN) break;
            senqueue(fcur);
        }
        if (now_s() - T0 > WALL) atomic_store(&PSTOPF, 1);
        Board b;
        pboard(SQ[SQH], &b);
        int r = 0;
        if (!atomic_load(&PSTOPF)) {
            SPDEC++;
            r = pdecide(ST, &b, KINDS);
        }
        if (!atomic_load(&PSTOPF) && !r) {
            printf("SHARE_NOT_CLOSED a family board loses: ");
            xprint_board(stdout, &b);
            printf("\n");
            return 1;
        }
        if (atomic_load(&PSTOPF) || !sbuild(&b, KINDS)) {
            int ok = ssave(dir, uh, fcur);
            slevels("SHARE_CUT_LEVELS", SLVL, SENDN);
            printf("SHARE_CUT roots=%llu of %llu saved=%d secs=%.1f (rerun to continue; a cut proves nothing)\n",
                   (unsigned long long)SQH, (unsigned long long)target, ok, now_s() - T0);
            return 3;
        }
        if (SBAD) {
            printf("SHARE_FAIL internal: a chosen move did not win (root %llu)\n", (unsigned long long)SQH);
            return 4;
        }
        SQH++;
        if (SQH >= next || SQH == target) {
            uint64_t ed = 0;
            for (int k = 1; k < 8; k++) ed += (uint64_t)k * SLVL[k];
            printf("SHARE_PROGRESS roots=%llu frac=%.2f states=%llu edges=%llu edges_per_root=%.1f ends=%llu queued=%llu pdecide=%llu "
                   "memo_clears=%llu secs=%.1f\n",
                   (unsigned long long)SQH, (double)SQH / PNL, (unsigned long long)(SGN + SON), (unsigned long long)ed,
                   (double)ed / SQH, (unsigned long long)SENDN, (unsigned long long)(SQT - SQH), (unsigned long long)SPDEC,
                   (unsigned long long)ST->clears, now_s() - tb);
            if (RSIG)
                printf("RULE_PROGRESS rule=%s win=%d roots=%llu decisions=%llu signatures=%llu hits=%llu new=%llu conflicts=%llu "
                       "conflict_rate=%.4f\n",
                       RSN[RSIG], RWIN, (unsigned long long)SQH, (unsigned long long)RDEC, (unsigned long long)RTN,
                       (unsigned long long)RHIT, (unsigned long long)RNEW, (unsigned long long)RCONF, RDEC ? (double)RCONF / RDEC : 0.0);
            while (next <= SQH) next += step;
        }
    }
    int full = SQH == PNL;
    if (!full && (e = getenv("SHARE_SAVE")) && atoi(e)) /* a checkpoint: a later run with a larger SHARE_ROOTS continues */
        printf("SHARE_SAVED roots=%llu ok=%d\n", (unsigned long long)SQH, ssave(dir, uh, fcur));
    slevels("SHARE_BUILD", SLVL, SENDN);
    printf("SHARE_BUILT roots=%llu closed=%s overflow_states=%llu table_slots=%llu secs=%.1f\n", (unsigned long long)SQH,
           full ? "whole family" : "NO (a sample of roots: end boards need their own strategies)", (unsigned long long)SON,
           (unsigned long long)SGCAP, now_s() - tb);
    /* replay */
    double tr = now_s();
    {
        FILE *f = fopen(fam, "r");
        if (!f) return 2;
        uint64_t cap = 1u << 16;
        SFAM = malloc(cap * sizeof(Board));
        char line[512];
        while (fgets(line, sizeof line, f)) {
            Board b;
            if (line[0] == '#' || !xparse_board(line, &b)) continue;
            if (SFAMN == cap) SFAM = realloc(SFAM, (cap *= 2) * sizeof(Board));
            SFAM[SFAMN++] = b;
        }
        fclose(f);
        qsort(SFAM, SFAMN, sizeof(Board), pboard_cmp);
        uint64_t m = 0;
        for (uint64_t i = 0; i < SFAMN; i++)
            if (!m || pboard_cmp(&SFAM[m - 1], &SFAM[i])) SFAM[m++] = SFAM[i];
        SFAMN = m;
    }
    RQ = malloc((SFAMN + 1) * 4), RSEEN = calloc(SFAMN + 1, 1);
    int ei = sfam_idx(&e0);
    if (full && ei >= 0) { /* the closure from the empty board through the table */
        RSEEN[ei] = 1, RQ[RQT++] = (uint32_t)ei;
        while (RQH < RQT) sreplay(&SFAM[RQ[RQH++]], KINDS, 2);
        uint64_t ends = 0;
        for (uint64_t i = 0; i < SFAMN; i++) ends += RSEEN[i];
        slevels("SHARE_REPLAY_CLOSURE", RLVL, ends);
        printf("SHARE_REPLAY_CLOSURE roots=%llu missing=%llu bad_moves=%llu ends_outside=%llu\n", (unsigned long long)RQT,
               (unsigned long long)RMISS, (unsigned long long)RBAD, (unsigned long long)RBADEND);
    }
    memset(RLVL, 0, sizeof RLVL), memset(RSEEN, 0, SFAMN + 1), RQH = RQT = 0, RNODES = 0;
    uint64_t m0 = RMISS, b0 = RBAD, e0n = RBADEND;
    for (uint64_t j = 0; j < SQH; j++) { /* every root built, every order */
        Board b;
        pboard(SQ[j], &b);
        if (sfam_idx(&b) < 0) RBADEND++;
        sreplay(&b, KINDS, 4);
    }
    uint64_t ends = 0, unreached = 0;
    for (uint64_t i = 0; i < SFAMN; i++) ends += RSEEN[i];
    for (uint64_t i = 0; i < SGCAP; i++) unreached += SG[i].flag && !(SG[i].flag & 4);
    for (uint64_t i = 0; i < SOCAP; i++) unreached += SO[i].flag && !(SO[i].flag & 4);
    slevels("SHARE_REPLAY", RLVL, ends);
    int same = 1;
    for (int k = 1; k < 8; k++) same &= RLVL[k] == SLVL[k];
    uint64_t miss = RMISS - m0, bad = RBAD - b0, bend = RBADEND - e0n;
    int ok = !miss && !bad && !bend && !unreached && same;
    printf("SHARE_REPLAY roots=%llu order_nodes=%llu missing=%llu bad_moves=%llu ends_outside=%llu unreached_states=%llu "
           "counts_match=%d secs=%.1f %s\n",
           (unsigned long long)SQH, (unsigned long long)RNODES, (unsigned long long)miss, (unsigned long long)bad,
           (unsigned long long)bend, (unsigned long long)unreached, same, now_s() - tr, ok ? "REPLAY_OK" : "REPLAY_FAIL");
    if (RSIG) {
        uint64_t used = 0, conf = 0;
        for (uint64_t i = 0; i < RTCAP; i++) used += (RT[i].flag & 2) != 0, conf += (RT[i].flag & 4) != 0;
        uint64_t ed = RAGREE + RDIS + RNOSIG;
        printf("RULE_REPLAY rule=%s win=%d roots=%llu edges=%llu rule_moves=%llu exceptions=%llu no_signature=%llu signatures_used=%llu "
               "signatures_stored=%llu signatures_with_exception=%llu exception_rate=%.4f edges_per_signature=%.2f\n",
               RSN[RSIG], RWIN, (unsigned long long)SQH, (unsigned long long)ed, (unsigned long long)RAGREE, (unsigned long long)RDIS,
               (unsigned long long)RNOSIG, (unsigned long long)used, (unsigned long long)RTN, (unsigned long long)conf,
               ed ? (double)RDIS / ed : 0.0, used ? (double)ed / used : 0.0);
    }
    /* distinct mid-bag boards (0 < |S| < |MASK|) */
    {
        uint32_t nk = (uint32_t)__builtin_popcount(KINDS);
        u128 *v = malloc((SGN + 1) * sizeof(u128));
        uint64_t n = 0, d = 0;
        if (!v) return fprintf(stderr, "share: out of memory (boards)\n"), 4;
        for (uint64_t i = 0; i < SGCAP; i++) {
            if (!SG[i].flag) continue;
            uint32_t S = (uint32_t)(SG[i].hi >> 56);
            if (__builtin_popcount(S) < (int)nk) v[n++] = (u128)(SG[i].hi & ((1ull << 56) - 1)) << 64 | SG[i].lo;
        }
        qsort(v, n, sizeof(u128), su128_cmp);
        for (uint64_t i = 0; i < n; i++) d += !i || v[i] != v[i - 1];
        free(v);
        uint64_t big = 0;
        for (uint64_t i = 0; i < SOCAP; i++) big += SO[i].flag && __builtin_popcount(SO[i].S) < (int)nk;
        printf("SHARE_MIDBAG distinct_boards=%llu (states with 0 < kinds left < %u; plus %llu tall states not merged)\n",
               (unsigned long long)d, nk, (unsigned long long)big);
    }
    if ((e = getenv("SHARE_POSFREE")) && atoi(e)) { /* moves that do not depend on the other kinds left (sorts the table: last use) */
        qsort(SG, SGCAP, sizeof(SEnt), sent_board_cmp);
        uint64_t E = 0, Em = 0, Eu = 0, G = 0, Gm = 0, Gu = 0, D = 0, Eagree = 0;
        for (uint64_t i = 0; i < SGCAP && SG[i].flag;) {
            uint64_t j = i, bh = SG[i].hi & ((1ull << 56) - 1);
            while (j < SGCAP && SG[j].flag && SG[j].lo == SG[i].lo && (SG[j].hi & ((1ull << 56) - 1)) == bh) j++;
            for (int p = 0; p < 7; p++) {
                uint8_t mv[128];
                int n = 0, nd = 0, best = 0;
                for (uint64_t x = i; x < j; x++)
                    if ((SG[x].hi >> 56) >> p & 1) mv[n++] = SG[x].mv[p];
                if (!n) continue;
                int cnt[256] = {0};
                for (int x = 0; x < n; x++) nd += cnt[mv[x]]++ == 0, best = cnt[mv[x]] > best ? cnt[mv[x]] : best;
                E += (uint64_t)n, G++, D += (uint64_t)nd;
                if (n >= 2) Gm++, Em += (uint64_t)n, Eagree += (uint64_t)best, Gu += nd == 1, Eu += nd == 1 ? (uint64_t)n : 0;
            }
            i = j;
        }
        printf("SHARE_POSFREE edges=%llu board_kind_pairs=%llu distinct_board_kind_moves=%llu edges_per_distinct=%.3f "
               "pairs_with_2plus_sets=%llu their_edges=%llu pairs_all_same_move=%llu (%.4f) edges_in_those=%llu (%.4f) "
               "edges_matching_pair_majority=%llu (%.4f)\n",
               (unsigned long long)E, (unsigned long long)G, (unsigned long long)D, D ? (double)E / D : 0.0, (unsigned long long)Gm,
               (unsigned long long)Em, (unsigned long long)Gu, Gm ? (double)Gu / Gm : 0.0, (unsigned long long)Eu,
               Em ? (double)Eu / Em : 0.0, (unsigned long long)Eagree, Em ? (double)Eagree / Em : 0.0);
    }
    printf("SHARE_DONE family=%u roots=%llu edges_per_family_board=%.2f secs=%.1f\n", PNL, (unsigned long long)SQH,
           (double)(SLVL[1] + 2 * SLVL[2] + 3 * SLVL[3] + 4 * SLVL[4] + 5 * SLVL[5] + 6 * SLVL[6] + 7 * SLVL[7]) / (SQH ? SQH : 1),
           now_s() - T0);
    snprintf(cmd, sizeof cmd, "%s/share.state", dir);
    if (full) remove(cmd);
    if ((e = getenv("SHARE_DUMP")) && atoi(e)) { /* DIR/cert.txt: per state "S c0 .. c9 m0 .. m6" (move rot*16+col, 255 none) */
        snprintf(cmd, sizeof cmd, "%s/cert.txt", dir);
        FILE *f = fopen(cmd, "w");
        if (!f) return 2;
        for (uint64_t i = 0; i < SGCAP + SOCAP; i++) {
            Board b;
            uint32_t S;
            const uint8_t *mv;
            if (i < SGCAP) {
                if (!SG[i].flag) continue;
                u128 x = (u128)SG[i].hi << 64 | SG[i].lo;
                for (int k = 0; k < 10; k++) b.c[k] = (uint32_t)(x >> (12 * k)) & 4095u;
                S = (uint32_t)(SG[i].hi >> 56), mv = SG[i].mv;
            } else {
                if (!SO[i - SGCAP].flag) continue;
                b = SO[i - SGCAP].b, S = SO[i - SGCAP].S, mv = SO[i - SGCAP].mv;
            }
            fprintf(f, "%u ", S), xprint_board(f, &b);
            for (int p = 0; p < 7; p++) fprintf(f, " %u", mv[p]);
            fputc('\n', f);
        }
        if (fclose(f) != 0) return 2;
        printf("SHARE_DUMP %s\n", cmd);
    }
    if (ok && (e = getenv("SHARE_DIAG")) && atoi(e)) sdiagram();
    return ok ? 0 : 1;
}

/* ------------------------------------------------------------------ close: exact root-directed closure
 *
 *   symbolic close -H H -k MASK -u PRED [-b "c0 .. c9"] [-m count|worst|first] [-x 0|1|2] [-y 0|1] [-s SECONDS]
 *                  [-M GIB] [-v] -o DIR
 *
 * Grows, from one start board (default the empty board), a family of bag-boundary boards inside
 * a universe U given by a predicate (never enumerated), and ends with a closed family containing
 * the start board (and its table) or an exact proof that the start board lies in no closed
 * family inside U (that is, outside gfp(U)).
 * U (-u, a comma-separated conjunction): rows:B (height <= B), sky:B (no holes, every column
 * 2^h - 1 with h <= B), holes:K (at most K empty cells under a filled cell of their column),
 * cells:C (at most C cells), file:PATH (an explicit list, hashed). The cuts of `pbound` use
 * hmax = the least of B, sky B, H and the tallest file board, and the cell counts 0..min(C, 9 hmax)
 * (only counts of file boards with file:), a superset of the true heights and counts of U.
 * The start board must be in U.
 * Statuses of the FAM boards (index stable, canonical under the mirror): open (no strategy),
 * won (a one-bag strategy whose end list is kept, not the strategy), GOOD (won with every end
 * board GOOD or itself: GOOD is a closed subset of U, so GOOD lies in gfp(U) and never dies) and
 * dead (DEAD). A board enters DEAD only when the exact search (`cdecide`: every placement of
 * every kind of every reached state, early exit, memo over (board, kinds left), the sound
 * `pbound` cuts, as `pdecide`) shows that it has no one-bag strategy within H rows with every
 * end board in U and not in DEAD; by induction DEAD never meets gfp(U) (a board of gfp(U) has a
 * strategy into gfp(U), which is inside U minus DEAD). That memo lives for the whole run: a
 * losing state stays losing when DEAD grows; a winning state is used only while DEAD has not
 * changed since it was stored (a full table keeps the valid entries when they fit in half).
 * Deciding an open board i (`cdo`):
 *   tier A: an early-exit search into GOOD only; a win makes i GOOD at once;
 *   tier B: the exact search into U minus DEAD; a loss puts i in DEAD and reopens every won
 *     board whose end list contains it (a GOOD one would be an internal error);
 *   a win then takes a strategy by -m: first (default) the ladder: the least k such that an
 *     early-exit search into GOOD and the boards of U minus DEAD of class <= k wins, class =
 *     2 (cells / 10) + (any hole) (from the empty board the end boards of a bag hold 0, 10, 20 ..
 *     cells and the heavy ones nearly always die; at H = 4, kinds 103, 24% of the 10-cell FAM
 *     boards are in gfp(U) against 11 of 31k 20-cell ones); these searches reuse the losses of
 *     the tier B memo; count / worst: the `xsolve` DP into U minus DEAD with leaf cost 0 for GOOD
 *     and 4 cscore + rank (won 1, open 2, new 3) otherwise, summed (count) or maximised (worst),
 *     dropped above 3M states (then tier B's strategy is kept); at the last piece every search
 *     prefers GOOD, then won, then open boards, then the least cscore = 8 cells + 32 holes +
 *     height.
 *   End boards not in FAM join it as open; a win whose end boards are all GOOD makes i GOOD.
 * Order: every open board goes into a heap (least cscore first) and a stack (newest first);
 * each decision comes from the one that has used less time (best first closes, newest first
 * finds deaths early); the ladder runs only for best-first decisions (newest-first decisions
 * keep tier B's strategy). Only boards reachable from the start board through the end lists
 * are queued (recomputed when both are empty and every max(256, reach / 4) decisions).
 * gfp(FAM) (`cgfp`): whenever the won and GOOD boards double, their greatest fixed point is
 * computed by Jacobi rounds (incremental as prune); the survivors are a closed subset of U and
 * become GOOD. It is limited to a third of all the time and runs only when its estimate (linear
 * in the won boards, from the last complete run; a cut run counts double) fits in the wall time
 * left.
 * Ends: CLOSE_ROOT_OUT when the start board enters DEAD (exact); CLOSE_OK when no open board is
 * reachable (the start board GOOD, or every reachable board won): the reachable boards are a
 * closed family (CLOSE_GROWN); -x 2 (default) / 1 shrink it as extract -x does (from the start
 * board, grow again inside the family, each board taking the DP strategy into the family whose
 * end boards have the least rank; popularity / discovery order; repeat until a round keeps every
 * board); then every family board is decided again against the family and written to
 * DIR/table.txt (extract formats: R, E and L rows, each decision (board, kinds left) written
 * once), the boards to DIR/family.txt, and the independent verifier of `extract` replays the
 * table from every family board against every order of the bag with every placement within H
 * rows (VCAP); CLOSE_OK is printed only if it passes and every family board is in U. A -s cut
 * writes DIR/close.state (the FAM boards with statuses and end lists, so DEAD and GOOD too, and
 * the gfp(FAM) schedule; atomic rename), prints CLOSE_CUT and proves nothing; the same command
 * resumes it (the rule -m may differ). Shrinking and writing the table are not cut.
 * Mirror (-y 1, default; only when MASK is closed under left-right reflection with S <-> Z,
 * L <-> J, U is mirror closed and the engine check MIRROR_CHECK passes): a board and its
 * mirror image are one FAM/DEAD member (the smaller column-word vector is stored); family.txt
 * holds both images of every stored board and table.txt has rows for both, so the verifier
 * needs no mirror. Single-threaded (-t is ignored here); the default memory cap is 6 GiB.
 * Measured (H = 4): kinds 103 rows:4 closes (300-460 boards, 30-180 s of growth); kinds 127 and
 * 111 rows:4 did not reach the root in 42 minutes (142k / 1.03M dead); kinds 127 H = 8 rows:1
 * and H = 20 rows:2 are refuted at once. */

typedef struct {
    Board b;
    uint32_t gen, epoch, wgen;
    uint8_t S, win, mv[7], pad[3];
} KEnt; /* 64 bytes */
typedef struct {
    KEnt *m;
    uint64_t cap, capmax, n, resets;
    uint32_t gen, wgen;
} KMemo;

static int CMIR = 0, CRULE = 0; /* CRULE: 0 count, 1 worst, 2 first */
static int CUROWS, CUSKY, CUHOLES, CUCELLS, CUFILE, CUFHMAX;
static uint64_t CUFCELLS[4];
static BSet CUF;
static const char *CUSPEC;
static int CBH[6];            /* hmax of the target of tier 0 (FAM), 1 (U), 2 (final family), 5 (GOOD) */
static uint64_t CBC[6][4];    /* cell counts of the same */
static KMemo CMA, CMB;        /* tier A and the table (per decision), tier B (whole run) */
static uint32_t CEPOCH = 0;   /* bumped by every death */
static int CSTOP = 0;
static uint64_t CNST, CSTATES;

static int cu_load(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "cannot read %s\n", path);
        return 0;
    }
    bset_init(&CUF);
    CUFHMAX = 0;
    memset(CUFCELLS, 0, sizeof CUFCELLS);
    char line[512];
    while (fgets(line, sizeof line, f)) {
        Board b;
        if (line[0] == '#' || line[0] == '\n') continue;
        if (!xparse_board(line, &b)) {
            fprintf(stderr, "%s: a line is not ten column words: %s", path, line);
            fclose(f);
            return 0;
        }
        bset_add(&CUF, &b);
        int h = xheight(&b), c = xcells(&b);
        if (h > CUFHMAX) CUFHMAX = h;
        if (c < 256) CUFCELLS[c >> 6] |= 1ull << (c & 63);
    }
    fclose(f);
    return 1;
}

static int cu_parse(const char *spec) {
    CUROWS = H, CUSKY = -1, CUHOLES = -1, CUCELLS = -1, CUFILE = 0;
    char buf[4096];
    if (strlen(spec) >= sizeof buf) return 0;
    snprintf(buf, sizeof buf, "%s", spec);
    char *save = NULL;
    for (char *t = strtok_r(buf, ",", &save); t; t = strtok_r(NULL, ",", &save)) {
        if (!strncmp(t, "file:", 5)) {
            if (CUFILE || !cu_load(t + 5)) return 0;
            CUFILE = 1;
            continue;
        }
        const char *c = strchr(t, ':');
        if (!c) return 0;
        char *e;
        long v = strtol(c + 1, &e, 10);
        if (*e || e == c + 1 || v < 0) return 0;
        if (!strncmp(t, "rows:", 5) && v <= 20) {
            if (v < CUROWS) CUROWS = (int)v;
        } else if (!strncmp(t, "sky:", 4) && v <= 20) {
            if (CUSKY < 0 || v < CUSKY) CUSKY = (int)v;
        } else if (!strncmp(t, "holes:", 6)) {
            if (CUHOLES < 0 || v < CUHOLES) CUHOLES = (int)v;
        } else if (!strncmp(t, "cells:", 6)) {
            if (CUCELLS < 0 || v < CUCELLS) CUCELLS = (int)v;
        } else return 0;
    }
    int hm = CUROWS;
    if (CUSKY >= 0 && CUSKY < hm) hm = CUSKY;
    if (CUFILE && CUFHMAX < hm) hm = CUFHMAX;
    int cm = 9 * hm;
    if (CUCELLS >= 0 && CUCELLS < cm) cm = CUCELLS;
    CBH[1] = hm;
    memset(CBC[1], 0, sizeof CBC[1]);
    for (int c = 0; c <= cm; c++)
        if (!CUFILE || (CUFCELLS[c >> 6] >> (c & 63) & 1)) CBC[1][c >> 6] |= 1ull << (c & 63);
    return 1;
}

/* membership in U (the predicate; within H rows is required separately by the search) */
static int cu_in(const Board *b) {
    uint32_t a = 0;
    int c = 0;
    for (int k = 0; k < 10; k++) a |= b->c[k], c += __builtin_popcount(b->c[k]);
    int h = height_of(a);
    if (h > CUROWS) return 0;
    if (CUCELLS >= 0 && c > CUCELLS) return 0;
    if (CUSKY >= 0) {
        if (h > CUSKY) return 0;
        for (int k = 0; k < 10; k++)
            if (b->c[k] & (b->c[k] + 1)) return 0;
    }
    if (CUHOLES >= 0) {
        int n = 0;
        for (int k = 0; k < 10; k++) n += height_of(b->c[k]) - __builtin_popcount(b->c[k]);
        if (n > CUHOLES) return 0;
    }
    if (CUFILE && bset_find(&CUF, b) < 0) return 0;
    return 1;
}

static inline Board ccanon(const Board *b) {
    if (!CMIR) return *b;
    Board m = pmirror(b);
    return pboard_cmp(&m, b) < 0 ? m : *b;
}

/* ---- the family: every board ever added (index stable), each open, won or dead */
#define CS_OPEN 0
#define CS_WON 1
#define CS_DEAD 2
#define CS_GOOD 3 /* won into GOOD boards only: inside a closed subset of U, so inside gfp(U) */
static BSet CF;
static uint8_t *CST;
static uint32_t **CEND, *CENDN, **CREV, *CREVN, *CREVC;
static uint32_t CFCAP;
/* the open boards to decide: a heap (best first: least cscore, then newest) and a stack
 * (newest first); with CORDER 2 (default) every board goes into both and each decision is
 * taken from the order that has used less time so far (best first closes, newest first finds
 * deaths early); CORDER 1 heap only, 0 stack only */
static uint64_t *CSTK, CSP, CSTKC;
static uint32_t *CDF;
static uint64_t CDN, CDFC;
static double CTBEST, CTDFS;
static int CLAST;
#ifndef CORDER
#define CORDER 2
#endif
static inline int cscore(const Board *b);
static BSet CFINAL; /* the final family (both mirror images), target of the table phase */

static void cstk_push(uint32_t i) {
    if (CORDER != 1) {
        if (CDN == CDFC) {
            CDFC = CDFC ? CDFC * 2 : 1u << 12;
            CDF = realloc(CDF, CDFC * 4);
            if (!CDF) cut("memory");
        }
        CDF[CDN++] = i;
    }
    if (CORDER == 0) return;
    if (CSP == CSTKC) {
        CSTKC = CSTKC ? CSTKC * 2 : 1u << 12;
        CSTK = realloc(CSTK, CSTKC * 8);
        if (!CSTK) cut("memory");
    }
    uint64_t j = CSP++;
    CSTK[j] = ((uint64_t)cscore(&CF.b[i]) << 32) | (0xFFFFFFFFu - i);
    while (j > 0 && CSTK[(j - 1) / 2] > CSTK[j]) {
        uint64_t x = CSTK[j];
        CSTK[j] = CSTK[(j - 1) / 2], CSTK[(j - 1) / 2] = x, j = (j - 1) / 2;
    }
}
static void cstk_clear(void) { CSP = CDN = 0; }
static int cstk_empty(void) { return CSP == 0 && CDN == 0; }
static uint32_t cstk_pop(void) {
    int heap = CORDER == 1 || (CORDER == 2 && CTBEST <= CTDFS);
    if (heap && !CSP) heap = 0;
    if (!heap && !CDN) heap = 1;
    CLAST = heap;
    if (!heap) return CDF[--CDN];
    uint64_t top = CSTK[0];
    CSTK[0] = CSTK[--CSP];
    for (uint64_t j = 0;;) {
        uint64_t l = 2 * j + 1, r = l + 1, m = j;
        if (l < CSP && CSTK[l] < CSTK[m]) m = l;
        if (r < CSP && CSTK[r] < CSTK[m]) m = r;
        if (m == j) break;
        uint64_t x = CSTK[j];
        CSTK[j] = CSTK[m], CSTK[m] = x, j = m;
    }
    return 0xFFFFFFFFu - (uint32_t)top;
}
static void cbits_add(int tier, const Board *b) {
    int h = xheight(b), c = xcells(b);
    if (h > CBH[tier]) CBH[tier] = h;
    if (c < 256) CBC[tier][c >> 6] |= 1ull << (c & 63);
}
static uint32_t cf_add(const Board *c, int *isnew) { /* c canonical; a new board is open */
    int64_t i = bset_find(&CF, c);
    *isnew = i < 0;
    if (i >= 0) return (uint32_t)i;
    bset_add(&CF, c);
    uint32_t n = CF.n - 1;
    if (CF.n > CFCAP) {
        uint32_t nc = CFCAP ? CFCAP * 2 : 1u << 12;
        CST = realloc(CST, nc), CEND = realloc(CEND, (size_t)nc * sizeof *CEND), CENDN = realloc(CENDN, (size_t)nc * 4);
        CREV = realloc(CREV, (size_t)nc * sizeof *CREV), CREVN = realloc(CREVN, (size_t)nc * 4);
        CREVC = realloc(CREVC, (size_t)nc * 4);
        if (!CST || !CEND || !CENDN || !CREV || !CREVN || !CREVC) cut("memory");
        CFCAP = nc;
    }
    CST[n] = CS_OPEN, CEND[n] = NULL, CENDN[n] = 0, CREV[n] = NULL, CREVN[n] = CREVC[n] = 0;
    cbits_add(0, c);
    return n;
}
static void crev_add(uint32_t e, uint32_t p) {
    if (CREVN[e] && CREV[e][CREVN[e] - 1] == p) return;
    if (CREVN[e] == CREVC[e]) {
        CREVC[e] = CREVC[e] ? CREVC[e] * 2 : 4;
        CREV[e] = realloc(CREV[e], (size_t)CREVC[e] * 4);
        if (!CREV[e]) cut("memory");
    }
    CREV[e][CREVN[e]++] = p;
}

/* ---- the memo: (board, kinds left) -> win/lose and the move per kind */
static void km_init(KMemo *t, double frac) {
    uint64_t share = (uint64_t)(frac * (double)MEMCAP), cm = 1u << 16;
    while (cm * 2 * sizeof(KEnt) <= share) cm *= 2;
    t->cap = 1u << 16, t->capmax = cm, t->n = 0, t->gen = 1, t->wgen = 0, t->resets = 0;
    t->m = aligned_alloc(64, t->cap * sizeof(KEnt));
    if (!t->m) cut("memory");
    memset(t->m, 0, t->cap * sizeof(KEnt));
}
static void km_clear(KMemo *t) { t->gen++, t->n = 0; }
static inline uint64_t km_find(KMemo *t, const Board *b, uint32_t S, int *found) {
    uint64_t h = xhash(b, S) & (t->cap - 1);
    while (t->m[h].gen == t->gen) {
        if (t->m[h].S == S && !memcmp(&t->m[h].b, b, sizeof *b)) {
            *found = 1;
            return h;
        }
        h = (h + 1) & (t->cap - 1);
    }
    *found = 0;
    return h;
}
/* a loss stays a loss when DEAD grows; a win holds only in the epoch it was found in */
static inline int kvalid(const KEnt *e) { return !e->win || e->epoch == CEPOCH; }
static void km_store(KMemo *t, const Board *b, uint32_t S, int win, const uint8_t *mv) {
    if ((t->n + 1) * 10 > t->cap * 7) {
        if (t->cap < t->capmax) {
            uint64_t nc = t->cap * 2;
            KEnt *n = aligned_alloc(64, nc * sizeof(KEnt));
            if (!n) cut("memory");
            memset(n, 0, nc * sizeof(KEnt));
            for (uint64_t i = 0; i < t->cap; i++)
                if (t->m[i].gen == t->gen) {
                    uint64_t h = xhash(&t->m[i].b, t->m[i].S) & (nc - 1);
                    while (n[h].gen == t->gen) h = (h + 1) & (nc - 1);
                    n[h] = t->m[i];
                }
            free(t->m);
            t->m = n, t->cap = nc;
        } else {
            /* full: keep the valid entries (losses, wins of this epoch) when they fill at most half,
             * else forget everything (only work is lost) */
            uint64_t v = 0;
            for (uint64_t i = 0; i < t->cap; i++) v += t->m[i].gen == t->gen && kvalid(&t->m[i]);
            KEnt *keep = v * 2 <= t->cap ? malloc((v ? v : 1) * sizeof(KEnt)) : NULL;
            uint64_t o = 0;
            if (keep)
                for (uint64_t i = 0; i < t->cap; i++)
                    if (t->m[i].gen == t->gen && kvalid(&t->m[i])) keep[o++] = t->m[i];
            t->gen++, t->n = 0, t->resets++;
            for (uint64_t i = 0; i < o; i++) {
                uint64_t h = xhash(&keep[i].b, keep[i].S) & (t->cap - 1);
                while (t->m[h].gen == t->gen) h = (h + 1) & (t->cap - 1);
                t->m[h] = keep[i], t->m[h].gen = t->gen, t->n++;
            }
            free(keep);
        }
    }
    int found;
    uint64_t h = km_find(t, b, S, &found);
    KEnt *e = &t->m[h];
    e->b = *b, e->S = (uint8_t)S, e->win = (uint8_t)win, e->wgen = 0, e->epoch = CEPOCH;
    memcpy(e->mv, mv, 7);
    if (!found) e->gen = t->gen, t->n++;
}

/* the targets: tier 0 FAM (rank 0 good, 1 won, 2 open), tier 1 U minus DEAD (3 new), tier 2
 * CFINAL, tier 3 the family being shrunk (CSRANK[i] < UINT32_MAX), tier 4 the live boards of
 * the gfp(FAM) rounds (GLIVE) */
static uint32_t *CSRANK;
static uint8_t *GLIVE;
static int CLADDER;
/* the ladder class: 2 (cells / 10) + (any hole) */
static inline int cclass(const Board *b) {
    int c = 0, h = 0;
    for (int k = 0; k < 10; k++) {
        int p = __builtin_popcount(b->c[k]);
        c += p, h += height_of(b->c[k]) - p;
    }
    return 2 * (c / 10) + (h > 0);
}
static int CSHRINKING = 0;
static inline int crank(const Board *b, int tier) {
    if (tier == 2) return bset_find(&CFINAL, b) >= 0 ? 0 : -1;
    Board c = ccanon(b);
    int64_t i = bset_find(&CF, &c);
    if (tier == 3) return i >= 0 && CSRANK[i] != UINT32_MAX ? 0 : -1;
    if (tier == 4) return i >= 0 && GLIVE[i] ? (CST[i] == CS_GOOD ? 0 : 1) : -1;
    if (tier == 5) return i >= 0 && CST[i] == CS_GOOD ? 0 : -1;
    if (tier == 6) { /* the ladder: GOOD, or U minus DEAD with class at most CLADDER */
        int r = i >= 0 ? (CST[i] == CS_GOOD ? 0 : CST[i] == CS_WON ? 1 : CST[i] == CS_OPEN ? 2 : -1) : cu_in(b) ? 3 : -1;
        return r <= 0 || cclass(b) <= CLADDER ? r : -1;
    }
    if (i >= 0) return CST[i] == CS_GOOD ? 0 : CST[i] == CS_WON ? 1 : CST[i] == CS_OPEN ? 2 : -1;
    if (tier == 0) return -1;
    return cu_in(b) ? 2 : -1;
}
static void cset_bounds(int tier) {
    if (tier == 6) { /* GOOD boards, and boards of U with at most 10 (CLADDER / 2 + 1) - 1 cells */
        PHMAX = CBH[5] > CBH[1] ? CBH[5] : CBH[1];
        int cmax = 10 * (CLADDER / 2 + 1) - 1;
        for (int w = 0; w < 4; w++) {
            uint64_t m = 0;
            for (int j = 0; j < 64; j++)
                if (w * 64 + j <= cmax) m |= 1ull << j;
            PCELLS[w] = CBC[5][w] | (CBC[1][w] & m);
        }
        return;
    }
    PHMAX = CBH[tier];
    memcpy(PCELLS, CBC[tier], sizeof PCELLS);
}

/* empty cells under a filled cell of their column */
static inline int choles(const Board *b) {
    int n = 0;
    for (int k = 0; k < 10; k++) n += height_of(b->c[k]) - __builtin_popcount(b->c[k]);
    return n;
}
/* the quality of a board for close (smaller is better): cells first (from the empty board the
 * end boards of a bag hold 0, 10, 20, .. cells and the heavier ones die far more often), then
 * holes, then height; the move order and the preference among end boards */
static inline int cscore(const Board *b) {
    uint32_t a = 0;
    int c = 0;
    for (int k = 0; k < 10; k++) a |= b->c[k], c += __builtin_popcount(b->c[k]);
    return c * 8 + choles(b) * 32 + height_of(a);
}

/* exact: 1 iff the player wins (b, S) into the target of the tier, every board within H rows */
static int cdecide(KMemo *t, int tier, const Board *b, uint32_t S) {
    if (!S) return crank(b, tier) >= 0;
    int found;
    if (!(S & (S - 1))) {
        uint64_t h = km_find(t, b, S, &found);
        if (found && kvalid(&t->m[h])) return t->m[h].win;
        int p = __builtin_ctz(S), best = -1, br = 99, bs = 0;
        uint8_t mv[7];
        memset(mv, 255, sizeof mv);
        PSt st; /* pleaf = play, within H, pfits (incremental, as prune) */
        pst_init(b, &st, 0, 0);
        for (int rot = 0; rot < NROT[p]; rot++)
            for (int col = 0; col < 10; col++) {
                Board nb;
                if (!pleaf(b, &st, p, rot, col, &nb)) continue;
                int r = crank(&nb, tier);
                if (r < 0) continue;
                int sc = cscore(&nb);
                if (r < br || (r == br && sc < bs)) best = rot * 16 + col, br = r, bs = sc;
            }
        if (best >= 0) mv[p] = (uint8_t)best;
        km_store(t, b, S, best >= 0, mv);
        return best >= 0;
    }
    if (CSTOP) return 0;
    if (!pbound(b, S)) return 0;
    uint64_t h = km_find(t, b, S, &found);
    if (found && kvalid(&t->m[h])) return t->m[h].win;
    if (tier >= 5 && t != &CMB) { /* the target is inside U minus DEAD: a proved loss there is a loss here */
        int fb;
        uint64_t hb = km_find(&CMB, b, S, &fb);
        if (fb && !CMB.m[hb].win) return 0;
    }
    if ((++CNST & 0x3FFF) == 0 && now_s() - T0 > WALL) {
        CSTOP = 1;
        return 0;
    }
    CSTATES++;
    Board cand[7][40];
    uint8_t cmv[7][40];
    int nc[7], need[7], nneed = 0;
    uint8_t mv[7];
    memset(mv, 255, sizeof mv);
    PSt st; /* pchild = play, within H, pbound (incremental, as prune; the same candidates in order) */
    pst_init(b, &st, 1, S);
    for (int p = 0; p < 7; p++) {
        if (!(S >> p & 1)) continue;
        uint32_t S2 = S & ~(1u << p);
        int done = 0, n = 0;
        for (int rot = 0; rot < NROT[p]; rot++)
            for (int col = 0; col < 10; col++) {
                Board *nb = &cand[p][n];
                if (!pchild(b, &st, p, rot, col, S2, nb)) continue;
                cmv[p][n++] = (uint8_t)(rot * 16 + col);
            }
        nc[p] = 0;
        for (int j = 0; j < n; j++) {
            int f2;
            uint64_t h2 = km_find(t, &cand[p][j], S2, &f2);
            if (f2 && kvalid(&t->m[h2])) {
                if (t->m[h2].win) {
                    mv[p] = cmv[p][j], done = 1;
                    break;
                }
                continue; /* a known loss */
            }
            cand[p][nc[p]] = cand[p][j], cmv[p][nc[p]++] = cmv[p][j];
        }
        if (done) continue;
        if (!nc[p]) {
            km_store(t, b, S, 0, mv);
            return 0;
        }
        need[nneed++] = p;
    }
    for (int i = 1; i < nneed; i++) /* fewest candidates first */
        for (int j = i; j > 0 && nc[need[j]] < nc[need[j - 1]]; j--) {
            int x = need[j];
            need[j] = need[j - 1], need[j - 1] = x;
        }
    for (int i = 0; i < nneed; i++) {
        int p = need[i], n = nc[p], ord[40], sc[40], ok = 0;
        uint32_t S2 = S & ~(1u << p);
        for (int j = 0; j < n; j++) {
            sc[j] = cscore(&cand[p][j]), ord[j] = j;
            for (int k = j; k > 0 && sc[ord[k]] < sc[ord[k - 1]]; k--) {
                int x = ord[k];
                ord[k] = ord[k - 1], ord[k - 1] = x;
            }
        }
        for (int j = 0; j < n && !ok; j++) {
            int r = cdecide(t, tier, &cand[p][ord[j]], S2);
            if (CSTOP) return 0;
            if (r) mv[p] = cmv[p][ord[j]], ok = 1;
        }
        if (!ok) {
            km_store(t, b, S, 0, mv);
            return 0;
        }
    }
    km_store(t, b, S, 1, mv);
    return 1;
}

/* follows a won (b, S) of the memo, adding the canonical end boards to CENDS; 0 on a stop */
static BSet CENDS;
static int CWBAD;
static int cwalk(KMemo *t, int tier, const Board *b, uint32_t S) {
    if (!S) {
        Board c = ccanon(b);
        bset_add(&CENDS, &c);
        return 1;
    }
    int found;
    uint64_t h = km_find(t, b, S, &found);
    if (!found || !kvalid(&t->m[h])) { /* forgotten by a memo reset: decide again (exact) */
        int r = cdecide(t, tier, b, S);
        if (CSTOP) return 0;
        h = km_find(t, b, S, &found);
        if (!r || !found) {
            CWBAD = 1;
            return 1;
        }
    }
    if (!t->m[h].win) {
        CWBAD = 1;
        return 1;
    }
    if (t->m[h].wgen == t->wgen) return 1;
    t->m[h].wgen = t->wgen;
    uint8_t mv[7];
    memcpy(mv, t->m[h].mv, 7);
    for (int p = 0; p < 7; p++) {
        if (!(S >> p & 1)) continue;
        Board nb;
        int lines;
        if (mv[p] == 255 || play(b, p, mv[p] / 16, mv[p] % 16, &nb, &lines) != OUT_PLAYED || !xwithin(&nb)) {
            CWBAD = 1;
            return 1;
        }
        if (!cwalk(t, tier, &nb, S & ~(1u << p))) return 0;
    }
    return 1;
}

/* tier C: the xsolve DP into U minus DEAD with the FAM-aware leaf cost */
#define CDP_MAX 3000000ull
static uint64_t CDPN;
static int CDPABORT;
static XVal cleaf(const Board *b) {
    if (CSHRINKING) { /* shrink: only the family being shrunk, cost = rank (earlier preferred) */
        Board c = ccanon(b);
        int64_t i = bset_find(&CF, &c);
        if (i < 0 || CSRANK[i] == UINT32_MAX) return (XVal){XINF, XINF};
        return (XVal){CSRANK[i], CSRANK[i]};
    }
    int r = crank(b, 1);
    if (r < 0) return (XVal){XINF, XINF};
    if (r == 0) return (XVal){0, 0}; /* GOOD */
    /* quality first, then won, open, new */
    return (XVal){(uint64_t)cscore(b) * 4 + (uint64_t)r, (uint64_t)r};
}
static XVal cdp(const Board *b, uint32_t S) {
    const XVal inf = {XINF, XINF};
    if (!S) return cleaf(b);
    if (CDPABORT || !pbound(b, S)) return inf;
    int found;
    uint64_t hk = km_find(&CMB, b, S, &found);
    if (found && !CMB.m[hk].win) return inf; /* proved losing by the search */
    uint64_t h = xmemo_slot(b, S, &found);
    if (found) return XM[h].v;
    if (++CDPN > CDP_MAX || ((CDPN & 0x3FFF) == 0 && now_s() - T0 > WALL)) {
        CDPABORT = 1;
        return inf;
    }
    XVal v = {0, 0};
    uint8_t mv[7];
    memset(mv, 255, sizeof mv);
    for (int p = 0; p < 7; p++) {
        if (!(S >> p & 1)) continue;
        XVal best = inf;
        Board bb = {{0}};
        int bm = 255;
        for (int rot = 0; rot < NROT[p]; rot++)
            for (int col = 0; col < 10; col++) {
                Board nb;
                int lines;
                if (play(b, p, rot, col, &nb, &lines) != OUT_PLAYED || !xwithin(&nb)) continue;
                XVal c = cdp(&nb, S & ~(1u << p));
                if (c.a == XINF) continue;
                if (bm == 255 || xless(c, best) || (!xless(best, c) && xboard_cmp(&nb, &bb) < 0))
                    best = c, bb = nb, bm = rot * 16 + col;
            }
        if (bm == 255) {
            v = inf;
            break;
        }
        if (CRULE == 0) v.a += best.a;
        else if (best.a > v.a) v.a = best.a;
        v.x += best.x;
        mv[p] = (uint8_t)bm;
    }
    if (CDPABORT) return inf;
    if ((xmn + 1) * 10 > xmcap * 7) xmemo_grow();
    h = xmemo_slot(b, S, &found);
    XM[h].b = *b, XM[h].S = (uint8_t)S, XM[h].gen = XGEN, XM[h].wgen = 0, XM[h].v = v;
    memcpy(XM[h].mv, mv, sizeof mv);
    xmn++, XSTATES++;
    return v;
}

static uint64_t CNGOODB; /* GOOD boards so far */
static uint64_t CDEC, CWINA, CWINB, CWINC, CDPFALL, CREOPEN;
static BSet CXENDS;
static void cends_clear(BSet *s) {
    s->n = 0;
    memset(s->slot, 0, (size_t)s->cap * 4);
}
/* decides board i: 1 won (CENDS = its canonical end boards), 0 dead, -1 stopped */
static double CTT[4]; /* seconds in tier A, B, the ladder, the DP */
static double CTMARK;
static int CTCUR;
static inline void cstage(int k) { /* the time since the last stage boundary goes to the running stage */
    double t = now_s();
    CTT[CTCUR] += t - CTMARK, CTMARK = t, CTCUR = k;
}
static int cdo_(uint32_t i);
static int cdo(uint32_t i) {
    CTMARK = now_s(), CTCUR = 0;
    int r = cdo_(i);
    cstage(0);
    return r;
}
static int cdo_(uint32_t i) {
    Board b = CF.b[i];
    cends_clear(&CENDS);
    CWBAD = 0;
    /* tier A: into the GOOD boards (then b is GOOD too) */
    int r = 0;
    if (CNGOODB) {
        cset_bounds(5);
        km_clear(&CMA);
        r = cdecide(&CMA, 5, &b, KINDS);
        if (CSTOP) return -1;
    }
    if (r) {
        CMA.wgen++;
        if (!cwalk(&CMA, 5, &b, KINDS)) return -1;
        if (CWBAD) cut("internal: a tier A strategy did not replay");
        CWINA++;
        return 1;
    }
    /* tier B: exact, into U minus DEAD */
    cset_bounds(1);
    cstage(1);
    r = cdecide(&CMB, 1, &b, KINDS);
    if (CSTOP) return -1;
    if (!r) return 0;
    if (CRULE == 2 && (CORDER == 0 || CLAST)) { /* the ladder (best-first decisions): the least class k with a
                                                  * win into GOOD and the boards of class <= k */
        int top = 2 * ((9 * CBH[1]) / 10) + 1;
        for (CLADDER = 0; CLADDER < top; CLADDER++) {
            cset_bounds(6);
            km_clear(&CMA);
            cstage(2);
            int w = cdecide(&CMA, 6, &b, KINDS);
            if (CSTOP) return -1;
            if (!w) continue;
            cends_clear(&CENDS);
            CMA.wgen++;
            if (!cwalk(&CMA, 6, &b, KINDS)) return -1;
            if (CWBAD) cut("internal: a ladder strategy did not replay");
            CWINC++;
            return 1;
        }
        cset_bounds(1);
    }
    if (CRULE != 2) {
        xmemo_new();
        CDPN = 0, CDPABORT = 0;
        cstage(3);
        XVal v = cdp(&b, KINDS);
        if (!CDPABORT) {
            if (v.a == XINF) cut("internal: the DP lost a board the search won");
            XWGEN++;
            cends_clear(&CXENDS);
            xwalk(&b, KINDS, &CXENDS, NULL);
            for (uint32_t k = 0; k < CXENDS.n; k++) {
                if (crank(&CXENDS.b[k], 1) < 0) cut("internal: a DP end board is outside the target");
                Board c = ccanon(&CXENDS.b[k]);
                bset_add(&CENDS, &c);
            }
            CWINC++;
            return 1;
        }
        CDPFALL++;
    }
    CMB.wgen++;
    if (!cwalk(&CMB, 1, &b, KINDS)) return -1;
    if (CWBAD) cut("internal: a tier B strategy did not replay");
    CWINB++;
    return 1;
}

/* reachable from the start board (index 0) through won boards' end lists */
static uint32_t *CMARK, CMARKG, CMARKCAP, CREACH, CREACHOPEN;
static uint32_t *CQ;
static void creach(int push) {
    if (CMARKCAP < CF.n) {
        CMARK = realloc(CMARK, (size_t)CFCAP * 4), CQ = realloc(CQ, (size_t)CFCAP * 4);
        if (!CMARK || !CQ) cut("memory");
        memset(CMARK + CMARKCAP, 0, (size_t)(CFCAP - CMARKCAP) * 4);
        CMARKCAP = CFCAP;
    }
    CMARKG++;
    CREACH = 0, CREACHOPEN = 0;
    if (push) cstk_clear();
    if (CST[0] == CS_DEAD) return;
    uint32_t qh = 0, qt = 0;
    CQ[qt++] = 0, CMARK[0] = CMARKG;
    while (qh < qt) {
        uint32_t i = CQ[qh++];
        if (CST[i] != CS_WON && CST[i] != CS_GOOD) continue;
        for (uint32_t k = 0; k < CENDN[i]; k++) {
            uint32_t j = CEND[i][k];
            if (CMARK[j] != CMARKG) CMARK[j] = CMARKG, CQ[qt++] = j;
        }
    }
    CREACH = qt;
    for (uint32_t k = 0; k < qt; k++) CREACHOPEN += CST[CQ[k]] == CS_OPEN;
    if (push)
        for (uint32_t i = 0; i < CF.n; i++) /* the newest on top */
            if (CMARK[i] == CMARKG && CST[i] == CS_OPEN) cstk_push(i);
}

static void ccounts(uint32_t *open, uint32_t *won, uint32_t *dead) {
    *open = *won = *dead = 0;
    for (uint32_t i = 0; i < CF.n; i++)
        *open += CST[i] == CS_OPEN, *won += CST[i] == CS_WON || CST[i] == CS_GOOD, *dead += CST[i] == CS_DEAD;
}

static uint64_t CGNEXT = 256; /* run gfp(FAM) when FAM holds this many won or GOOD boards */
static uint64_t CNW;          /* won or GOOD boards */
static double CTGFP = 0, CGLASTS = 0; /* seconds spent in gfp(FAM) (all runs), and the last complete one */
static uint64_t CGLASTN = 0;          /* FAM boards of the last complete gfp(FAM) */
static int csave(const char *dir, double secs) {
    char p[4200], q[4200];
    snprintf(p, sizeof p, "%s/close.state.tmp", dir);
    snprintf(q, sizeof q, "%s/close.state", dir);
    FILE *f = fopen(p, "wb");
    if (!f) return 0;
    fprintf(f, "CLOSE_STATE3 H=%d K=%u mirror=%d n=%u decided=%llu gnext=%llu glastn=%llu glasts=%.2f tgfp=%.2f secs=%.1f "
            "U=%s\n",
            H, KINDS, CMIR, CF.n, (unsigned long long)CDEC, (unsigned long long)CGNEXT, (unsigned long long)CGLASTN,
            CGLASTS, CTGFP, secs, CUSPEC);
    int ok = 1;
    for (uint32_t i = 0; i < CF.n && ok; i++) {
        uint32_t n = CST[i] == CS_WON || CST[i] == CS_GOOD ? CENDN[i] : 0;
        ok = fwrite(&CF.b[i], sizeof(Board), 1, f) == 1 && fwrite(&CST[i], 1, 1, f) == 1 && fwrite(&n, 4, 1, f) == 1 &&
             (!n || fwrite(CEND[i], 4, n, f) == n);
    }
    ok &= fclose(f) == 0;
    return ok && rename(p, q) == 0;
}
static double CSECS0 = 0; /* seconds of earlier runs (resume) */
static int cload(const char *dir, const Board *start) {
    char p[4200];
    snprintf(p, sizeof p, "%s/close.state", dir);
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    char line[8192], u[8192];
    int h, m;
    unsigned k, n;
    unsigned long long dec, gn, gln;
    double secs, gls, tg;
    if (!fgets(line, sizeof line, f) ||
        sscanf(line,
               "CLOSE_STATE3 H=%d K=%u mirror=%d n=%u decided=%llu gnext=%llu glastn=%llu glasts=%lf tgfp=%lf secs=%lf "
               "U=%8191s",
               &h, &k, &m, &n, &dec, &gn, &gln, &gls, &tg, &secs, u) != 11) {
        fclose(f);
        fprintf(stderr, "%s: not a close state\n", p);
        return -1;
    }
    if (h != H || k != KINDS || m != CMIR || strcmp(u, CUSPEC)) {
        fclose(f);
        fprintf(stderr, "%s holds H=%d K=%u mirror=%d U=%s, another close\n", p, h, k, m, u);
        return -1;
    }
    for (uint32_t i = 0; i < n; i++) {
        Board b;
        uint8_t st;
        uint32_t ne, *e = NULL;
        int isnew;
        if (fread(&b, sizeof b, 1, f) != 1 || fread(&st, 1, 1, f) != 1 || fread(&ne, 4, 1, f) != 1 ||
            st > 3 || (ne && st != CS_WON && st != CS_GOOD)) {
            fclose(f);
            return -1;
        }
        if (ne) {
            e = malloc((size_t)ne * 4);
            if (!e || fread(e, 4, ne, f) != ne) {
                fclose(f);
                return -1;
            }
        }
        if (cf_add(&b, &isnew) != i || !isnew) {
            fclose(f);
            return -1;
        }
        CST[i] = st, CEND[i] = e, CENDN[i] = ne;
    }
    fclose(f);
    if (!n || memcmp(&CF.b[0], start, sizeof *start)) {
        fprintf(stderr, "%s: another start board\n", p);
        return -1;
    }
    for (uint32_t i = 0; i < n; i++)
        for (uint32_t j = 0; j < CENDN[i]; j++) {
            if (CEND[i][j] >= n || CST[CEND[i][j]] == CS_DEAD) return -1;
            crev_add(CEND[i][j], i);
        }
    CDEC = dec, CSECS0 = secs, CGNEXT = gn, CGLASTN = gln, CGLASTS = gls, CTGFP = tg;
    uint32_t o, w, d;
    ccounts(&o, &w, &d);
    CEPOCH = d;
    for (uint32_t i = 0; i < n; i++) {
        if (CST[i] == CS_GOOD) CNGOODB++, cbits_add(5, &CF.b[i]);
        CNW += CST[i] == CS_GOOD || CST[i] == CS_WON;
    }
    return 1;
}

/* the table phase: decide every final family board again against CFINAL and write the rows */
static BSet CWRIT, TENDS;
static uint8_t (*CWMV)[7];
static uint32_t *CWVIS, CWCAP, TGEN;
static FILE *TOUT;
static uint64_t TEDGES;
static long twalk(const Board *b, uint32_t S) {
    if (!S) {
        bset_add(&TENDS, b);
        return 0;
    }
    Board key = *b;
    key.c[0] |= S << 24;
    int64_t k = bset_find(&CWRIT, &key);
    uint8_t mv[7];
    int fresh = 0;
    if (k >= 0) {
        if (CWVIS[k] == TGEN) return 0;
        CWVIS[k] = TGEN;
        memcpy(mv, CWMV[k], 7);
    } else {
        int found;
        uint64_t h = km_find(&CMA, b, S, &found);
        if (!found || !CMA.m[h].win) {
            int r = cdecide(&CMA, 2, b, S);
            h = km_find(&CMA, b, S, &found);
            if (!r || !found || !CMA.m[h].win) cut("internal: a family strategy did not replay");
        }
        memcpy(mv, CMA.m[h].mv, 7);
        bset_add(&CWRIT, &key);
        k = CWRIT.n - 1;
        if (CWRIT.n > CWCAP) {
            CWCAP = CWCAP ? CWCAP * 2 : 1u << 16;
            CWMV = realloc(CWMV, (size_t)CWCAP * 7), CWVIS = realloc(CWVIS, (size_t)CWCAP * 4);
            if (!CWMV || !CWVIS) cut("memory");
        }
        memcpy(CWMV[k], mv, 7);
        CWVIS[k] = TGEN, fresh = 1;
    }
    long rows = 0;
    for (int p = 0; p < 7; p++) {
        if (!(S >> p & 1)) continue;
        Board nb;
        int lines;
        if (mv[p] == 255 || play(b, p, mv[p] / 16, mv[p] % 16, &nb, &lines) != OUT_PLAYED || !xwithin(&nb))
            cut("internal: a stored move does not play");
        if (fresh) {
            fprintf(TOUT, "E ");
            xprint_board(TOUT, b);
            fprintf(TOUT, " %u %c %d %d ", S, PIECE_NAME[p], mv[p] / 16, mv[p] % 16);
            xprint_board(TOUT, &nb);
            fprintf(TOUT, " %u\n", S & ~(1u << p));
            TEDGES++;
        }
        rows++;
        rows += twalk(&nb, S & ~(1u << p));
    }
    return rows;
}

/* shrink (-x 1 discovery order, 2 popularity order, 0 off): inside the closed family F (the
 * list fl), grow again from the start board, each board taking the DP strategy into F whose end
 * boards have the least rank (as extract -x); the boards reached form a closed subfamily;
 * repeat until a round keeps every board. Returns the new size; fl is rewritten. */
static int CXSHRINK = 2;
static uint32_t cshrink(uint32_t *fl, uint32_t n) {
    uint32_t *nl = malloc((size_t)CF.n * 4), *pop = calloc(CF.n, 4);
    uint64_t *ord = malloc((size_t)CF.n * 8);
    CSRANK = malloc((size_t)CF.n * 4);
    if (!nl || !pop || !ord || !CSRANK) cut("memory");
    cset_bounds(0);
    for (int round = 1, still = 0; CXSHRINK && round <= 64; round++) {
        for (uint32_t i = 0; i < CF.n; i++) CSRANK[i] = UINT32_MAX;
        for (uint32_t k = 0; k < n; k++) CSRANK[fl[k]] = k;
        uint32_t *in = calloc(CF.n, 4);
        if (!in) cut("memory");
        uint32_t m = 0;
        uint64_t falls = 0;
        nl[m++] = fl[0], in[fl[0]] = 1, memset(pop, 0, (size_t)CF.n * 4);
        km_clear(&CMA);
        for (uint32_t head = 0; head < m; head++) {
            Board b = CF.b[nl[head]];
            cends_clear(&CENDS);
            CSHRINKING = 1, xmemo_new(), CDPN = 0, CDPABORT = 0;
            XVal v = cdp(&b, KINDS);
            CSHRINKING = 0;
            if (!CDPABORT && v.a != XINF) {
                XWGEN++;
                cends_clear(&CXENDS);
                xwalk(&b, KINDS, &CXENDS, NULL);
                for (uint32_t k = 0; k < CXENDS.n; k++) {
                    Board c = ccanon(&CXENDS.b[k]);
                    bset_add(&CENDS, &c);
                }
            } else { /* too big for the DP: any strategy into F */
                falls++;
                CWBAD = 0;
                if (!cdecide(&CMA, 3, &b, KINDS)) cut("internal: a family board does not win into the family");
                CMA.wgen++;
                cwalk(&CMA, 3, &b, KINDS);
                if (CWBAD) cut("internal: a shrink strategy did not replay");
            }
            for (uint32_t k = 0; k < CENDS.n; k++) {
                int64_t j = bset_find(&CF, &CENDS.b[k]);
                if (j < 0 || CSRANK[j] == UINT32_MAX) cut("internal: a shrink end board outside the family");
                if (!in[j]) in[j] = 1, nl[m++] = (uint32_t)j;
                pop[j]++;
            }
        }
        free(in);
        printf("  shrink round=%d family=%u -> %u dp_fallback=%llu secs=%.1f\n", round, n, m,
               (unsigned long long)falls, CSECS0 + now_s() - T0);
        still = m == n ? still + 1 : 0;
        if (CXSHRINK == 2) { /* the start board first, then by the number of strategies ending there */
            for (uint32_t k = 1; k < m; k++) ord[k] = ((uint64_t)(0xFFFFFFFFu - pop[nl[k]]) << 32) | k;
            qsort(ord + 1, m - 1, 8, u64_cmp);
            fl[0] = nl[0];
            for (uint32_t k = 1; k < m; k++) fl[k] = nl[(uint32_t)ord[k]];
        } else
            memcpy(fl, nl, (size_t)m * 4);
        n = m;
        if (still >= (CXSHRINK == 2 ? 2 : 1)) break;
    }
    free(nl), free(pop), free(ord);
    return n;
}

static int cfinish(const char *dir, const Board *start) {
    WALL = 1e18; /* shrinking and writing the table are not cut */
    creach(0);
    uint32_t grown = CREACH, *fl = malloc((size_t)(CREACH ? CREACH : 1) * 4), nfl = 0;
    if (!fl) cut("memory");
    for (uint32_t k = 0; k < CREACH; k++) {
        if (CST[CQ[k]] != CS_WON && CST[CQ[k]] != CS_GOOD) cut("internal: an open board in the final family");
        fl[nfl++] = CQ[k]; /* breadth-first order from the start board */
    }
    printf("CLOSE_GROWN family=%u secs=%.1f\n", grown, CSECS0 + now_s() - T0);
    nfl = cshrink(fl, nfl);
    bset_init(&CFINAL);
    CBH[2] = 0;
    memset(CBC[2], 0, sizeof CBC[2]);
    int outside = 0;
    for (uint32_t k = 0; k < nfl; k++) {
        uint32_t i = fl[k];
        Board m = pmirror(&CF.b[i]);
        bset_add(&CFINAL, &CF.b[i]);
        if (CMIR) bset_add(&CFINAL, &m);
        cbits_add(2, &CF.b[i]);
        outside += !cu_in(&CF.b[i]);
    }
    uint32_t stored = nfl;
    free(fl);
    char fp[4200], tp[4200];
    snprintf(fp, sizeof fp, "%s/family.txt", dir);
    snprintf(tp, sizeof tp, "%s/table.txt", dir);
    FILE *ff = fopen(fp, "w"), *tf = fopen(tp, "w");
    if (!ff || !tf) {
        fprintf(stderr, "cannot write %s\n", dir);
        return 2;
    }
    setvbuf(tf, NULL, _IOFBF, 1 << 20);
    cset_bounds(2);
    km_clear(&CMA);
    bset_init(&CWRIT), bset_init(&TENDS);
    TEDGES = 0;
    for (uint32_t i = 0; i < CFINAL.n; i++) {
        Board r = CFINAL.b[i];
        xprint_board(ff, &r);
        fputc('\n', ff);
        if (!cdecide(&CMA, 2, &r, KINDS)) cut("internal: a family board does not win into the family");
        char *buf = NULL;
        size_t bl = 0;
        TOUT = open_memstream(&buf, &bl);
        if (!TOUT) cut("memory");
        TGEN++;
        cends_clear(&TENDS);
        long rows = twalk(&r, KINDS);
        fclose(TOUT);
        fprintf(tf, "R ");
        xprint_board(tf, &r);
        fprintf(tf, " won lines=%ld leaves=%u nodes=0 plays=0\n", rows, TENDS.n);
        fwrite(buf, 1, bl, tf);
        free(buf);
        for (uint32_t j = 0; j < TENDS.n; j++) {
            fprintf(tf, "L ");
            xprint_board(tf, &TENDS.b[j]);
            fprintf(tf, "\n");
        }
    }
    if (fclose(ff) != 0 || fclose(tf) != 0) return 2;
    int maxh = 0, maxc = 0;
    for (uint32_t i = 0; i < CFINAL.n; i++) {
        if (xheight(&CFINAL.b[i]) > maxh) maxh = xheight(&CFINAL.b[i]);
        if (xcells(&CFINAL.b[i]) > maxc) maxc = xcells(&CFINAL.b[i]);
    }
    printf("CLOSE_FAMILY grown=%u stored=%u boards=%u edges=%llu max_height=%d max_cells=%d outside_U=%d dir=%s%s\n", grown, stored,
           CFINAL.n, (unsigned long long)TEDGES, maxh, maxc, outside, dir,
           CMIR ? " (family.txt and table.txt hold both mirror images of every stored board)" : "");
    VCAP = H;
    int ok = xverify(dir, start) && !outside;
    uint32_t o, w, d;
    ccounts(&o, &w, &d);
    if (ok)
        printf("CLOSE_OK boards=%u edges=%llu stored=%u dead=%u decided=%llu secs=%.1f H=%d K=%u U=%s (verified: every "
               "order of the bag from every family board ends in the family, every placement within %d rows)\n",
               CFINAL.n, (unsigned long long)TEDGES, stored, d, (unsigned long long)CDEC, CSECS0 + now_s() - T0, H,
               KINDS, CUSPEC, H);
    else printf("CLOSE_VERIFY_FAIL outside_U=%d\n", outside);
    return ok ? 0 : 1;
}

/* gfp of the won and GOOD boards of FAM by Jacobi rounds (as prune, incremental: a board is
 * decided again only when an end board of its last strategy left the live set); the survivors
 * form a closed subset of U, so they lie in gfp(U), and become GOOD. Open boards (no strategy
 * found yet) are left out: any subset is sound, and this one is ~15x smaller. Returns 0 on a
 * stop (nothing changed). */
static uint64_t CNGOOD1, CNGFP;
static int cgfp(void) {
    uint32_t n = CF.n, live = 0, newgood = 0;
    double t0 = now_s();
    GLIVE = realloc(GLIVE, n ? n : 1);
    uint32_t **ge = calloc(n ? n : 1, sizeof *ge), *gn = calloc(n ? n : 1, 4);
    uint8_t *has = calloc(n ? n : 1, 1), *rm = calloc(n ? n : 1, 1);
    if (!GLIVE || !ge || !gn || !has || !rm) cut("memory");
    for (uint32_t i = 0; i < n; i++) {
        GLIVE[i] = CST[i] == CS_WON || CST[i] == CS_GOOD, live += GLIVE[i];
        if (CST[i] == CS_WON && CENDN[i]) {
            ge[i] = malloc((size_t)CENDN[i] * 4);
            if (!ge[i]) cut("memory");
            memcpy(ge[i], CEND[i], (size_t)CENDN[i] * 4), gn[i] = CENDN[i], has[i] = 1;
        }
    }
    uint64_t decided = 0;
    int round = 0, ok = 1;
    cset_bounds(0);
    for (;;) {
        round++;
        km_clear(&CMA);
        uint32_t removed = 0;
        for (uint32_t i = 0; i < n && ok; i++) {
            if (!GLIVE[i] || CST[i] == CS_GOOD) continue;
            if (has[i]) {
                int all = 1;
                for (uint32_t k = 0; k < gn[i] && all; k++) all = GLIVE[ge[i][k]];
                if (all) continue;
            }
            decided++;
            cends_clear(&CENDS);
            CWBAD = 0;
            int r = cdecide(&CMA, 4, &CF.b[i], KINDS);
            if (CSTOP) {
                ok = 0;
                break;
            }
            if (!r) {
                rm[i] = 1, removed++, has[i] = 0;
                continue;
            }
            CMA.wgen++;
            if (!cwalk(&CMA, 4, &CF.b[i], KINDS)) {
                ok = 0;
                break;
            }
            if (CWBAD) cut("internal: a gfp(FAM) strategy did not replay");
            free(ge[i]);
            ge[i] = malloc((size_t)(CENDS.n ? CENDS.n : 1) * 4);
            if (!ge[i]) cut("memory");
            for (uint32_t k = 0; k < CENDS.n; k++) {
                int64_t j = bset_find(&CF, &CENDS.b[k]);
                if (j < 0) cut("internal: a gfp(FAM) end board outside FAM");
                ge[i][k] = (uint32_t)j;
            }
            gn[i] = CENDS.n, has[i] = 1;
        }
        if (!ok) break;
        for (uint32_t i = 0; i < n; i++)
            if (rm[i]) GLIVE[i] = 0, rm[i] = 0, live--;
        if (!removed) break;
    }
    if (ok)
        for (uint32_t i = 0; i < n; i++) {
            if (!GLIVE[i] || CST[i] == CS_GOOD) continue;
            CST[i] = CS_GOOD, newgood++, cbits_add(5, &CF.b[i]);
            free(CEND[i]);
            CEND[i] = ge[i], CENDN[i] = gn[i], ge[i] = NULL;
            if (!CEND[i]) cut("internal: a gfp(FAM) survivor without a strategy");
            for (uint32_t k = 0; k < CENDN[i]; k++) crev_add(CEND[i][k], i);
        }
    for (uint32_t i = 0; i < n; i++) free(ge[i]);
    free(ge), free(gn), free(has), free(rm);
    if (!ok) return 0;
    CNGFP++;
    uint32_t good = 0;
    for (uint32_t i = 0; i < n; i++) good += CST[i] == CS_GOOD;
    CNGOODB = good;
    printf("  gfp(FAM) fam_boards=%u won_or_good=%llu live=%u new_good=%u good=%u rounds=%d decided=%llu start=%s secs=%.1f (%.1f)\n", n,
           (unsigned long long)CNW, live, newgood, good, round, (unsigned long long)decided, CST[0] == CS_GOOD ? "good" : "not good",
           CSECS0 + now_s() - T0, now_s() - t0);
    return 1;
}

static int close_mode(const char *dir, const char *uspec, const char *startspec, int ymirror) {
    CUSPEC = uspec;
    if (!cu_parse(uspec)) {
        fprintf(stderr, "-u: a comma-separated list of rows:B sky:B holes:K cells:C file:PATH\n");
        return 2;
    }
    PNOHOLE = CUSKY >= 0 || CUHOLES == 0; /* every board of U, so every target, is hole-free */
    PHOLECOLS = PNOHOLE ? 0 : CUHOLES >= 0 && CUHOLES < 10 ? CUHOLES : 10; /* K holes lie in at most K columns */
    PHOLEJ = CUHOLES >= 0 ? CUHOLES : 20; /* and at most K in one column */
    Board start = {{0}};
    if (startspec && !xparse_board(startspec, &start)) {
        fprintf(stderr, "-b needs ten column words\n");
        return 2;
    }
    if (!xwithin(&start) || !cu_in(&start)) {
        fprintf(stderr, "the start board is not within H=%d rows and in U\n", H);
        return 2;
    }
    CMIR = 0;
    int ksym = pmirror_mask(KINDS) == KINDS, usym = 1;
    if (ymirror && ksym) {
        for (uint32_t i = 0; CUFILE && i < CUF.n && usym; i++) {
            Board m = pmirror(&CUF.b[i]);
            usym = bset_find(&CUF, &m) >= 0;
        }
        int eq = usym && pmirror_check(20000);
        printf("MIRROR_CHECK kinds_closed=1 universe_closed=%d engine_commutes=%s\n", usym,
               usym ? (eq ? "yes" : "NO") : "-");
        CMIR = usym && eq;
    }
    char cmd[4300];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", dir);
    if (system(cmd) != 0) return 2;
    bset_init(&CF), bset_init(&CENDS), bset_init(&CXENDS);
    CBH[0] = 0;
    memset(CBC[0], 0, sizeof CBC[0]);
    km_init(&CMA, 0.10), km_init(&CMB, 0.40);
    Board cs = ccanon(&start);
    int rs = cload(dir, &cs);
    if (rs < 0) {
        fprintf(stderr, "%s/close.state: cannot resume (damaged, or another close)\n", dir);
        return 2;
    }
    if (rs == 0) {
        int isnew;
        cf_add(&cs, &isnew);
    }
    uint32_t o, w, d;
    ccounts(&o, &w, &d);
    printf("CLOSE H=%d K=%u U=%s u_hmax=%d rule=%s mirror=%s start_in_U=1 resumed=%d fam=%u dead=%u\n", H, KINDS, uspec,
           CBH[1], CRULE == 0 ? "count" : CRULE == 1 ? "worst" : "first", CMIR ? "on" : "off", rs == 1, o + w, d);
    uint64_t dec0 = CDEC, since = 0, every = 256;
    double tprog = now_s();
    cstk_clear();
    for (;;) {
        if (CST[0] == CS_DEAD) {
            ccounts(&o, &w, &d);
            printf("CLOSE_ROOT_OUT dead=%u fam=%u decided=%llu secs=%.1f H=%d K=%u U=%s (exact: the start board is in "
                   "no closed family inside U)\n",
                   d, o + w, (unsigned long long)CDEC, CSECS0 + now_s() - T0, H, KINDS, uspec);
            return 0;
        }
        int stop = 0;
        /* the FAM boards doubled: find the closed part, within a third of all the time spent, and
         * only when the estimate (linear in the FAM boards, from the last complete run) fits in the
         * wall time left (a cut gfp(FAM) is lost work) */
        double el = now_s() - T0, tdec = CTT[0] + CTT[1] + CTT[2] + CTT[3];
        double est = CGLASTN ? CGLASTS * (double)CNW / (double)CGLASTN
                             : (CDEC > dec0 ? tdec / (double)(CDEC - dec0) * (double)CNW : 0);
        if (CNW >= CGNEXT && el <= WALL && 2 * CTGFP <= CSECS0 + el - CTGFP && 1.2 * est <= WALL - el) {
            double tg = now_s();
            stop = !cgfp();
            CTGFP += now_s() - tg;
            if (!stop) CGNEXT = 2 * CNW, CGLASTN = CNW, CGLASTS = now_s() - tg;
            else CGLASTN = CNW, CGLASTS = 2 * (now_s() - tg); /* cut: it needs more than that (saved) */
            cstk_clear();
        }
        if (!stop && (cstk_empty() || since >= every)) {
            creach(1);
            since = 0, every = CREACH / 4 > 256 ? CREACH / 4 : 256;
            if (CREACHOPEN == 0) return cfinish(dir, &cs);
        }
        stop |= now_s() - T0 > WALL;
        uint32_t i = 0;
        int r = 0;
        if (!stop) {
            i = cstk_pop();
            if (CST[i] != CS_OPEN) continue;
            double td = now_s();
            r = cdo(i);
            *(CLAST ? &CTBEST : &CTDFS) += now_s() - td;
            stop = r < 0;
        }
        if (stop) {
            creach(0);
            ccounts(&o, &w, &d);
            double secs = CSECS0 + now_s() - T0;
            int ok = csave(dir, secs);
            printf("CLOSE_CUT reason=time fam=%u open=%u won=%u dead=%u reach=%u reach_open=%u decided=%llu "
                   "decided_per_sec=%.2f good=%llu tier_secs=A%.0f,B%.0f,ladder%.0f,dp%.0f,gfp%.0f saved=%d secs=%.1f H=%d K=%u "
                   "U=%s (a cut proves nothing; rerun to continue)\n",
                   o + w, o, w, d, CREACH, CREACHOPEN, (unsigned long long)CDEC,
                   (CDEC - dec0) / (now_s() - T0 > 0 ? now_s() - T0 : 1), (unsigned long long)CNGOODB, CTT[0],
                   CTT[1], CTT[2], CTT[3], CTGFP, ok, secs, H, KINDS, uspec);
            return 3;
        }
        since++, CDEC++;
        if (r == 0) {
            CST[i] = CS_DEAD, CEPOCH++;
            for (uint32_t k = 0; k < CREVN[i]; k++) {
                uint32_t p = CREV[i][k];
                if (CST[p] == CS_GOOD)
                    for (uint32_t j = 0; j < CENDN[p]; j++)
                        if (CEND[p][j] == i) cut("internal: a good board's strategy ends on a dead board");
                if (CST[p] != CS_WON) continue;
                for (uint32_t j = 0; j < CENDN[p]; j++)
                    if (CEND[p][j] == i) {
                        CST[p] = CS_OPEN, CREOPEN++, CNW--;
                        cstk_push(p);
                        break;
                    }
            }
            free(CREV[i]), free(CEND[i]);
            CREV[i] = NULL, CEND[i] = NULL, CREVN[i] = CREVC[i] = CENDN[i] = 0;
        } else {
            CST[i] = CS_WON, CNW++;
            uint32_t *e = malloc((size_t)(CENDS.n ? CENDS.n : 1) * 4);
            if (!e) cut("memory");
            int allgood = 1;
            for (uint32_t k = 0; k < CENDS.n; k++) {
                int isnew;
                uint32_t j = cf_add(&CENDS.b[k], &isnew);
                if (CST[j] == CS_DEAD) cut("internal: a strategy ends on a dead board");
                if (isnew) cstk_push(j);
                allgood &= CST[j] == CS_GOOD || j == i;
                e[k] = j;
            }
            if (allgood) CST[i] = CS_GOOD, CNGOOD1++, CNGOODB++, cbits_add(5, &CF.b[i]);
            free(CEND[i]);
            CEND[i] = e, CENDN[i] = CENDS.n;
            for (uint32_t k = 0; k < CENDS.n; k++) crev_add(e[k], i);
        }
        if (now_s() - tprog > (VERBOSE ? 5 : 30)) {
            tprog = now_s();
            ccounts(&o, &w, &d);
            printf("  close fam=%u open=%u won=%u dead=%u reach=%u decided=%llu tierA=%llu tierB=%llu tierC=%llu "
                   "dp_fallback=%llu reopened=%llu good_now=%llu gfp_runs=%llu states=%llu memoB=%llu resetsB=%llu "
                   "tier_secs=A%.0f,B%.0f,ladder%.0f,dp%.0f,gfp%.0f secs=%.1f\n",
                   o + w, o, w, d, CREACH, (unsigned long long)CDEC, (unsigned long long)CWINA,
                   (unsigned long long)CWINB, (unsigned long long)CWINC, (unsigned long long)CDPFALL,
                   (unsigned long long)CREOPEN, (unsigned long long)CNGOOD1, (unsigned long long)CNGFP,
                   (unsigned long long)CSTATES, (unsigned long long)CMB.n, (unsigned long long)CMB.resets, CTT[0],
                   CTT[1], CTT[2], CTT[3], CTGFP, CSECS0 + now_s() - T0);
        }
    }
}

/* ------------------------------------------------------------------ main */

static void usage(void) {
    fprintf(stderr,
            "usage: symbolic run -H ROWS [-W COLS] [-k MASK] [-O top|bottom|ctop|cbottom] [-P PERM] [-X 0|1|2] [-M GIB] "
            "[-s SECONDS] [-i ITERS] [-v] -o OUTDIR\n"
            "       symbolic check [-H ROWS -W COLS | -n LO-HI] [-k MASK] [-O top|bottom|ctop|cbottom] [-P PERM] [-M GIB] [-r TRIALS] "
            "[-v]\n"
            "       symbolic export -o FILE [-n LIMIT] [-M GIB] PARTS\n"
            "       symbolic extract -H ROWS -k MASK -o DIR [-b \"c0 .. c9\"] [-m count|worst] [-x 0|1|2] [-M GIB] [-s SECONDS] "
            "PARTS\n"
            "       symbolic prune -H ROWS -k MASK [-t THREADS] [-s SECONDS] [-M GIB] [-y 0|1] [-l ROUNDS] [-e 0|1] [-v] -o DIR "
            "(UNIVERSE.txt | -u rows:B | -u sky:B[,even])\n"
            "       symbolic prune -H ROWS -k MASK -n N [-r SEED] [-t THREADS] [-s SECONDS] [-o DIR] (UNIVERSE.txt | -u ...)\n"
            "       symbolic close -H ROWS -k MASK -u PRED [-b \"c0 .. c9\"] [-m count|worst|first] [-y 0|1] [-s SECONDS] "
            "[-M GIB] [-v] -o DIR\n"
            "         PRED: comma-separated rows:B sky:B holes:K cells:C file:PATH\n"
            "       symbolic funnel -H ROWS -k MASK -o DIR [-t THREADS] [-s SECONDS] [-M GIB] [-i ITERS] [-n CHUNK] [-v] "
            "UNIVERSE.txt\n"
            "       symbolic share -H ROWS -k MASK -o DIR [-s SECONDS] [-M GIB] FAMILY.txt   (env SHARE_STRAT, SHARE_ORDER, "
            "SHARE_ROOTS)\n");
    exit(2);
}

static int set_cols(const char *spec) {
    if (!spec || !spec[0]) {
        for (int c = 0; c < 10; c++) COLPOS[c] = c;
        return 1;
    }
    if ((int)strlen(spec) != W) return 0;
    int seen[10] = {0};
    for (int i = 0; i < W; i++) {
        int c = spec[i] - '0';
        if (c < 0 || c >= W || seen[c]) return 0;
        seen[c] = 1;
        COLPOS[c] = i;
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) usage();
    const char *mode = argv[1];
    const char *out = NULL, *perm = NULL;
    const char *nopt = NULL, *bopt = NULL, *uopt = NULL;
    int maxiter = 1 << 30, trials = 3, wset = 0, hset = 0, kset = 0, shrink = 1, ymirror = 1, mset = 0, xset = 0, mgiven = 0;
    int opt;
    optind = 2;
    while ((opt = getopt(argc, argv, "H:W:k:O:P:M:s:i:o:r:vX:n:j:S:R:K:U:b:q:c:T:m:x:t:u:y:l:e:")) != -1) {
        switch (opt) {
        case 'H': H = atoi(optarg), hset = 1; break;
        case 'b': BCAP = atoi(optarg), bopt = optarg; break;
        case 'm':
            mgiven = 1;
            if (strcmp(optarg, "count") == 0) XRULE = 0;
            else if (strcmp(optarg, "worst") == 0) XRULE = 1;
            else if (strcmp(optarg, "first") == 0) XRULE = 2;
            else usage();
            break;
        case 'x': shrink = atoi(optarg), xset = 1; break;
        case 'q': SPLIT_Q = optarg; break;
        case 'T': PART_MODE = atoi(optarg) != 0; break;
        case 'c': SPLIT_ROW = atoi(optarg); break;
        case 'W': W = atoi(optarg), wset = 1; break;
        case 'k': KINDS = (uint32_t)strtoul(optarg, NULL, 0) & 127u, kset = 1; break;
        case 'O':
            ORDER_TOP = strcmp(optarg, "bottom") != 0 && strcmp(optarg, "cbottom") != 0;
            ORDER_COL = optarg[0] == 'c';
            if (strcmp(optarg, "top") && strcmp(optarg, "bottom") && strcmp(optarg, "ctop") && strcmp(optarg, "cbottom"))
                usage();
            break;
        case 'P': perm = optarg; break;
        case 'M': MEMCAP = (size_t)(atof(optarg) * (double)(1ull << 30)), mset = 1; break;
        case 's': WALL = atof(optarg); break;
        case 'i': maxiter = atoi(optarg); break;
        case 'o': out = optarg; break;
        case 'r': trials = atoi(optarg); break;
        case 'v': VERBOSE++; break;
        case 'X': USE_CASES = atoi(optarg); break;
        case 'j': NJOBS = atoi(optarg) < 1 ? 1 : atoi(optarg); break;
        case 'S': SEED = atoi(optarg) != 0; break;
        case 'R': RESTRICT = atoi(optarg) != 0; break;
        case 'K': KEEP = atoi(optarg) != 0; break;
        case 'U': UNITS = atoi(optarg); break;
        case 'n': nopt = optarg; break;
        case 't': PTHREADS = atoi(optarg) < 1 ? 1 : atoi(optarg) > 64 ? 64 : atoi(optarg); break;
        case 'u': uopt = optarg; break;
        case 'y': ymirror = atoi(optarg) != 0; break;
        case 'l': PLAST = atoi(optarg) < 0 ? 0 : atoi(optarg); break;
        case 'e': PENDS = atoi(optarg) != 0; break;
        default: usage();
        }
    }
    if (KINDS == 0 || W < 1 || W > 10) usage();
    if (perm) snprintf(COLSPEC, sizeof COLSPEC, "%s", perm);
    T0 = now_s();
    setvbuf(stdout, NULL, _IOLBF, 0);
    {
        const char *ih = getenv("PRUNE_INHOLES");
        if (ih && *ih) {
            char *end;
            long v = strtol(ih, &end, 10);
            if (*end || v < 0 || v > 200) return fprintf(stderr, "PRUNE_INHOLES is a number of holes, 0 to 200\n"), 2;
            if (strcmp(mode, "prune") && strcmp(mode, "share"))
                return fprintf(stderr, "PRUNE_INHOLES applies to prune and share only\n"), 2;
            PINH = (int)v;
        }
        const char *zn = getenv("PRUNE_ZONES");
        if (zn && *zn) {
            char *end;
            long v = strtol(zn, &end, 0);
            if (*end || v < 0 || v > 511) return fprintf(stderr, "PRUNE_ZONES is a wall mask, 0 to 511 (bit i: a wall after column i)\n"), 2;
            if (v && strcmp(mode, "prune") && strcmp(mode, "share"))
                return fprintf(stderr, "PRUNE_ZONES applies to prune and share only\n"), 2;
            PZONES = (uint32_t)v;
        }
    }
    if (strcmp(mode, "export") == 0) {
        uint64_t limit = nopt ? strtoull(nopt, NULL, 0) : 5000000ull;
        if (!out || optind != argc - 1) usage();
        return export_mode(out, argv[optind], limit);
    }
    if (strcmp(mode, "close") == 0) {
        if (!out || !uopt || optind != argc || !hset || !kset || H < 1 || H > 20) usage();
        if (!mset) MEMCAP = (size_t)6 << 30;
        CRULE = mgiven ? XRULE : 2, XRULE = XRULE == 1, CXSHRINK = xset ? shrink : 2;
        return close_mode(out, uopt, bopt, ymirror);
    }
    if (XRULE == 2) usage();
    if (strcmp(mode, "extract") == 0) {
        if (!out || optind != argc - 1 || !hset || !kset || H < 1 || H > 20) usage();
        return extract_mode(out, argv[optind], bopt, shrink);
    }
    if (strcmp(mode, "funnel") == 0) {
        if (!hset || !kset || H < 1 || H > 20 || !out || optind != argc - 1) usage();
        return funnel_mode(out, argv[optind], maxiter == 1 << 30 ? 8 : maxiter, nopt ? atol(nopt) : 64);
    }
    if (strcmp(mode, "share") == 0) {
        if (!hset || !kset || H < 1 || H > 20 || !out || optind != argc - 1) usage();
        return share_mode(out, argv[optind]);
    }
    if (strcmp(mode, "prune") == 0) {
        long sample = nopt ? atol(nopt) : 0;
        if (!hset || !kset || H < 1 || H > 20 || (!out && sample <= 0) || (uopt ? optind != argc : optind != argc - 1))
            usage();
        return prune_mode(out, uopt ? uopt : argv[optind], ymirror, sample, (uint32_t)trials);
    }
    if (nopt && sscanf(nopt, "%d-%d", &SUITE_LO, &SUITE_HI) != 2) usage();
    if (strcmp(mode, "run") == 0) {
        if (!out || H < 1 || H > 24 || !set_cols(perm)) usage();
        set_order();
        return run_mode(out, maxiter);
    }
    if (strcmp(mode, "upgrade") == 0) {
        int rc = 0;
        for (int i = optind; i < argc; i++) rc |= upgrade_mode(argv[i]);
        return rc;
    }
    if (strcmp(mode, "cmp") == 0) {
        if (!out || optind >= argc || !set_cols(perm)) usage();
        set_order();
        return cmp_mode(out, argv[optind]);
    }
    if (strcmp(mode, "split") == 0) {
        if (!out || H < 1 || !set_cols(perm)) usage();
        set_order();
        return split_mode(out, SPLIT_Q, SPLIT_ROW, trials);
    }
    if (strcmp(mode, "check") == 0) {
        int ok = selftest_engine();
        if (wset || hset) {
            if (!wset || !hset || W * H > 26 || !set_cols(perm)) usage();
            set_order();
            ok &= check_config(trials);
        } else {
            struct { int w, h, top; uint32_t k; const char *perm; } suite[] = {
                {10, 2, 1, 127, NULL}, {4, 4, 1, 127, NULL}, {5, 4, 1, 127, NULL},  {6, 3, 1, 127, NULL},
                {4, 5, 1, 127, NULL},  {10, 2, 0, 127, NULL}, {5, 4, 0, 127, NULL}, {4, 4, 1, 3, NULL},
                {6, 3, 1, 1, NULL},    {5, 4, 1, 17, NULL},  {4, 5, 0, 7, NULL},    {6, 3, 1, 112, NULL},
                {10, 2, 1, 3, NULL},   {10, 2, 0, 1, "0918273645"}, {10, 2, 1, 19, "0918273645"},
                {5, 4, 1, 3, "42031"},   {10, 2, 2, 127, NULL}, {5, 4, 3, 127, NULL}, {10, 2, 2, 3, NULL},
                {4, 5, 3, 7, "3120"},    {6, 3, 2, 112, NULL},
            };
            uint32_t k0 = KINDS;
            for (size_t i = 0; i < sizeof suite / sizeof suite[0]; i++) {
                if ((int)i < SUITE_LO || (int)i > SUITE_HI) continue;
                /* top: 0 row-major floor first, 1 row-major top first, 2 column-major top first, 3 column-major floor first */
                W = suite[i].w, H = suite[i].h, ORDER_TOP = suite[i].top == 1 || suite[i].top == 2,
                ORDER_COL = suite[i].top >= 2;
                KINDS = k0 == 127 ? suite[i].k : k0;
                set_cols(suite[i].perm);
                snprintf(COLSPEC, sizeof COLSPEC, "%s", suite[i].perm ? suite[i].perm : "");
                set_order();
                ok &= check_config(trials);
            }
        }
        printf(ok ? "CHECK_OK\n" : "CHECK_FAIL\n");
        return ok ? 0 : 1;
    }
    usage();
    return 2;
}
