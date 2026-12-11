/* lattice.c: complete search for width-D bag strategies and their closed families.
 *
 * Build (from the repository root):
 *   cc -O3 -march=native -std=c11 -pthread proofs-bend/search-c/lattice.c -o artifacts/w1/bin/lattice
 *
 * Run:
 *   lattice root   -k MASK -d D -H H [-K HOLES] [-b c0,..,c9] [-t THREADS] [-s SECONDS] [-x] [-n] [-M]
 *   lattice search -k MASK -d D -H H [-K HOLES] [-c CAP] [-t THREADS] [-s SECONDS] [-w SECONDS] [-e SECONDS] [-O 0|1|2] [-r SEED] [-M] -o OUTDIR
 *   lattice close  -k MASK -d D -H H [-K HOLES] [-X DMAX] [-m MAXNEW] [-W h:k,..] [-B NODES] [-P NODES]
 *                  [-L DEPTH] [-Q SETS] [-A NODES] [-R PIECES] [-V 0|1|2] [-G 0|1] [-J 0|1] [-N NEW] [-C ROWS] [-p LMAX]
 *                  [-b c0,..,c9] [-t THREADS] [-s SECONDS] [-M] -o OUTDIR
 *   lattice target -k MASK -d D -H H [-K HOLES] [-b c0,..,c9] -T FILE [-m MAXNEW] [-W h:k] [-B NODES] [-N NEW] [-C ROWS] [-p LMAX]
 *                  [-t THREADS] [-s SECONDS] [-M]
 *   lattice place N SEED        print N random placements and their outcomes (engine cross-check)
 *   lattice sat    -k MASK -d D -H H [-K HOLES] [-b c0,..,c9] [-N NEW] [-s SECONDS]   (build with -DLATTICE_Z3, see "sat mode")
 *
 * Root-mode options added by the learning work (defaults keep the old search
 * exactly; every one keeps "none" exact except -N):
 *   -E 1   conflict minimisation: a failing superset blames a minimal set of its
 *          filled predecessors (their obligations alone cannot be hit).
 *   -F R   suffix checks: a filled board set with at most R kinds left must have
 *          a width-D strategy for the rest of the bag (-Z R1: also every single
 *          board of an obligation; -Y nodes per check, past it "solvable").
 *   -k2 K  sub-bag checks: after a fill, every sub-bag of at most K kinds above
 *          it must still extend (a strategy restricts to every sub-bag).
 *   -U 1|2|3  fill order: layer first, dom/wdeg, wdeg first; -q counts hitting
 *          sets up to this many when ordering (default 32); -v 1 badness value order.
 *   -N NEW a restriction, not a check: only placements that add at most NEW
 *          holes. A strategy found is a strategy of the class (its moves are
 *          moves of the game); "none" under -N proves nothing and says so.
 *
 * Restrictions and cleared-row tiers in close and target (absent flags keep
 * every answer and outcome line of the earlier search):
 *   -N NEW also in close and target. A board that fails under it is unknown,
 *          never dead; the run ends FOUND or TIME_CUT, never EXHAUSTED, and
 *          target prints "NONE (restricted ...: proves nothing)".
 *   -C R   a restriction: every new end board (not in the target set) must
 *          lie R or more cleared rows below the root over the bag, that is
 *          cells(end) <= cells(root) + 4 * kinds - 10 R. Labelled and treated
 *          exactly like -N. Boards already in the target set (folds) are not
 *          restricted: a family needs folds, and a family whose every board
 *          clears 3 rows per bag cannot exist (cells would fall forever).
 *   -p LMAX prefer cleared rows: the steps with new end boards are tried for
 *          the cleared-row tiers L = LMAX, LMAX - 1, .., R (R = -C, default 0;
 *          each tier is the -C L restriction), and inside a tier over the
 *          height/holes tiers -W; collected end sets are tried fewest cells
 *          first (most rows cleared), then lowest, then fewest holes. The last
 *          tier is the unrestricted step, so without -C and -N "dead" stays
 *          exact. target -p LMAX runs one query per tier, highest first.
 *          In close, with -B, the last tier is not capped by -P: it takes what
 *          is left of the width budget (the higher tiers take -P each).
 *          Only end boards are tiered; every board of the bag keeps height <= H.
 *   LATTICE_STRATEGIES=FILE (close): at the end, the strategy of every
 *          accepted board is re-found into exactly its end set and written
 *          as FamilyTable R/E/L rows (one R block per board) for an
 *          independent replay.
 *   close also prints a per-depth table (DEPTH lines: depth d = boards after
 *   d bags from the root): visits, accepted, failed, end boards chosen, folds
 *   (end boards already gray or accepted when chosen), the rows each end board
 *   lies below its root, and the end boards' cell counts.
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
 *
 * Targeted queries (close, target). A query asks for a width-D strategy from
 * a root whose end boards lie in a target set T, or are "new" (not in T, not
 * dead or unknown, height <= h and holes <= k of a tier W), with at most m new
 * end boards (the cap is enforced inside the hitting sets of the full bag, and
 * on partial obligations, which is sound since obligations only grow). It
 * uses the same enumeration, so "none" is exact; it adds a prune: a board at
 * subset S may enter boards(S) only if it is alive for T + W (for every kind
 * left some placement gives an alive board; at the full bag an allowed end
 * board), which is winning the rest of the bag into T + W with no width or
 * count limit, so it never removes a strategy. Alive is memoised per query and
 * built on a cheap necessary test: rows of a board are never removed except by
 * clears, so its surviving rows, in order, must be subsets of the bottom rows
 * of an end board with the matching cell count (a DP over the deleted rows,
 * for every board of T); for W (-G 1, default) some set of cleared rows must
 * leave at most h rows and at most k holes that can never close (a covered
 * empty cell under a surviving row), each cleared row being fillable within
 * the 4r cells left (w_ok; -G 0: the height bound only). An alive test that
 * is stopped, passes -A nodes, or (with new boards allowed) has more than -R
 * pieces left answers "alive", which never prunes. One query collects up to
 * -Q distinct end sets; with -V 1 (default) the hitting sets of each subset
 * are tried by total badness (6 * height + 10 * holes + bumpiness of their
 * boards), a function of content only, so the order never changes what is
 * exhausted. -V 2 is a portfolio: every thread runs the whole query (no
 * split) with that order perturbed by its own seed; the first strategy wins,
 * one thread that exhausts decides "none", and the query is cut only when
 * every thread is cut. `target` runs one query into the boards of -T FILE. With -M the
 * family holds one board per mirror pair and the table lands on mirror images
 * (gen-family-proof.py --mirror; the existing prune cannot confirm it).
 *
 * close: a depth-first AND-OR search from the empty board (or -b) with a
 * coinductive family: boards on the stack (gray) and accepted boards are T.
 * For a board it tries, for each width D' = D .. DMAX (-X), the steps m = 0
 * (end boards in T), then m = 1 .. D' over the tiers -W (default 2:0,4:1,6:2,
 * always ending with H:K; when no gray or accepted board has a cell count the
 * board can reach, only m = 0 and m = D' run, -J 0 runs all); the end sets a
 * step collects are tried lowest and fewest holes first, their white boards
 * visited recursively. A set fails
 * when one of its boards fails; a failed board is excluded and the step is
 * queried again until it is exhausted. A board is dead only when the last step
 * (m = DMAX, tier H:K, every end board allowed) is exhausted with no cut, and,
 * if unknown boards exist, a query that also allows them finds none; dead is
 * then exact for (MASK, DMAX, H, K). A board whose budget -B (nodes per width)
 * or step budget -P ran out, or past the depth limit -L, is unknown: a failure
 * for this run, never dead, and the outcome is at best TIME_CUT. When a board
 * fails, accepted boards whose end set leaves the gray and accepted boards go
 * back to white. Outcomes: FOUND (the empty board accepted; family.txt and
 * table.txt, every member's strategy re-found into exactly its end set),
 * EXHAUSTED (the root is dead) or TIME_CUT (proves nothing). OUTDIR/state.txt
 * (dead boards, unknown boards with their budget, every known strategy as an
 * end set) is written every two minutes and at the end; a run with the same
 * MASK, DMAX, H, K and -M resumes from it (known strategies are tried first;
 * unknown boards are retried when -B is larger or the tiers differ). With
 * threads, a query first runs on one thread with a small budget.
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

static int ROOT_VORDER = 0; /* -v 1: root mode tries hitting sets by total badness (any order is complete) */
static int NEWHOLES = -1; /* -N n: only placements adding at most n holes (a restriction: NONE then proves nothing) */
static int MINCLEAR = 0;  /* -C R: new end boards at least R cleared rows below the root (a restriction) */
static int PREFER_L = -1; /* -p LMAX: cleared-row tiers LMAX .. MINCLEAR for new end boards (-1: off) */
#define RESTRICTED (NEWHOLES >= 0 || MINCLEAR > 0)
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
        if (NEWHOLES >= 0 && board_holes(&nb) > board_holes(&src) + NEWHOLES) continue;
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
    /* close mode (all inert at their zero/-1 defaults): end boards with okv 2
     * are "new" and at most maxnew of them may end a strategy (-1: no cap);
     * alive_on filters every board below the full bag by the memoised
     * alive-for-target test (see alive_t()); node_limit cuts the run. */
    uint64_t agive; /* alive_t effort left for the current top-level test */
    int maxnew, alive_on, vorder; /* vorder: try hitting sets by board_badness (any order is complete) */
    uint32_t vseed;               /* nonzero: perturb that order (portfolio threads) */
    uint64_t node_limit, anodes;
    uint8_t lnewf[MAXLOC];
    uint32_t *ast, astamp, aalloc;
    uint64_t *akn, *avl;
    /* Suffix checks (-F): a sub-search over the interval [base, FULLS] of
     * the same lattice; base 0 is the ordinary search. */
    int base, cur_depth, sub_level, sub_found, sub_cut;
    uint64_t sub_limit, sub_checks, sub_bad, sub_unknown;
    struct SufEnt *sm;
    uint64_t wdeg[128];
    int top;              /* sub-bag checks (-k2): the search fills only subsets of top; FULLS otherwise */
    struct BagEnt *bm;
    uint32_t *bpool;
    uint64_t bmn, bmcap, bplen, bpcap, bag_checks, bag_bad, bag_unknown;
    int skipj;            /* build_obl ignores the predecessors U - j for j in this mask (conflict minimisation) */
    int fillpos[128];     /* order in which the filled subsets were filled */
    int fillclock;
    uint64_t smn, smcap;
};

static Ctx *ctx_new(void) {
    Ctx *c = calloc(1, sizeof(Ctx));
    if (!c) { perror("ctx"); exit(1); }
    tab_init(&c->t);
    c->nparts = 1;
    c->maxnew = -1;
    return c;
}

static void ctx_free(Ctx *c) {
    tab_free(&c->t);
    for (int d = 0; d < 130; d++) free(c->hbuf[d]);
    free(c->lstamp);
    free(c->lpos);
    free(c->okst);
    free(c->okv);
    free(c->ast);
    free(c->akn);
    free(c->avl);
    free(c->sm);
    free(c->bm);
    free(c->bpool);
    free(c);
}

static int ALIVE_DEPTH_W = 1; /* -R: with new end boards, recurse only with at most this many pieces left */
static uint64_t ALIVE_CAP = 5000; /* -A: alive_t nodes per top-level test; beyond it the test answers alive */
static void alive_prepass(Ctx *c, int U);
static int alive_get(Ctx *c, uint32_t x, int U);
static int SUFFIX_R1 = 0;          /* -Z: single obligation boards checked when at most this many kinds remain */
static int SUFFIX_R = 0;           /* -F: suffix checks when at most this many kinds remain (0: off) */
static uint64_t SUFFIX_B = 200000; /* -Y: nodes per suffix check; a check past it answers "solvable" */
static void suffix_prepass(Ctx *c, int U);
static int suffix_get(Ctx *c, int U, uint32_t x);

/* Obligations of subset U from its filled predecessors; -1 if one is empty. */
static int build_obl(Ctx *c, int U) {
    for (int j = 0; j < NK; j++) {
        if (!(U >> j & 1) || ((c->base | c->skipj) >> j & 1)) continue;
        int P = U & ~(1 << j);
        for (int k = 0; k < c->cnt[P]; k++) tab_succ(&c->t, c->ids[P][k], j);
    }
    if (c->alive_on && U != FULLS) alive_prepass(c, U);
    if (SUFFIX_R1 && U != FULLS) suffix_prepass(c, U);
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
        if (!(U >> j & 1) || ((c->base | c->skipj) >> j & 1)) continue;
        int P = U & ~(1 << j);
        for (int k = 0; k < c->cnt[P]; k++) {
            uint64_t key = (uint64_t)c->ids[P][k] * 7 + j;
            const uint32_t *e = c->t.pool + c->t.soff[key];
            int m = c->t.slen[key], q = 0;
            for (int i = 0; i < m; i++) {
                uint32_t x = e[i];
                if (U == FULLS && c->t.holes[x] > KHOLES) continue;
                if (c->alive_on && U != FULLS && !alive_get(c, x, U)) continue;
                if (SUFFIX_R1 && U != FULLS && !suffix_get(c, U, x)) continue;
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
                    c->lnewf[nl] = (uint8_t)(U == FULLS && c->endok && c->okv[x] == 2);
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
static void hs_rec(Ctx *c, int k, uint32_t covered, int nnew) {
    if (c->hcount >= c->hlimit) return;
    int capped_new = c->maxnew >= 0 && nnew >= c->maxnew; /* no further new end board may be chosen */
    if (covered == c->all) { hs_emit(c, k); return; }
    if (k == c->D) return;
    uint32_t unhit = c->all & ~covered;
    int best = -1, bestc = 1 << 30;
    if (k == c->D - 1) best = __builtin_ctz(unhit); /* the last element must cover everything: any o will do */
    else
        for (uint32_t u = unhit; u; u &= u - 1) {
            int o = __builtin_ctz(u), avail = 0;
            for (int i = 0; i < c->on[o]; i++) avail += !c->lex[c->ol[o][i]] && !(capped_new && c->lnewf[c->ol[o][i]]);
            if (avail == 0) return;
            if (avail < bestc) { bestc = avail; best = o; }
        }
    uint16_t done[MAXMOVES];
    int nd = 0;
    for (int i = 0; i < c->on[best] && c->hcount < c->hlimit; i++) {
        uint16_t x = c->ol[best][i];
        if (c->lex[x]) continue;
        if (capped_new && c->lnewf[x]) continue;
        if (k == c->D - 1 && (covered | c->lmask[x]) != c->all) continue;
        c->chosen[k] = x;
        hs_rec(c, k + 1, covered | c->lmask[x], nnew + c->lnewf[x]);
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
    hs_rec(c, 0, 0, 0);
    return c->hcount;
}

static int all_preds(const Ctx *c, int V) {
    for (int j = 0; j < NK; j++)
        if ((V >> j & 1) && !(c->base >> j & 1) && !c->cnt[V & ~(1 << j)]) return 0;
    return 1;
}

static int FILL_ORDER = 0; /* -U 1: fill the ready subsets layer by layer (fewest kinds first) */
static uint64_t RC_LIMIT = 32;
#define RC_LIMIT_UNUSED 32 /* counts only order the ready subsets (capped: cheaper); any order is complete */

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
        if (!(V >> j & 1) || (c->base >> j & 1)) continue;
        int P = V & ~(1 << j);
        if (P != c->base && c->cnt[P]) cs_add(&s, P);
    }
    return s;
}

static int MINCONF = 0; /* -E 1: shrink each failing superset's conflict to a minimal set of predecessors */

/* The obligations of V from the filled predecessors in *why cannot be hit
 * by D boards. Drop predecessors, most recently filled first, while the
 * obligations of the rest still cannot be hit: the rest's boards alone then
 * rule out every completion (obligations only grow), which is all a
 * conflict set must say; a smaller and older set backjumps further. */
static void minimise_conflict(Ctx *c, int V, CSet *why) {
    int js[7], n = 0;
    for (int j = 0; j < NK; j++) {
        if (!(V >> j & 1) || (c->base >> j & 1)) continue;
        int P = V & ~(1 << j);
        if (P == c->base || !c->cnt[P]) continue;
        int a = n++;
        while (a > 0 && c->fillpos[V & ~(1 << js[a - 1])] < c->fillpos[P]) { js[a] = js[a - 1]; a--; }
        js[a] = j;
    }
    if (n <= 1) return;
    int skip = 0, kept = n;
    for (int i = 0; i < n && kept > 1; i++) {
        c->skipj = skip | 1 << js[i];
        int fails = build_obl(c, V) < 0 || hs_run(c, 1, 0, 0) == 0;
        if (fails) {
            skip |= 1 << js[i];
            kept--;
            cs_del(why, V & ~(1 << js[i]));
        }
    }
    c->skipj = 0;
}

/* After filling U: every superset must stay hittable. On failure *why gets
 * the filled predecessors of the superset that cannot be hit. */
static int propagate(Ctx *c, int U, CSet *why) {
    for (int q = 0; q < NK; q++) {
        if ((U >> q & 1) || !(c->top >> q & 1)) continue;
        int V = U | (1 << q);
        int ok;
        if (build_obl(c, V) < 0) ok = 0;
        else if (all_preds(c, V)) {
            c->rc[V] = (int64_t)hs_run(c, RC_LIMIT, 0, 0);
            ok = c->rc[V] > 0;
        } else ok = hs_run(c, 1, 0, 0) > 0;
        if (!ok) {
            *why = filled_preds(c, V);
            if (MINCONF) minimise_conflict(c, V, why);
            if (FILL_ORDER >= 2) /* dom/wdeg: weight the subsets below the failing superset */
                for (int P = V; P; P = (P - 1) & V)
                    c->wdeg[P]++;
            return 0;
        }
    }
    return 1;
}

static void unfill(Ctx *c, int U) {
    c->cnt[U] = 0;
    for (int q = 0; q < NK; q++)
        if (!(U >> q & 1)) c->rc[U | (1 << q)] = -1;
}

/* Badness of a board for the value order: low, few holes, smooth first. */
static uint32_t board_badness(const Board *b) {
    int h[10], bump = 0, hmax = 0;
    for (int k = 0; k < 10; k++) {
        h[k] = height_of(b->c[k]);
        if (h[k] > hmax) hmax = h[k];
    }
    for (int k = 0; k < 9; k++) bump += h[k] > h[k + 1] ? h[k] - h[k + 1] : h[k + 1] - h[k];
    return (uint32_t)(6 * hmax + 10 * board_holes(b) + bump);
}

typedef struct { uint64_t key; uint32_t i; } SKey;
static int skey_cmp(const void *a, const void *b) {
    const SKey *x = a, *y = b;
    return x->key < y->key ? -1 : x->key > y->key ? 1 : (x->i > y->i) - (x->i < y->i);
}

/* Stable sort of the stored hitting sets of one depth by total badness
 * (a function of board content only, so every thread sees the same order). */
static void order_sets(Ctx *c, int depth, uint64_t n) {
    SKey *k = malloc(sizeof(SKey) * n);
    uint32_t *copy = malloc(sizeof(uint32_t) * n * (MAXD + 1));
    if (!k || !copy) { perror("order"); exit(1); }
    memcpy(copy, c->hbuf[depth], sizeof(uint32_t) * n * (MAXD + 1));
    for (uint64_t i = 0; i < n; i++) {
        const uint32_t *h = copy + i * (MAXD + 1);
        uint64_t sum = 0, mix = c->vseed;
        for (uint32_t a = 0; a < h[0]; a++) {
            sum += board_badness(&c->t.b[h[1 + a]]);
            if (c->vseed) mix = (mix ^ board_hash(&c->t.b[h[1 + a]])) * 0x9E3779B97F4A7C15ull;
        }
        /* a seeded thread adds noise up to about a third of the badness */
        k[i].key = c->vseed ? sum * 64 + (mix >> 40) % (sum * 21 + 64) : sum;
        k[i].i = (uint32_t)i;
    }
    qsort(k, n, sizeof(SKey), skey_cmp);
    for (uint64_t i = 0; i < n; i++) memcpy(c->hbuf[depth] + i * (MAXD + 1), copy + (uint64_t)k[i].i * (MAXD + 1), sizeof(uint32_t) * (MAXD + 1));
    free(k);
    free(copy);
}

static volatile int progress_on = 1;
static double last_progress = 0;
static void (*PROGRESS_HOOK)(void) = NULL; /* close mode: its own progress line (any thread, under a lock) */

/* Fills the remaining subsets. Returns a conflict set (see CSet). Backjumping
 * is complete: when the conflict of a branch does not contain the subset
 * just filled, no other choice for that subset can help, since the conflict's
 * subsets keep their boards; the node then returns that conflict at once. */
static int suffix_ok(Ctx *c, int S, const uint32_t *ids_in, int n, int depth);
static int BAG_K;
static int bags_ok(Ctx *c, int U, int depth, CSet *why);

static CSet rec(Ctx *c, int depth) {
    if (c->stop) return CS_ALL;
    if ((++c->nodes & 1023) == 0) {
        double t = now_s();
        if (t > DEADLINE) { c->stop = c->cut = 1; return CS_ALL; }
        if (c->halt && atomic_load(c->halt)) { c->stop = 1; return CS_ALL; }
        if (c->node_limit && c->nodes + c->anodes > c->node_limit) { c->stop = c->cut = 1; return CS_ALL; }
        if (c->sub_level && c->nodes > c->sub_limit) { c->stop = c->sub_cut = 1; return CS_ALL; }
        if (PROGRESS_HOOK) PROGRESS_HOOK();
        if (c->tid == 0 && progress_on && t - last_progress > 30) {
            last_progress = t;
            if (BAG_K)
                fprintf(stderr, "progress enum nodes=%llu boards=%u max_filled=%d/%d bags=%llu bad=%llu unknown=%llu secs=%.0f\n",
                        (unsigned long long)c->nodes, c->t.n, c->maxdepth, NSUB - 1, (unsigned long long)c->bag_checks,
                        (unsigned long long)c->bag_bad, (unsigned long long)c->bag_unknown, t - T0);
            else if (SUFFIX_R)
                fprintf(stderr, "progress enum nodes=%llu leaves=%llu boards=%u max_filled=%d/%d suffix=%llu bad=%llu unknown=%llu memo=%llu secs=%.0f\n",
                        (unsigned long long)c->nodes, (unsigned long long)c->leaves, c->t.n, c->maxdepth, NSUB - 1,
                        (unsigned long long)c->sub_checks, (unsigned long long)c->sub_bad, (unsigned long long)c->sub_unknown,
                        (unsigned long long)c->smn, t - T0);
            else
                fprintf(stderr, "progress enum nodes=%llu leaves=%llu boards=%u max_filled=%d/%d secs=%.0f\n",
                        (unsigned long long)c->nodes, (unsigned long long)c->leaves, c->t.n, c->maxdepth, NSUB - 1, t - T0);
            fflush(stderr);
        }
    }
    if (depth > c->maxdepth && !c->sub_level) c->maxdepth = depth;
    if (c->cnt[c->top]) {
        c->leaves += !c->sub_level;
        if (c->leaf(c, c->arg)) c->stop = 1;
        return CS_ALL;
    }
    int best = -1;
    int64_t bc = INT64_MAX;
    for (int U = 1; U < NSUB; U++) {
        if (c->cnt[U] || (U & c->base) != c->base || (U & ~c->top) || c->rc[U] < 0) continue;
        int64_t key = FILL_ORDER == 1 ? (int64_t)__builtin_popcount((unsigned)U) * 1000000 + c->rc[U]
                    : FILL_ORDER == 2 ? (int64_t)(((c->rc[U] + 1) << 20) / (1 + c->wdeg[U]))
                    : FILL_ORDER == 3 ? -(int64_t)c->wdeg[U] * 4096 + c->rc[U]
                    : c->rc[U];
        if (key < bc) { bc = key; best = U; }
    }
    if (best < 0) { fprintf(stderr, "internal: no ready subset\n"); exit(4); }
    CSet conf = filled_preds(c, best); /* they fix the choices for best */
    if (build_obl(c, best) < 0) return conf;
    hs_run(c, UINT64_MAX, 1, depth);
    uint64_t n = c->hlen[depth] / (MAXD + 1);
    if (c->vorder && n > 1) order_sets(c, depth, n);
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
            c->fillpos[best] = ++c->fillclock;
            CSet why;
            c->cur_depth = depth;
            if (!propagate(c, best, &why)) {
                unfill(c, best);
                cs_or(&conf, &why);
                continue;
            }
            /* boards(best) alone has no width-D strategy for the rest of the bag */
            if (SUFFIX_R && !suffix_ok(c, best, c->ids[best], k, depth)) {
                unfill(c, best);
                continue; /* explained by best alone, whose obligations come from filled_preds(best) */
            }
            if (BAG_K && !c->sub_level && !bags_ok(c, best, depth, &why)) {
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

/* ---- suffix checks (-F R)
 *
 * If boards(S) belongs to a width-D strategy, the sets boards(S + T) for T
 * outside S form a width-D strategy for the rest of the bag from the board
 * set boards(S) (same height limit, same hole bound at the end), and so from
 * every subset of it, every single board included. So a board set at S, or a
 * board in an obligation of S, without such a strategy can be discarded
 * without losing any strategy; shrinking a strategy to minimal hitting sets
 * keeps this property, so the minimal-form enumeration stays complete. The
 * check is the same enumeration run on the interval [S, FULLS] of the same
 * lattice (supersets of S are never filled when S is), memoised per
 * (S, board set). A check that passes -Y nodes answers "solvable", which never
 * prunes. Only applied when at most R kinds remain after S. */

struct SufEnt { uint32_t ids[MAXD]; uint8_t S, n, v; };

static uint64_t suf_hash(int S, const uint32_t *ids, int n) {
    uint64_t h = (uint64_t)S * 0x9E3779B97F4A7C15ull + (uint64_t)n;
    for (int a = 0; a < n; a++) h = (h ^ ids[a]) * 0xff51afd7ed558ccdull, h ^= h >> 32;
    return h;
}

static struct SufEnt *suf_find(Ctx *c, int S, const uint32_t *ids, int n, int create) {
    if (create && (c->smn + 1) * 2 > c->smcap) {
        uint64_t nc = c->smcap ? c->smcap * 2 : 1u << 12;
        struct SufEnt *ns = calloc(nc, sizeof(struct SufEnt));
        if (!ns) { perror("suffix memo"); exit(1); }
        for (uint64_t i = 0; i < c->smcap; i++) {
            if (!c->sm[i].v) continue;
            uint64_t j = suf_hash(c->sm[i].S, c->sm[i].ids, c->sm[i].n) & (nc - 1);
            while (ns[j].v) j = (j + 1) & (nc - 1);
            ns[j] = c->sm[i];
        }
        free(c->sm);
        c->sm = ns;
        c->smcap = nc;
    }
    if (!c->smcap) return NULL;
    uint64_t j = suf_hash(S, ids, n) & (c->smcap - 1);
    for (;;) {
        struct SufEnt *e = &c->sm[j];
        if (!e->v) {
            if (!create) return NULL;
            memset(e, 0, sizeof *e);
            e->S = (uint8_t)S;
            e->n = (uint8_t)n;
            memcpy(e->ids, ids, sizeof(uint32_t) * n);
            c->smn++;
            return e;
        }
        if (e->S == S && e->n == n && !memcmp(e->ids, ids, sizeof(uint32_t) * n)) return e;
        j = (j + 1) & (c->smcap - 1);
    }
}

static int leaf_sub(Ctx *c, void *arg) {
    (void)arg;
    c->sub_found = 1;
    return 1;
}

/* Whether the board set ids[0..n-1] (content order) at the unfilled-above
 * subset S has a width-D strategy for the kinds outside S. 1 when unknown. */
static int suffix_ok(Ctx *c, int S, const uint32_t *ids_in, int n, int depth) {
    int r = NK - __builtin_popcount((unsigned)S);
    if (S == FULLS || r > SUFFIX_R || c->stop) return 1;
    uint32_t ids[MAXD];
    memcpy(ids, ids_in, sizeof(uint32_t) * n);
    struct SufEnt *e = suf_find(c, S, ids, n, 0);
    if (e) return e->v == 1;
    c->sub_checks++;
    int64_t rc_save[128];
    memcpy(rc_save, c->rc, sizeof rc_save);
    uint8_t cnt_save = c->cnt[S];
    uint32_t ids_save[MAXD];
    memcpy(ids_save, c->ids[S], sizeof ids_save);
    int base = c->base, part = c->part, nparts = c->nparts, found = c->sub_found, scut = c->sub_cut, cd = c->cur_depth;
    LeafFn leaf = c->leaf;
    void *arg = c->arg;
    uint64_t ticket = c->ticket, limit = c->sub_limit;
    int top = c->top;
    c->top = FULLS;
    c->base = S;
    c->part = 0;
    c->nparts = 1;
    c->leaf = leaf_sub;
    c->sub_found = c->sub_cut = 0;
    c->sub_limit = c->nodes + SUFFIX_B;
    if (c->sub_level && limit < c->sub_limit) c->sub_limit = limit;
    c->sub_level++;
    c->cnt[S] = (uint8_t)n;
    memcpy(c->ids[S], ids, sizeof(uint32_t) * n);
    int fp = c->fillpos[S];
    c->fillpos[S] = ++c->fillclock;
    CSet why;
    c->cur_depth = depth;
    if (propagate(c, S, &why) && !c->stop) rec(c, depth + 1);
    int got = c->sub_found, cutn = c->sub_cut;
    c->sub_level--;
    c->top = top;
    c->base = base;
    c->part = part;
    c->nparts = nparts;
    c->leaf = leaf;
    c->arg = arg;
    c->ticket = ticket;
    c->sub_limit = limit;
    c->sub_found = found;
    c->sub_cut = scut;
    c->cur_depth = cd;
    c->cnt[S] = cnt_save;
    c->fillpos[S] = fp;
    memcpy(c->ids[S], ids_save, sizeof ids_save);
    memcpy(c->rc, rc_save, sizeof rc_save);
    if (c->cut || (c->halt && atomic_load(c->halt))) return 1; /* the whole run stops: never prune */
    c->stop = 0;
    int v = got || cutn;
    if (cutn && !got) c->sub_unknown++;
    if (!v) c->sub_bad++;
    e = suf_find(c, S, ids, n, 1);
    e->v = (uint8_t)(v ? 1 : 2);
    return v;
}

/* Single boards of the obligations of U, checked before the obligations
 * are built (a check reuses the obligation buffers). */
static void suffix_prepass(Ctx *c, int U) {
    int r = NK - __builtin_popcount((unsigned)U);
    if (r > SUFFIX_R1 || r > SUFFIX_R) return;
    for (int j = 0; j < NK; j++) {
        if (!(U >> j & 1) || (c->base >> j & 1)) continue;
        int P = U & ~(1 << j);
        for (int k = 0; k < c->cnt[P]; k++) {
            uint64_t key = (uint64_t)c->ids[P][k] * 7 + j;
            int m = c->t.slen[key];
            for (int i = 0; i < m && !c->stop; i++) {
                uint32_t x = c->t.pool[c->t.soff[key] + i];
                suffix_ok(c, U, &x, 1, c->cur_depth);
            }
        }
    }
}

static int suffix_get(Ctx *c, int U, uint32_t x) {
    struct SufEnt *e = suf_find(c, U, &x, 1, 0);
    return e ? e->v == 1 : 1;
}

/* ---- sub-bag checks (-k2 K)
 *
 * A width-D strategy restricts to one for every sub-bag M (keep boards(U)
 * for U inside M). So after a fill of U, for every sub-bag M above U with at
 * most K kinds (M != FULLS), the boards of the filled subsets inside M must
 * extend to a width-D strategy of M; otherwise those filled subsets alone
 * rule out every completion and form a conflict set. The check is the same
 * enumeration with the subsets outside M left out (its fills, value order
 * and obligations are those of M alone, so it is memoised on M and the
 * boards filled inside M). A check past -Y nodes answers "extends". */

struct BagEnt { uint64_t h; uint32_t off, len; uint8_t v; };

static int BAG_K = 0;

static uint64_t bag_hash(const uint32_t *k, uint32_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
    for (uint32_t i = 0; i < n; i++) h = (h ^ k[i]) * 0xff51afd7ed558ccdull, h ^= h >> 31;
    return h | 1;
}

static struct BagEnt *bag_find(Ctx *c, const uint32_t *k, uint32_t n, int create) {
    uint64_t h = bag_hash(k, n);
    if (create && (c->bmn + 1) * 2 > c->bmcap) {
        uint64_t nc = c->bmcap ? c->bmcap * 2 : 1u << 12;
        struct BagEnt *nb = calloc(nc, sizeof(struct BagEnt));
        if (!nb) { perror("bag memo"); exit(1); }
        for (uint64_t i = 0; i < c->bmcap; i++) {
            if (!c->bm[i].h) continue;
            uint64_t j = c->bm[i].h & (nc - 1);
            while (nb[j].h) j = (j + 1) & (nc - 1);
            nb[j] = c->bm[i];
        }
        free(c->bm);
        c->bm = nb;
        c->bmcap = nc;
    }
    if (!c->bmcap) return NULL;
    for (uint64_t j = h & (c->bmcap - 1);; j = (j + 1) & (c->bmcap - 1)) {
        struct BagEnt *e = &c->bm[j];
        if (!e->h) {
            if (!create) return NULL;
            if (c->bplen + n > c->bpcap) {
                while (c->bplen + n > c->bpcap) c->bpcap = c->bpcap ? c->bpcap * 2 : 1u << 16;
                c->bpool = realloc(c->bpool, sizeof(uint32_t) * c->bpcap);
                if (!c->bpool) { perror("bag pool"); exit(1); }
            }
            memcpy(c->bpool + c->bplen, k, sizeof(uint32_t) * n);
            e->h = h;
            e->off = (uint32_t)c->bplen;
            e->len = n;
            c->bplen += n;
            c->bmn++;
            return e;
        }
        if (e->h == h && e->len == n && !memcmp(c->bpool + e->off, k, sizeof(uint32_t) * n)) return e;
    }
}

/* Whether the filled subsets inside M extend to a width-D strategy of M. */
static int bag_ok(Ctx *c, int M, int depth) {
    uint32_t key[1 + 128 * (2 + MAXD)], n = 0;
    key[n++] = (uint32_t)M;
    for (int U = 1; U < M; U++) {
        if ((U & ~M) || !c->cnt[U]) continue;
        key[n++] = (uint32_t)U << 8 | c->cnt[U];
        for (int a = 0; a < c->cnt[U]; a++) key[n++] = c->ids[U][a];
    }
    struct BagEnt *e = bag_find(c, key, n, 0);
    if (e) return e->v == 1;
    c->bag_checks++;
    int64_t rc_save[128];
    memcpy(rc_save, c->rc, sizeof rc_save);
    int top = c->top, part = c->part, nparts = c->nparts, found = c->sub_found, scut = c->sub_cut, cd = c->cur_depth;
    LeafFn leaf = c->leaf;
    void *arg = c->arg;
    uint64_t ticket = c->ticket, limit = c->sub_limit;
    c->top = M;
    c->part = 0;
    c->nparts = 1;
    c->leaf = leaf_sub;
    c->sub_found = c->sub_cut = 0;
    c->sub_limit = c->nodes + SUFFIX_B;
    c->sub_level++;
    c->cur_depth = depth;
    rec(c, depth + 1);
    int got = c->sub_found, cutn = c->sub_cut;
    c->sub_level--;
    c->top = top;
    c->part = part;
    c->nparts = nparts;
    c->leaf = leaf;
    c->arg = arg;
    c->ticket = ticket;
    c->sub_limit = limit;
    c->sub_found = found;
    c->sub_cut = scut;
    c->cur_depth = cd;
    memcpy(c->rc, rc_save, sizeof rc_save);
    if (c->cut || (c->halt && atomic_load(c->halt))) return 1;
    c->stop = 0;
    int v = got || cutn;
    if (cutn && !got) c->bag_unknown++;
    if (!v) c->bag_bad++;
    e = bag_find(c, key, n, 1);
    e->v = (uint8_t)(v ? 1 : 2);
    return v;
}

/* Sub-bag checks after filling U (smallest sub-bags first). */
static int bags_ok(Ctx *c, int U, int depth, CSet *why) {
    int rest = FULLS & ~U;
    for (int size = __builtin_popcount((unsigned)U) + 1; size <= BAG_K && size < NK; size++)
        for (int X = rest; X; X = (X - 1) & rest) {
            int M = U | X;
            if (__builtin_popcount((unsigned)M) != size) continue;
            if (!bag_ok(c, M, depth)) {
                why->w[0] = why->w[1] = 0;
                for (int V = 1; V < M; V++)
                    if (!(V & ~M) && c->cnt[V]) cs_add(why, V);
                return 0;
            }
            if (c->stop) return 1;
        }
    return 1;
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
    c->cur_depth = -1;
    c->top = FULLS;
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
    c->vorder = ROOT_VORDER;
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
        const char *st = r == 1 ? "EXISTS" : r == 0 ? (NEWHOLES >= 0 ? "NONE (restricted by -N: proves nothing)" : "NONE (exhausted)")
                                                    : "CUT (time; proves nothing)";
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

static void usage(void);

/* ------------------------------------------------------------------ close: targeted closure
 *
 * Target set T. In the closure T is every board on the stack (gray) or
 * accepted; in `target` mode and for re-finding a member's strategy it is an
 * explicit board set (TSET). A query asks for a width-Dv strategy from a root
 * whose end boards are in T, or are "new": not in T, not dead or unknown,
 * height <= hw and holes <= kw (a tier W), with at most maxnew new end boards.
 *
 * alive_t(x, U) (U below the full bag) is the memoised necessary condition:
 * for every kind p outside U some placement of p on x gives a board alive at
 * U + p, and at the full bag a board is alive when it is an allowed end board
 * (in T, or new in W). This is winning the rest of the bag into T + W with no
 * width or count limit, so it never removes a width-Dv strategy. Its own
 * cheap necessary condition quick_ok() uses that rows of a board are never
 * removed except by clears and new cells only fill empty cells or go above:
 * after r more pieces and L cleared rows (cells + 4r - 10L = cells of the
 * end board), the surviving rows of x, in order, are the bottom rows of the
 * end board, each a subset of the end board's row. A DP over the deleted rows
 * decides that for every board of T with a matching cell count; for W only
 * the height bound (rows of x minus the most rows that can clear <= hw) is
 * used. A run that is stopped returns "alive" (never prunes on a cut).
 */

enum { CW = 0, CG = 1, CA = 2, CD = 3, CU = 4 }; /* white, gray, accepted, dead, unknown */

typedef struct { int Dv, maxnew, hw, kw, allow_unk, minclear; } QSpec; /* minclear: new end boards >= that many rows below the root */
static QSpec QS;
static int QROOT_CELLS = 0; /* cells of the root of the current query */

/* Most cells a new end board may have under QS.minclear (no bound: a large number). */
static inline int new_cells_max(void) { return QS.minclear > 0 ? QROOT_CELLS + 4 * NK - 10 * QS.minclear : 1 << 20; }
static int TMODE = 0; /* 0: closure statuses over MEMO; 1: explicit set TSET */
static Memo TSET;
static uint8_t *ST;       /* per MEMO board: status */
static int32_t *ENDS;     /* per board: MAXD memo indices of its accepted end set (kept as a hint after invalidation) */
static uint8_t *HASHINT;  /* per board: 1 when ENDS holds a hint (from this run or the checkpoint) */
static uint8_t *WIDTH;    /* per board: width of the accepted strategy */
static uint8_t *USED;     /* per board: appears in some accepted end set */
static uint8_t *INB;      /* per board: added to the closure buckets */
static uint8_t *PERSIST;  /* per board: unknown by budget (checkpointed), not by depth or deadline */
static uint32_t st_alloc = 0;

static void st_fit(void) {
    if (MEMO.count <= st_alloc) return;
    uint32_t n = st_alloc ? st_alloc : 1024;
    while (n < MEMO.count) n *= 2;
    ST = realloc(ST, n);
    ENDS = realloc(ENDS, sizeof(int32_t) * (size_t)n * MAXD);
    HASHINT = realloc(HASHINT, n);
    WIDTH = realloc(WIDTH, n);
    USED = realloc(USED, n);
    INB = realloc(INB, n);
    PERSIST = realloc(PERSIST, n);
    if (!ST || !ENDS || !HASHINT || !WIDTH || !USED || !INB || !PERSIST) { perror("status"); exit(1); }
    memset(ST + st_alloc, 0, n - st_alloc);
    memset(HASHINT + st_alloc, 0, n - st_alloc);
    memset(WIDTH + st_alloc, 0, n - st_alloc);
    memset(USED + st_alloc, 0, n - st_alloc);
    memset(INB + st_alloc, 0, n - st_alloc);
    memset(PERSIST + st_alloc, 0, n - st_alloc);
    for (uint64_t k = (uint64_t)st_alloc * MAXD; k < (uint64_t)n * MAXD; k++) ENDS[k] = -1;
    st_alloc = n;
}

static uint32_t close_insert(const Board *b) {
    Board cb = canon(b);
    int64_t f = memo_insert(&MEMO, &cb, 0xFFFFFFFFu);
    st_fit();
    return (uint32_t)f;
}

/* ---- target buckets by cell count: rows of every target board (both orientations with -M) */

typedef struct { uint32_t idx; uint16_t rows[20]; } TEnt;
typedef struct { TEnt *e; uint32_t n, alloc; } TBucket;
static TBucket TB[2][201];
static uint32_t TB_STALE = 0;
static int WHOLES = 1; /* -G 0: tier test by height only */

static void board_rows(const Board *b, uint16_t *rows) {
    for (int j = 0; j < 20; j++) {
        uint16_t r = 0;
        for (int k = 0; k < 10; k++) r |= (uint16_t)((b->c[k] >> j & 1u) << k);
        rows[j] = r;
    }
}

static void tb_add1(int which, uint32_t idx, const Board *b) {
    TBucket *t = &TB[which][board_cells(b)];
    if (t->n == t->alloc) {
        t->alloc = t->alloc ? t->alloc * 2 : 16;
        t->e = realloc(t->e, sizeof(TEnt) * t->alloc);
        if (!t->e) { perror("buckets"); exit(1); }
    }
    t->e[t->n].idx = idx;
    board_rows(b, t->e[t->n].rows);
    t->n++;
}

static void tb_add(int which, uint32_t idx, const Board *b) {
    tb_add1(which, idx, b);
    if (MIRROR) {
        Board m = mirror_board(b);
        if (board_cmp(&m, b)) tb_add1(which, idx, &m);
    }
}

static void tb_clear(int which) {
    for (int k = 0; k <= 200; k++) TB[which][k].n = 0;
}

static inline int tent_valid(const TEnt *e) {
    if (TMODE == 1) return 1;
    return ST[e->idx] == CG || ST[e->idx] == CA;
}

/* Rebuild the closure buckets without dead or unknown boards (they never come back in a run). */
static void tb_compact(void) {
    for (int k = 0; k <= 200; k++) {
        TBucket *t = &TB[0][k];
        uint32_t m = 0;
        for (uint32_t i = 0; i < t->n; i++)
            if (ST[t->e[i].idx] != CD && ST[t->e[i].idx] != CU) t->e[m++] = t->e[i];
        t->n = m;
    }
    for (uint32_t k = 0; k < MEMO.count; k++)
        if (ST[k] == CD || ST[k] == CU) INB[k] = 0;
    TB_STALE = 0;
}

/* Surviving rows of a board (rb, hb rows) can be the bottom rows of an end
 * board (rt) with at most L of them deleted by clears. */
static int embed(const uint16_t *rb, int hb, const uint16_t *rt, int L) {
    uint32_t lim = L >= 31 ? 0xFFFFFFFFu : (2u << L) - 1u;
    uint32_t f = 1;
    for (int j = 0; j < hb; j++) {
        uint32_t nf = (f << 1) & lim;
        uint16_t row = rb[j];
        for (uint32_t g = f; g; g &= g - 1) {
            int d = __builtin_ctz(g), k = j - d;
            uint16_t tr = k < 20 ? rt[k] : 0;
            if (!(row & ~tr)) nf |= 1u << d;
        }
        f = nf;
        if (!f) return 0;
    }
    return 1;
}

/* Necessary condition for x (rows rb, hb of them, r pieces left) to reach a
 * board of the tier W (height <= hw, holes <= kw). Some set Del of x's rows
 * is cleared (|Del| <= the rows that can clear, the cells to fill them <= 4r);
 * the other rows survive, in order, as the bottom rows of the end board. A
 * covered empty cell of a surviving row, covered by a surviving row, stays a
 * hole (its cover is never removed), and an empty cell of a deleted row
 * cannot be covered by a surviving row (it could never be filled). So some
 * Del must leave <= hw rows and <= kw such holes. Boards over 12 rows pass. */
static int w_ok(const uint16_t *rb, int hb, int r, int lmax) {
    if (hb - lmax > QS.hw) return 0;
    if (hb > 12) return 1;
    for (uint32_t del = 0; del < (1u << hb); del++) {
        int nd = __builtin_popcount(del);
        if (nd > lmax || hb - nd > QS.hw) continue;
        int fill = 0, holes = 0, ok = 1;
        uint16_t cover = 0; /* columns with a surviving cell above the current row */
        for (int j = hb - 1; j >= 0 && ok; j--) {
            uint16_t row = rb[j], empty = (uint16_t)(~row & 0x3FFu);
            if (del >> j & 1) {
                if (empty & cover) ok = 0;
                fill += __builtin_popcount(empty);
            } else {
                holes += __builtin_popcount(empty & cover);
                cover |= row;
            }
            if (holes > QS.kw || fill > 4 * r) ok = 0;
        }
        if (ok) return 1;
    }
    return 0;
}

/* Necessary condition for x (with r pieces of the bag left) to reach an allowed end board. */
static int quick_ok(const Board *x, int r) {
    int cb = board_cells(x), hb = board_height(x), total = cb + 4 * r;
    uint16_t rb[20];
    board_rows(x, rb);
    TBucket *bk = TB[TMODE == 1 ? 1 : 0];
    for (int L = 0; 10 * L <= total && L <= 4 * r; L++) {
        int ct = total - 10 * L;
        if (ct > 200) continue;
        TBucket *t = &bk[ct];
        for (uint32_t i = 0; i < t->n; i++)
            if (tent_valid(&t->e[i]) && embed(rb, hb, t->e[i].rows, L)) return 1;
    }
    if (QS.maxnew > 0) {
        int lmax = total / 10;
        if (lmax > 4 * r) lmax = 4 * r;
        if (QS.minclear > 0) {
            /* -C/-p tier: every cleared row needs its empty cells filled by
             * distinct piece cells (rows above the board have 10), so at most
             * the k cheapest rows can clear with the 4r cells left. */
            int emp[20], ne = 0, budget = 4 * r, k = 0;
            for (int j = 0; j < hb && j < 20; j++) {
                int e = 10 - __builtin_popcount(rb[j]), a = ne++;
                while (a > 0 && emp[a - 1] > e) { emp[a] = emp[a - 1]; a--; }
                emp[a] = e;
            }
            for (int j = 0; j < ne && emp[j] <= budget; j++) budget -= emp[j], k++;
            k += budget / 10;
            if (k < lmax) lmax = k;
        }
        if (total - 10 * lmax <= new_cells_max() && (WHOLES ? w_ok(rb, hb, r, lmax) : hb - lmax <= QS.hw)) return 1;
    }
    return 0;
}

/* 0 not allowed, 1 in T, 2 new (counts against maxnew). */
static int close_endok(const Board *b) {
    Board cb = canon(b);
    if (TMODE == 1) {
        if (memo_find(&TSET, &cb) >= 0) return 1;
    } else {
        int64_t f = memo_find(&MEMO, &cb);
        if (f >= 0) {
            uint8_t s = ST[f];
            if (s == CG || s == CA) return 1;
            if (s == CD) return 0;
            if (s == CU && !QS.allow_unk) return 0;
        }
    }
    if (QS.maxnew > 0 && board_height(b) <= QS.hw && board_holes(b) <= QS.kw && board_cells(b) <= new_cells_max()) return 2;
    return 0;
}

/* ---- alive memo (per context, reset per query by astamp) */

static void alive_fit(Ctx *c) {
    if (c->aalloc >= c->t.n) return;
    uint32_t n = c->aalloc ? c->aalloc : 1024;
    while (n < c->t.n) n *= 2;
    c->ast = realloc(c->ast, sizeof(uint32_t) * n);
    c->akn = realloc(c->akn, sizeof(uint64_t) * 2 * (size_t)n);
    c->avl = realloc(c->avl, sizeof(uint64_t) * 2 * (size_t)n);
    if (!c->ast || !c->akn || !c->avl) { perror("alive"); exit(1); }
    memset(c->ast + c->aalloc, 0, sizeof(uint32_t) * (n - c->aalloc));
    c->aalloc = n;
}

static inline int alive_known(const Ctx *c, uint32_t x, int U, int *v) {
    if (x >= c->aalloc || c->ast[x] != c->astamp) return 0;
    uint64_t w = (uint64_t)x * 2 + (U >> 6), bit = 1ull << (U & 63);
    if (!(c->akn[w] & bit)) return 0;
    *v = (c->avl[w] & bit) != 0;
    return 1;
}

static inline void alive_store(Ctx *c, uint32_t x, int U, int v) {
    alive_fit(c);
    if (c->ast[x] != c->astamp) {
        c->ast[x] = c->astamp;
        c->akn[2 * (uint64_t)x] = c->akn[2 * (uint64_t)x + 1] = 0;
        c->avl[2 * (uint64_t)x] = c->avl[2 * (uint64_t)x + 1] = 0;
    }
    uint64_t w = (uint64_t)x * 2 + (U >> 6), bit = 1ull << (U & 63);
    c->akn[w] |= bit;
    if (v) c->avl[w] |= bit;
}

static int end_ok_id(Ctx *c, uint32_t y) {
    if (c->t.holes[y] > KHOLES) return 0;
    if (c->okalloc < c->t.n) {
        uint32_t n2 = c->okalloc ? c->okalloc : 1024;
        while (n2 < c->t.n) n2 *= 2;
        c->okst = realloc(c->okst, sizeof(uint32_t) * n2);
        c->okv = realloc(c->okv, n2);
        if (!c->okst || !c->okv) { perror("endok"); exit(1); }
        memset(c->okst + c->okalloc, 0, sizeof(uint32_t) * (n2 - c->okalloc));
        c->okalloc = n2;
    }
    if (c->okst[y] != c->okstamp) {
        c->okst[y] = c->okstamp;
        c->okv[y] = (uint8_t)c->endok(&c->t.b[y]);
    }
    return c->okv[y];
}

static int alive_stop(Ctx *c) {
    if (c->stop) return 1;
    if ((++c->anodes & 1023) == 0) {
        if (now_s() > DEADLINE) c->stop = c->cut = 1;
        else if (c->halt && atomic_load(c->halt)) c->stop = 1;
        else if (c->node_limit && c->nodes + c->anodes > c->node_limit) c->stop = c->cut = 1;
        if (PROGRESS_HOOK) PROGRESS_HOOK();
    }
    return c->stop;
}

static int alive_t(Ctx *c, uint32_t x, int U) {
    int v;
    if (alive_known(c, x, U, &v)) return v;
    if (alive_stop(c)) return 1; /* stopped: never prune */
    if (c->agive == 0) return 1;  /* effort cap reached: "alive" never prunes */
    c->agive--;
    int r = NK - __builtin_popcount((unsigned)U);
    Board xb = c->t.b[x];
    if (!quick_ok(&xb, r)) { alive_store(c, x, U, 0); return 0; }
    /* With new end boards allowed the recursive test pays only near the end of the bag. */
    if (QS.maxnew > 0 && r > ALIVE_DEPTH_W) { alive_store(c, x, U, 1); return 1; }
    int kinds[7], cheap[7], nk = 0;
    for (int j = 0; j < NK; j++) {
        if (U >> j & 1) continue;
        tab_succ(&c->t, x, j);
        int V = U | (1 << j), m = c->t.slen[(uint64_t)x * 7 + j], q = 0;
        for (int i = 0; i < m; i++) {
            uint32_t y = c->t.pool[c->t.soff[(uint64_t)x * 7 + j] + i];
            int ok;
            if (V == FULLS) ok = end_ok_id(c, y) != 0;
            else if (alive_known(c, y, V, &ok)) {
            } else {
                Board yb = c->t.b[y];
                ok = quick_ok(&yb, r - 1);
                if (!ok) alive_store(c, y, V, 0);
            }
            q += ok;
        }
        if (q == 0) { alive_store(c, x, U, 0); return 0; }
        int a = nk++;
        while (a > 0 && cheap[a - 1] > q) { kinds[a] = kinds[a - 1]; cheap[a] = cheap[a - 1]; a--; }
        kinds[a] = j;
        cheap[a] = q;
    }
    for (int a = 0; a < nk; a++) {
        int j = kinds[a], V = U | (1 << j), m = c->t.slen[(uint64_t)x * 7 + j], ok = 0;
        for (int i = 0; i < m && !ok; i++) {
            uint32_t y = c->t.pool[c->t.soff[(uint64_t)x * 7 + j] + i];
            ok = V == FULLS ? end_ok_id(c, y) != 0 : alive_t(c, y, V);
        }
        if (c->stop) return 1;
        if (!ok) { alive_store(c, x, U, 0); return 0; }
    }
    alive_store(c, x, U, 1);
    return 1;
}

static void alive_prepass(Ctx *c, int U) {
    for (int j = 0; j < NK; j++) {
        if (!(U >> j & 1)) continue;
        int P = U & ~(1 << j);
        for (int k = 0; k < c->cnt[P]; k++) {
            uint64_t key = (uint64_t)c->ids[P][k] * 7 + j;
            int m = c->t.slen[key];
            for (int i = 0; i < m; i++) {
                c->agive = ALIVE_CAP;
                alive_t(c, c->t.pool[c->t.soff[key] + i], U);
            }
        }
    }
    alive_fit(c);
}

static int alive_get(Ctx *c, uint32_t x, int U) {
    int v;
    return alive_known(c, x, U, &v) ? v : 1;
}

/* ---- one query, split over THREADS persistent contexts */

#define TAB_RESET (1u << 22)
static Ctx *QCTX[64];
static int PORTFOLIO = 0; /* -V 2: every thread runs the whole query in its own order */
static int VORDER = 1;
static uint64_t LAST_ANODES = 0;
static int LAST_MAXFILL = 0;
static int QTHREADS = 1;
static pthread_mutex_t q_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    Board root;
    uint64_t limit;
    atomic_int next, found;
    uint64_t used[64];
    int cut[64];
} QRun;

static Board q_end[MAXD];
static int q_n, q_w;
/* Distinct end sets (canonical, sorted) collected by one query, up to QCAP_RUN. */
#define QCAP_MAX 256
static int QCAP_RUN = 1, QSET_N = 0, QSET_CAPPED = 0;
static Board QSET[QCAP_MAX][MAXD];
static uint8_t QSET_SZ[QCAP_MAX], QSET_W[QCAP_MAX];

static int leaf_close(Ctx *c, void *arg) {
    (void)arg;
    Board e[MAXD];
    int n = end_set(c, e), stop = 0;
    pthread_mutex_lock(&q_mu);
    int dup = 0;
    for (int i = 0; i < QSET_N && !dup; i++)
        dup = QSET_SZ[i] == n && !memcmp(QSET[i], e, sizeof(Board) * (size_t)n);
    if (!dup && QSET_N < QCAP_RUN) {
        memcpy(QSET[QSET_N], e, sizeof(Board) * (size_t)n);
        QSET_SZ[QSET_N] = (uint8_t)n;
        QSET_W[QSET_N] = (uint8_t)strategy_width(c);
        QSET_N++;
    }
    if (QSET_N >= QCAP_RUN) stop = 1, QSET_CAPPED = 1;
    if (!strat_have) {
        strat_have = 1;
        for (int U = 0; U < NSUB; U++) {
            strat_cnt[U] = c->cnt[U];
            for (int k = 0; k < c->cnt[U]; k++) strat_b[U][k] = c->t.b[c->ids[U][k]];
        }
        q_n = c->cnt[FULLS];
        for (int k = 0; k < q_n; k++) q_end[k] = c->t.b[c->ids[FULLS][k]];
        q_w = strategy_width(c);
    }
    pthread_mutex_unlock(&q_mu);
    if (stop && c->halt) atomic_store(c->halt, 1);
    return stop;
}

static void *q_worker(void *arg) {
    QRun *q = arg;
    int id = atomic_fetch_add(&q->next, 1);
    if (id >= QTHREADS) return NULL;
    Ctx *c = QCTX[id];
    if (c && c->t.n > (THREADS > 4 ? TAB_RESET / 2 : TAB_RESET)) { ctx_free(c); c = NULL; }
    if (!c) c = QCTX[id] = ctx_new();
    c->tid = id;
    c->part = PORTFOLIO ? 0 : id;
    c->nparts = PORTFOLIO ? 1 : QTHREADS;
    c->vseed = PORTFOLIO ? (uint32_t)id * 2654435761u : 0;
    c->halt = &q->found;
    c->endok = close_endok;
    if (++c->okstamp == 0) { memset(c->okst, 0, sizeof(uint32_t) * c->okalloc); c->okstamp = 1; }
    if (++c->astamp == 0) { memset(c->ast, 0, sizeof(uint32_t) * c->aalloc); c->astamp = 1; }
    c->alive_on = 1;
    c->vorder = VORDER;
    c->agive = ALIVE_CAP;
    c->anodes = 0;
    c->maxnew = QS.maxnew;
    c->node_limit = q->limit;
    enumerate(c, &q->root, QS.Dv, leaf_close, NULL);
    if (PORTFOLIO && !c->cut && !c->stop) atomic_store(&q->found, 1); /* exhausted: halts the others; QSET decides */
    q->used[id] = c->nodes + c->anodes;
    LAST_ANODES += c->anodes;
    LAST_MAXFILL = c->maxdepth > LAST_MAXFILL ? c->maxdepth : LAST_MAXFILL;
    q->cut[id] = c->cut;
    return NULL;
}

static uint64_t QUERIES = 0, QUERY_NODES = 0;

/* The number of end sets collected (QSET; the first strategy in q_end/q_n and
 * strat_*), 0 none, -1 cut with none. *complete: every end set of the query
 * was collected (no cap, no cut). limit: total nodes, split evenly over the
 * QTHREADS threads (0: none). */
static int query_once(const Board *root, QSpec spec, uint64_t limit, uint64_t *used, int cap, int *complete) {
    QSET_N = 0;
    QSET_CAPPED = 0;
    QCAP_RUN = cap < 1 ? 1 : cap > QCAP_MAX ? QCAP_MAX : cap;
    QS = spec;
    QROOT_CELLS = board_cells(root);
    QRun q;
    q.root = *root;
    q.limit = limit ? (limit + (uint64_t)QTHREADS - 1) / (uint64_t)QTHREADS : 0;
    atomic_init(&q.next, 0);
    atomic_init(&q.found, 0);
    memset(q.used, 0, sizeof q.used);
    memset(q.cut, 0, sizeof q.cut);
    strat_have = 0;
    if (QTHREADS == 1) q_worker(&q);
    else {
        pthread_t th[64];
        for (int t = 0; t < QTHREADS; t++) pthread_create(&th[t], NULL, q_worker, &q);
        for (int t = 0; t < QTHREADS; t++) pthread_join(th[t], NULL);
    }
    *used = 0;
    int cut = 0, allcut = 1;
    for (int t = 0; t < QTHREADS; t++) *used += q.used[t], cut |= q.cut[t], allcut &= q.cut[t];
    if (PORTFOLIO && QTHREADS > 1) cut = allcut; /* each thread is a complete search: one uncut run decides */
    *complete = !cut && !QSET_CAPPED;
    if (QSET_N) return QSET_N;
    return cut ? -1 : 0;
}

/* limit: total nodes over all threads (0: none). With several threads a
 * query first runs on one thread with SMALL_Q nodes (most queries end
 * there), and only if that is cut runs again on all threads. */
#define SMALL_Q 50000
static int query_sets(const Board *root, QSpec spec, uint64_t limit, uint64_t *used, int cap, int *complete) {
    QUERIES++;
    uint64_t u1 = 0;
    if (THREADS > 1 && (!limit || limit > SMALL_Q)) {
        QTHREADS = 1;
        int r = query_once(root, spec, SMALL_Q, &u1, cap, complete);
        QUERY_NODES += u1;
        if (r != -1 && (r > 0 || *complete)) { *used = u1; return r; }
        if (now_s() > DEADLINE) { *used = u1; return r; }
    }
    QTHREADS = THREADS;
    int r = query_once(root, spec, limit ? limit - u1 : 0, used, cap, complete);
    QUERY_NODES += *used;
    *used += u1;
    return r;
}

static int query(const Board *root, QSpec spec, uint64_t limit, uint64_t *used) {
    int complete;
    int r = query_sets(root, spec, limit, used, 1, &complete);
    return r > 0 ? 1 : r;
}

/* ---- closure */

static int DMAX = 0, MAXNEW_CAP = -1, DEPTH_LIMIT = 200, QCAP = 64;
static uint64_t STEP_BUDGET = 0;
static uint64_t BUDGET = 0;
static int NTIER = 0, TIER_H[16], TIER_K[16];
static uint32_t nstack = 0, ndead = 0, nunk = 0, nacc = 0, depth_now = 0, depth_max = 0, accepted_depth_max = 0;
static uint64_t visits = 0, depth_cuts = 0;
static int ABORT = 0;
static uint32_t *ACCL;
static uint32_t accl_n = 0, accl_alloc = 0;
static const char *CLOSE_DIR = NULL;
static double last_ckpt = 0;
static int ckpt_busy = 0;
/* statistics: outcome kinds x time buckets; width-D' strategy found/none/unknown per visited board */
static const double TB_EDGE[6] = {0.01, 0.1, 1, 10, 60, 1e30};
static uint64_t HIST[6][6]; /* rows: acc m=0, acc m=1, acc m>=2, dead, unknown, hint */
static double HIST_T[6];
static uint64_t WSTAT[MAXD + 1][3]; /* found, none (exhausted), cut */
static uint32_t ROOT_IDX = 0;

static void write_state(void);

static void close_progress_now(void) {
    fprintf(stderr,
            "progress close accepted=%u stack=%u dead=%u unknown=%u depth=%u max_depth=%u visits=%llu queries=%llu "
            "nodes=%llu boards=%u secs=%.0f\n",
            nacc, nstack, ndead, nunk, depth_now, depth_max, (unsigned long long)visits, (unsigned long long)QUERIES,
            (unsigned long long)QUERY_NODES, MEMO.count, now_s() - T0);
    fflush(stderr);
}

static pthread_mutex_t hook_mu = PTHREAD_MUTEX_INITIALIZER;

/* Called by any query thread (and between queries); one at a time. */
static void close_hook(void) {
    double t = now_s();
    if (t - last_progress <= 30 && (!CLOSE_DIR || t - last_ckpt <= 120)) return;
    if (pthread_mutex_trylock(&hook_mu)) return;
    if (t - last_progress > 30) {
        last_progress = t;
        close_progress_now();
    }
    if (CLOSE_DIR && t - last_ckpt > 120 && !ckpt_busy) {
        last_ckpt = t;
        write_state();
    }
    pthread_mutex_unlock(&hook_mu);
}

static void acc_push(uint32_t idx) {
    if (accl_n == accl_alloc) {
        accl_alloc = accl_alloc ? accl_alloc * 2 : 1024;
        ACCL = realloc(ACCL, sizeof(uint32_t) * accl_alloc);
        if (!ACCL) { perror("accl"); exit(1); }
    }
    ACCL[accl_n++] = idx;
}

static inline int ok_status(uint8_t s) { return s == CG || s == CA; }

/* After a board failed: accepted boards whose end set is no longer inside the
 * gray and accepted boards go back to white (their end set stays as a hint). */
static void invalidate(void) {
    for (;;) {
        uint32_t cut = 0, m = 0;
        for (uint32_t i = 0; i < accl_n; i++) {
            uint32_t k = ACCL[i];
            if (ST[k] != CA) continue;
            int good = 1;
            for (int u = 0; u < MAXD; u++) {
                int32_t e = ENDS[(uint64_t)k * MAXD + u];
                if (e >= 0 && !ok_status(ST[e])) good = 0;
            }
            if (!good) { ST[k] = CW; nacc--; cut++; continue; }
            ACCL[m++] = k;
        }
        accl_n = m;
        if (!cut) break;
    }
}

static int visit(uint32_t idx, int depth);

static int SKIP_UNREACHABLE = 1; /* -J 0: always run every step */

/* Some gray or accepted board has a cell count cells(b) + 4 * NK - 10 L, L >= 0. */
static int target_reachable(const Board *b) {
    int total = board_cells(b) + 4 * NK;
    for (int L = 0; 10 * L <= total; L++) {
        int ct = total - 10 * L;
        if (ct > 200) continue;
        TBucket *t = &TB[0][ct];
        for (uint32_t i = 0; i < t->n; i++)
            if (tent_valid(&t->e[i])) return 1;
    }
    return 0;
}

/* Visit the white boards of an end set (lowest, fewest holes first); 1 when
 * every board of it is gray or accepted, 0 when one failed, -2 on abort. */
static int try_set(int32_t *e, int n, int depth) {
    for (int a = 1; a < n; a++) /* order new boards: low height, few holes */
        for (int b = a; b > 0; b--) {
            const Board *x = &MEMO.boards[e[b - 1]], *y = &MEMO.boards[e[b]];
            int kx = board_height(x) * 64 + board_holes(x), ky = board_height(y) * 64 + board_holes(y);
            if (kx <= ky) break;
            int32_t t = e[b];
            e[b] = e[b - 1];
            e[b - 1] = t;
        }
    for (int rounds = 0; rounds < 1000; rounds++) {
        int changed = 0;
        for (int u = 0; u < n; u++) {
            uint8_t s = ST[e[u]];
            if (s == CD || s == CU) return 0;
            if (s != CW) continue;
            changed = 1;
            if (depth + 1 > DEPTH_LIMIT) {
                ST[e[u]] = CU;
                PERSIST[e[u]] = 0;
                nunk++;
                depth_cuts++;
                return 0;
            }
            int r = visit((uint32_t)e[u], depth + 1);
            if (r == -2) return -2;
            if (!ok_status(ST[e[u]])) return 0;
        }
        if (!changed) return 1;
    }
    return 0;
}

static void hist_add(int row, double secs) {
    int b = 0;
    while (secs >= TB_EDGE[b]) b++;
    HIST[row][b]++;
    HIST_T[row] += secs;
}

static void accept(uint32_t idx, const int32_t *e, int n, int w) {
    ST[idx] = CA;
    nacc++;
    for (int u = 0; u < MAXD; u++) ENDS[(uint64_t)idx * MAXD + u] = u < n ? e[u] : -1;
    for (int u = 0; u < n; u++) USED[e[u]] = 1;
    HASHINT[idx] = 1;
    WIDTH[idx] = (uint8_t)w;
    acc_push(idx);
    if ((uint32_t)nstack > accepted_depth_max) accepted_depth_max = nstack;
}

/* ---- per-depth statistics (depth d: a board d bags below the root) */
#define DSMAX 64
#define DSROWS 9
static uint64_t DS_VISIT[DSMAX], DS_ACC[DSMAX], DS_HINT[DSMAX], DS_FAIL[DSMAX], DS_ENDS[DSMAX], DS_FOLD[DSMAX];
static uint64_t DS_ROWS[DSMAX][DSROWS], DS_MINROWS[DSMAX][DSROWS], DS_CSUM[DSMAX];
static int DS_CMIN[DSMAX], DS_CMAX[DSMAX];

/* A strategy accepted at depth: rows each end board lies below the root over
 * the bag (cells(root) + 4 * kinds - cells(end) = 10 * rows), folds = end
 * boards already gray or accepted when the set was chosen. */
static void ds_accept(int depth, const Board *root, const int32_t *e, int n, int folds, int hint) {
    int d = depth < DSMAX ? depth : DSMAX - 1, minr = DSROWS - 1;
    if (!DS_ENDS[d]) DS_CMIN[d] = 1 << 20, DS_CMAX[d] = 0;
    DS_ACC[d]++;
    DS_HINT[d] += (uint64_t)hint;
    DS_FOLD[d] += (uint64_t)folds;
    for (int u = 0; u < n; u++) {
        int cl = board_cells(&MEMO.boards[e[u]]), rows = (board_cells(root) + 4 * NK - cl) / 10;
        if (rows < 0) rows = 0;
        if (rows > DSROWS - 1) rows = DSROWS - 1;
        if (rows < minr) minr = rows;
        DS_ROWS[d][rows]++;
        DS_ENDS[d]++;
        DS_CSUM[d] += (uint64_t)cl;
        if (cl < DS_CMIN[d]) DS_CMIN[d] = cl;
        if (cl > DS_CMAX[d]) DS_CMAX[d] = cl;
    }
    DS_MINROWS[d][minr]++;
}

static void print_depth_stats(void) {
    printf("DEPTH table (d: boards d bags below the root; rows: rows each chosen end board lies below its root; "
           "min_rows: per accepted strategy, its fewest)\n");
    for (int d = 0; d < DSMAX; d++) {
        if (!DS_VISIT[d] && !DS_ACC[d]) continue;
        uint64_t rs = 0;
        for (int r = 0; r < DSROWS; r++) rs += (uint64_t)r * DS_ROWS[d][r];
        printf("DEPTH d=%d visits=%llu accepted=%llu (from_hint=%llu) failed=%llu ends=%llu folds=%llu mean_rows=%.2f rows[0..%d]=",
               d, (unsigned long long)DS_VISIT[d], (unsigned long long)DS_ACC[d], (unsigned long long)DS_HINT[d],
               (unsigned long long)DS_FAIL[d], (unsigned long long)DS_ENDS[d], (unsigned long long)DS_FOLD[d],
               DS_ENDS[d] ? (double)rs / (double)DS_ENDS[d] : 0.0, DSROWS - 1);
        for (int r = 0; r < DSROWS; r++) printf(r ? ",%llu" : "%llu", (unsigned long long)DS_ROWS[d][r]);
        printf(" min_rows=");
        for (int r = 0; r < DSROWS; r++) printf(r ? ",%llu" : "%llu", (unsigned long long)DS_MINROWS[d][r]);
        if (DS_ENDS[d])
            printf(" end_cells=%d..%d mean=%.1f", DS_CMIN[d], DS_CMAX[d], (double)DS_CSUM[d] / (double)DS_ENDS[d]);
        printf("\n");
    }
    fflush(stdout);
}

/* Returns 1 accepted, 0 failed (dead or unknown), -2 abort (deadline). */
static int visit(uint32_t idx, int depth) {
    visits++;
    DS_VISIT[depth < DSMAX ? depth : DSMAX - 1]++;
    ST[idx] = CG;
    nstack++;
    depth_now = (uint32_t)depth;
    if ((uint32_t)depth > depth_max) depth_max = (uint32_t)depth;
    if (!INB[idx]) { INB[idx] = 1; tb_add(0, idx, &MEMO.boards[idx]); }
    double own = 0; /* seconds in this board's own queries */
    int res = -1;
    Board root = MEMO.boards[idx];
    /* A strategy known from a checkpoint or an invalidated acceptance. */
    if (HASHINT[idx]) {
        int32_t e[MAXD];
        int n = 0;
        for (int u = 0; u < MAXD; u++)
            if (ENDS[(uint64_t)idx * MAXD + u] >= 0) e[n++] = ENDS[(uint64_t)idx * MAXD + u];
        int folds = 0;
        for (int u = 0; u < n; u++) folds += ok_status(ST[e[u]]);
        int r = try_set(e, n, depth);
        if (r == -2) goto abort;
        if (r == 1) {
            hist_add(5, 0);
            ds_accept(depth, &root, e, n, folds, 1);
            accept(idx, e, n, WIDTH[idx] ? WIDTH[idx] : D);
            res = 1;
            goto done;
        }
    }
    int unk = 0, exhausted_top = 0;
    for (int dw = D; dw <= DMAX; dw++) {
        uint64_t left = BUDGET;
        int width_cut = 0, step_cut = 0, found_here = 0, mtop = MAXNEW_CAP >= 0 && MAXNEW_CAP < dw ? MAXNEW_CAP : dw;
        /* With no gray or accepted board at a cell count this board can reach,
         * steps 0 < m < mtop can only find strategies with fewer end boards
         * than mtop allows; the last step covers them, so they are skipped. */
        int reach = target_reachable(&root);
        /* Cleared-row tiers (-p): L = lhi .. MINCLEAR, each with every tier of -W. */
        int lhi = MINCLEAR;
        if (PREFER_L >= 0) {
            int ltop = (board_cells(&root) + 4 * NK) / 10;
            lhi = PREFER_L < ltop ? PREFER_L : ltop;
            if (lhi < MINCLEAR) lhi = MINCLEAR;
        }
        int nlt = lhi - MINCLEAR + 1;
        for (int m = 0; m <= mtop && !width_cut; m++) {
            if (SKIP_UNREACHABLE && !reach && m > 0 && m < mtop) continue;
            int nt = m == 0 ? 1 : NTIER * nlt;
            for (int tj = 0; tj < nt && !width_cut; tj++) {
                int ti = tj % NTIER, lt = m ? lhi - tj / NTIER : 0;
                QSpec q = {dw, m, m ? TIER_H[ti] : -1, m ? TIER_K[ti] : -1, 0, lt};
                /* -P: nodes for this step (m, tier); with -p and -B the last
                 * cleared-row tier takes what is left of the width budget. */
                uint64_t sbud = PREFER_L >= 0 && m && lt == MINCLEAR && BUDGET ? 0 : STEP_BUDGET;
                uint64_t sleft = sbud;
                for (;;) {
                    if (BUDGET && left == 0) { width_cut = 1; break; }
                    if (sbud && sleft == 0) { step_cut = 1; break; }
                    uint64_t used, lim = BUDGET ? left : 0;
                    if (sbud && (!lim || sleft < lim)) lim = sleft;
                    int complete;
                    double t0 = now_s();
                    int r = query_sets(&root, q, lim, &used, m ? QCAP : 1, &complete);
                    own += now_s() - t0;
                    if (BUDGET) left = used >= left ? 0 : left - used;
                    if (sbud) sleft = used >= sleft ? 0 : sleft - used;
                    if (r < 0) {
                        if (now_s() > DEADLINE) goto abort;
                        if (BUDGET && left == 0) width_cut = 1;
                        else step_cut = 1;
                        break;
                    }
                    if (r == 0) break;
                    found_here = 1;
                    /* Try the collected end sets, lowest and fewest holes first. */
                    int nsets = r, order[QCAP_MAX];
                    uint64_t key[QCAP_MAX];
                    for (int i = 0; i < nsets; i++) {
                        uint64_t hmax = 0, hol = 0, cmax = 0;
                        for (int u = 0; u < QSET_SZ[i]; u++) {
                            uint64_t h = (uint64_t)board_height(&QSET[i][u]), cl = (uint64_t)board_cells(&QSET[i][u]);
                            if (h > hmax) hmax = h;
                            if (cl > cmax) cmax = cl;
                            hol += (uint64_t)board_holes(&QSET[i][u]);
                        }
                        key[i] = hmax << 16 | (hol > 255 ? 255 : hol) << 8 | QSET_SZ[i];
                        if (PREFER_L >= 0) key[i] |= cmax << 24; /* fewest cells (most rows cleared) first */
                        int a = i;
                        while (a > 0 && key[order[a - 1]] > key[i]) { order[a] = order[a - 1]; a--; }
                        order[a] = i;
                    }
                    /* heap copy: nested visits run their own queries */
                    Board (*sets)[MAXD] = malloc(sizeof(Board) * MAXD * (size_t)nsets);
                    uint8_t sz[QCAP_MAX], sw[QCAP_MAX];
                    if (!sets) { perror("sets"); exit(1); }
                    for (int i = 0; i < nsets; i++) {
                        memcpy(sets[i], QSET[order[i]], sizeof(Board) * MAXD);
                        sz[i] = QSET_SZ[order[i]];
                        sw[i] = QSET_W[order[i]];
                    }
                    for (int i = 0; i < nsets; i++) {
                        int32_t e[MAXD];
                        int n = sz[i], bad = 0;
                        for (int u = 0; u < n; u++) {
                            e[u] = (int32_t)close_insert(&sets[i][u]);
                            bad |= ST[e[u]] == CD || ST[e[u]] == CU;
                        }
                        if (bad) continue;
                        int folds = 0;
                        for (int u = 0; u < n; u++) folds += ok_status(ST[e[u]]);
                        int t = try_set(e, n, depth);
                        if (t == -2) { free(sets); goto abort; }
                        if (t == 1) {
                            free(sets);
                            hist_add(m == 0 ? 0 : m == 1 ? 1 : 2, own);
                            WSTAT[dw][0]++;
                            ds_accept(depth, &root, e, n, folds, 0);
                            accept(idx, e, n, sw[i]);
                            res = 1;
                            goto done;
                        }
                    }
                    free(sets);
                    if (complete) break;
                }
            }
        }
        WSTAT[dw][found_here ? 0 : width_cut || step_cut || mtop < dw ? 2 : 1]++;
        if (dw == DMAX) {
            unk = width_cut || step_cut || mtop < dw;
            exhausted_top = !unk;
        }
    }
    if (exhausted_top && nunk > 0 && !RESTRICTED) {
        /* Exactness: the last queries excluded unknown boards; dead only if none exists even with them. */
        QSpec q = {DMAX, DMAX, HLIM, KHOLES, 1, 0};
        uint64_t used;
        double t0 = now_s();
        int r = query(&root, q, BUDGET, &used);
        own += now_s() - t0;
        if (r < 0 && now_s() > DEADLINE) goto abort;
        if (r != 0) unk = 1;
    }
    /* Under a restriction (-N, -C) a failed board is unknown, never dead. */
    PERSIST[idx] = (uint8_t)(unk ? 1 : RESTRICTED ? 2 : 0);
    if (RESTRICTED) unk = 1;
    ST[idx] = unk ? CU : CD;
    if (unk) nunk++;
    else ndead++;
    DS_FAIL[depth < DSMAX ? depth : DSMAX - 1]++;
    hist_add(unk ? 4 : 3, own);
    TB_STALE++;
    if (USED[idx]) invalidate();
    if (TB_STALE > 4096) tb_compact();
    res = 0;
done:
    nstack--;
    depth_now = depth ? (uint32_t)depth - 1 : 0;
    if (CLOSE_DIR && now_s() - last_ckpt > 120) {
        last_ckpt = now_s();
        write_state();
    }
    if (now_s() - last_progress > 30) {
        last_progress = now_s();
        close_progress_now();
    }
    return res;
abort:
    ST[idx] = CW;
    nstack--;
    ABORT = 1;
    return -2;
}

/* ---- checkpoint: dead boards, unknown boards (with the budget that cut them) and known strategies */

static char TIER_STR[256];

static void header_line(char *buf, size_t n) {
    int o = snprintf(buf, n, "# lattice-close kinds=%u dmax=%d H=%d K=%d M=%d | D=%d B=%llu tiers=%s", KINDS, DMAX, HLIM, KHOLES,
                     MIRROR, D, (unsigned long long)BUDGET, TIER_STR);
    if ((RESTRICTED || PREFER_L >= 0) && o > 0 && (size_t)o < n)
        snprintf(buf + o, n - (size_t)o, " restrict=N%d,C%d prefer=%d", NEWHOLES, MINCLEAR, PREFER_L);
}

static void write_state(void) {
    if (!CLOSE_DIR) return;
    ckpt_busy = 1;
    char path[4096], tmp[4096], hdr[512];
    mkdir(CLOSE_DIR, 0755);
    snprintf(path, sizeof path, "%s/state.txt", CLOSE_DIR);
    snprintf(tmp, sizeof tmp, "%s/state.txt.tmp", CLOSE_DIR);
    FILE *f = fopen(tmp, "w");
    if (!f) { perror("state"); ckpt_busy = 0; return; }
    header_line(hdr, sizeof hdr);
    fprintf(f, "%s\n", hdr);
    for (uint32_t k = 0; k < MEMO.count; k++) {
        if (ST[k] == CD) { fprintf(f, "X "); print_board(f, &MEMO.boards[k]); fprintf(f, "\n"); }
        else if (ST[k] == CU && PERSIST[k] == 1) {
            fprintf(f, "U %llu ", (unsigned long long)BUDGET);
            print_board(f, &MEMO.boards[k]);
            fprintf(f, "\n");
        } else if (ST[k] == CU && PERSIST[k] == 2) { /* failed under the restriction: unknown, never dead */
            fprintf(f, "N %d %d ", NEWHOLES, MINCLEAR);
            print_board(f, &MEMO.boards[k]);
            fprintf(f, "\n");
        }
        if (HASHINT[k]) {
            int n = 0;
            for (int u = 0; u < MAXD; u++) n += ENDS[(uint64_t)k * MAXD + u] >= 0;
            fprintf(f, "A %d %d ", WIDTH[k], n);
            print_board(f, &MEMO.boards[k]);
            for (int u = 0; u < MAXD; u++) {
                int32_t e = ENDS[(uint64_t)k * MAXD + u];
                if (e < 0) continue;
                fprintf(f, " ");
                print_board(f, &MEMO.boards[e]);
            }
            fprintf(f, "\n");
        }
    }
    fclose(f);
    rename(tmp, path);
    ckpt_busy = 0;
}

static int read_board(char **p, Board *b) {
    for (int k = 0; k < 10; k++) {
        char *q;
        unsigned long v = strtoul(*p, &q, 10);
        if (q == *p) return 0;
        b->c[k] = (uint32_t)v;
        *p = q;
    }
    return 1;
}

static void load_state(void) {
    char path[4096], hdr[512], line[8192];
    snprintf(path, sizeof path, "%s/state.txt", CLOSE_DIR);
    FILE *f = fopen(path, "r");
    if (!f) return;
    header_line(hdr, sizeof hdr);
    if (!fgets(line, sizeof line, f)) { fclose(f); return; }
    char *bar = strchr(hdr, '|'), *lbar = strchr(line, '|');
    size_t keylen = (size_t)(bar - hdr);
    if (!lbar || (size_t)(lbar - line) != keylen || strncmp(line, hdr, keylen)) {
        fprintf(stderr, "state.txt was written with other flags (%.*s); refusing to resume\n", (int)strcspn(line, "\n"), line);
        exit(2);
    }
    int same_tiers = strstr(line, TIER_STR) != NULL;
    uint64_t nx = 0, nu = 0, na = 0;
    while (fgets(line, sizeof line, f)) {
        char *p = line + 2;
        Board b;
        if (line[0] == 'X') {
            if (!read_board(&p, &b)) continue;
            uint32_t i = close_insert(&b);
            if (ST[i] != CD) { ST[i] = CD; ndead++; nx++; }
        } else if (line[0] == 'U') {
            char *q;
            unsigned long long bud = strtoull(p, &q, 10);
            p = q;
            if (!read_board(&p, &b)) continue;
            if (!BUDGET || bud < BUDGET || !same_tiers) continue; /* retried with this run's budget */
            uint32_t i = close_insert(&b);
            if (ST[i] == CW) { ST[i] = CU; PERSIST[i] = 1; nunk++; nu++; }
        } else if (line[0] == 'N') {
            /* Failed under restriction (nh, mc): kept unknown only under the same or a tighter restriction. */
            char *q;
            int nh = (int)strtol(p, &q, 10);
            p = q;
            int mc = (int)strtol(p, &q, 10);
            p = q;
            if (!read_board(&p, &b)) continue;
            int tighter = RESTRICTED && (nh < 0 || (NEWHOLES >= 0 && NEWHOLES <= nh)) && MINCLEAR >= mc;
            if (!tighter) continue;
            uint32_t i = close_insert(&b);
            if (ST[i] == CW) { ST[i] = CU; PERSIST[i] = 2; nunk++; nu++; }
        } else if (line[0] == 'A') {
            char *q;
            int w = (int)strtol(p, &q, 10);
            p = q;
            int n = (int)strtol(p, &q, 10);
            p = q;
            if (n < 1 || n > MAXD || !read_board(&p, &b)) continue;
            Board e[MAXD];
            int ok = 1;
            for (int u = 0; u < n && ok; u++) ok = read_board(&p, &e[u]);
            if (!ok) continue;
            uint32_t i = close_insert(&b);
            for (int u = 0; u < MAXD; u++) ENDS[(uint64_t)i * MAXD + u] = -1;
            for (int u = 0; u < n; u++) {
                int32_t x = (int32_t)close_insert(&e[u]);
                ENDS[(uint64_t)i * MAXD + u] = x;
            }
            HASHINT[i] = 1;
            WIDTH[i] = (uint8_t)w;
            na++;
        }
    }
    fclose(f);
    fprintf(stderr, "resumed %s: dead=%llu unknown=%llu strategies=%llu\n", path, (unsigned long long)nx,
            (unsigned long long)nu, (unsigned long long)na);
}

/* ---- output: re-find every member's strategy into exactly its end set */

static void tset_reset(void) {
    if (TSET.boards) {
        free(TSET.boards);
        free(TSET.slots);
    }
    memo_init(&TSET);
    tb_clear(1);
}

static void tset_add(const Board *b) {
    Board cb = canon(b);
    if (memo_find(&TSET, &cb) >= 0) return;
    int64_t i = memo_insert(&TSET, &cb, 0xFFFFFFFFu);
    tb_add(1, (uint32_t)i, &cb);
}

static long write_strategy_rows(FILE *f, const Board *root) { return write_strategy(f, root); }

static int emit_close(const char *outdir) {
    double t2 = now_s();
    uint32_t *fam = malloc(sizeof(uint32_t) * MEMO.count);
    uint8_t *in = calloc(MEMO.count, 1);
    uint32_t n = 0;
    fam[n++] = ROOT_IDX;
    in[ROOT_IDX] = 1;
    for (uint32_t h = 0; h < n; h++) {
        uint32_t k = fam[h];
        if (ST[k] != CA) { fprintf(stderr, "emit: member %u is not accepted\n", k); return 4; }
        for (int u = 0; u < MAXD; u++) {
            int32_t e = ENDS[(uint64_t)k * MAXD + u];
            if (e >= 0 && !in[e]) { in[e] = 1; fam[n++] = (uint32_t)e; }
        }
    }
    char path[4096];
    mkdir(outdir, 0755);
    snprintf(path, sizeof path, "%s/family.txt", outdir);
    FILE *ff = fopen(path, "w");
    snprintf(path, sizeof path, "%s/table.txt", outdir);
    FILE *ft = fopen(path, "w");
    snprintf(path, sizeof path, "%s/plans.txt", outdir);
    FILE *fp = fopen(path, "w");
    if (!ff || !ft || !fp) { perror("output"); return 1; }
    fprintf(ft, "# family-lattice-close kinds=%u D=%d DMAX=%d H=%d K=%d mirror=%d members=%u\n", KINDS, D, DMAX, HLIM, KHOLES,
            MIRROR, n);
    long edges = 0;
    int wmax = 0;
    DEADLINE = now_s() + 1e9;
    TMODE = 1;
    for (uint32_t m = 0; m < n; m++) {
        uint32_t k = fam[m];
        tset_reset();
        for (int u = 0; u < MAXD; u++)
            if (ENDS[(uint64_t)k * MAXD + u] >= 0) tset_add(&MEMO.boards[ENDS[(uint64_t)k * MAXD + u]]);
        QSpec q = {WIDTH[k] ? WIDTH[k] : D, 0, -1, -1, 0, 0};
        uint64_t used;
        int r = query(&MEMO.boards[k], q, 0, &used);
        if (r != 1) { fprintf(stderr, "emit: member %u: its strategy was not re-found (r=%d)\n", m, r); return 4; }
        long rows = write_strategy_rows(ft, &MEMO.boards[k]);
        if (rows < 0) { fprintf(stderr, "emit: replay of member %u failed\n", m); return 4; }
        edges += rows;
        if (q_w > wmax) wmax = q_w;
        fprintf(ff, "1 ");
        print_board(ff, &MEMO.boards[k]);
        fprintf(ff, "\n");
        print_board(fp, &MEMO.boards[k]);
        fprintf(fp, " | width %d | ends", q_w);
        for (int u = 0; u < q_n; u++) {
            fprintf(fp, " ");
            print_board(fp, &q_end[u]);
            fprintf(fp, u + 1 < q_n ? " ;" : "");
        }
        fprintf(fp, " | h=%d holes=%d\n", board_height(&MEMO.boards[k]), board_holes(&MEMO.boards[k]));
    }
    TMODE = 0;
    fclose(ff);
    fclose(ft);
    fclose(fp);
    printf("FAMILY size=%u table_edges=%ld max_width=%d mirror=%d dir=%s secs=%.1f\n", n, edges, wmax, MIRROR, outdir,
           now_s() - t2);
    fflush(stdout);
    free(fam);
    free(in);
    return 0;
}

static void parse_tiers(const char *v) {
    NTIER = 0;
    const char *p = v;
    while (p && *p && NTIER < 15) {
        char *q;
        int h = (int)strtol(p, &q, 10);
        if (*q != ':') usage();
        int k = (int)strtol(q + 1, &q, 10);
        TIER_H[NTIER] = h;
        TIER_K[NTIER] = k;
        NTIER++;
        p = *q == ',' ? q + 1 : NULL;
    }
}

/* Tiers ascend and end with (H, K), so the last query of each m allows every end board. */
static void finish_tiers(void) {
    int m = 0;
    for (int t = 0; t < NTIER; t++) {
        int h = TIER_H[t] < HLIM ? TIER_H[t] : HLIM, k = TIER_K[t] < KHOLES ? TIER_K[t] : KHOLES;
        if (m && h <= TIER_H[m - 1] && k <= TIER_K[m - 1]) continue;
        if (h == HLIM && k == KHOLES) continue;
        TIER_H[m] = h;
        TIER_K[m] = k;
        m++;
    }
    TIER_H[m] = HLIM;
    TIER_K[m] = KHOLES;
    NTIER = m + 1;
    int o = 0;
    TIER_STR[0] = 0;
    for (int t = 0; t < NTIER; t++)
        o += snprintf(TIER_STR + o, sizeof TIER_STR - (size_t)o, t ? ",%d:%d" : "%d:%d", TIER_H[t], TIER_K[t]);
}

static void print_stats(void) {
    static const char *names[6] = {"accepted_into_family", "accepted_one_new", "accepted_two_plus_new", "dead",
                                   "unknown", "accepted_from_hint"};
    printf("TIMES own query seconds per board, buckets <0.01 <0.1 <1 <10 <60 >=60:\n");
    for (int r = 0; r < 6; r++) {
        uint64_t tot = 0;
        for (int b = 0; b < 6; b++) tot += HIST[r][b];
        printf("  %-22s n=%llu", names[r], (unsigned long long)tot);
        for (int b = 0; b < 6; b++) printf(" %llu", (unsigned long long)HIST[r][b]);
        printf(" mean=%.3fs\n", tot ? HIST_T[r] / (double)tot : 0.0);
    }
    for (int w = D; w <= DMAX; w++)
        printf("WIDTH_STAT D'=%d boards_with_a_strategy_found=%llu exhausted_none=%llu cut=%llu\n", w,
               (unsigned long long)WSTAT[w][0], (unsigned long long)WSTAT[w][1], (unsigned long long)WSTAT[w][2]);
    fflush(stdout);
}

/* LATTICE_STRATEGIES: the strategy of every accepted board, re-found into
 * exactly its end set (as emit_close does), as FamilyTable R/E/L blocks. */
static void dump_strategies(const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return; }
    double t2 = now_s(), save = DEADLINE;
    long ok = 0, bad = 0;
    TMODE = 1;
    for (uint32_t k = 0; k < MEMO.count; k++) {
        if (ST[k] != CA) continue;
        tset_reset();
        for (int u = 0; u < MAXD; u++)
            if (ENDS[(uint64_t)k * MAXD + u] >= 0) tset_add(&MEMO.boards[ENDS[(uint64_t)k * MAXD + u]]);
        QSpec q = {WIDTH[k] ? WIDTH[k] : D, 0, -1, -1, 0, 0};
        uint64_t used;
        DEADLINE = now_s() + 120;
        int r = query(&MEMO.boards[k], q, 0, &used);
        if (r != 1 || write_strategy_rows(f, &MEMO.boards[k]) < 0) {
            bad++;
            fprintf(stderr, "strategies: board %u not re-found (r=%d)\n", k, r);
            continue;
        }
        ok++;
    }
    TMODE = 0;
    DEADLINE = save;
    fclose(f);
    printf("STRATEGIES written=%ld not_refound=%ld file=%s secs=%.1f\n", ok, bad, path, now_s() - t2);
    fflush(stdout);
}

static int run_close(const char *outdir, const Board *root) {
    T0 = now_s();
    DEADLINE = T0 + SECONDS;
    last_progress = T0;
    last_ckpt = T0;
    if (!DMAX) DMAX = D;
    if (!NTIER) parse_tiers("2:0,4:1,6:2");
    finish_tiers();
    memo_init(&MEMO);
    CLOSE_DIR = outdir;
    ROOT_IDX = close_insert(root);
    load_state();
    progress_on = 0;
    PROGRESS_HOOK = close_hook;
    printf("CLOSE kinds=%u D=%d DMAX=%d H=%d K=%d mirror=%d B=%llu L=%d m_cap=%d tiers=%s threads=%d root=", KINDS, D, DMAX,
           HLIM, KHOLES, MIRROR, (unsigned long long)BUDGET, DEPTH_LIMIT, MAXNEW_CAP, TIER_STR, THREADS);
    print_board(stdout, root);
    printf("\n");
    if (RESTRICTED || PREFER_L >= 0)
        printf("CLOSE_FLAGS restrict: -N %d -C %d (%s) prefer: -p %d (cleared-row tiers for new end boards)\n", NEWHOLES,
               MINCLEAR, RESTRICTED ? "a restriction: no board is ever dead, only FOUND or TIME_CUT" : "none", PREFER_L);
    fflush(stdout);
    if (ST[ROOT_IDX] == CU) { ST[ROOT_IDX] = CW; nunk--; } /* the root itself is always retried */
    int r = ST[ROOT_IDX] == CD ? 0 : visit(ROOT_IDX, 0);
    PROGRESS_HOOK = NULL;
    if (ABORT) /* deadline: the boards left gray go back to white */
        for (uint32_t k = 0; k < MEMO.count; k++)
            if (ST[k] == CG) ST[k] = CW;
    write_state();
    const char *status = r == 1 ? "FOUND" : (r == 0 && ST[ROOT_IDX] == CD && !RESTRICTED) ? "EXHAUSTED" : "TIME_CUT";
    printf("CLOSE_RESULT status=%s accepted=%u dead=%u unknown=%u (budget or depth cuts: %llu by depth) visits=%llu "
           "queries=%llu nodes=%llu boards=%u max_stack_depth=%u deepest_accept_at_stack=%u secs=%.1f\n",
           status, nacc, ndead, nunk, (unsigned long long)depth_cuts, (unsigned long long)visits,
           (unsigned long long)QUERIES, (unsigned long long)QUERY_NODES, MEMO.count, depth_max, accepted_depth_max,
           now_s() - T0);
    if (r != 1 && strcmp(status, "EXHAUSTED") && !RESTRICTED)
        printf("NOTE TIME_CUT proves nothing (deadline, node budget -B or depth limit -L cut some board)\n");
    if (r != 1 && RESTRICTED)
        printf("NOTE restricted run (-N %d, -C %d): a board that failed is unknown, never dead; TIME_CUT here proves nothing%s\n",
               NEWHOLES, MINCLEAR, ST[ROOT_IDX] == CD ? " (the root is dead in the checkpoint of an earlier unrestricted run)" : "");
    print_stats();
    print_depth_stats();
    if (getenv("LATTICE_STRATEGIES")) dump_strategies(getenv("LATTICE_STRATEGIES"));
    if (r != 1) return 0;
    return emit_close(outdir);
}

/* target: one targeted query from -b ROOT into the boards of -T FILE (ten columns per line),
 * with at most -m new end boards (height <= H, holes <= K). */
static int run_target(const Board *root, const char *tfile, int maxnew) {
    T0 = now_s();
    DEADLINE = T0 + SECONDS;
    memo_init(&MEMO);
    st_fit();
    tset_reset();
    FILE *f = fopen(tfile, "r");
    if (!f) { perror(tfile); return 2; }
    char line[4096];
    int nt = 0;
    while (fgets(line, sizeof line, f)) {
        char *p = line;
        Board b;
        if (read_board(&p, &b)) { tset_add(&b); nt++; }
    }
    fclose(f);
    TMODE = 1;
    progress_on = 0;
    /* -W h:k: the new end boards are limited to that tier (default: H, K) */
    QSpec q = {D, maxnew > 0 ? maxnew : 0, maxnew > 0 ? (NTIER ? TIER_H[0] : HLIM) : -1, maxnew > 0 ? (NTIER ? TIER_K[0] : KHOLES) : -1, 0,
               MINCLEAR};
    uint64_t used = 0;
    int r = 0, lt = MINCLEAR, lhi = MINCLEAR;
    if (PREFER_L >= 0 && maxnew > 0) {
        int ltop = (board_cells(root) + 4 * NK) / 10;
        lhi = PREFER_L < ltop ? PREFER_L : ltop;
        if (lhi < MINCLEAR) lhi = MINCLEAR;
    }
    /* -p: one query per cleared-row tier, most rows first; the last tier is -C (default 0). */
    for (lt = lhi; lt >= MINCLEAR; lt--) {
        uint64_t u1 = 0;
        double t1 = now_s();
        q.minclear = lt;
        LAST_ANODES = 0;
        r = query(root, q, BUDGET, &u1);
        used += u1;
        if (lhi > MINCLEAR || PREFER_L >= 0)
            printf("TARGET_TIER rows>=%d status=%s nodes=%llu secs=%.3f\n", lt,
                   r == 1 ? "EXISTS" : r == 0 ? "NONE (tier restricted: proves nothing about the class)" : "CUT (proves nothing)",
                   (unsigned long long)u1, now_s() - t1);
        if (r == 1 || now_s() > DEADLINE) break;
    }
    int restricted = NEWHOLES >= 0 || (MINCLEAR > 0 && maxnew > 0);
    const char *none = restricted ? "NONE (restricted by -N/-C: proves nothing)" : "NONE";
    printf("TARGET kinds=%u D=%d H=%d K=%d targets=%d maxnew=%d status=%s nodes=%llu alive_nodes=%llu max_filled=%d/%d secs=%.3f",
           KINDS, D, HLIM, KHOLES, nt, maxnew, r == 1 ? "EXISTS" : r == 0 ? none : "CUT", (unsigned long long)used,
           (unsigned long long)LAST_ANODES, LAST_MAXFILL, NSUB - 1, now_s() - T0);
    if (r == 1 && (RESTRICTED || PREFER_L >= 0)) printf(" rows_tier=%d", q.minclear);
    if (r == 1) {
        Board e[MAXD];
        for (int u = 0; u < q_n; u++) e[u] = q_end[u];
        sort_boards(e, q_n);
        printf(" width=%d ends=", q_w);
        for (int u = 0; u < q_n; u++) {
            print_board(stdout, &e[u]);
            if (u + 1 < q_n) printf(" ; ");
        }
    }
    printf("\n");
    if (r == 1 && getenv("LATTICE_STRATEGY")) {
        FILE *g = fopen(getenv("LATTICE_STRATEGY"), "w");
        long rows = g ? write_strategy(g, root) : -1;
        if (g) fclose(g);
        printf("STRATEGY written to %s (%ld E rows)\n", getenv("LATTICE_STRATEGY"), rows);
    }
    return 0;
}

/* ------------------------------------------------------------------ main */

/* ------------------------------------------------------------------ sat mode (build with -DLATTICE_Z3 ... -lz3)
 *
 * lattice sat -k MASK -d D -H H [-K HOLES] [-b c0,..,c9] [-s SECONDS]
 *   environment: LATTICE_SAT_CHUNK=C (successors added per refinement, default 4),
 *                LATTICE_STRATEGY=FILE (write the strategy found as table rows)
 *
 * The class as a propositional formula F: x(S, b) says b is in boards(S);
 * x(∅, root); for every board b of S and kind p outside S,
 *     x(S, b) -> OR { x(S + p, y) : y a successor of b under p (height <= H) };
 * at most D of the x(S, .) (sequential counter); no end board with more than
 * HOLES holes. Its models are exactly the width-D strategies (boards(S) = the
 * true x(S, .)), so F is satisfiable iff one exists.
 *
 * F is far too large to write (hundreds of millions of variables at H = 8),
 * so it is built lazily and solved incrementally with z3. The implication of
 * (S, b, p) is held as  x(S, b) -> y1 | .. | yk | g,  where y1..yk are the
 * successors added so far and g is a fresh selector standing for the rest.
 * Each round solves under the assumptions "every open selector is false":
 *  - SAT: every true x has a true added successor for every kind, so the true
 *    x reachable from the root form a strategy; it is replayed with play()
 *    and reported EXISTS.
 *  - UNSAT with an empty core: the clauses alone are unsatisfiable. Each
 *    clause is implied by F (an implication with its selector is weaker than
 *    F's; a clause with more successors added and no selector is F's own;
 *    cardinality over a subset of the variables of S is implied by F's), so F
 *    is unsatisfiable: NONE, exact for the class and the limits.
 *  - UNSAT with a core: for every selector in the core the next C successors
 *    (lowest badness first, and every successor that already has a variable)
 *    are added in a new clause with a new selector (none once all are in);
 *    the old selector is no longer assumed, so its clause is void.
 * Every refinement adds a successor, so the rounds are finite. */
#ifdef LATTICE_Z3
#include <z3.h>

typedef struct { uint32_t board; uint8_t S; uint64_t o0; Z3_ast a; } SVar;
typedef struct { uint64_t var; int j; uint32_t next, n; Board *succ; Z3_ast g, ng; } SObl; /* succ: computed at the first refinement */
static SVar *SV;
static uint64_t SVN, SVCAP, *SVH, SVHCAP;
static SObl *SO;
static uint64_t SON, SOCAP;
static Z3_context ZC;
static Z3_solver ZS;
static Z3_ast CNT[128][MAXD];
static uint32_t CNTN[128];
static uint64_t ZCLAUSES = 0, ZREFINE = 0;
static int64_t *NGMAP; /* ast id of a negated selector -> obligation */
static uint64_t NGMAPN;
static int SCHUNK = 4;

static Z3_ast zkeep(Z3_ast a) { Z3_inc_ref(ZC, a); return a; }
static void zdrop(Z3_ast a) { Z3_dec_ref(ZC, a); }
static Z3_ast zbool(void) { return zkeep(Z3_mk_fresh_const(ZC, "g", Z3_mk_bool_sort(ZC))); }
static Z3_ast znot(Z3_ast a) { return zkeep(Z3_mk_not(ZC, a)); }

/* Asserts the clause; the literals stay owned by the caller. */
static void zclause(Z3_ast *lits, int n) {
    Z3_ast c = n == 1 ? lits[0] : zkeep(Z3_mk_or(ZC, (unsigned)n, lits));
    Z3_solver_assert(ZC, ZS, c);
    if (n > 1) zdrop(c);
    ZCLAUSES++;
}

static uint64_t sv_key(int S, uint32_t b) { return ((uint64_t)b << 7 | (uint64_t)S) + 1; }
static uint64_t sv_hash(uint64_t k) { k *= 0x9E3779B97F4A7C15ull; return k ^ (k >> 29); }

static int64_t sv_find(int S, uint32_t b) {
    if (!SVHCAP) return -1;
    uint64_t k = sv_key(S, b);
    for (uint64_t j = sv_hash(k) & (SVHCAP - 1);; j = (j + 1) & (SVHCAP - 1)) {
        uint64_t v = SVH[j];
        if (!v) return -1;
        if (sv_key(SV[v - 1].S, SV[v - 1].board) == k) return (int64_t)(v - 1);
    }
}

static void sv_rehash(uint64_t cap) {
    free(SVH);
    SVH = calloc(cap, sizeof(uint64_t));
    if (!SVH) { perror("sat vars"); exit(1); }
    SVHCAP = cap;
    for (uint64_t i = 0; i < SVN; i++) {
        uint64_t j = sv_hash(sv_key(SV[i].S, SV[i].board)) & (cap - 1);
        while (SVH[j]) j = (j + 1) & (cap - 1);
        SVH[j] = i + 1;
    }
}

static void so_open(Tab *t, uint64_t var, int j);

/* The id of a board already in the table, or -1 (never inserts). */
static int64_t tab_find(const Tab *t, const Board *b) {
    for (uint64_t i = board_hash(b) & (t->nslot - 1);; i = (i + 1) & (t->nslot - 1)) {
        uint32_t s = t->slot[i];
        if (!s) return -1;
        if (!board_cmp(&t->b[s - 1], b)) return s - 1;
    }
}

static int64_t sv_findb(const Tab *t, int S, const Board *b) {
    int64_t id = tab_find(t, b);
    return id < 0 ? -1 : sv_find(S, (uint32_t)id);
}

/* The variable of (S, b); a new one gets its counter clauses and, for every
 * kind left, an implication holding only its selector. */
static uint64_t sv_get(Tab *t, int S, uint32_t b) {
    int64_t f = sv_find(S, b);
    if (f >= 0) return (uint64_t)f;
    if (SVN == SVCAP) {
        SVCAP = SVCAP ? SVCAP * 2 : 1u << 16;
        SV = realloc(SV, sizeof(SVar) * SVCAP);
        if (!SV) { perror("sat vars"); exit(1); }
    }
    if ((SVN + 1) * 2 > SVHCAP) sv_rehash(SVHCAP ? SVHCAP * 2 : 1u << 17);
    uint64_t i = SVN++;
    SV[i].S = (uint8_t)S;
    SV[i].board = b;
    SV[i].o0 = SON;
    SV[i].a = zkeep(Z3_mk_const(ZC, Z3_mk_int_symbol(ZC, (int)i), Z3_mk_bool_sort(ZC)));
    uint64_t h = sv_hash(sv_key(S, b)) & (SVHCAP - 1);
    while (SVH[h]) h = (h + 1) & (SVHCAP - 1);
    SVH[h] = i + 1;
    Z3_ast nx = znot(SV[i].a), cur[MAXD], l[3];
    if (S == FULLS && t->holes[b] > KHOLES) {
        zclause(&nx, 1);
        zdrop(nx);
        return i;
    }
    for (int k = 0; k < D; k++) cur[k] = zbool();
    l[0] = nx, l[1] = cur[0];
    zclause(l, 2);
    if (CNTN[S]) {
        for (int k = 0; k < D; k++) {
            l[0] = znot(CNT[S][k]), l[1] = cur[k];
            zclause(l, 2);
            zdrop(l[0]);
        }
        for (int k = 1; k < D; k++) {
            l[0] = nx, l[1] = znot(CNT[S][k - 1]), l[2] = cur[k];
            zclause(l, 3);
            zdrop(l[1]);
        }
        l[0] = nx, l[1] = znot(CNT[S][D - 1]);
        zclause(l, 2);
        zdrop(l[1]);
        for (int k = 0; k < D; k++) zdrop(CNT[S][k]);
    }
    for (int k = 0; k < D; k++) CNT[S][k] = cur[k];
    CNTN[S]++;
    zdrop(nx);
    for (int j = 0; j < NK; j++)
        if (!(S >> j & 1)) so_open(t, i, j);
    return i;
}

static void ngmap_set(Z3_ast ng, int64_t o) {
    unsigned id = Z3_get_ast_id(ZC, ng);
    if (id >= NGMAPN) {
        uint64_t n = NGMAPN ? NGMAPN : 1u << 16;
        while (n <= id) n *= 2;
        NGMAP = realloc(NGMAP, sizeof(int64_t) * n);
        if (!NGMAP) { perror("ngmap"); exit(1); }
        for (uint64_t z = NGMAPN; z < n; z++) NGMAP[z] = -1;
        NGMAPN = n;
    }
    NGMAP[id] = o;
}

typedef struct { uint32_t bad, id; } SOrd; /* id: index into a local board array */
static int sord_cmp(const void *a, const void *b) {
    const SOrd *x = a, *y = b;
    return x->bad != y->bad ? (x->bad < y->bad ? -1 : 1) : (x->id > y->id) - (x->id < y->id);
}

/* A new obligation (var, kind j): x -> g, its successors ordered by badness. */
static void so_open(Tab *t, uint64_t var, int j) {
    if (SON == SOCAP) {
        SOCAP = SOCAP ? SOCAP * 2 : 1u << 16;
        SO = realloc(SO, sizeof(SObl) * SOCAP);
        if (!SO) { perror("sat obligations"); exit(1); }
    }
    uint64_t o = SON++;
    Board src = t->b[SV[var].board];
    int m = 0;
    for (int k = 0; k < NMOV[j] && !m; k++) { /* is there any successor at all */
        Board nb;
        int lines;
        m = play(&src, PIECE[j], MOV[j][k].rot, MOV[j][k].col, &nb, &lines) == OUT_PLAYED && board_height(&nb) <= HLIM &&
            (NEWHOLES < 0 || board_holes(&nb) <= board_holes(&src) + NEWHOLES);
    }
    SO[o].var = var;
    SO[o].j = j;
    SO[o].next = 0;
    SO[o].n = 0;
    SO[o].succ = NULL;
    Z3_ast nx = znot(SV[var].a);
    if (m == 0) { /* no placement: the board cannot be in the strategy */
        SO[o].g = SO[o].ng = NULL;
        zclause(&nx, 1);
        zdrop(nx);
        return;
    }
    SO[o].g = zbool();
    SO[o].ng = znot(SO[o].g);
    ngmap_set(SO[o].ng, (int64_t)o);
    Z3_ast l[2] = {nx, SO[o].g};
    zclause(l, 2);
    zdrop(nx);
}

/* Adds the next chunk of successors of obligation o (see the header). */
static void so_refine(Tab *t, uint64_t o) {
    if (!SO[o].g) return;
    ZREFINE++;
    int S = SV[SO[o].var].S, V = S | 1 << SO[o].j;
    if (!SO[o].succ) { /* the successors as in tab_succ (distinct, height <= H), lowest badness first */
        Board src = t->b[SV[SO[o].var].board], out[MAXMOVES];
        int j = SO[o].j, m = 0;
        for (int k = 0; k < NMOV[j]; k++) {
            Board nb;
            int lines, dup = 0;
            if (play(&src, PIECE[j], MOV[j][k].rot, MOV[j][k].col, &nb, &lines) != OUT_PLAYED) continue;
            if (board_height(&nb) > HLIM) continue;
            if (NEWHOLES >= 0 && board_holes(&nb) > board_holes(&src) + NEWHOLES) continue;
            for (int q = 0; q < m && !dup; q++) dup = !board_cmp(&out[q], &nb);
            if (!dup) out[m++] = nb;
        }
        SOrd ord[MAXMOVES];
        for (int q = 0; q < m; q++) ord[q].id = (uint32_t)q, ord[q].bad = board_badness(&out[q]);
        qsort(ord, (size_t)m, sizeof(SOrd), sord_cmp); /* ties by generation order: deterministic */
        SO[o].succ = malloc(sizeof(Board) * (m ? m : 1));
        if (!SO[o].succ) { perror("sat succ"); exit(1); }
        for (int q = 0; q < m; q++) SO[o].succ[q] = out[ord[q].id];
        SO[o].n = (uint32_t)m;
    }
    uint32_t stop = SO[o].next + (uint32_t)SCHUNK;
    if (stop > SO[o].n) stop = SO[o].n;
    for (uint32_t q = SO[o].next; q < stop; q++) {
        Board nb = SO[o].succ[q];
        sv_get(t, V, tab_id(t, &nb)); /* may move SV and SO */
    }
    SO[o].next = stop;
    Z3_ast lits[MAXMOVES + 2];
    int n = 0, rest = 0;
    lits[n++] = znot(SV[SO[o].var].a);
    for (uint32_t q = 0; q < SO[o].n; q++) {
        int64_t y = sv_findb(t, V, &SO[o].succ[q]);
        if (y >= 0) lits[n++] = SV[y].a;
        else rest = 1;
    }
    ngmap_set(SO[o].ng, -1);
    zdrop(SO[o].g);
    zdrop(SO[o].ng);
    SO[o].g = SO[o].ng = NULL;
    if (rest) {
        SO[o].g = zbool();
        SO[o].ng = znot(SO[o].g);
        ngmap_set(SO[o].ng, (int64_t)o);
        lits[n++] = SO[o].g;
    }
    zclause(lits, n);
    zdrop(lits[0]);
}

static int sv_true(Z3_model m, uint64_t i) {
    Z3_ast v;
    if (!Z3_model_eval(ZC, m, SV[i].a, false, &v)) return 0;
    return Z3_get_bool_value(ZC, v) == Z3_L_TRUE;
}

static int run_sat(const Board *root) {
    printf("SAT kinds=%u D=%d H=%d K=%d root=", KINDS, D, HLIM, KHOLES);
    print_board(stdout, root);
    printf("\n");
    fflush(stdout);
    double t0 = now_s();
    T0 = t0;
    if (getenv("LATTICE_SAT_CHUNK")) SCHUNK = atoi(getenv("LATTICE_SAT_CHUNK"));
    if (SCHUNK < 1) SCHUNK = 1;
    Z3_global_param_set("sat.phase", getenv("LATTICE_SAT_PHASE") ? getenv("LATTICE_SAT_PHASE") : "caching");
    Z3_config cfg = Z3_mk_config();
    ZC = Z3_mk_context_rc(cfg);
    Z3_del_config(cfg);
    ZS = Z3_mk_solver_for_logic(ZC, Z3_mk_string_symbol(ZC, "QF_FD"));
    Z3_solver_inc_ref(ZC, ZS);
    Tab t;
    tab_init(&t);
    uint64_t rv = sv_get(&t, 0, tab_id(&t, root));
    zclause(&SV[rv].a, 1);
    uint64_t rounds = 0, lastcore = 0;
    double last = t0;
    const char *status = "CUT (time; proves nothing)";
    uint8_t *seen = NULL;
    for (;;) {
        double left = SECONDS - (now_s() - t0);
        if (left <= 0) break;
        Z3_params pr = Z3_mk_params(ZC);
        Z3_params_inc_ref(ZC, pr);
        Z3_params_set_uint(ZC, pr, Z3_mk_string_symbol(ZC, "timeout"), (unsigned)(left * 1000) + 1);
        Z3_solver_set_params(ZC, ZS, pr);
        Z3_params_dec_ref(ZC, pr);
        uint64_t na = 0;
        Z3_ast *as = malloc(sizeof(Z3_ast) * (SON + 1));
        for (uint64_t o = 0; o < SON; o++)
            if (SO[o].g) as[na++] = SO[o].ng;
        Z3_lbool res = Z3_solver_check_assumptions(ZC, ZS, (unsigned)na, as);
        free(as);
        rounds++;
        if (res == Z3_L_FALSE) {
            Z3_ast_vector cv = Z3_solver_get_unsat_core(ZC, ZS);
            Z3_ast_vector_inc_ref(ZC, cv);
            unsigned cn = Z3_ast_vector_size(ZC, cv);
            uint64_t *list = malloc(sizeof(uint64_t) * (cn + 1)), ln = 0;
            for (unsigned k = 0; k < cn; k++) {
                unsigned id = Z3_get_ast_id(ZC, Z3_ast_vector_get(ZC, cv, k));
                if (id < NGMAPN && NGMAP[id] >= 0) list[ln++] = (uint64_t)NGMAP[id];
            }
            Z3_ast_vector_dec_ref(ZC, cv);
            if (cn == 0) { status = NEWHOLES >= 0 ? "NONE (restricted by -N: proves nothing)" : "NONE (exhausted)"; free(list); break; }
            if (ln != cn) { status = "INTERNAL (unknown core literal)"; free(list); break; }
            for (uint64_t k = 0; k < ln; k++) so_refine(&t, list[k]);
            free(list);
            lastcore = cn;
            double now = now_s();
            if (now - last > 30) {
                last = now;
                fprintf(stderr, "progress sat rounds=%llu vars=%llu open=%llu refinements=%llu clauses=%llu core=%llu boards=%u secs=%.0f\n",
                        (unsigned long long)rounds, (unsigned long long)SVN, (unsigned long long)na,
                        (unsigned long long)ZREFINE, (unsigned long long)ZCLAUSES, (unsigned long long)lastcore, t.n, now - t0);
                fflush(stderr);
            }
            continue;
        }
        if (res != Z3_L_TRUE) break;
        /* SAT: the true variables reachable from the root through true successors */
        Z3_model m = Z3_solver_get_model(ZC, ZS);
        Z3_model_inc_ref(ZC, m);
        seen = calloc(SVN, 1);
        uint64_t *stack = malloc(sizeof(uint64_t) * (SVN + 1)), sn = 0;
        stack[sn++] = rv;
        seen[rv] = 1;
        while (sn) {
            uint64_t i = stack[--sn];
            int S = SV[i].S, nob = 0;
            for (int j = 0; j < NK; j++) {
                if (S >> j & 1) continue;
                const SObl *ob = &SO[SV[i].o0 + nob++];
                for (uint32_t q = 0; q < ob->n; q++) {
                    int64_t y = sv_findb(&t, S | 1 << j, &ob->succ[q]);
                    if (y < 0 || seen[y] || !sv_true(m, (uint64_t)y)) continue;
                    seen[y] = 1;
                    stack[sn++] = (uint64_t)y;
                }
            }
        }
        free(stack);
        Z3_model_dec_ref(ZC, m);
        memset(strat_cnt, 0, sizeof strat_cnt);
        int bad = 0;
        for (uint64_t i = 0; i < SVN && !bad; i++) {
            if (!seen[i]) continue;
            int S = SV[i].S;
            if (strat_cnt[S] == D) bad = 1;
            else strat_b[S][strat_cnt[S]++] = t.b[SV[i].board];
        }
        for (int S = 0; S < NSUB && !bad; S++) sort_boards(strat_b[S], strat_cnt[S]);
        strat_have = !bad;
        status = bad ? "INTERNAL (model is not a strategy)" : "EXISTS";
        break;
    }
    /* independent replay: every board, every kind left, a move into the next set */
    if (strat_have) {
        int ok = strat_cnt[0] == 1 && !board_cmp(&strat_b[0][0], root);
        for (int S = 0; S < NSUB && ok; S++) {
            if (strat_cnt[S] < 1 || strat_cnt[S] > D) ok = 0;
            for (int k = 0; k < strat_cnt[S] && ok; k++) {
                if (board_height(&strat_b[S][k]) > HLIM) ok = 0;
                if (S == FULLS && board_holes(&strat_b[S][k]) > KHOLES) ok = 0;
                for (int j = 0; j < NK && ok; j++) {
                    if (S >> j & 1) continue;
                    int T = S | 1 << j, hit = 0;
                    for (int mv = 0; mv < NMOV[j] && !hit; mv++) {
                        Board nb;
                        int lines;
                        if (play(&strat_b[S][k], PIECE[j], MOV[j][mv].rot, MOV[j][mv].col, &nb, &lines) != OUT_PLAYED) continue;
                        for (int q = 0; q < strat_cnt[T] && !hit; q++) hit = !board_cmp(&strat_b[T][q], &nb);
                    }
                    if (!hit) ok = 0;
                }
            }
        }
        printf("REPLAY %s\n", ok ? "ok" : "FAILED");
        if (!ok) status = "INTERNAL (replay failed)";
        if (ok && getenv("LATTICE_STRATEGY")) {
            FILE *f = fopen(getenv("LATTICE_STRATEGY"), "w");
            long rows = f ? write_strategy(f, root) : -1;
            if (f) fclose(f);
            printf("STRATEGY written to %s (%ld E rows%s)\n", getenv("LATTICE_STRATEGY"), rows, rows < 0 ? ": replay FAILED" : "");
        }
    }
    free(seen);
    printf("WIDTH D'=%d status=%s rounds=%llu vars=%llu refinements=%llu clauses=%llu boards=%u secs=%.1f\n", D, status,
           (unsigned long long)rounds, (unsigned long long)SVN, (unsigned long long)ZREFINE, (unsigned long long)ZCLAUSES, t.n,
           now_s() - t0);
    fflush(stdout);
    return 0;
}
#endif

static void usage(void) {
    fprintf(stderr,
            "usage: lattice root   -k MASK -d D -H H [-K HOLES] [-b c0,..,c9] [-t THREADS] [-s SECONDS] [-x] [-n] [-M]\n"
            "       lattice search -k MASK -d D -H H [-K HOLES] [-c CAP] [-t THREADS] [-s SECONDS] [-w SECONDS] [-e SECONDS] [-O 0|1|2] [-r SEED] [-M] -o OUTDIR\n"
            "       lattice close  -k MASK -d D -H H [-K HOLES] [-X DMAX] [-m MAXNEW] [-W h:k,..] [-B NODES] [-P NODES] [-L DEPTH] [-Q SETS]\n"
            "                      [-A NODES] [-R PIECES] [-V 0|1|2] [-G 0|1] [-J 0|1] [-N NEW] [-C ROWS] [-p LMAX] [-b c0,..,c9] [-t THREADS] [-s SECONDS] [-M] -o OUTDIR\n"
            "       lattice target -k MASK -d D -H H [-K HOLES] [-b c0,..,c9] -T FILE [-m MAXNEW] [-W h:k] [-B NODES] [-N NEW] [-C ROWS] [-p LMAX] [-t THREADS] [-s SECONDS] [-M]\n"
            "       lattice sat    -k MASK -d D -H H [-K HOLES] [-b c0,..,c9] [-N NEW] [-s SECONDS]   (-DLATTICE_Z3 build)\n"
            "       lattice place N SEED\n");
    exit(2);
}

int main(int argc, char **argv) {
    if (argc < 2) usage();
    if (!strcmp(argv[1], "place")) {
        if (argc != 4) usage();
        return run_place(atol(argv[2]), (uint32_t)strtoul(argv[3], NULL, 10));
    }
    int sat_mode = !strcmp(argv[1], "sat");
    int root_mode = !strcmp(argv[1], "root") || sat_mode, close_mode = !strcmp(argv[1], "close"), target_mode = !strcmp(argv[1], "target");
    if (strcmp(argv[1], "search") && !root_mode && !close_mode && !target_mode) usage();
    const char *outdir = NULL, *tfile = NULL;
    int maxnew_arg = 0;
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
        else if (!strcmp(o, "-F")) SUFFIX_R = atoi(v);
        else if (!strcmp(o, "-Y")) SUFFIX_B = strtoull(v, NULL, 10);
        else if (!strcmp(o, "-Z")) SUFFIX_R1 = atoi(v);
        else if (!strcmp(o, "-U")) FILL_ORDER = atoi(v);
        else if (!strcmp(o, "-E")) MINCONF = atoi(v);
        else if (!strcmp(o, "-N")) NEWHOLES = atoi(v);
        else if (!strcmp(o, "-C")) MINCLEAR = atoi(v);
        else if (!strcmp(o, "-p")) PREFER_L = atoi(v);
        else if (!strcmp(o, "-v")) ROOT_VORDER = atoi(v);
        else if (!strcmp(o, "-k2")) BAG_K = atoi(v);
        else if (!strcmp(o, "-q")) RC_LIMIT = strtoull(v, NULL, 10);
        else if (!strcmp(o, "-e")) ENRICH = atof(v);
        else if (!strcmp(o, "-w")) WIDE = atof(v);
        else if (!strcmp(o, "-O")) ORDER = atoi(v);
        else if (!strcmp(o, "-r")) ORDER_SEED = (uint32_t)strtoul(v, NULL, 10);
        else if (!strcmp(o, "-X")) DMAX = atoi(v);
        else if (!strcmp(o, "-m")) MAXNEW_CAP = maxnew_arg = atoi(v);
        else if (!strcmp(o, "-W")) parse_tiers(v);
        else if (!strcmp(o, "-B")) BUDGET = strtoull(v, NULL, 10);
        else if (!strcmp(o, "-L")) DEPTH_LIMIT = atoi(v);
        else if (!strcmp(o, "-Q")) QCAP = atoi(v);
        else if (!strcmp(o, "-P")) STEP_BUDGET = strtoull(v, NULL, 10);
        else if (!strcmp(o, "-V")) { VORDER = atoi(v) > 0; PORTFOLIO = atoi(v) == 2; }
        else if (!strcmp(o, "-A")) ALIVE_CAP = strtoull(v, NULL, 10);
        else if (!strcmp(o, "-R")) ALIVE_DEPTH_W = atoi(v);
        else if (!strcmp(o, "-G")) WHOLES = atoi(v);
        else if (!strcmp(o, "-J")) SKIP_UNREACHABLE = atoi(v);
        else if (!strcmp(o, "-T")) tfile = v;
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
    if (root_mode || target_mode) outdir = "-";
    if (target_mode && !tfile) usage();
    if (DMAX && (DMAX < D || DMAX > MAXD)) usage();
    if (!outdir || KINDS == 0 || KINDS > 127 || D < 1 || D > MAXD || HLIM < 1 || HLIM > 20 || THREADS < 1 || THREADS > 64)
        usage();
    if (MIRROR && (((KINDS >> 2) & 1) != ((KINDS >> 3) & 1) || ((KINDS >> 5) & 1) != ((KINDS >> 6) & 1))) {
        fprintf(stderr, "-M needs a mirror-symmetric MASK (S with Z, L with J)\n");
        return 2;
    }
    if (NEWHOLES >= 0 && !root_mode && !close_mode && !target_mode) {
        fprintf(stderr, "-N is a restriction; it is allowed only in root, sat, close and target modes (search mode's exhausted claims would not be exact)\n");
        return 2;
    }
    if ((MINCLEAR != 0 || PREFER_L >= 0) && !close_mode && !target_mode) {
        fprintf(stderr, "-C and -p apply to close and target only\n");
        return 2;
    }
    if (MINCLEAR < 0 || PREFER_L > 40) usage();
    config();
#ifdef LATTICE_Z3
    if (sat_mode) return run_sat(&root);
#else
    if (sat_mode) { fprintf(stderr, "sat mode needs a build with -DLATTICE_Z3 and -lz3\n"); return 2; }
#endif
    if (root_mode) return run_root(&root, count);
    if (target_mode) return run_target(&root, tfile, maxnew_arg);
    if (close_mode) return run_close(outdir, &root);
    return run_search(outdir);
}
