/*
 * plan_find.c: hints for the remembered per-board bag check (PlanCheck.bend.txt), and the
 * operation counts of that check, for benchmarking it in the Bend checker.
 *
 * usage: plan_find SAMPLE FAMILY ITERS SEED > OUT
 *   SAMPLE  boards, one a line as ten column words (bit r of word c = row r of column c)
 *   FAMILY  the family file in the same form (only to report how many end boards are in it)
 *   ITERS   hill-climbing steps per board for the fixed plan
 *
 * The engine is bandclose.c's (Game.bend's shapes, hard drop, clear, loss at row 20).
 * Kinds in Game.Piece order O I S Z T L J; kind k is bit k of a set of used kinds.
 *
 * Form 1 (fixed plan): one (rotation, column) for each kind. Valid when every order of the
 * seven kinds, dropped with those placements, never tops out. Found by random restarts and
 * hill climbing on the number of edges of the check (fewest remembered boards).
 * Form 2 (general): the placement depends on the board and the kind; here the greedy choice
 * (fewest holes, then lowest, then flattest) among placements that do not lose.
 *
 * The check is emulated in PlanCheck's exact order, so the form-2 hint stream is the
 * sequence of placements in the order the Bend check consumes them: layers by number of used
 * kinds; within a layer the sets in lexicographic order of the key [o, i, s, z, t, l, j]
 * (False first); within a set the boards newest first (an insertion prepends); for each
 * board the unused kinds in order O..J. Output, per board:
 *   B w0..w9
 *   P1 valid nodes edges cmps eqs ends inF | rot col x7      (form 1)
 *   E1 n  then n lines of ten words                            (distinct end boards)
 *   P2 valid nodes edges cmps eqs ends inF                     (form 2)
 *   H2 n rot col slot ...      (the stream; slot -1 a new board, else the equal board's
 *                              index in its set, newest first)
 *   X1 n, n lines "kind rot col w0..w9"; Y1 n, n lines "eq", board, board: sampled form-1
 *   edges and duplicate-test comparisons, for the unit-cost benchmarks
 *   E2 n  then n lines
 * nodes: (set, board) pairs remembered (including the root); edges: moves played;
 * cmps: board comparisons made by the duplicate test; eqs: those that matched.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { NK = 7, COLS = 10, LOSS_ROW = 20, FULL = 127, MAXB = 6000 };

typedef struct {
    uint32_t c[COLS];
} Board;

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
    while (full) {
        uint32_t keep = (1u << __builtin_ctz(full)) - 1u;
        for (int i = 0; i < COLS; i++) out->c[i] = (out->c[i] & keep) | ((out->c[i] >> 1) & ~keep);
        full = (full & keep) | ((full >> 1) & ~keep);
    }
    uint32_t any = 0;
    for (int i = 0; i < COLS; i++) any |= out->c[i];
    return (any >> LOSS_ROW) != 0;
}

static int holes(const Board *b) {
    int n = 0;
    for (int i = 0; i < COLS; i++) n += colh(b->c[i]) - __builtin_popcount(b->c[i]);
    return n;
}
static int bscore(const Board *b) {
    int h[COLS], bump = 0, mx = 0;
    for (int i = 0; i < COLS; i++) h[i] = colh(b->c[i]), mx = h[i] > mx ? h[i] : mx;
    for (int i = 1; i < COLS; i++) bump += abs(h[i] - h[i - 1]);
    return 40 * holes(b) + 6 * mx + 2 * bump;
}
static inline int beq(const Board *a, const Board *b) { return !memcmp(a, b, sizeof *a); }

/* ---------------------------------------------------------------- family hash set */
static Board *FAM;
static uint32_t *FTAB;
static size_t FCAP;
static uint64_t bhash(const Board *b) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < COLS; i++) {
        h ^= b->c[i] + 0x632BE59BD9B4E019ull + (h << 6) + (h >> 2);
        h *= 0xFF51AFD7ED558CCDull;
    }
    return h ^ (h >> 33);
}
static int fam_has(const Board *b) {
    for (size_t i = bhash(b) & (FCAP - 1);; i = (i + 1) & (FCAP - 1)) {
        if (!FTAB[i]) return 0;
        if (beq(&FAM[FTAB[i] - 1], b)) return 1;
    }
}
static int read_board(FILE *f, Board *b) {
    unsigned long v[COLS];
    for (int i = 0; i < COLS; i++)
        if (fscanf(f, "%lu", &v[i]) != 1) return 0;
    for (int i = 0; i < COLS; i++) b->c[i] = (uint32_t)v[i];
    return 1;
}
static void load_family(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(2); }
    size_t n = 0, cap = 1 << 20;
    FAM = malloc(cap * sizeof *FAM);
    Board b;
    while (read_board(f, &b)) {
        if (n == cap) FAM = realloc(FAM, (cap *= 2) * sizeof *FAM);
        FAM[n++] = b;
    }
    fclose(f);
    for (FCAP = 1; FCAP < 2 * n; FCAP *= 2) {}
    FTAB = calloc(FCAP, sizeof *FTAB);
    for (size_t k = 0; k < n; k++) {
        size_t i = bhash(&FAM[k]) & (FCAP - 1);
        while (FTAB[i]) i = (i + 1) & (FCAP - 1);
        FTAB[i] = (uint32_t)(k + 1);
    }
    fprintf(stderr, "family: %zu boards\n", n);
}

/* ---------------------------------------------------------------- the check, emulated */
typedef struct {
    int valid, nodes, edges, cmps, eqs;
    int nend;
    Board ends[MAXB];
    int nhint;
    uint8_t hint[2 * 40000];
    int16_t slot[40000]; /* -1: a new board; else the matching board's index, newest first */
    int nx, ny;           /* sampled edges and comparisons, for unit-cost benchmarks */
    Board xb[100], ya[100], yb[100];
    uint8_t xk[100], xr[100], xc[100], yeq[100];
} Run;

/* bucket per set: boards newest first */
static Board BK[128][MAXB];
static int NB[128];

/* lexicographic order of the key [o, i, s, z, t, l, j], False first */
static int keyval(int m) {
    int v = 0;
    for (int k = 0; k < NK; k++) v |= ((m >> k) & 1) << (6 - k);
    return v;
}
static int ORDER[8][64], NORD[8];
static void build_order(void) {
    for (int v = 0; v < 128; v++) {
        int m = 0;
        for (int k = 0; k < NK; k++) m |= ((v >> (6 - k)) & 1) << k;
        int d = __builtin_popcount((unsigned)m);
        ORDER[d][NORD[d]++] = m;
    }
    (void)keyval;
}

/* choose: form 1 uses plan[k]; form 2 the greedy move. Returns the move index or -1. */
static int greedy(const Board *b, int k) {
    int best = -1, bs = 1 << 30;
    for (int i = 0; i < NMOVES[k]; i++) {
        Board o;
        if (drop(b, &MOVES[k][i], &o)) continue;
        int s = bscore(&o);
        if (s < bs) bs = s, best = i;
    }
    return best;
}

static void run_check(const Board *root, const int *plan, int record, Run *r) {
    memset(NB, 0, sizeof NB);
    r->valid = 1, r->nodes = 1, r->edges = r->cmps = r->eqs = 0, r->nhint = 0, r->nend = 0, r->nx = r->ny = 0;
    BK[0][0] = *root, NB[0] = 1;
    for (int d = 0; d < NK && r->valid; d++) {
        for (int oi = 0; oi < NORD[d] && r->valid; oi++) {
            int m = ORDER[d][oi];
            /* boards are read newest first; a snapshot, since successors go to other sets */
            for (int bi = NB[m] - 1; bi >= 0 && r->valid; bi--) {
                Board b = BK[m][bi];
                for (int k = 0; k < NK; k++) {
                    if (m >> k & 1) continue;
                    int mi = plan ? plan[k] : greedy(&b, k);
                    if (mi < 0) { r->valid = 0; break; }
                    const Move *mv = &MOVES[k][mi];
                    if (record) r->hint[2 * r->nhint] = mv->rot, r->hint[2 * r->nhint + 1] = mv->col;
                    Board o;
                    r->edges++;
                    if (r->nx < 100 && r->edges % 3 == 1)
                        r->xb[r->nx] = b, r->xk[r->nx] = (uint8_t)k, r->xr[r->nx] = mv->rot, r->xc[r->nx] = mv->col, r->nx++;
                    if (drop(&b, mv, &o)) { r->valid = 0; break; }
                    int n2 = m | 1 << k, found = 0;
                    for (int j = NB[n2] - 1; j >= 0; j--) { /* newest first, stop at a match */
                        r->cmps++;
                        int eq = beq(&BK[n2][j], &o);
                        if (r->ny < 100 && r->cmps % 5 == 1)
                            r->ya[r->ny] = BK[n2][j], r->yb[r->ny] = o, r->yeq[r->ny] = (uint8_t)eq, r->ny++;
                        if (eq) { found = 1; r->eqs++; if (record) r->slot[r->nhint] = (int16_t)(NB[n2] - 1 - j); break; }
                    }
                    if (record) { if (!found) r->slot[r->nhint] = -1; r->nhint++; }
                    if (!found) {
                        if (NB[n2] == MAXB) { r->valid = 0; break; }
                        BK[n2][NB[n2]++] = o, r->nodes++;
                    }
                }
            }
        }
    }
    if (r->valid) {
        r->nend = NB[FULL];
        for (int j = 0; j < NB[FULL]; j++) r->ends[j] = BK[FULL][NB[FULL] - 1 - j];
    }
}

static uint64_t RNG;
static uint32_t rnd(void) {
    RNG ^= RNG << 13, RNG ^= RNG >> 7, RNG ^= RNG << 17;
    return (uint32_t)(RNG >> 11);
}

static void print_board(const Board *b) {
    for (int i = 0; i < COLS; i++) printf(i ? " %u" : "%u", b->c[i]);
    printf("\n");
}
static void print_run(const char *tag, const Run *r) {
    int inf = 0;
    for (int j = 0; j < r->nend; j++) inf += FAM ? fam_has(&r->ends[j]) : 0;
    printf("%s %d %d %d %d %d %d %d", tag, r->valid, r->nodes, r->edges, r->cmps, r->eqs, r->nend, inf);
}

static Run R1, R2, RT;

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: plan_find SAMPLE FAMILY ITERS SEED\n");
        return 2;
    }
    build_moves();
    build_order();
    load_family(argv[2]);
    int iters = atoi(argv[3]);
    RNG = strtoull(argv[4], 0, 10) * 0x9E3779B97F4A7C15ull | 1;
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror(argv[1]); return 2; }
    Board root;
    while (read_board(f, &root)) {
        /* form 1: random restarts, then hill climbing on edges */
        int best[NK], bestE = 1 << 30, cur[NK];
        for (int t = 0; t < iters; t++) {
            if (t % 200 == 0 || bestE == 1 << 30)
                for (int k = 0; k < NK; k++) cur[k] = (int)(rnd() % (unsigned)NMOVES[k]);
            else {
                memcpy(cur, best, sizeof cur);
                int k = (int)(rnd() % NK);
                cur[k] = (int)(rnd() % (unsigned)NMOVES[k]);
            }
            run_check(&root, cur, 0, &RT);
            if (RT.valid && RT.edges < bestE) bestE = RT.edges, memcpy(best, cur, sizeof best);
        }
        printf("B "), print_board(&root);
        if (bestE == 1 << 30) {
            printf("P1 0 0 0 0 0 0 0 |\nE1 0\n");
        } else {
            run_check(&root, best, 0, &R1);
            print_run("P1", &R1);
            printf(" |");
            for (int k = 0; k < NK; k++) printf(" %d %d", MOVES[k][best[k]].rot, MOVES[k][best[k]].col);
            printf("\nE1 %d\n", R1.nend);
            for (int j = 0; j < R1.nend; j++) print_board(&R1.ends[j]);
            printf("X1 %d\n", R1.nx); /* sampled edges: kind rot col | source board */
            for (int j = 0; j < R1.nx; j++) printf("%d %d %d ", R1.xk[j], R1.xr[j], R1.xc[j]), print_board(&R1.xb[j]);
            printf("Y1 %d\n", R1.ny); /* sampled comparisons: equal | board | board */
            for (int j = 0; j < R1.ny; j++) printf("%d ", R1.yeq[j]), print_board(&R1.ya[j]), print_board(&R1.yb[j]);
        }
        run_check(&root, NULL, 1, &R2);
        print_run("P2", &R2);
        printf("\nH2 %d", R2.valid ? R2.nhint : 0);
        for (int j = 0; R2.valid && j < R2.nhint; j++) printf(" %d %d %d", R2.hint[2 * j], R2.hint[2 * j + 1], R2.slot[j]);
        printf("\nE2 %d\n", R2.valid ? R2.nend : 0);
        for (int j = 0; R2.valid && j < R2.nend; j++) print_board(&R2.ends[j]);
        fflush(stdout);
    }
    return 0;
}
