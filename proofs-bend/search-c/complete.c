/* complete.c: complete search for D-robust bag plans and their closed families.
 *
 * Build (from the repository root):
 *   cc -O3 -march=native -std=c11 -pthread proofs-bend/search-c/complete.c -o artifacts/w3/bin/complete
 *
 * Run:
 *   complete search -k MASK -d D -H H [-K HOLES] [-c CAP] [-t THREADS] [-s SECONDS] [-p] -o OUTDIR
 *   complete place N SEED        print N random placements and their outcomes (engine cross-check)
 *
 * The engine below is a transcription of Tetris/Game.bend: ten 32-bit column
 * words (bit 0 the floor), the shapes of G.shape, the drop of place_window,
 * validity column <= 10 - width, clear of full rows (G.clear, fuel 4) and loss
 * when any cell is at row 20 or above. `place` prints the same lines as
 * Examples/RunPlaceCheck.bend so the two engines can be compared with cmp.
 *
 * A bag game with piece set MASK (O=1 I=2 S=4 Z=8 T=16 L=32 J=64) draws every
 * kind of MASK once per bag in any order (F.draw_sub). A plan gives each kind a
 * fixed move (rotation, column); with -p a kind may instead name one partner
 * kind and play its "present" move while the partner is still in the bag after
 * the current piece is drawn, its "absent" move otherwise (Tetris/FamilyPlan.bend
 * Rule). For a set S of kinds, boards(S) is every board reached by playing the
 * kinds of S in every order: boards({}) = {root}, boards(S) is the union over
 * p in S of p's move played on boards(S - p). A plan is D-robust when for every
 * S, boards(S) has at most D boards, every play succeeds, and every board has
 * height <= H (a search limit, H <= 20; 20 is no limit beyond the game, and the
 * Bend prune that confirms a family needs H <= 15). -K bounds the holes of end boards
 * (default: no bound). The enumeration is complete for this class: a
 * depth-first choice of the kinds' rules in a fixed order, pruned as soon as
 * some subset of the kinds chosen so far breaks a bound, with no ranking.
 *
 * search: breadth first from the empty board over the end boards of every
 * D-robust plan, with a memo of boards, until every discovered board is
 * expanded. CAP bounds the discovered boards (an end board found after the cap
 * is not entered: the run reports CAPPED and such a board counts as outside);
 * SECONDS stops expansion (reported as TIME_CUT; unexpanded boards are dropped).
 * Then the greatest set C of explored boards such that every board of C has a
 * plan whose end boards all lie in C, by rounds of removal (plans are
 * re-enumerated, not stored). If the empty board is in C, a small closed
 * sub-family containing it is extracted (one plan per board) and written to
 * OUTDIR: family.txt (walk rows "1 c0..c9", the seed for prune), table.txt
 * (FamilyTable R/E/L rows, for scripts/gen-strategy-table.py) and plans.txt.
 * Everything here is a producer claim; the exact Bend prune confirms a family.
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

/* ------------------------------------------------------------------ engine */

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

/* ------------------------------------------------------------------ place (cross-check) */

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

/* Random live boards: a shared base height, per-column heights within two of
 * it, cells from a per-board row mask or-ed with per-column random bits, the
 * top cell of every nonempty column set. Mirrors RunPlaceCheck.bend. */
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

/* ------------------------------------------------------------------ board memo */

typedef struct {
    Board *boards;
    uint32_t *slots; /* index + 1, 0 empty */
    uint64_t nslots;
    uint32_t count, cap_alloc;
} Memo;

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

/* Returns the index, inserting when absent; -1 when absent and full. */
static int64_t memo_insert(Memo *m, const Board *b, uint32_t limit, int *added) {
    *added = 0;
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
    *added = 1;
    return k;
}

/* ------------------------------------------------------------------ plan enumeration */

#define MAXD 4
#define MAXMOVES 34

typedef struct { int rot, col; } Move;

typedef struct { int q, a, b; } Rule; /* q: partner position or -1; a: absent move; b: present move */

typedef struct {
    int n, D, H, K, partner;
    uint32_t kinds;
    int piece[7];
    int nmoves[7];
    Move moves[7][MAXMOVES];
} Class;

typedef struct Enum Enum;
typedef int (*LeafFn)(Enum *e, void *ctx); /* returns 1 to stop */

struct Enum {
    const Class *cl;
    Board tab[128][MAXD + 1];
    int cnt[128];
    Rule rule[7];
    LeafFn leaf;
    void *ctx;
    int stop;
    uint64_t leaves, evals;
    int part, nparts; /* split the options of the second kind among parts (1 part: all) */
    uint64_t ticket;
};

static void class_init(Class *cl, uint32_t kinds, int D, int H, int K, int partner) {
    memset(cl, 0, sizeof *cl);
    cl->kinds = kinds;
    cl->D = D;
    cl->H = H;
    cl->K = K;
    cl->partner = partner;
    for (int p = 0; p < 7; p++) {
        if (!(kinds >> p & 1)) continue;
        int i = cl->n++;
        cl->piece[i] = p;
        int m = 0;
        for (int r = 0; r < NROT[p]; r++)
            for (int c = 0; c <= 10 - SHAPES[p][r].width; c++) cl->moves[i][m++] = (Move){r, c};
        cl->nmoves[i] = m;
    }
}

static inline int move_for(const Enum *e, int j, uint32_t played) {
    const Rule *r = &e->rule[j];
    return (r->q >= 0 && (played >> r->q & 1)) ? r->a : r->b;
}

/* Fill tab[T] for T = S | bit i over S < 2^i with (T & only) == only_val-filter:
 * T contains `need` (0 for none) and no bit of `skip`. Returns 0 on a bound. */
static int eval_subsets(Enum *e, int i, uint32_t need, uint32_t skip) {
    const Class *cl = e->cl;
    uint32_t top = 1u << i;
    /* Smaller subsets first: a failing pair is found before any triple. */
    static uint8_t by_size[64];
    static int ready = 0;
    if (!ready) {
        int n = 0;
        for (int c = 0; c <= 6; c++)
            for (uint32_t S = 0; S < 64; S++)
                if (__builtin_popcount(S) == c) by_size[n++] = (uint8_t)S;
        ready = 1; /* benign race: every thread writes the same table */
    }
    for (uint32_t r = 0; r < 64; r++) {
        uint32_t S = by_size[r];
        if (S >= top) continue;
        uint32_t T = S | top;
        if ((T & need) != need || (T & skip)) continue;
        e->evals++;
        int cnt = 0;
        Board *dst = e->tab[T];
        for (int j = 0; j <= i; j++) {
            if (!(T >> j & 1)) continue;
            uint32_t from = T & ~(1u << j);
            int mv = move_for(e, j, from);
            const Move *m = &cl->moves[j][mv];
            for (int k = 0; k < e->cnt[from]; k++) {
                Board nb;
                int lines;
                if (play(&e->tab[from][k], cl->piece[j], m->rot, m->col, &nb, &lines) != OUT_PLAYED) return 0;
                if (board_height(&nb) > cl->H) return 0;
                int dup = 0;
                for (int t = 0; t < cnt; t++)
                    if (!board_cmp(&dst[t], &nb)) { dup = 1; break; }
                if (dup) continue;
                if (cnt == cl->D) return 0;
                dst[cnt++] = nb;
            }
        }
        e->cnt[T] = cnt;
    }
    return 1;
}

typedef struct { int pos; int bit; } Stage; /* assigns rule[pos].a; evaluates subsets containing bit */

static void rec(Enum *e, int i);

static void run_stages(Enum *e, int i, Stage *st, int ns, int k) {
    if (e->stop) return;
    if (k == ns) { rec(e, i + 1); return; }
    uint32_t later = 0;
    for (int t = k + 1; t < ns; t++) later |= 1u << st[t].bit;
    Rule *r = &e->rule[st[k].pos];
    int nm = e->cl->nmoves[st[k].pos];
    for (int a = 0; a < nm && !e->stop; a++) {
        if (a == r->b) continue; /* a == b is the static rule, enumerated separately */
        r->a = a;
        if (eval_subsets(e, i, 1u << st[k].bit, later)) run_stages(e, i, st, ns, k + 1);
    }
    r->a = -1;
}

/* Rule of position i is set (a may be pending); run stage 0 and the stages. */
static void with_rule(Enum *e, int i) {
    Stage st[8];
    int ns = 0;
    Rule *ri = &e->rule[i];
    int split = ri->q >= 0 && ri->q < i; /* own absent move: stage on the partner's bit */
    if (split) {
        st[ns++] = (Stage){i, ri->q};
    }
    for (int p = 0; p < i; p++)
        if (e->rule[p].q == i) st[ns++] = (Stage){p, p};
    uint32_t all = 0;
    for (int t = 0; t < ns; t++) all |= 1u << st[t].bit;
    if (!eval_subsets(e, i, 0, all)) return;
    if (split) {
        /* the own absent move is chosen in run_stages; keep b fixed */
        ri->a = -1;
    }
    run_stages(e, i, st, ns, 0);
}

static void rec(Enum *e, int i) {
    if (e->stop) return;
    const Class *cl = e->cl;
    if (i == cl->n) {
        uint32_t full = (1u << cl->n) - 1u;
        for (int k = 0; k < e->cnt[full]; k++)
            if (board_holes(&e->tab[full][k]) > cl->K) return;
        e->leaves++;
        if (e->leaf(e, e->ctx)) e->stop = 1;
        return;
    }
    int nm = cl->nmoves[i];
    int split = e->nparts > 1 && i == (cl->n >= 2 ? 1 : 0);
    for (int b = 0; b < nm && !e->stop; b++) {
        if (split && e->ticket++ % (uint64_t)e->nparts != (uint64_t)e->part) continue;
        e->rule[i] = (Rule){-1, b, b};
        with_rule(e, i);
    }
    if (!cl->partner) return;
    for (int q = 0; q < cl->n && !e->stop; q++) {
        if (q == i) continue;
        for (int b = 0; b < nm && !e->stop; b++) {
            if (split && e->ticket++ % (uint64_t)e->nparts != (uint64_t)e->part) continue;
            e->rule[i] = (Rule){q, -1, b};
            with_rule(e, i);
        }
    }
    e->rule[i] = (Rule){-1, 0, 0};
}

static Enum *enum_new(void) {
    Enum *e = calloc(1, sizeof(Enum));
    e->nparts = 1;
    return e;
}

static void enumerate(Enum *e, const Class *cl, const Board *root, LeafFn leaf, void *ctx) {
    e->cl = cl;
    e->cnt[0] = 1;
    e->tab[0][0] = *root;
    e->leaf = leaf;
    e->ctx = ctx;
    e->stop = 0;
    e->leaves = e->evals = 0;
    e->ticket = 0;
    for (int i = 0; i < 7; i++) e->rule[i] = (Rule){-1, 0, 0};
    rec(e, 0);
}

/* The end set of the current leaf, sorted. */
static int end_set(const Enum *e, Board *out) {
    uint32_t full = (1u << e->cl->n) - 1u;
    int n = e->cnt[full];
    for (int k = 0; k < n; k++) out[k] = e->tab[full][k];
    for (int a = 1; a < n; a++)
        for (int b = a; b > 0 && board_cmp(&out[b - 1], &out[b]) > 0; b--) {
            Board t = out[b];
            out[b] = out[b - 1];
            out[b - 1] = t;
        }
    return n;
}

/* ------------------------------------------------------------------ per-root distinct end sets */

typedef struct {
    Board *b; /* sets stored as D boards each (unused slots zero) */
    uint8_t *n;
    uint64_t *slots;
    uint64_t nslots, count, alloc;
    int D;
} EndSets;

static void es_init(EndSets *s, int D) {
    memset(s, 0, sizeof *s);
    s->D = D;
    s->alloc = 256;
    s->b = malloc(sizeof(Board) * D * s->alloc);
    s->n = malloc(s->alloc);
    s->nslots = 1024;
    s->slots = calloc(s->nslots, sizeof(uint64_t));
}

static void es_free(EndSets *s) {
    free(s->b);
    free(s->n);
    free(s->slots);
}

static uint64_t set_hash(const Board *b, int n) {
    uint64_t h = (uint64_t)n * 0x9E3779B97F4A7C15ull;
    for (int k = 0; k < n; k++) h = (h ^ board_hash(&b[k])) * 0xff51afd7ed558ccdull;
    return h ^ (h >> 29);
}

static void es_add(EndSets *s, const Board *b, int n) {
    uint64_t h = set_hash(b, n);
    uint64_t i = h & (s->nslots - 1);
    for (;;) {
        uint64_t v = s->slots[i];
        if (!v) break;
        uint64_t k = v - 1;
        if (s->n[k] == n && !memcmp(&s->b[k * s->D], b, sizeof(Board) * n)) return;
        i = (i + 1) & (s->nslots - 1);
    }
    if (s->count == s->alloc) {
        s->alloc *= 2;
        s->b = realloc(s->b, sizeof(Board) * s->D * s->alloc);
        s->n = realloc(s->n, s->alloc);
    }
    uint64_t k = s->count++;
    memcpy(&s->b[k * s->D], b, sizeof(Board) * n);
    s->n[k] = (uint8_t)n;
    s->slots[i] = k + 1;
    if (s->count * 2 > s->nslots) {
        uint64_t nn = s->nslots * 2;
        uint64_t *ns = calloc(nn, sizeof(uint64_t));
        for (uint64_t t = 0; t < s->count; t++) {
            uint64_t j = set_hash(&s->b[t * s->D], s->n[t]) & (nn - 1);
            while (ns[j]) j = (j + 1) & (nn - 1);
            ns[j] = t + 1;
        }
        free(s->slots);
        s->slots = ns;
        s->nslots = nn;
    }
}

static int leaf_collect(Enum *e, void *ctx) {
    Board ends[MAXD + 1];
    int n = end_set(e, ends);
    es_add((EndSets *)ctx, ends, n);
    return 0;
}

/* ------------------------------------------------------------------ global state */

static Class CL;
static Memo MEMO;
static uint32_t CAP = 20000000;
static int THREADS = 4;
static double SECONDS = 1500;
static int capped = 0;
static atomic_uchar *alive;
static uint64_t total_plans = 0, total_sets = 0;

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* ---- one board's distinct end sets, the enumeration split among threads */

typedef struct {
    const Board *root;
    EndSets *parts;
    uint64_t *leaves, *evals;
    int n;
    atomic_int next;
} Split;

static void *split_worker(void *arg) {
    Split *sp = arg;
    int id = atomic_fetch_add(&sp->next, 1);
    if (id >= sp->n) return NULL;
    Enum *e = enum_new();
    e->part = id;
    e->nparts = sp->n;
    es_init(&sp->parts[id], CL.D);
    enumerate(e, &CL, sp->root, leaf_collect, &sp->parts[id]);
    sp->leaves[id] = e->leaves;
    sp->evals[id] = e->evals;
    free(e);
    return NULL;
}

static void run_parallel(void *(*fn)(void *), void *arg);

static void collect_all(const Board *root, EndSets *dst, uint64_t *leaves, uint64_t *evals) {
    Split sp;
    sp.root = root;
    sp.n = THREADS;
    sp.parts = calloc(sp.n, sizeof(EndSets));
    sp.leaves = calloc(sp.n, sizeof(uint64_t));
    sp.evals = calloc(sp.n, sizeof(uint64_t));
    atomic_init(&sp.next, 0);
    run_parallel(split_worker, &sp);
    es_init(dst, CL.D);
    *leaves = *evals = 0;
    for (int t = 0; t < sp.n; t++) {
        for (uint64_t k = 0; k < sp.parts[t].count; k++) es_add(dst, &sp.parts[t].b[k * CL.D], sp.parts[t].n[k]);
        *leaves += sp.leaves[t];
        *evals += sp.evals[t];
        es_free(&sp.parts[t]);
    }
    free(sp.parts);
    free(sp.leaves);
    free(sp.evals);
}

/* ---- exploration: parallel expansion of a batch, serial merge */

typedef struct {
    uint32_t lo, hi;
    atomic_uint next;
    EndSets *out;
    uint64_t *plans;
} Batch;

static void *expand_worker(void *arg) {
    Batch *bt = arg;
    Enum *e = enum_new();
    for (;;) {
        uint32_t k = atomic_fetch_add(&bt->next, 1);
        if (bt->lo + k >= bt->hi) break;
        EndSets *s = &bt->out[k];
        es_init(s, CL.D);
        Board root = MEMO.boards[bt->lo + k];
        enumerate(e, &CL, &root, leaf_collect, s);
        bt->plans[k] = e->leaves;
    }
    free(e);
    return NULL;
}

static void run_parallel(void *(*fn)(void *), void *arg) {
    pthread_t th[64];
    int n = THREADS < 64 ? THREADS : 64;
    for (int t = 0; t < n; t++) pthread_create(&th[t], NULL, fn, arg);
    for (int t = 0; t < n; t++) pthread_join(th[t], NULL);
}

/* ---- closure rounds */

typedef struct {
    uint32_t n;
    atomic_uint next;
    atomic_uint removed;
} Round;

static int leaf_alive(Enum *e, void *ctx) {
    (void)ctx;
    Board ends[MAXD + 1];
    int n = end_set(e, ends);
    for (int k = 0; k < n; k++) {
        int64_t f = memo_find(&MEMO, &ends[k]);
        if (f < 0 || !atomic_load_explicit(&alive[f], memory_order_relaxed)) return 0;
    }
    return 1;
}

static void *round_worker(void *arg) {
    Round *rd = arg;
    Enum *e = enum_new();
    for (;;) {
        uint32_t k = atomic_fetch_add(&rd->next, 1);
        if (k >= rd->n) break;
        uint32_t idx = rd->n - 1 - k; /* reverse discovery order: deaths flow back quickly */
        if (!atomic_load(&alive[idx])) continue;
        Board root = MEMO.boards[idx];
        enumerate(e, &CL, &root, leaf_alive, NULL);
        if (!e->stop) {
            atomic_store(&alive[idx], 0);
            atomic_fetch_add(&rd->removed, 1);
        }
    }
    free(e);
    return NULL;
}

/* ---- family extraction */

typedef struct {
    uint8_t *infam;
    int best_new, have;
    int64_t best_key;
    Rule rule[7];
    Board ends[MAXD + 1];
    int nends;
} Pick;

/* Prefer the end set with the fewest boards outside the family, then the
 * smallest largest discovery index (boards found early lie near the root). */
static int leaf_pick(Enum *e, void *ctx) {
    Pick *pk = ctx;
    Board ends[MAXD + 1];
    int n = end_set(e, ends);
    int fresh = 0;
    int64_t key = 0;
    for (int k = 0; k < n; k++) {
        int64_t f = memo_find(&MEMO, &ends[k]);
        if (f < 0 || !alive[f]) return 0;
        if (!pk->infam[f]) fresh++;
        if (f > key) key = f;
    }
    if (!pk->have || fresh < pk->best_new || (fresh == pk->best_new && key < pk->best_key)) {
        pk->have = 1;
        pk->best_new = fresh;
        pk->best_key = key;
        memcpy(pk->rule, e->rule, sizeof pk->rule);
        memcpy(pk->ends, ends, sizeof(Board) * n);
        pk->nends = n;
    }
    return pk->have && pk->best_new == 0 && n == 1; /* cannot do better than one known end */
}

typedef struct {
    uint32_t idx;
    Rule rule[7];
    Board ends[MAXD + 1];
    int nends;
} Member;

/* Greedy: from the empty board, give each member the plan picked above. */
static Member *extract_greedy(int *count) {
    uint8_t *infam = calloc(MEMO.count, 1);
    Member *fam = malloc(sizeof(Member) * 16);
    int n = 0, alloc = 16;
    uint32_t *queue = malloc(sizeof(uint32_t) * MEMO.count);
    int qh = 0, qt = 0;
    queue[qt++] = 0;
    infam[0] = 1;
    Enum *e = enum_new();
    while (qh < qt) {
        uint32_t idx = queue[qh++];
        Pick pk;
        memset(&pk, 0, sizeof pk);
        pk.infam = infam;
        Board root = MEMO.boards[idx];
        enumerate(e, &CL, &root, leaf_pick, &pk);
        if (!pk.have) { fprintf(stderr, "extract: member %u has no plan into C\n", idx); exit(4); }
        if (n == alloc) { alloc *= 2; fam = realloc(fam, sizeof(Member) * alloc); }
        fam[n].idx = idx;
        memcpy(fam[n].rule, pk.rule, sizeof pk.rule);
        memcpy(fam[n].ends, pk.ends, sizeof(Board) * pk.nends);
        fam[n].nends = pk.nends;
        n++;
        for (int k = 0; k < pk.nends; k++) {
            int64_t f = memo_find(&MEMO, &pk.ends[k]);
            if (!infam[f]) { infam[f] = 1; queue[qt++] = (uint32_t)f; }
        }
    }
    free(e);
    free(queue);
    free(infam);
    *count = n;
    return fam;
}

/* D = 1 only: breadth first inside C from the empty board along every plan;
 * the first edge back to a board on its own tree path closes a lasso. */
typedef struct {
    int32_t *parent;
    int32_t *depth;
    uint32_t *queue;
    int qt;
    uint32_t cur;
    int64_t hit; /* board on the path that closes the lasso */
} Lasso;

static int leaf_lasso(Enum *e, void *ctx) {
    Lasso *ls = ctx;
    Board ends[MAXD + 1];
    int n = end_set(e, ends);
    if (n != 1) return 0;
    int64_t f = memo_find(&MEMO, &ends[0]);
    if (f < 0 || !alive[f]) return 0;
    for (int64_t a = ls->cur; a >= 0; a = ls->parent[a])
        if (a == f) { ls->hit = f; return 1; }
    if (ls->depth[f] < 0) {
        ls->depth[f] = ls->depth[ls->cur] + 1;
        ls->parent[f] = (int32_t)ls->cur;
        ls->queue[ls->qt++] = (uint32_t)f;
    }
    return 0;
}

typedef struct { int64_t want; Rule rule[7]; int found; } Find;

static int leaf_find(Enum *e, void *ctx) {
    Find *fd = ctx;
    Board ends[MAXD + 1];
    int n = end_set(e, ends);
    if (n != 1 || memo_find(&MEMO, &ends[0]) != fd->want) return 0;
    memcpy(fd->rule, e->rule, sizeof fd->rule);
    fd->found = 1;
    return 1;
}

static Member *extract_lasso(int *count, uint32_t budget) {
    Lasso ls;
    ls.parent = malloc(sizeof(int32_t) * MEMO.count);
    ls.depth = malloc(sizeof(int32_t) * MEMO.count);
    ls.queue = malloc(sizeof(uint32_t) * MEMO.count);
    for (uint32_t k = 0; k < MEMO.count; k++) ls.parent[k] = -1, ls.depth[k] = -1;
    ls.depth[0] = 0;
    ls.queue[0] = 0;
    ls.qt = 1;
    ls.hit = -1;
    Enum *e = enum_new();
    int qh = 0;
    uint32_t cur = 0;
    while (qh < ls.qt && (uint32_t)qh < budget) {
        cur = ls.queue[qh++];
        ls.cur = cur;
        Board root = MEMO.boards[cur];
        enumerate(e, &CL, &root, leaf_lasso, &ls);
        if (ls.hit >= 0) break;
    }
    Member *fam = NULL;
    *count = 0;
    if (ls.hit >= 0) {
        int len = ls.depth[cur] + 1;
        fam = malloc(sizeof(Member) * len);
        int64_t a = cur;
        int64_t next = ls.hit;
        for (int t = len - 1; t >= 0; t--) {
            Find fd = {next, {{0}}, 0};
            Board root = MEMO.boards[a];
            enumerate(e, &CL, &root, leaf_find, &fd);
            if (!fd.found) { fprintf(stderr, "lasso: lost edge\n"); exit(4); }
            fam[t].idx = (uint32_t)a;
            memcpy(fam[t].rule, fd.rule, sizeof fd.rule);
            fam[t].ends[0] = MEMO.boards[next];
            fam[t].nends = 1;
            next = a;
            a = ls.parent[a];
        }
        *count = len;
    }
    free(e);
    free(ls.parent);
    free(ls.depth);
    free(ls.queue);
    return fam;
}

/* ---- output */

static void move_text(FILE *f, int pos, int mv) {
    const Move *m = &CL.moves[pos][mv];
    fprintf(f, "R%d@%d", m->rot * 90, m->col);
}

static void write_plan(FILE *f, const Rule *rule) {
    for (int i = 0; i < CL.n; i++) {
        fprintf(f, i ? "," : "");
        fprintf(f, "%c:", PIECE_NAME[CL.piece[i]]);
        if (rule[i].q < 0) move_text(f, i, rule[i].b);
        else {
            fprintf(f, "%c?", PIECE_NAME[CL.piece[rule[i].q]]);
            move_text(f, i, rule[i].b);
            fprintf(f, ":");
            move_text(f, i, rule[i].a);
        }
    }
}

/* Replays the plan from the member's board over every subset and writes the
 * table rows; returns the number of E rows, or -1 if the replay breaks. */
static long write_member(FILE *f, const Member *mb) {
    Enum *e = enum_new();
    e->cl = &CL;
    e->cnt[0] = 1;
    e->tab[0][0] = MEMO.boards[mb->idx];
    memcpy(e->rule, mb->rule, sizeof e->rule);
    for (int i = 0; i < CL.n; i++)
        if (!eval_subsets(e, i, 0, 0)) { free(e); return -1; }
    uint32_t full = (1u << CL.n) - 1u;
    long rows = 0;
    for (uint32_t S = 0; S < full; S++)
        for (int k = 0; k < e->cnt[S]; k++)
            for (int j = 0; j < CL.n; j++)
                if (!(S >> j & 1)) rows++;
    fprintf(f, "R ");
    print_board(f, &MEMO.boards[mb->idx]);
    fprintf(f, " won lines=%ld leaves=%d nodes=0 plays=0\n", rows, e->cnt[full]);
    for (uint32_t S = 0; S < full; S++) {
        uint32_t played = 0;
        for (int j = 0; j < CL.n; j++)
            if (S >> j & 1) played |= 1u << CL.piece[j];
        uint32_t mask = CL.kinds & ~played;
        for (int k = 0; k < e->cnt[S]; k++)
            for (int j = 0; j < CL.n; j++) {
                if (S >> j & 1) continue;
                int mv = move_for(e, j, S);
                const Move *m = &CL.moves[j][mv];
                Board nb;
                int lines;
                if (play(&e->tab[S][k], CL.piece[j], m->rot, m->col, &nb, &lines) != OUT_PLAYED) { free(e); return -1; }
                fprintf(f, "E ");
                print_board(f, &e->tab[S][k]);
                fprintf(f, " %u %c %d %d ", mask, PIECE_NAME[CL.piece[j]], m->rot, m->col);
                print_board(f, &nb);
                fprintf(f, " %u\n", mask & ~(1u << CL.piece[j]));
            }
    }
    for (int k = 0; k < e->cnt[full]; k++) {
        fprintf(f, "L ");
        print_board(f, &e->tab[full][k]);
        fprintf(f, "\n");
    }
    free(e);
    return rows;
}

/* Extract a small closed family containing the empty board from the boards
 * marked alive, and write family.txt, table.txt and plans.txt. */
static int emit_family(const char *outdir) {
    double t2 = now_s();
    int ng = 0, nl = 0;
    Member *greedy = extract_greedy(&ng);
    Member *lasso = CL.D == 1 ? extract_lasso(&nl, 2000000) : NULL;
    Member *fam = greedy;
    int nf = ng;
    const char *how = "greedy";
    if (lasso && nl > 0 && nl < ng) { fam = lasso; nf = nl; how = "lasso"; }
    char path[4096];
    mkdir(outdir, 0755);
    snprintf(path, sizeof path, "%s/family.txt", outdir);
    FILE *ff = fopen(path, "w");
    snprintf(path, sizeof path, "%s/table.txt", outdir);
    FILE *ft = fopen(path, "w");
    snprintf(path, sizeof path, "%s/plans.txt", outdir);
    FILE *fp = fopen(path, "w");
    if (!ff || !ft || !fp) { perror("output"); return 1; }
    fprintf(ft, "# family-complete kinds=%u D=%d H=%d K=%d partner=%d members=%d\n", CL.kinds, CL.D, CL.H, CL.K, CL.partner, nf);
    long edges = 0;
    for (int m = 0; m < nf; m++) {
        fprintf(ff, "1 ");
        print_board(ff, &MEMO.boards[fam[m].idx]);
        fprintf(ff, "\n");
        long rows = write_member(ft, &fam[m]);
        if (rows < 0) { fprintf(stderr, "replay of member %d failed\n", m); return 4; }
        edges += rows;
        print_board(fp, &MEMO.boards[fam[m].idx]);
        fprintf(fp, " | ");
        write_plan(fp, fam[m].rule);
        fprintf(fp, " | ends");
        for (int k = 0; k < fam[m].nends; k++) fprintf(fp, " #%lld", (long long)memo_find(&MEMO, &fam[m].ends[k]));
        fprintf(fp, " | h=%d holes=%d\n", board_height(&MEMO.boards[fam[m].idx]), board_holes(&MEMO.boards[fam[m].idx]));
    }
    fclose(ff);
    fclose(ft);
    fclose(fp);
    printf("FAMILY size=%d how=%s greedy=%d lasso=%d table_edges=%ld dir=%s secs=%.1f\n", nf, how, ng, nl, edges, outdir,
           now_s() - t2);
    return 0;
}

/* ------------------------------------------------------------------ search */

static int run_search(const char *outdir) {
    double t0 = now_s();
    memo_init(&MEMO);
    Board empty;
    memset(&empty, 0, sizeof empty);
    int added;
    memo_insert(&MEMO, &empty, CAP, &added);
    uint32_t head = 0;
    int time_cut = 0;
    double last = t0;
    uint64_t sets_hist[8] = {0};
    while (head < MEMO.count) {
        if (now_s() - t0 > SECONDS) { time_cut = 1; break; }
        uint32_t batch = 64u * (uint32_t)THREADS;
        uint32_t hi = MEMO.count - head < batch ? MEMO.count : head + batch;
        Batch bt;
        bt.lo = head;
        bt.hi = hi;
        atomic_init(&bt.next, 0);
        bt.out = calloc(hi - head, sizeof(EndSets));
        bt.plans = calloc(hi - head, sizeof(uint64_t));
        run_parallel(expand_worker, &bt);
        for (uint32_t k = 0; k < hi - head; k++) {
            EndSets *s = &bt.out[k];
            total_plans += bt.plans[k];
            total_sets += s->count;
            int bucket = s->count == 0 ? 0 : s->count < 10 ? 1 : s->count < 100 ? 2 : s->count < 1000 ? 3 : 4;
            sets_hist[bucket]++;
            for (uint64_t t = 0; t < s->count; t++)
                for (int u = 0; u < s->n[t]; u++)
                    if (memo_insert(&MEMO, &s->b[t * CL.D + u], CAP, &added) < 0) capped = 1;
            es_free(s);
        }
        free(bt.out);
        free(bt.plans);
        head = hi;
        if (now_s() - last > 30) {
            last = now_s();
            fprintf(stderr, "progress expanded=%u discovered=%u plans=%llu secs=%.0f\n", head, MEMO.count,
                    (unsigned long long)total_plans, last - t0);
        }
    }
    uint32_t explored = head;
    double t1 = now_s();
    /* Unexpanded boards (time cut) are outside: shrink the memo view to the explored prefix. */
    alive = malloc(explored ? explored : 1);
    for (uint32_t k = 0; k < explored; k++) atomic_init(&alive[k], 1);
    uint32_t saved_count = MEMO.count;
    MEMO.count = explored; /* memo_find may still return an index >= explored: treat as dead */
    /* Rebuild the table so that only explored boards are found. */
    {
        free(MEMO.slots);
        MEMO.nslots = 1024;
        while (MEMO.nslots < 2ull * explored + 2) MEMO.nslots *= 2;
        MEMO.slots = calloc(MEMO.nslots, sizeof(uint32_t));
        for (uint32_t k = 0; k < explored; k++) {
            uint64_t i = board_hash(&MEMO.boards[k]) & (MEMO.nslots - 1);
            while (MEMO.slots[i]) i = (i + 1) & (MEMO.nslots - 1);
            MEMO.slots[i] = k + 1;
        }
    }
    int rounds = 0;
    uint32_t live = explored;
    for (;;) {
        Round rd;
        rd.n = explored;
        atomic_init(&rd.next, 0);
        atomic_init(&rd.removed, 0);
        run_parallel(round_worker, &rd);
        rounds++;
        uint32_t rem = atomic_load(&rd.removed);
        live -= rem;
        fprintf(stderr, "round %d removed=%u live=%u secs=%.0f\n", rounds, rem, live, now_s() - t0);
        if (rem == 0) break;
    }
    double t2 = now_s();
    int empty_in = explored > 0 && alive[0];
    printf("COMPLETE kinds=%u D=%d H=%d K=%d partner=%d cap=%u explored=%u discovered=%u status=%s "
           "plans=%llu end_sets=%llu sets_per_board(0,1-9,10-99,100-999,1000+)=%llu,%llu,%llu,%llu,%llu "
           "C=%u empty_in_C=%s rounds=%d explore_secs=%.1f closure_secs=%.1f\n",
           CL.kinds, CL.D, CL.H, CL.K, CL.partner, CAP, explored, saved_count,
           time_cut ? "TIME_CUT" : capped ? "CAPPED" : "EXHAUSTED", (unsigned long long)total_plans,
           (unsigned long long)total_sets, (unsigned long long)sets_hist[0], (unsigned long long)sets_hist[1],
           (unsigned long long)sets_hist[2], (unsigned long long)sets_hist[3], (unsigned long long)sets_hist[4], live,
           empty_in ? "yes" : "no", rounds, t1 - t0, t2 - t1);
    fflush(stdout);
    if (!empty_in) return 0;
    return emit_family(outdir);
}

/* ------------------------------------------------------------------ depth-first closure */

/* search -m dfs: the same greatest fixed point, decided for the empty board by
 * a depth-first AND-OR search instead of exploring everything first. A board
 * is white (unseen), gray (on the stack, assumed good), green (a plan whose
 * end boards were all good when it was found) or black (no plan of the class
 * has all its end boards good). Black is exact: a board turns black only when
 * every plan has a black end board, and black boards never come back. Green
 * is provisional (it may rest on a gray board that later turned black), so
 * after the search the greens are cut to their greatest closed subset under
 * their recorded plans; if the empty board drops out, greens are cleared and
 * the search reruns with the black marks kept. Child end sets are visited in
 * a fixed order (sets with gray or green boards first, then fewest cells),
 * which changes only how soon a family is found: every plan is still tried
 * before a board turns black, so a black empty board is exact for the class
 * and limits unless the board cap was hit. */

enum { WHITE = 0, GRAY = 1, GREEN = 2, BLACK = 3 };

static uint8_t *color;
static int32_t *chosen; /* D indices per board: the green plan's end set (-1 padded) */
static uint32_t color_alloc;

static void color_fit(void) {
    if (MEMO.count <= color_alloc) return;
    uint32_t n = color_alloc ? color_alloc : 1024;
    while (n < MEMO.count) n *= 2;
    color = realloc(color, n);
    chosen = realloc(chosen, sizeof(int32_t) * (size_t)n * CL.D);
    memset(color + color_alloc, 0, n - color_alloc);
    color_alloc = n;
}

static int board_cells(const Board *b) {
    int n = 0;
    for (int k = 0; k < 10; k++) n += __builtin_popcount(b->c[k]);
    return n;
}

typedef struct { uint32_t idx; uint64_t start; uint32_t n, si, ei; } Frame;

static int32_t *pool;
static uint64_t pool_len, pool_alloc;
static int dfs_capped = 0;

typedef struct { int32_t e[MAXD]; uint64_t key; } SetKey;

static int setkey_cmp(const void *a, const void *b) {
    const SetKey *x = a, *y = b;
    return x->key < y->key ? -1 : x->key > y->key;
}

/* Child order (-O): 0 fewest cells, 1 lowest height, 2 fewest holes, each
 * then fewest cells; -r SEED breaks the remaining ties at random. */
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

/* Expand board idx: append its distinct end sets (as memo indices) to the pool. */
static uint32_t expand_sets(uint32_t idx, Enum *e, EndSets *es) {
    (void)e;
    Board root = MEMO.boards[idx];
    uint64_t lv, ev;
    collect_all(&root, es, &lv, &ev);
    SetKey *keys = malloc(sizeof(SetKey) * (es->count ? es->count : 1));
    uint32_t n = 0;
    for (uint64_t t = 0; t < es->count; t++) {
        SetKey k;
        int good = 0, ok = 1, known = 0;
        uint64_t worst = 0;
        for (int u = 0; u < CL.D; u++) k.e[u] = -1;
        for (int u = 0; u < es->n[t]; u++) {
            const Board *b = &es->b[t * CL.D + u];
            int added;
            int64_t f = memo_insert(&MEMO, b, CAP, &added);
            if (f < 0) { dfs_capped = 1; ok = 0; break; }
            color_fit();
            if (color[f] == BLACK) { ok = 0; break; }
            if (color[f] == GRAY || color[f] == GREEN) known++;
            k.e[u] = (int32_t)f;
            uint64_t c = order_metric(b);
            if (c > worst) worst = c;
        }
        if (!ok) continue;
        good = known == es->n[t];
        uint32_t jitter = 0;
        if (ORDER_SEED) {
            uint32_t x = (uint32_t)(board_hash(&es->b[t * CL.D]) ^ ORDER_SEED) | 1u;
            jitter = xs_next(&x) & 0xFFFFu;
        }
        k.key = ((uint64_t)(good ? 0 : known ? 1 : 2) << 56) | (worst << 16) | jitter;
        keys[n++] = k;
    }
    qsort(keys, n, sizeof(SetKey), setkey_cmp);
    if (pool_len + (uint64_t)n * CL.D > pool_alloc) {
        while (pool_len + (uint64_t)n * CL.D > pool_alloc) pool_alloc = pool_alloc ? pool_alloc * 2 : 1u << 20;
        pool = realloc(pool, sizeof(int32_t) * pool_alloc);
    }
    for (uint32_t t = 0; t < n; t++)
        for (int u = 0; u < CL.D; u++) pool[pool_len++] = keys[t].e[u];
    free(keys);
    es_free(es);
    return n;
}

/* One depth-first pass from the empty board. Returns 1 (empty green), 0
 * (empty black), -1 (time cut). */
static int dfs_pass(double t0, uint64_t *expanded, uint32_t *maxdepth) {
    Enum *e = enum_new();
    EndSets es;
    uint32_t fcap = 1024, depth = 0;
    Frame *st = malloc(sizeof(Frame) * fcap);
    pool_len = 0;
    color[0] = GRAY;
    st[0] = (Frame){0, 0, 0, 0, 0};
    st[0].n = expand_sets(0, e, &es);
    (*expanded)++;
    depth = 1;
    int result = -2;
    while (depth > 0) {
        Frame *f = &st[depth - 1];
        int done = -1; /* 1 success, 0 failure */
        if (f->si == f->n) done = 0;
        else {
            int32_t *set = &pool[f->start + (uint64_t)f->si * CL.D];
            if (f->ei == (uint32_t)CL.D || set[f->ei] < 0) done = 1;
            else {
                int32_t u = set[f->ei];
                if (color[u] == BLACK) { f->si++; f->ei = 0; }
                else if (color[u] == GRAY || color[u] == GREEN) f->ei++;
                else {
                    if (now_s() - t0 > SECONDS) { result = -1; break; }
                    if (depth == fcap) { fcap *= 2; st = realloc(st, sizeof(Frame) * fcap); f = &st[depth - 1]; }
                    color[u] = GRAY;
                    uint64_t start = pool_len;
                    uint32_t n = expand_sets((uint32_t)u, e, &es);
                    st[depth] = (Frame){(uint32_t)u, start, n, 0, 0};
                    depth++;
                    if (depth > *maxdepth) *maxdepth = depth;
                    (*expanded)++;
                    continue;
                }
            }
        }
        if (done < 0) continue;
        uint32_t idx = f->idx;
        if (done) {
            color[idx] = GREEN;
            int32_t *set = &pool[f->start + (uint64_t)f->si * CL.D];
            for (int u = 0; u < CL.D; u++) chosen[(uint64_t)idx * CL.D + u] = set[u];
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
    free(e);
    return result;
}

static int run_dfs(const char *outdir) {
    double t0 = now_s();
    memo_init(&MEMO);
    Board empty;
    memset(&empty, 0, sizeof empty);
    int added;
    memo_insert(&MEMO, &empty, CAP, &added);
    color_fit();
    uint64_t expanded = 0;
    uint32_t maxdepth = 0;
    int passes = 0, r = 0;
    uint32_t greens = 0;
    for (;;) {
        passes++;
        r = dfs_pass(t0, &expanded, &maxdepth);
        if (r != 1) break;
        /* Cut the greens to their greatest subset closed under the recorded plans. */
        for (;;) {
            uint32_t cut = 0;
            for (uint32_t k = 0; k < MEMO.count; k++) {
                if (color[k] != GREEN) continue;
                for (int u = 0; u < CL.D; u++) {
                    int32_t v = chosen[(uint64_t)k * CL.D + u];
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
    uint32_t blacks = 0;
    greens = 0;
    for (uint32_t k = 0; k < MEMO.count; k++) blacks += color[k] == BLACK, greens += color[k] == GREEN;
    const char *status = r == 1 ? "FOUND" : r == -1 ? "TIME_CUT" : dfs_capped ? "CAPPED" : "EXHAUSTED";
    const char *verdict = r == 1 ? "yes" : r == 0 ? "no" : "unknown";
    printf("COMPLETE_DFS kinds=%u D=%d H=%d K=%d partner=%d cap=%u expanded=%llu discovered=%u black=%u green=%u "
           "max_depth=%u passes=%d status=%s empty_in_C=%s secs=%.1f\n",
           CL.kinds, CL.D, CL.H, CL.K, CL.partner, CAP, (unsigned long long)expanded, MEMO.count, blacks, greens, maxdepth,
           passes, status, verdict, now_s() - t0);
    fflush(stdout);
    if (r != 1) return 0;
    /* Widen to the greatest closed subset of every discovered board that is
     * not black (the greens are inside it), then extract from that set. */
    alive = malloc(MEMO.count);
    for (uint32_t k = 0; k < MEMO.count; k++) atomic_init(&alive[k], color[k] != BLACK);
    uint32_t live = 0;
    for (uint32_t k = 0; k < MEMO.count; k++) live += color[k] != BLACK;
    int rounds = 0;
    for (;;) {
        Round rd;
        rd.n = MEMO.count;
        atomic_init(&rd.next, 0);
        atomic_init(&rd.removed, 0);
        run_parallel(round_worker, &rd);
        rounds++;
        uint32_t rem = atomic_load(&rd.removed);
        live -= rem;
        if (rem == 0) break;
    }
    printf("CLOSED_SET size=%u (greatest closed subset of the discovered non-black boards) rounds=%d empty_in=%s\n", live,
           rounds, alive[0] ? "yes" : "no");
    fflush(stdout);
    if (!alive[0]) return 4;
    return emit_family(outdir);
}

/* ------------------------------------------------------------------ main */

static void usage(void) {
    fprintf(stderr,
            "usage: complete search -k MASK -d D -H H [-K HOLES] [-c CAP] [-t THREADS] [-s SECONDS] [-p] [-m bfs|dfs [-O 0|1|2] [-r SEED]] -o OUTDIR\n"
            "       complete count -k MASK -d D -H H [-K HOLES] [-t THREADS] [-p]\n"
            "       complete place N SEED\n");
    exit(2);
}

int main(int argc, char **argv) {
    if (argc < 2) usage();
    if (!strcmp(argv[1], "place")) {
        if (argc != 4) usage();
        return run_place(atol(argv[2]), (uint32_t)strtoul(argv[3], NULL, 10));
    }
    int count_mode = !strcmp(argv[1], "count");
    if (strcmp(argv[1], "search") && !count_mode) usage();
    uint32_t kinds = 127;
    int dfs_mode = 0;
    int D = 1, H = 8, K = 1000, partner = 0;
    const char *outdir = NULL;
    for (int a = 2; a < argc; a++) {
        const char *o = argv[a];
        if (!strcmp(o, "-p")) { partner = 1; continue; }
        if (a + 1 >= argc) usage();
        const char *v = argv[++a];
        if (!strcmp(o, "-k")) kinds = (uint32_t)strtoul(v, NULL, 10);
        else if (!strcmp(o, "-d")) D = atoi(v);
        else if (!strcmp(o, "-H")) H = atoi(v);
        else if (!strcmp(o, "-K")) K = atoi(v);
        else if (!strcmp(o, "-c")) CAP = (uint32_t)strtoul(v, NULL, 10);
        else if (!strcmp(o, "-t")) THREADS = atoi(v);
        else if (!strcmp(o, "-s")) SECONDS = atof(v);
        else if (!strcmp(o, "-o")) outdir = v;
        else if (!strcmp(o, "-m")) dfs_mode = !strcmp(v, "dfs");
        else if (!strcmp(o, "-O")) ORDER = atoi(v);
        else if (!strcmp(o, "-r")) ORDER_SEED = (uint32_t)strtoul(v, NULL, 10);
        else usage();
    }
    if (count_mode) outdir = "-";
    if (!outdir || kinds == 0 || kinds > 127 || D < 1 || D > MAXD || H < 1 || H > 20 || THREADS < 1) usage();
    class_init(&CL, kinds, D, H, K, partner);
    if (count_mode) {
        /* Plans and distinct end sets from the empty board only. */
        EndSets es;
        Board empty;
        memset(&empty, 0, sizeof empty);
        double t0 = now_s();
        uint64_t lv, ev;
        collect_all(&empty, &es, &lv, &ev);
        printf("COUNT kinds=%u D=%d H=%d K=%d partner=%d plans=%llu end_sets=%llu subset_evals=%llu threads=%d secs=%.2f\n",
               CL.kinds, CL.D, CL.H, CL.K, CL.partner, (unsigned long long)lv, (unsigned long long)es.count,
               (unsigned long long)ev, THREADS, now_s() - t0);
        return 0;
    }
    return dfs_mode ? run_dfs(outdir) : run_search(outdir);
}
