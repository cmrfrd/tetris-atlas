/* gensky B D BUMPMAX [OUT]: every hole-free board with heights <= B, some column at height 0 (no
 * full row), an even cell count, adjacent heights differing by at most D and total bumpiness
 * <= BUMPMAX; prints the count and writes the boards (ten column words per line) to OUT.
 * Build: cc -O2 -o gensky proofs-bend/scripts/gensky.c. `gensky 6 2 7 OUT` (69,211 boards) is the
 * seven-kind universe of experiment/w1-funnel; `gensky 5 5 99` counts the 25,350,275 boards of
 * -u sky:5,even. */
#include <stdio.h>
#include <stdlib.h>
static int B, D, BM; static FILE *o; static long n; static int h[10];
static void rec(int k, int cells, int bump, int z) {
    if (k == 10) {
        if (!z || (cells & 1) || bump > BM) return;
        n++;
        if (o) { for (int c = 0; c < 10; c++) fprintf(o, c ? " %u" : "%u", (1u << h[c]) - 1); fputc('\n', o); }
        return;
    }
    for (int v = 0; v <= B; v++) {
        int d = k ? abs(v - h[k - 1]) : 0;
        if (d > D || bump + d > BM) continue;
        h[k] = v; rec(k + 1, cells + v, bump + d, z || v == 0);
    }
}
int main(int argc, char **argv) {
    B = atoi(argv[1]), D = atoi(argv[2]), BM = atoi(argv[3]);
    o = argc > 4 ? fopen(argv[4], "w") : NULL;
    rec(0, 0, 0, 0);
    if (o) fclose(o);
    printf("%ld\n", n);
    return 0;
}
