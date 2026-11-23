# Shared word-equality proofs

The third requested maintenance pass adds `Proofs/WordEquality.bend` and
replaces 110 repeated constructor-congruence prefixes in twenty proof modules.
Every existing law statement, hypothesis, operand and equality witness remains
unchanged. The two new internal lemmas are logical transport facts derived from
Base's existing `Equal.cong`; they add no game behavior or survival claim.

| Lemma | Exact contract |
|---|---|
| `WordEq.cons(n,head,a,b,e)` | For any natural width, a shared Boolean head and evidence `a == b : Word(n)`, conclude `WCon{head,a} == WCon{head,b} : Word(1+n)`. This includes width zero. |
| `WordEq.u32(a,b,e)` | For exactly 32-bit payloads with evidence of their equality, conclude equality of their U32 wrappers. |

Width/head/word arguments are erased, as in Base congruence; equality evidence
is not erased. These lemmas transport an existing equality. They do not supply
it for unequal inputs, compare differing heads, decide equality, prove a
converse or establish a Tetris transition. Constructor and U32 operations stay
in Base, and `Tetris/Game.bend` stays byte-for-byte unchanged.

The pinned Base has generic congruence but no specialized constructor lemma.
No installed mathlib index was found; no dependency was added. A fresh blind
reviewer saw only the two stripped statements and pinned Base. Its translation
matches the contracts, including erasure, inhabited equality premises and the
zero-width boundary. It reported seeing unrelated primitive/Nat proof excerpts
while searching the allowed Base file; no target proof, implementation,
transformation, plan or history was exposed. That scope caveat is retained in
`artifacts/proof-constructors/review/assessment.md`.

## Mechanical folding and exact expansion

The prototype freezes the complete original 116-file source tree. A restricted
recognizer identifies only `Equal.cong` calls whose first type is a word and
whose function is a matching `WCon` or U32 constructor. It checks exact widths,
matching lambda-variable use and that the head is independent of that lambda
binder. Integer/successor widths are recognized conservatively. Other calls
remain unchanged; this is not a general Bend parser or optimizer.

Eighty `WCon` and thirty U32 prefixes become the named calls. All following
operand/evidence text remains exact. Per-site original/replacement spans and
positions are recorded. Expanding every folded prefix and removing the added
import recovers every original source byte in the twenty modified modules.
The helper bodies are exactly the corresponding Base congruences. No existing
binder, induction, rewrite, lemma statement or witness expression is removed.
Every old public/root/example source outside those modules remains exact.

The recognizer's first draft tried to split unrelated `Maybe<&2, ...>` type
arguments and reported a false arity error. Its retained `analyze-v1.py` is
superseded by the deliberately word-only recognizer. The first adoption script
also treated a recorded relative filename as already repository-prefixed; it
failed before writing any Bend file. Explicit root-relative adoption succeeds.
Both harness corrections are recorded; no failed run is a passing proof.

## Compression and checker observations

| Metric | Original | Folded |
|---|---:|---:|
| Complete pure Bend source bytes | 1,615,021 | 1,612,274 |
| Source files | 116 | 117 |
| Repeated prefixes replaced | — | 110 across twenty files |
| Deterministically framed source bytes | 1,617,663 | 1,614,942 |
| Framed source gzip-9 bytes | 169,041 | 169,293 |

The prefixes save 4,284 bytes before twenty imports (740 bytes) and the new
797-byte helper module, for a net 2,747-byte source reduction. Whole-corpus
gzip output grows by 252 bytes. These are source-text measurements, not proof
certificate, machine-state or runtime-memory compression results.

A fresh sequential A–B–B–A main-entry check uses the same ten-CPU/sixty-wall
wrapper, with no overlapping Game work:

| Trial | Wall seconds | Child CPU seconds |
|---|---:|---:|
| Original A1 | 6.591478 | 8.187919 |
| Folded B1 | 6.579798 | 8.003883 |
| Folded B2 | 6.482898 | 8.015763 |
| Original A2 | 6.494272 | 8.052305 |

The observed wall means are 6.542875 versus 6.531348 seconds; differences are
within trial spread. No checker speedup is established. The abstraction is
retained for less repeated proof scaffolding and reusable explicit contracts,
with no observed budget regression in these trials. The game runtime and
representation are unchanged.

## Validation

Seven ordinary typed canaries instantiate both shared heads at width zero,
a width-33 result, empty/high/alternating/all-one U32 payloads. Three separate
false equations are rejected when equal-tail, shared-head or equal-payload
conditions are omitted. The new lemmas have three registered contract mutants:
remove tail equality, require a different head on one output, or remove payload
equality. Focused baseline/rejection checks pass for all three. The original
140 mutation rows remain unchanged; the complete suite now has 143 mutants
and 49 distinct positive entries.

The public root still has 135 law declarations and examples still have 33.
Two reusable helper laws bring the full corpus to 170 declarations across
117 files. They are reachable through all four existing proof entries. No
entry or old claim is removed. The prior source/entry-count snapshots in
`PROOF-TOOLING.md` and `PROOF-IMPORTS.md` retain their historical identities.
The complete final `make -C proofs-bend test` passes in 327.039711 seconds:
all 170 declarations, 49 fresh positive entries, 143 mutants (34 Game and 109
specification/contract cases), 36 negatives, sixteen tooling-control groups and
all existing finite integrations. Maximum observed child RSS is 635,551,744
bytes, a component observation rather than an aggregate or hard memory bound.
The ordinary checker limits remain ten CPU / sixty wall seconds.

Because the proof library is a dependency of the latest finite witnesses, all
54 existing literal Program claims are rechecked in 34 entries, alongside a
fresh positive and three semantic rejections. The four-worker cohort takes
5.921923 seconds with unchanged per-entry limits, after the full suite ends.
All original literal/data hashes remain exact. Their conditional local-target
scope is unchanged: this does not establish actual-init reachability or safe
closure.

The final independent audit validates every original/replacement prefix,
reconstructs all original source bytes, checks the reviewed helper statements
and exact Base bodies, retains all 168 original declarations, and adds only
the two helper facts. It independently resolves all 143 mutation selections
and compares every case tree and rejection log. Existing mutation rows and
public/example sources are unchanged. An intermediate audit is retained as
`audit-v1.json`; the final pass additionally recomputes each exact mutant from
its selector rather than only comparing its recorded digest.

The final audit is `artifacts/proof-constructors/audit.json`, SHA-256
`2eb4f05454fd74a2668669f7ee23a00d0a7389b379d48533f97062fd7f71a537`. Its manifest binds
312 files / 3,501,298 bytes, SHA-256
`d736bf1c0ea3b370b6acd7ed255ce41fe40fe2c5b7e6ed42a764f043f5e4b900`.
The full default log SHA-256 is
`a34f3417b212973f3bb019aae40615706d5f602abdf03dd6a1517486124e22be`.
The fresh literal recheck report SHA-256 is
`279503b06a4857d22f17691ffed197b441326ae45c8d37ffdcdef33fd27ac2c1`.
All generated scripts, source copies, review/diagnostic evidence and reports
remain ignored. The audit binds all delivered source identities.

| Shared source | SHA-256 |
|---|---|
| `Proofs/WordEquality.bend` | `0e272b21243673d2337420ec5fb7331078f2ca91783461fb7ca50b6583236f94` |
| `LAWS.bend` | `6151f68abc30710138508999c05eaf8026b3a20087a0a9523f004d5494caca7d` |
| `scripts/check-mutations.py` | `1760443e8eaae38e45f2121f06640d19531d3dc1fe717d0e0b26eaa389259fcf` |

Optional BendTT kernel verdict and uninstalled external lawcheck/bend-falsify/
statechart remain unrun. Native/SQLite and root Rust gates are skipped for
unchanged sources in this isolated worktree, without a root-main merge.

The requested three maintenance increments are complete and checked. The next goal work resumes host insertion correspondence and inverse
mask/action/window completeness. Safe-set closure and universal empty-board
entry for every legal bag ordering remain open.
