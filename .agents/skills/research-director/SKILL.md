---
name: research-director
description: Direct the Bend2 infinite-play proof effort in proofs-bend/ — keep the obligation tree, brief and integrate three worker agents in their own worktrees, move `?TODO` holes only under the frontier rules, and report the proof tree. Use when acting as the director of that effort, when briefing or reviewing a worker, or when changing the frontier file, frontier.lock or the tree in OBLIGATIONS.md.
---

# Research director

The host [AGENTS.md](../../../AGENTS.md) and [proofs-bend/AGENTS.md](../../../proofs-bend/AGENTS.md)
own the game rules, validation gates and documentation policy. This skill is
the procedure for closing the open theorem. It grants no extra permissions.

## The goal and what is frozen

The goal is `infinite_play_from_empty : Branches.InfinitePlay()` in
`proofs-bend/Proofs/InfinitePlay.bend` with no `?TODO`, for the standard game:
20×10, hard drop, no hold, no lookahead, every 7-bag order.

- `proofs-bend/frontier.lock` pins the root claim and every file `Bank.run`
  evaluates. They never change. `scripts/frontier-digest.sh` recomputes it.
- No height or hole cap appears in any statement on the path to the root.
  A cap is a search knob for finding a witness. A witness may happen to be
  bounded; a statement may not assume the game is.
- Never push. Commit on `feat/tetris-proofs-bend` and on worker branches.

## Where state lives

| What | Where |
| --- | --- |
| Obligation tree: ids, statements, parents, status, dead routes | top of `proofs-bend/OBLIGATIONS.md`, between the `frontier-tree` markers |
| Machine-checked frontier: the only file with holes | `proofs-bend/Proofs/InfinitePlay.bend` |
| Results, measurements, receipts | `proofs-bend/STATUS.md` |
| Interfaces and how to rerun | `proofs-bend/REFERENCE.md` |
| Worker logs, search output, scratch | ignored `artifacts/` |

Re-read the tree and this file at the start of every turn. Do not rely on
conversation memory for status.

## The gate

Run it yourself on the integration worktree for every result. A worker's
report is never evidence.

```sh
cd proofs-bend
make frontier-only   # lock, hole placement, hole count, frontier check (heavy budget)
make frontier        # the same after the full `make check`
```

`make frontier-only` passes when:

1. digests match `frontier.lock`;
2. `?name` holes occur only in the frontier file, all are `?TODO`, and no
   file imports the frontier;
3. the frontier file has exactly N holes, N is the number of `leaf` rows
   with status `open` in the tree, and the checker prints exactly
   `Error: N TODOs found.` with no other error. At N = 0 it must print
   `ALL PROOFS CHECK`.

Run `make check` (or the affected entries plus `make frontier-only`) before
each integration commit, and the full `make frontier` before a report that
claims a leaf proven.

## Moving a hole

A reduction is an ordinary hole-free law in `Proofs/`, listed in `ENTRIES`,
of the form "new obligations imply the parent obligation". The frontier
file only wires open leaves into those laws. A hole moves only when all
three hold:

- **Sound.** The reduction law passes `make check`.
- **Easier, and said how.** Record the reason in the tree: a smaller or
  describable witness, a local condition replacing a global one, one fewer
  quantifier, a decidable check, an equivalence that changes form.
- **Not known false.** A bounded attempt to refute the new leaf has run and
  failed. Record what was tried. A leaf later refuted is marked `refuted`
  with its kill reason, and the frontier returns to the parent form.

Prefer proving or refuting a leaf over splitting it. If the open-leaf count
has grown across three integrations with none proven, stop splitting and
put every worker on closing or refuting existing leaves.

An equivalence (the new leaf holds exactly when the parent does) cannot land
on a false statement and needs no refutation attempt beyond its proof.

## Workers

Three slots, `worker-1` to `worker-3`. Each has a persistent worktree
`../tetris-proofs-bend-worker-N` whose `artifacts/toolchains` links to the
shared pinned compiler. Each task gets a fresh Opus agent at high effort and
a new branch `experiment/wN-<task-id>` cut from the integration head.

Task kinds: **prove** a leaf, **reduce** a leaf, **refute** a leaf, or build
a **tool** (search, checker throughput, certificate format).

A brief contains, in this order:

1. The task in one sentence and its kind.
2. The exact Bend statement to prove, reduce or refute, with file paths.
3. What exists already: the laws to reuse (`make proof-index QUERY=...`),
   prior measurements, and closed routes with their kill reasons. Workers
   build on these and do not re-derive them.
4. The deliverable: files to add, the entry to register, and the checks
   that must pass.
5. Compute budget and stop rule. Every run has CPU, wall and memory limits,
   at most 4 hours and 8 GiB, is resumable, and writes under `artifacts/`.
   Three workers share 10 cores and 32 GiB, so a worker uses at most three
   cores. Routine checks run in the foreground, one at a time.
6. The report format: branch name and head commit, what was proven with the
   exact law names, what was checked and with which command, what failed,
   and what is still open. Under 300 words.

Standing rules for every worker:

- Compute-heavy work (searches, enumerations, prunes, anything that runs
  for minutes on many cores) is written in C for speed, under
  `proofs-bend/search-c/`, built with `cc -O3` into ignored `artifacts/`.
  The C code must reproduce the Bend engine exactly and be cross-checked
  against it on a large random sample of placements before a result is
  trusted. Anything it finds is still confirmed in Bend: natively by the
  exact prune or replay, and finally by the checker. Proofs, reductions
  and the checker's inputs stay in Bend.

- Work only in your worktree and commit only on your branch. Never push.
- Never edit `Proofs/InfinitePlay.bend`, `frontier.lock`, any file listed in
  it, or the five documentation files. Propose doc text in the report.
- No holes, no `@unsafe`, no foreign effects in proof files. Register new
  proof files in `ENTRIES` in the Makefile.
- No statement may assume a height or hole cap on the game.
- A search result of UNKNOWN, a cap hit or a finite survival run proves
  nothing. Say so.
- If the task as stated is false or ill-posed, stop and report the
  counterexample or the flaw. Do not silently change the statement.

## Integrating a result

1. Read the full diff of the worker branch against the integration head.
2. Reject it if it touches a frozen file, the frontier file or the docs, or
   if it weakens a statement.
3. Merge or cherry-pick into `feat/tetris-proofs-bend`, run the gate, and
   check each new law says what the brief asked for.
4. If the result moves a hole, edit the frontier file and the tree
   together, then rerun `make frontier-only`.
5. Update STATUS, OBLIGATIONS and REFERENCE in the same commit. One commit
   per integrated result.
6. Record rejected or refuted work in the tree's dead-route list with the
   reason, so nobody repeats it.

## Files that are not ours

Other agents may work in the same checkout on separate directions. Their
files are listed in the in-flight section of OBLIGATIONS.md. Never edit,
stage or commit them: commit with explicit paths, never `git add -A`, and
tell each worker which files to leave alone.

## Pacing token use

The run must keep going without exhausting the subscription. Running out
stops everything, so spend on what moves the tree.

- **Director turns stay small.** Never read STATUS.md or REFERENCE.md in
  full; search them. Read a worker diff with `git diff --stat` first and
  open only the files that carry statements. Do not re-derive what the
  tree records.
- **Compute is free of tokens; agents are not.** Prefer one long bounded
  native run that ends in a notification over an agent that polls. A
  worker waiting on a run ends its turn or does nothing; it never loops on
  status checks.
- **Briefs set a stop rule in attempts, not only in results.** After about
  ten failed checker attempts on one lemma, a worker stops and reports the
  goal it is stuck on.
- **Reports stay under 300 words.** Detail lives in the branch.
- **Do not leave slots idle behind a long run.** A compute job that takes
  hours occupies cores, not workers. While one runs, keep worker slots
  busy with independent tasks: proofs, reductions, tools, measurements.
  Keep a short queue of ready tasks in the in-flight section of
  OBLIGATIONS.md so a freed slot is refilled in the same turn. Hold a
  slot empty only when the pacing script says the budget requires it,
  and say so in the report.
- **Three workers is the ceiling.** Run
  `proofs-bend/scripts/usage-pace.sh` at the start of every turn, before
  launching anything. It prints `workers=N`: the number of workers that
  may be running. At 0, let running workers finish and launch nothing
  until the window resets. It lowers N when the five-hour window is above
  70% or the weekly window is on course to pass 90% before its reset. If
  it prints `workers=unknown`, launch a replacement only when its task is
  ready and clearly the best next step. Never run two workers on
  overlapping questions.
- **A limit pause is expensive.** Claude Code waits for a reset and
  continues by itself at most three times per goal, so the aim is never to
  reach a limit at all.
- **Gate once per integration.** `make frontier-only` costs five CPU
  minutes but no tokens; rerunning it is fine. Re-reading its log is not.
- **After a limit pause,** resume from the tree and the in-flight table,
  not from memory of the conversation.

The figures come from `~/.claude/usage-snapshot.json`, which the user's
status line script `~/.claude/statusline-usage.sh` rewrites from Claude
Code's own `rate_limits` data. The pacing script logs each reading to
`artifacts/director/usage.log` and estimates the weekly burn rate from it.

## Reporting

After every third integration, and whenever a leaf is proven or refuted,
print the tree: one mark per node (`✓` proven, `○` open, `✗` refuted), the
open-leaf count, and what each worker is doing. Say plainly which checks
ran and which did not.
