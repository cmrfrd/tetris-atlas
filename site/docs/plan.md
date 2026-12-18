# Tetris Atlas Site Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A TypeScript page showing one endless live Tetris game beside a map of every board it can rest on.

**Architecture:** A pure TypeScript engine (game rules, board list, move selector) runs in a Web Worker and is checked move for move against a recorded native game. The main thread only paces and draws: a canvas board, a DOM status block and a canvas map. The build is one self-contained `dist/index.html` with the script, worker, styles, fonts and board list all inlined, so it runs straight from disk with no server.

**Tech Stack:** TypeScript (strict), Vite, Vitest, Canvas 2D, `@fontsource/stix-two-text`, `vite-plugin-singlefile`, npm. No UI framework.

**Spec:** [design.md](design.md)

## Global Constraints

- Work in `/Users/cmrfrd/Desktop/repos/cmrfrd/tetris-atlas-site` on branch `feat/atlas-site`. Touch only `site/`.
- Commit subjects use `<type>(site): <summary>`. Stage only `site/` paths.
- Site checks, run from `site/`: `npm run typecheck`, `npm test`, `npm run build`. All three pass before each commit.
- The shipped site is exactly one file, `site/dist/index.html`. It must work when opened directly from disk (`file://`) and must make no network request at all: no `fetch`, no external URL, no CDN font. Do not use Web Crypto, which is not guaranteed outside a secure context; SHA-256 is written in TypeScript. Vite's dev server is a development convenience only.
- Piece order everywhere in the engine is O, I, S, Z, T, L, J with bag bits 1, 2, 4, 8, 16, 32, 64. A full bag is 127. A mask of 0 means the next draw comes from a fresh bag.
- A board is ten 32-bit column masks, left to right, bit 0 at the floor. The game is 10 columns by 20 rows, hard drop only, rows clear before the loss test.
- The board list is pinned: 568,391 bytes, SHA-256 `ecfbe731f7daa8e7cb470a328fbbe70e56521b2cdeb820a8ea327ba3d28285b3`, 522,780 stored boards, 1,045,374 boards counting mirror images.
- Follow the **Design system** section of the spec exactly. Colours: paper `#7E8B90`, graphite `#161C1F`, graphite soft `#4A5458`, chalk `#F6F4EE`, and no others. One typeface, STIX Two Text, regular and italic only. Every size and gap is a whole number of cells or the fixed fractions the spec names.
- Design values live only in `src/ui/tokens.ts`, which publishes them as CSS custom properties on `:root`. No other file contains a hex colour, an `rgb(` value or a `px` font size.
- Invoke the `frontend-design` skill before writing any file under `src/ui/` or `styles.css`, and critique each screenshot against the spec's design system before committing.
- Page copy is exactly: title `Tetris Atlas`; labels `pieces`, `bags`, `lines`, `empty board`, `last rest`, `resting boards`, `visited this game`. Sentence case, no all-caps.
- Never name a site directory `data/` or give a site file a `.bin` or `.png` extension; the repository ignores them.
- Reference sources to port from live in `/Users/cmrfrd/Desktop/repos/cmrfrd/tetris-atlas-rule-player/proofs-bend/` (copies in `/tmp/tetris-infinite-proof/reference/`). They are read-only; do not edit that worktree.

## Review Focus

1. **The embedded board list is damaged or has the wrong digest.** The page shows `The board list didn't load. Reload the page to try again.` in place of the counters, and the board stays empty. Test in Task 4.
2. **The tab is hidden for hours, then shown again.** The game resumes from the same state and advances one piece at a time, with no burst of catch-up moves. Test in Task 5.
3. **A move takes longer than the pacing beat.** The board waits for it. No piece is skipped or shown twice, and the counters match the number of pieces shown. Test in Task 5.
4. **A narrow or very short viewport** (375 px wide; 700 by 360 landscape). The board stays whole, cells stay at least 12 px, and the map stacks below the board. Test in Task 5.
5. **Reduced motion is requested.** No drop or flash is drawn; every piece still appears and settles. Test in Task 5.

## File Structure

```text
site/
  package.json, tsconfig.json, vite.config.ts, index.html, .gitignore, README.md
  src/family/leaf.gaps             the pinned board list, inlined into the build
  tests/fixtures/ready-game.txt    recorded native game: "READY" then 3,584 answers
  src/engine/pieces.ts             pieces, shapes, rotations, move catalogs
  src/engine/board.ts              draw, play, clear, loss, validity
  src/engine/family.ts             gap decoding, board key, mirror, membership
  src/engine/player.ts             pruning test and move selection
  src/engine/session.ts            shuffled bags and one endless game
  src/engine/worker.ts             loads the list, serves steps and the map raster
  src/engine/protocol.ts           message types shared with the page
  src/ui/tokens.ts                 colours and contrast
  src/ui/layout.ts                 cell size and stacking from the viewport
  src/ui/timeline.ts               what the board shows at each instant of a step
  src/ui/runner.ts                 pacing between worker and views
  src/ui/board-view.ts             canvas board
  src/ui/status.ts                 bag row and counters
  src/engine/address.ts            where a board sits on the map; the density raster
  src/ui/trail.ts                  the game's recent rests
  src/ui/map-view.ts               canvas map
  src/main.ts, src/styles.css
```

---

### Task 1: Game engine, checked against the recorded game

**Files:**
- Create: `site/package.json`, `site/tsconfig.json`, `site/vite.config.ts`, `site/.gitignore`, `site/index.html` (empty shell), `site/src/engine/pieces.ts`, `site/src/engine/board.ts`
- Create: `site/tests/fixtures/ready-game.txt`, `site/tests/fixture.ts`
- Test: `site/tests/board.test.ts`

**Interfaces:**
- Produces, `pieces.ts`:
  - `PIECES: readonly ['O','I','S','Z','T','L','J']`, `type Piece`, `type Rotation = 0 | 1 | 2 | 3` (R0, R90, R180, R270 in the Bend naming)
  - `pieceMask(p: Piece): number`, `interface Move { rotation: Rotation; column: number }`
  - `shapeWidth(p: Piece, r: Rotation): number`
  - `actions(p: Piece): readonly Move[]` — the reduced catalog of `Predecessor.actions`: rotations `[R0]` for O, `[R0,R90]` for I, S, Z, all four otherwise; within a rotation, columns `0 .. 10 - width` ascending
  - `EVERY_MOVE: readonly Move[]` — 40 moves: R0 columns 0–9, then R90, R180, R270
  - `rustDegrees(p: Piece, r: Rotation): 0 | 90 | 180 | 270` — `90 * r`, except J swaps 90 and 270
- Produces, `board.ts`:
  - `type Board = Uint32Array` (length 10), `interface State { board: Board; remaining: number }`, `interface Turn { board: Board; remaining: number; current: Piece }`
  - `type Outcome = { kind: 'invalid' } | { kind: 'topout' } | { kind: 'played'; state: State; lines: number; landed: Board; fullRows: number }` — `landed` is the board after the drop and before clearing; `fullRows` is the mask of rows that cleared
  - `initState(): State`, `draw(s: State, p: Piece): Turn | null`, `play(t: Turn, m: Move): Outcome`, `nodeValid(s: State): boolean`
- Produces, `tests/fixture.ts`: `loadGame(): { piece: Piece; degrees: number; column: number; lines: number; remaining: number; columns: number[] }[]` — the piece of each row is the bit that left the bag mask (previous mask, or 127 when the previous mask was 0)

- [ ] **Step 1: Scaffold the package**

`vite.config.ts` uses `vite-plugin-singlefile`, sets `build.assetsInlineLimit` to `100_000_000` so fonts are inlined, and lists `**/*.gaps` in `assetsInclude`. `package.json` scripts: `dev: vite`, `build: vite build`, `typecheck: tsc --noEmit`, `test: vitest run`. Dev dependencies: `typescript`, `vite`, `vitest`, `vite-plugin-singlefile`. Dependency: `@fontsource/stix-two-text`. `tsconfig.json`: `strict`, `noUncheckedIndexedAccess`, `target ES2022`, `lib ["ES2022","DOM","WebWorker"]`. `.gitignore`: `node_modules/`, `dist/`. Copy the fixture:

```sh
cp /Users/cmrfrd/Desktop/repos/cmrfrd/tetris-atlas-rule-player/artifacts/rule-player/phase13/ready-game site/tests/fixtures/ready-game.txt
```

- [ ] **Step 2: Write the failing tests**

```ts
// tests/board.test.ts
test('fixture has 3,584 answers and starts with I', () => {
  const game = loadGame();
  expect(game.length).toBe(3584);
  expect(game[0]).toMatchObject({ piece: 'I', degrees: 0, column: 0, lines: 0, remaining: 125 });
});

test('engine reproduces every board of the recorded game', () => {
  let state = initState(); let lines = 0;
  for (const row of loadGame()) {
    const turn = draw(state, row.piece)!;
    const move = actions(row.piece).concat(EVERY_MOVE)
      .find(m => rustDegrees(row.piece, m.rotation) === row.degrees && m.column === row.column)!;
    const out = play(turn, move);
    if (out.kind !== 'played') throw new Error('not played');
    expect(out.lines).toBe(row.lines);
    expect(out.state.remaining).toBe(row.remaining);
    expect(Array.from(out.state.board)).toEqual(row.columns);
    state = out.state; lines += out.lines;
  }
  expect(lines).toBe(1430);
});

test('draw rejects a piece already taken from the bag', () => {
  const t = draw(initState(), 'I')!;
  expect(draw({ board: t.board, remaining: t.remaining }, 'I')).toBeNull();
});

test('a move past the right wall is invalid, not a loss', () => {
  expect(play(draw(initState(), 'I')!, { rotation: 0, column: 7 }).kind).toBe('invalid');
});

test('catalog sizes', () => {
  expect(actions('O').length).toBe(9);
  expect(actions('I').length).toBe(17);
  expect(actions('T').length).toBe(34);
  expect(EVERY_MOVE.length).toBe(40);
});
```

- [ ] **Step 3: Run the tests and confirm they fail**

Run: `cd site && npm install && npm test`
Expected: FAIL, modules not found.

- [ ] **Step 4: Implement `pieces.ts` and `board.ts`**

Port `Tetris/Game.bend` literally: keep its packed column shapes (`col_1000` = `0x80000003` and so on), `distance`, `place_window`, `full_rows`, `collapse` and `is_lost`. Two traps in JavaScript: use `>>>` throughout, and note `x >>> 32` equals `x`, so an absent shape column must be skipped when taking the minimum distance rather than given distance 32. `nodeValid` is `Policy.node_valid`: no full row, no cell at row 20 or above, mask below 128.

- [ ] **Step 5: Run the tests and confirm they pass**

Run: `npm run typecheck && npm test`
Expected: PASS, 5 tests.

- [ ] **Step 6: Commit**

```sh
git add site && git commit -m "feat(site): game engine matching the recorded native game"
```

---

### Task 2: The board list

**Files:**
- Create: `site/src/family/leaf.gaps`, `site/src/engine/family.ts`
- Test: `site/tests/family.test.ts`

**Interfaces:**
- Consumes: `Board`, `loadGame()` from Task 1.
- Produces:
  - `FAMILY_PIN = { bytes: 568391, sha256: 'ecfbe731f7daa8e7cb470a328fbbe70e56521b2cdeb820a8ea327ba3d28285b3', stored: 522780, boards: 1045374 } as const`
  - `boardKey(b: Board): number | null` — base-7 number of the ten column heights with the leftmost column most significant; `null` unless every column mask is one of 0, 1, 3, 7, 15, 31, 63
  - `mirrorKey(key: number): number` — the key with its ten digits reversed
  - `sha256Hex(bytes: Uint8Array): string` — a plain TypeScript SHA-256, synchronous, no Web Crypto
  - `class Family { static decode(gaps: Uint8Array): Family; readonly boards: number; hasKey(key: number): boolean; has(b: Board): boolean; forEachKey(visit: (key: number) => void): void }` — holds both orientations, so `has` is one lookup

- [ ] **Step 1: Copy the list**

```sh
cp /Users/cmrfrd/Desktop/repos/cmrfrd/tetris-atlas-rule-player/artifacts/rule-player/leaf.gaps site/src/family/leaf.gaps
```

- [ ] **Step 2: Write the failing tests**

```ts
const gaps = new Uint8Array(readFileSync('src/family/leaf.gaps'));

test('sha256 known answers', () => {
  expect(sha256Hex(new Uint8Array(0))).toBe('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
  expect(sha256Hex(new TextEncoder().encode('abc'))).toBe('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
});

test('the list matches its pin', () => {
  expect(gaps.length).toBe(FAMILY_PIN.bytes);
  expect(sha256Hex(gaps)).toBe(FAMILY_PIN.sha256);
});

test('decoding gives 1,045,374 boards including empty', () => {
  const family = Family.decode(gaps);
  expect(family.boards).toBe(1045374);
  expect(family.hasKey(0)).toBe(true);
  let n = 0; family.forEachKey(() => n++);
  expect(n).toBe(1045374);
});

test('the list is closed under mirroring', () => {
  const family = Family.decode(gaps);
  family.forEachKey(k => { if (!family.hasKey(mirrorKey(k))) throw new Error(String(k)); });
});

test('every bag of the recorded game ends on a listed board', () => {
  const family = Family.decode(gaps);
  const ends = loadGame().filter(r => r.remaining === 0);
  expect(ends.length).toBe(512);
  for (const r of ends) expect(family.has(Uint32Array.from(r.columns))).toBe(true);
});

test('keys', () => {
  expect(boardKey(new Uint32Array(10))).toBe(0);
  expect(boardKey(Uint32Array.from([1,0,0,0,0,0,0,0,0,3]))).toBe(7 ** 9 + 2);
  expect(boardKey(Uint32Array.from([5,0,0,0,0,0,0,0,0,0]))).toBeNull();   // a hole
  expect(boardKey(Uint32Array.from([127,0,0,0,0,0,0,0,0,0]))).toBeNull(); // height 7
  expect(mirrorKey(7 ** 9 + 2)).toBe(2 * 7 ** 9 + 1);
});

test('a truncated list is rejected', () => {
  expect(() => Family.decode(gaps.subarray(0, 1000))).toThrow();
});
```

- [ ] **Step 3: Run and confirm failure** — `npm test`, expected FAIL on the missing module.

- [ ] **Step 4: Implement `family.ts`**

The stream is the inverse of `emit` in `search-c/rule-player.c`. Each entry is a little-endian base-128 varint (high bit set means another byte follows):

```ts
let next = 0;
for each varint gap:  next += gap;  key = 2 * next;  next += 1;
```

There must be exactly 522,780 entries and no bytes left over; otherwise throw. Store membership as a bitset indexed by `key >>> 1` (every listed key is even) of `ceil(7 ** 10 / 16)` bytes, setting both `key` and `mirrorKey(key)`.

- [ ] **Step 5: Run and confirm pass** — `npm run typecheck && npm test`.

- [ ] **Step 6: Commit** — `git add site && git commit -m "feat(site): decode and pin the resting-board list"`

---

### Task 3: The move selector

**Files:**
- Create: `site/src/engine/player.ts`, `site/tests/bench-player.test.ts`
- Test: `site/tests/player.test.ts`

**Interfaces:**
- Consumes: Tasks 1 and 2.
- Produces:
  - `feasible(left: number, s: State): boolean`
  - `choose(t: Turn, family: Family): Move` — throws `Error('no legal reply')` if nothing wins

- [ ] **Step 1: Write the failing tests**

```ts
// Moves are compared after the J rotation renaming used by the recording.
function replay(count: number) {
  const family = Family.decode(gaps); let state = initState();
  for (const row of loadGame().slice(0, count)) {
    const turn = draw(state, row.piece)!;
    const move = choose(turn, family);
    expect([rustDegrees(row.piece, move.rotation), move.column]).toEqual([row.degrees, row.column]);
    const out = play(turn, move); if (out.kind !== 'played') throw new Error('not played');
    state = out.state;
  }
}
test('selector reproduces the first 50 bags of the recorded game', () => replay(350), 120_000);
test.runIf(process.env.GOLDEN === 'full')('selector reproduces all 3,584 moves', () => replay(3584), 3_600_000);

test('throws when no move reaches a listed board', () => {
  // Last piece of a bag on a board with a ten-high column: no landing is listed.
  const board = new Uint32Array(10); board[0] = 0x3ff;
  const turn = draw({ board, remaining: 1 }, 'O')!;
  expect(() => choose(turn, Family.decode(gaps))).toThrow('no legal reply');
});
```

- [ ] **Step 2: Run and confirm failure.**

- [ ] **Step 3: Implement `player.ts`**

Port `Tetris/RefillPlayer.bend` and its fallback `Tetris/RefillExact.bend`. The selection order is what the recorded game pins, so keep it exact:

```text
choose(turn):
  n = popcount(turn.remaining)                 # pieces left after this one
  for move in actions(turn.current):           # reduced catalog, in order
    if wins(n, play(turn, move)): return move
  for move in EVERY_MOVE:                      # fallback, no pruning
    if winsExact(n, play(turn, move)): return move
  throw 'no legal reply'

wins(n, outcome):                              # outcome not played -> false
  s = outcome.state
  if n == 0: return nodeValid(s) and s.remaining == 0 and family.has(s.board)
  if not (nodeValid(s) and feasible(n, s)): return false
  for piece in O, I, S, Z, T, L, J with its bit set in s.remaining:
    if no move in actions(piece) has wins(n - 1, play(draw(s, piece), move)): return false
  return true
```

`winsExact` is the same without `feasible` and with `EVERY_MOVE` as the inner catalog. `feasible` is `forced`, `gaps`, `cover`, `possible`, `budget`, `allowed` from `RefillPlayer.bend`, ported bit for bit. The search may use any allocation-free internal board representation; the exported signatures stay as given.

- [ ] **Step 4: Run and confirm pass** — `npm run typecheck && npm test`.

- [ ] **Step 5: Measure**

`tests/bench-player.test.ts` holds one test, skipped unless `BENCH` is set, that replays the first 700 recorded pieces through `choose` and prints `mean_ms=… max_ms=…`. Run: `BENCH=1 npx vitest run tests/bench-player.test.ts`.
Gate: `mean_ms <= 100` and `max_ms <= 3000`. If the gate holds, go to Step 6. If it fails, add a per-call memo inside `wins`, keyed on the ten column masks and the bag mask, cleared at the start of each `choose`; rerun Step 4 and this step. Record the printed numbers in the commit body.

- [ ] **Step 6: Commit** — `git add site && git commit -m "feat(site): online move selector matching the native player"`

---

### Task 4: One endless game in a worker

**Files:**
- Create: `site/src/engine/session.ts`, `site/src/engine/protocol.ts`, `site/src/engine/worker.ts`
- Test: `site/tests/session.test.ts`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces, `session.ts`:
  - `shuffledBag(random: () => number): Piece[]` — Fisher–Yates over the seven pieces; `random` returns a float in `[0, 1)`
  - `interface Step { index: number; piece: Piece; move: Move; before: number[]; landed: number[]; fullRows: number; after: number[]; lines: number; remaining: number; restKey: number | null }` — boards as plain arrays of ten masks; `index` counts from 1; `restKey` is the board key when the bag is exhausted, otherwise `null`
  - `class Session { constructor(family: Family, random: () => number); next(): Step }`
  - `cryptoRandom(): number`
- Produces, `protocol.ts`:
  - `type ToWorker = { type: 'load' } | { type: 'next' } | { type: 'raster'; size: number }`
  - `type FromWorker = { type: 'ready'; boards: number } | { type: 'step'; step: Step } | { type: 'raster'; size: number; counts: Uint32Array } | { type: 'failed' }`
  - `handle(msg: ToWorker, deps: { bytes(): Uint8Array; post(m: FromWorker): void }): void` — exported from `worker.ts` so it can be tested without a real worker. The worker's own entry supplies `bytes` by importing `../family/leaf.gaps?inline` (a base64 data URL) and decoding it with `atob`; a `raster` message is ignored until Task 6 implements it

- [ ] **Step 1: Write the failing tests**

```ts
test('100 bags: legal draws, no loss, every bag ends on a listed board', () => {
  const s = new Session(family, mulberry32(1));          // any seeded generator, defined in the test
  const seen = new Set<string>();
  for (let i = 1; i <= 700; i++) {
    const step = s.next();
    expect(step.index).toBe(i);
    if ((i - 1) % 7 === 0) seen.clear();
    expect(seen.has(step.piece)).toBe(false); seen.add(step.piece);
    if (i % 7 === 0) { expect(step.remaining).toBe(0); expect(family.hasKey(step.restKey!)).toBe(true); }
    else expect(step.restKey).toBeNull();
  }
}, 300_000);

test('shuffledBag is a permutation of the seven pieces', () => {
  expect([...shuffledBag(mulberry32(7))].sort()).toEqual([...PIECES].sort());
});

test('a list with a wrong digest fails and never becomes ready', () => {
  const posted: FromWorker[] = [];
  const bad = gaps.slice(); bad[0] ^= 1;
  handle({ type: 'load' }, { bytes: () => bad, post: m => posted.push(m) });
  expect(posted).toEqual([{ type: 'failed' }]);
});

test('a truncated list fails', () => {
  const posted: FromWorker[] = [];
  handle({ type: 'load' }, { bytes: () => gaps.subarray(0, 1000), post: m => posted.push(m) });
  expect(posted).toEqual([{ type: 'failed' }]);
});

test('the real list becomes ready', () => {
  const posted: FromWorker[] = [];
  handle({ type: 'load' }, { bytes: () => gaps, post: m => posted.push(m) });
  expect(posted).toEqual([{ type: 'ready', boards: 1045374 }]);
});

test('next before load is ignored', () => {
  const posted: FromWorker[] = [];
  handle({ type: 'next' }, { bytes: () => gaps, post: m => posted.push(m) });
  expect(posted).toEqual([]);
});
```

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement the three files.** `load` checks length and digest against `FAMILY_PIN` before decoding. Each `next` posts exactly one `step`.
- [ ] **Step 4: Run and confirm pass** — `npm run typecheck && npm test`.
- [ ] **Step 5: Commit** — `git add site && git commit -m "feat(site): endless shuffled game served from a worker"`

---

### Task 5: The board, the bag and the counters

**Files:**
- Create: `site/src/ui/tokens.ts`, `site/src/ui/layout.ts`, `site/src/ui/timeline.ts`, `site/src/ui/runner.ts`, `site/src/ui/status.ts`, `site/src/ui/board-view.ts`, `site/src/styles.css`, `site/src/main.ts`
- Modify: `site/index.html`
- Test: `site/tests/ui.test.ts`

**Interfaces:**
- Consumes: `Step`, `ToWorker`, `FromWorker`.
- Produces:
  - `tokens.ts`: `COLOR = { paper: '#7E8B90', graphite: '#161C1F', graphiteSoft: '#4A5458', chalk: '#F6F4EE' } as const`; `TYPE = { text: 0.62, title: 1.24 } as const` (fractions of a cell); `SPACE = { margin: 2, marginStacked: 1, titleGap: 1, mapGap: 2, blockGap: 1 } as const` (cells); `lineWidth(cell: number): number` — `max(1, round(cell / 14))`; `contrast(a: string, b: string): number` (WCAG ratio); `applyTokens(root: HTMLElement, cell: number): void` — sets `--paper`, `--graphite`, `--graphite-soft`, `--chalk`, `--cell`, `--line`, `--text`, `--title`
  - `layout.ts`: `computeLayout(width: number, height: number): { cell: number; stacked: boolean }` — side by side needs 36 cells across (2 + 10 + 2 + 20 + 2) and 34 down (2 + 2 title + 1 + 20 + 1 + 2 + 1 + 3 + 2), so `cell = floor(min(width / 36, height / 34))`; if that is below 14 the layout stacks with `cell = clamp(floor(min(width / 22, height / 24)), 12, 28)`
  - `timeline.ts`: `BEAT = { hold: 350, drop: 120, flash: 200, rest: 130 } as const`; `stepDuration(step: Step, reduced: boolean): number` — hold + drop + rest, plus flash when `step.lines > 0`; with `reduced`, hold + rest only; `frameAt(step: Step, t: number, reduced: boolean): { settled: number[]; live: { cells: [col: number, row: number][]; offsetRows: number } | null; flashRows: number }` — `settled` is `before` until the piece lands, `landed` during the flash, `after` from then on; `offsetRows` falls from the hold position to 0 during the drop
  - `runner.ts`: `class Runner { constructor(deps: { request(): void; show(step: Step, t: number): void; reduced(): boolean; visible(): boolean }); receive(step: Step): void; tick(now: number): void; readonly shown: number }` — keeps at most one step buffered beyond the one on screen, calls `request()` when that slot is free, starts a new step only on a `tick` while visible, and `shown` is the number of steps started
  - `status.ts`: `BAG_ORDER: readonly Piece[] = ['I','J','L','O','S','T','Z']`; `bagMarks(remaining: number, current: Piece): { piece: Piece; mark: 'played' | 'current' | 'waiting' }[]`; `formatCount(n: number): string` (thousands separated by commas); `bagsOpened(pieces: number): number` — `ceil(pieces / 7)`
  - `board-view.ts`: `class BoardView { constructor(canvas: HTMLCanvasElement); resize(cell: number): void; draw(frame: ReturnType<typeof frameAt>): void }`

- [ ] **Step 1: Write the failing tests**

```ts
test('contrast', () => {
  expect(contrast(COLOR.graphite, COLOR.paper)).toBeGreaterThanOrEqual(4.5); // text
  expect(contrast(COLOR.chalk, COLOR.paper)).toBeGreaterThanOrEqual(3);      // live piece
});

test('design values appear only in tokens.ts', () => {
  const files = ['src/styles.css', 'index.html', ...readdirSync('src/ui').map(f => `src/ui/${f}`), 'src/main.ts']
    .filter(f => f !== 'src/ui/tokens.ts');
  for (const f of files) {
    const text = readFileSync(f, 'utf8');
    expect(text, f).not.toMatch(/#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(/);
    expect(text, f).not.toMatch(/font-size:\s*[\d.]+px/);
    expect(text, f).not.toMatch(/border-radius|box-shadow|gradient\(/);
  }
});

test('line weight', () => {
  expect([12, 14, 26, 28].map(lineWidth)).toEqual([1, 1, 2, 2]);
});

test('layout', () => {
  expect(computeLayout(1440, 900)).toEqual({ cell: 26, stacked: false });
  expect(computeLayout(375, 812)).toEqual({ cell: 17, stacked: true });
  expect(computeLayout(700, 360)).toEqual({ cell: 15, stacked: true });
  expect(computeLayout(280, 500).cell).toBe(12);
});

test('bag marks after L O I with Z current', () => {
  // L, O, I, Z have left the bag: 127 - 32 - 1 - 2 - 8 = 84
  expect(bagMarks(84, 'Z').map(m => m.mark)).toEqual(
    ['played','waiting','played','played','waiting','waiting','current']);
});

test('counts', () => {
  expect(formatCount(48213)).toBe('48,213');
  expect([0, 1, 7, 8].map(bagsOpened)).toEqual([0, 1, 1, 2]);
});

test('timeline', () => {
  const s = stepWithLines(1), q = stepWithLines(0);          // test helpers: real Steps taken from a Session
  expect(stepDuration(q, false)).toBe(600);
  expect(stepDuration(s, false)).toBe(800);
  expect(stepDuration(s, true)).toBe(480);
  expect(frameAt(s, 0, false).live).not.toBeNull();
  expect(frameAt(s, 0, false).settled).toEqual(s.before);
  expect(frameAt(s, 500, false).flashRows).toBe(s.fullRows);
  expect(frameAt(s, 799, false).settled).toEqual(s.after);
  expect(frameAt(s, 100, true).live!.offsetRows).toBe(0);     // reduced motion: no fall
  expect(frameAt(s, 400, true).flashRows).toBe(0);            // and no flash
});

// step(n) is a test helper returning a Step with no cleared lines and index n.
test('runner waits for a slow move and never skips or repeats', () => {
  const shown: number[] = []; let requests = 0;
  const r = new Runner({ request: () => requests++, show: s => { if (shown.at(-1) !== s.index) shown.push(s.index); },
                         reduced: () => false, visible: () => true });
  r.tick(0); expect(requests).toBe(1);
  r.tick(5000); expect(shown).toEqual([]);                    // nothing arrived: board waits
  r.receive(step(1)); r.tick(5001); r.tick(9000);             // step 1 long finished, step 2 not here
  expect(shown).toEqual([1]);
  r.receive(step(2)); r.tick(9001); r.receive(step(3)); r.tick(20000); r.tick(20001);
  expect(shown).toEqual([1, 2, 3]); expect(r.shown).toBe(3);
});

test('runner does not catch up after the tab was hidden', () => {
  let visible = true; const shown: number[] = [];
  const r = new Runner({ request: () => {}, show: s => { if (shown.at(-1) !== s.index) shown.push(s.index); },
                         reduced: () => false, visible: () => visible });
  r.receive(step(1)); r.tick(0);
  visible = false; r.receive(step(2)); r.tick(3_600_000);     // an hour hidden
  expect(shown).toEqual([1]);
  visible = true; r.tick(3_600_001);
  expect(shown).toEqual([1, 2]);                              // one piece, not a burst
});
```

- [ ] **Step 2: Run and confirm failure.**

- [ ] **Step 3: Implement the pure modules, then the views and the page**

Invoke the `frontend-design` skill first. Page structure: `<h1>Tetris Atlas</h1>` at the top left on the board's left wall, a board figure holding the canvas, the bag row and a three-row counter list, and an empty map figure for Task 6. In `styles.css`, using only the custom properties that `applyTokens` sets: `line-height: var(--cell)` and `font-size: var(--text)` on the status blocks; the title at `font-size: var(--title)` on a two-cell line; the status block's width is `calc(10 * var(--cell))`; text left-aligned, counter digits right-aligned with `font-variant-numeric: tabular-nums lining-nums`; piece letters italic; played letters `text-decoration: line-through` at reduced opacity; the current letter in chalk; `:focus-visible` outlines in graphite at twice `--line`; gaps and margins as whole multiples of `--cell` per `SPACE`. The board canvas draws two walls and a floor as one-pixel graphite lines, settled cells as edge-to-edge graphite squares with no gaps, the live piece in chalk, and clearing rows in chalk for the flash beat. All colours, the line weight and the type sizes come from `tokens.ts`. Scale the canvas by `devicePixelRatio`.

`main.ts` creates the worker from `./engine/worker.ts?worker&inline` (so it is embedded in the page, not a separate file), sends `{ type: 'load' }`, feeds steps to a `Runner` driven by `requestAnimationFrame`, uses `document.visibilityState` for `visible` and `matchMedia('(prefers-reduced-motion: reduce)')` for `reduced`. On `failed`, replace the counter list with `The board list didn't load. Reload the page to try again.`

- [ ] **Step 4: Run and confirm pass** — `npm run typecheck && npm test && npm run build`, then `ls dist` must print only `index.html`.

- [ ] **Step 5: Look at it**

Open `dist/index.html` by its file path (a `file://` address, no server) at 1440×900 and 375×812, and take a screenshot of each. Critique them against the spec's design system, item by item: the status block is exactly as wide as the board; every text line sits on a cell row; every gap is a whole number of cells; one line weight throughout; chalk appears only on the live piece and clearing rows; no element the spec does not name. Then ask what could be removed, and remove it. Fix what differs and rerun Step 4.

- [ ] **Step 6: Commit** — `git add site && git commit -m "feat(site): live board with bag and counters"`

---

### Task 6: The map

**Files:**
- Create: `site/src/engine/address.ts`, `site/src/ui/trail.ts`, `site/src/ui/map-view.ts`
- Modify: `site/src/engine/worker.ts` (real raster), `site/src/main.ts`, `site/src/styles.css`, `site/index.html`
- Test: `site/tests/map.test.ts`

**Interfaces:**
- Consumes: `Family`, `mirrorKey`, `Step.restKey`, the `raster` messages.
- Produces, `address.ts`:
  - `MAP_SIDE = 16807`
  - `mapAddress(key: number): { x: number; y: number }` — with column heights `a..j` left to right, `x` is the base-7 number `a b c d e` (a most significant) and `y` is `j i h g f` (j most significant)
  - `densityRaster(family: Family, size: number): Uint32Array` — `size * size` counts, index `row * size + col`, `col = floor(x * size / MAP_SIDE)`, `row = floor(y * size / MAP_SIDE)`
- Produces, `trail.ts`:
  - `class Trail { constructor(limit?: number /* 35 */); push(key: number): void; segments(): { from: number; to: number; age: number }[]; readonly last: number; readonly visited: number }` — starts at key 0 (the empty board); `age` is 0 for the newest segment; `visited` counts distinct keys including the start
- Produces, `map-view.ts`: `class MapView { constructor(canvas: HTMLCanvasElement); resize(side: number): void; setDensity(counts: Uint32Array, size: number): void; draw(trail: Trail): void }`

- [ ] **Step 1: Write the failing tests**

```ts
test('addressing', () => {
  expect(mapAddress(0)).toEqual({ x: 0, y: 0 });
  expect(mapAddress(7 ** 9 + 2)).toEqual({ x: 7 ** 4, y: 2 * 7 ** 4 });      // a = 1, j = 2
  expect(mapAddress(7 ** 5)).toEqual({ x: 1, y: 0 });                        // e = 1
  expect(mapAddress(7 ** 4)).toEqual({ x: 0, y: 1 });                        // f = 1
});

test('mirroring a board swaps its coordinates', () => {
  family.forEachKey(k => {
    const p = mapAddress(k), q = mapAddress(mirrorKey(k));
    if (p.x !== q.y || p.y !== q.x) throw new Error(String(k));
  });
});

test('the raster holds every board once and is symmetric', () => {
  const r = densityRaster(family, 343);
  expect(r.reduce((a, b) => a + b, 0)).toBe(1045374);
  for (let i = 0; i < 343; i++) for (let j = 0; j < i; j++) expect(r[i * 343 + j]).toBe(r[j * 343 + i]);
});

test('trail keeps the last 35 jumps and counts distinct rests', () => {
  const t = new Trail();
  expect(t.visited).toBe(1); expect(t.last).toBe(0); expect(t.segments()).toEqual([]);
  for (let i = 1; i <= 40; i++) t.push(i % 2 ? 100 : 200);
  expect(t.segments().length).toBe(35);
  expect(t.segments().at(-1)!.age).toBe(0);
  expect(t.visited).toBe(3);
  expect(t.last).toBe(200);
});
```

- [ ] **Step 2: Run and confirm failure.**

- [ ] **Step 3: Implement**

The worker answers `raster` with `densityRaster` and transfers the buffer. `main.ts` asks for a raster as large as the map's pixel side (cap 1024), pushes `restKey` to the trail when a step with a non-null `restKey` finishes showing, and redraws. The map view puts y upward so the empty board is bottom-left; draws occupied raster cells in graphite with opacity rising with count; draws trail segments as straight lines at the token line weight, graphite for the newest shading to graphite soft for the oldest; marks visited rests as slightly stronger points; draws the empty board as a ring and the last rest as a chalk disc. Under the map, in a block of width `calc(20 * var(--cell))` on the same rows as the block under the board: a legend line (`empty board` left, `last rest` right) and two rows, `resting boards` with `1,045,374` and `visited this game` with `trail.visited`. When stacked, the map block follows the board block.

- [ ] **Step 4: Run and confirm pass** — `npm run typecheck && npm test && npm run build`.

- [ ] **Step 5: Look at it**

Screenshot at 1440×900 and 375×812 after at least three bags. Critique against the spec's design system: the map is as tall as the board and shares its top and floor lines; its frame and trail use the same line weight as the walls; the block under it sits on the same rows as the block under the board; the picture is symmetric about the diagonal; the marker moves only when a bag ends; chalk appears only on the live piece, clearing rows and the marker. This is the first time the real map is seen: if it reads as noise at this size, stop and report with the screenshot before adjusting the design.

- [ ] **Step 6: Commit** — `git add site && git commit -m "feat(site): map of resting boards with the game's trail"`

---

### Task 7: README and final pass

**Files:**
- Create: `site/README.md`

- [ ] **Step 1: Write `site/README.md`**: what the page shows, an ASCII diagram of the layout and of the worker/page split, how to run the three checks and the full recorded-game check (`GOLDEN=full npm test`), where the two committed data files came from with the list's SHA-256, and what the page does not claim.
- [ ] **Step 2: Run everything** — `npm run typecheck && npm test && GOLDEN=full npm test && npm run build`. Expected: all pass; report the full-game run time.
- [ ] **Step 3: Confirm it is one static file** — `ls dist` prints only `index.html`; `grep -oE 'https?://[^"'"'"') ]+' dist/index.html | sort -u` prints nothing but `www.w3.org` namespace strings; report the file's size.
- [ ] **Step 4: Leave it running from disk** — open `dist/index.html` by its file path and keep it open for 15 minutes; confirm the piece counter is still advancing, the console is empty and the network panel shows no requests after the page itself.
- [ ] **Step 5: Commit** — `git add site && git commit -m "docs(site): describe the page, its data and its checks"`
