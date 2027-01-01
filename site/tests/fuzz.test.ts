import { expect, test } from 'bun:test';
import * as fc from 'fast-check';
import { Archive, vertex } from '../src/engine/archive';
import { KEY_BYTES } from '../src/engine/archive-format';
import { indexManifest } from '../src/engine/archive-index';
import { cellCount, COLUMNS, draw, nodeValid, play, ROWS, type Board } from '../src/engine/board';
import { actions, FULL_BAG, PIECES, ROTATIONS, shape, type Move, type Piece } from '../src/engine/pieces';
import { placement } from '../src/engine/routes';
import { matchesBoard, occupied, settle } from '../src/engine/stack';
import { stateFromId, stateId } from '../src/engine/state-id';
import { Navigation } from '../src/ui/navigation';
import { first, singlePosition } from './graph-fixture';

const seed = Number(Bun.env.FUZZ_SEED ?? 0x41544c41);
const numRuns = Number(Bun.env.FUZZ_RUNS ?? 512);
const path = Bun.env.FUZZ_PATH;
if (!Number.isSafeInteger(numRuns) || numRuns < 1) throw new Error('Expected positive FUZZ_RUNS');
if (!Number.isInteger(seed) || seed < -(2 ** 31) || seed >= 2 ** 31)
  throw new Error('Expected signed 32-bit FUZZ_SEED');
if (path && !/^\d+(:\d+)*$/.test(path)) throw new Error('Expected a fast-check FUZZ_PATH');
const cases = { seed, numRuns, path, endOnFailure: !!path };

// Start with no complete rows. Bias towards single gaps so clears are common.
const fullRow = (1 << COLUMNS) - 1;
const row = fc.oneof(fc.nat(fullRow - 1), fc.nat(COLUMNS - 1).map((x) => fullRow ^ (1 << x)));
const stack = fc.array(row, { maxLength: ROWS, size: 'max' }).map((rows) => {
  const board = new Uint32Array(COLUMNS);
  for (const [y, mask] of rows.entries())
    for (let x = 0; x < COLUMNS; x++) if (mask & (1 << x)) board[x]! |= 1 << y;
  return board;
});
const moves = fc.record({
  rotation: fc.constantFrom(...ROTATIONS),
  column: fc.integer({ min: -1, max: COLUMNS }),
});

// IDs also encode boards *before* a clear. Exercise solid runs and arbitrary holes.
const column = fc.oneof(fc.nat(ROWS).map((height) => (1 << height) - 1), fc.nat((1 << ROWS) - 1));
const occupancy = fc
  .array(column, { minLength: COLUMNS, maxLength: COLUMNS })
  .map((columns) => Uint32Array.from(columns));

// Read only the shape from the engine. Slide individual cells until blocked,
// then compact complete rows from the bottom up, without the bitboard helpers.
function simulate(board: Board, piece: Piece, move: Move) {
  const cells: [number, number][] = [];
  shape(piece, move.rotation).forEach((mask, i) => {
    for (let y = 0; y < 4; y++) if (mask & (1 << (28 + y))) cells.push([move.column + i, y]);
  });
  if (cells.some(([x]) => x < 0 || x >= COLUMNS)) return { kind: 'invalid' } as const;
  let bottom = ROWS;
  while (cells.every(([x, y]) => bottom + y > 0 && !(board[x]! & (1 << (bottom + y - 1)))))
    bottom--;
  const landed = board.slice();
  for (const [x, y] of cells) landed[x]! |= 1 << (bottom + y);
  const next = new Uint32Array(COLUMNS);
  let fullRows = 0,
    lines = 0;
  for (let row = 0; row < ROWS + 4; row++) {
    if (landed.every((column) => column & (1 << row))) {
      fullRows |= 1 << row;
      lines++;
    } else {
      landed.forEach((column, x) => {
        if (column & (1 << row)) next[x]! |= 1 << (row - lines);
      });
    }
  }
  if (next.some((column) => column >= 2 ** ROWS)) return { kind: 'topout' } as const;
  return { kind: 'played', landed, fullRows, lines, board: next } as const;
}

test('hard drops agree with a cell simulation', async () => {
  await fc.assert(
    fc.property(stack, fc.constantFrom(...PIECES), moves, (board, piece, move) => {
      const before = board.slice();
      const ref = simulate(before, piece, move);
      const state = { board, remaining: FULL_BAG };
      const turn = draw(state, piece)!;
      const out = play(turn, move);
      expect(board).toEqual(before);
      expect(out.kind).toBe(ref.kind);
      if (out.kind !== 'played' || ref.kind !== 'played') return;
      expect(out.fullRows).toBe(ref.fullRows);
      expect(out.lines).toBe(ref.lines);
      expect(out.landed).toEqual(ref.landed);
      expect(out.state.board).toEqual(ref.board);
      const edge = placement(stateId(state), turn, move);
      const blocks = settle([{ piece: null, cells: occupied(before) }], edge);
      expect(matchesBoard(blocks, ref.board)).toBe(true);
      expect(out.state.remaining).toBe(turn.remaining);
      expect(nodeValid(out.state)).toBe(true);
      expect(cellCount(out.state.board)).toBe(cellCount(before) + 4 - COLUMNS * ref.lines);
    }),
    cases,
  );
});

test('State IDs preserve occupancy and bag bits and reject invalid symbols', async () => {
  await fc.assert(
    fc.property(occupancy, fc.nat(FULL_BAG), fc.nat(), (board, remaining, offset) => {
      const id = stateId({ board, remaining });
      expect(stateFromId(id)).toEqual({ board, remaining: remaining || FULL_BAG });
      const k = offset % id.length;
      expect(stateFromId(id.slice(0, k) + '!' + id.slice(k + 1))).toBeUndefined();
      // Deleting a character can produce another valid ID.
      const decoded = stateFromId(id.slice(0, k) + id.slice(k + 1));
      if (decoded) expect(stateFromId(stateId(decoded))).toEqual(decoded);
    }),
    cases,
  );
});

test('pasted State IDs either fail cleanly or normalize to a stable position', async () => {
  const input = fc.oneof(
    fc.string({ unit: 'binary', maxLength: 80 }),
    fc.stringMatching(/^[A-Za-z0-9]{1,80}$/),
  );
  await fc.assert(
    fc.property(input, (text) => {
      const state = stateFromId(text);
      if (state) expect(stateFromId(stateId(state))).toEqual(state);
    }),
    cases,
  );
});

test('a graph record rejects missing, extra and out-of-catalog replies', async () => {
  const index = fc.integer({ min: KEY_BYTES, max: first.length - 1 });
  const catalogSize = PIECES.reduce((sum, piece) => sum + actions(piece).length, 0);
  const unknown = fc.integer({ min: catalogSize, max: 0xff });
  const extra = fc.uint8Array({ minLength: 1, maxLength: 32 });
  await fc.assert(
    fc.property(index, unknown, extra, (at, reply, bytes) => {
      const record = first.slice();
      record[at] = reply;
      expect(() => vertex(record)).toThrow('Incorrect move');
      expect(() => vertex(first.subarray(0, at))).toThrow('Incorrect move');
      expect(() => vertex(Uint8Array.of(...first, ...bytes))).toThrow('Incorrect record length');
    }),
    cases,
  );
});

test('run lengths advance layer rows and global pages independently', () => {
  const count = fc.oneof(
    fc.constantFrom(1, 1023, 1024, 1025, 40960, 40961),
    fc.integer({ min: 1, max: 100000 }),
  );
  fc.assert(
    fc.property(count, count, fc.boolean(), (a, b, corruptRow) => {
      const { manifest } = singlePosition();
      const pagesA = 1 + Math.floor((a - 1) / 1024);
      const pagesB = 1 + Math.floor((b - 1) / 1024);
      const last = 1 + pagesA + pagesB;
      manifest.runs.push([316, 1, 0, a, 1], [348, 1, a, b, 1 + pagesA], [538, 2, 0, 1, last]);
      manifest.hashes.push(...Array<string>(3).fill(manifest.hashes[0]!));
      manifest.nodes += a + b + 1;
      manifest.edges += (a + b) * 6 + 5;
      const { runs } = indexManifest(manifest);
      expect(runs[2]!.pageCount).toBe(pagesB);
      expect(runs[3]!.firstPage).toBe(last);
      if (corruptRow) manifest.runs[2]![2]--;
      else manifest.runs[3]![4]++;
      expect(() => indexManifest(manifest)).toThrow(/Atlas range/);
    }),
    cases,
  );
});

test('only confirmed visits enter history under mixed navigation and cancellations', async () => {
  const action = fc.constantFrom('visit', 'back', 'miss', 'cancel', 'close', 'switch');
  const { manifest, pages } = singlePosition();
  const archive = new Archive(manifest, async (name) => (name === 'pages' ? pages : first));
  const current = vertex(first);
  const target = { group: 126, index: 0 };
  await fc.assert(
    fc.asyncProperty(fc.array(action, { minLength: 1, maxLength: 32 }), async (steps) => {
      const nav = Navigation.new({ index: { status: 'ready', archive } });
      nav.install({ source: 'live', current, stack: [], canUndo: false }, 0);
      const history = [nav.displayed!];
      try {
        for (const step of steps) {
          if (step === 'visit') {
            await nav.inspect(target);
            expect(nav.displayed?.source).toBe('index');
            expect(nav.displayed).not.toBe(history.at(-1));
            history.push(nav.displayed!);
          } else if (step === 'back') {
            nav.back();
            if (history.length > 1) history.pop();
          } else if (step === 'miss') {
            await nav.inspect({ ...target, index: 1 });
            expect(nav.failure?.lookup.kind).toBe('inspect');
          } else if (step === 'cancel') {
            const pending = nav.inspect(target);
            expect(nav.pending).toBe('inspect');
            expect(nav.awaitingPosition).toBe(true);
            expect(nav.canBack).toBe(true);
            expect(nav.browsing).toBe(true);
            nav.back();
            await pending;
          } else if (step === 'switch') {
            if (nav.interactive) nav.showNetwork();
            else nav.showInteractive();
          } else {
            nav.close();
            nav.showInteractive();
            history.length = 1;
          }
          await nav.set();
          expect(nav.displayed).toBe(history.at(-1));
          expect(nav.canBack).toBe(history.length > 1);
          expect(nav.browsing).toBe(history.length > 1);
          expect(nav.awaitingPosition).toBe(false);
          expect(nav.pending).toBeUndefined();
        }
      } finally {
        nav.set(null);
      }
    }),
    cases,
  );
});
