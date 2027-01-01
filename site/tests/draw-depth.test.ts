import { expect, test } from 'bun:test';
import { initState } from '../src/engine/board';
import { projectPartition } from '../src/engine/network';
import { Family } from '../src/engine/family';
import { available, BAG_ORDER } from '../src/engine/pieces';
import { choices, continuations } from '../src/engine/player';
import type { DrawDepth } from '../src/engine/routes';
import { Session } from '../src/engine/session';
import { matchesBoard, settle } from '../src/engine/stack';
import { adjacentBranch, drawLayout } from '../src/ui/draw-layout';
import { projectRoute } from '../src/ui/network-layout';
import { loadGame, readGaps, testHost } from './fixture';

const family = Family.decode(readGaps());
const root = choices(initState(), family);
const replies = continuations(root, 3, family);

test('expansion is bounded by draw depth and leaves the root intact', () => {
  expect(continuations(root, 1, family).size).toBe(0);
  expect(continuations(root, 2, family).size).toBe(7);
  expect(replies.size).toBe(7 + 42);
  for (const invalid of [-1, 0, 2.5, 4, Infinity, NaN]) {
    expect(() => continuations(root, invalid as DrawDepth, family)).toThrow(RangeError);
  }
  expect(root.state).toEqual(initState());
  expect(root.edges.map((e) => e.piece)).toEqual([...BAG_ORDER]);
});

test('every landing is present in draw order even when two paths have one destination', () => {
  const { branches } = drawLayout(root, replies, 3, 840, 540);
  const paths = new Map(branches.map((branch) => [branch.code, branch]));
  expect(paths.size).toBe(7 + 42 + 210);
  expect(paths.get('IOS')!.edge.to).toBe('KPKFR');
  expect(paths.get('ISO')!.edge.to).toBe('KPKFR');
  expect(paths.get('ISO')!.edge.before).not.toEqual(paths.get('IOS')!.edge.before);
  for (const { path, code, edge } of branches) {
    expect(path.map((step) => step.piece).join('')).toBe(code);
    const from = paths.get(code.slice(0, -1));
    expect(edge.from).toBe(from?.edge.to ?? root.id);
    expect(edge.before).toEqual(from?.edge.after.board ?? root.state.board);
    expect(
      matchesBoard(path.reduce(settle, [] as ReturnType<typeof settle>), edge.after.board),
    ).toBe(true);
    if (path.length < 3) {
      expect(replies.get(edge.to)!.map((e) => e.piece)).toEqual(available(edge.after.remaining));
    }
  }
});

function* firstBagPreviews() {
  const game = new Session(family);
  for (const { piece } of loadGame().slice(0, 7)) {
    const node = game.choices();
    yield { node, next: continuations(node, 3, family) };
    game.advance(piece);
  }
}

test('the inset follows every exact branch, including converging paths and the refill', () => {
  for (const { node, next } of firstBagPreviews()) {
    const { branches } = drawLayout(node, next, 3, 840, 540);
    for (const { path } of branches) {
      const links = projectRoute(projectPartition(node.state), path);
      expect(links.map(({ piece }) => piece)).toEqual(path.map(({ piece }) => piece));
      expect(links.map(({ to }) => to)).toEqual(path.map(({ after }) => projectPartition(after)));
    }
  }
});

test('arrows reach every drawn path and never skip a forced draw or a bag refill', () => {
  for (const { node, next } of firstBagPreviews()) {
    for (const depth of [1, 2, 3] as const) {
      const { branches } = drawLayout(node, next, depth, 840, 540);
      const byCode = new Map(branches.map((branch) => [branch.code, branch]));
      for (const branch of branches) {
        const { code, edge } = branch;
        const parent = byCode.get(code.slice(0, -1));
        const pieces = available((parent?.edge.after ?? node.state).remaining);
        const i = pieces.indexOf(edge.piece);
        const sibling = (step: number) =>
          byCode.get(code.slice(0, -1) + pieces[(i + step + pieces.length) % pieces.length]);
        const child = byCode.get(code + available(edge.after.remaining)[0]);
        expect(adjacentBranch(branches, branch, 'ArrowUp')).toBe(parent ?? branch);
        expect(adjacentBranch(branches, branch, 'ArrowDown')).toBe(child ?? branch);
        expect(adjacentBranch(branches, branch, 'ArrowLeft')).toBe(sibling(-1));
        expect(adjacentBranch(branches, branch, 'ArrowRight')).toBe(sibling(1));
        expect(adjacentBranch(branches, branch, 'Tab')).toBeUndefined();
      }
    }
  }
});

test('each ring fits the viewport for every starting bag size including refills', () => {
  for (const { node, next } of firstBagPreviews()) {
    let count = 1;
    let remaining = node.edges.length;
    const widths = [1, 2, 3].map(() => {
      count *= remaining;
      remaining = remaining === 1 ? 7 : remaining - 1;
      return count;
    });
    for (const [w, h] of [
      [286, 102],
      [372, 325],
      [916, 555],
    ] as const) {
      const { branches } = drawLayout(node, next, 3, w, h);
      expect(widths.map((_, i) => branches.filter((b) => b.path.length === i + 1).length)).toEqual(
        widths,
      );
      for (const { x, y, parent, size } of branches) {
        expect(Math.abs(x) + size * 0.61).toBeLessThanOrEqual(w / 2);
        expect(Math.abs(y) + size * 0.6).toBeLessThanOrEqual(h / 2);
        expect(Math.hypot(x - parent.x, y - parent.y)).toBeGreaterThan((size + parent.size) * 0.6);
      }
    }
  }
});

test('the worker sends only the requested rings and a failed preview never consumes a draw', () => {
  const { send, posted } = testHost();
  send({ type: 'load' });
  send({ type: 'start', token: 1, depth: 3 });
  send({ type: 'draw', token: 2, pieces: ['I'], depth: 2 });
  send({ type: 'draw', token: 3, pieces: ['O'], depth: 4 as DrawDepth });
  send({ type: 'back', token: 4, depth: 1 });
  const game = new Session(family);
  expect(posted).toHaveLength(5);
  for (const [index, scene] of posted.slice(1).entries()) {
    if (scene.type !== 'scene') throw new Error('missing scene');
    if (index === 1) game.advance('I');
    if (index === 2) game.advance('O');
    if (index === 3) game.back();
    expect(scene.current).toEqual(game.choices());
    expect(scene.snapshot).toEqual(game.snapshot);
    if (index < 2) {
      const depth = index === 0 ? 3 : 2;
      expect(scene.expansion).toEqual({
        depth,
        replies: continuations(scene.current, depth, family),
      });
    } else if (index === 2) expect(scene.expansion?.replies).toBeUndefined();
    else expect(scene.expansion).toBeUndefined();
  }
});

test('an expansion error is isolated and a multi-draw commit can be undone one draw at a time', () => {
  const { send, posted } = testHost();
  send({ type: 'load' });
  send({ type: 'start', token: 1 });
  send({ type: 'expand', root, depth: 4 as DrawDepth, request: 1 });
  send({ type: 'expand', root, depth: 2, request: 2 });
  expect(posted[2]).toEqual({ type: 'branches', request: 1 });
  expect(posted[3]).toMatchObject({ type: 'branches', request: 2 });
  if (posted[3]?.type !== 'branches') throw new Error('missing expansion');
  expect(posted[3].replies?.size).toBe(7);
  send({ type: 'draw', token: 2, pieces: ['I', 'O', 'S'] });
  const ids = ['KPKFR', replies.get('297X')!.find((e) => e.piece === 'O')!.to, '297X', root.id];
  for (const [index, id] of ids.entries()) {
    if (index) send({ type: 'back', token: index + 2 });
    const scene = posted.at(-1);
    if (scene?.type !== 'scene') throw new Error('missing scene');
    expect(scene.token).toBe(index + 2);
    expect(scene.current.id).toBe(id);
    expect(scene.snapshot.canUndo).toBe(index !== 3);
    expect(matchesBoard(scene.snapshot.stack, scene.current.state.board)).toBe(true);
  }
});
