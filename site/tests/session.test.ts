import { expect, test } from 'vitest';
import { Family } from '../src/engine/family';
import { createHost } from '../src/engine/host';
import { PIECES } from '../src/engine/pieces';
import type { FromWorker } from '../src/engine/protocol';
import { Session, shuffledBag } from '../src/engine/session';
import { readGaps } from './fixture';

const gaps = readGaps();
const family = Family.decode(gaps);
const BAGS = process.env.GOLDEN === 'full' ? 100 : 30;

function mulberry32(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

test(`${BAGS} bags: legal draws, no loss, every bag ends on a listed board`, () => {
  const s = new Session(family, mulberry32(1));
  const seen = new Set<string>();
  for (let i = 1; i <= 7 * BAGS; i++) {
    const step = s.next();
    expect(step.index).toBe(i);
    if ((i - 1) % 7 === 0) seen.clear();
    expect(seen.has(step.piece)).toBe(false);
    seen.add(step.piece);
    if (i % 7 === 0) {
      expect(step.remaining).toBe(0);
      expect(step.restKey).not.toBeNull();
      expect(family.hasKey(step.restKey!)).toBe(true);
    } else {
      expect(step.restKey).toBeNull();
    }
  }
}, 300_000);

test('a step carries the board before, on landing and after clearing', () => {
  const step = new Session(family, mulberry32(3)).next();
  expect(step.before).toEqual(new Array(10).fill(0));
  expect(step.landed.reduce((n, c) => n + c.toString(2).replaceAll('0', '').length, 0)).toBe(4);
  expect(step.after).toEqual(step.landed);
  expect(step.fullRows).toBe(0);
});

test('shuffledBag is a permutation of the seven pieces', () => {
  expect([...shuffledBag(mulberry32(7))].sort()).toEqual([...PIECES].sort());
});

test('shuffledBag varies with the generator', () => {
  const orders = new Set(Array.from({ length: 20 }, (_, i) => shuffledBag(mulberry32(i)).join('')));
  expect(orders.size).toBeGreaterThan(10);
});

function host(bytes: Uint8Array): { send: ReturnType<typeof createHost>; posted: FromWorker[] } {
  const posted: FromWorker[] = [];
  return { send: createHost({ bytes: () => bytes, post: (m) => posted.push(m) }), posted };
}

test('a list with a wrong digest fails and never becomes ready', () => {
  const bad = gaps.slice();
  bad[0] = bad[0]! ^ 1;
  const { send, posted } = host(bad);
  send({ type: 'load' });
  send({ type: 'next' });
  expect(posted).toEqual([{ type: 'failed' }]);
});

test('a truncated list fails', () => {
  const { send, posted } = host(gaps.subarray(0, 1000));
  send({ type: 'load' });
  expect(posted).toEqual([{ type: 'failed' }]);
});

test('the real list becomes ready, then each next yields exactly one step', () => {
  const { send, posted } = host(gaps);
  send({ type: 'load' });
  expect(posted).toEqual([{ type: 'ready', boards: 1045374 }]);
  send({ type: 'next' });
  send({ type: 'next' });
  expect(posted.slice(1).map((m) => (m.type === 'step' ? m.step.index : m.type))).toEqual([1, 2]);
});

test('next before load is ignored', () => {
  const { send, posted } = host(gaps);
  send({ type: 'next' });
  expect(posted).toEqual([]);
});
