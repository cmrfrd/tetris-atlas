import { expect, test } from 'vitest';
import { MAP_SIDE, densityRaster, mapAddress } from '../src/engine/address';
import { Family, mirrorKey } from '../src/engine/family';
import { createHost } from '../src/engine/host';
import type { FromWorker } from '../src/engine/protocol';
import { Trail } from '../src/ui/trail';
import { readGaps } from './fixture';

const gaps = readGaps();
const family = Family.decode(gaps);

test('addressing', () => {
  expect(MAP_SIDE).toBe(16807);
  expect(mapAddress(0)).toEqual({ x: 0, y: 0 });
  expect(mapAddress(7 ** 9 + 2)).toEqual({ x: 7 ** 4, y: 2 * 7 ** 4 }); // a = 1, j = 2
  expect(mapAddress(7 ** 5)).toEqual({ x: 1, y: 0 }); // e = 1
  expect(mapAddress(7 ** 4)).toEqual({ x: 0, y: 1 }); // f = 1
});

test('mirroring a board swaps its coordinates', () => {
  family.forEachKey((k) => {
    const p = mapAddress(k);
    const q = mapAddress(mirrorKey(k));
    if (p.x !== q.y || p.y !== q.x) throw new Error(String(k));
  });
});

test('the raster holds every board once and is symmetric', () => {
  const r = densityRaster(family, 343);
  expect(r.reduce((a, b) => a + b, 0)).toBe(1045374);
  for (let i = 0; i < 343; i++) {
    for (let j = 0; j < i; j++) expect(r[i * 343 + j]).toBe(r[j * 343 + i]);
  }
});

test('the worker answers a raster request once loaded', () => {
  const posted: FromWorker[] = [];
  const send = createHost({ bytes: () => gaps, post: (m) => posted.push(m) });
  send({ type: 'raster', size: 64 });
  expect(posted).toEqual([]); // ignored before load
  send({ type: 'load' });
  send({ type: 'raster', size: 64 });
  const raster = posted.at(-1)!;
  if (raster.type !== 'raster') throw new Error('no raster');
  expect(raster.size).toBe(64);
  expect(raster.counts.length).toBe(64 * 64);
  expect(raster.counts.reduce((a, b) => a + b, 0)).toBe(1045374);
});

test('trail keeps the last 35 jumps and counts distinct rests', () => {
  const t = new Trail();
  expect(t.visited).toBe(1);
  expect(t.last).toBe(0);
  expect(t.segments()).toEqual([]);
  for (let i = 1; i <= 40; i++) t.push(i % 2 ? 100 : 200);
  expect(t.segments().length).toBe(35);
  expect(t.segments().at(-1)!.age).toBe(0);
  expect(t.segments()[0]!.age).toBe(34);
  expect(t.segments().at(-1)).toMatchObject({ from: 100, to: 200 });
  expect(t.visited).toBe(3);
  expect(t.last).toBe(200);
});

test('a rest on the same board twice in a row draws no jump', () => {
  const t = new Trail();
  t.push(100);
  t.push(100);
  expect(t.segments().length).toBe(1);
  expect(t.visited).toBe(2);
});
