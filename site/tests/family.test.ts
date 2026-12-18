import { expect, test } from 'vitest';
import { FAMILY_PIN, Family, boardKey, mirrorKey, sha256Hex } from '../src/engine/family';
import { loadGame, readGaps } from './fixture';

const gaps = readGaps();

test('sha256 known answers', () => {
  expect(sha256Hex(new Uint8Array(0))).toBe(
    'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
  );
  expect(sha256Hex(new TextEncoder().encode('abc'))).toBe(
    'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
  );
});

test('the list matches its pin', () => {
  expect(gaps.length).toBe(FAMILY_PIN.bytes);
  expect(sha256Hex(gaps)).toBe(FAMILY_PIN.sha256);
});

test('decoding gives 1,045,374 boards including empty', () => {
  const family = Family.decode(gaps);
  expect(family.boards).toBe(1045374);
  expect(family.hasKey(0)).toBe(true);
  let n = 0;
  family.forEachKey(() => n++);
  expect(n).toBe(1045374);
});

test('the list is closed under mirroring', () => {
  const family = Family.decode(gaps);
  family.forEachKey((k) => {
    if (!family.hasKey(mirrorKey(k))) throw new Error(String(k));
  });
});

test('every bag of the recorded game ends on a listed board', () => {
  const family = Family.decode(gaps);
  const ends = loadGame().filter((r) => r.remaining === 0);
  expect(ends.length).toBe(512);
  for (const r of ends) expect(family.has(Uint32Array.from(r.columns))).toBe(true);
});

test('keys', () => {
  expect(boardKey(new Uint32Array(10))).toBe(0);
  expect(boardKey(Uint32Array.from([1, 0, 0, 0, 0, 0, 0, 0, 0, 3]))).toBe(7 ** 9 + 2);
  expect(boardKey(Uint32Array.from([5, 0, 0, 0, 0, 0, 0, 0, 0, 0]))).toBeNull(); // a hole
  expect(boardKey(Uint32Array.from([127, 0, 0, 0, 0, 0, 0, 0, 0, 0]))).toBeNull(); // height 7
  expect(mirrorKey(7 ** 9 + 2)).toBe(2 * 7 ** 9 + 1);
});

test('a truncated list is rejected', () => {
  expect(() => Family.decode(gaps.subarray(0, 1000))).toThrow();
});
