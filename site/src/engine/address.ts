// Where a resting board sits on the map.
//
// A key is ten base-7 digits a..j, the column heights left to right. The
// left half read from the left wall inward gives x; the right half read from
// the right wall inward gives y:
//
//     x = a b c d e        y = j i h g f
//
// Mirroring a board reverses its digits, which swaps x and y, so the map is
// symmetric about its diagonal. The empty board is the origin.
import type { Family } from './family';

/** 7^5: addresses along each side of the map. */
export const MAP_SIDE = 16807;

export function mapAddress(key: number): { x: number; y: number } {
  const x = Math.floor(key / MAP_SIDE);
  let low = key % MAP_SIDE;
  let y = 0;
  for (let i = 0; i < 5; i++) {
    y = y * 7 + (low % 7);
    low = Math.floor(low / 7);
  }
  return { x, y };
}

/**
 * How many resting boards fall in each cell of a size-by-size grid laid over
 * the map. Index `row * size + col`, with row 0 at y = 0.
 */
export function densityRaster(family: Family, size: number): Uint32Array {
  const counts = new Uint32Array(size * size);
  family.forEachKey((key) => {
    const { x, y } = mapAddress(key);
    const col = Math.floor((x * size) / MAP_SIDE);
    const row = Math.floor((y * size) / MAP_SIDE);
    counts[row * size + col] = counts[row * size + col]! + 1;
  });
  return counts;
}
