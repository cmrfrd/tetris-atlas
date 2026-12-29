// The resting boards: every board the game may stand on when a bag ends.
// They are hole-free with column heights 0..6, so a board is a ten-digit
// base-7 number, its key, with the leftmost column most significant.
import type { Board } from './board';
import { COLUMNS } from './geometry';

/** Identifies the exact list this page plays in. Closure was checked elsewhere. */
export const FAMILY_PIN = {
  bytes: 568391,
  sha256: 'ecfbe731f7daa8e7cb470a328fbbe70e56521b2cdeb820a8ea327ba3d28285b3',
  /** One board per mirror pair is stored. */
  stored: 522780,
  /** Boards counting mirror images. */
  boards: 1045374,
} as const;

const MAX_REFILL_HEIGHT = 6;
const HEIGHT_RADIX = MAX_REFILL_HEIGHT + 1;
const KEY_SPACE = HEIGHT_RADIX ** COLUMNS;

/** Null unless every column is solid from the floor and at most six high. */
export function boardKey(board: Board): number | null {
  let key = 0;
  for (let i = 0; i < COLUMNS; i++) {
    const bits = board[i]!;
    if (bits >>> MAX_REFILL_HEIGHT !== 0 || (bits & (bits + 1)) !== 0) return null;
    key = key * HEIGHT_RADIX + (32 - Math.clz32(bits));
  }
  return key;
}

/** The key of the left-right mirror image: the same ten digits reversed. */
export function mirrorKey(key: number): number {
  let mirrored = 0;
  for (let i = 0; i < COLUMNS; i++) {
    mirrored = mirrored * HEIGHT_RADIX + (key % HEIGHT_RADIX);
    key = Math.floor(key / HEIGHT_RADIX);
  }
  return mirrored;
}

// Keys are even (7 and 1 have the same parity) and the file stores only the
// smaller of each mirror pair. Split each half-key into a bucket and 12 low
// bits. Two consecutive suffixes share three bytes, even across buckets.
const LOW_BITS = 12;
const BUCKET_SIZE = 1 << LOW_BITS;
const BUCKETS = Math.ceil(KEY_SPACE / (2 * BUCKET_SIZE));

export class Family {
  private constructor(
    private readonly offsets: Uint32Array,
    private readonly suffixes: Uint8Array,
    readonly boards: number,
  ) {}

  /** Decode the native player's sorted, gap-coded canonical half-keys. */
  static decode(gaps: Uint8Array): Family {
    const offsets = new Uint32Array(BUCKETS + 1);
    const suffixes = new Uint8Array(Math.ceil((FAMILY_PIN.stored * LOW_BITS) / 8));
    let position = 0;
    let half = -1;
    let boards = 0;
    let bucket = 0;

    for (let i = 0; i < FAMILY_PIN.stored; i++) {
      half++;
      for (let shift = 0; ; shift += 7) {
        if (position >= gaps.length || shift > 28) throw new Error('board list: bad entry');
        const byte = gaps[position++]!;
        half += (byte & 127) * 2 ** shift;
        if (byte < 128) break;
      }
      const key = 2 * half;
      if (key >= KEY_SPACE) throw new Error('board list: key out of range');
      const mirror = mirrorKey(key);
      if (mirror < key) throw new Error('board list: noncanonical key');
      boards += mirror === key ? 1 : 2;

      // Empty buckets share their end offset with the next bucket.
      while (bucket < half >>> LOW_BITS) offsets[++bucket] = i;
      const suffix = half & (BUCKET_SIZE - 1);
      const at = (i * 3) >>> 1;
      if (i & 1) {
        suffixes[at] = suffixes[at]! | (suffix << 4);
        suffixes[at + 1] = suffix >>> 4;
      } else {
        suffixes[at] = suffix;
        suffixes[at + 1] = suffix >>> 8;
      }
    }
    if (position !== gaps.length) throw new Error('board list: trailing bytes');
    offsets.fill(FAMILY_PIN.stored, bucket + 1);
    return new Family(offsets, suffixes, boards);
  }

  get indexBytes(): number {
    return this.offsets.byteLength + this.suffixes.byteLength;
  }

  private suffix(i: number): number {
    const at = (i * 3) >>> 1;
    const pair = this.suffixes[at]! | (this.suffixes[at + 1]! << 8);
    return i & 1 ? pair >>> 4 : pair & (BUCKET_SIZE - 1);
  }

  hasKey(key: number): boolean {
    if (!Number.isInteger(key) || key < 0 || key >= KEY_SPACE || key & 1) return false;
    const mirror = mirrorKey(key);
    const half = Math.min(key, mirror) >>> 1;
    const bucket = half >>> LOW_BITS;
    const target = half & (BUCKET_SIZE - 1);
    let low = this.offsets[bucket]!;
    let high = this.offsets[bucket + 1]!;
    while (low < high) {
      const mid = (low + high) >>> 1;
      const suffix = this.suffix(mid);
      if (suffix === target) return true;
      if (suffix < target) low = mid + 1;
      else high = mid;
    }
    return false;
  }

  has(board: Board): boolean {
    const key = boardKey(board);
    return key !== null && this.hasKey(key);
  }

  /** Visit each listed board once, including the other orientation if distinct. */
  forEachKey(visit: (key: number) => void): void {
    for (let bucket = 0; bucket < BUCKETS; bucket++) {
      const end = this.offsets[bucket + 1]!;
      for (let i = this.offsets[bucket]!; i < end; i++) {
        const key = 2 * (bucket * BUCKET_SIZE + this.suffix(i));
        const mirror = mirrorKey(key);
        visit(key);
        if (mirror !== key) visit(mirror);
      }
    }
  }
}

const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

/**
 * SHA-256 in plain TypeScript. The page must run when opened from disk,
 * where Web Crypto is not guaranteed to be available.
 */
export function sha256Hex(bytes: Uint8Array): string {
  const length = bytes.length;
  const padded = new Uint8Array((((length + 8) >>> 6) + 1) << 6);
  padded.set(bytes);
  padded[length] = 0x80;
  const view = new DataView(padded.buffer);
  view.setUint32(padded.length - 8, Math.floor(length / 0x20000000));
  view.setUint32(padded.length - 4, (length << 3) >>> 0);
  const h = new Uint32Array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ]);
  const w = new Uint32Array(64);
  const rotr = (x: number, n: number): number => (x >>> n) | (x << (32 - n));
  for (let offset = 0; offset < padded.length; offset += 64) {
    for (let i = 0; i < 16; i++) w[i] = view.getUint32(offset + 4 * i);
    for (let i = 16; i < 64; i++) {
      const a = w[i - 15]!;
      const b = w[i - 2]!;
      const s0 = rotr(a, 7) ^ rotr(a, 18) ^ (a >>> 3);
      const s1 = rotr(b, 17) ^ rotr(b, 19) ^ (b >>> 10);
      w[i] = (w[i - 16]! + s0 + w[i - 7]! + s1) | 0;
    }
    let [a, b, c, d, e, f, g, hh] = h as unknown as [
      number,
      number,
      number,
      number,
      number,
      number,
      number,
      number,
    ];
    for (let i = 0; i < 64; i++) {
      const s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const t1 = (hh + s1 + ((e & f) ^ (~e & g)) + K[i]! + w[i]!) | 0;
      const s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const t2 = (s0 + ((a & b) ^ (a & c) ^ (b & c))) | 0;
      hh = g;
      g = f;
      f = e;
      e = (d + t1) | 0;
      d = c;
      c = b;
      b = a;
      a = (t1 + t2) | 0;
    }
    h[0] = h[0]! + a;
    h[1] = h[1]! + b;
    h[2] = h[2]! + c;
    h[3] = h[3]! + d;
    h[4] = h[4]! + e;
    h[5] = h[5]! + f;
    h[6] = h[6]! + g;
    h[7] = h[7]! + hh;
  }
  return Array.from(h, (word) => word.toString(16).padStart(8, '0')).join('');
}
