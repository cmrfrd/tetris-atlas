// A public ID must work without the graph index. Encode the ten physical
// columns exactly, then append the seven bits for the bag before the draw.
import { COLUMNS, ROWS, columnHeight, inBounds, type Board, type State } from './board.ts';
import { BAG_SIZE, FULL_BAG, maskForNextDraw } from './pieces.ts';

const BAG_BITS = BigInt(BAG_SIZE);
const BAG_MASK = BigInt(FULL_BAG);
const ALPHABET = '0123456789ABCDEFGHJKMNPQRSTVWXYZ';
const NUMERIC_PREFIX = 'U'; // Outside the Crockford alphabet. Bare digits are legacy decimal IDs.
const ESCAPE = 7;
const CHUNKS = Math.ceil(ROWS / 3);
const MAX_LENGTH = Math.ceil((COLUMNS * (3 + 4 * CHUNKS) + BAG_SIZE) / 5) + 1;
const DECIMAL_BITS = BigInt(COLUMNS * ROWS) + BAG_BITS;

/** Read columns from the low end. Heights 0..6 need just three bits.
 * Seven introduces a variable-length mask, three bits per nibble, high
 * chunks first. A solid mask following the escape omits its seven known low ones. */
function pack(board: Board): bigint {
  let cells = 0n;
  for (let x = COLUMNS - 1; x >= 0; x--) {
    const column = board[x]!;
    const solid = (column & (column + 1)) === 0;
    const height = columnHeight(column);
    if (solid && height < ESCAPE) {
      cells = (cells << 3n) | BigInt(height);
      continue;
    }
    let mask = solid ? column >>> ESCAPE : column;
    cells = (cells << 4n) | BigInt(mask & 7);
    while ((mask >>>= 3)) cells = (cells << 4n) | BigInt(8 | (mask & 7));
    cells = (cells << 3n) | BigInt(ESCAPE);
  }
  return cells;
}

function unpack(cells: bigint): Board | undefined {
  const board = new Uint32Array(COLUMNS);
  for (let x = 0; x < COLUMNS; x++) {
    const height = Number(cells & 7n);
    cells >>= 3n;
    if (height < ESCAPE) {
      board[x] = (1 << height) - 1;
      continue;
    }
    let mask = 0;
    for (let n = 0; ; n++) {
      if (n >= CHUNKS) return;
      const chunk = Number(cells & 15n);
      cells >>= 4n;
      if (!n && chunk === 8) return; // Redundant leading zero.
      mask = mask * 8 + (chunk & 7);
      if (chunk < 8) break;
    }
    if ((mask & (mask + 1)) === 0) mask = ((mask + 1) << ESCAPE) - 1;
    if (mask >= 1 << ROWS) return;
    board[x] = mask;
  }
  return cells === 0n ? board : undefined;
}

function base32(value: bigint): string {
  let code = '';
  while (value) {
    code = ALPHABET[Number(value & 31n)]! + code;
    value >>= 5n;
  }
  return /^\d+$/.test(code) ? NUMERIC_PREFIX + code : code;
}

/** An exhausted bag immediately refills, so it shares the fresh bag's ID. */
export function stateId(state: State): string {
  if (!inBounds(state)) throw new Error('State outside ID range');
  const bag = BigInt(maskForNextDraw(state.remaining));
  return base32((pack(state.board) << BAG_BITS) | bag);
}

/** Older decimal State IDs stored the board as row-major occupancy. */
function readDecimal(id: bigint): State | undefined {
  const remaining = Number(id & BAG_MASK);
  if (!remaining || id >> DECIMAL_BITS) return;
  const board = new Uint32Array(COLUMNS);
  let cells = id >> BAG_BITS;
  for (let i = 0; cells; i++, cells >>= 1n) {
    if (cells & 1n) board[i % COLUMNS]! |= 1 << Math.floor(i / COLUMNS);
  }
  return { board, remaining };
}

/** Decode only the position. The archive separately checks reachability. */
export function stateFromId(text: string): State | undefined {
  const input = text.trim();
  if (!input || input.length > MAX_LENGTH) return;
  if (/^\d+$/.test(input)) return readDecimal(BigInt(input));
  if (!/^[a-z0-9]+$/i.test(input)) return;

  let digits = input.toUpperCase().replace(/O/g, '0').replace(/[IL]/g, '1');
  if (digits.startsWith(NUMERIC_PREFIX)) {
    digits = digits.slice(1);
    if (!/^\d+$/.test(digits)) return;
  } else if (/^\d+$/.test(digits)) return;
  if (digits.startsWith('0')) return;
  let id = 0n;
  for (const symbol of digits) {
    const value = ALPHABET.indexOf(symbol);
    if (value < 0) return;
    id = (id << 5n) | BigInt(value);
  }
  const remaining = Number(id & BAG_MASK);
  if (!remaining) return;
  const board = unpack(id >> BAG_BITS);
  if (board) return { board, remaining };
}
