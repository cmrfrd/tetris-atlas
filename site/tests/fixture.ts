// The recorded native game: "READY", then one answer per piece as produced by
// `rule-player-ready`. Each answer is rotation in the Rust engine's degrees,
// left column, lines cleared, remaining bag mask, then ten column masks.
import { createHost } from '../src/engine/host';
import type { FromWorker } from '../src/engine/protocol';
import { PIECES, pieceMask, type Piece } from '../src/engine/pieces';

const game = await Bun.file(import.meta.dir + '/fixtures/ready-game.txt').text();
const gaps = await Bun.file(import.meta.dir + '/../src/family/leaf.gaps').bytes();

interface RecordedMove {
  piece: Piece;
  degrees: number;
  column: number;
  lines: number;
  remaining: number;
  columns: number[];
}

export function loadGame(): RecordedMove[] {
  const rows = game.trim().split('\n');
  if (rows[0] !== 'READY') throw new Error('fixture has no READY header');
  let previous = 0;
  return rows.slice(1).map((row) => {
    const v = row.split(' ').map(Number);
    const [degrees, column, lines, remaining] = v as [number, number, number, number];
    // The drawn piece is the bit that left the bag; an empty bag refills first.
    const taken = (previous === 0 ? 127 : previous) & ~remaining;
    const piece = PIECES.find((p) => pieceMask(p) === taken);
    if (!piece) throw new Error(`cannot recover the piece from ${row}`);
    previous = remaining;
    return { piece, degrees, column, lines, remaining, columns: v.slice(4) };
  });
}

export function readGaps(): Uint8Array {
  return gaps.slice();
}

export function testHost(bytes = readGaps()) {
  const posted: FromWorker[] = [];
  return { send: createHost({ bytes: () => bytes, post: (m) => posted.push(m) }), posted };
}

// Starting empty, the last O clears both remaining rows. The available
// pieces must also reset before we consider this a return to the root.
export const RETURN_TO_EMPTY: readonly Piece[] = [
  'LZTJSIO',
  'JIOZLTS',
  'LTJZSIO',
  'TLSJZIO',
  'LJSZTIO',
]
  .join('')
  .split('') as Piece[];
