// The recorded native game: "READY", then one answer per piece as produced by
// `rule-player-ready`. Each answer is rotation in the Rust engine's degrees,
// left column, lines cleared, remaining bag mask, then ten column masks.
import { readFileSync } from 'node:fs';
import { PIECES, pieceMask, type Piece } from '../src/engine/pieces';

export interface RecordedMove {
  piece: Piece;
  degrees: number;
  column: number;
  lines: number;
  remaining: number;
  columns: number[];
}

export function loadGame(): RecordedMove[] {
  const rows = readFileSync('tests/fixtures/ready-game.txt', 'utf8').trim().split('\n');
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
  return new Uint8Array(readFileSync('src/family/leaf.gaps'));
}
