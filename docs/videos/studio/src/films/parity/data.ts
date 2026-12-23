// What the parity film draws from, written by src/films/parity/tools/check.py: the two
// games of CountSet.lean move by move, the counts, and the theorem as written.
import {type Step} from '../../components/tetris/replay';
import parity from './data/parity.json';

/** A move of a game, with the count of cells after it (and after any clear). */
export type Counted = Step & {count: number};

/** The first game: forty-five pieces, the left column kept empty, no clears, every multiple of four to 180. */
export const FOURS = parity.fours as unknown as Counted[];
/** The second game: L, J, I clear a row to leave 2 cells, then four at a time to 178. */
export const TWOS = parity.twos as unknown as Counted[];
/** How many counts are possible while the game is alive: the even numbers from 0 to 180. */
export const CANDIDATES = parity.candidates;
/** The share of the 2^200 patterns that have an even count and no full row: (1023^20 + 1) / 2 of them. */
export const HALF = parity.half;
/** The theorem as it stands in the Lean file, and the commit it was read at. */
export const THEOREM = parity.theorem;
