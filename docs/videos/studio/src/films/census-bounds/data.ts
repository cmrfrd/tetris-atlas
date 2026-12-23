// What the census film draws from, written by src/films/census-bounds/tools/check.py: the
// ledger's bounds, each lower bound split by rows, the 14-move word played on
// three stacks, and a board a real game reaches.
import {type Cell} from '../../components/tetris/pieces';
import {type Step} from '../../components/tetris/replay';
import census from './data/census.json';

/** Lower and upper bounds, in bits (log2 of the count), by ledger row. */
export const LOWER = census.lower as unknown as Record<string, number>;
export const UPPER = census.upper as unknown as Record<string, number>;
/** Each lower bound by rows: stack layers, stack bits, top rows, top bits. */
export const ROWS = census.rows as unknown as Record<string, [number, number, number, number]>;
/** The most a row can hold: log2 of the 1,022 rows that are neither empty nor full. */
export const MAX_ROW = census.maxRow;
/** The word from L1's table, played on three stacks: each stack's cells and the moves as they land. */
export const WORDS = census.words as unknown as {stack: Cell[]; steps: Step[]}[];
/** Ten moves of a real game: a board that is certainly reachable. */
export const REACHABLE = census.reachable as unknown as Step[];
/** The ledger the bounds were read from. */
export const SOURCE = census.source;
/** Sizes the narration quotes, each found in the ledger by src/films/census-bounds/tools/check.py. */
export const SIZES = census.sizes;
