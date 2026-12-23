// What the Markov-state film draws from, written by src/films/markov-state/tools/check.py: the
// example state and a second history that ends in it, the move step makes, the
// two games of board_alone_insufficient, and the theorems as written.
import {type PieceName} from '../../components/tetris/pieces';
import {type Step} from '../../components/tetris/replay';
import markov from './data/markov.json';

/** The example state's history: I, S, O, T, leaving one hole. */
export const KEEP = markov.keep as unknown as Step[];
/** The same four placements in another order, S, I, O, T: a different history with the same endpoint. */
export const OTHER = markov.other as unknown as Step[];
/** The pieces left in the bag after KEEP, and after the step that follows it. */
export const KEEP_BAG = markov.keepBag as PieceName[];
export const STEP_BAG = markov.stepBag as PieceName[];
/** The move the film steps with from the example state. */
export const STEP = markov.step[0] as unknown as Step;
/** The first twelve moves of a real game (the first game of CountSet.lean): a history that keeps growing. */
export const LONGER = markov.longer as unknown as Step[];
/** The two games of board_alone_insufficient, and the bags each leaves. */
export const GAME_ONE = markov.gameOne as unknown as Step[];
export const GAME_TWO = markov.gameTwo as unknown as Step[];
export const BAG_ONE = markov.bagOne as PieceName[];
export const BAG_TWO = markov.bagTwo as PieceName[];
/** Theorems as they stand in the Lean file, line by line. */
export const STATEMENTS = markov.statements;
/** Where the theorems are: the file, its branch, and the commit and date they were read at. */
export const SOURCE = markov.source;
/** The sizes the film counts, in bits: board, bag, state, the announced piece, and the bound with it. */
export const BITS = markov.bits;
