// What the seven-bag film draws from: the numbers and boards the data check
// (src/films/seven-bag/tools/check.py) confirmed against the research checkout, and the three
// sequences the film plays, move by move.
import {type Cell, type PieceName} from '../../components/tetris/pieces';
import {type Step} from '../../components/tetris/replay';
import evidence from './data/evidence.json';
import play from './data/play.json';

/** One move as the certificate stores it. `after` is the board that results, one bit mask per column. */
export interface Move {
  move: [PieceName, number, number];
  byte: number;
  after: number[];
  clears: number[];
  left: string;
}

export const EVIDENCE = evidence;
/** The opening with T before S, and with S before T: the same first five moves, two endings. */
export const T_FIRST = evidence.t_first as unknown as Move[];
export const S_FIRST = evidence.s_first as unknown as Move[];
/** The second bag, played from the T-first ending in the order I J L O S T Z. */
export const SECOND = evidence.second as unknown as Move[];
/** Boards left after each pass of the search; index 0 is the pool before the first pass. */
export const STAGES = evidence.stages;
/** Figures about the search itself: see src/films/seven-bag/tools/check.py for where each comes from. */
export const SEARCH = evidence.search;
/** Twenty-four of the 502 boards the first bag can end on. */
export const SAMPLES = evidence.samples;
/** The opening record from the empty board: orders it covers, moves it stores, positions, and distinct boards it ends on. */
export const RECORD = evidence.opening;
/** The certificate: the family's size, its records (one per board or mirror pair), the boards that are their own mirror, and its files. */
export const CERTIFICATE = evidence.certificate;
/** The record for the film's first landing: the file that holds it, its moves and positions, and the boards its bag can end on. */
export const SECOND_RECORD = evidence.second_record;
/** What the checks measured: moves replayed by each program, height patterns examined, and the deliberately broken inputs rejected. */
export const CHECKS = evidence.checks;

/**
 * The same three sequences as the pieces that land: cells and cleared rows for each move. Also the
 * first reply to each piece from the empty board (in the order I J L O S T Z), the openings I then J
 * and J then I, and the T's four rotations in the order the certificate numbers them.
 */
export const PLAY = play as unknown as {tFirst: Step[]; sFirst: Step[]; second: Step[]; firsts: Step[]; ij: Step[]; ji: Step[]; tRotations: Cell[][]};
