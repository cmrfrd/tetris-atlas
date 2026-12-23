// What the "why random pieces always lose" slides draw, written by
// src/films/uniform/tools/check.py: the paper's citation, quotes and numbers, where its
// pages were cut, the lane play of S and Z, the Lean statement as written, an
// example draw, and the two-bag example.
import {type Cell, type PieceName} from '../../components/tetris/pieces';
import {type Step} from '../../components/tetris/replay';
import uniform from './data/uniform.json';

/** The published paper: Heidi Burgiel, "How to Lose at Tetris", The Mathematical Gazette 81 (491), July 1997, pages 194 to 200. */
export const CITATION = uniform.paper.citation;
/** The copy shown: the author's preprint, as The Geometry Center serves it. */
export const PREPRINT = uniform.paper.preprint;
/** The paper's own words: Theorem 1, Theorem 2, and the first sentence of Theorem 2's proof. */
export const QUOTES = uniform.paper.quotes;
/**
 * The paper's numbers: Theorem 1's bound as stated (70,000) and as its proof counts it (69,600), the alternating run
 * that ends a game from any board (127,200), and the most pieces a lane player places before a hole must form (240).
 */
export const NUMBERS = uniform.paper.numbers;
/** The first page whole (`thumb`), and pages 1 to 3 cut to the text column at three pixels to the point (`read`). */
export const PAGES = uniform.paper as unknown as {
  thumb: {width: number; height: number};
  read: {width: number; pageHeight: number; pxPerPoint: number; title: Rows; theorem1: Rows & {across: [left: number, right: number][]}};
  theorem2: {width: number; height: number; page: number; probabilityOne: [left: number, right: number, top: number, bottom: number][]};
};
/** Rows of pixels on one page of the reading cut. */
interface Rows {
  page: number;
  top: number;
  bottom: number;
}

/**
 * S and Z in turn, each upright on the lowest lane of its own kind (lanes are pairs of columns, numbered 0 to 4 from
 * the left). `steps` are the pieces that fit; `forced` is the next piece, a Z, on a lane of the other kind, and
 * `holes` the two cells it leaves empty under itself.
 */
export const LANES = uniform.lanes as unknown as {zLanes: number[]; sLanes: number[]; steps: Step[]; heights: number[]; forced: Step; forcedLane: number; holes: Cell[]; cleared: number};

/** `bfu_sz_lost_alternating` as it stands in the Lean file, line by line, its bound, and where it was read. */
export const LEAN = uniform.lean;

/** An example of drawing uniformly: eighteen pieces from a named seed, and where the first immediate repeat is. */
export const DRAW = uniform.draw as unknown as {seed: number; pieces: PieceName[]; repeat: number};

/**
 * Two bags whose S and Z meet: the orders they are dealt in, the first nine placements (the first bag and the second
 * bag's S and Z), and the longest stretch of S and Z any seven-bag deal can hold.
 */
export const BAGS = uniform.bags as unknown as {first: PieceName[]; second: PieceName[]; steps: Step[]; longest: number};
