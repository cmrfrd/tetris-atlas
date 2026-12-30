// The order of candidates matches the Bend player. Test every possible draw
// before accepting a placement. Only the bag in hand enters the search.
import {
  COLUMNS,
  clearRows,
  draw,
  dropInto,
  fullRows,
  isLost,
  type Board,
  type State,
  type Turn,
} from './board';
import type { Family } from './family';
import {
  EVERY_MOVE,
  FULL_BAG,
  PIECE_CELLS,
  PIECES,
  actions,
  available,
  pieceMask,
  shapeWidth,
  type Move,
  type Piece,
} from './pieces';
import { DRAW_DEPTHS, placement, type DrawDepth, type Edge, type Vertex } from './routes';
import { stateId } from './state-id';

const CATALOG = PIECES.map(actions);
const EXHAUSTIVE_CATALOG = PIECES.map(() => EVERY_MOVE);
const SLOTS = 1 << 14;
const RECENT_MOVES = 512;
const SUBSETS = 1 << COLUMNS;
const CACHE_MISS = 0;
const LOSS = -1;
const WIN = 1;

// Cells above a covered hole must clear to reach a solid refill. Every empty
// cell in such a row costs material, and the remaining pieces' spans must
// cover all columns missing at least one of those cells.
function required(board: Board, left: number) {
  let rows = 0;
  for (let i = 0; i < COLUMNS; i++) rows |= board[i]! & (board[i]! + 1);
  if (!rows) return 0;
  let missing = 0;
  let budget = PIECE_CELLS * left;
  for (let i = 0; i < COLUMNS; i++) {
    let bits = rows & ~board[i]!;
    if (!bits) continue;
    missing |= 1 << i;
    for (; bits; bits &= bits - 1) {
      if (--budget < 0) return -1;
    }
  }
  return missing;
}

// Each piece has maximal width at rotation zero. Work up from the empty
// bag, trying every shift of that width and ignoring vertical alignment.
// Failure is conclusive. Success only permits a real placement test.
function spans() {
  const can = new Uint8Array((FULL_BAG + 1) * SUBSETS);
  can[0] = 1;
  for (let mask = 1; mask <= FULL_BAG; mask++) {
    const piece = PIECES[31 - Math.clz32(mask)]!;
    const width = shapeWidth(piece, 0);
    const rest = (mask ^ pieceMask(piece)) * SUBSETS;
    for (let gaps = 0; gaps < SUBSETS; gaps++) {
      for (let start = 0; start <= COLUMNS - width; start++) {
        const span = ((1 << width) - 1) << start;
        if (can[rest + (gaps & ~span)]) {
          can[mask * SUBSETS + gaps] = 1;
          break;
        }
      }
    }
  }
  return can;
}

const cover = spans();
const footprint = PIECES.map((p, i) =>
  CATALOG[i]!.map((m) => ((1 << shapeWidth(p, m.rotation)) - 1) << m.column),
);

/** A bounded cache shared across the possible pieces and subsequent turns.
 * A hash only selects a slot. All ten physical columns and the nonempty bag
 * must match. An eviction changes the work needed, never the answer. */
class Answers {
  // Keep only the moves, so undo or restart can replay a recent choice
  // without retaining its landed board, stack or descendant graph.
  readonly moves = new Map<string, Move>();
  private keys = new Uint32Array(SLOTS * COLUMNS);
  private masks = new Uint8Array(SLOTS);
  private results = new Int8Array(SLOTS);

  get(slot: number, board: Board, bag: number) {
    if (this.masks[slot] !== bag) return CACHE_MISS;
    const base = slot * COLUMNS;
    for (let i = 0; i < COLUMNS; i++) if (this.keys[base + i] !== board[i]) return CACHE_MISS;
    return this.results[slot]!;
  }

  put(slot: number, board: Board, bag: number, answer: boolean) {
    this.keys.set(board, slot * COLUMNS);
    this.masks[slot] = bag;
    this.results[slot] = answer ? WIN : LOSS;
    return answer;
  }
}

function index(board: Board, bag: number) {
  let hash = bag;
  for (let i = 0; i < COLUMNS; i++) hash = Math.imul(hash ^ board[i]!, 0x9e3779b1);
  return (hash ^ (hash >>> 16)) & (SLOTS - 1);
}

const caches = new WeakMap<Family, Answers>();
const scratch: Board[] = PIECES.map(() => new Uint32Array(COLUMNS));

// Only the optimized pass can reuse answers. The retry must establish
// every continuation independently, even after a cached loss.
type SearchPass =
  | { mode: 'optimized'; family: Family; memo: Answers }
  | { mode: 'exhaustive'; family: Family };

function firstWinning(turn: Turn, drawsLeft: number, search: SearchPass): Move | null {
  // Only continuations can try a hint first. The visible move must always
  // be the first winner in selection order, even after an undo.
  const catalog = search.mode === 'optimized' ? CATALOG : EXHAUSTIVE_CATALOG;
  const hints = new Uint8Array(PIECES.length);
  const landed = scratch[drawsLeft]!;
  for (const move of catalog[PIECES.indexOf(turn.current)]!) {
    if (!dropInto(turn.board, turn.current, move, landed)) continue;
    clearRows(landed, fullRows(landed));
    if (isLost(landed)) continue;
    if (wins(drawsLeft, landed, turn.remaining)) return move;
  }
  return null;

  function wins(left: number, board: Board, bag: number): boolean {
    if (bag === 0) return search.family.has(board);
    if (search.mode === 'exhaustive') return answersEveryDraw(left, board, bag, 0);

    const gaps = required(board, left);
    if (gaps < 0 || !cover[bag * SUBSETS + gaps]) return false;
    const slot = index(board, bag);
    const saved = search.memo.get(slot, board, bag);
    if (saved !== CACHE_MISS) return saved === WIN;
    const won = answersEveryDraw(left, board, bag, gaps);
    return search.memo.put(slot, board, bag, won);
  }

  // Each possible draw needs one reply. Zero gaps disables span filtering.
  function answersEveryDraw(left: number, board: Board, bag: number, gaps: number): boolean {
    const next = scratch[left - 1]!;
    for (let p = 0; p < PIECES.length; p++) {
      const bit = 1 << p;
      if ((bag & bit) === 0) continue;
      const piece = PIECES[p]!;
      const moves = catalog[p]!;
      const rest = bag ^ bit;
      const offset = rest * SUBSETS;
      const spans = footprint[p]!;
      let answered = false;
      // Prefer the last success for this shape. A placement in the same
      // columns may work after other draws. Check it as usual, then try
      // every other catalog entry once in the original order.
      const first = hints[p]!;
      for (let i = 0; i < moves.length; i++) {
        const m = i === 0 ? first : i <= first ? i - 1 : i;
        if (gaps && !cover[offset + (gaps & ~spans[m]!)]) continue;
        if (!dropInto(board, piece, moves[m]!, next)) continue;
        clearRows(next, fullRows(next));
        if (isLost(next)) continue;
        if (wins(left - 1, next, rest)) {
          hints[p] = m;
          answered = true;
          break;
        }
      }
      if (!answered) return false;
    }
    return true;
  }
}

/** First legal answer that can return to the family for every bag order. */
export function choose(turn: Turn, family: Family): Move {
  let memo = caches.get(family);
  if (!memo) {
    memo = new Answers();
    caches.set(family, memo);
  }
  const key = turn.board.join('.') + '/' + turn.remaining + turn.current;
  const known = memo.moves.get(key);
  if (known) return known;

  let left = 0;
  for (let mask = turn.remaining; mask; mask &= mask - 1) left++;
  const move =
    firstWinning(turn, left, { mode: 'optimized', family, memo }) ??
    firstWinning(turn, left, { mode: 'exhaustive', family });
  if (!move) throw new Error('no legal reply');
  if (memo.moves.size === RECENT_MOVES) memo.moves.delete(memo.moves.keys().next().value!);
  memo.moves.set(key, move);
  return move;
}

export function reply(state: State, piece: Piece, family: Family, from = stateId(state)): Edge {
  const turn = draw(state, piece);
  if (!turn) throw new Error('piece outside the bag');
  const edge = placement(from, turn, choose(turn, family));
  if (!edge.after.remaining && !family.has(edge.after.board)) throw new Error('unlisted refill');
  return edge;
}

/** Every legal draw from this exact position, with one reply per draw. */
export function choices(state: State, family: Family): Vertex {
  const id = stateId(state);
  const edges = available(state.remaining).map((p) => reply(state, p, family, id));
  return { id, state, edges };
}

/** Expand settled states only once, even when several draw orders reach them.
 * Keep the incoming edges separate because their landings can differ. */
export function continuations(root: Vertex, depth: DrawDepth, family: Family) {
  if (!DRAW_DEPTHS.includes(depth)) throw new RangeError('unsupported draw depth');
  const replies = new Map<string, Edge[]>();
  let frontier = root.edges;
  for (let level = 1; level < depth; level++) {
    const next: Edge[] = [];
    for (const edge of frontier) {
      if (replies.has(edge.to)) continue;
      const { edges } = choices(edge.after, family);
      replies.set(edge.to, edges);
      next.push(...edges);
    }
    frontier = next;
  }
  return replies;
}
