// A vertex is a position BEFORE the next draw. An edge chooses a piece,
// then the Atlas supplies the placement, without seeing any later piece.
import { play, type Board, type State, type Turn } from './board';
import { stateId } from './state-id';
import type { Move, Piece } from './pieces';

export interface Edge {
  from: string;
  to: string;
  piece: Piece;
  move: Move;
  before: Board;
  landed: Board;
  fullRows: number;
  lines: number;
  after: State;
}

export interface Vertex {
  id: string;
  state: State;
  edges: Edge[];
}

export const DRAW_DEPTHS = [1, 2, 3] as const;
export type DrawDepth = (typeof DRAW_DEPTHS)[number];

/** Archive records and live replies share the same landing and clear calculation. */
export function placement(from: string, turn: Turn, move: Move): Edge {
  const result = play(turn, move);
  if (result.kind !== 'played') throw new Error('invalid Atlas placement');
  const { state: after, landed, fullRows, lines } = result;
  return {
    from,
    to: stateId(after),
    piece: turn.current,
    move,
    before: turn.board,
    landed,
    fullRows,
    lines,
    after,
  };
}
