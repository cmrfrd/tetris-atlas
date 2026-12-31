// The network and position browser share the same families. Within a
// remaining bag, each cell class has its own network dot and list.
import { cellCount, COLUMNS, type State } from './board.ts';
import { available, FULL_BAG, maskForNextDraw, PIECE_CELLS, pieceMask, type Piece } from './pieces.ts';

// Four cells per placement and ten per clear keep occupancy even.
const CELL_STEP = 2;

export const GROUPS = FULL_BAG;
export const CELL_CLASSES: readonly number[] = Array.from(
  { length: COLUMNS / CELL_STEP },
  (_, i) => i * CELL_STEP,
);
export const PARTITIONS = GROUPS * CELL_CLASSES.length;

/** A drop adds four cells. Cleared rows remove whole multiples of ten. */
export function classAfter(draws: number) {
  return (PIECE_CELLS * draws) % COLUMNS;
}

/** Same numbering as the on-disk archive. A partition refines a bag
 * group by the number of occupied cells modulo the board width. */
export function partition(group: number, residue: number) {
  return GROUPS * (residue / CELL_STEP) + group;
}

export function classOf(id: number) {
  return CELL_CLASSES[Math.floor(id / GROUPS)]!;
}

export interface Arc {
  from: number;
  to: number;
  piece: Piece;
}

interface Group {
  id: number;
  remaining: number;
  edges: Arc[];
}

export function project({ remaining }: Pick<State, 'remaining'>): number {
  return maskForNextDraw(remaining) - 1;
}

export function projectPartition(state: State): number {
  return partition(project(state), cellCount(state.board) % COLUMNS);
}

export const network: Group[] = Array.from({ length: GROUPS }, (_, id) => {
  const remaining = id + 1;
  const edges = available(remaining).map((piece) => ({
    from: id,
    to: project({ remaining: remaining & ~pieceMask(piece) }),
    piece,
  }));
  return { id, remaining, edges };
});

/** Every draw has the same class increment, including the last in a bag. */
export const cycle = CELL_CLASSES.flatMap((residue) =>
  network.map(({ id, remaining, edges }): Group => {
    const from = partition(id, residue);
    const next = (residue + classAfter(1)) % COLUMNS;
    return {
      id: from,
      remaining,
      edges: edges.map(({ piece, to }) => ({ from, piece, to: partition(to, next) })),
    };
  }),
);

/** A shortest legal draw sequence to a partition, never a promise to reach a
 * particular member of it. Each placement still comes from the live policy. */
export function routeTo(from: number, to: number): Piece[] {
  const via: (Arc | undefined)[] = [];
  const queue = [from];
  for (const id of queue) {
    if (id === to) break;
    for (const link of cycle[id]!.edges) {
      if (link.to === from || via[link.to]) continue;
      via[link.to] = link;
      queue.push(link.to);
    }
  }
  const pieces: Piece[] = [];
  for (let at = to; at !== from;) {
    const edge = via[at];
    if (!edge) throw new Error('unreachable group');
    pieces.push(edge.piece);
    at = edge.from;
  }
  return pieces.reverse();
}
