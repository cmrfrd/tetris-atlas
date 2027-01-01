import { memo } from 'react';
import { COLUMNS, columnHeight, type Board } from '../engine/board';
import { shape, type Piece } from '../engine/pieces';
import type { Edge } from '../engine/routes';
import { landing, occupied, settle, type Cell } from '../engine/stack';
import { fill, outline } from './outline';
import { PIECE_COLOR } from './tokens';

const PAD_X = 1.1;
const PAD_Y = 0.7;
// Leave a sliver of the landing visible between adjacent clearing rows.
const ROW_INSET = 0.05;

export const PieceIcon = memo(function PieceIcon({ piece }: { piece: Piece }) {
  const columns = shape(piece, 0);
  const cells: Cell[] = [];
  columns.forEach((mask, x) => {
    for (let row = 0; row < 4; row++) if ((mask >>> (31 - row)) & 1) cells.push([x, -row - 1]);
  });
  return (
    <svg viewBox="0 0 44 24" className="piece-icon" aria-hidden="true">
      <g transform={`translate(${22 - columns.length * 5} ${piece === 'I' ? 7 : 2}) scale(10)`}>
        <path fill={PIECE_COLOR[piece]} d={fill(cells)} />
        <path stroke="var(--ink)" d={outline(cells)} strokeWidth=".16" strokeLinecap="round" />
      </g>
    </svg>
  );
});

/** Use one rectangle for drawing a thumbnail and clipping incoming arrows. */
export function thumbnail(board: Board) {
  const height = Math.max(6, ...board.map(columnHeight));
  return { height, halfWidth: COLUMNS / 2 + PAD_X, halfHeight: height / 2 + PAD_Y };
}

type Preview = { board: Board } | { placement: Edge; phase: 'landing' | 'settled' };

/** The inspector explains a landing. Network destinations show the settled position. */
export const Silhouette = memo(function Silhouette(props: Preview & { size: number }) {
  const { size } = props;
  const move = 'placement' in props ? props.placement : undefined;
  const preview = 'phase' in props && props.phase === 'landing';
  const board =
    'board' in props ? props.board : preview ? props.placement.landed : props.placement.after.board;
  const { height, halfWidth, halfHeight } = thumbnail(board);
  const placed = move && (preview ? landing(move) : settle([], move)[0]);
  const cell = size / COLUMNS;
  const cells = occupied(preview ? props.placement.before : board);
  return (
    <g
      transform={`translate(${-size / 2} ${(height * cell) / 2}) scale(${cell})`}
      aria-hidden="true"
    >
      <rect
        className="cutout"
        x={-PAD_X}
        y={-height - PAD_Y}
        width={2 * halfWidth}
        height={2 * halfHeight}
      />
      <g className="board-ink">
        <path d={fill(cells)} fill="currentColor" />
        {placed?.piece && (
          <>
            <path
              d={fill(placed.cells)}
              fill={PIECE_COLOR[placed.piece]}
              data-placed={placed.piece}
            />
            <path
              d={outline(placed.cells)}
              fill="none"
              stroke="var(--ink)"
              strokeWidth=".18"
              strokeLinecap="round"
            />
          </>
        )}
        <path
          className="well-rim"
          d={`M0 -${height}V0H${COLUMNS}V-${height}`}
          fill="none"
          stroke="currentColor"
          strokeWidth=".31"
        />
        <path
          d={`M0 -${height}h${COLUMNS}`}
          fill="none"
          stroke="currentColor"
          strokeWidth=".18"
          strokeDasharray=".2 .55"
        />
        {preview &&
          !!move?.fullRows &&
          Array.from({ length: height }, (_, row) =>
            move.fullRows & (1 << row) ? (
              <rect
                key={row}
                data-clear-row={row}
                x="0"
                y={-row - 1 + ROW_INSET}
                width={COLUMNS}
                height={1 - 2 * ROW_INSET}
                fill="var(--clearing)"
                fillOpacity=".68"
                stroke="transparent"
              />
            ) : null,
          )}
      </g>
    </g>
  );
});
