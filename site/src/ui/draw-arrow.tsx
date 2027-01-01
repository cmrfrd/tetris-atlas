import { COLUMNS, type Board } from '../engine/board';
import type { Piece } from '../engine/pieces';
import { arrow } from './arrows';
import type { Branch } from './draw-layout';
import { thumbnail } from './graphics';
import { PIECE_COLOR } from './tokens';

/** Distance along a spoke to the edge of the board's rectangular cutout. */
function rim(board: Board, size: number, angle: number) {
  const { halfWidth, halfHeight } = thumbnail(board);
  return (
    (size / COLUMNS) *
    Math.min(halfWidth / Math.abs(Math.cos(angle)), halfHeight / Math.abs(Math.sin(angle)))
  );
}

export function DrawBadge({ piece, radius }: { piece: Piece; radius: number }) {
  return (
    <>
      <circle r={radius} color={PIECE_COLOR[piece]} strokeWidth={radius * 0.1} />
      <text textAnchor="middle" dy=".34em" fontSize={radius * 1.33}>
        {piece}
      </text>
    </>
  );
}

export function DrawArrow({
  branch,
  selected = false,
  playing = false,
}: {
  branch: Branch;
  selected?: boolean;
  playing?: boolean;
}) {
  const { edge, path, parent, x, y, size } = branch;
  const { piece } = edge;
  const color = PIECE_COLOR[piece];
  const dx = x - parent.x;
  const dy = y - parent.y;
  const angle = Math.atan2(dy, dx);
  const distance = Math.hypot(dx, dy);
  const scale = Math.min(1, size / 42);
  const padding = 5 * scale;
  // At deeper levels the parent still depicts the previous landing, before clears.
  const from = path.at(-2)?.landed ?? edge.before;
  const start = (rim(from, parent.size, angle) + padding) / scale;
  const end = (distance - rim(edge.landed, size, angle) - padding) / scale;
  const { d, base } = arrow(start, end, selected);
  const marker = ((start + base) * scale) / (2 * distance);
  const badge = Math.max(0, Math.min(playing ? 15 : 12, (base - start) / 2));
  return (
    <>
      <g
        transform={`translate(${parent.x} ${parent.y}) rotate(${(angle * 180) / Math.PI}) scale(${scale})`}
      >
        <path className="arrow" d={d} fill={color} />
        <path className="axis" d={`M${start},0H${end}`} stroke="transparent" strokeWidth="22" />
      </g>
      <g
        className="badge"
        transform={`translate(${parent.x + dx * marker} ${parent.y + dy * marker}) scale(${scale})`}
      >
        <circle r={badge} color={color} />
        <text textAnchor="middle" dy=".34em" fontSize={Math.min(playing ? 18 : 15, badge * 1.5)}>
          {piece}
        </text>
      </g>
    </>
  );
}
