import { COLUMNS, ROWS } from '../engine/board';
import type { Edge } from '../engine/routes';
import { clearBlocks, landing, type Block } from '../engine/stack';
import { fill, outline } from './outline';
import { timeline } from './timeline';
import { type Palette, PIECE_COLOR } from './tokens';

function paths({ cells, piece }: Block) {
  return {
    face: new Path2D(fill(cells)),
    rim: new Path2D(outline(cells)),
    color: piece && PIECE_COLOR[piece],
  };
}

/** Paint each placement as one outlined shape, even after a clear splits it. */
export function boardView(
  canvas: HTMLCanvasElement,
  width: number,
  palette: Palette,
  stack: Block[],
  edge?: Edge,
) {
  const ctx = canvas.getContext('2d')!;
  const px = Math.round(width * Math.min(devicePixelRatio, 2));
  const height = Math.round((px * ROWS) / COLUMNS);
  if (canvas.width !== px || canvas.height !== height) {
    canvas.width = px;
    canvas.height = height;
  }
  const unit = px / COLUMNS;
  const settled = stack.map(paths);
  ctx.setTransform(unit, 0, 0, unit, 0, unit * ROWS);
  ctx.lineJoin = ctx.lineCap = 'round';
  ctx.lineWidth = Math.max(1, devicePixelRatio) / unit + 0.035;
  ctx.strokeStyle = palette.ink;

  function paint(block: ReturnType<typeof paths>) {
    ctx.fillStyle = block.color ?? palette.live;
    ctx.fill(block.face);
    ctx.stroke(block.rim);
  }

  if (!edge)
    return () => {
      ctx.clearRect(0, -ROWS, COLUMNS, ROWS);
      settled.forEach(paint);
    };

  const block = landing(edge);
  const live = paths(block);
  const frame = timeline(block, edge.lines);
  // A preview never reaches row compaction. Defer those paths until the
  // flash finishes and reuse them for the rest of the animation.
  let after: ReturnType<typeof paths>[] | undefined;
  return (time: number) => {
    ctx.clearRect(0, -ROWS, COLUMNS, ROWS);
    const moment = frame(time);
    if (moment.settled && edge.fullRows) {
      after ??= clearBlocks([...stack, block], edge.fullRows).map(paths);
      return after.forEach(paint);
    }
    settled.forEach(paint);
    if (moment.offset > 0) {
      ctx.save();
      ctx.globalAlpha = 0.32;
      paint(live);
      ctx.restore();
    }
    ctx.save();
    ctx.translate(0, -moment.offset);
    paint(live);
    ctx.restore();
    if (moment.flash) {
      ctx.fillStyle = palette.flash;
      for (let row = 0; row < ROWS; row++)
        if ((edge.fullRows >>> row) & 1) {
          ctx.fillRect(0, -row - 1, COLUMNS, 1);
          ctx.strokeRect(0, -row - 1, COLUMNS, 1);
        }
    }
  };
}
