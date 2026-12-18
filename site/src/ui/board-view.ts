// The well: settled cells as one dark mass, the piece in play in chalk.
import { COLUMNS, ROWS } from '../engine/board';
import type { BoardFrame } from './timeline';
import { COLOR } from './tokens';

export class BoardView {
  private readonly context: CanvasRenderingContext2D;
  private scale = 1;

  constructor(private readonly canvas: HTMLCanvasElement) {
    const context = canvas.getContext('2d');
    if (!context) throw new Error('no 2D canvas');
    this.context = context;
  }

  /** `cell` is in CSS pixels; the backing store follows the device's density. */
  resize(cell: number): void {
    this.scale = cell * (window.devicePixelRatio || 1);
    this.canvas.width = Math.round(COLUMNS * this.scale);
    this.canvas.height = Math.round(ROWS * this.scale);
  }

  draw(frame: BoardFrame): void {
    const { context, canvas } = this;
    context.clearRect(0, 0, canvas.width, canvas.height);
    for (let col = 0; col < COLUMNS; col++) {
      const bits = frame.settled[col]!;
      for (let row = 0; row < ROWS; row++) {
        if (((bits >>> row) & 1) === 0) continue;
        this.cell(col, row, ((frame.flashRows >>> row) & 1) !== 0 ? COLOR.chalk : COLOR.graphite);
      }
    }
    if (frame.live) {
      for (const [col, row] of frame.live.cells) {
        this.cell(col, row + frame.live.offsetRows, COLOR.chalk);
      }
    }
  }

  // Edges are rounded to device pixels so neighbouring cells meet without a seam.
  private cell(col: number, row: number, colour: string): void {
    const left = Math.round(col * this.scale);
    const right = Math.round((col + 1) * this.scale);
    const top = Math.round((ROWS - 1 - row) * this.scale);
    const bottom = Math.round((ROWS - row) * this.scale);
    this.context.fillStyle = colour;
    this.context.fillRect(left, top, right - left, bottom - top);
  }
}
