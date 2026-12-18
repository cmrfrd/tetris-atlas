// The map: every resting board as a point, with this game's recent rests
// joined by a line. The empty board is the bottom-left corner.
import { MAP_SIDE, mapAddress } from '../engine/address';
import type { Trail } from './trail';
import { CASING, COLOR, MARK, lineWidth, mix, pixel } from './tokens';

/** The map is twenty board cells on a side. */
const CELLS = 20;
/** The largest grid the worker is asked to count boards into. */
const RASTER_MAX = 1024;

export class MapView {
  private readonly context: CanvasRenderingContext2D;
  private readonly points = document.createElement('canvas');
  private side = 0;
  private line = 1;
  private marker = 1;

  constructor(private readonly canvas: HTMLCanvasElement) {
    const context = canvas.getContext('2d');
    if (!context) throw new Error('no 2D canvas');
    this.context = context;
  }

  /**
   * `cell` is in CSS pixels. Returns the grid size to count boards into: the
   * canvas side in device pixels divided by a whole number, so every grid
   * cell covers the same block of pixels.
   */
  resize(cell: number): number {
    const density = window.devicePixelRatio || 1;
    this.side = Math.round(CELLS * cell * density);
    this.line = lineWidth(cell) * density;
    this.marker = MARK * cell * density;
    this.canvas.width = this.side;
    this.canvas.height = this.side;
    return Math.round(this.side / Math.ceil(this.side / RASTER_MAX));
  }

  /** Paint the points once; they never change. More boards, more ink. */
  setDensity(counts: Uint32Array, size: number): void {
    let occupied = 0;
    let total = 0;
    for (const count of counts) {
      if (count === 0) continue;
      occupied += 1;
      total += count;
    }
    const typical = occupied === 0 ? 1 : total / occupied;
    const image = new ImageData(size, size);
    const [red, green, blue] = pixel(COLOR.graphite);
    for (let row = 0; row < size; row++) {
      for (let col = 0; col < size; col++) {
        const count = counts[row * size + col]!;
        if (count === 0) continue;
        // y runs upward on the map and downward in an image.
        const offset = ((size - 1 - row) * size + col) * 4;
        image.data[offset] = red;
        image.data[offset + 1] = green;
        image.data[offset + 2] = blue;
        image.data[offset + 3] = Math.round(255 * (1 - Math.exp(-count / typical)));
      }
    }
    this.points.width = size;
    this.points.height = size;
    this.points.getContext('2d')!.putImageData(image, 0, 0);
  }

  draw(trail: Trail): void {
    const { context, side } = this;
    context.clearRect(0, 0, side, side);
    if (this.points.width > 0) {
      context.imageSmoothingEnabled = false;
      context.drawImage(this.points, 0, 0, side, side);
    }

    // Each jump is cased in paper so the line stays readable across dense
    // parts of the map, then inked: newest in graphite, oldest in graphite soft.
    const jumps = trail.segments();
    context.lineCap = 'round';
    for (const jump of jumps) {
      const [x0, y0] = this.place(jump.from);
      const [x1, y1] = this.place(jump.to);
      const stroke = (colour: string, width: number): void => {
        context.strokeStyle = colour;
        context.lineWidth = width;
        context.beginPath();
        context.moveTo(x0, y0);
        context.lineTo(x1, y1);
        context.stroke();
      };
      stroke(COLOR.paper, CASING * this.line);
      stroke(mix(COLOR.graphite, COLOR.graphiteSoft, jump.age / jumps.length), this.line);
    }

    // The empty board, where every game starts.
    const [startX, startY] = this.inside(this.place(0));
    context.strokeStyle = COLOR.graphite;
    context.lineWidth = this.line;
    context.beginPath();
    context.arc(startX, startY, this.marker, 0, 2 * Math.PI);
    context.stroke();

    // The last rest: the only chalk on the map.
    const [nowX, nowY] = this.inside(this.place(trail.last));
    context.fillStyle = COLOR.chalk;
    context.beginPath();
    context.arc(nowX, nowY, this.marker, 0, 2 * Math.PI);
    context.fill();
  }

  private place(key: number): [number, number] {
    const { x, y } = mapAddress(key);
    return [((x + 0.5) / MAP_SIDE) * this.side, this.side - ((y + 0.5) / MAP_SIDE) * this.side];
  }

  // Keep a marker whole when its board sits at the edge of the map.
  private inside([x, y]: [number, number]): [number, number] {
    const reach = this.marker + this.line;
    const clamp = (v: number): number => Math.min(this.side - reach, Math.max(reach, v));
    return [clamp(x), clamp(y)];
  }
}
