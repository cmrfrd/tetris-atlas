// Many straight strokes drawn as one node. A tree with thousands of
// branches would be thousands of nodes otherwise.
import {Node, type NodeProps} from '@canvas-commons/2d';
import {BBox, createSignal} from '@canvas-commons/core';

export interface StrokesProps extends NodeProps {
  /** x1, y1, x2, y2 for each stroke, in order. */
  segments: number[];
  stroke: string;
  /** A fixed weight, or a function of the moment (to hold a weight on screen while the camera moves). */
  lineWidth: number | (() => number);
}

export class Strokes extends Node {
  /** The share of the strokes drawn so far, in order: 0 to 1. */
  public readonly progress = createSignal(1);
  private readonly segments: number[];
  private readonly stroke: string;
  private readonly lineWidth: number | (() => number);
  private weight(): number {
    return typeof this.lineWidth === 'function' ? this.lineWidth() : this.lineWidth;
  }

  public constructor({segments, stroke, lineWidth, ...rest}: StrokesProps) {
    super(rest);
    this.segments = segments;
    this.stroke = stroke;
    this.lineWidth = lineWidth;
  }

  /**
   * The area the strokes cover. The engine draws a faded group through an
   * off-screen canvas of this size, so without it the strokes are cut off.
   */
  protected override getCacheBBox(): BBox {
    let [left, top, right, bottom] = [Infinity, Infinity, -Infinity, -Infinity];
    for (let i = 0; i < this.segments.length; i += 2) {
      left = Math.min(left, this.segments[i]!);
      right = Math.max(right, this.segments[i]!);
      top = Math.min(top, this.segments[i + 1]!);
      bottom = Math.max(bottom, this.segments[i + 1]!);
    }
    const pad = this.weight();
    return new BBox(left - pad, top - pad, right - left + 2 * pad, bottom - top + 2 * pad);
  }

  protected override draw(context: CanvasRenderingContext2D): void {
    const total = this.segments.length / 4;
    const shown = Math.max(0, Math.min(1, this.progress())) * total;
    const whole = Math.floor(shown);
    const part = shown - whole;
    const s = this.segments;
    context.beginPath();
    for (let i = 0; i < whole; i++) {
      context.moveTo(s[4 * i]!, s[4 * i + 1]!);
      context.lineTo(s[4 * i + 2]!, s[4 * i + 3]!);
    }
    if (part > 0 && whole < total) {
      const [x1, y1, x2, y2] = [s[4 * whole]!, s[4 * whole + 1]!, s[4 * whole + 2]!, s[4 * whole + 3]!];
      context.moveTo(x1, y1);
      context.lineTo(x1 + (x2 - x1) * part, y1 + (y2 - y1) * part);
    }
    context.strokeStyle = this.stroke;
    context.lineWidth = this.weight();
    context.lineCap = 'round';
    context.stroke();
    super.draw(context);
  }
}
