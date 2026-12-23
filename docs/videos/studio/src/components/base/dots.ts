// Many dots drawn as one node: a cluster of thousands of nodes would be
// thousands of nodes otherwise.
import {Node, type NodeProps} from '@canvas-commons/2d';
import {BBox, createSignal} from '@canvas-commons/core';

export interface DotsProps extends NodeProps {
  /** x, y for each dot, in order. */
  points: number[];
  /** A fixed radius, or a function of the moment (to hold a size on screen while the camera moves). */
  radius: number | (() => number);
  fill: string;
}

export class Dots extends Node {
  /** The share of the dots drawn so far, in order: 0 to 1. */
  public readonly progress = createSignal(1);
  /**
   * How strongly the dots are drawn, 0 to 1. Use this, not opacity, when the
   * camera is far in: the engine draws a faded node through an off-screen
   * canvas the size of the node on screen, which would be enormous.
   */
  public readonly strength = createSignal(1);
  private readonly points: number[];
  private readonly radius: number | (() => number);
  private size(): number {
    return typeof this.radius === 'function' ? this.radius() : this.radius;
  }
  private readonly fill: string;

  public constructor({points, radius, fill, ...rest}: DotsProps) {
    super(rest);
    this.points = points;
    this.radius = radius;
    this.fill = fill;
  }

  protected override getCacheBBox(): BBox {
    let [left, top, right, bottom] = [Infinity, Infinity, -Infinity, -Infinity];
    for (let i = 0; i < this.points.length; i += 2) {
      left = Math.min(left, this.points[i]!);
      right = Math.max(right, this.points[i]!);
      top = Math.min(top, this.points[i + 1]!);
      bottom = Math.max(bottom, this.points[i + 1]!);
    }
    const pad = this.size();
    return new BBox(left - pad, top - pad, right - left + 2 * pad, bottom - top + 2 * pad);
  }

  protected override draw(context: CanvasRenderingContext2D): void {
    const strength = Math.max(0, Math.min(1, this.strength()));
    const shown = Math.floor(Math.max(0, Math.min(1, this.progress())) * (this.points.length / 2));
    if (strength > 0 && shown > 0) {
      const p = this.points;
      const r = this.size();
      context.save();
      context.globalAlpha *= strength;
      context.beginPath();
      for (let i = 0; i < shown; i++) {
        context.moveTo(p[2 * i]! + r, p[2 * i + 1]!);
        context.arc(p[2 * i]!, p[2 * i + 1]!, r, 0, 2 * Math.PI);
      }
      context.fillStyle = this.fill;
      context.fill();
      context.restore();
    }
    super.draw(context);
  }
}
