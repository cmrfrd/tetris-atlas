// Motion for every video: one easing, a short table of durations (TIME in
// the tokens), a soft pitched note, and the few moves the slides use.
import {type Curve, type Node} from '@canvas-commons/2d';
import {all, delay, easeInOutCubic, sequence, sound, type ThreadGenerator} from '@canvas-commons/core';

import noteUrl from './assets/sfx/note.wav';
import {SCALE, SLIDE, TIME} from './tokens';

export const ease = easeInOutCubic;

/** A soft pitched note. Steps climb a pentatonic scale, octave after octave. */
export function note(step: number, gain = -11, octave = 0): void {
  const degrees = SCALE.length - 1;
  const cents = SCALE[step % degrees]! + 1200 * (octave + Math.floor(step / degrees));
  sound(noteUrl).gain(gain).detune(cents).play();
}

/** Start a node out of sight; `enter` brings it in. */
export function hidden<T extends Node>(node: T): T {
  node.opacity(0);
  return node;
}

/** The base entrance: fade in with a small slide. */
export function* enter(node: Node, level = 1): ThreadGenerator {
  const y = node.y();
  node.y(y + SLIDE);
  yield* all(node.opacity(level, TIME.move, ease), node.y(y, TIME.move, ease));
}

/** Several entrances, one starting shortly after another. */
export function* enterEach(nodes: Node[], gap = 0.08, level = 1): ThreadGenerator {
  yield* sequence(gap, ...nodes.map(node => enter(node, level)));
}

/** Change how strongly something shows: 1 for the focus, STEP_BACK for the rest. */
export function* to(node: Node, level: number, time: number = TIME.quick): ThreadGenerator {
  yield* node.opacity(level, time, ease);
}

/**
 * Start a line undrawn; `draw` draws it on. A line of zero length with
 * round ends still shows a dot, so it is also made invisible until drawn.
 */
export function undrawn<T extends Curve>(curve: T): T {
  curve.end(0);
  curve.opacity(0);
  return curve;
}
export function* draw(curve: Curve, time: number = TIME.move): ThreadGenerator {
  curve.opacity(1);
  yield* curve.end(1, time, ease);
}

/** The same for an arrow from the base kit: the shaft draws, then the head appears. */
export function undrawnArrow<T extends Node>(arrow: T): T {
  const [shaft, head] = arrow.children() as [Curve, Node];
  undrawn(shaft);
  head.opacity(0);
  return arrow;
}
export function* drawArrow(arrow: Node, time: number = TIME.move): ThreadGenerator {
  const [shaft, head] = arrow.children() as [Curve, Node];
  yield* all(draw(shaft, time), delay(time * 0.6, head.opacity(1, time * 0.4, ease)));
}
