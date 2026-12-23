import {makeScene2D, type View2D} from '@canvas-commons/2d';
import {waitFor, type ThreadGenerator} from '@canvas-commons/core';

import {TIME} from './tokens';

/** How long a slide holds its finished state. */
export const HOLD = 1.5;

/**
 * A slide: a ground, a build, and a hold. The build brings each part in
 * when the narration would reach it.
 */
export const slide = (ground: string, build: (view: View2D) => ThreadGenerator) =>
  makeScene2D(function* (view) {
    view.fill(ground);
    yield* waitFor(TIME.quick);
    yield* build(view);
    yield* waitFor(HOLD);
  });
