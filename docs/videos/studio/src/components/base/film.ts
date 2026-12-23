// A film: a script of chapters, each a list of spoken lines; the cue times of
// every line (how long it lasts, when each word starts); and the recorded
// lines. A chapter is one scene, timed to its lines (narration.ts).
//
// Each film keeps a film.ts of its own that gathers its recorded lines with a
// literal import.meta.glob, which Vite needs written out in the film's folder,
// and passes them here:
//
//   const audio = lineUrls(import.meta.glob<string>('./assets/audio/*.wav', {eager: true, query: '?url', import: 'default'}));
//   export const {CHAPTERS, chapter} = film(script, cues, audio);
import {makeScene2D, type Node, type View2D} from '@canvas-commons/2d';
import {all, type ThreadGenerator} from '@canvas-commons/core';

import {LEFT, text} from './base';
import {hidden, to} from './motion';
import {narration, type Cue, type Narration} from './narration';
import {COLOR, TIME, TYPE, px} from './tokens';

/** A film's script.json: its title, the voice that speaks it, and its chapters. */
export interface Script {
  film: string;
  voice: string;
  speed: number;
  chapters: {number: number; id: string; title: string; lines: {key: string; text: string}[]}[];
}

/** What `import.meta.glob('./assets/audio/*.wav', ...)` found, as a map from line key to URL. */
export const lineUrls = (found: Record<string, string>): Record<string, string> =>
  Object.fromEntries(Object.entries(found).map(([path, url]) => [path.slice(path.lastIndexOf('/') + 1, -'.wav'.length), url]));

/**
 * The film's chapters, and a way to make chapter `number` (from 1) a scene:
 * a ground, then the build, which must say every line of the chapter in order.
 *
 * `gain` is the voice's gain in dB. The synthesized scratch voice is quiet as
 * recorded; the engine mixes without a limiter, so this leaves headroom, and
 * the join sets the final level (tools/film.py).
 */
export function film(script: Script, cues: Record<string, Cue>, audio: Record<string, string>, {gain = 5.5, ground = COLOR.sky} = {}) {
  const chapter = (number: number, build: (view: View2D, voice: Narration) => ThreadGenerator) =>
    makeScene2D(function* (view) {
      const {id, lines} = script.chapters[number - 1]!;
      view.fill(ground);
      const voice = narration(id, {lines, cues, audio, gain});
      yield* build(view, voice);
      yield* voice.end();
    });
  return {CHAPTERS: script.chapters, chapter};
}

/**
 * One screen at a time. Each call fades out the nodes of the screen before
 * and adds the next screen's nodes, which start hidden. Call it once the
 * screen's line has begun, so the old screen stays until it is replaced.
 */
export function screens(view: Node): (nodes: Node[]) => ThreadGenerator {
  let shown: Node[] = [];
  return function* (nodes) {
    yield* all(...shown.map(node => to(node, 0, TIME.move)));
    shown.forEach(node => node.remove());
    shown = nodes;
    view.add(nodes);
  };
}

/** What a chart on this screen shows, written under the chapter's heading. It starts hidden. */
export function title(words: string): Node {
  return hidden(text({text: words, anchor: LEFT, position: px(3, 3.9)}));
}

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];

/** A date given as YYYY-MM-DD, written out: "4 December 2026". */
export function dated(iso: string): string {
  const [year, month, day] = iso.split('-').map(Number);
  return `${day} ${MONTHS[month! - 1]} ${year}`;
}

/** Where a chart's numbers come from and when they were measured, at the foot of the frame. It starts hidden. */
export function source(words: string): Node {
  return hidden(text({fill: COLOR.second, fontSize: TYPE.fine, text: words, anchor: LEFT, position: px(3, 17.1)}));
}
