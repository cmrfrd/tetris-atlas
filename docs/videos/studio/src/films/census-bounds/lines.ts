// A chapter of the census film as a list of beats: on a line, its words (on
// the left), the cue to show them at, and what changes on the number line and
// the row chart. Chapters 3 and 4 are mostly such beats, so they share this.
import {type Node} from '@canvas-commons/2d';
import {all, type ThreadGenerator} from '@canvas-commons/core';

import {LEFT, text} from '../../components/base/base';
import {enter, hidden, note, to} from '../../components/base/motion';
import {STEP_BACK, TYPE, px} from '../../components/base/tokens';
import {type Narration} from '../../components/base/narration';

export interface Beat {
  /** The line, and the word to show this beat's words at. */
  key: string;
  at: string;
  /** One or two short lines of words for the left of the frame. */
  words: string[];
  /** What changes when the words appear: a bound moves, the chart changes. */
  change?: () => ThreadGenerator;
  /** A later word in the same line, and what happens then. */
  then?: [string, () => ThreadGenerator][];
}

/** Say each beat's line and show its words on the left, under the earlier ones stepped back; a new line clears the words. */
export function* beats(view: Node, voice: Narration, list: Beat[], top = 8.0): ThreadGenerator {
  let shown: Node[] = [];
  let y = top;
  let current = '';
  for (const [i, beat] of list.entries()) {
    if (beat.key !== current) {
      current = beat.key;
      yield* voice.say(beat.key);
      if (y > 13.5) {
        yield* all(...shown.map(node => to(node, 0)));
        shown.forEach(node => node.remove());
        shown = [];
        y = top;
      }
    }
    const lines = beat.words.map((words, k) => hidden(text({fontSize: TYPE.small, text: words, anchor: LEFT, position: px(3, y + k * 0.8)})));
    view.add(lines);
    yield* voice.at(beat.at);
    note(i % 6);
    yield* all(...shown.map(node => to(node, STEP_BACK)), ...lines.map(line => enter(line)), ...(beat.change ? [beat.change()] : []));
    shown.push(...lines);
    y += beat.words.length * 0.8 + 0.5;
    for (const [word, act] of beat.then ?? []) {
      yield* voice.at(word);
      yield* act();
    }
  }
}
