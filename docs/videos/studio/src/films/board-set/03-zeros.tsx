// Chapter 3 of the BoardSet film, "Omit leading zero bytes": a column of 3 is
// stored as the bytes 03 00 00 00; the zeros need not be kept.
import {all, sequence} from '@canvas-commons/core';

import {heading, text} from '../../components/base/base';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, DASH, STEP_BACK, TIME, TYPE, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {KEY, SIZES} from './data';
import {caption, chips, hex} from './parts';

export default chapter(3, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[2]!.title));
  const memory = hidden(text({fontSize: TYPE.large, text: `Many ${SIZES.raw}-byte keys cost memory.`, position: px(16, 5.6)}));
  const three = chips([KEY[0]!, 0, 0, 0].map(hex), 16, 8.9, 1.6);
  const threeName = caption('column 0, value 3: its four bytes, lowest first', 16, 7.6);
  const lead = caption('the leading zero bytes need not be stored', 16, 10.2);
  const empty = chips([0, 0, 0, 0].map(hex), 16, 13.6, 1.6);
  const emptyName = caption('an empty column: every byte can go', 16, 12.3);
  view.add([head, memory, three.node, threeName, lead, empty.node, emptyName]);
  const drop = (boxes: typeof three.boxes, labels: typeof three.labels) =>
    // A byte that need not be stored becomes an empty slot: dashed outline, no fill (the brief's mark).
    sequence(0.1, ...boxes.map(box => all((function* () { box.lineDash(DASH); })(), box.fill(`${COLOR.sky}00`, TIME.quick))));

  // "Why a special implementation? Storing many forty byte keys costs memory.
  // Look at one column: its value is three, but its four bytes are three,
  // zero, zero, zero. Those leading zeros need not be stored. For an entirely
  // empty column, we can omit every payload byte."
  yield* voice.say('zeros');
  yield* enter(head);
  yield* voice.at('costs memory');
  yield* enter(memory);
  yield* voice.at('four bytes');
  yield* all(enter(three.node), enter(threeName));
  yield* voice.at('leading zeros');
  // The one thing to notice here.
  note(4);
  yield* all(drop(three.boxes.slice(1), three.labels.slice(1)), enter(lead));
  yield* voice.at('entirely empty');
  yield* all(enter(empty.node), enter(emptyName));
  yield* drop(empty.boxes, empty.labels);
});
