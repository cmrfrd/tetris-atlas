// Chapter 6 of the BoardSet film, "Index records with a hash directory":
// records are appended to an arena; a directory of four-byte slots (a tag and
// an offset) leads a query to a candidate record.
import {Rect} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {arrow, heading, mono, plate, text, tint} from '../../components/base/base';
import {drawArrow, enter, hidden, note, to, undrawnArrow} from '../../components/base/motion';
import {COLOR, LINE, RADIUS, TIME, TYPE, U, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {RECORD, SLOT} from './data';
import {caption, hex} from './parts';

export default chapter(6, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[5]!.title));
  // The arena: records one after another. The first is the example's; the others stand for any records.
  const widths = [RECORD.length, 5, 3, 6, 4, 2];
  let x = 4;
  const records = widths.map((width, i) => {
    const node = hidden((<Rect size={[width * 0.9 * U, 1.0 * U]} radius={RADIUS} fill={i === 0 ? tint(COLOR.sky) : `${COLOR.sky}00`} stroke={COLOR.ink} lineWidth={LINE} position={px(x + (width * 0.9) / 2, 6.4)} />) as Rect);
    x += width * 0.9 + 0.2;
    return node;
  });
  const bytes = hidden(text({...mono, fontSize: TYPE.small, text: RECORD.map(hex).join(' '), position: px(4 + (RECORD.length * 0.9) / 2, 6.4)}));
  const arenaName = caption('the arena: each encoded board appended to one byte buffer', 16, 7.6);
  // Right of centre, clear of the offset arrow that runs from the slot up to the first record.
  const slow = hidden(text({text: 'Scanning every record would be slow.', position: px(24, 9.0)}));
  const slots = Array.from({length: 6}, (_, i) => {
    const node = hidden(plate(i === 2 ? 'tag  •  offset' : '', [5.2 * U, 0.8 * U], i === 2 ? tint(COLOR.sky) : null, {fontSize: TYPE.small}));
    node.position(px(22, 10.4 + i * 0.95));
    return node;
  });
  const dirName = caption(`the directory: slots of ${SLOT.bytes} bytes, a ${SLOT.tagBits}-bit tag and a ${SLOT.offsetBits}-bit offset`, 16, 16.4);
  const query = hidden(plate('hash(query)', [5 * U, 1.1 * U], null, {fontSize: TYPE.small}));
  query.position(px(9, 12.3));
  const toSlot = undrawnArrow(arrow(px(11.7, 12.3), px(19.2, 12.3)));
  const toRecord = undrawnArrow(arrow(px(19.2, 12.0), px(5.4, 7.1)));

  // "Now we can store boards compactly. Append each encoded board to a byte
  // buffer: the arena. But scanning every record would make membership slow.
  // Add a hash directory. Hash the query to choose a starting slot. That slot
  // stores a short tag and a byte offset pointing to a candidate record."
  yield* voice.say('address');
  view.add([head, ...records, bytes, arenaName, slow, ...slots, dirName, query, toSlot, toRecord]);
  yield* enter(head);
  yield* voice.at('append');
  yield* all(sequence(0.12, ...records.map(record => to(record, 1, TIME.quick))), enter(bytes), enter(arenaName));
  yield* voice.at('scanning');
  yield* enter(slow);
  yield* voice.at('hash directory');
  yield* all(sequence(0.06, ...slots.map(slot => enter(slot))), enter(dirName));
  yield* voice.at('starting slot');
  yield* enter(query);
  yield* drawArrow(toSlot, TIME.quick);
  yield* voice.at('short tag');
  // The one thing to notice here.
  note(4);
  yield* drawArrow(toRecord);
});
