// Chapter 5 of the BoardSet film, "Pack small values into nibbles": 3 fits
// four bits; two values share a byte; the real encoder's record is 1D 20 33.
import {all} from '@canvas-commons/core';

import {LEFT, heading, text} from '../../components/base/base';
import {enter, hidden, note, to} from '../../components/base/motion';
import {STEP_BACK, TYPE, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {KEY, RECORD, SIZES} from './data';
import {caption, chips, hex} from './parts';

export default chapter(5, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[4]!.title));
  const nibble = chips([...KEY[0]!.toString(2).padStart(4, '0')], 9, 6.4, 0.9);
  const nibbleName = caption('3 in four bits: a nibble', 9, 7.6);
  const packed = chips([hex(RECORD[2]!)], 23, 6.4);
  const packedName = caption('both columns in one byte', 23, 7.6);
  const record = chips(RECORD.map(hex), 16, 10.0, 1.6);
  // Chips of width 1.6 sit 1.85 apart: the two header bytes centre on 15.075, the payload byte on 17.85.
  const parts = [caption('header', 15.075, 11.0), caption('payload', 17.85, 11.0)];
  const recordName = caption('the record from the real encoder', 16, 11.8);
  const sizes = [
    `${SIZES.record} bytes with nibbles`,
    `${SIZES.bytes} bytes with whole bytes`,
    `${SIZES.raw} bytes as a raw key`,
  ].map((words, i) => hidden(text({text: words, anchor: LEFT, position: px(12.4, 13.2 + i * 0.95)})));
  const only = hidden(text({fontSize: TYPE.small, text: 'Larger values need wider payloads; nibbles are used only when the record gets smaller.', position: px(16, 16.5)}));
  view.add([head, nibble.node, nibbleName, packed.node, packedName, record.node, ...parts, recordName, ...sizes, only]);

  // "We can go smaller here. The value three fits in four bits, called a
  // nibble. Pack both column values into one byte. The actual encoder chooses
  // two header bytes plus that one payload byte: three bytes total for this
  // example. Larger column values need wider payloads. Packing is chosen only
  // when the whole record gets smaller."
  yield* voice.say('pack');
  yield* enter(head);
  yield* voice.at('four bits');
  yield* all(enter(nibble.node), enter(nibbleName));
  yield* voice.at('pack both');
  yield* all(enter(packed.node), enter(packedName));
  yield* voice.at('actual encoder');
  // The one thing to notice here.
  note(4);
  yield* all(enter(record.node), ...parts.map(part => enter(part)), enter(recordName));
  yield* voice.at('three bytes');
  yield* all(...sizes.map(line => enter(line)));
  yield* voice.at('only when');
  yield* all(to(nibbleName, STEP_BACK), to(packedName, STEP_BACK), enter(only));
});
