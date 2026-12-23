// Chapter 9 of the BoardSet film, "The complete mental model": a directory
// finds candidates, lossless records decide equality; four-byte slots; the
// cost of compression; and what the key leaves out.
import {all} from '@canvas-commons/core';

import {heading, plate, text, tint} from '../../components/base/base';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, TIME, TYPE, U, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {ARCHIVE, SLOT} from './data';

export default chapter(9, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[8]!.title));
  const job = (title: string, words: string, x: number) => {
    const node = hidden(plate(title, [11 * U, 1.4 * U], tint(COLOR.sky)));
    node.position(px(x, 6.4));
    const under = hidden(text({fontSize: TYPE.small, text: words, position: px(x, 7.8)}));
    return [node, under] as const;
  };
  const directory = job('the directory finds candidates', `common slots: ${SLOT.bytes} bytes each`, 9.6);
  const records = job('the records decide equality', 'lossless: decode and compare', 22.4);
  const cost = hidden(text({text: 'Compression saves space; it costs encoding, decoding and probing.', position: px(16, 10.4)}));
  const bag = hidden(plate('the bag is outside the key: board membership, not a game state or a policy', [27 * U, 1.3 * U], null, {open: true, fontSize: TYPE.small}));
  bag.position(px(16, 12.6));
  const source = hidden(text({fontSize: TYPE.fine, fill: COLOR.second, text: `BoardSet is archived research, not part of main: branch ${ARCHIVE.branch}, commit ${ARCHIVE.commit.slice(0, 8)}.`, position: px(16, 16.8)}));
  view.add([head, ...directory, ...records, cost, bag, source]);

  // "So BoardSet separates two jobs: a compact directory finds candidates;
  // lossless records establish exact equality. Common directory slots use
  // four bytes, separately from record storage. Compression saves space at
  // the cost of encoding, decoding, and probing. Bag state is outside the
  // key: this is a board membership structure, not a complete game state or
  // move policy."
  yield* voice.say('recap');
  yield* enter(head);
  yield* voice.at('two jobs');
  yield* enter(directory[0]);
  yield* voice.at('lossless records');
  yield* enter(records[0]);
  yield* voice.at('four bytes');
  yield* all(enter(directory[1]), enter(records[1]));
  yield* voice.at('compression');
  yield* enter(cost);
  yield* voice.at('bag state');
  // The one thing to notice here.
  note(4);
  yield* all(enter(bag), enter(source));
  yield* voice.at(1, 0);
  yield* all(...[head, ...directory, ...records, cost, bag, source].map(node => to(node, 0, TIME.slow)));
});
