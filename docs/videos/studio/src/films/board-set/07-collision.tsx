// Chapter 7 of the BoardSet film, "Resolve collisions by exact comparison": a
// tag mismatch skips; a tag match is decoded and compared column by column;
// only a whole match is present, and an empty slot is absent. An
// illustration of the rule, not a replay of the engine.
import {all} from '@canvas-commons/core';

import {LEFT, heading, plate, text, tint} from '../../components/base/base';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, DASH, STEP_BACK, TYPE, U, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {KEY} from './data';
import {chips} from './parts';

/** The two boards line up column under column, with their names to the left. */
const ROW = 18;

export default chapter(7, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[6]!.title));
  const notIdentity = hidden(text({fontSize: TYPE.large, text: 'A hash is not identity.', position: px(16, 5.4)}));
  const label = (words: string, y: number) => hidden(text({fill: COLOR.second, text: words, anchor: LEFT, position: px(3, y)}));
  const queryName = label('the query', 7.2);
  const query = chips(KEY, ROW, 7.2, 1.0);
  const otherName = label("slot 2's board", 8.6);
  const other = chips([3, 1, 0, 0, 0, 0, 0, 0, 0, 0], ROW, 8.6, 1.0);
  other.boxes[1]!.lineDash(DASH);
  const verdicts = [
    ['slot 1: another tag', 'skip'],
    ['slot 2: the same tag; decode and compare', 'one cell differs: go on'],
    ['slot 3: empty', 'absent'],
  ].map(([where, what], i) => {
    const words = hidden(text({text: where!, anchor: LEFT, position: px(3, 10.8 + i * 1.5)}));
    const verdict = hidden(plate(what!, [8 * U, 1.1 * U], tint(COLOR.sky), {fontSize: TYPE.small}));
    verdict.position(px(24.6, 10.8 + i * 1.5));
    return [words, verdict] as const;
  });
  const rule = hidden(text({text: 'Only a complete match means present.', position: px(16, 15.6)}));
  const aside = hidden(text({fontSize: TYPE.fine, fill: COLOR.second, text: 'An illustration of the rule, not a replay of the engine.', position: px(16, 16.6)}));
  view.add([head, notIdentity, queryName, query.node, otherName, other.node, ...verdicts.flat(), rule, aside]);

  // "A hash is not identity. Two different boards can reach the same slot, or
  // have the same tag. A tag mismatch skips the candidate. A tag match follows
  // its offset and compares decoded columns. Here one cell differs, so
  // continue to the next slot. Only a complete match means present. Reaching
  // an empty slot means absent."
  yield* voice.say('collision');
  yield* all(enter(head), enter(notIdentity));
  yield* voice.at('two different');
  yield* all(enter(queryName), enter(query.node), enter(aside));
  yield* voice.at('tag mismatch');
  yield* all(enter(verdicts[0]![0]), enter(verdicts[0]![1]));
  yield* voice.at('tag match');
  yield* all(enter(verdicts[1]![0]), enter(otherName), enter(other.node));
  yield* voice.at('one cell differs');
  yield* enter(verdicts[1]![1]);
  yield* voice.at('complete match');
  // The one thing to notice here.
  note(4);
  yield* enter(rule);
  yield* voice.at('empty slot');
  yield* all(to(notIdentity, STEP_BACK), enter(verdicts[2]![0]), enter(verdicts[2]![1]));
});
