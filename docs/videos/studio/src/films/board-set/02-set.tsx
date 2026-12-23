// Chapter 2 of the BoardSet film, "The exact set contract": a key of forty
// bytes; a set says whether this exact key was stored before.
import {all} from '@canvas-commons/core';

import {LEFT, heading, plate, text, tint} from '../../components/base/base';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TYPE, U, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {KEY, SIZES} from './data';
import {caption, chips} from './parts';

export default chapter(2, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[1]!.title));
  const key = chips(KEY, 16, 5.6, 1.0);
  const size = caption(`10 integers × 4 bytes = ${SIZES.raw} bytes`, 16, 6.8);
  const question = hidden(text({fontSize: TYPE.large, text: 'Have we stored this exact key before?', position: px(16, 8.4)}));
  const row = (left: string, answer: string, y: number) => {
    const words = hidden(text({text: left, anchor: LEFT, position: px(6, y)}));
    const verdict = hidden(plate(answer, [5 * U, 1.1 * U], tint(COLOR.sky), {fontSize: TYPE.small}));
    verdict.position(px(23, y));
    return [words, verdict] as const;
  };
  const once = row('Insert this board once:', 'new', 10.2);
  const again = row('Insert the same board again:', 'duplicate', 11.7);
  const changed = row('Change even one cell:', 'a different key', 13.2);
  const contract = hidden(text({fontSize: TYPE.large, text: 'BoardSet keeps exactly this contract.', position: px(16, 15.4)}));
  view.add([head, key.node, size, question, ...once, ...again, ...changed, contract]);

  // "That gives us a key: ten column integers, forty bytes. A set answers one
  // question: have we stored this exact key before? Insert this board once:
  // new. Insert the same board again: duplicate. Change even one cell: a
  // different key. BoardSet implements this exact membership contract."
  yield* voice.say('set');
  yield* all(enter(head), enter(key.node));
  yield* voice.at('forty bytes');
  yield* enter(size);
  yield* voice.at('one question');
  yield* enter(question);
  for (const [i, [cue, pair]] of ([['once', once], ['again', again], ['change even', changed]] as const).entries()) {
    yield* voice.at(cue);
    yield* all(enter(pair[0]), enter(pair[1]));
  }
  yield* voice.at('boardset implements');
  // The one thing to notice here.
  note(4);
  yield* all(to(question, STEP_BACK), enter(contract));
});
