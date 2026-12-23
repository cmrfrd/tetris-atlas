// Chapter 4 of the BoardSet film, "Recover boundaries with a width header":
// with the zeros gone, a width per column says where each value is. Three
// labelled rows: the payload, the widths, and the key they give back.
import {all} from '@canvas-commons/core';

import {LEFT, heading, text} from '../../components/base/base';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TYPE, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {KEY, WIDTHS} from './data';
import {caption, chips, hex} from './parts';

/** Rows of ten start with column 0 at this x; the row labels sit to their left. */
const ROW = 18;
const PITCH = 1.25;
const FIRST = ROW - 4.5 * PITCH;

export default chapter(4, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[3]!.title));
  const label = (words: string, y: number) => hidden(text({fill: COLOR.second, text: words, anchor: LEFT, position: px(3, y)}));
  const payloadName = label('payload', 6.2);
  // The payload is a stream of bytes, not one per column: it starts where the rows start.
  const payload = chips(KEY.filter(v => v).map(hex), FIRST + PITCH / 2, 6.2, 1.0);
  const which = hidden(text({fontSize: TYPE.large, text: 'Which column does each value belong to?', position: px(16, 8.0)}));
  const widthName = label('widths', 9.8);
  const widths = chips(WIDTHS, ROW, 9.8, 1.0);
  const zero = hidden(text({fontSize: TYPE.small, text: 'width 0: the column is 0', anchor: LEFT, position: px(FIRST - 0.5, 11.2)}));
  const read = hidden(text({fontSize: TYPE.small, text: 'otherwise: read that many units of the payload', anchor: LEFT, position: px(FIRST - 0.5, 12.0)}));
  const keyName = label('key', 14.0);
  const back = chips(KEY, ROW, 14.0, 1.0);
  const backName = caption('the whole key again, empty columns too', ROW, 15.2);
  view.add([head, payloadName, payload.node, which, widthName, widths.node, zero, read, keyName, back.node, backName]);

  // "But removing bytes creates a problem: how do we know which column each
  // value belongs to? Store a width for every column. Width zero means
  // reconstruct zero. Otherwise, read that many units. The width header and
  // the payload together reconstruct the original key, including its empty
  // columns."
  yield* voice.say('header');
  yield* all(enter(head), enter(payloadName), enter(payload.node));
  yield* voice.at('which column');
  yield* enter(which);
  yield* voice.at('store a width');
  yield* all(to(which, STEP_BACK), enter(widthName), enter(widths.node));
  yield* voice.at('width zero');
  yield* enter(zero);
  yield* voice.at('otherwise');
  yield* enter(read);
  yield* voice.at('together');
  // The one thing to notice here.
  note(4);
  yield* all(enter(keyName), enter(back.node), enter(backName));
});
