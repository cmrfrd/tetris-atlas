// One number, given the whole frame. It counts down from where the search
// began to where it ended: a small flash of play, kept for a reveal.
import {createSignal} from '@canvas-commons/core';

import {commas, text} from '../../components/base/base';
import {ease, enter, hidden, note} from '../../components/base/motion';
import {COLOR, px, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';
// The seven-bag film's numbers, as src/films/seven-bag/tools/check.py wrote them.
import {CERTIFICATE, RECORD, STAGES} from '../seven-bag/data';

const [START, END] = [STAGES[0]!, CERTIFICATE.family];

export default slide(COLOR.sky, function* (view) {
  const boards = createSignal(START);
  const number = hidden(text({fontSize: 3.8 * U, text: () => commas(Math.round(boards())), position: px(16, 7.7)}));
  const caption = hidden(text({fontSize: TYPE.large, text: 'boards in the family', position: px(16, 11.0)}));
  const sub = hidden(text({fill: COLOR.second, text: `left from ${commas(START)} after the search`, position: px(16, 12.4)}));
  view.add([number, caption, sub]);

  yield* enter(number);
  yield* boards(END, 2.2, ease);
  [0, 2, 4].forEach(step => note(step, -13));
  yield* enter(caption);
  yield* enter(sub);
});
