// Chapter slide: where the video is in its sequence. On the other ground,
// because it steps out of the exploring.
import {all} from '@canvas-commons/core';

import {box, text} from '../../components/base/base';
import {enter, enterEach, hidden, note, to} from '../../components/base/motion';
import {ACCENT, COLOR, px, STEP_BACK, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';

const PARTS = 5;
const CURRENT = 2;

export default slide(COLOR.lilac, function* (view) {
  const part = hidden(text({fill: COLOR.second, fontSize: TYPE.large, text: `Part ${CURRENT}`, position: px(16, 5.6)}));
  const name = hidden(text({fontSize: TYPE.display, text: 'The bag', position: px(16, 7.7)}));
  const line = hidden(text({fontSize: TYPE.large, text: 'Seven pieces, each exactly once, in any order.', position: px(16, 10.1)}));
  const at = (i: number) => px(16 + (i - (PARTS + 1) / 2) * 1.6, 13.4);
  // Parts already done are filled. The current part starts empty and fills.
  const marks = Array.from({length: PARTS}, (_, k) => {
    const mark = hidden(box([0.9 * U, 0.9 * U], k + 1 < CURRENT ? ACCENT.violet : null));
    mark.position(at(k + 1));
    return mark;
  });
  const filled = hidden(box([0.9 * U, 0.9 * U], ACCENT.violet));
  filled.position(at(CURRENT));
  view.add([part, name, line, ...marks, filled]);

  yield* enter(part);
  yield* enter(name);
  yield* enter(line);
  yield* enterEach(marks, 0.08, STEP_BACK);
  note(2);
  yield* all(to(filled, 1), to(marks[CURRENT - 1]!, 0));
});
