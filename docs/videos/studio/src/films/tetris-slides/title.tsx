// Title slide: the name of the video, one line under it, and one picture
// that belongs to the subject.
import {Line} from '@canvas-commons/2d';
import {sequence} from '@canvas-commons/core';

import {text} from '../../components/base/base';
import {draw, enter, hidden, note, undrawn} from '../../components/base/motion';
import {land, pieceRow, raised} from '../../components/tetris/pieces';
import {COLOR, LINE, px, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';

export default slide(COLOR.sky, function* (view) {
  const title = hidden(text({fontSize: TYPE.display, text: 'A family that closes', position: px(16, 5.2)}));
  const sub = hidden(text({fontSize: TYPE.large, text: 'Every bag ends on a board where another can begin.', position: px(16, 7.5)}));
  const floor = undrawn((<Line points={[px(2.4, 14.2), px(29.6, 14.2)]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" />) as Line);
  const row = pieceRow(U, 0.6 * U);
  row.position(px(16, 14.2));
  const pieces = row.children().map(raised);
  const channel = hidden(text({fill: COLOR.second, text: 'The Art of Abstraction', position: px(16, 16.2)}));
  view.add([title, sub, row, floor, channel]);

  yield* enter(title);
  yield* enter(sub);
  yield* draw(floor);
  // The pieces come down from above, one after another, each with a note.
  yield* sequence(
    0.14,
    ...pieces.map((piece, i) =>
      (function* () {
        yield* land(piece);
        note(i, -13);
      })(),
    ),
  );
  yield* enter(channel);
});
