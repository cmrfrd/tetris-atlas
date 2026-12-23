// Pause prompt: a question the viewer can try before the video answers it.
import {Line, Node, Rect} from '@canvas-commons/2d';
import {sequence} from '@canvas-commons/core';

import {box, faint, LEFT, text, tint} from '../../components/base/base';
import {enter, hidden, note} from '../../components/base/motion';
import {land, pieceRow, raised} from '../../components/tetris/pieces';
import {ACCENT, COLOR, HAIR, LINE, px, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';

const [COLS, ROWS] = [7, 4];

export default slide(COLOR.sky, function* (view) {
  const prompt = hidden(new Node({}));
  for (const x of [10.95, 11.7]) {
    const bar = box([0.5 * U, 1.6 * U], ACCENT.coral);
    bar.position(px(x, 2.6));
    prompt.add(bar);
  }
  prompt.add(text({fontSize: TYPE.title, text: 'Pause and try it', anchor: LEFT, position: px(12.75, 2.6)}));
  const question = hidden(text({fontSize: TYPE.large, text: 'One of each piece, 28 cells. Can they fill this rectangle?', position: px(16, 5.0)}));

  const [left, top] = [16 - COLS / 2, 7];
  const grid = hidden(new Node({}));
  grid.add(<Rect position={px(16, top + ROWS / 2)} size={[COLS * U, ROWS * U]} fill={tint(COLOR.sky)} />);
  for (let c = 1; c < COLS; c++) {
    grid.add(<Line points={[px(left + c, top), px(left + c, top + ROWS)]} stroke={faint(tint(COLOR.sky))} lineWidth={HAIR} />);
  }
  for (let r = 1; r < ROWS; r++) {
    grid.add(<Line points={[px(left, top + r), px(left + COLS, top + r)]} stroke={faint(tint(COLOR.sky))} lineWidth={HAIR} />);
  }
  grid.add(<Rect position={px(16, top + ROWS / 2)} size={[COLS * U, ROWS * U]} stroke={COLOR.ink} lineWidth={LINE} lineJoin="round" />);

  const row = pieceRow(0.85 * U, 0.75 * U);
  row.position(px(16, 14.9));
  const pieces = row.children().map(raised);
  view.add([prompt, question, grid, row]);

  yield* enter(prompt);
  yield* enter(question);
  yield* enter(grid);
  yield* sequence(
    0.12,
    ...pieces.map((piece, i) =>
      (function* () {
        yield* land(piece);
        note(i, -13);
      })(),
    ),
  );
});
