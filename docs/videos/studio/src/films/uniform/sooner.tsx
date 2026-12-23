// Slide 5, "Sooner or later": the probability step. The paper's Theorem 2 and
// the first lines of its proof, cut from the real page 6, with "with
// probability one" marked; then why it is so, as one bound; then what it gives:
// with probability 1 the losing run arrives. Not every game ends: the paper's
// own example is a game of O pieces only.
import {Img, Node} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {LEFT, commas, formula, heading, text} from '../../components/base/base';
import {draw, enter, hidden, note, to} from '../../components/base/motion';
import {chapter} from './film';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {NUMBERS, PAGES} from './data';
import {highlight, paperFrame} from './parts';
import theorem from './assets/paper/theorem-2.png';

const key = String.raw`k\text{ is the length of the run; }m\text{ counts blocks of }k\text{ draws, each a fresh chance}`;
const wait = String.raw`\Pr\bigl[\,\text{the run is missing from the first } m k \text{ pieces}\,\bigr] \;\le\; \bigl(1 - 7^{-k}\bigr)^{m} \;\longrightarrow\; 0`;

/** The cut of page 6, at three pixels to the point: its middle, in units. */
const CUT = {x: 11.8, y: 7.0};
/** The column beside it: the run the paper uses. */
const BESIDE = 25.3;

export default chapter(5, function* (view, voice) {
  view.fill(COLOR.lilac);
  const {theorem2} = PAGES;
  const head = hidden(heading('Sooner or later'));
  const lines = new Node({});
  lines.add(<Img src={theorem} size={[theorem2.width, theorem2.height]} />);
  // "with proba-" and "bility one,": the phrase runs over a line end, so its band is in two parts.
  const bands = theorem2.probabilityOne.map(([left, right, top, bottom]) => highlight([left, right], (top + bottom) / 2 - theorem2.height / 2, bottom - top - 4, theorem2.width));
  lines.add(bands);
  const cut = hidden(paperFrame([theorem2.width, theorem2.height], lines));
  cut.position(px(CUT.x, CUT.y));
  const under = CUT.y + theorem2.height / U / 2;
  const where = hidden(text({fontSize: TYPE.fine, fill: COLOR.second, text: `page ${theorem2.page} of the preprint: Theorem 2`, anchor: LEFT, position: px(CUT.x - theorem2.width / U / 2, under + 0.55)}));

  const run = hidden(new Node({}));
  run.add([
    text({fontSize: TYPE.small, fill: COLOR.second, text: 'the paper’s run', position: px(BESIDE, CUT.y - 1.5)}),
    text({fontSize: TYPE.large, text: commas(NUMBERS.fromAnyBoard), position: px(BESIDE, CUT.y - 0.3)}),
    text({fontSize: TYPE.small, text: 'pieces, S and Z in turn:', position: px(BESIDE, CUT.y + 0.8)}),
    text({fontSize: TYPE.small, text: 'lost from any board', position: px(BESIDE, CUT.y + 1.6)}),
  ]);

  const bound = hidden(new Node({}));
  const explanation = hidden(formula(key, TYPE.small, px(16, 12.75), COLOR.second));
  bound.add([formula(wait, 40, px(16, 11.5)), explanation]);
  const SO = 'With probability 1 the losing run arrives, and the game ends.';
  const so = hidden(text({text: SO, position: px(16, 14.5)}));
  const BUT = 'Not every game: dealt only O pieces, play can go on for ever.';
  const but = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: BUT, position: px(16, 15.8)}));
  view.add([head, cut, where, run, bound, so, but]);

  yield* voice.say('probability');
  yield* all(enter(head), enter(cut), enter(where));
  yield* waitFor(TIME.slow);
  // The one sound: the phrase the whole step rests on.
  note(2, -21);
  yield* draw(bands[0]!, TIME.quick);
  yield* draw(bands[1]!, TIME.quick);
  // Time to read the theorem and the sentence the mark is in.

  yield* voice.say('any_board');
  yield* enter(run);

  yield* voice.say('blocks');
  yield* all(to(cut, STEP_BACK), to(where, STEP_BACK), to(run, STEP_BACK), enter(bound));
  yield* voice.at('Each new block');
  yield* enter(explanation);
  yield* voice.say('zero');
  yield* all(to(bound, STEP_BACK), enter(so));
  yield* voice.say('exception');
  yield* enter(but);
});
