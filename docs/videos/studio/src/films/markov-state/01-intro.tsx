// Chapter 1 of the Markov-state film, "What to remember": a game is a history
// that only grows; is what is in front of you enough? The plan of the film.
import {all, sequence} from '@canvas-commons/core';

import {LEFT, heading, text} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {enter, hidden, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, px} from '../../components/base/tokens';
import {standardWell} from '../../components/tetris/well';
import {CHAPTERS, chapter} from './film';
import {KEEP} from './data';
import {historyList} from './parts';

export default chapter(1, function* (view, voice) {
  const show = screens(view);

  // The title.
  const title = ['What does a perfect Tetris', 'player need to remember?'].map((words, i) => hidden(text({fontSize: TYPE.display, text: words, position: px(16, 7.4 + 2.2 * i)})));

  // "To play Tetris perfectly, what do you actually need to remember?"
  yield* voice.say('title');
  yield* show(title);
  yield* sequence(0.3, ...title.map(line => enter(line)));

  // A game is a history.
  const head = hidden(heading(CHAPTERS[0]!.title));
  const well = standardWell();
  view.add([head, well.node]);
  const list = historyList(KEEP, 13.6, 6.0);
  const more = hidden(text({fontSize: TYPE.large, text: '…', anchor: LEFT, position: px(13.6, 9.7)}));
  const thousand = hidden(text({text: 'After 1,000 pieces, 1,000 lines,', anchor: LEFT, position: px(13.6, 11.2)}));
  const longer = hidden(text({text: 'and the list only grows.', anchor: LEFT, position: px(13.6, 12.1)}));
  const named = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the history: every piece, and where it went', anchor: LEFT, position: px(13.6, 4.9)}));

  // "A game is a history: every piece that came, and where it went. After a
  // thousand pieces, that's a long list, and it only gets longer."
  yield* voice.say('history');
  yield* show([...list, more, thousand, longer, named]);
  yield* all(enter(head), to(well.node, 1, TIME.move), enter(named));
  yield* voice.at('every piece');
  for (const [i, step] of KEEP.entries()) {
    yield* all(well.place(step, TIME.quick, [i, -13]), enter(list[i]!));
  }
  yield* voice.at('thousand');
  yield* all(enter(more), enter(thousand));
  yield* voice.at('longer');
  yield* enter(longer);

  // Is the present enough?
  const enough = hidden(text({fontSize: TYPE.large, text: 'Is the board in front of you enough?', anchor: LEFT, position: px(13.6, 14.0)}));
  const markov = hidden(text({fontSize: TYPE.large, text: 'If it is, the game is Markov.', anchor: LEFT, position: px(13.6, 15.3)}));

  // "Does a perfect player need all of it? Or is what's in front of you
  // enough? When the present is enough, the game is called Markov."
  yield* voice.say('question');
  view.add([enough, markov]);
  yield* voice.at('in front');
  yield* all(...[...list, more, thousand, longer, named].map(node => to(node, STEP_BACK)), enter(enough));
  yield* voice.at('markov');
  yield* enter(markov);

  // The plan.
  const plan = ['1   Find exactly what to keep.', '2   Show that keeping less fails.', '3   Prove in Lean that remembering more never helps.'].map((words, i) =>
    hidden(text({fontSize: TYPE.large, text: words, anchor: LEFT, position: px(5, 7.2 + i * 1.9)})),
  );

  // "In this video, we'll find exactly what to keep, show that keeping less
  // fails, and prove in Lean that remembering more never helps."
  yield* voice.say('plan');
  yield* all(...[well.node, enough, markov].map(node => to(node, 0, TIME.move)));
  yield* show(plan);
  for (const [i, cue] of ['what to keep', 'keeping less', 'remembering more'].entries()) {
    yield* voice.at(cue);
    yield* enter(plan[i]!);
  }
});
