// Chapter 4 of the parity film, "Four n minus ten k": with n pieces placed and
// k rows cleared, the count is 4n − 10k. The opening checks it (3 pieces, 1
// row, 2 cells); factoring out 2 shows the evenness, and also that the
// formula alone allows every even number.
import {Node} from '@canvas-commons/2d';
import {all} from '@canvas-commons/core';

import {heading, text} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {TWOS} from './data';
import {expression} from './parts';

export default chapter(4, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[3]!.title));
  const show = screens(view);
  view.add(head);

  // What n and k count, and what each one is worth.
  const n = expression(['n', 'pieces placed'], 10, 5.4, TYPE.large);
  const k = expression(['k', 'rows cleared in total'], 22, 5.4, TYPE.large);
  const each = [['+4 for each', 10], ['−10 for each', 22]].map(([words, x]) => hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: words as string, position: px(x as number, 6.6)})));
  const cells = expression(['cells', '=', '4', '~n', '−', '10', '~k'], 16, 9.0);
  cells.parts.forEach(part => part.opacity(0));
  view.add([n.node, k.node, ...each, cells.node]);
  const show3 = (parts: Node[]) => all(...parts.map(part => to(part, 1)));

  // "We can say this more precisely. Say n pieces have been placed, and k rows have been cleared in total."
  yield* voice.say('setup');
  yield* enter(head);
  yield* voice.at('say n');
  yield* enter(n.node);
  yield* voice.at('and k');
  yield* enter(k.node);

  // "Each piece added four cells. Each row removed ten. Nothing else ever
  // happens. So the number of cells is exactly four times n, minus ten times k."
  yield* voice.say('build');
  cells.node.opacity(1);
  yield* voice.at('each piece');
  yield* enter(each[0]!);
  yield* voice.at('each row');
  yield* enter(each[1]!);
  yield* voice.at('so the number');
  yield* show3(cells.parts.slice(0, 2));
  yield* voice.at('four times n');
  yield* show3(cells.parts.slice(2, 4));
  yield* voice.at('minus ten');
  yield* show3(cells.parts.slice(4));

  // The opening as a check: three pieces, one row, two cells.
  const placed = TWOS.slice(0, 3);
  const rows = placed.reduce((sum, step) => sum + step.clears.length, 0);
  const left = 4 * placed.length - 10 * rows;
  if (left !== placed[2]!.count) throw new Error(`4 × ${placed.length} − 10 × ${rows} is ${left}, but the game left ${placed[2]!.count}`);
  const values = expression(['n', `= ${placed.length},`, 'k', `= ${rows}`], 16, 11.6, TYPE.large);
  const sum = expression([`4 × ${placed.length}`, '−', `10 × ${rows}`, '=', `${left}`], 16, 13.0, TYPE.large);
  sum.parts[4]!.opacity(0);

  // "Our little game placed three pieces and cleared one row. Four times three, minus ten, is two."
  yield* voice.say('example');
  yield* show([values.node, sum.node]);
  yield* all(to(each[0]!, 0), to(each[1]!, 0));
  yield* voice.at('three pieces');
  yield* enter(values.node);
  yield* voice.at('four times three');
  // The one thing to notice here.
  note(4);
  yield* enter(sum.node);
  yield* voice.at('is two');
  yield* to(sum.parts[4]!, 1);

  // k keeps growing, but each clear still takes an even ten.
  const notes = [
    expression(['k', 'is a running total'], 16, 11.4, TYPE.text).node,
    hidden(text({text: 'One piece clears at most 4 rows,', position: px(16, 12.4)})),
    hidden(text({text: 'but over a whole game there is no limit.', position: px(16, 13.4)})),
    hidden(text({text: 'Each clear still takes away 10, an even number.', position: px(16, 14.6)})),
  ];

  // "Notice that k is a running total. One piece can clear at most four rows
  // at once, but over a long game, k keeps growing. And the limit of four
  // changes nothing here, because each step is still even."
  yield* voice.say('total');
  yield* show(notes);
  yield* enter(notes[0]!);
  for (const [i, cue] of ['at most four', 'keeps growing', 'changes nothing'].entries()) {
    yield* voice.at(cue);
    yield* enter(notes[i + 1]!);
  }

  // Factoring out 2.
  const factored = expression(['cells', '=', '2', '(2', '~n', '−', '5', '~k', '~)'], 16, 9.0);
  const any = expression(['2', '~n', '− 5', '~k', 'can be any whole number,'], 16, 11.6, TYPE.text);
  const every = hidden(text({text: 'so this formula alone allows every even number.', position: px(16, 12.6)}));

  // "Pull out a two, and you can see the evenness inside the formula. But this
  // also tells us its limit: two n minus five k can equal any whole number at
  // all, so the formula allows every even number."
  yield* voice.say('factor');
  yield* show([factored.node, any.node, every]);
  yield* voice.at('pull out');
  yield* all(to(cells.node, 0, TIME.move), enter(factored.node));
  yield* voice.at('evenness');
  yield* factored.parts[2]!.scale(1.3, TIME.quick).to(1, TIME.quick);
  yield* voice.at('two n minus');
  yield* enter(any.node);
  yield* voice.at('allows every');
  yield* enter(every);

  // "To rule out anything more, we need a new idea."
  const idea = hidden(text({fontSize: TYPE.large, text: 'To rule out more, we need a new idea.', position: px(16, 14.8)}));
  yield* voice.say('needs');
  view.add(idea);
  yield* all(to(any.node, STEP_BACK), to(every, STEP_BACK));
  yield* voice.at('new idea');
  yield* enter(idea);
});
