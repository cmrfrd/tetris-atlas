// Chapter 4 of the Markov-state film, "Why the bag matters": the two games of
// board_alone_insufficient build the same eight cells, but only the first can
// still draw an I. The board alone is not enough; the bag's seven bits are.
import {Circle, Node} from '@canvas-commons/2d';
import {all} from '@canvas-commons/core';

import {heading, text} from '../../components/base/base';
import {codePanel} from '../../components/base/code';
import {screens} from '../../components/base/film';
import {enter, enterEach, hidden, note, to} from '../../components/base/motion';
import {COLOR, LINE, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {BAG, bagAbove, playedFrom} from '../../components/tetris/pieces';
import {type Step} from '../../components/tetris/replay';
import {Well} from '../../components/tetris/well';
import {CHAPTERS, chapter} from './film';
import {BAG_ONE, BAG_TWO, GAME_ONE, GAME_TWO, STATEMENTS} from './data';
import {LEAN} from './parts';

/** A small well for one game, its floor's left end at (x, y) in units. It starts hidden. */
function gameWell(x: number, y: number): Well {
  const well = new Well(6, 0.55 * U);
  well.node.position(px(x, y));
  hidden(well.node);
  return well;
}

const same = (a: Step[], b: Step[]) => {
  const cells = (steps: Step[]) => steps.flatMap(step => step.cells.map(([c, r]) => `${c},${r}`)).sort().join(' ');
  return cells(a) === cells(b);
};

export default chapter(4, function* (view, voice) {
  if (!same(GAME_ONE, GAME_TWO)) throw new Error('the two games should build the same board');
  const head = hidden(heading(CHAPTERS[3]!.title));
  const show = screens(view);
  const [one, two] = [gameWell(5, 11.4), gameWell(19, 11.4)];
  const names = [['game one', 7.75], ['game two', 21.75]].map(([words, x]) => hidden(text({text: words as string, position: px(x as number, 5.7)})));
  const plays = [['upright J in the corner, then upright L', 7.75], ['flat I, then O on top', 21.75]].map(([words, x]) => hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: words as string, position: px(x as number, 12.3)})));
  // Each game's bag sits above its well.
  const bags = [bagAbove(playedFrom(BAG_ONE), 7.75, 7.15), bagAbove(playedFrom(BAG_TWO), 21.75, 7.15)];
  view.add([head, one.node, two.node, ...names, ...plays, ...bags]);
  bags.forEach(b => b.opacity(0));

  // "Could we keep just the board, and forget the bag? Here are two short games that say no."
  const question = hidden(text({fontSize: TYPE.large, text: 'Keep just the board, and forget the bag?', position: px(16, 4.2)}));
  yield* voice.say('only_board');
  yield* show([question]);
  yield* enter(head);
  yield* voice.at('just the board');
  yield* enter(question);
  yield* voice.at('two short games');
  yield* all(to(one.node, 1, TIME.move), to(two.node, 1, TIME.move), enterEach(names, 0.2));

  // "Game one plays an upright J in the corner, then an upright L beside it."
  yield* voice.say('game1');
  yield* voice.at('upright J');
  yield* all(one.place(GAME_ONE[0]!, undefined, 2), enter(plays[0]!));
  yield* voice.at('upright L');
  yield* one.place(GAME_ONE[1]!, undefined, 3);

  // "Game two plays a flat I, then an O on top."
  yield* voice.say('game2');
  yield* voice.at('flat');
  yield* all(two.place(GAME_TWO[0]!, undefined, 2), enter(plays[1]!));
  yield* voice.at('on top');
  yield* two.place(GAME_TWO[1]!, undefined, 3);

  // The same board.
  const equal = hidden(text({fontSize: TYPE.display, text: '=', position: px(14.75, 9.8)}));
  const eight = hidden(text({text: 'Eight cells, the same heights, no holes, two moves each.', position: px(14.75, 15.4)}));

  // "The boards are identical. Eight cells, the same heights, no holes. Both games are two moves long."
  yield* voice.say('same');
  yield* show([equal, eight, question]);
  yield* voice.at('identical');
  note(4);
  yield* enter(equal);
  yield* voice.at('eight cells');
  yield* enter(eight);

  // Different bags.
  const iAt = BAG.indexOf('I');
  const ring = (bag: Node) => {
    const [x, y] = [bag.position().x + bag.children()[iAt]!.x(), bag.position().y];
    return hidden((<Circle size={1.25 * U} stroke={COLOR.ink} lineWidth={LINE} position={[x, y]} />) as Circle);
  };
  const rings = bags.map(ring);
  const can = hidden(text({text: 'An I can still come next.', position: px(7.75, 15.4)}));
  const cannot = hidden(text({text: 'No I until the bag refills.', position: px(21.75, 15.4)}));

  // "But game one has used a J and an L, so an I can still come next. Game two
  // has already used its I. It can't come again until the bag refills."
  yield* voice.say('differ');
  yield* show([can, cannot, ...rings]);
  yield* voice.at('used a J');
  yield* enter(bags[0]!);
  yield* voice.at('can still');
  yield* all(to(rings[0]!, 1), enter(can));
  yield* voice.at('already used');
  yield* all(enter(bags[1]!), to(rings[1]!, 1));
  yield* voice.at('refills');
  yield* enter(cannot);

  // The theorem.
  const {panel, lines, caption} = codePanel(STATEMENTS.board_alone_insufficient, 4.6, 6.8, 23.4, LEAN, TYPE.fine);
  const futures = hidden(text({fontSize: TYPE.large, text: 'One board, two different futures.', position: px(16, 4.6)}));
  const missing = hidden(text({fontSize: TYPE.large, text: 'The board alone is not enough: 7 bits, one per piece, are missing.', position: px(16, 15.2)}));

  // "So one board can have two different futures. Lean replays both games and
  // proves it. The board alone is not enough, and seven bits, one per piece,
  // are exactly what's missing."
  yield* voice.say('lesson');
  yield* voice.at('two different');
  yield* all(...[one.node, two.node, ...names, ...plays, ...bags].map(node => to(node, 0, TIME.move)));
  yield* show([futures, panel, ...lines, caption!, missing]);
  yield* enter(futures);
  yield* voice.at('lean replays');
  yield* all(to(futures, STEP_BACK), enter(panel), enterEach(lines, 0.08), enter(caption!));
  yield* voice.at('seven bits');
  yield* enter(missing);
});
