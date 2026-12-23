// Chapter 2 of the Markov-state film, "The rules": the board as most
// falling-block games show it, with a hold box on its left and the next three
// pieces on its right; a piece announced, its rotation and column chosen, a
// hard drop, full rows clearing; pieces from a seven bag; the hold and the
// preview crossed out as they are named, leaving the board alone where it
// stood; above the top (the board's dotted top) is lost.
import {Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, RIGHT, heading, text} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {GameView, VIEW_BOARD_LEFT, VIEW_TEXT_LEFT} from '../../components/tetris/game-view';
import {bagAbove, glyph, type PieceName} from '../../components/tetris/pieces';
import {BAG_ABOVE, standardWell} from '../../components/tetris/well';
import {CHAPTERS, chapter} from './film';
import {KEEP} from './data';

/** The words beside the board are centred here, between the next column and the margin at 29. */
const MIDDLE = (VIEW_TEXT_LEFT + 29) / 2;
/** The hold box needs a piece to show what it is for; our game has no hold. Z is none of the four the chapter's game plays first. */
const HELD: PieceName = 'Z';

export default chapter(2, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[1]!.title));
  const show = screens(view);
  // The board keeps this place for the whole chapter: room for the hold box on its left and the bag above it.
  const well = standardWell(true);
  well.node.x(px(VIEW_BOARD_LEFT, 0)[0]);
  const [centre, floor] = [VIEW_BOARD_LEFT + 5 * 0.62, BAG_ABOVE[1] + 0.75 + 20 * 0.62];
  const top = floor - 20 * 0.62;
  // "10 wide" sits over the board, where its bag will go, so that nothing falls in the frame's last unit;
  // "20 tall" on its left, clear of the next column.
  const wide = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: '10 wide', position: px(centre, top - 0.55)}));
  const tall = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: '20 tall', anchor: RIGHT, position: px(VIEW_BOARD_LEFT - 0.5, floor - 10 * 0.62)}));
  // The hold box and the next three pieces, as most falling-block games show them. The next three are the
  // three placements that follow this chapter's piece in the example game.
  const game = new GameView(well, {hold: HELD, next: KEEP.slice(1, 4).map(step => step.piece)});
  view.add([head, well.node, ...game.nodes, wide, tall]);

  // Lines of words centred beside the board, one under another; each starts hidden.
  const lines = (words: string[], y: number, size: number = TYPE.text, fill: string = COLOR.ink) => {
    const node = hidden(new Node({}));
    words.forEach((part, i) => node.add(text({fontSize: size, fill, text: part, position: px(MIDDLE, y + i * (size === TYPE.text ? 1 : 0.8))})));
    return node;
  };

  // One move.
  const first = KEEP[0]!;
  const announced = hidden(new Node({}));
  announced.add(text({fontSize: TYPE.small, fill: COLOR.second, text: 'announced', position: px(MIDDLE, 5.4)}));
  announced.add(glyph(first.piece, [MIDDLE, 6.8], 0.6 * U));
  (announced.children()[1] as Node).opacity(1);
  const choice = lines(['You choose its rotation and column:', `here, column ${Math.min(...first.cells.map(([c]) => c))}.`], 8.6);
  const drops = lines(['It drops straight down.'], 10.6);
  const clear = lines(['Full rows clear.'], 11.6);

  // "First, the rules we prove things about. The board is ten cells wide and
  // twenty tall. A piece is announced. You pick its rotation and its column,
  // and it drops straight down. Full rows clear."
  yield* voice.say('rules');
  yield* show([announced, choice, drops, clear]);
  yield* all(enter(head), to(well.node, 1, TIME.move), game.enter());
  yield* voice.at('ten cells');
  yield* all(enter(wide), enter(tall));
  yield* voice.at('announced');
  yield* all(enter(announced), to(game.hold, STEP_BACK), to(game.next, STEP_BACK));
  yield* voice.at('rotation');
  yield* enter(choice);
  yield* voice.at('drops');
  yield* all(well.place(first, undefined, 2), enter(drops));
  yield* voice.at('full rows');
  yield* enter(clear);

  // The seven bag.
  // The bag sits above the board, as everywhere.
  const bag = bagAbove([], centre, BAG_ABOVE[1]);
  const tiles = bag.children();
  const oneBag = lines(['one bag, above the board:', 'all seven shapes, in some order'], 8.6, TYPE.small, COLOR.second);
  const fresh = lines(['When it runs out, a fresh bag starts.'], 10.6);

  // "Pieces come from a seven bag: all seven shapes, in some order. When the bag runs out, a fresh one starts."
  yield* voice.say('bag');
  // The bag stays above its board to the end of the chapter.
  view.add(bag);
  yield* show([oneBag, fresh]);
  // "10 wide" leaves the place the bag takes.
  yield* all(to(wide, 0), to(tall, STEP_BACK));
  yield* voice.at('all seven');
  tiles.forEach(tile => tile.opacity(0));
  bag.opacity(1);
  yield* all(enter(oneBag), sequence(0.1, ...tiles.map(tile => to(tile, 1, TIME.quick))));
  yield* voice.at('runs out');
  yield* enter(fresh);

  // No hold, no preview: each part of the usual game view is crossed out as it is named.
  const one = lines(['You see one piece at a time.'], 8.6);
  const any = lines(['The bag may deal any piece still in it.'], 9.6);

  // "There's no hold and no preview. You see one piece at a time, and the bag may deal any piece still inside it."
  yield* voice.say('view');
  yield* all(
    show([one, any]),
    (function* () {
      yield* voice.at('hold');
      yield* game.crossHold();
    })(),
  );
  yield* voice.at('preview');
  yield* game.crossNext();
  // Both leave; the board, which never moved, stands alone. The chapter's one note.
  yield* voice.at('one piece');
  yield* all(game.leave(), enter(one));
  note(4);
  yield* voice.at('any piece');
  yield* enter(any);

  // Lost. The top is the board's own dotted top, there since the board arrived.
  const lost = hidden(text({text: 'Above the top, even after clearing: lost.', anchor: LEFT, position: px(VIEW_BOARD_LEFT + 10 * 0.62 + 1, top)}));

  // "If a piece ends up above the top, even after clearing, the game is lost."
  yield* voice.say('lose');
  yield* show([lost]);
  yield* voice.at('lost');
  yield* enter(lost);
});
