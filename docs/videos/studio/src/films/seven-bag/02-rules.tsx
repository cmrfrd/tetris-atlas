// Chapter 2, "The rules": the board as most falling-block games show it, with
// a hold box on its left and the next three pieces on its right; the hard
// drop, the clear and the loss; then the bag above the board, and what our
// game leaves out: the hold and the preview are crossed out as they are named
// and leave, the board stands alone where it stood, and the opponent may pick
// any shape left in the bag.
import {Node} from '@canvas-commons/2d';
import {all, easeInQuad, sequence} from '@canvas-commons/core';

import {LEFT, arrow, heading, text} from '../../components/base/base';
import {draw, drawArrow, enter, hidden, note, to, undrawn, undrawnArrow} from '../../components/base/motion';
import {COLOR, FINE, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {GameView, VIEW_BOARD_LEFT, VIEW_TEXT_LEFT} from '../../components/tetris/game-view';
import {BAG, PIECE_COLOR, bagAbove, block, extent, piece, pieceLefts, refill, spend, type PieceName} from '../../components/tetris/pieces';
import {Well} from '../../components/tetris/well';
import {PLAY} from './data';
import {CHAPTERS, chapter} from './film';

/** The board's left edge and floor, in units, for the whole chapter: room for the hold box on its left and the bag above it. */
const [BOARD_X, FLOOR] = [VIEW_BOARD_LEFT, 17.0];
/** The words beside the board start here, clear of the next column. */
const COLUMN = VIEW_TEXT_LEFT;
/** The order the first bag is dealt in. */
const DEALT = [...'LOIZJTS'] as PieceName[];
/** The piece the chapter plays is the second bag's I; the next column shows the three that really follow it. */
const NEXT = PLAY.second.slice(1, 4).map(step => step.piece);
/** The hold box needs a piece to show what it is for; our game has no hold. Z is none of the four above. */
const HELD: PieceName = 'Z';

export default chapter(2, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[1]!.title));

  // The whole board: ten wide, twenty high.
  const well = new Well(20, 0.62 * U);
  well.node.position(px(BOARD_X, FLOOR));
  const wall = undrawn(well.wall);
  const [wide, high] = [10 * well.cell, 20 * well.cell];
  const top = FLOOR - 20 * 0.62;
  const sizes = hidden(new Node({}));
  // "10 wide" sits over the board, where its bag will go, so that nothing falls in the frame's last unit.
  sizes.add(text({fontSize: TYPE.small, fill: COLOR.second, text: '10 wide', position: [px(BOARD_X, 0)[0] + wide / 2, px(0, top - 0.55)[1]]}));
  sizes.add(text({fontSize: TYPE.small, fill: COLOR.second, text: '20 high', rotation: -90, position: [px(BOARD_X - 0.9, 0)[0], px(0, FLOOR)[1] - high / 2]}));
  // A piece held above the board, flat and then upright, before it drops.
  const flat = hidden(block([[3, 17], [4, 17], [5, 17], [6, 17]], PIECE_COLOR.I, {cell: well.cell}));
  const upright = hidden(block([[4, 16], [4, 17], [4, 18], [4, 19]], PIECE_COLOR.I, {cell: well.cell}));
  well.node.add([flat, upright]);
  // The hold box and the next three pieces, as most falling-block games show them.
  const game = new GameView(well, {hold: HELD, next: NEXT});

  const line = (words: string, y: number) => hidden(text({text: words, anchor: LEFT, position: px(COLUMN, y)}));
  const four = line('Each piece covers four squares.', 5.6);
  const rotation = line('Choose a rotation.', 7.3);
  const column = line('Choose a column.', 8.3);
  const hard = line('Hard drop: straight down until it lands.', 9.3);
  const clears = line('A full row disappears. The rest moves down.', 11);
  const lost = line('Lost: blocks above the top after the rows clear.', 12);
  const chosen = undrawnArrow(arrow([0.5 * well.cell, -(high + 0.8 * U)], [0.5 * well.cell, -(high + 0.12 * U)]));
  well.node.add(chosen);

  view.add([head, well.node, ...game.nodes, sizes, four, rotation, column, hard, clears, lost]);

  // "In our version of Tetris, you start with an empty board ten squares wide
  // and twenty high. Each piece covers four squares."
  yield* voice.say('field');
  yield* all(enter(head), draw(wall, TIME.slow), game.enter());
  yield* voice.at('ten');
  yield* enter(sizes);
  yield* voice.at('each');
  yield* all(enter(flat), enter(four), to(game.hold, STEP_BACK), to(game.next, STEP_BACK));

  // "Choose which way the piece faces. That's its rotation. Choose a column.
  // The piece drops straight down until it hits another block or the floor.
  // That's a hard drop."
  yield* voice.say('fall');
  // The board as the second bag finds it, so the piece has something to land on.
  well.set(PLAY.tFirst);
  yield* to(four, STEP_BACK);
  yield* voice.at('rotation');
  yield* all(to(flat, 0, TIME.quick), to(upright, 1, TIME.quick), enter(rotation));
  yield* voice.at('column');
  yield* all(upright.x(upright.x() - 4 * well.cell, TIME.move), drawArrow(chosen), to(rotation, STEP_BACK), enter(column));
  yield* voice.at('drops');
  yield* all(upright.y(upright.y() + 16 * well.cell, TIME.move, easeInQuad), to(column, STEP_BACK), enter(hard));
  upright.remove();
  well.put(PLAY.second[0]!);

  // "Fill a row, and it disappears. Everything above it moves down. You lose
  // if any blocks are still above the top after the rows clear."
  yield* voice.say('clear');
  yield* all(well.clear(), to(hard, STEP_BACK), to(chosen, 0), enter(clears));
  yield* voice.at('lose');
  // The top is the board's dotted line, already there; only the words arrive (a solid line used to be drawn over it).
  yield* all(to(clears, STEP_BACK), enter(lost));

  // The bag: its seven tiles above the board. Beside the board the seven
  // shapes, small, in the same order, each over its letter.
  const bag = bagAbove([], BOARD_X + 5 * 0.62, top - 0.75);
  const tiles = bag.children();
  // Below the board's cell size, so the fine weight; the row runs from the words' left edge to just inside the margin.
  const small = 0.5 * U;
  const lefts = pieceLefts(BAG, small, 0.45 * U);
  const shapes = BAG.map(name => {
    const x = px(COLUMN + 6.6, 0)[0] + lefts.get(name)!;
    const node = hidden(new Node({}));
    const shape = piece(name, {cell: small, line: FINE});
    shape.position([x, px(0, 7)[1]]);
    node.add([shape, text({fontSize: TYPE.small, fontStyle: 'italic', text: name, position: [x + (extent(name)[0] * small) / 2, px(0, 7.65)[1]]})]);
    return node;
  });
  const tileOf = (name: PieceName) => tiles[BAG.indexOf(name)]!;
  const shapeOf = (name: PieceName) => shapes[BAG.indexOf(name)]!;
  const each = line('A bag: one of each shape, in any order.', 9.1);
  view.add([bag, ...shapes, each]);

  // "We call these seven shapes a bag. Each appears once, in any order. When
  // you've played all seven, a fresh bag begins."
  yield* voice.say('deal');
  // The board stays where it is and steps back; its bag arrives above it.
  yield* all(to(well.node, STEP_BACK, TIME.move), ...[sizes, four, rotation, column, hard, clears, lost].map(node => to(node, 0, TIME.move)));
  tiles.forEach(tile => tile.opacity(0));
  bag.opacity(1);
  yield* sequence(0.1, ...BAG.map(name => all(enter(shapeOf(name)), enter(tileOf(name)))));
  yield* enter(each);
  yield* voice.at('once');
  // Dealt one by one: a tile that has been played loses its fill.
  yield* sequence(0.2, ...DEALT.map(name => all(spend(tileOf(name), name), to(shapeOf(name), STEP_BACK))));
  yield* voice.at('fresh');
  yield* all(...BAG.flatMap(name => [refill(tileOf(name), name), to(shapeOf(name), 1, TIME.move)]));

  // "You see one piece at a time. You can't hold it for later or preview the
  // next one. Your opponent can watch your move, then choose any shape left
  // in the bag."
  yield* voice.say('enemy');
  const one = line('One piece at a time.', 5.6);
  const picks = [line('The opponent sees the move,', 7.3), line('then picks any shape left in the bag.', 8.3)];
  view.add([one, ...picks]);
  yield* all(...[...shapes, each].map(node => to(node, 0, TIME.move)), to(well.node, 1, TIME.move), enter(one));
  // Each part of the usual game view is crossed out as it is named.
  yield* voice.at('hold');
  yield* game.crossHold();
  yield* voice.at('preview');
  yield* game.crossNext();
  // Both leave; the board, which never moved, stands alone. The chapter's one note.
  yield* voice.at('your');
  yield* all(game.leave(), to(one, STEP_BACK));
  note(4);
  yield* voice.at('opponent');
  // The I was the move; what is left in the bag is the opponent's to choose from.
  yield* all(spend(tileOf('I'), 'I'), sequence(0.15, ...picks.map(node => enter(node))));
});
