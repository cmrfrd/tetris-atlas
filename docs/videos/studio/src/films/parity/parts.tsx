// Parts that more than one chapter of the parity film uses: the full board,
// the count of cells, a formula built from parts, and the even counts 0 to 200
// as a grid of tiles.
import {Node, Rect} from '@canvas-commons/2d';
import {all, type ThreadGenerator} from '@canvas-commons/core';

import {text, tint} from '../../components/base/base';
import {hidden} from '../../components/base/motion';
import {COLOR, DASH, FINE, RADIUS, TIME, TYPE, U, px} from '../../components/base/tokens';

/** The count of cells, large, under its name. It starts hidden; `set` changes the number. */
export function counter(x: number, y: number): {node: Node; set(count: number): void} {
  const node = hidden(new Node({}));
  node.add(text({fontSize: TYPE.small, fill: COLOR.second, text: 'cells on the board', position: px(x, y - 1.4)}));
  const number = text({fontSize: TYPE.display, text: '0', position: px(x, y)});
  node.add(number);
  return {node, set: count => number.text(`${count}`)};
}

/** The even counts 0 to 200 as tiles, `across` to a row, the first centred at (x, y) in units. The grid starts hidden. */
export function countTiles(across: number, x: number, y: number, pitch: [number, number] = [1.3, 0.85]): {node: Node; tiles: Map<number, Node>} {
  const node = hidden(new Node({}));
  const tiles = new Map<number, Node>();
  for (let i = 0; i <= 100; i++) {
    const tile = new Node({position: px(x + (i % across) * pitch[0], y + Math.floor(i / across) * pitch[1])});
    tile.add(<Rect size={[1.1 * U, 0.66 * U]} radius={RADIUS} fill={tint(COLOR.sky)} stroke={COLOR.ink} lineWidth={FINE} />);
    tile.add(text({fontSize: TYPE.fine, text: `${2 * i}`}));
    node.add(tile);
    tiles.set(2 * i, tile);
  }
  return {node, tiles};
}

/** A tile's count is reached: the tile takes the colour of the game that reached it. */
export const reach = (tile: Node, colour: string, time = TIME.quick) => (tile.children()[0] as Rect).fill(colour, time);

/** The same at once, with no motion: for tiles that light many times a second. */
export const light = (tile: Node, colour: string): void => void (tile.children()[0] as Rect).fill(colour);

/** A tile's count can never appear: it becomes an empty slot, its outline dashed and its fill gone (the brief's mark). */
export function* strike(tile: Node): ThreadGenerator {
  const rect = tile.children()[0] as Rect;
  rect.lineDash(DASH);
  yield* rect.fill(`${COLOR.sky}00`, TIME.quick);
}

// Shared with other films; kept here under the names the chapters already use.
export {expression} from '../../components/base/expression';
export {standardWell as board} from '../../components/tetris/well';
