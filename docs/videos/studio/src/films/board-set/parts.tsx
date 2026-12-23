// Parts the BoardSet film's chapters share: rows of values in boxes (column
// integers, bytes, bits), and the running example's board.
import {Node, Rect, Txt} from '@canvas-commons/2d';

import {mono, text, tint} from '../../components/base/base';
import {hidden} from '../../components/base/motion';
import {COLOR, LINE, RADIUS, TYPE, U, px} from '../../components/base/tokens';
import {Well} from '../../components/tetris/well';
import {KEY} from './data';

/** A row of values, each in its own box, centred at (x, y) in units. The row starts hidden; `boxes` and `labels` give each part. */
export function chips(values: (string | number)[], x: number, y: number, width = 1.1, size: number = TYPE.code): {node: Node; boxes: Rect[]; labels: Txt[]} {
  const node = hidden(new Node({}));
  const pitch = width + 0.25;
  const boxes: Rect[] = [];
  const labels: Txt[] = [];
  values.forEach((value, i) => {
    const at = px(x + (i - (values.length - 1) / 2) * pitch, y);
    const box = (<Rect size={[width * U, 0.9 * U]} radius={RADIUS} fill={tint(COLOR.sky)} stroke={COLOR.ink} lineWidth={LINE} position={at} />) as Rect;
    const label = (<Txt {...mono} fontSize={size} text={`${value}`} position={at} />) as Txt;
    node.add([box, label]);
    boxes.push(box);
    labels.push(label);
  });
  return {node, boxes, labels};
}

/** A caption under or over a row of chips. */
export const caption = (words: string, x: number, y: number) => hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: words, position: px(x, y)}));

/** The running example's board: four rows of ten, the 2 x 2 block in the bottom-left corner. It starts hidden. */
export function exampleBoard(x: number, y: number, cell = 0.7): Well {
  const well = new Well(4, cell * U);
  well.node.position(px(x, y));
  well.ground(KEY.flatMap((value, col) => [0, 1, 2, 3].filter(row => value & (1 << row)).map((row): [number, number] => [col, row])));
  hidden(well.node);
  return well;
}

/** Two-digit hexadecimal, as the encoder's bytes are printed. */
export const hex = (byte: number) => byte.toString(16).toUpperCase().padStart(2, '0');
