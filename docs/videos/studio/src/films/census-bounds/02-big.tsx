// Chapter 2 of the census film, "The big jumps": the upper bound from 200 to
// 199 bits; the lower bound from 0 to 137 (words on an anchor), 164 (anchors
// remembered) and 192 (two-row caps). The 14-move word is played on a stack.
import {Txt} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, commas, heading, mono, text} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {enter, hidden, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {Well} from '../../components/tetris/well';
import {CHAPTERS, chapter} from './film';
import {LOWER, ROWS, SIZES, UPPER, WORDS} from './data';
import {bitsLine, marker, rowChart} from './parts';

export default chapter(2, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[1]!.title));
  const show = screens(view);
  const line = bitsLine(0, 200, 25, 0, 5.2, false);
  const high = marker(line, true, 'U0', UPPER['0']!);
  const low = marker(line, false, 'L0', LOWER['0']!, 3, 1.3);
  view.add([head, line.node, high.node, low.node]);

  // "The first upper bound is free. Two hundred cells, so two hundred bits."
  const free = hidden(text({text: '200 cells, each filled or empty: at most 2²⁰⁰ boards.', position: px(16, 10.4)}));
  yield* voice.say('u0');
  yield* show([free]);
  yield* all(enter(head), to(line.node, 1, TIME.move));
  yield* voice.at('two hundred bits');
  yield* all(enter(high.node), enter(free));

  // "From our last video, every reachable board has an even number of cells.
  // That rules out half of all patterns. One bit, and the upper bound drops to
  // one ninety nine."
  const even = hidden(text({text: 'A reachable board has an even number of cells: half the patterns go.', position: px(16, 10.4)}));
  yield* voice.say('u1');
  yield* show([even]);
  yield* voice.at('even number');
  yield* enter(even);
  yield* voice.at('one ninety nine');
  yield* high.move('U1', UPPER['1']!);

  // "The lower bound starts at zero bits. One board, the empty one, is certainly reachable."
  const one = hidden(text({text: 'One board is certainly reachable: the empty one.', position: px(16, 10.4)}));
  yield* voice.say('l0');
  yield* show([one]);
  yield* voice.at('zero bits');
  yield* enter(low.node);
  yield* voice.at('empty one');
  yield* enter(one);

  // Recipes: words.
  const every = hidden(text({text: 'Every board counted needs a real game that builds it, checked by Lean.', position: px(16, 10.4)}));
  const recipes = hidden(text({fontSize: TYPE.large, text: 'So we need recipes.', position: px(16, 11.8)}));

  // "How do you prove that many boards are reachable? Every board you count
  // needs a real game that builds it, and Lean has to check each of those
  // games. So we need recipes."
  yield* voice.say('l1_proof');
  yield* show([every, recipes]);
  yield* voice.at('every board you count');
  yield* enter(every);
  yield* voice.at('recipes');
  yield* enter(recipes);

  // The word, on a stack.
  const [first, ...others] = WORDS;
  const well = new Well(7, 0.6 * U);
  well.node.position(px(4.6, 15.4));
  well.ground(first!.stack);
  hidden(well.node);
  const anchor = well.band(4, 2, 1);
  const room = well.band(0, 3, 10);
  room.height(3 * well.cell);
  room.y(-4.5 * well.cell);
  // The word as its fourteen letters, the second bag set a little apart; each lights as its piece lands.
  const strip = first!.steps.map((step, i) => hidden((<Txt {...mono} fontSize={TYPE.large} fill={COLOR.ink} text={step.piece} position={px(14.2 + i * 1.0 + (i >= 7 ? 0.5 : 0), 9.2)} />) as Txt));
  const bags = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: '14 moves: two full bags', anchor: LEFT, position: px(13.7, 8.0)}));
  const anchorName = hidden(text({text: 'It rests only on column 4: its anchor.', anchor: LEFT, position: px(13.7, 11.0)}));
  const roomName = hidden(text({text: 'It needs 3 rows of room above the stack.', anchor: LEFT, position: px(13.7, 12.0)}));
  const leaves = hidden(text({text: 'Five rows fill and clear; one new row is left on top.', anchor: LEFT, position: px(13.7, 13.4)}));
  const any = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'on any stack with column 4 filled, the same new row', anchor: LEFT, position: px(13.7, 14.6)}));

  // "The recipe is called a word. Here's a real one: fourteen moves, two full
  // bags, played on top of a stack. It only touches one column of the stack,
  // column four, its anchor."
  yield* voice.say('l1_word');
  yield* show([well.node, ...strip, bags, anchorName, roomName, leaves, any]);
  yield* voice.at("here's a real");
  yield* all(enter(bags), sequence(0.05, ...strip.map(letter => to(letter, STEP_BACK, TIME.quick))));
  yield* voice.at('on top of');
  yield* to(well.node, 1, TIME.move);
  yield* voice.at('column four');
  yield* all(to(anchor, 1), enter(anchorName));

  // "Now watch it run. Rows fill up and clear five times, and when it's done,
  // exactly one new row is left on top."
  yield* voice.say('l1_play');
  yield* to(anchor, 0);
  for (const [i, step] of first!.steps.entries()) {
    yield* all(well.place(step, 0.22, [i % 7, -15]), to(strip[i]!, 1, TIME.quick));
    if (step.clears.length) yield* well.clear();
  }
  yield* voice.at('one new row');
  yield* enter(leaves);

  // "Since the word only rests on the anchor, and stays within three rows of
  // room, it plays out the same way on top of any stack at all."
  yield* voice.say('l1_any');
  yield* voice.at('three rows');
  yield* all(to(room, 1), enter(roomName));
  yield* voice.at('same way');
  yield* enter(any);
  // The other stacks, shown as the word leaves them (src/films/census-bounds/tools/check.py replays it on each): the same new row on top.
  const newRow = well.band(0, 3, 10);
  const row = [0, 1, 2, 3, 4, 8].map((col): [number, number] => [col, 3]);
  for (const other of others) {
    yield* all(to(well.node, 0, TIME.quick), to(newRow, 0, TIME.quick));
    well.ground([...other.stack, ...row]);
    yield* to(well.node, 1, TIME.quick);
    yield* to(newRow, 1, TIME.quick);
  }

  // Counting rows.
  const chart = rowChart();
  const ofRows = hidden(text({fontSize: TYPE.small, text: `Each row: one of ${commas(SIZES.patterns)} patterns,`, anchor: LEFT, position: px(3, 8.0)}));
  const ten = hidden(text({fontSize: TYPE.small, text: 'neither empty nor full: at most 10 bits.', anchor: LEFT, position: px(3, 8.8)}));

  // "Now count. Think of the board as twenty rows, and ask how many bits of
  // choice each row holds. A row can be any of one thousand twenty two
  // patterns that are neither empty nor full, so a row holds at most about ten
  // bits."
  yield* voice.say('l1_chart');
  yield* show([chart.node, ofRows, ten]);
  yield* chart.show(0, 0);
  yield* voice.at('twenty rows');
  yield* to(chart.node, 1, TIME.move);
  yield* voice.at('one thousand twenty two');
  yield* enter(ofRows);
  yield* voice.at('at most about ten');
  yield* enter(ten);

  // "The first table has words for two hundred two rows, so each of the
  // bottom eighteen rows holds about seven and a half bits. The top two rows
  // stay empty, because words need room above them. Add it up: one hundred
  // thirty seven bits."
  const table = hidden(text({fontSize: TYPE.small, text: `Words for ${SIZES.table} rows: ${(ROWS['1']![1] / ROWS['1']![0]).toFixed(1)} bits a row`, anchor: LEFT, position: px(3, 10.0)}));
  const empty = hidden(text({fontSize: TYPE.small, text: `in the bottom ${ROWS['1']![0]}; the top ${ROWS['1']![2]} stay empty.`, anchor: LEFT, position: px(3, 10.8)}));
  yield* voice.say('l1_count');
  view.add([table, empty]);
  yield* all(to(ofRows, STEP_BACK), to(ten, STEP_BACK));
  yield* voice.at('two hundred two');
  yield* all(enter(table), chart.show(1));
  yield* voice.at('top two rows');
  yield* enter(empty);
  yield* voice.at('add it up');
  yield* low.move('L1', LOWER['1']!);

  // Step two: the anchor is remembered.
  const skip = hidden(text({fontSize: TYPE.small, text: 'Step 2: the next row may skip the anchor;', anchor: LEFT, position: px(3, 12.0)}));
  const remember = hidden(text({fontSize: TYPE.small, text: 'the state remembers it: 4, 2 or 7.', anchor: LEFT, position: px(3, 12.8)}));

  // "Step two. The new row no longer has to contain the anchor. ... So the
  // board's state now remembers that column: four, two, or seven."
  yield* voice.say('l2');
  view.add([skip, remember]);
  yield* all(to(table, STEP_BACK), to(empty, STEP_BACK));
  yield* voice.at('step two');
  yield* enter(skip);
  yield* voice.at('remembers');
  yield* enter(remember);

  // "That takes the choices to about five hundred to six hundred rows per
  // layer, just over nine bits a row. One sixty four bits."
  yield* voice.say('l2_count');
  yield* voice.at('nine bits');
  yield* chart.show(2);
  yield* voice.at('one sixty four');
  yield* low.move('L2', LOWER['2']!);

  // Step three: caps.
  const caps = hidden(text({fontSize: TYPE.small, text: 'Step 3: a two-row cap on top:', anchor: LEFT, position: px(3, 14.0)}));
  const capCount = hidden(text({fontSize: TYPE.small, text: `${commas(SIZES.caps)} caps, each checked by Lean.`, anchor: LEFT, position: px(3, 14.8)}));

  // "Step three fills the top. ... There are a hundred twenty eight thousand of them."
  yield* voice.say('l3');
  view.add([caps, capCount]);
  yield* all(to(skip, STEP_BACK), to(remember, STEP_BACK));
  yield* voice.at('cap');
  yield* enter(caps);
  yield* voice.at('hundred twenty eight');
  yield* enter(capCount);

  // "More words also push each layer to about nine hundred thirty rows. With
  // fourteen bits from the caps, the total is one ninety two."
  yield* voice.say('l3_count');
  yield* voice.at('fourteen bits');
  yield* chart.show(3);
  yield* voice.at('one ninety two');
  yield* low.move('L3', LOWER['3']!);

  // "In three steps, the gap went from two hundred bits to about seven. Time to zoom in."
  const gap = hidden(text({fontSize: TYPE.large, text: `The gap: from 200 bits to ${(UPPER['1']! - LOWER['3']!).toFixed(1)}.`, position: px(16, 8.2)}));
  yield* voice.say('big_gap');
  view.add(gap);
  yield* all(...[chart.node, caps, capCount, skip, remember, table, empty, ofRows, ten].map(node => to(node, 0, TIME.move)));
  yield* voice.at('about seven');
  yield* enter(gap);
});
