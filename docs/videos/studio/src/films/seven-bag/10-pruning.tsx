// Chapter 10, "The height-six breakthrough": what made the search fast
// enough (the hardest pieces first, a memo that different orders meet in, a
// price on holes, mirror pairs), the lower height limits that all emptied,
// and the run at six rows: thirty-two passes, the last removing nothing, and
// the empty board still in the family.
//
// Every number is read from the data the check confirmed. The board the
// first screen rules out and the order of its pieces are an illustration, so
// the board is drawn as a marker, as in chapter 7.
import {Circle, Line, Node, Rect} from '@canvas-commons/2d';
import {all, sequence, waitFor} from '@canvas-commons/core';

import {LEFT, RIGHT, arrow, commas, disc, heading, plate, text, tint} from '../../components/base/base';
import {chart, type Chart} from '../../components/base/chart';
import {draw, drawArrow, enter, enterEach, hidden, note, to, undrawn, undrawnArrow} from '../../components/base/motion';
import {ACCENT, COLOR, FINE, LINE, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {pieceLefts, pieceRow, type PieceName} from '../../components/tetris/pieces';
import {Well, miniBoard} from '../../components/tetris/well';
import {PLAY, SEARCH, STAGES, T_FIRST} from './data';
import {CHAPTERS, chapter} from './film';
import {bagAbove, extent, family, glyph, mirrorLine, pieceArrow, removed, screens, smallWell, source, title} from './parts';

/**
 * A bar of a bar chart, empty until it grows: across from the vertical axis
 * when `across`, else up from the floor. `at` is where the bar stands on the
 * other axis: its category, or its pass. The bar keeps its base still while it
 * grows, so its centre moves half as far as its end.
 */
function bar(frame: Chart, value: number, at: number, thickness: number, across: boolean): {rect: Rect; grow(): ReturnType<typeof all>} {
  const base = across ? frame.at(0, at) : frame.at(at, 0);
  const rect = hidden((<Rect position={base} size={across ? [0, thickness] : [thickness, 0]} fill={ACCENT.blue} stroke={COLOR.ink} lineWidth={LINE} lineJoin="round" />) as Rect);
  const length = across ? (frame.x(value) - frame.x(0)) * U : (frame.y(0) - frame.y(value)) * U;
  return {
    rect,
    grow: () =>
      across
        ? all(to(rect, 1, TIME.quick), rect.width(length, TIME.move), rect.x(base[0] + length / 2, TIME.move))
        : all(to(rect, 1, TIME.quick), rect.height(length, TIME.move), rect.y(base[1] - length / 2, TIME.move)),
  };
}

/** A value written just past the end of a bar that grows across. */
const valueAt = (frame: Chart, words: string, value: number, at: number) =>
  hidden(text({fontSize: TYPE.small, text: words, anchor: LEFT, position: [frame.at(value, at)[0] + 0.35 * U, frame.at(value, at)[1]]}));

export default chapter(10, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[9]!.title));
  const show = screens(view);
  view.add(head);

  // The hardest pieces first: one piece with no safe reply rules a board out.
  const pieceCell = 0.55 * U;
  const pieceGap = 0.7 * U;
  const given: PieceName[] = ['I', 'O', 'T', 'S', 'Z', 'L', 'J'];
  const hardest: PieceName[] = ['S', 'Z', 'T', 'L', 'J', 'I', 'O'];
  const after = pieceLefts(hardest, pieceCell, pieceGap);
  const row = hidden(pieceRow(pieceCell, pieceGap, given));
  row.position(px(19.5, 9.4));
  const pieces = new Map<PieceName, Node>(given.map((name, i) => [name, row.children()[i]!]));
  const centreOf = (name: PieceName) => px(19.5, 0)[0] + after.get(name)! + (extent(name)[0] * pieceCell) / 2;
  const board = hidden(disc('A', tint(COLOR.sky)));
  board.position(px(6, 8.8));
  const inPool = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'a board in the pool', position: px(6, 10.4)}));
  const every = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'every piece the next bag can bring', position: px(19.5, 6.6)}));
  const ordered = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'tried in order, the hardest first', position: px(19.5, 6.6)}));
  const noReply = hidden(plate('no safe reply', [4.4 * U, 1.2 * U], tint(COLOR.sky), {fontSize: TYPE.small}));
  noReply.position([centreOf('S'), px(0, 11.1)[1]]);
  const never = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'never tried', position: [(centreOf('Z') + centreOf('O')) / 2, px(0, 11.1)[1]]}));
  const squares = hidden(text({text: 'Counting squares can rule out a move before the bag ends.', position: px(16, 14.6)}));

  // "We wrote the search in C. It tries the hardest pieces first. A single
  // piece with no safe reply rules out a board. Counting squares can also
  // rule out a move before we finish the bag."
  yield* voice.say('speed');
  yield* show([board, inPool, row, every, ordered, noReply, never, squares]);
  yield* all(enter(head), enter(board), enter(inPool));
  yield* voice.at('tries');
  yield* all(enter(row), enter(every));
  yield* voice.at('hardest');
  yield* all(...given.map(name => pieces.get(name)!.x(after.get(name)!, TIME.move)), to(every, 0), enter(ordered));
  yield* voice.at('single');
  yield* enter(noReply);
  yield* voice.at('rules out');
  yield* all(removed(board), ...hardest.slice(1).map(name => to(pieces.get(name)!, STEP_BACK)), enter(never));
  yield* voice.at('counting');
  yield* enter(squares);

  // The memo: two orders of the same two drops reach the same position.
  const [L, O] = [PLAY.tFirst[0]!, PLAY.tFirst[1]!];
  const start = smallWell([], 3.25, 10);
  const lFirst = smallWell([L], 12.5, 7.4);
  const oFirst = smallWell([O], 12.5, 12.6);
  const both = smallWell([L, O], 21.75, 10);
  const startBag = bagAbove([], 5.5, 7.4);
  const bothBag = bagAbove(['L', 'O'], 24, 7.4);
  const position = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'a board and the pieces left', position: px(5.5, 11.0)}));
  const lWay = [pieceArrow([8.1, 9.0], [12.2, 6.6], 'L', true, 0.7), pieceArrow([17.3, 6.6], [21.4, 9.0], 'O', true)];
  const oWay = [pieceArrow([8.1, 9.6], [12.2, 11.7], 'O', false), pieceArrow([17.3, 11.7], [21.4, 9.6], 'L', false, 0.3)];
  const same = hidden(text({fontSize: TYPE.small, text: 'the same board, the same pieces left', position: px(24.9, 11.3)}));
  const waiting = hidden(plate('its answer is waiting in the memo', [9.6 * U, 1.2 * U], tint(COLOR.sky), {fontSize: TYPE.small}));
  waiting.position(px(24, 13.7));
  const quarter = hidden(text({fontSize: TYPE.large, text: `${SEARCH.hint_saving}% less search time on a test sample`, position: px(16, 15.6)}));
  const firstWay = [lFirst, ...lWay.flatMap(m => [m.way, m.piece])];

  // "The search also remembers each position it has settled, together with
  // the pieces left. Two drops in separate columns can happen in either order
  // and reach the same position. So the search tries the same replies both
  // ways, and the second order finds its answer waiting. On a test sample,
  // that saved a quarter of the time."
  yield* voice.say('memo');
  yield* show([start, startBag, position, lFirst, oFirst, both, bothBag, ...lWay.flatMap(m => [m.way, m.piece]), ...oWay.flatMap(m => [m.way, m.piece]), same, waiting, quarter]);
  yield* all(enter(start), enter(startBag));
  yield* voice.at('pieces left');
  yield* enter(position);
  yield* voice.at('two drops');
  yield* all(drawArrow(lWay[0]!.way, TIME.quick), enter(lWay[0]!.piece));
  yield* enter(lFirst);
  yield* all(drawArrow(lWay[1]!.way, TIME.quick), enter(lWay[1]!.piece));
  yield* all(enter(both), enter(bothBag));
  yield* voice.at('either order');
  yield* all(drawArrow(oWay[0]!.way, TIME.quick), enter(oWay[0]!.piece));
  yield* enter(oFirst);
  yield* all(drawArrow(oWay[1]!.way, TIME.quick), enter(oWay[1]!.piece));
  yield* voice.at('same position');
  yield* enter(same);
  yield* voice.at('both ways');
  yield* all(...firstWay.map(node => to(node, STEP_BACK)));
  yield* voice.at('waiting');
  yield* enter(waiting);
  yield* voice.at('quarter');
  yield* all(...firstWay.map(node => to(node, 1)), enter(quarter));

  // A hole has a price: the row above it must clear in the same bag.
  const COLUMN = 15.2;
  const line = (words: string, y: number, size: number = TYPE.text, fill: string = COLOR.ink) =>
    hidden(text({fontSize: size, fill, text: words, anchor: LEFT, position: px(COLUMN, y)}));
  const well = new Well(7, 0.95 * U);
  well.node.position(px(3.2, 14.4));
  well.set(PLAY.tFirst.slice(0, 5));
  hidden(well.node);
  const hole = well.cross(0, 0);
  const holeX = well.at(0, 0)[0];
  const fall = undrawnArrow(arrow([holeX, -6.4 * well.cell], [holeX, -2 * well.cell - 0.12 * U]));
  well.node.add(fall);
  const blockRow = well.band(0, 1, 10);
  const gaps = well.band(2, 1, 2);
  const price = line('A hole has a price.', 6.6, TYPE.large);
  const reach = line('Nothing reaches it while a block sits above.', 8.2);
  const mustClear = line('Its row must clear before the bag ends.', 9.2);
  const count = line('2 gaps to fill in that row', 10.9, TYPE.large);
  const left = hidden(new Node({}));
  left.add(glyph('T', [COLUMN + 0.7, 12.2], 0.45 * U));
  left.add(glyph('S', [COLUMN + 2.3, 12.2], 0.45 * U));
  for (const node of left.children()) node.opacity(1);
  left.add(text({text: '8 squares left to place', anchor: LEFT, position: px(COLUMN + 3.4, 12.2)}));
  const rule = line('Fewer squares than gaps: the move cannot work.', 13.6);
  const here = line('Here 8 squares for 2 gaps, so the search goes on.', 14.6, TYPE.small, COLOR.second);

  // "A hole is allowed, but it has a price. Pieces only fall straight down,
  // so nothing can fill the hole while a block sits above it. Every row
  // holding one of those blocks has to clear before the bag ends."
  yield* voice.say('debt');
  yield* show([well.node, price, reach, mustClear, count, left, rule, here]);
  yield* to(well.node, 1, TIME.move);
  yield* voice.at('hole');
  yield* to(hole, 1);
  yield* voice.at('price');
  yield* enter(price);
  yield* voice.at('straight down');
  yield* all(drawArrow(fall), enter(reach));
  yield* voice.at('every row');
  yield* all(to(blockRow, 1), to(reach, STEP_BACK), enter(mustClear));

  // "Take the hole on the left. The row blocking it must clear. Count the gaps
  // in that row. If we have fewer squares left to place than gaps to fill,
  // the move cannot work."
  yield* voice.say('shortcut');
  yield* voice.at('count');
  yield* all(to(blockRow, 0), to(gaps, 1), to(fall, STEP_BACK), to(price, STEP_BACK), to(mustClear, STEP_BACK), enter(count));
  yield* voice.at('fewer');
  yield* enter(left);
  yield* voice.at('cannot work');
  yield* all(to(count, STEP_BACK), to(left, STEP_BACK), enter(rule));
  yield* voice.at(1, 0);
  yield* enter(here);
  yield* waitFor(1.2);

  // The hole rule on a test sample: the same winners, fourteen times faster.
  const [slowest, fastest, sample, winners] = SEARCH.hole_cut as [number, number, number, number];
  const timed = chart(
    [10, 27, 12.2, 6.2],
    {span: [0, 160], ticks: [0, 40, 80, 120, 160], name: 'seconds to decide them all', grid: true},
    {span: [0, 2], ticks: [0.5, 1.5], label: at => (at > 1 ? 'without the rule' : 'with the rule'), name: 'version of the search', categories: true},
    COLOR.sky,
  );
  const thick = 0.42 * (timed.y(0) - timed.y(1)) * U;
  const [slowBar, fastBar] = [bar(timed, slowest, 1.5, thick, true), bar(timed, fastest, 0.5, thick, true)];
  const slowValue = valueAt(timed, `${slowest} s`, slowest, 1.5);
  const fastValue = valueAt(timed, `${fastest} s, about ${Math.round(slowest / fastest)} times faster`, fastest, 0.5);
  const sameWinners = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: `Both versions found the same ${winners} winners.`, position: px(18.5, 15.3)}));
  const timedTitle = title(`Time to decide ${sample} test boards, with and without the hole rule`);
  const timedSource = source('Source: the hole-rule check of 12 December 2026, proofs-bend/STATUS.md.');

  // "On a test sample, this one rule made the search fourteen times faster."
  yield* voice.say('faster');
  yield* show([timedTitle, timed.scales, slowBar.rect, fastBar.rect, timed.axes, slowValue, fastValue, sameWinners, timedSource]);
  yield* all(enter(timedTitle), to(timed.scales, 1, TIME.quick), to(timed.axes, 1, TIME.quick), enter(timedSource));
  yield* slowBar.grow();
  yield* enter(slowValue);
  yield* voice.at('fourteen');
  yield* fastBar.grow();
  yield* all(enter(fastValue), enter(sameWinners));
  yield* voice.at(1, 0);
  yield* waitFor(2);

  // Lower height limits: each pool emptied.
  const trials = chart(
    [10, 27, 13.2, 6.4],
    {span: [0, 30], ticks: [0, 10, 20, 30], name: 'passes until the pool was empty', grid: true},
    {span: [0, 3], ticks: [0.5, 1.5, 2.5], label: at => `${5 - Math.floor(at)} rows`, name: 'height limit', categories: true},
    COLOR.sky,
  );
  const limits = SEARCH.lower as [number, number, number][];
  const trialThick = 0.42 * (trials.y(0) - trials.y(1)) * U;
  const trialBars = limits.map(([rows, passes]) => {
    const at = 5 - rows + 0.5;
    return {...bar(trials, passes, at, trialThick, true), value: valueAt(trials, `${passes} passes`, passes, at)};
  });
  const trialsTitle = title('Passes until the pool was empty, for lower height limits');
  const nothing = hidden(text({text: 'No closed family fits within these limits.', position: px(18.5, 16)}));
  const trialsSource = source('Source: the runs of 12 and 13 December 2026, proofs-bend/STATUS.md.');

  // "We varied the height limit between bags. With three rows, the pool
  // emptied in four passes. With four rows, it took nine. With five, twenty
  // eight. Each limit lasted about three times as long as the one before, and
  // still emptied."
  yield* voice.say('trials');
  yield* show([trialsTitle, trials.scales, ...trialBars.map(b => b.rect), trials.axes, ...trialBars.map(b => b.value), nothing, trialsSource]);
  yield* all(enter(trialsTitle), to(trials.scales, 1, TIME.move), to(trials.axes, 1, TIME.move), enter(trialsSource));
  for (const [i, cue] of ['three', 'four rows', 'five'].entries()) {
    yield* voice.at(cue);
    yield* trialBars[i]!.grow();
    yield* enter(trialBars[i]!.value);
  }
  yield* voice.at('still emptied');
  yield* enter(nothing);

  // Mirror pairs.
  const ending = T_FIRST[6]!.after;
  const aBoard = hidden(miniBoard(ending, COLOR.sky, 0.5 * U));
  aBoard.position(px(8.5, 9.4));
  const itsMirror = hidden(miniBoard([...ending].reverse(), COLOR.sky, 0.5 * U));
  itsMirror.position(px(18.5, 9.4));
  const mirror = mirrorLine(5.9, 9.9);
  const mirrorWord = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'mirror', position: px(16, 5.3)}));
  const aName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'a board', position: px(11, 10.2)}));
  const mirrorName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'its mirror image', position: px(21, 10.2)}));
  const together = hidden(text({text: 'They win or lose together.', position: px(16, 11.4)}));
  const once = hidden(text({text: 'The search decides one of each pair.', position: px(16, 12.4)}));
  const searched = hidden(new Node({}));
  searched.add(text({fontSize: TYPE.display, text: commas(SEARCH.pairs), position: px(16, 14.3)}));
  searched.add(text({fontSize: TYPE.small, fill: COLOR.second, text: `boards searched in the first pass, not ${commas(STAGES[0]!)}`, position: px(16, 15.8)}));

  // "One saving came from symmetry. A board and its mirror image win or lose
  // together, so the search decided one of each pair. The first pass searched
  // fifty five million boards, not one hundred eleven million."
  yield* voice.say('mirror');
  yield* show([aBoard, itsMirror, mirror, mirrorWord, aName, mirrorName, together, once, searched]);
  yield* all(enter(aBoard), enter(aName));
  yield* voice.at('mirror image');
  yield* all(draw(mirror, TIME.quick), enter(mirrorWord), enter(itsMirror), enter(mirrorName));
  yield* voice.at('together');
  yield* enter(together);
  yield* voice.at('one of each');
  yield* all(to(itsMirror, STEP_BACK), to(mirrorName, STEP_BACK), to(together, STEP_BACK), enter(once));
  yield* voice.at('fifty');
  note(5);
  yield* enter(searched);

  // The run at six rows: boards left after each of the first fourteen passes.
  const passes = chart(
    [7, 28, 14.2, 6.2],
    {span: [0, 15], ticks: [2, 4, 6, 8, 10, 12, 14], name: 'pass of the search'},
    {span: [0, 20_000_000], ticks: [0, 5, 10, 15, 20].map(millions => millions * 1e6), label: boards => commas(boards / 1e6), name: 'boards left (millions)'},
    COLOR.sky,
  );
  const dots = STAGES.slice(1, 15).map((boards, i) => hidden((<Circle size={0.4 * U} fill={ACCENT.yellow} stroke={COLOR.ink} lineWidth={LINE} position={passes.at(i + 1, boards)} />) as Circle));
  const [p1, p5, p14] = [1, 5, 14].map(pass => passes.at(pass, STAGES[pass]!));
  const firstValue = hidden(text({fontSize: TYPE.small, text: commas(STAGES[1]!), anchor: LEFT, position: [p1![0] + 0.45 * U, p1![1]]}));
  const fifthValue = hidden(text({fontSize: TYPE.small, text: commas(STAGES[5]!), position: [p5![0], p5![1] - 0.8 * U]}));
  const lastValue = hidden(text({fontSize: TYPE.small, text: `${commas(STAGES[14]!)} after pass 14`, anchor: RIGHT, position: [p14![0] + 0.3 * U, p14![1] - 0.8 * U]}));
  const [from2, to14] = [passes.x(2), passes.x(14)];
  const bracket = undrawn((<Line points={[px(from2, 9.8), px(from2, 9.5), px(to14, 9.5), px(to14, 9.8)]} stroke={COLOR.ink} lineWidth={FINE} lineJoin="round" lineCap="round" />) as Line);
  const atOnce = hidden(text({fontSize: TYPE.small, text: 'passes 2 to 14: a board that fails leaves the list at once', position: px((from2 + to14) / 2, 8.9)}));
  const notBags = hidden(text({fontSize: TYPE.small, text: 'A pass is one sweep through the list, not a bag.', anchor: RIGHT, position: px(27.6, 13.3)}));
  const passesTitle = title('Boards left after each pass, with the height limit at six rows');
  const began = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: `The pool began with ${commas(STAGES[0]!)} boards, above the top of this scale.`, anchor: LEFT, position: px(3, 4.8)}));
  const runSource = source('Source: the search run of 14 December 2026, proofs-bend/solution/README.md.');

  // "At six rows, the first pass left about seventeen million boards. By the
  // fifth, just over five million remained. Each pass removed fewer boards."
  yield* voice.say('six');
  yield* show([passesTitle, began, passes.scales, ...dots, passes.axes, firstValue, fifthValue, lastValue, bracket, atOnce, notBags, runSource]);
  yield* all(enter(passesTitle), enter(began), to(passes.scales, 1, TIME.move), to(passes.axes, 1, TIME.move), enter(runSource));
  yield* voice.at('first pass');
  yield* all(to(dots[0]!, 1), enter(firstValue));
  yield* voice.at('fifth');
  yield* sequence(0.15, ...dots.slice(1, 5).map((dot, i) => all(to(dot, 1))));
  yield* enter(fifthValue);
  yield* voice.at('fewer');
  yield* sequence(0.1, ...dots.slice(5).map(dot => to(dot, 1)));

  // "From pass two to pass fourteen, a board that failed left the list at
  // once, and the next test used the smaller list. So a pass measures progress
  // in shrinking the list. It does not count bags."
  yield* voice.say('pass');
  yield* voice.at('pass two');
  yield* all(draw(bracket, TIME.quick), enter(atOnce));
  yield* voice.at('fourteen');
  yield* enter(lastValue);
  yield* voice.at('does not');
  yield* enter(notBags);

  // Reusing a strategy whose landings all survived.
  const starts = (['A', 'B'] as const).map((name, i) => {
    const marker = hidden(disc(name, tint(COLOR.sky)));
    marker.position(px(6, 7.4 + i * 5));
    return marker;
  });
  const landings = [6.3, 8.5, 11.3, 13.5].map(y => {
    const marker = hidden(disc('', tint(COLOR.sky), 0.9 * U));
    marker.position(px(14, y));
    return marker;
  });
  const routes = landings.map((_, i) => undrawnArrow(arrow(px(6.9, 7.4 + Math.floor(i / 2) * 5 + (i % 2 ? 0.35 : -0.35)), px(13.3, [6.3, 8.5, 11.3, 13.5][i]!))));
  const lands = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'where each strategy lands', position: px(14, 5.0)}));
  const reuse = hidden(plate('reuse the strategy', [7 * U, 1.2 * U], tint(COLOR.sky)));
  reuse.position(px(22, 7.4));
  const again = hidden(plate('search again', [7 * U, 1.2 * U], tint(COLOR.sky)));
  again.position(px(22, 12.4));

  // "After fourteen passes we kept track of where each strategy landed. If
  // none of its destinations disappeared, we could reuse the strategy. Only
  // the affected starts needed another search."
  yield* voice.say('reuse');
  yield* show([...starts, ...routes, ...landings, lands, reuse, again]);
  yield* enterEach(starts, 0.1);
  yield* voice.at('landed');
  yield* all(enter(lands), sequence(0.08, ...routes.map(route => drawArrow(route, TIME.quick))), enterEach(landings, 0.08));
  yield* voice.at('disappeared');
  yield* removed(landings[3]!);
  yield* voice.at('reuse');
  yield* enter(reuse);
  yield* voice.at('affected');
  yield* enter(again);

  // The last eighteen passes: boards removed by each.
  const removals = STAGES.slice(14, -1).map((count, i) => count - STAGES[15 + i]!);
  if (removals.length !== 18 || removals[16] !== 2 || removals[17] !== 0) throw new Error(`unexpected removals ${removals.join(', ')}`);
  const tail = chart(
    [7, 28, 14.2, 6.2],
    {span: [14, 33], ticks: [15, 20, 25, 30], name: 'pass of the search'},
    {span: [0, 2000], ticks: [0, 500, 1000, 1500, 2000], name: 'boards removed'},
    COLOR.sky,
  );
  const width = 0.62 * (tail.x(1) - tail.x(0)) * U;
  const tailBars = removals.flatMap((count, i) => (count > 0 ? [bar(tail, count, 15 + i, width, false)] : []));
  const label = (pass: number, count: number) => hidden(text({fontSize: TYPE.small, text: commas(count), position: [tail.at(pass, count)[0], tail.at(pass, count)[1] - 0.5 * U]}));
  const [first15, two, zero] = [label(15, removals[0]!), label(31, removals[16]!), label(32, removals[17]!)];
  const tailTitle = title('Boards removed by each pass after the fourteenth');
  const tailSource = source('Source: the search run of 14 December 2026, proofs-bend/solution/README.md.');

  // "Eighteen more passes. The next to last one removed two boards. The last
  // one removed zero."
  yield* voice.say('zero');
  yield* show([tailTitle, tail.scales, ...tailBars.map(b => b.rect), tail.axes, first15, two, zero, tailSource]);
  yield* all(enter(tailTitle), to(tail.scales, 1, TIME.quick), to(tail.axes, 1, TIME.quick), enter(tailSource));
  yield* sequence(0.06, ...tailBars.map(b => b.grow()));
  yield* enter(first15);
  yield* voice.at('two');
  yield* enter(two);
  yield* voice.at('zero');
  yield* enter(zero);
  yield* voice.at(1, 0);
  yield* waitFor(1.5);

  // The effort.
  const pair = (big: string, small: string, x: number) => {
    const node = hidden(new Node({}));
    node.add(text({fontSize: TYPE.display, text: big, position: px(x, 8.6)}));
    node.add(text({fontSize: TYPE.small, fill: COLOR.second, text: small, position: px(x, 10.2)}));
    return node;
  };
  const lastPass = pair(`${SEARCH.last_decided}`, 'boards searched in the last pass', 9.5);
  const hours = pair(`${SEARCH.hours} hours`, 'in six runs, each on ten threads', 22.5);

  // "By then almost nothing needed checking again. The final pass searched
  // only forty six boards. In all, the search ran for about twelve hours on
  // ten processor threads."
  yield* voice.say('effort');
  yield* show([lastPass, hours]);
  yield* voice.at('final pass');
  yield* enter(lastPass);
  yield* voice.at('twelve');
  yield* enter(hours);

  // What remained: the family, with the empty board in it.
  const remained = pair(commas(STAGES[STAGES.length - 1]!), 'boards remained: the family', 8.6);
  const stillIn = hidden(text({text: 'The empty board is still one of them.', position: px(8.6, 11.8)}));
  const {panel, members} = family(22.4, 9.6);

  // "Four million six hundred twenty eight thousand six hundred forty six
  // boards remained. And the empty board was still in the set."
  yield* voice.say('survives');
  yield* show([remained, stillIn, panel, ...members]);
  yield* all(enter(remained), enter(panel), enterEach(members, 0.04));
  yield* voice.at('empty board');
  yield* all(...members.slice(1).map(member => to(member, STEP_BACK)), enter(stillIn));
});
