// Chapter 3 of the Markov-state film, "Board and bag": what the state keeps
// (the board, holes included, and the pieces left) and what it drops; one
// move is `step`; a history's endpoint; the Markov property, its proof, every
// future, and rules that only look at states.
import {Rect} from '@canvas-commons/2d';
import {all} from '@canvas-commons/core';

import {LEFT, arrow, heading, mono, plate, text, tint} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {drawArrow, enter, enterEach, hidden, to, undrawnArrow} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {BAG, PIECE_COLOR, spend, bagAbove, playedFrom} from '../../components/tetris/pieces';
import {BAG_ABOVE, standardWell} from '../../components/tetris/well';
import {CHAPTERS, chapter} from './film';
import {KEEP, KEEP_BAG, OTHER, STEP} from './data';
import {historyList, holeOf, struck} from './parts';

export default chapter(3, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[2]!.title));
  const show = screens(view);
  const well = standardWell(true);
  well.set(KEEP);
  const [hc, hr] = holeOf(KEEP);
  const hole = well.cross(hc, hr);
  // The bag sits above its board, as everywhere, so the words beside the board have the right half to themselves.
  const bag = bagAbove(playedFrom(KEEP_BAG), ...BAG_ABOVE);
  view.add([head, well.node, bag]);

  // What the state keeps.
  const keepName = hidden(text({fontSize: TYPE.large, text: 'Keep two things:', anchor: LEFT, position: px(13.6, 5.6)}));
  const theBoard = hidden(text({text: 'the board: every filled cell, holes included', anchor: LEFT, position: px(13.6, 7.2)}));
  const theBag = hidden(text({text: 'and the pieces still left in the bag (above the board)', anchor: LEFT, position: px(13.6, 8.4)}));

  // "So what should we keep? Just before each piece is dealt, keep two things.
  // The board, every filled cell, holes included. And the set of pieces still
  // left in the bag."
  yield* voice.say('keep');
  yield* show([keepName, theBoard, theBag]);
  yield* all(enter(head), to(well.node, 1, TIME.move), enter(keepName));
  yield* voice.at('the board');
  yield* enter(theBoard);
  yield* voice.at('holes included');
  yield* to(hole, 1);
  yield* voice.at('the set');
  yield* all(enter(theBag), enter(bag));

  // What it drops.
  const dropped = ['the list of moves', 'how many pieces have fallen', 'how many lines were cleared', 'the order the bag dealt them in'].map((words, i) => struck(words, 13.6, 6.0 + i * 1.3));
  const notKept = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'not kept', anchor: LEFT, position: px(13.6, 4.8)}));

  // "Not the list of moves. Not how many pieces have fallen, or how many lines
  // were cleared. Not even the order the bag dealt them in."
  yield* voice.say('drop');
  yield* all(to(bag, STEP_BACK), to(hole, 0));
  yield* show([notKept, ...dropped]);
  yield* enter(notKept);
  for (const [i, cue] of ['list of moves', 'pieces have fallen', 'lines were cleared', 'the order'].entries()) {
    yield* voice.at(cue);
    yield* enter(dropped[i]!);
    yield* to(dropped[i]!.children()[1]!, 1, TIME.quick);
  }

  // One move: step.
  const formula = hidden(text({...mono, text: 'step(state, placement) = next state', anchor: LEFT, position: px(13.6, 6.0)}));
  const drops = hidden(text({text: 'The piece drops, full rows clear,', anchor: LEFT, position: px(13.6, 7.6)}));
  const leaves = hidden(text({text: 'and the piece leaves the bag (which refills when empty).', anchor: LEFT, position: px(13.6, 8.6)}));
  const tileOf = (piece: string) => bag.children()[BAG.indexOf(piece as never)]!;

  // "One move turns a state, plus a placement, into the next state. The piece
  // drops, full rows clear, and that piece leaves the bag, which refills when
  // it's empty. In Lean, this is called step."
  yield* voice.say('step');
  yield* show([formula, drops, leaves]);
  yield* to(bag, 1);
  yield* voice.at('placement');
  yield* enter(formula);
  yield* voice.at('the piece drops');
  yield* all(well.place(STEP, undefined, 2), enter(drops));
  yield* voice.at('leaves the bag');
  yield* all(spend(tileOf(STEP.piece), STEP.piece), enter(leaves));

  // A history and its endpoint.
  const u = historyList(KEEP, 13.6, 6.2);
  const uName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'a history: a list of placements', anchor: LEFT, position: px(13.6, 5.0)}));
  const toEnd = undrawnArrow(arrow(px(12.9, 7.6), px(11.4, 10.2)));
  const endName = hidden(plate('its endpoint', [4.4 * U, 1.2 * U], tint(COLOR.sky), {fontSize: TYPE.small}));
  endName.position(px(15.6, 11.2));
  const fromEmpty = hidden(text({fontSize: TYPE.small, text: 'played from the empty board and a full bag', anchor: LEFT, position: px(13.6, 10.2)}));

  // "A history is just a list of placements. Play it from the empty board with
  // a full bag, and you land on one state: its endpoint."
  yield* voice.say('endpoint');
  yield* all(to(well.node, 0, TIME.quick), to(bag, 0, TIME.quick));
  well.set([]);
  BAG.forEach((name, k) => (bag.children()[k]!.children()[0] as Rect).fill(PIECE_COLOR[name]));
  view.add(u);
  yield* show([uName, fromEmpty, toEnd, endName]);
  yield* all(to(well.node, 1, TIME.quick), to(bag, 1, TIME.quick));
  yield* voice.at('list of placements');
  yield* all(enter(uName), enterEach(u, 0.15));
  yield* voice.at('empty board');
  yield* enter(fromEmpty);
  for (const [i, step] of KEEP.entries()) {
    yield* all(well.place(step, 0.25, [i, -13]), spend(tileOf(step.piece), step.piece));
  }
  yield* voice.at('endpoint');
  yield* all(drawArrow(toEnd, TIME.quick), enter(endName));

  // Two histories, one endpoint.
  const v = historyList(OTHER, 21.6, 6.2);
  const uLabel = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'history u', anchor: LEFT, position: px(13.6, 5.0)}));
  const vLabel = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'history v', anchor: LEFT, position: px(21.6, 5.0)}));
  const same = hidden(text({text: 'the same endpoint, so:', anchor: LEFT, position: px(13.6, 10.6)}));
  const legal = hidden(text({text: 'the same moves are legal after both,', anchor: LEFT, position: px(13.6, 11.6)}));
  const next = hidden(text({text: 'and each move leads both to the same next state.', anchor: LEFT, position: px(13.6, 12.6)}));

  // "Here's the Markov property, precisely. Take any two histories with the
  // same endpoint. Then the same moves are legal after both, and each move
  // leads both to the same next state."
  yield* voice.say('define');
  yield* show([uLabel, vLabel, ...v, same, legal, next]);
  yield* voice.at('two histories');
  yield* all(enter(uLabel), enter(vLabel), enterEach(v, 0.12));
  yield* enter(same);
  yield* voice.at('same moves');
  yield* enter(legal);
  yield* voice.at('same next');
  yield* enter(next);

  // The proof.
  const lemma = hidden(text({...mono, text: 'endpoint(h ++ [p]) = step(endpoint(h), p)', anchor: LEFT, position: px(13.6, 14.4)}));
  const equal = hidden(text({text: 'Equal endpoints give equal steps.', anchor: LEFT, position: px(13.6, 15.6)}));

  // "The proof is short. Playing one more move after a history gives step of
  // its endpoint. If the two endpoints are equal, step gives equal results."
  yield* voice.say('proof');
  view.add([lemma, equal]);
  yield* all(to(same, STEP_BACK), to(legal, STEP_BACK), to(next, STEP_BACK));
  yield* voice.at('one more move');
  yield* enter(lemma);
  yield* voice.at('equal');
  yield* enter(equal);

  // Every future, and rules that look only at states.
  const futures = hidden(text({text: 'Any future list of moves: legal after u exactly when after v,', anchor: LEFT, position: px(13.6, 6.4)}));
  const end = hidden(text({text: 'and both end in the same place.', anchor: LEFT, position: px(13.6, 7.4)}));
  const length = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'u and v need not even have the same length', anchor: LEFT, position: px(13.6, 8.6)}));
  const capped = hidden(plate('“never more than 3 holes” carries over too', [14 * U, 1.3 * U], tint(COLOR.sky)));
  capped.position(px(20.6, 11.2));
  const looks = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'it only looks at states', position: px(20.6, 12.6)}));

  // "It goes beyond one move. Any whole sequence of future moves is legal
  // after one history exactly when it's legal after the other, and both end in
  // the same place. The two histories don't even need the same length."
  yield* voice.say('futures');
  yield* all(...[...u, uLabel, lemma, equal].map(node => to(node, 0, TIME.move)));
  yield* show([futures, end, length, capped, looks]);
  yield* voice.at('whole sequence');
  yield* enter(futures);
  yield* voice.at('same place');
  yield* enter(end);
  yield* voice.at('same length');
  yield* enter(length);

  // "Even a rule like never more than three holes carries over, because it only looks at states."
  yield* voice.say('capped');
  yield* voice.at('three holes');
  yield* enter(capped);
  yield* voice.at('only looks');
  yield* enter(looks);
});
