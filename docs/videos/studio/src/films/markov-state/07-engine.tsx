// Chapter 7 of the Markov-state film, "Chance and the engine": with fairly
// shuffled bags the next piece's chance depends only on the state; the Rust
// engine keeps more (the bag's hidden order and its seed), and takes the
// announced piece out early, which Lean shows lines up with the formal bag.
import {all} from '@canvas-commons/core';

import {arrow, box, heading, plate, text, tint} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {drawArrow, enter, enterEach, hidden, note, to, undrawnArrow} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {BAG, bagAbove, playedFrom} from '../../components/tetris/pieces';
import {CHAPTERS, chapter} from './film';
import {KEEP_BAG} from './data';

export default chapter(7, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[6]!.title));
  const show = screens(view);
  view.add(head);

  // The draw law.
  const law = hidden(text({fontSize: TYPE.large, text: 'chance of the next piece = 1 ÷ (pieces left), or 0 if it is used', position: px(16, 5.8)}));
  const bag = bagAbove(playedFrom(KEEP_BAG), 16, 8.4, {size: 1.4 * U, pitch: 1.52 * U});
  const odds = BAG.map((name, i) => hidden(text({fontSize: TYPE.large, text: KEEP_BAG.includes(name) ? `1/${KEEP_BAG.length}` : '0', position: px(16 + (i - 3) * 1.52, 10.2)})));
  const state = hidden(text({fill: COLOR.second, text: 'This depends only on the state, too.', position: px(16, 11.8)}));

  // "What about chance? If each bag is shuffled fairly, the next piece has
  // probability one over the number left in the bag, and zero for pieces
  // already used. That depends only on the state too."
  yield* voice.say('chance');
  yield* show([law, bag, ...odds, state]);
  yield* enter(head);
  yield* voice.at('probability');
  // The one thing to notice here.
  note(4);
  yield* all(enter(law), enter(bag));
  yield* voice.at('one over');
  yield* enterEach(odds.filter((_, i) => KEEP_BAG.includes(BAG[i]!)), 0.1);
  yield* voice.at('zero');
  yield* enterEach(odds.filter((_, i) => !KEEP_BAG.includes(BAG[i]!)), 0.05);
  yield* voice.at('only on the state');
  yield* enter(state);

  // The engine keeps more.
  const outer = hidden(box([22 * U, 7.6 * U], null, {open: true}));
  outer.position(px(16, 9.8));
  const outerName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'what the Rust engine stores', position: px(16, 5.4)}));
  const ours = hidden(plate('our state: the board and the bag', [10 * U, 1.4 * U], tint(COLOR.sky)));
  ours.position(px(10.6, 8.6));
  const hidden1 = hidden(plate('the bag’s hidden order', [8 * U, 1.2 * U], null, {fontSize: TYPE.small}));
  hidden1.position(px(21.4, 8.2));
  const hidden2 = hidden(plate('its random seed', [8 * U, 1.2 * U], null, {fontSize: TYPE.small}));
  hidden2.position(px(21.4, 9.8));
  const unseen = hidden(text({fontSize: TYPE.small, text: 'These fix the next piece, but the player cannot see them.', position: px(16, 11.8)}));
  const every = hidden(text({text: 'Our game allows every legal deal, so surviving it covers every seed.', position: px(16, 15.0)}));

  // "The Rust engine stores more than our state. It keeps the bag's hidden
  // order, plus its random seed. Those fix the exact next piece, but the
  // player can't see them. Our game allows every legal deal, so surviving it
  // covers every seed."
  yield* voice.say('rust');
  yield* show([outer, outerName, ours, hidden1, hidden2, unseen, every]);
  yield* voice.at('stores more');
  yield* all(enter(outer), enter(outerName), enter(ours));
  yield* voice.at('hidden order');
  yield* enter(hidden1);
  yield* voice.at('random seed');
  yield* enter(hidden2);
  yield* voice.at('fix the exact');
  yield* enter(unseen);
  yield* voice.at('every legal');
  yield* enter(every);

  // The announced piece, put back.
  // The announced piece comes from those still in the bag.
  const announced = KEEP_BAG[0]!;
  const engineBag = bagAbove(playedFrom(KEEP_BAG.filter(name => name !== announced)), 9, 9.2);
  const engineName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: `the engine: the announced ${announced} already taken out`, position: px(9, 7.8)}));
  const back = undrawnArrow(arrow(px(13.0, 9.2), px(18.6, 9.2)));
  const backName = hidden(text({fontSize: TYPE.small, text: 'put it back', position: px(15.8, 8.5)}));
  const formalLeft = [...KEEP_BAG, announced].filter((name, i, all) => all.indexOf(name) === i);
  const formalBag = bagAbove(playedFrom(formalLeft as typeof KEEP_BAG), 23, 9.2);
  const formalName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the formal bag, before the draw', position: px(23, 7.8)}));
  const lined = hidden(text({text: 'The bags line up: decision_phase_bag_update, proved in Lean.', position: px(16, 12.0)}));

  // "The engine also takes the current piece out of the bag before you place
  // it. Put it back, and the bags line up. Lean proves that bookkeeping step
  // too."
  yield* voice.say('current');
  yield* show([engineBag, engineName, back, backName, formalBag, formalName, lined]);
  yield* voice.at('takes');
  yield* all(enter(engineBag), enter(engineName));
  yield* voice.at('put it back');
  yield* all(drawArrow(back), enter(backName), enter(formalBag), enter(formalName));
  yield* voice.at('lean proves');
  yield* all(to(engineName, STEP_BACK), enter(lined));
});
