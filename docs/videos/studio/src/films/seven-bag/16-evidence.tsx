// Chapter 16, "What is proved?": what the result says, what the Bend kernel
// has checked (the general theorem and two records), what rests on the two
// programs (every record and the coverage), what is still open (a kernel
// proof of the full check, and that the two games always agree), and the
// answer to the film's first question.
//
// The film must not present the result as a finished formal theorem: the
// ledger keeps the three kinds of evidence apart, and open items are drawn
// open (dashed, unfilled), as the base draws anything not yet settled.
import {Node} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {LEFT, arrow, box, commas, heading, plate, text, tint} from '../../components/base/base';
import {drawArrow, enter, enterEach, hidden, note, to, undrawnArrow} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {piece} from '../../components/tetris/pieces';
import {Well, miniBoard} from '../../components/tetris/well';
import {CERTIFICATE, CHECKS, PLAY, T_FIRST} from './data';
import {CHAPTERS, chapter} from './film';
import {EMPTY, screens} from './parts';

export default chapter(16, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[15]!.title));
  const show = screens(view);
  view.add(head);

  // The claim, its rules, and how strong the opponent is. The claim wears the fill of the ledger's "checked by
  // running programs" column, not the kernel's: that is how it stands.
  const claim = hidden(plate('Under these rules, the strategy survives every sequence of bags.', [22 * U, 1.5 * U], tint(COLOR.sky)));
  claim.position(px(16, 6.6));
  const rules = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'Ten columns, twenty rows, hard drops, no hold, no preview, pieces from bags of seven.', position: px(16, 8.2)}));
  const checked = hidden(text({text: 'Two programs checked every branch of the strategy.', position: px(16, 10.4)}));
  const opponent = hidden(text({text: 'The opponent may choose each piece after seeing our last move.', position: px(16, 11.6)}));

  // "Under these rules, the strategy survives every legal sequence of bags.
  // Two programs checked every branch of the strategy. The opponent can
  // choose each piece after seeing our last move."
  yield* voice.say('levels');
  yield* show([claim, rules, checked, opponent]);
  yield* all(enter(head), enter(claim), enter(rules));
  yield* voice.at('two programs');
  yield* enter(checked);
  yield* voice.at('opponent');
  yield* enter(opponent);

  // What a kernel checks, and the general theorem it checked.
  const steps = ['an argument', 'small steps', 'the kernel checks each one'].map((words, i) => {
    const node = hidden(plate(words, [7.4 * U, 1.3 * U], i === 2 ? tint(COLOR.sky) : null, {fontSize: TYPE.small}));
    node.position(px(6 + i * 10, 6.4));
    return node;
  });
  const links = [0, 1].map(i => undrawnArrow(arrow(px(9.9 + i * 10, 6.4), px(12.1 + i * 10, 6.4))));
  const theorem = hidden(plate('if the certificate passes the check, play never ends', [24 * U, 1.6 * U], tint(COLOR.lilac), {fontSize: TYPE.large}));
  theorem.position(px(16, 10.2));
  const byKernel = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the general theorem, checked by the Bend kernel', position: px(16, 11.7)}));

  // "A formal proof breaks an argument into steps that a small program called
  // a kernel can check. The Bend kernel verified the general theorem. If the
  // certificate passes the test, infinite play follows."
  yield* voice.say('kernel');
  // The theorem stays, stepped back, while the next line shows the two records it was checked on.
  view.add([theorem, byKernel]);
  yield* show([...steps, ...links]);
  yield* enter(steps[0]!);
  yield* voice.at('steps');
  yield* drawArrow(links[0]!, TIME.quick);
  yield* enter(steps[1]!);
  yield* voice.at('kernel');
  yield* drawArrow(links[1]!, TIME.quick);
  yield* enter(steps[2]!);
  yield* voice.at('general theorem');
  yield* all(...[...steps, ...links].map(node => to(node, STEP_BACK)), enter(byKernel));
  yield* voice.at('if');
  yield* enter(theorem);

  // The two records the kernel checked.
  const records = [EMPTY, T_FIRST[6]!.after].map((masks, i) => {
    const board = hidden(miniBoard(masks, COLOR.sky, 0.4 * U));
    board.position(px(5 + i * 6.2, 15.6));
    return board;
  });
  const recordNames = ['the opening', 'the next start'].map((words, i) => hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: words, position: px(7 + i * 6.2, 16.4)})));
  const twoOf = hidden(text({fontSize: TYPE.large, text: `2 of ${commas(CERTIFICATE.records)} records`, anchor: LEFT, position: px(17.4, 14.4)}));

  // "The proof checker also verified the actual opening and the next starting
  // board in our example. Those are two records out of more than two million."
  yield* voice.say('specific');
  yield* all(to(byKernel, STEP_BACK), to(theorem, STEP_BACK));
  yield* show([...records, ...recordNames, twoOf]);
  yield* voice.at('opening');
  yield* all(enter(records[0]!), enter(recordNames[0]!));
  yield* voice.at('next starting');
  yield* all(enter(records[1]!), enter(recordNames[1]!));
  yield* voice.at('two records');
  yield* enter(twoOf);

  // What is still open.
  const fullCheck = hidden(plate('a kernel proof that the whole certificate passes', [23.5 * U, 1.5 * U], null, {open: true, fontSize: TYPE.large}));
  fullCheck.position(px(16, 6.4));
  const forNow = hidden(text({text: 'For now, that rests on the two programs that replayed every record.', position: px(16, 8.0)}));
  const agree = hidden(plate('a proof that the Rust and Bend games always agree', [23.5 * U, 1.5 * U], null, {open: true, fontSize: TYPE.large}));
  agree.position(px(16, 11.0));
  const tested = hidden(text({text: `Tested instead on every move the strategy uses: ${commas(CHECKS.moves)} of them.`, position: px(16, 12.6)}));
  const openName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'dashed: not yet proved', position: px(16, 14.4)}));

  // "The proof checker still needs to establish that the entire certificate
  // passes. For now, the full result relies on the programs that read and
  // checked the files."
  yield* voice.say('gap');
  yield* all(to(theorem, 0, TIME.move), to(byKernel, 0, TIME.move));
  yield* show([fullCheck, forNow, agree, tested, openName]);
  yield* all(enter(fullCheck), enter(openName));
  yield* voice.at('for now');
  yield* enter(forNow);

  // "We also have no general proof that the Rust and Bend games agree on every
  // possible move. We tested their agreement on every move the strategy
  // uses."
  yield* voice.say('bridge');
  yield* voice.at('no general');
  yield* enter(agree);
  yield* voice.at('tested');
  yield* enter(tested);

  // The ledger.
  const ledger: {name: string; fill: string | null; open: boolean; items: string[]}[] = [
    {name: 'Proved by the kernel', fill: tint(COLOR.lilac), open: false, items: ['the general theorem', 'the opening record', 'one later record']},
    {name: 'Checked by running programs', fill: tint(COLOR.sky), open: false, items: [`all ${commas(CERTIFICATE.records)} records`, 'the coverage of the list']},
    {name: 'Still open', fill: null, open: true, items: ['a kernel proof of the full check', 'that the two games always agree']},
  ];
  const columns = ledger.map(({name, fill, open, items}, i) => {
    const node = hidden(new Node({position: px(6.6 + i * 9.4, 10)}));
    node.add(box([8.8 * U, 8.4 * U], fill, {open}));
    node.add(text({fontSize: TYPE.text, text: name, position: [0, -3.4 * U]}));
    items.forEach((item, k) => node.add(text({fontSize: TYPE.small, text: item, position: [0, (-1.6 + k * 1.2) * U]})));
    return node;
  });

  // "So here is the full account. Proved by the kernel: the general theorem,
  // and two records. Checked by running programs: every record, and the
  // coverage. Still open: a kernel proof of that full check, and a proof that
  // the two games always agree."
  yield* voice.say('ledger');
  yield* show(columns);
  for (const [i, cue] of ['proved', 'checked by', 'still open'].entries()) {
    yield* voice.at(cue);
    yield* enter(columns[i]!);
  }

  // The answer to the first question: the opening with its hole, both ways.
  const sides = [PLAY.tFirst, PLAY.sFirst].map((steps, i) => {
    const well = new Well(7, 0.62 * U);
    well.node.position(px(4.6 + i * 16.6, 14.2));
    well.set(steps.slice(0, 5));
    hidden(well.node);
    return {well, steps, hole: well.cross(0, 0)};
  });
  const firstName = ['T comes next', 'S comes next'].map((words, i) => hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: words, position: px(7.7 + i * 16.6, 9.0)})));
  /** The piece each side plays first, standing beside its well. */
  const coming = (['T', 'S'] as const).map((name, i) => {
    const shape = hidden(piece(name, {cell: 0.5 * U}));
    shape.position(px([12.6, 29.2][i]!, 8.0));
    return shape;
  });
  const yes = hidden(text({fontSize: TYPE.display, text: 'Yes.', position: px(16, 5.6)}));
  const safe = hidden(text({fontSize: TYPE.large, text: 'Every ending is a safe beginning.', position: px(16, 16.2)}));

  // "So would we leave that hole? Yes. Whichever piece comes next, we can
  // clear the row, finish the bag, and hand the next bag a board we already
  // know how to play."
  yield* voice.say('end');
  yield* show([...sides.map(side => side.well.node), ...firstName, ...coming, yes, safe]);
  yield* all(to(head, 0, TIME.move), ...sides.map(side => to(side.well.node, 1, TIME.move)), ...sides.map(side => to(side.hole, 1)));
  yield* voice.at('yes');
  note(4);
  yield* enter(yes);
  yield* voice.at('whichever');
  yield* all(enterEach(firstName, 0.2), enterEach(coming, 0.2));
  yield* voice.at('clear');
  yield* all(...sides.map((side, i) => side.well.drop(side.steps[5]!, undefined, i === 0 ? 2 : undefined)), ...coming.map(shape => to(shape, STEP_BACK)), ...sides.map(side => to(side.hole, 0)));
  yield* voice.at('finish');
  yield* all(...sides.map((side, i) => side.well.drop(side.steps[6]!, undefined, i === 0 ? 3 : undefined)));
  yield* voice.at('hand');
  yield* enter(safe);
  yield* voice.at(1, 0);
  yield* waitFor(1.4);
  yield* all(...[...sides.map(side => side.well.node), ...firstName, ...coming, yes, safe].map(node => to(node, 0, TIME.slow)));
});
