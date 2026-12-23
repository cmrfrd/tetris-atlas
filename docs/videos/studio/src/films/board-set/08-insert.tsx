// Chapter 8 of the BoardSet film, "Compose search and insertion": the same
// search; a match returns false; an absent key is encoded, appended and
// published; a full directory grows first; records never move.
import {all} from '@canvas-commons/core';

import {arrow, heading, plate, text, tint} from '../../components/base/base';
import {drawArrow, enter, hidden, note, undrawnArrow} from '../../components/base/motion';
import {COLOR, TIME, TYPE, U, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';

export default chapter(8, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[7]!.title));
  const box = (words: string, x: number, y: number, width = 8, fill: string | null = tint(COLOR.sky)) => {
    const node = hidden(plate(words, [width * U, 1.2 * U], fill, {fontSize: TYPE.small}));
    node.position(px(x, y));
    return node;
  };
  const search = box('search, as for a lookup', 16, 5.8, 9);
  const match = box('match: return false, add nothing', 8.4, 8.6, 9.6);
  const absent = box('absent: encode the key', 23.6, 8.6);
  const append = box('append the record to the arena', 23.6, 10.6);
  const publish = box('publish its tag and offset in the vacant slot', 23.6, 12.6, 11);
  // Growing comes before publishing: the box sits left of the publish step, its arrow pointing in.
  const grow = box('directory full? grow it, rebuild its entries', 9.2, 12.6, 11.6, null);
  const growArrow = undrawnArrow(arrow(px(15.1, 12.6), px(17.9, 12.6)));
  const stay = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'The records stay where they are in the arena.', position: px(16, 14.8)}));
  const ways = [undrawnArrow(arrow(px(13.5, 6.5), px(9.6, 7.9))), undrawnArrow(arrow(px(18.5, 6.5), px(22.4, 7.9)))];
  const downs = [undrawnArrow(arrow(px(23.6, 9.25), px(23.6, 9.95))), undrawnArrow(arrow(px(23.6, 11.25), px(23.6, 11.95)))];
  view.add([head, search, match, absent, append, publish, grow, stay, ...ways, ...downs, growArrow]);

  // "Insertion uses that same search. A match returns false without adding a
  // record. An absent key is encoded and appended; its tag and offset are
  // published in the vacant slot. If the directory must grow, rebuild its
  // entries and find a new slot first. Existing records stay in the arena."
  yield* voice.say('insert');
  yield* all(enter(head), enter(search));
  yield* voice.at('returns false');
  yield* drawArrow(ways[0]!, TIME.quick);
  yield* enter(match);
  yield* voice.at('absent key');
  yield* drawArrow(ways[1]!, TIME.quick);
  yield* enter(absent);
  yield* drawArrow(downs[0]!, TIME.quick);
  yield* enter(append);
  yield* voice.at('published');
  yield* drawArrow(downs[1]!, TIME.quick);
  // The one thing to notice here.
  note(4);
  yield* enter(publish);
  yield* voice.at('must grow');
  yield* enter(grow);
  yield* drawArrow(growArrow, TIME.quick);
  yield* voice.at('existing records');
  yield* enter(stay);
});
