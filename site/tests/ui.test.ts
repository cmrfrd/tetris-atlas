import { readFileSync, readdirSync } from 'node:fs';
import { expect, test } from 'vitest';
import { Family } from '../src/engine/family';
import { Session, type Step } from '../src/engine/session';
import { computeLayout, viewportSize } from '../src/ui/layout';
import { Runner, STALL_MS } from '../src/ui/runner';
import { bagMarks, bagsOpened, formatCount } from '../src/ui/status';
import { frameAt, stepDuration } from '../src/ui/timeline';
import { COLOR, applyTokens, contrast, lineWidth } from '../src/ui/tokens';
import { readGaps } from './fixture';

// Real steps from a deterministic game: the first that clears a row and the
// first that does not.
const steps: Step[] = (() => {
  let seed = 11;
  const random = (): number => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x80000000;
  };
  const session = new Session(Family.decode(readGaps()), random);
  return Array.from({ length: 28 }, () => session.next());
})();
const clearing = steps.find((s) => s.lines > 0)!;
const quiet = steps.find((s) => s.lines === 0)!;
const step = (index: number): Step => ({ ...quiet, index });

test('contrast', () => {
  expect(contrast(COLOR.graphite, COLOR.paper)).toBeGreaterThanOrEqual(4.5); // text
  expect(contrast(COLOR.chalk, COLOR.paper)).toBeGreaterThanOrEqual(3); // live piece
  expect(contrast(COLOR.graphite, COLOR.chalk)).toBeGreaterThanOrEqual(4.5); // letter on its tile
});

test('design values appear only in tokens.ts', () => {
  const files = [
    'src/styles.css',
    'index.html',
    'src/main.ts',
    ...readdirSync('src/ui').map((f) => `src/ui/${f}`),
  ].filter((f) => f !== 'src/ui/tokens.ts');
  for (const f of files) {
    const text = readFileSync(f, 'utf8');
    expect(text, f).not.toMatch(/#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(/);
    expect(text, f).not.toMatch(/font-size:\s*[\d.]+px/);
    expect(text, f).not.toMatch(/border-radius|box-shadow|gradient\(/);
  }
});

test('line weight', () => {
  expect([12, 14, 26, 28].map(lineWidth)).toEqual([1, 1, 2, 2]);
});

test('layout', () => {
  expect(computeLayout(1440, 900)).toEqual({ cell: 26, stacked: false });
  expect(computeLayout(375, 812)).toEqual({ cell: 17, stacked: true });
  expect(computeLayout(700, 360)).toEqual({ cell: 14, stacked: true });
  expect(computeLayout(280, 500).cell).toBe(12);
});

test('bag marks after L O I with Z current', () => {
  // L, O, I, Z have left the bag: 127 - 32 - 1 - 2 - 8 = 84
  expect(bagMarks(84, 'Z').map((m) => m.mark)).toEqual([
    'played', 'waiting', 'played', 'played', 'waiting', 'waiting', 'current',
  ]);
});

test('bag marks before the first piece are all waiting', () => {
  expect(bagMarks(127, null).every((m) => m.mark === 'waiting')).toBe(true);
});

test('counts', () => {
  expect(formatCount(48213)).toBe('48,213');
  expect(formatCount(0)).toBe('0');
  expect([0, 1, 7, 8].map(bagsOpened)).toEqual([0, 1, 1, 2]);
});

test('timeline', () => {
  const s = clearing;
  expect(stepDuration(quiet, false)).toBe(600);
  expect(stepDuration(s, false)).toBe(800);
  expect(stepDuration(s, true)).toBe(480);
  expect(frameAt(s, 0, false).live).not.toBeNull();
  expect(frameAt(s, 0, false).live!.cells.length).toBe(4);
  expect(frameAt(s, 0, false).settled).toEqual(s.before);
  expect(frameAt(s, 500, false).flashRows).toBe(s.fullRows);
  expect(frameAt(s, 500, false).settled).toEqual(s.landed);
  expect(frameAt(s, 799, false).settled).toEqual(s.after);
  expect(frameAt(s, 799, false).live).toBeNull();
  expect(frameAt(s, 100, true).live!.offsetRows).toBe(0); // reduced motion: no fall
  expect(frameAt(s, 400, true).flashRows).toBe(0); // and no flash
  expect(frameAt(s, 400, true).settled).toEqual(s.after);
});

test('the live piece starts at the top of the well and ends on its landing cells', () => {
  const top = Math.max(...frameAt(quiet, 0, false).live!.cells.map(([, row]) => row));
  expect(top + frameAt(quiet, 0, false).live!.offsetRows).toBe(19);
  expect(frameAt(quiet, 469.999, false).live!.offsetRows).toBeLessThan(0.01);
});

test('runner waits for a slow move and never skips or repeats', () => {
  const shown: number[] = [];
  let requests = 0;
  const r = new Runner({
    request: () => requests++,
    show: (s) => {
      if (shown.at(-1) !== s.index) shown.push(s.index);
    },
    reduced: () => false,
    visible: () => true,
  });
  r.tick(0);
  expect(requests).toBe(1);
  r.tick(5000);
  expect(shown).toEqual([]); // nothing arrived: the board waits
  expect(requests).toBe(1); // and does not ask twice
  r.receive(step(1));
  r.tick(5001);
  r.tick(9000); // step 1 long finished, step 2 not here
  expect(shown).toEqual([1]);
  r.receive(step(2));
  r.tick(9001);
  r.receive(step(3));
  r.tick(20000);
  r.tick(20001);
  expect(shown).toEqual([1, 2, 3]);
  expect(r.shown).toBe(3);
});

test('runner does not catch up after the tab was hidden', () => {
  let visible = true;
  const shown: number[] = [];
  const r = new Runner({
    request: () => {},
    show: (s) => {
      if (shown.at(-1) !== s.index) shown.push(s.index);
    },
    reduced: () => false,
    visible: () => visible,
  });
  r.receive(step(1));
  r.tick(0);
  visible = false;
  r.receive(step(2));
  r.tick(3_600_000); // an hour hidden
  expect(shown).toEqual([1]);
  visible = true;
  r.tick(3_600_001);
  expect(shown).toEqual([1, 2]); // one piece, not a burst
});

// --- added after the whole-branch review ---

test('stacked: margin, title, gap, board and a bottom margin fit the height', () => {
  for (let height = 300; height <= 520; height++) {
    const { cell, stacked } = computeLayout(700, height);
    if (!stacked || cell === 12) continue; // 12 is the floor; below it the page scrolls
    expect((1 + 2 + 1 + 20 + 1) * cell, `height ${height}`).toBeLessThanOrEqual(height);
  }
});

test('the layout width excludes a classic scrollbar', () => {
  expect(viewportSize({ clientWidth: 360 }, { innerHeight: 812 })).toEqual({ width: 360, height: 812 });
});

test('a piece whose turn ended while frames were stopped still gets its final frame', () => {
  let visible = true;
  const frames: [number, number][] = [];
  const r = new Runner({
    request: () => {},
    show: (s, t) => frames.push([s.index, t]),
    reduced: () => false,
    visible: () => visible,
  });
  r.receive(step(7));
  r.tick(0); // piece 7 is in its hold
  visible = false;
  r.receive(step(8));
  r.tick(100);
  visible = true;
  r.tick(3_600_000); // an hour later
  const lastOfSeven = frames.filter(([index]) => index === 7).at(-1)!;
  expect(lastOfSeven[1]).toBe(stepDuration(step(7), false)); // its settled frame was shown
  expect(frames.at(-1)![0]).toBe(8);
});

test('the runner reports a stall after thirty seconds of frames with no move', () => {
  let stalls = 0;
  const r = new Runner({
    request: () => {},
    show: () => {},
    reduced: () => false,
    visible: () => true,
    stalled: () => stalls++,
  });
  let now = 0;
  for (; now < STALL_MS - 1000; now += 16) r.tick(now);
  expect(stalls).toBe(0);
  for (; now < STALL_MS + 2000; now += 16) r.tick(now);
  expect(stalls).toBe(1); // once, not every frame
});

test('time the machine spent asleep does not count as a stall', () => {
  let stalls = 0;
  const r = new Runner({
    request: () => {},
    show: () => {},
    reduced: () => false,
    visible: () => true,
    stalled: () => stalls++,
  });
  r.tick(0);
  r.tick(16);
  r.tick(7_200_000); // two hours between frames
  expect(stalls).toBe(0);
  r.receive(step(1));
  r.tick(7_200_016);
  expect(stalls).toBe(0);
});

test('the legend marks use the same radius as the marks on the map', () => {
  const set = new Map<string, string>();
  const root = { style: { setProperty: (k: string, v: string) => set.set(k, v) }, dataset: {} };
  applyTokens(root as unknown as HTMLElement, 28, false);
  expect(set.get('--mark')).toBe('7px'); // a quarter cell
  expect(set.get('--line')).toBe('2px');
});
