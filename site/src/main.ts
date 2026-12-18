// Wires the worker that plays the game to the views that show it.
import './styles.css';
import type { FromWorker, ToWorker } from './engine/protocol';
import type { Step } from './engine/session';
import AtlasWorker from './engine/worker.ts?worker&inline';
import { BoardView } from './ui/board-view';
import { computeLayout, viewportSize } from './ui/layout';
import { MapView } from './ui/map-view';
import { Runner } from './ui/runner';
import { LOAD_FAILED, STOPPED, StatusView, formatCount } from './ui/status';
import { frameAt } from './ui/timeline';
import { applyTokens } from './ui/tokens';
import { Trail } from './ui/trail';

const root = document.documentElement;
const board = new BoardView(document.querySelector<HTMLCanvasElement>('#board')!);
const status = new StatusView(document.querySelector<HTMLElement>('#status')!);
const map = new MapView(document.querySelector<HTMLCanvasElement>('#map')!);
const resting = document.querySelector<HTMLElement>('#resting')!;
const visited = document.querySelector<HTMLElement>('#visited')!;
const trail = new Trail();
const motion = window.matchMedia('(prefers-reduced-motion: reduce)');

const worker = new AtlasWorker();
const send = (message: ToWorker): void => worker.postMessage(message);

let showing: { step: Step; t: number } | null = null;
let ready = false;
let rasterSize = 0;
/** The last bag-ending piece already added to the trail. */
let restedAt = 0;

function drawMap(): void {
  map.draw(trail);
  visited.textContent = formatCount(trail.visited);
}

function render(): void {
  if (!showing) {
    board.draw({ phase: 'rest', settled: new Array<number>(10).fill(0), live: null, flashRows: 0 });
    return;
  }
  const { step, t } = showing;
  const frame = frameAt(step, t, motion.matches);
  board.draw(frame);
  const settled = frame.phase === 'rest';
  status.update({
    pieces: step.index,
    lines: settled ? step.totalLines : step.totalLines - step.lines,
    remaining: step.remaining,
    current: settled ? null : step.piece,
  });
  // The marker moves only once the piece that ended a bag has settled.
  if (settled && step.restKey !== null && step.index > restedAt) {
    restedAt = step.index;
    trail.push(step.restKey);
    drawMap();
  }
}

function relayout(): void {
  const { width, height } = viewportSize(root, window);
  const { cell, stacked } = computeLayout(width, height);
  applyTokens(root, cell, stacked);
  board.resize(cell);
  const size = map.resize(cell);
  if (size !== rasterSize) {
    rasterSize = size;
    if (ready) send({ type: 'raster', size });
  }
  render();
  drawMap();
}

const runner = new Runner({
  request: () => send({ type: 'next' }),
  show: (step, t) => {
    showing = { step, t };
    render();
  },
  reduced: () => motion.matches,
  visible: () => document.visibilityState === 'visible',
  stalled: () => status.fail(STOPPED),
});

function frame(now: number): void {
  runner.tick(now);
  requestAnimationFrame(frame);
}

worker.onmessage = (event: MessageEvent<FromWorker>) => {
  const message = event.data;
  if (message.type === 'ready') {
    ready = true;
    resting.textContent = formatCount(message.boards);
    send({ type: 'raster', size: rasterSize });
    requestAnimationFrame(frame);
  } else if (message.type === 'raster') {
    // A resize may have overtaken this reply; keep only the current size.
    if (message.size === rasterSize) {
      map.setDensity(message.counts, message.size);
      drawMap();
    }
  } else if (message.type === 'step') {
    runner.receive(message.step);
  } else {
    status.fail(LOAD_FAILED);
  }
};
worker.onerror = () => status.fail(ready ? STOPPED : LOAD_FAILED);

window.addEventListener('resize', relayout);
relayout();
send({ type: 'load' });
