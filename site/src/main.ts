// Wires the worker that plays the game to the views that show it.
import './styles.css';
import type { FromWorker, ToWorker } from './engine/protocol';
import type { Step } from './engine/session';
import AtlasWorker from './engine/worker.ts?worker&inline';
import { BoardView } from './ui/board-view';
import { computeLayout } from './ui/layout';
import { Runner } from './ui/runner';
import { StatusView } from './ui/status';
import { frameAt } from './ui/timeline';
import { applyTokens } from './ui/tokens';

const root = document.documentElement;
const board = new BoardView(document.querySelector<HTMLCanvasElement>('#board')!);
const status = new StatusView(document.querySelector<HTMLElement>('#status')!);
const motion = window.matchMedia('(prefers-reduced-motion: reduce)');

const worker = new AtlasWorker();
const send = (message: ToWorker): void => worker.postMessage(message);

let showing: { step: Step; t: number } | null = null;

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
}

function relayout(): void {
  const { cell, stacked } = computeLayout(window.innerWidth, window.innerHeight);
  applyTokens(root, cell, stacked);
  board.resize(cell);
  render();
}

const runner = new Runner({
  request: () => send({ type: 'next' }),
  show: (step, t) => {
    showing = { step, t };
    render();
  },
  reduced: () => motion.matches,
  visible: () => document.visibilityState === 'visible',
});

function frame(now: number): void {
  runner.tick(now);
  requestAnimationFrame(frame);
}

worker.onmessage = (event: MessageEvent<FromWorker>) => {
  const message = event.data;
  if (message.type === 'ready') requestAnimationFrame(frame);
  else if (message.type === 'step') runner.receive(message.step);
  else if (message.type === 'failed') status.fail();
};
worker.onerror = () => status.fail();

window.addEventListener('resize', relayout);
relayout();
send({ type: 'load' });
