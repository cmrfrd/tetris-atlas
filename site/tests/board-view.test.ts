import { expect, test, vi } from 'bun:test';
import { browserGlobals } from './globals';
import { draw, initState, ROWS } from '../src/engine/board';
import { stateId } from '../src/engine/state-id';
import { placement } from '../src/engine/routes';
import { landing, occupied } from '../src/engine/stack';
import { boardView } from '../src/ui/board-view';
import { BEAT, LAND, timeline, turnTiming } from '../src/ui/timeline';
import { PALETTES, PIECE_COLOR } from '../src/ui/tokens';

test.each([0, 1, 2, 3, 4])('landing and frame timing for %i cleared rows', (lines) => {
  const state = initState();
  state.board.fill((1 << lines) - 1, 1);
  const edge = placement(stateId(state), draw(state, 'I')!, { rotation: 1, column: 0 });
  expect(edge.lines).toBe(lines);
  const at = timeline(landing(edge), edge.lines);
  const clear = LAND + (lines ? BEAT.flash : 0);
  expect(at(0).offset).toBe(16);
  expect(at(-1)).toEqual(at(0));
  expect(at(LAND / 2).offset).toBeCloseTo(10.2);
  expect(at(clear + 1)).toEqual(at(clear));
  expect(at(LAND - 1).flash).toBe(false);
  expect(at(LAND)).toEqual({ offset: 0, flash: lines > 0, settled: lines === 0 });
  expect(at(clear - 1).settled).toBe(false);
  expect(at(clear - 1).flash).toBe(lines > 0);
  expect(at(clear)).toEqual({ offset: 0, flash: false, settled: true });
  const normal = turnTiming(edge, 1);
  expect(normal.wait).toBe(540);
  expect(normal.duration).toBe(clear + BEAT.rest);
  expect(turnTiming(edge, 3).frame(LAND / 2)).toBe(LAND / 2);
  expect(at(normal.frame(LAND)).flash).toBe(lines > 0);
  for (const rate of [4, 8]) {
    const fast = turnTiming(edge, rate);
    expect(fast.wait).toBeGreaterThan(0);
    expect(fast.wait + fast.duration).toBe(normal.wait + normal.duration);
    expect(fast.duration / rate).toBe(65);
    expect(fast.frame(fast.duration / 2)).toBe(LAND / 2);
    expect(fast.frame(fast.duration)).toBe(normal.duration);
    expect(fast.frame(fast.duration + 1)).toBe(normal.duration);
    for (let time = 0; time <= fast.duration; time++)
      expect(at(fast.frame(time)).flash).toBe(false);
    expect(at(fast.frame(fast.duration)).settled).toBe(true);
  }
});

function recordingCanvas(devicePixelRatio: number) {
  const paths: string[] = [];
  class Path2D {
    constructor(readonly d: string) {
      paths.push(d);
    }
  }
  const saved: number[] = [];
  const colors: [string, number][] = [];
  const context = {
    lineWidth: 0,
    lineCap: '',
    lineJoin: '',
    strokeStyle: '',
    fillStyle: '',
    globalAlpha: 1,
    fill: vi.fn((face: Path2D) => {
      colors.push([context.fillStyle, context.globalAlpha]);
      return face.d;
    }),
    stroke: vi.fn(),
    fillRect: vi.fn(),
    strokeRect: vi.fn(),
    setTransform: vi.fn(),
    clearRect: vi.fn(),
    translate: vi.fn(),
    save: () => saved.push(context.globalAlpha),
    restore: () => {
      context.globalAlpha = saved.pop()!;
    },
  };
  const canvas = {
    getContext: (kind: string) => kind === '2d' ? context : null,
  } as unknown as HTMLCanvasElement;
  return { ...browserGlobals({ devicePixelRatio, Path2D }), canvas, context, paths, colors, saved };
}

test('resize corrects either dimension without resetting an unchanged canvas', () => {
  using view = recordingCanvas(1);
  const { canvas } = view;
  canvas.width = 100;
  canvas.height = 50;
  boardView(canvas, 100, PALETTES.light, []);
  expect(canvas.height).toBe(200);
  canvas.width = 10;
  boardView(canvas, 100, PALETTES.light, []);
  expect(canvas.width).toBe(100);
  // A write to either dimension clears a real canvas, even if the size is unchanged.
  Object.freeze(canvas);
  boardView(canvas, 100, PALETTES.light, []);
});

test('a paused indexed board paints only its stack and caps the backing size', () => {
  using view = recordingCanvas(3);
  const { canvas, context, colors } = view;
  const paint = boardView(canvas, 100.4, PALETTES.dark, [{ piece: null, cells: [[0, 0]] }]);
  expect([canvas.width, canvas.height]).toEqual([201, 402]);
  expect(context.setTransform).toHaveBeenCalledWith(20.1, 0, 0, 20.1, 0, 402);
  expect(context.lineWidth).toBeCloseTo(3 / 20.1 + 0.035);
  expect(context.strokeStyle).toBe(PALETTES.dark.ink);
  expect(context.lineCap).toBe('round');
  expect(context.lineJoin).toBe('round');
  paint(0);
  expect(context.clearRect).toHaveBeenCalledWith(0, -20, 10, 20);
  expect(colors).toEqual([[PALETTES.dark.live, 1]]);
  expect(context.stroke).toHaveBeenCalledTimes(1);
  expect(context.translate).not.toHaveBeenCalled();
});

test('without a clear the ghost disappears precisely at contact', () => {
  const state = initState();
  state.board[0] = 1;
  const edge = placement(stateId(state), draw(state, 'I')!, { rotation: 0, column: 0 });
  using view = recordingCanvas(1);
  const { canvas, context, colors } = view;
  const paint = boardView(canvas, 100, PALETTES.dark, [{ piece: null, cells: [[0, 0]] }], edge);
  paint(0);
  expect(context.translate).toHaveBeenCalledWith(0, -18);
  expect(colors).toEqual([[PALETTES.dark.live, 1], [PIECE_COLOR.I, 0.32], [PIECE_COLOR.I, 1]]);
  colors.length = 0;
  paint(LAND);
  expect(view.saved).toHaveLength(0);
  expect(colors).toEqual([[PALETTES.dark.live, 1], [PIECE_COLOR.I, 1]]);
  expect(context.fillRect).not.toHaveBeenCalled();
  expect(context.clearRect.mock.calls).toEqual([[0, -20, 10, 20], [0, -20, 10, 20]]);
});

test('a piece rescued by a clear never starts below its own landing', () => {
  const state = initState();
  state.board.fill(1 << (ROWS - 2));
  state.board[0] = 1 << (ROWS - 4);
  const edge = placement(stateId(state), draw(state, 'I')!, { rotation: 1, column: 0 });
  const at = timeline(landing(edge), edge.lines);
  expect(at(0).offset).toBe(0);
  expect(at(LAND / 2).offset).toBe(0);
  expect(at(LAND).flash).toBe(true);
});

test('the painter compacts once after the flash and can still replay the landing', () => {
  const state = initState();
  state.board.fill(0b0101, 1);
  const edge = placement(stateId(state), draw(state, 'I')!, { rotation: 1, column: 0 });
  const stack = [{ piece: null, cells: occupied(state.board) }];
  using view = recordingCanvas(1);
  const { canvas, context, paths } = view;
  const { fill, fillRect: flash } = context;
  const paint = boardView(canvas, 100, PALETTES.light, stack, edge);
  expect([canvas.width, canvas.height]).toEqual([100, 200]);
  paint(0);
  expect(paths).toHaveLength(4); // Fill and outline for just the stack and the falling piece.
  expect(flash).not.toHaveBeenCalled();
  paint(LAND);
  expect(flash.mock.calls).toEqual([[0, -1, 10, 1], [0, -3, 10, 1]]);
  expect(paths).toHaveLength(4);
  expect(context.strokeRect.mock.calls).toEqual(flash.mock.calls);
  expect(context.fillStyle).toBe(PALETTES.light.flash);
  const landed = fill.mock.lastCall![0];
  paint(LAND + BEAT.flash);
  expect(fill.mock.lastCall![0].d).toBe('M0 -1h1v1h-1ZM0 -2h1v1h-1Z');
  paint(LAND + BEAT.flash + BEAT.rest);
  paint(LAND);
  expect(fill.mock.lastCall![0]).toBe(landed);
  expect(paths).toHaveLength(6); // Only two surviving I cells remain after compaction.
});
