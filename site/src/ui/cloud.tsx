import { useLayoutEffect, useRef } from 'react';
import { Theme } from './theme';

// A visible page is independent of how records are packed on disk.
const ROWS = 4;
const COLUMNS = 50;
export const POSITIONS_PER_PAGE = ROWS * COLUMNS;

interface Props {
  start: number;
  count: number;
  index?: number;
  onChoose: (index: number) => void;
  onHover: (index?: number) => void;
}

/** Each dot addresses one board. Leave unused slots on the last page blank. */
export function Cloud({ start, count, index, onChoose, onHover }: Props) {
  const { palette } = Theme.get();
  const canvas = useRef<HTMLCanvasElement>(null);
  const cursor = useRef<HTMLSpanElement>(null);
  const locate = useRef<(x: number, y: number) => number | undefined>(() => undefined);

  useLayoutEffect(() => {
    const target = canvas.current!;
    const dot = cursor.current!;
    let paintedWidth = 0;
    let paintedHeight = 0;
    const paint = () => {
      const { width, height } = target.getBoundingClientRect();
      // The observer also reports the initial size. Keep any preview opened since first paint.
      if (!width || !height || (width === paintedWidth && height === paintedHeight)) return;
      paintedWidth = width;
      paintedHeight = height;
      dot.hidden = true;
      onHover(undefined);

      const dpr = Math.min(2, window.devicePixelRatio);
      const px = Math.round(width * dpr);
      const py = Math.round(height * dpr);
      if (target.width !== px) target.width = px;
      if (target.height !== py) target.height = py;
      const context = target.getContext('2d')!;
      const dx = width / COLUMNS;
      const dy = height / ROWS;
      const xAt = (i: number) => ((i % COLUMNS) + 0.5) * dx;
      const yAt = (i: number) => (Math.floor(i / COLUMNS) + 0.5) * dy;
      const radius = Math.min(1.8, dx / 4, dy / 4);
      const selectedRadius = Math.min(3, dx / 2, dy / 2);
      context.setTransform(px / width, 0, 0, py / height, 0, 0);
      context.clearRect(0, 0, width, height);
      const mark = (slot: number, radius: number) => {
        const x = xAt(slot);
        const y = yAt(slot);
        context.moveTo(x + radius, y);
        context.arc(x, y, radius, 0, Math.PI * 2);
      };
      context.beginPath();
      for (let i = 0; i < count; i++) mark(i, radius);
      context.fillStyle = palette.dots;
      context.fill();
      if (index !== undefined) {
        context.beginPath();
        mark(index - start, selectedRadius);
        context.fillStyle = palette.live;
        context.fill();
      }

      locate.current = (x, y) => {
        if (x < 0 || y < 0 || x >= width || y >= height) return;
        const slot = Math.floor(y / dy) * COLUMNS + Math.floor(x / dx);
        if (slot >= count) return;
        dot.style.transform = `translate(${xAt(slot)}px, ${yAt(slot)}px)`;
        return start + slot;
      };
    };
    const observer = new ResizeObserver(paint);
    observer.observe(target);
    paint();
    return () => observer.disconnect();
  }, [index, count, start, onHover, palette]);

  return (
    <>
      <canvas
        ref={canvas}
        data-first={start}
        data-count={count}
        aria-label={`Positions ${start + 1} through ${start + count}`}
        onPointerMove={(e) => {
          if (e.pointerType === 'touch') return;
          const rank = locate.current(e.nativeEvent.offsetX, e.nativeEvent.offsetY);
          cursor.current!.hidden = rank === undefined;
          onHover(rank);
        }}
        onPointerLeave={() => {
          cursor.current!.hidden = true;
          onHover(undefined);
        }}
        onClick={(e) => {
          const rank = locate.current(e.nativeEvent.offsetX, e.nativeEvent.offsetY);
          if (rank === undefined) return;
          cursor.current!.hidden = true;
          onChoose(rank);
        }}
      />
      <span className="position-cursor" ref={cursor} hidden aria-hidden="true" />
    </>
  );
}
