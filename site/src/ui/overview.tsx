import { useLayoutEffect, useRef } from 'react';
import { projectPartition } from '../engine/network';
import { Camera } from './camera';
import { Navigation } from './navigation';
import { NetworkFocus } from './network-focus';
import { Action } from './action';
import { CycleGuide } from './network-key';
import { diagram } from './network-layout';
import { Theme } from './theme';

// Keep the current group visible while zoomed in or comparing another
// position. A single background bitmap covers all groups and arcs.
export function Overview() {
  const { active } = NetworkFocus.get();
  const { displayed, close } = Navigation.get();
  const { adjust } = Camera.get();
  const { palette } = Theme.get();
  const ref = useRef<HTMLCanvasElement>(null);
  const size = diagram.size;
  const half = size / 2;
  useLayoutEffect(() => {
    const ctx = ref.current!.getContext('2d')!;
    const scale = ctx.canvas.width / size;
    ctx.setTransform(scale, 0, 0, scale, half * scale, half * scale);
    ctx.clearRect(-half, -half, size, size);
    ctx.strokeStyle = palette.rule;
    ctx.lineWidth = 2;
    for (const edge of diagram.links) ctx.stroke(new Path2D(edge.d));
    ctx.fillStyle = palette.muted;
    ctx.beginPath();
    for (const { x, y, refill } of diagram.dots) {
      const r = refill ? 13 : 6;
      ctx.moveTo(x + r, y);
      ctx.arc(x, y, r, 0, 2 * Math.PI);
    }
    ctx.fill();
  }, [half, size, palette]);
  const at = diagram.dots[active]!;
  const id = displayed?.source === 'index' ? projectPartition(displayed.current.state) : undefined;
  const other = id === undefined || id === active ? undefined : diagram.dots[id];
  return (
    <Action
      className="overview-map"
      onClick={() => {
        close();
        adjust('fit');
      }}
      aria-label="Return to the whole network"
    >
      <canvas ref={ref} width={300} height={300} />
      <svg viewBox={`-${half} -${half} ${size} ${size}`} aria-hidden="true">
        <CycleGuide current={active} miniature />
        {other && (
          <circle
            cx={other.x}
            cy={other.y}
            r={size * 0.035}
            fill="var(--paper)"
            stroke="var(--graphite)"
            strokeWidth={size * 0.014}
          />
        )}
        <circle
          cx={at.x}
          cy={at.y}
          r={size * 0.042}
          fill="var(--live)"
          stroke="var(--paper)"
          strokeWidth={size * 0.01}
        />
      </svg>
    </Action>
  );
}
