import { useLayoutEffect, useRef } from 'react';
import { projectPartition } from '../engine/network';
import { Camera } from './camera';
import { drawLayout } from './draw-layout';
import { Silhouette } from './graphics';
import { Navigation } from './navigation';
import { NetworkFocus } from './network-focus';
import { Action } from './action';
import { CycleGuide } from './network-key';
import { diagram, projectRoute } from './network-layout';
import { Theme } from './theme';
import { PIECE_COLOR } from './tokens';

const PREVIEW_SIZE = 560;

/** Use only the confirmed board’s direct moves, including while another position loads. */
export function InteractivePreview() {
  const { displayed } = Navigation.get();
  if (!displayed) return null;
  const { current, selected } = displayed;
  const { root, branches } = drawLayout(current, undefined, 1, PREVIEW_SIZE, PREVIEW_SIZE);
  const half = PREVIEW_SIZE / 2;
  return (
    <svg
      className="interactive-preview"
      viewBox={`-${half} -${half} ${PREVIEW_SIZE} ${PREVIEW_SIZE}`}
      aria-hidden="true"
    >
      {branches.map(({ edge, x, y, size }) => {
        const color = PIECE_COLOR[edge.piece];
        const active = edge === selected;
        return (
          <g key={edge.piece} data-selected={active || undefined}>
            <line x2={x} y2={y} stroke={color} strokeWidth={active ? 13 : 8} />
            <circle
              cx={x / 2}
              cy={y / 2}
              r={active ? 23 : 17}
              fill={color}
              stroke="var(--ink)"
              strokeWidth={4}
            />
            <g transform={`translate(${x} ${y})`}>
              <Silhouette size={size} placement={edge} phase="landing" />
            </g>
          </g>
        );
      })}
      <g color="var(--live)">
        <Silhouette size={root.size} board={current.state.board} />
      </g>
    </svg>
  );
}

// Repaint only the short draw path on hover. The full family graph stays on canvas.
export function Overview() {
  const { active, tree: { routes = [] } = {} } = NetworkFocus.get();
  const { scene, displayed, showNetwork } = Navigation.get();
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
  const saved = scene && projectPartition(scene.current.state);
  const other = saved === undefined || saved === active ? undefined : diagram.dots[saved];
  const visibleRoutes = routes.filter((r) => r.path[0]?.from === displayed?.current.id);
  return (
    <Action
      className="overview-map"
      waitForMove
      onClick={() => {
        showNetwork();
        adjust('fit', false);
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
        {visibleRoutes.map((route) => (
          <g className="preview-route" data-route={route.code} key={route.code}>
            {projectRoute(active, route.path).map(({ piece, to, d }) => {
              const dot = diagram.dots[to]!;
              return (
                <g key={to} data-piece={piece} data-to={to} color={PIECE_COLOR[piece]}>
                  <path d={d} stroke="var(--ink)" strokeWidth={size * 0.034} />
                  <path d={d} stroke="currentColor" strokeWidth={size * 0.019} />
                  <circle cx={dot.x} cy={dot.y} r={size * 0.021} fill="currentColor" />
                </g>
              );
            })}
          </g>
        ))}
        <circle
          cx={at.x}
          cy={at.y}
          r={size * (visibleRoutes.length ? 0.022 : 0.042)}
          fill="var(--live)"
          stroke="var(--paper)"
          strokeWidth={size * 0.01}
        />
      </svg>
    </Action>
  );
}
