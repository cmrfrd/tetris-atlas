import { Popover } from '@base-ui/react/popover';
import { ArrowRight, X } from 'lucide-react';
import { useRef } from 'react';
import { DrawBadge } from './draw-arrow';
import type { Branch } from './draw-layout';
import { DrawTree } from './draw-tree';
import { Silhouette } from './graphics';
import { clearLabel, StateFacts } from './state-info';
import { type Destination, MIN_THUMBNAIL, TIP_LENGTH } from './state-rings';
import { PIECE_COLOR } from './tokens';

/** Give boards priority over badges, badges over the visible curves, and
 * visible curves over wider tap targets. All three layers share one hit test.
 * Each move is also reachable through its destination's keyboard control. */
export function DrawLinks() {
  const { rings, routes, trace, traceMove, choose } = DrawTree.get();
  if (!rings) return null;
  const hits = [];
  const curves = [];
  const labels = [];
  const { links } = rings;
  for (const [index, link] of links.entries()) {
    const {
      via: { edge },
      target,
      badge,
      d,
    } = link;
    const color = PIECE_COLOR[edge.piece];
    const lit = routes.length
      ? routes.some(
          (r) =>
            r.path.includes(edge) ||
            target.paths.some((p) => p.edge === edge && p.code.startsWith(r.code)),
        )
      : undefined;
    hits.push(
      <path
        key={index}
        data-move={index}
        d={d}
        stroke="transparent"
        strokeWidth={Math.min(12, target.size * 0.85)}
      />,
    );
    curves.push(
      <path
        key={index}
        className="draw-link"
        data-from={edge.from}
        data-to={edge.to}
        data-piece={edge.piece}
        data-move={index}
        data-lit={lit}
        d={d}
        stroke={color}
        strokeWidth={link.width}
        markerEnd={`url(#draw-${edge.piece})`}
      />,
    );
    if (badge)
      labels.push(
        <g
          key={index}
          className="badge"
          data-move={index}
          data-lit={lit}
          transform={`translate(${badge.x} ${badge.y})`}
        >
          <DrawBadge piece={edge.piece} radius={badge.r} />
        </g>,
      );
  }
  function hit(target: EventTarget) {
    const index = (target as Element).closest('[data-move]')?.getAttribute('data-move');
    if (index != null) return links[Number(index)];
  }
  return (
    <g
      className="draw-links"
      aria-hidden="true"
      onPointerMove={(event) => {
        if (event.pointerType === 'touch' || event.buttons) return;
        const link = hit(event.target);
        if (link) traceMove(link, event.clientX, event.clientY);
      }}
      onPointerLeave={() => trace()}
      onClick={(event) => {
        const link = hit(event.target);
        if (!link || event.defaultPrevented) return;
        const anchor = event.currentTarget.ownerSVGElement?.querySelector<SVGGElement>(
          `.choice[data-target="${link.via.edge.to}"]`,
        );
        if (anchor) choose(link.target, anchor, link.via);
      }}
    >
      <defs>
        {Object.entries(PIECE_COLOR).map(([piece, color]) => (
          <marker
            key={piece}
            id={`draw-${piece}`}
            orient="auto"
            refX="0"
            refY="0"
            viewBox="-0.4 -2.3 4.6 4.6"
            markerWidth="4.6"
            markerHeight="4.6"
          >
            <path
              d={`M0,-0.48V-1.85L${TIP_LENGTH},0L0,1.85V0.48`}
              fill={color}
              stroke="var(--ink)"
              strokeWidth=".3"
              strokeLinejoin="round"
            />
          </marker>
        ))}
      </defs>
      {hits}
      {curves}
      {labels}
    </g>
  );
}

export function PathList({ branches }: { branches: Branch[] }) {
  return (
    <div className="route-list">
      {branches.map((branch) => (
        <Order key={branch.code} branch={branch} />
      ))}
    </div>
  );
}

function Order({ branch }: { branch: Branch }) {
  return (
    <span className="draw-order" aria-hidden="true">
      {branch.path.map(({ piece }, index) => (
        <span key={index}>
          {index > 0 && <ArrowRight />}
          <b style={{ background: PIECE_COLOR[piece] }}>{piece}</b>
        </span>
      ))}
    </span>
  );
}

/** The settled state is shared, but landing artwork, stack colors and undo
 * history depend on the incoming path. Never play an arbitrary representative. */
export function PathPicker() {
  const {
    is: tree,
    picker,
    dismiss,
    inspector: {
      live,
      game: { selectPath },
    },
  } = DrawTree.get();
  const initial = useRef<HTMLButtonElement>(null);
  if (!picker) return null;
  const {
    anchor,
    preferred,
    target: { paths },
  } = picker;
  const { edge } = paths[0]!;
  return (
    <Popover.Root
      open
      modal
      onOpenChange={(open, { reason }) => {
        if (open) return;
        dismiss();
        if (reason === 'escape-key')
          requestAnimationFrame(() => anchor.focus({ preventScroll: true }));
      }}
    >
      <Popover.Portal>
        <Popover.Positioner
          className="popover"
          anchor={anchor}
          side="right"
          sideOffset={10}
          collisionPadding={8}
          collisionAvoidance={{ align: 'shift' }}
        >
          <Popover.Popup
            className="path-picker"
            finalFocus={false}
            initialFocus={initial}
            onKeyDown={(event) => {
              if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
              event.preventDefault();
              const rows = Array.from(
                event.currentTarget.querySelectorAll<HTMLButtonElement>('[data-route]'),
              );
              const i = rows.indexOf(document.activeElement as HTMLButtonElement);
              rows.at((i + (event.key === 'ArrowUp' ? -1 : 1)) % rows.length)?.focus();
            }}
          >
            <Popover.Title>Choose a path</Popover.Title>
            <Popover.Description className="sr-only">
              {paths.length} paths to State ID {edge.to}
            </Popover.Description>
            <StateFacts id={edge.to} {...edge.after} />
            <div className="path-options" onPointerLeave={() => (tree.compare = undefined)}>
              {paths.map((path) => (
                <button
                  key={path.code}
                  ref={path === (preferred ?? paths[0]) ? initial : undefined}
                  data-route={path.code}
                  aria-label={`${live ? 'Play' : 'Inspect'} ${[...path.code].join(' → ')}`}
                  aria-description={
                    path.path
                      .filter((e) => e.lines)
                      .map((e) => `${e.piece} · ${clearLabel(e.lines)}`)
                      .join(', ') || undefined
                  }
                  onPointerEnter={({ pointerType }) => {
                    if (pointerType !== 'touch') tree.compare = path;
                  }}
                  onFocus={() => (tree.compare = path)}
                  onBlur={() => (tree.compare = undefined)}
                  onClick={() => {
                    dismiss();
                    selectPath(path.path);
                  }}
                >
                  <Order branch={path} />
                  <span className="route-boards">
                    {path.path.map((step, i) => (
                      <svg key={i} viewBox="-31 -30 62 60" aria-hidden="true">
                        <Silhouette size={48} placement={step} phase="landing" />
                      </svg>
                    ))}
                  </span>
                </button>
              ))}
            </div>
            <Popover.Close className="path-close" aria-label="Close paths">
              <X />
            </Popover.Close>
          </Popover.Popup>
        </Popover.Positioner>
      </Popover.Portal>
    </Popover.Root>
  );
}

/** Transitions may start and finish at different levels of detail. */
export function StateGlyph({ target, condensed }: { target: Destination; condensed: boolean }) {
  const { paths, size } = target;
  const { edge } = paths[0]!;
  const shared = paths.length > 1;
  if (size < MIN_THUMBNAIL && condensed)
    return (
      <g className="state-dot" color={shared ? 'var(--live)' : PIECE_COLOR[edge.piece]}>
        <circle r={size * (shared ? 0.61 : 0.4)} />
        {shared && <circle r={size * 0.26} fill="var(--paper)" />}
      </g>
    );
  return (
    <g className="state-board">
      {shared ? (
        <>
          <Silhouette board={edge.after.board} size={size} />
          <g className="path-total" transform={`translate(${size * 0.5} ${-size * 0.32})`}>
            <circle r={size * 0.19} strokeWidth={size * 0.035} />
            <text textAnchor="middle" dy=".34em" fontSize={size * 0.26}>
              {paths.length}
            </text>
          </g>
        </>
      ) : (
        <Silhouette placement={edge} phase="landing" size={size} />
      )}
    </g>
  );
}
