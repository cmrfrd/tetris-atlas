import { memo, type Ref } from 'react';
import { createPortal } from 'react-dom';
import { COLUMNS, type Board } from '../engine/board';
import { rustDegrees } from '../engine/pieces';
import { DRAW_DEPTHS } from '../engine/routes';
import { Action } from './action';
import { arrow } from './arrows';
import { Camera, GraphCamera } from './camera';
import { Help } from './help';
import { adjacentBranch, type Branch } from './draw-layout';
import { Explorer } from './explorer';
import { Navigation } from './navigation';
import { Inspection } from './inspection';
import { DrawTree } from './draw-tree';
import { Silhouette, thumbnail } from './graphics';
import { clearLabel, stateLabel } from './state-info';
import { PIECE_COLOR } from './tokens';

function DepthSelector() {
  const { is: game, drawDepth: depth } = Explorer.get();
  return (
    <div className="depth-selector">
      <span className="control-label">
        Draw depth
        <Help title="What is draw depth?" side="bottom">
          <p>
            Draw depth controls how many pieces ahead you can preview. The first ring shows every
            possible next piece and where it lands. Choose 2 or 3 to add a ring for each additional
            draw.
          </p>
          <p>
            You can change depth while playing. Pause to trace a sequence and select a board to
            follow it. The Atlas chooses each move without seeing future draws.
          </p>
        </Help>
      </span>
      <div role="group" aria-label="Draw depth">
        {DRAW_DEPTHS.map((n) => (
          <Action
            key={n}
            aria-pressed={depth === n}
            aria-label={`Show ${n} draw${n === 1 ? '' : 's'}`}
            onClick={() => (game.drawDepth = n)}
          >
            {n}
          </Action>
        ))}
      </div>
    </div>
  );
}

/** Distance along a spoke to the edge of the board's rectangular cutout. */
function rim(board: Board, size: number, angle: number) {
  const { halfWidth, halfHeight } = thumbnail(board);
  return (
    (size / COLUMNS) *
    Math.min(halfWidth / Math.abs(Math.cos(angle)), halfHeight / Math.abs(Math.sin(angle)))
  );
}

interface ChoiceProps {
  branch: Branch;
  tabIndex: 0 | -1;
  live: boolean;
  disabled: boolean;
  selected: boolean;
  highlighted: boolean;
  playing: boolean;
  muted: boolean;
  popup: boolean;
}

const Choice = memo(function Choice({
  branch,
  tabIndex,
  live,
  disabled,
  selected,
  highlighted,
  playing,
  muted,
  popup,
}: ChoiceProps) {
  const { is: tree, trace } = DrawTree.get();
  // These are bound commands. Each choice can reuse the tree's game without subscribing to it.
  const { preview, selectPath } = tree.inspector.game;
  const { edge, path, parent, x, y, size, code } = branch;
  const { move, piece } = edge;
  const color = PIECE_COLOR[piece];
  const dx = x - parent.x;
  const dy = y - parent.y;
  const angle = Math.atan2(dy, dx);
  const distance = Math.hypot(dx, dy);
  const scale = Math.min(1, size / 42);
  const padding = 5 * scale;
  // At deeper levels the parent still depicts the previous landing, before clears.
  const from = path.at(-2)?.landed ?? edge.before;
  const start = (rim(from, parent.size, angle) + padding) / scale;
  const end = (distance - rim(edge.landed, size, angle) - padding) / scale;
  const { d, base } = arrow(start, end, selected);
  const marker = ((start + base) * scale) / (2 * distance);
  const badge = Math.max(0, Math.min(playing ? 15 : 12, (base - start) / 2));
  const label = `${live ? 'Play' : 'Inspect'} ${[...code].join(' → ')}, column ${move.column}, ${rustDegrees(piece, move.rotation)} degrees`;
  function activate(target: SVGGElement, pointer?: { clientX: number; clientY: number }) {
    if (disabled) return;
    if (popup) {
      const box = target.querySelector('.cutout')!.getBoundingClientRect();
      const x = pointer?.clientX ?? box.left + box.width / 2;
      const y = pointer?.clientY ?? box.top + box.height / 2;
      trace(branch, { x, y, box });
    } else trace(branch);
    preview(path[0]!.piece);
  }
  return (
    <g
      className="choice"
      role="button"
      tabIndex={disabled ? -1 : tabIndex}
      data-piece={piece}
      data-path={code}
      data-target={edge.to}
      data-preview={highlighted || undefined}
      data-muted={muted || undefined}
      aria-current={playing ? 'step' : undefined}
      aria-label={label}
      aria-description={clearLabel(edge.lines)}
      aria-disabled={disabled}
      onPointerMove={(e) => {
        if (e.pointerType !== 'touch' && !e.buttons) activate(e.currentTarget, e);
      }}
      onPointerLeave={() => trace()}
      onFocus={(event) => {
        tree.focusPath = code;
        activate(event.currentTarget);
      }}
      onBlur={() => trace()}
      onClick={(event) => {
        if (!event.defaultPrevented && !disabled) selectPath(path);
      }}
      onKeyDown={(e) => {
        if (e.metaKey || e.ctrlKey || e.altKey) return;
        if (e.key === ' ' || e.key === 'Enter') {
          e.preventDefault();
          if (!disabled) selectPath(path);
          return;
        }
        const next = adjacentBranch(tree.layout.branches, branch, e.key);
        if (!next) return;
        // Consume boundary arrows too, so they never trigger game shortcuts.
        e.preventDefault();
        if (disabled) return;
        e.currentTarget.ownerSVGElement
          ?.querySelector<SVGGElement>(`.choice[data-path="${next.code}"]`)
          ?.focus({ preventScroll: true });
      }}
    >
      <g
        transform={`translate(${parent.x} ${parent.y}) rotate(${(angle * 180) / Math.PI}) scale(${scale})`}
      >
        <path className="arrow" d={d} fill={color} />
        <path d={`M${start},0H${end}`} stroke="transparent" strokeWidth="22" />
      </g>
      <g
        transform={`translate(${parent.x + dx * marker} ${parent.y + dy * marker}) scale(${scale})`}
      >
        <circle r={badge} fill={color} stroke="var(--ink)" />
        <text textAnchor="middle" dy=".34em" fontSize={Math.min(playing ? 18 : 15, badge * 1.5)}>
          {piece}
        </text>
      </g>
      <g transform={`translate(${x} ${y})`}>
        <Silhouette size={size} placement={edge} phase="landing" />
        <rect
          x={-0.65 * size}
          y={-0.65 * size}
          width={1.3 * size}
          height={1.3 * size}
          fill="transparent"
        />
      </g>
    </g>
  );
});

function PathPreview({
  branch,
  matches,
  ref,
}: {
  branch: Branch;
  matches: Branch[];
  ref: Ref<HTMLDivElement>;
}) {
  const { edge, code } = branch;
  const other = matches.find((item) => item !== branch);
  return createPortal(
    <div className="path-preview" ref={ref} aria-hidden="true">
      <strong>{[...code].join(' → ')}</strong>
      <svg viewBox="-64 -60 128 120">
        <Silhouette placement={edge} phase="landing" size={96} />
      </svg>
      {clearLabel(edge.lines)}
      {other && (
        <span>
          {matches.length === 2
            ? `Also via ${[...other.code].join(' → ')}`
            : `${matches.length} paths to this state`}
        </span>
      )}
    </div>,
    document.body,
  );
}

export function Neighborhood() {
  const {
    tabStop,
    trace,
    attach,
    active,
    preview,
    expansion: current,
    layout: { root, branches },
  } = DrawTree.get();
  const {
    svg,
    world,
    size: { width, height },
  } = Camera.get();
  const { visible: node, live, next } = Inspection.get();
  const { drawDepth: depth, canDraw } = Explorer.get();
  const { displayed, awaitingPosition } = Navigation.get();
  const main = displayed?.selected;
  const matches = preview ? branches.filter((b) => b.edge.to === preview.edge.to) : [];
  return (
    <>
      <DepthSelector />
      <div
        className="focus"
        inert={awaitingPosition}
        aria-busy={awaitingPosition || (depth > 1 && !current)}
      >
        <svg
          className="neighborhood"
          role="group"
          aria-label="Individual board and directed successors"
          ref={svg}
          data-state={node.id}
          data-depth={depth}
          data-playing={!!next || undefined}
          onWheel={() => trace()}
          onPointerDown={() => trace()}
        >
          <g ref={world}>
            {width > 0 && height > 0 && (
              <g transform={`translate(${width / 2} ${height / 2})`}>
                {branches.map((b) => (
                  <Choice
                    key={b.code}
                    branch={b}
                    tabIndex={b === tabStop ? 0 : -1}
                    live={live}
                    disabled={!canDraw}
                    selected={main === b.edge || b === active}
                    highlighted={b === preview}
                    playing={b.edge === next}
                    muted={
                      depth > 1 &&
                      !!preview &&
                      !matches.some((m) => m.code.startsWith(b.code) || b.code.startsWith(m.code))
                    }
                    popup={depth > 1}
                  />
                ))}
                <g className="center-board">
                  <title>{stateLabel(node.id, node.state.board)}</title>
                  <Silhouette size={root.size} board={node.state.board} />
                </g>
              </g>
            )}
          </g>
        </svg>
        {active && <PathPreview branch={active} matches={matches} ref={attach} key={active.code} />}
        {depth > 1 && canDraw && !current?.replies && (
          <span className="depth-status" role="status">
            {current ? 'Couldn’t load later draws.' : 'Tracing draws…'}
          </span>
        )}
      </div>
      <GraphCamera />
    </>
  );
}
