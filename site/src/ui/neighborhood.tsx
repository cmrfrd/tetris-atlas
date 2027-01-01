import { Merge } from 'lucide-react';
import { memo, useMemo, type Ref } from 'react';
import { createPortal } from 'react-dom';
import { rustDegrees } from '../engine/pieces';
import { DRAW_DEPTHS } from '../engine/routes';
import { Action } from './action';
import { DrawArrow } from './draw-arrow';
import { Camera, GraphCamera } from './camera';
import { Help } from './help';
import { adjacentBranch, type Branch } from './draw-layout';
import { Explorer } from './explorer';
import { Navigation } from './navigation';
import { Inspection } from './inspection';
import { DrawTree } from './draw-tree';
import { DrawMotion, MAX_PLAY_SPEED } from './draw-motion';
import { Silhouette } from './graphics';
import { clearLabel, StateFacts, stateLabel } from './state-info';
import { DrawLinks, PathList, PathPicker, StateGlyph } from './state-paths';
import type { Destination } from './state-rings';

function DepthSelector() {
  const { is: game, drawDepth: depth, mergePaths } = Explorer.get();
  return (
    <div className="depth-selector">
      <span className="control-label">
        <span>
          <span>Draw </span>depth
        </span>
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
          <p>
            At depth 2 or 3, <strong>Merge paths</strong> groups draw orders that leave the same
            board and remaining bag. Select a numbered board or purple ring to compare orders. Hover
            over an arrow to see its landing. Turn off merging to see each order separately.
          </p>
        </Help>
      </span>
      {depth > 1 && (
        <Action
          className="merge-paths"
          aria-label="Merge paths"
          hint={mergePaths ? 'Show each draw order separately' : 'Merge paths to the same state'}
          aria-pressed={mergePaths}
          onClick={() => (game.mergePaths = !mergePaths)}
        >
          <Merge />
          <span>Merge paths</span>
        </Action>
      )}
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

interface ChoiceProps {
  tree: DrawTree;
  condensed?: boolean;
  branch: Branch;
  target?: Destination;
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
  tree,
  condensed = true,
  branch,
  target,
  tabIndex,
  live,
  disabled,
  selected,
  highlighted,
  playing,
  muted,
  popup,
}: ChoiceProps) {
  // The neighborhood subscribes once, even in a 259-choice diagram.
  const { trace } = tree;
  const { preview, selectPath } = tree.inspector.game;
  const { edge, path, code } = branch;
  const { x, y, size } = target ?? branch;
  const hitRadius = target?.hitRadius ?? 0.65 * size;
  const shared = target && target.paths.length > 1;
  const { move, piece } = edge;
  const label = shared
    ? `Choose one of ${target.paths.length} paths to State ID ${edge.to}`
    : `${live ? 'Play' : 'Inspect'} ${[...code].join(' → ')}, column ${move.column}, ${rustDegrees(piece, move.rotation)} degrees`;
  function activate(anchor: SVGGElement, pointer?: { clientX: number; clientY: number }) {
    if (disabled) return;
    if (popup) {
      const box = anchor.querySelector(target ? '.landing' : '.cutout')!.getBoundingClientRect();
      const x = pointer?.clientX ?? box.left + box.width / 2;
      const y = pointer?.clientY ?? box.top + box.height / 2;
      trace(branch, { x, y, box });
    } else trace(branch);
    if (!shared || target.paths.every((p) => p.code[0] === code[0])) preview(path[0]!.piece);
  }
  function follow(anchor: SVGGElement, keyboard = false) {
    if (disabled) return;
    if (target)
      tree.choose(
        target,
        anchor,
        keyboard ? target.paths.find((p) => p.code === tree.focusPath) : undefined,
      );
    else selectPath(path);
  }
  return (
    <g
      className="choice"
      role="button"
      tabIndex={disabled ? -1 : tabIndex}
      data-piece={shared ? undefined : piece}
      data-paths={target?.paths.length}
      data-shared={shared || undefined}
      aria-haspopup={shared ? 'dialog' : undefined}
      data-path={code}
      data-direct={path.length === 1 || undefined}
      data-selected={selected || undefined}
      data-target={edge.to}
      data-preview={highlighted || undefined}
      data-muted={muted || undefined}
      aria-current={playing ? 'step' : undefined}
      aria-label={label}
      aria-description={shared ? undefined : clearLabel(edge.lines)}
      aria-disabled={disabled}
      onPointerMove={(e) => {
        if (e.pointerType !== 'touch' && !e.buttons) activate(e.currentTarget, e);
      }}
      onPointerLeave={() => trace()}
      onFocus={(event) => {
        if (!target?.paths.some((p) => p.code === tree.focusPath)) tree.focusPath = code;
        activate(event.currentTarget);
      }}
      onBlur={() => trace()}
      onClick={(event) => {
        if (!event.defaultPrevented) follow(event.currentTarget);
      }}
      onKeyDown={(e) => {
        if (e.metaKey || e.ctrlKey || e.altKey) return;
        if (e.key === ' ' || e.key === 'Enter') {
          e.preventDefault();
          follow(e.currentTarget, true);
          return;
        }
        const route = target?.paths.find((p) => p.code === tree.focusPath) ?? branch;
        const next = adjacentBranch(tree.layout.branches, route, e.key);
        if (!next) return;
        // Consume boundary arrows too, so they never trigger game shortcuts.
        e.preventDefault();
        if (disabled) return;
        tree.focusPath = next.code;
        const selector = tree.rings ? 'data-target' : 'data-path';
        const id = tree.rings ? next.edge.to : next.code;
        e.currentTarget.ownerSVGElement
          ?.querySelector<SVGGElement>(`.choice[${selector}="${id}"]`)
          ?.focus({ preventScroll: true });
      }}
    >
      {!target && <DrawArrow branch={branch} selected={selected} playing={playing} />}
      <g className="landing" transform={`translate(${x} ${y})`}>
        {target ? (
          <StateGlyph target={target} condensed={condensed} />
        ) : (
          <Silhouette size={size} placement={edge} phase="landing" />
        )}
        <rect
          x={-hitRadius}
          y={-hitRadius}
          width={2 * hitRadius}
          height={2 * hitRadius}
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
  const { rings } = DrawTree.get();
  const sameMove = matches.every((m) => m.edge === edge);
  if (rings && other)
    return createPortal(
      <div className="path-preview shared-preview" ref={ref} aria-hidden="true">
        <strong>{matches.length} paths · 1 state</strong>
        <svg viewBox="-64 -56 128 112">
          {sameMove ? (
            <Silhouette placement={edge} phase="landing" size={96} />
          ) : (
            <Silhouette board={edge.after.board} size={96} />
          )}
        </svg>
        {sameMove && clearLabel(edge.lines)}
        <PathList branches={matches} />
        <StateFacts id={edge.to} {...edge.after} />
      </div>,
      document.body,
    );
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
      <StateFacts id={edge.to} {...edge.after} />
    </div>,
    document.body,
  );
}

export function Neighborhood() {
  const {
    is: tree,
    tabStop,
    trace,
    attach,
    active,
    preview,
    routes,
    rings,
    expansion: current,
    layout: { root, branches },
  } = DrawTree.get();
  const {
    svg,
    world,
    detail,
    size: { width, height },
  } = Camera.get();
  const { visible: node, live, next, groupId } = Inspection.get();
  const { is: game, drawDepth: depth, canDraw } = Explorer.get();
  // Only a new board can release the previous drawing. Replacing it on a
  // settings change would discard keyboard focus and the last screen position.
  const drawing = useMemo(
    () => (game.reduced || (game.playing && game.speed > MAX_PLAY_SPEED) ? 'still' : node.id),
    [game, node],
  );
  const { displayed, awaitingPosition } = Navigation.get();
  const main = displayed?.selected;
  const matches = rings
    ? routes
    : preview
      ? branches.filter((b) => b.edge.to === preview.edge.to)
      : [];
  const linked = (b: Branch) =>
    matches.some((m) => m.code.startsWith(b.code) || b.code.startsWith(m.code));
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
          data-group={groupId}
          data-depth={depth}
          data-merged={!!rings || undefined}
          data-playing={!!next || undefined}
          onWheel={() => trace()}
          onPointerDown={() => trace()}
        >
          <g ref={world}>
            {width > 0 && height > 0 && (
              <g transform={`translate(${width / 2} ${height / 2})`}>
                {/* A normal traversal releases the old drawing as one SVG group.
                    Fast and reduced-motion playback can update it in place. */}
                <g
                  className="successors"
                  data-playing={!!next || undefined}
                  data-merged={!!rings || undefined}
                  key={drawing}
                >
                  {rings && <DrawLinks />}
                  {(rings ? branches.filter((b) => b.code.length === 1) : branches).map((b) => (
                    <Choice
                      key={b.code}
                      tree={tree}
                      branch={b}
                      tabIndex={b === tabStop ? 0 : -1}
                      live={live}
                      disabled={!canDraw}
                      selected={rings && preview ? linked(b) : main === b.edge || b === active}
                      highlighted={rings && preview ? linked(b) : b === preview}
                      playing={b.edge === next}
                      muted={depth > 1 && !!preview && !linked(b)}
                      popup={depth > 1}
                    />
                  ))}
                  {rings?.nodes.map((target) => {
                    const b = target.paths[0]!;
                    return (
                      <Choice
                        key={b.edge.to}
                        tree={tree}
                        condensed={detail !== 'boards'}
                        branch={b}
                        target={target}
                        tabIndex={tabStop?.edge.to === b.edge.to ? 0 : -1}
                        live={live}
                        disabled={!canDraw}
                        selected={false}
                        highlighted={preview?.edge.to === b.edge.to}
                        playing={false}
                        muted={!!preview && !target.paths.some(linked)}
                        popup
                      />
                    );
                  })}
                </g>
                <g className="center-board">
                  <title>{stateLabel(node.id, node.state.board)}</title>
                  <Silhouette size={root.size} board={node.state.board} />
                </g>
              </g>
            )}
          </g>
        </svg>
        <DrawMotion />
        {rings && <PathPicker />}
        {active && (
          <PathPreview
            branch={active}
            matches={matches}
            ref={attach}
            key={active.code + ':' + matches.length}
          />
        )}
        {depth > 1 && canDraw && !current?.replies && (
          <span className="depth-status" role="status" data-pending={!current || undefined}>
            {current ? 'Couldn’t load later draws.' : 'Tracing draws…'}
          </span>
        )}
      </div>
      <GraphCamera />
    </>
  );
}
