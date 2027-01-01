import { select } from 'd3-selection';
import { Component } from '@expressive/mvc';
import { useLayoutEffect, useRef, type PointerEvent as ReactPointerEvent } from 'react';
import { classOf, cycle, GROUPS } from '../engine/network';
import { AtlasView } from './atlas-view';
import { stateLabel } from './state-info';
import { Camera, GraphCamera } from './camera';
import { FamilyZoom } from './family-zoom';
import { Overview } from './overview';
import { Silhouette } from './graphics';
import { NetworkTip } from './network-tip';
import { PIECE_COLOR } from './tokens';
import { CycleGuide, sectorColor } from './network-key';
import { Explorer } from './explorer';
import { Navigation } from './navigation';
import { NetworkFocus } from './network-focus';
import { ViewControls } from './view-controls';
import { diagram, HIT_RADIUS, PERIOD, phase, type Dot, type Link } from './network-layout';

/** The network stays mounted as a backdrop while inspecting a board. */
export class Network extends Component {
  focus = new NetworkFocus();
  camera = new Camera();

  render() {
    const {
      game: {
        navigation: { interactive, scene },
      },
    } = this.focus;
    const { zoomed } = this.camera;
    return (
      <div className="network">
        {scene && <ViewControls />}
        <Surface />
        {interactive && scene && <AtlasView />}
        {(zoomed || interactive) && <Overview />}
        {scene && <FamilyZoom />}
      </div>
    );
  }
}

// Separate SVG layers give dots priority over passing arrows. The actual
// destinations stay colored and clickable on the arrows themselves.
function Base() {
  const { detail } = Camera.get();
  const { preview: onHover, active } = NetworkFocus.get();
  const { inspectPartition } = Explorer.get();
  const { archive, canChoosePosition } = Navigation.get();
  const paths = useRef<SVGGElement>(null);
  const showLabels = detail !== 'overview';
  const group = useRef<SVGGElement>(null);
  useLayoutEffect(() => {
    const root = select(group.current);
    const relations = select(paths.current);
    const counts = archive?.groups.map((g) => g.count);
    const peak = counts ? Math.max(...counts) : 0;
    // A position has one move for every available piece. Every member of
    // a group therefore contributes precisely one transition to each arc.
    const weight = (id: number) => (peak ? Math.sqrt(counts![id]! / peak) : 0.5);
    relations
      .selectAll<SVGPathElement, Link>('path')
      .data(diagram.links)
      .join('path')
      .attr('d', (d) => d.d)
      .attr('marker-end', 'url(#flow)')
      .style('stroke-width', (edge) => 1.54 + 0.72 * weight(edge.from))
      .style('--sector', (edge) => sectorColor(phase(edge.from).bag))
      .attr('data-moves', (edge) => counts?.[edge.from] ?? null);
    const dots = root
      .selectAll<SVGGElement, Dot>('g')
      .data(diagram.dots)
      .join('g')
      .attr('transform', (d) => `translate(${d.x} ${d.y})`)
      .attr('data-node', (d) => d.id)
      .attr('data-group', (d) => d.id % GROUPS)
      .attr('data-class', (d) => classOf(d.id))
      .style('--sector', (d) => sectorColor(phase(d.id).bag))
      .on('click', (event: MouseEvent, d) => {
        if (event.defaultPrevented) return;
        onHover();
        inspectPartition(d.id);
      })
      .attr('data-positions', (d) => counts?.[d.id] ?? null)
      // A camera pan can move a dot under a stationary pointer.
      .on('pointermove', (event: PointerEvent, d) => {
        if (event.pointerType === 'touch' || event.buttons) return;
        onHover({ group: d.id, x: event.clientX, y: event.clientY });
      })
      .on('pointerleave', () => onHover());
    dots
      .append('circle')
      .attr('class', (d) => (d.refill ? 'hub' : 'dot'))
      .attr('r', (d) => (d.refill ? 13 : 5.8 + 2.2 * weight(d.id)));
    dots.append('circle').attr('class', 'hit').attr('r', HIT_RADIUS);
    return () => {
      root.selectAll('*').remove();
      relations.selectAll('*').remove();
    };
  }, [onHover, archive, inspectPartition]);
  // At reading scale, put each label on the same target as its dot.
  // Follow the tangent of a spoke and keep the text upright.
  useLayoutEffect(() => {
    select(group.current)
      .selectAll<SVGGElement, Dot>('g')
      .selectAll<SVGTextElement, Dot>('text')
      .data((d) => (showLabels ? [d] : []))
      .join('text')
      .attr('transform', (d) => {
        const angle = (360 * phase(d.id).draw) / PERIOD;
        const turn = ((angle + 90) % 180) - 90;
        return `rotate(${turn})`;
      })
      .text((d) => cycle[d.id]!.edges.map((e) => e.piece).join('') + ' · ' + classOf(d.id));
  }, [showLabels, archive, onHover, inspectPartition]);
  useLayoutEffect(() => {
    const dots = group.current!.children;
    // Each colored arrow replaces its background path and endpoint. Leaving
    // the background marker underneath would give it two tips at reading scale.
    const pathsByIndex = paths.current!.children;
    const covered = diagram.outgoing[active]!.flatMap((link) => [
      dots[link.to]!,
      pathsByIndex[diagram.links.indexOf(link)]!,
    ]);
    if (showLabels) covered.push(dots[active]!);
    for (const node of covered) node.setAttribute('visibility', 'hidden');
    return () => {
      for (const node of covered) node.removeAttribute('visibility');
    };
  }, [active, archive, onHover, showLabels]);
  return (
    <>
      <g className="relations" ref={paths} />
      <Choices />
      <g
        className="web"
        ref={group}
        aria-disabled={!canChoosePosition}
        textAnchor="middle"
        dominantBaseline="central"
      />
    </>
  );
}

function Choices() {
  const { detail } = Camera.get();
  const { preview: onHover, links } = NetworkFocus.get();
  const { preview, step, follow, canDraw } = Explorer.get();
  const { displayed, archive } = Navigation.get();
  if (!displayed) return null;
  return (
    <g className="outgoing" fill="none">
      {displayed.current.edges.map((edge) => {
        const { link, arrow } = links.get(edge.piece)!;
        const to = link.to;
        const destination = diagram.dots[to]!;
        const selected = displayed.selected === edge;
        const color = PIECE_COLOR[edge.piece];
        const activate = (inspect: boolean) => {
          if (!inspect) step(edge.piece);
          else if (archive) follow(edge);
        };
        const point = (event: ReactPointerEvent) => {
          if (event.pointerType === 'touch' || event.buttons || !canDraw) return;
          preview(edge.piece);
          onHover({ group: to, x: event.clientX, y: event.clientY, edge });
        };
        return (
          <g
            key={edge.piece}
            data-piece={edge.piece}
            data-to={to}
            className={selected ? 'selected' : ''}
            aria-label={`Draw ${edge.piece}`}
            role="button"
            aria-disabled={!canDraw}
            tabIndex={canDraw ? 0 : -1}
            onPointerMove={point}
            onPointerLeave={() => onHover()}
            onFocus={() => preview(edge.piece)}
            onClick={(event) => {
              if (event.defaultPrevented) return;
              activate(event.shiftKey);
            }}
            onKeyDown={(event) => {
              if (event.key === ' ' || event.key === 'Enter') {
                event.preventDefault();
                activate(event.shiftKey);
              }
            }}
          >
            <path className="ink arrow" d={arrow(selected).d} fill={color} />
            <path className="hit" d={link.d} stroke="transparent" strokeWidth="11" />
            <rect
              x={destination.x - HIT_RADIUS}
              y={destination.y - HIT_RADIUS}
              width={2 * HIT_RADIUS}
              height={2 * HIT_RADIUS}
              fill="transparent"
            />
            <g className="endpoint" transform={`translate(${destination.x} ${destination.y})`}>
              <circle r={destination.refill ? 9 : 8} fill={color} />
              {detail !== 'overview' && (
                <g className="choice-label">
                  {detail === 'boards' ? (
                    <Silhouette size={13} placement={edge} phase="settled" />
                  ) : (
                    <text
                      fill="var(--ink)"
                      textAnchor="middle"
                      dominantBaseline="central"
                      fontSize="9"
                    >
                      {edge.piece}
                    </text>
                  )}
                </g>
              )}
            </g>
          </g>
        );
      })}
    </g>
  );
}

/** Only the live game animates along an edge. An indexed visit stays on its own dot. */
function Location() {
  const { active, links, preview: onHover } = NetworkFocus.get();
  const { listen, inspectCurrent } = Explorer.get();
  const { displayed } = Navigation.get();
  const marker = useRef<SVGGElement>(null);
  useLayoutEffect(() => {
    if (!displayed) return;
    const el = marker.current!;
    if (displayed.source === 'index' || !displayed.selected) {
      const { x, y } = diagram.dots[active]!;
      el.setAttribute('transform', `translate(${x} ${y})`);
      return;
    }
    const { point } = links.get(displayed.selected.piece)!;
    return listen((_, t) => {
      const { x, y } = point(t);
      el.setAttribute('transform', `translate(${x} ${y})`);
    });
  }, [displayed, listen, links, active]);
  if (!displayed) return null;
  return (
    <g
      className="marker"
      ref={marker}
      data-current={active}
      data-state={displayed.current.id}
      aria-label="Current position"
      aria-description={`Inspect current board · ${stateLabel(displayed.current.id, displayed.current.state.board)}`}
      role="img"
      onPointerMove={(event) => {
        // A moving marker can cross a parked pointer without a hover request.
        if (event.pointerType === 'touch' || event.buttons) return;
        onHover({ group: active, current: displayed.current, x: event.clientX, y: event.clientY });
      }}
      onPointerLeave={() => onHover()}
      onClick={(event) => {
        if (!event.defaultPrevented) inspectCurrent();
      }}
      style={{ cursor: 'zoom-in' }}
    >
      <circle r="22" opacity=".18" pointerEvents="none" />
      <circle className="pin" r="16" />
      <circle className="pupil" r="5" />
    </g>
  );
}

function Surface() {
  const { preview, group, hover, active, emphasis } = NetworkFocus.get();
  const { route } = Explorer.get();
  const { interactive } = Navigation.get();
  const { svg, world, zoomed, detail } = Camera.get();
  const hoveredPhase = group ? phase(group.id) : undefined;

  return (
    <div className="surface" inert={interactive}>
      <svg
        className="atlas"
        data-emphasis={emphasis}
        data-detail={detail}
        role="group"
        aria-label="Directed graph of remaining pieces and cell classes over five bags"
        ref={svg}
        onPointerLeave={() => preview()}
        onPointerDown={() => preview()}
      >
        <defs>
          <marker
            id="flow"
            viewBox="0 0 6 6"
            markerWidth="5"
            markerHeight="5"
            markerUnits="userSpaceOnUse"
            refX="14"
            refY="3"
            orient="auto"
          >
            <path d="M0,0L6,3L0,6L1,3Z" fill="var(--muted)" opacity=".46" />
          </marker>
          <marker
            id="active-arrow"
            viewBox="0 0 5 5"
            markerWidth="4"
            markerHeight="4"
            refX="5"
            refY="2.5"
            orient="auto"
          >
            <path d="M0,0L5,2.5L0,5L1,2.5Z" fill="var(--accent)" />
          </marker>
        </defs>
        <g ref={world}>
          <CycleGuide current={active} preview={hoveredPhase?.draw} />
          <Base />
          {group && !hover?.edge && group.id !== active && (
            <g className="inspect" pointerEvents="none">
              {diagram.outgoing[group.id]!.map(({ to, d }) => (
                <path key={to} markerEnd="url(#active-arrow)" d={d} />
              ))}
            </g>
          )}
          <Location />
        </g>
      </svg>
      <NetworkTip />
      {!interactive && <GraphCamera />}
      {route && !zoomed && <span className="travel">Following route</span>}
    </div>
  );
}
