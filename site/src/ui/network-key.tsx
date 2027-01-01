import { memo } from 'react';
import { COLUMNS } from '../engine/board';
import { CELL_CLASSES } from '../engine/network';
import { BAG_SIZE } from '../engine/pieces';
import { Hint } from './action';
import { diagram, PERIOD, phase, polar, RIM } from './network-layout';

const HUB = 260;
const BAND_WIDTH = 140;
const LABEL_RADIUS = 880;
const GAP = 0.055; // Fraction of a draw on each side of a sector boundary.

// A color tracks one bag, even though the cell class changes on each draw.
export function sectorColor(bag: number) {
  return `var(--bag${bag})`;
}

function point(draw: number, radius: number) {
  const { x, y } = polar(draw, radius);
  return `${x},${y}`;
}

// Split the gap between adjacent spokes so the refill belongs to its new bag.
function sector(inner: number) {
  const start = -0.5 + GAP;
  const end = BAG_SIZE - 0.5 - GAP;
  return [
    `M${point(start, RIM)} A${RIM},${RIM} 0 0 1 ${point(end, RIM)}`,
    `L${point(end, inner)} A${inner},${inner} 0 0 0 ${point(start, inner)}Z`,
  ].join('');
}

const tint = sector(HUB);
const band = sector(RIM - BAND_WIDTH);
const sectors = CELL_CLASSES.map((_, bag) => {
  const start = bag * BAG_SIZE;
  return {
    bag,
    angle: (360 * start) / PERIOD,
    label: polar(start + 0.5, LABEL_RADIUS),
    name: `Bag ${bag + 1}`,
  };
});

// Build the labels and hints once. Only the live and preview markers move during play.
// Group by class for hover and keyboard comparison, keeping each draw at its own angle.
const classes = CELL_CLASSES.map((residue) => ({
  residue,
  spokes: diagram.spokes
    .filter((s) => s.residue === residue)
    .map(({ draw, bag, left, start }) => {
      const end = polar(draw, RIM - BAND_WIDTH);
      const label = polar(draw, RIM - BAND_WIDTH / 2);
      const remaining = `${left} ${left === 1 ? 'piece' : 'pieces'} left`;
      return {
        draw,
        color: sectorColor(bag),
        name: `Bag ${bag + 1}, draw ${draw + 1} of ${PERIOD}, ${remaining}, cell class ${residue}`,
        content: (
          <>
            <line x1={start.x} y1={start.y} x2={end.x} y2={end.y} />
            <circle className="class-mark" cx={label.x} cy={label.y} r=".76em" />
            <text x={label.x} y={label.y}>
              {residue}
            </text>
            <Hint label={`Cell class ${residue} · Bag ${bag + 1} · ${remaining}`}>
              <circle className="class-target" cx={label.x} cy={label.y} r="1.1em" />
            </Hint>
          </>
        ),
      };
    }),
}));

const Spokes = memo(function Spokes({ draw, preview }: { draw: number; preview?: number }) {
  return classes.map(({ residue, spokes }) => (
    <g
      key={residue}
      className="class-set"
      onPointerDown={(e) => e.currentTarget.toggleAttribute('data-touch', e.pointerType === 'touch')}
      role="group"
      tabIndex={0}
      aria-label={`Cell class ${residue} across all bags`}
    >
      {spokes.map(({ draw: i, color, name, content }) => (
        <g
          key={i}
          className="spoke"
          color={color}
          data-draw={i + 1}
          data-preview={i === preview || undefined}
          role="img"
          aria-current={i === draw || undefined}
          aria-label={name}
        >
          {content}
        </g>
      ))}
    </g>
  ));
});

export function CycleGuide({
  current,
  preview,
  miniature = false,
}: {
  current: number;
  preview?: number;
  miniature?: boolean;
}) {
  const { draw, bag, residue } = phase(current);
  return (
    <g className="cycle-guide" pointerEvents="none" textAnchor="middle" dominantBaseline="central">
      {sectors.map(({ bag: i, angle, name }) => (
        <g
          key={i}
          className="sector"
          role="group"
          color={sectorColor(i)}
          fill="currentColor"
          transform={`rotate(${angle})`}
          aria-label={name}
          aria-current={i === bag ? 'step' : undefined}
        >
          <path className="tint" d={tint} />
          {!miniature && <path className="class-band" d={band} />}
        </g>
      ))}
      {!miniature && (
        <>
          <Spokes draw={draw} preview={preview} />
          {sectors.map(({ bag: i, label, name }) => (
            <text
              key={i}
              x={label.x}
              y={label.y}
              className="bag-label"
              color={sectorColor(i)}
              aria-hidden="true"
              data-active={i === bag || undefined}
            >
              {name}
            </text>
          ))}
          <text y="-1.45em" className="draw-number" aria-label={`Draw ${draw + 1} of ${PERIOD}`}>
            Draw {draw + 1} / {PERIOD}
          </text>
          <text y=".06em">Cell class</text>
          <text y="1.46em" className="cell-value">
            {residue} mod {COLUMNS}
          </text>
        </>
      )}
    </g>
  );
}
