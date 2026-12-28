import { useLayoutEffect } from 'react';
import { NetworkFocus } from './network-focus';
import { sectorColor } from './network-key';
import { PIECE_COLOR } from './tokens';

const entries = [
  ['current', 'Current position', 'The exact board you’re playing.'],
  ['family', 'Board family', 'Same remaining pieces and cell class.'],
  ['refill', 'Bag refill', 'All seven pieces are available again.'],
  ['draw', 'Possible draw', 'Each colored arrow plays one piece.'],
  ['bag', 'Bag', 'One colored sector spans seven draws.'],
  [
    'class',
    'Cell class',
    'The last digit of the occupied cell count. For 24 cells, the class is 4.',
  ],
] as const;

export type LegendItem = (typeof entries)[number][0];

function LegendSymbol({ item }: { item: LegendItem }) {
  switch (item) {
    case 'current':
      return (
        <>
          <circle r="11" fill="var(--live)" opacity=".16" />
          <circle r="8" fill="var(--live)" stroke="var(--paper)" strokeWidth="1.5" />
          <circle r="2.6" fill="var(--flash)" />
        </>
      );
    case 'family':
      return <circle r="4" fill={sectorColor(0)} />;
    case 'refill':
      return <circle r="6" fill="var(--paper)" stroke={sectorColor(1)} strokeWidth="2" />;
    case 'draw':
      return (
        <path
          d="M-11 3Q-6 -3 3 -3L2 -6L11 -1L2 4L3 1Q-4 1 -9 6Z"
          fill={PIECE_COLOR.J}
          stroke="var(--graphite)"
          strokeLinejoin="round"
        />
      );
    case 'bag':
      return (
        <path
          d="M-10 -6Q0 -13 10 -6L3 8Q0 6 -3 8Z"
          fill={sectorColor(2)}
          fillOpacity=".22"
          stroke={sectorColor(2)}
        />
      );
    case 'class':
      return (
        <>
          <circle r="9" fill="var(--live)" />
          <text
            y="0"
            textAnchor="middle"
            dominantBaseline="central"
            fill="var(--flash)"
            fontWeight="600"
          >
            4
          </text>
        </>
      );
  }
}

// This component unmounts with the popover, including on Escape and outside clicks.
export function NetworkLegend() {
  const focus = NetworkFocus.get();
  useLayoutEffect(
    () => () => {
      focus.emphasis = undefined;
    },
    [focus],
  );
  return (
    <div className="legend-rows" onPointerLeave={() => (focus.emphasis = undefined)}>
      {entries.map(([item, label, description]) => (
        <button
          key={item}
          type="button"
          aria-label={label}
          onPointerEnter={() => (focus.emphasis = item)}
          onFocus={() => (focus.emphasis = item)}
          onClick={() => (focus.emphasis = item)}
          onBlur={() => (focus.emphasis = undefined)}
        >
          <svg width="26" height="26" viewBox="-13 -13 26 26" aria-hidden="true">
            <LegendSymbol item={item} />
          </svg>
          <span>
            <strong>{label}</strong>
            {description}
          </span>
        </button>
      ))}
    </div>
  );
}
