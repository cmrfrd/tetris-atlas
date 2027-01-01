import { MousePointerClick, Waypoints } from 'lucide-react';
import { PARTITIONS } from '../engine/network';
import { Action } from './action';
import { Explorer } from './explorer';
import { Navigation } from './navigation';
import { Help } from './help';
import { NetworkLegend } from './network-legend';
import { PERIOD } from './network-layout';
import { InteractivePreview } from './overview';

function InteractiveGuide() {
  const { archive } = Navigation.get();
  return (
    <>
      <p>
        The center shows the current game board. Each arrow leads to a possible landing. Light gray
        bands mark rows that will clear.
      </p>
      <p>
        Draw depth shows up to three draws ahead. Pick a board to follow its path. Back undoes one
        draw at a time in a live game. At depths 2 and 3, paths that reach the same state merge by
        default.
      </p>
      <p>
        Tab into the diagram. Use ← and → to switch pieces, ↑ to go back one level and ↓ to preview
        the next draw. Press Enter or Space to follow the path.
      </p>
      {archive && (
        <p>
          Pause to browse other boards. Indigo cells have no recorded color. Play starts from your
          selection.
        </p>
      )}
      <p>
        Hover over a landing or focus it to trace its draws on the small map. Network shows the same
        position in its family. Escape returns to the paused game in Network.
      </p>
    </>
  );
}

function NetworkGuide() {
  const { archive, indexNotice } = Navigation.get();
  return (
    <>
      <NetworkLegend />
      <p>
        Each color covers seven draws from one bag. Move one spoke clockwise per draw. After{' '}
        {PERIOD} draws, the bag size and cell class repeat. The board may differ.
      </p>
      <p>
        The filled number marks the current cell class. Hover over a number, tap it or use Tab to
        highlight every spoke with that class.
      </p>
      <p>
        The marker shows the current board’s family. Hover for its State ID. The small diagram under
        Interactive previews the next landings. Select it or the marker to open that board. Scroll
        out in Interactive to return to the map.
      </p>
      <p>
        Zoom in to read the bag and class of each of the {PARTITIONS} dots, then closer for board
        previews.{' '}
        {indexNotice ??
          (archive
            ? 'Select a dot to inspect its first board or Shift-click a colored arrow for its exact result.'
            : 'Select a dot to play a route to its group.')}
      </p>
      {archive && (
        <p>
          {archive.complete ? 'Full index' : 'Partial index'} ·{' '}
          {archive.nodes.toLocaleString('en-US')} positions and{' '}
          {archive.edges.toLocaleString('en-US')} directed moves from empty.
        </p>
      )}
    </>
  );
}

export function ViewControls() {
  const { inspectCurrent } = Explorer.get();
  const { interactive, showNetwork, browsing } = Navigation.get();
  const title = interactive ? 'Reading the interactive view' : 'Reading the network';
  return (
    <div className="view-controls">
      <Action
        className="view-switch"
        waitForMove
        aria-label={interactive ? 'Network view' : 'Interactive'}
        hint={
          interactive
            ? browsing
              ? 'Show this board in Network'
              : 'Show Network · Esc'
            : 'Explore the current board and its next moves'
        }
        onClick={interactive ? showNetwork : inspectCurrent}
      >
        {interactive ? <Waypoints /> : <MousePointerClick />}
        {interactive ? 'Network' : 'Interactive'}
        {!interactive && <InteractivePreview />}
      </Action>
      <Help key={title} title={title} kind="view">
        {interactive ? <InteractiveGuide /> : <NetworkGuide />}
        {!interactive && (
          <p className="keys">
            Space · Play or pause &nbsp; ← · Back &nbsp; → · Draw a random piece
          </p>
        )}
      </Help>
    </div>
  );
}
