import { ChevronLeft, ChevronRight, Minus, Pause, Plus } from 'lucide-react';
import { Component, get } from '@expressive/mvc';
import { Action } from './action';
import { StateSearch } from './state-search';
import { Cloud, POSITIONS_PER_PAGE } from './cloud';
import { Help } from './help';
import { PositionPreview } from './position-preview';
import { Inspection, anticipate } from './inspection';

export class PositionBrowser extends Component {
  inspector = get(Inspection);
  hover?: number;
  private intent?: { group: number; index: number };

  get index() {
    const {
      playing,
      navigation: { ordinal },
    } = this.inspector.game;
    if (!playing) return ordinal;
  }

  // The browser mounts its controls only for a loaded family.
  get family() {
    return this.inspector.group!;
  }

  get locked() {
    const { reading, loading } = this.inspector;
    return !reading || loading;
  }

  // Back and ID lookup always restore the page of the confirmed record.
  get start() {
    return Math.floor((this.index ?? 0) / POSITIONS_PER_PAGE) * POSITIONS_PER_PAGE;
  }

  hint(next: number) {
    const group = this.family.id;
    return {
      onPointerEnter: (event: React.PointerEvent) => {
        if (event.pointerType !== 'touch') this.intent = { group, index: next };
      },
      onPointerLeave: () => (this.intent = undefined),
      onFocus: () => {
        this.intent = { group, index: next };
      },
      onBlur: () => (this.intent = undefined),
    };
  }

  read(next: number) {
    const {
      group,
      game: {
        navigation: { inspect },
      },
    } = this.inspector;
    this.intent = undefined;
    this.hover = undefined;
    if (group && !this.locked && next !== this.index && next >= 0 && next < group.count)
      inspect({ group: group.id, index: next });
  }

  preview(index?: number) {
    if (this.hover !== undefined && this.hover !== index)
      this.inspector.previews?.cancel({ group: this.inspector.groupId, index: this.hover });
    this.hover = index;
  }

  protected new() {
    this.get(({ intent, index, inspector: { groupId, previews } }) => {
      if (intent?.group === groupId && intent.index !== index) return anticipate(previews, intent);
    });
  }

  render() {
    const {
      hover,
      index,
      start,
      locked: loading,
      read,
      preview,
      inspector: {
        group,
        game: { pause, playing },
      },
    } = this;
    if (!group || (!playing && group.count === 0)) return;

    const count = playing ? POSITIONS_PER_PAGE : Math.min(group.count - start, POSITIONS_PER_PAGE);
    return (
      <section
        className="collection"
        aria-label="Position browser"
        data-playing={playing}
        data-empty={index === undefined}
      >
        {hover !== undefined && (
          <div className="hover-board">
            <PositionPreview key={`${group.id}:${hover}`} group={group.id} index={hover} />
            <span>Position {(hover + 1).toLocaleString('en-US')}</span>
          </div>
        )}
        <div className="collection-heading">
          <PositionGuide />
          {playing ? (
            <Action
              className="pause-to-browse"
              onClick={pause}
              hint="Pause on the current board · Space"
            >
              <Pause />
              Pause to browse
            </Action>
          ) : (
            <PositionEntry />
          )}
          <div className="position-tools" inert={loading}>
            <StateSearch />
          </div>
        </div>
        <div className="strip" inert={loading}>
          <PageButton direction={-1} />
          <div className="shelf">
            <Cloud
              key={playing ? undefined : group.id}
              start={start}
              count={count}
              index={index}
              onChoose={read}
              onHover={preview}
            />
          </div>
          <PageButton direction={1} />
        </div>
      </section>
    );
  }
}

function PositionGuide() {
  return (
    <div className="control-label">
      <span>
        Position<span className="browser-name"> browser</span>
      </span>
      <Help title="How to browse positions">
        <p>
          Pause to browse boards with the same remaining bag and cell class. Each list matches one
          network dot, ordered by the fewest draws needed to reach a board from empty.
        </p>
        <p>
          Each dot is one board, read left to right across each row. The purple dot marks your
          position. Hover to preview a board or select it to inspect its moves.
        </p>
        <p>
          Use − or + to step one position. The arrows turn pages of {POSITIONS_PER_PAGE} boards.
          Type a position and press Enter to jump or Escape to cancel. Use the magnifier to find a
          State ID across all bags and cell classes.
        </p>
      </Help>
    </div>
  );
}

function PositionEntry() {
  const { index, locked: loading, read, hint, family: group } = PositionBrowser.get();

  return (
    <div className="address" role="group" aria-label="Position in this family">
      <Action
        aria-label="Previous board in group"
        hint="Previous position · −1"
        {...hint((index ?? 0) - 1)}
        onClick={() => index !== undefined && read(index - 1)}
        disabled={loading || !index}
      >
        <Minus />
      </Action>
      <form
        key={`${group.id}:${index}`}
        onSubmit={(event) => {
          event.preventDefault();
          const value = Number(new FormData(event.currentTarget).get('number'));
          // Keep showing the confirmed number until the requested board arrives.
          event.currentTarget.reset();
          if (Number.isInteger(value)) read(value - 1);
        }}
      >
        <input
          id="ordinal"
          name="number"
          type="number"
          min={1}
          max={group.count}
          required
          aria-label="Position in group"
          disabled={loading}
          defaultValue={index === undefined ? '' : index + 1}
          onBlur={(event) => event.currentTarget.form?.reset()}
          onKeyDown={(event) => {
            if (event.key !== 'Escape') return;
            event.preventDefault();
            event.currentTarget.blur();
          }}
        />
      </form>
      <span className="total">of {group.count.toLocaleString('en-US')}</span>
      <Action
        aria-label="Next board in group"
        hint="Next position · +1"
        {...hint((index ?? -1) + 1)}
        onClick={() => index !== undefined && read(index + 1)}
        disabled={loading || index === undefined || index + 1 >= group.count}
      >
        <Plus />
      </Action>
    </div>
  );
}

function PageButton({ direction }: { direction: -1 | 1 }) {
  const { start, index, locked: loading, read, hint, family: group } = PositionBrowser.get();
  const previous = direction === -1;
  const label = previous ? 'Previous page' : 'Next page';
  const first = start + direction * POSITIONS_PER_PAGE;
  const last = Math.min(first + POSITIONS_PER_PAGE, group.count);
  const available = first >= 0 && first < group.count;
  // Keep the same slot except when the last page ends before it.
  const target = Math.min((index ?? 0) + direction * POSITIONS_PER_PAGE, group.count - 1);
  return (
    <Action
      aria-label={label}
      hint={
        available
          ? `${label} · ${(first + 1).toLocaleString('en-US')}–${last.toLocaleString('en-US')}`
          : label
      }
      disabled={!available || loading}
      {...hint(target)}
      onClick={() => read(target)}
    >
      {previous && <ChevronLeft />}
      <span>
        {previous ? 'Previous' : 'Next'}
        <span className="page-label"> page</span>
      </span>
      {!previous && <ChevronRight />}
    </Action>
  );
}
