import { Component, get, ref } from '@expressive/mvc';
import { available, rustDegrees } from '../engine/pieces';
import { StateNumber, stateLabel } from './state-info';
import { boardView } from './board-view';
import { Draws, NewGame, Transport } from './controls';
import { Explorer } from './explorer';
import { Navigation } from './navigation';
import { Network } from './network';
import { Theme } from './theme';

/** Measure the well on resize and subscribe only the live canvas to the clock. */
class Board extends Component {
  game = get(Explorer);
  theme = get(Theme);
  width = 0;
  canvas = ref<HTMLCanvasElement>((element) => {
    const observer = new ResizeObserver(([entry]) => (this.width = entry!.contentRect.width));
    observer.observe(element);
    this.width = element.getBoundingClientRect().width;
    return () => observer.disconnect();
  });

  protected new() {
    this.get(
      ({
        width,
        canvas,
        theme: { palette },
        game: {
          listen,
          navigation: { displayed },
        },
      }) => {
        if (!canvas.current || !width || !displayed) return;
        const { selected, stack } = displayed;
        const paint = boardView(canvas.current, width, palette, stack, selected);
        if (displayed.source === 'live' && selected) return listen(paint);
        paint(0);
      },
    );
  }

  render() {
    const {
      canvas,
      game: {
        navigation: { displayed: position, awaitingPosition },
      },
    } = this;
    const edge = position?.selected;

    const placement =
      edge &&
      `${edge.piece} at column ${edge.move.column}, ${rustDegrees(edge.piece, edge.move.rotation)} degrees`;

    return (
      <>
        <div className="game-id">{position && <StateNumber id={position.current.id} game />}</div>
        <div className="well">
          <canvas
            id="board"
            data-state={position?.current.id}
            aria-busy={awaitingPosition}
            ref={canvas}
            role="img"
            aria-label={`${position?.source === 'index' ? 'Indexed' : 'Ten by twenty'} board.${placement ? ' ' + placement : ''}`}
            title={
              position &&
              [placement, stateLabel(position.current.id, position.current.state.board)]
                .filter(Boolean)
                .join(' · ')
            }
          />
        </div>
      </>
    );
  }
}

export function Game() {
  return (
    <section className="game" aria-label="Game and playback">
      <Board />
      <div className="controls">
        <Draws />
        <Transport />
        <NewGame />
      </div>
    </section>
  );
}

function Selection() {
  const { displayed: position } = Navigation.get();
  if (position) {
    return (
      <span className="sr-only" aria-live="off">
        {position.selected && `Selected ${position.selected.piece}. `}Available pieces{' '}
        {available(position.current.state.remaining).join(', ')}.
      </span>
    );
  }
}

function Notice() {
  const { error } = Explorer.get();
  const { scene, pending, failure, retry, interactive } = Navigation.get();
  const sampling = pending === 'random';
  if (error) {
    return (
      <div className="failure" role="alert">
        {error}
        <button onClick={() => location.reload()}>Reload</button>
      </div>
    );
  }
  if (failure?.lookup.kind === 'random')
    return (
      <span className="sample-error" role="status">
        {failure.message}
      </span>
    );
  if (!interactive && failure?.lookup.kind === 'inspect')
    return (
      <span className="detail-issue" role="status">
        {failure.message}
        <button onClick={() => void retry()}>Retry</button>
      </span>
    );
  if (!interactive && pending === 'inspect')
    return <div className="loading" role="status">Opening position…</div>;
  if (!scene || sampling)
    return (
      <div className="loading" role="status">
        {sampling ? 'Opening random position…' : 'Opening the Atlas…'}
      </div>
    );
}

export function Figure() {
  return (
    <section className="field" aria-label="Strategy explorer">
      <Selection />
      <Network />
      <Notice />
    </section>
  );
}
