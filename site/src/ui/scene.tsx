import { Component, get, ref } from '@expressive/mvc';
import { available, rustDegrees } from '../engine/pieces';
import { StateNumber, stateLabel } from './state-info';
import { boardView } from './board-view';
import { Draws, NewGame, Transport } from './controls';
import { Explorer } from './explorer';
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
    this.get(({ width, canvas, theme: { palette }, game: { scene, inspected, listen } }) => {
      const stack = inspected?.stack ?? scene?.snapshot.stack;
      if (!canvas.current || !width || !stack) return;

      const edge = (inspected ?? scene)?.selected;
      const paint = boardView(canvas.current, width, palette, stack, edge);
      if (!inspected && edge) return listen(paint);
      paint(0);
    });
  }

  render() {
    const {
      canvas,
      game: { scene, inspected, awaitingPosition },
    } = this;
    const position = inspected ?? scene;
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
            aria-label={`${inspected ? 'Indexed' : 'Ten by twenty'} board.${placement ? ' ' + placement : ''}`}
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
  const { scene, inspected } = Explorer.get();
  const position = inspected ?? scene;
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
  const { scene, sampling, sampleError, error } = Explorer.get();
  if (error) {
    return (
      <div className="failure" role="alert">
        {error}
        <button onClick={() => location.reload()}>Reload</button>
      </div>
    );
  }
  if (sampleError)
    return (
      <span className="sample-error" role="status">
        {sampleError}
      </span>
    );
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
