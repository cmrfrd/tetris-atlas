import { BAG_ORDER } from '../engine/pieces';
import { Minus, Pause, Play, Plus, RotateCcw, Shuffle, StepBack, StepForward } from 'lucide-react';
import { Action } from './action';
import { Help } from './help';
import { Explorer, SPEEDS } from './explorer';
import { PieceIcon } from './graphics';

export function NewGame() {
  const { restart, random, scene, error, archive, indexNotice, canChoosePosition } = Explorer.get();
  const disabled = !scene || !!error;
  return (
    <div className="new-game" role="group" aria-label="New game">
      <Action
        onClick={restart}
        disabled={disabled}
        hint="Restart with an empty board and a full bag"
      >
        <RotateCcw />
        Restart
      </Action>
      <Action
        onClick={random}
        disabled={disabled || !canChoosePosition}
        hint={
          indexNotice ??
          (archive ? 'Jump to a random Atlas position' : 'Play a random sequence from empty')
        }
      >
        <Shuffle />
        Random
      </Action>
    </div>
  );
}

export function Transport() {
  const {
    playing,
    scene,
    browsing,
    awaitingPosition,
    previous,
    busy,
    moving,
    back,
    toggle,
    step,
    error,
    speed,
    changeSpeed,
  } = Explorer.get();
  const canBack = browsing ? previous.length > 0 : scene?.snapshot.canUndo;
  return (
    <div className="transport">
      <span className="control-label">Playback</span>
      <span className="control-label">Speed</span>
      <div className="player" data-playing={playing} role="group" aria-label="Playback">
        <Action
          onClick={() => back()}
          disabled={!canBack || busy || !!error}
          aria-label={browsing ? 'Previous inspected position' : 'Back one piece'}
          hint={browsing ? 'Back to previous position · ←' : 'Back one piece · ←'}
        >
          <StepBack />
        </Action>
        <Action
          onClick={toggle}
          className="play"
          disabled={!!error || awaitingPosition || (browsing && busy && !playing)}
          aria-label={playing ? 'Pause' : 'Play'}
          hint={
            playing ? 'Pause · Space' : browsing ? 'Play from this board · Space' : 'Play · Space'
          }
        >
          {playing ? (
            <>
              <Pause /> Pause
            </>
          ) : (
            <>
              <Play /> Play
            </>
          )}
        </Action>
        <Action
          onClick={() => step()}
          disabled={!scene || awaitingPosition || moving || busy || !!error}
          aria-label="Step forward"
          hint="Draw a random piece · →"
        >
          <StepForward />
        </Action>
      </div>
      <div className="speed" role="group" aria-label="Playback speed">
        <Action
          disabled={speed === SPEEDS[0]}
          onClick={() => changeSpeed(-1)}
          aria-label="Slow down"
          hint="Slow down · ["
        >
          <Minus />
        </Action>
        <output aria-label="Playback rate">{speed}×</output>
        <Action
          disabled={speed === SPEEDS.at(-1)}
          onClick={() => changeSpeed(1)}
          aria-label="Speed up"
          hint="Speed up · ]"
        >
          <Plus />
        </Action>
      </div>
    </div>
  );
}

export function Draws() {
  const { scene, inspected, awaitingPosition, previewBag, step, busy, moving, error } =
    Explorer.get();
  const position = inspected ?? scene;
  const lastDraw = inspected
    ? 'lastDraw' in inspected.address && inspected.address.lastDraw
    : scene?.snapshot.lastDraw;
  return (
    <div className="choose">
      <div className="control-label">
        Bag state
        <Help title="How to read the bag">
          <p>
            Colored pieces are still in the bag. Faded pieces have been played. All seven return
            when the bag runs out.
          </p>
          <p>
            Hover while paused to preview a landing. Click a piece to play it. Step forward draws a
            random piece from the remaining bag.
          </p>
        </Help>
      </div>
      <div className="draws" role="group" aria-label="Bag state">
        {BAG_ORDER.map((piece) => {
          const available = position?.current.edges.some((edge) => edge.piece === piece);
          return (
            <Action
              key={piece}
              className="draw"
              aria-label={`Play ${piece}`}
              hint={available ? `Play ${piece}` : `${piece} already played`}
              aria-pressed={position?.selected?.piece === piece}
              aria-description={lastDraw === piece ? 'Last piece drawn' : undefined}
              data-last={!position?.selected && lastDraw === piece}
              disabled={!available || awaitingPosition || moving || busy || !!error}
              data-used={!available}
              onClick={() => step(piece)}
              onPointerEnter={(e) => {
                if (e.pointerType !== 'touch') previewBag(piece);
              }}
              onPointerLeave={() => previewBag()}
              onFocus={() => previewBag(piece)}
              onBlur={() => previewBag()}
            >
              <PieceIcon piece={piece} />
              {piece}
            </Action>
          );
        })}
      </div>
    </div>
  );
}
