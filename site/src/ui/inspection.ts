import { get, Model } from '@expressive/mvc';
import type { RecordNode } from '../engine/archive';
import { projectPartition } from '../engine/network';
import { PositionReader, type Position } from '../engine/position-reader';
import { Explorer } from './explorer';

// A pointer can cross several branches on its way to a destination.
const INTENT_MS = 80;

function canPrefetch() {
  type Connection = { saveData?: boolean; effectiveType?: string };
  const { connection } = navigator as Navigator & { connection?: Connection };
  return (
    navigator.onLine &&
    !document.hidden &&
    !connection?.saveData &&
    (!connection?.effectiveType || connection.effectiveType === '4g')
  );
}

/** Coordinates the inspector's one confirmed lookup and one optional preview.
 * Leaving Interactive destroys both. The game and its history belong to Explorer. */
export class Inspection extends Model {
  game = get(Explorer);
  private result?: { target: Position; node?: RecordNode; issue?: string };

  get live() {
    return this.game.inspection === 'current';
  }

  get visible() {
    const { inspected, scene } = this.game;
    return (inspected ?? scene!).current;
  }

  get next() {
    const { playing, moving, scene } = this.game;
    return this.live && (playing || moving) ? scene?.selected : undefined;
  }

  private get target() {
    const { inspection, scene } = this.game;
    if (!inspection || inspection === 'current') return scene!.snapshot.state;
    return 'state' in inspection ? inspection.state : inspection;
  }

  get groupId() {
    const target = this.target;
    return 'board' in target ? projectPartition(target) : target.group;
  }

  get group() {
    return this.game.archive?.groups[this.groupId];
  }

  private get saved() {
    const { inspection, scene, inspected } = this.game;
    if (this.live) return scene?.position;
    if (inspected && inspected.address === inspection) return inspected.current;
  }

  get reading() {
    const { inspection, playing, sampling, busy, moving } = this.game;
    return !!inspection && !playing && !sampling && !busy && (!this.live || !moving);
  }

  get loading() {
    return this.reading && !!this.group && !this.saved && this.result?.target !== this.target;
  }

  get position() {
    if (this.saved) return this.saved;
    if (this.live && this.result?.target === this.target) return this.result.node;
    // Keep the last confirmed ordinal while changing positions within a family.
    const { inspected, scene } = this.game;
    const prior = inspected?.current ?? scene?.position ?? this.result?.node;
    if (this.loading && prior?.id === this.visible.id && prior.group === this.groupId) return prior;
  }

  get issue() {
    if (!this.reading) return;
    const { index, failedPosition } = this.game;
    if (index.status === 'unavailable') return this.game.indexNotice;
    if (failedPosition) return 'Couldn’t open that position.';
    if (!this.saved && this.group?.count && this.result?.target === this.target)
      return this.result.issue;
  }

  private get reader() {
    const { archive } = this.game;
    if (archive) return new PositionReader(archive);
  }

  get previews() {
    if (this.reading && !this.loading && this.position && !this.issue) return this.reader;
  }

  retry() {
    const { index, failedPosition, loadIndex, inspect } = this.game;
    if (index.status === 'unavailable') return void loadIndex();
    if (failedPosition) return inspect(failedPosition);
    this.result = undefined;
  }

  private async open(reader: PositionReader, target: Position, signal: AbortSignal) {
    const { inspection, archive, restorePosition, display } = this.game;
    if (!inspection || !archive) return;
    try {
      const node = this.group?.count ? await reader.open(target, signal) : undefined;
      if (signal.aborted || this.target !== target) return;
      if (inspection !== 'current') {
        if (!node) return restorePosition(inspection);
        return display(inspection, node);
      }
      this.result = node
        ? { target, node }
        : {
            target,
            issue: archive.complete
              ? 'This position is missing from the index.'
              : 'Outside the indexed preview.',
          };
    } catch {
      if (signal.aborted || this.target !== target) return;
      if (inspection !== 'current') return restorePosition(inspection);
      this.result = { target, issue: 'Couldn’t read this part of the graph.' };
    }
  }

  protected new() {
    this.get(({ reader, loading, target }) => {
      if (!reader || !loading) return;
      const controller = new AbortController();
      void this.open(reader, target, controller.signal);
      return () => controller.abort();
    });

    this.get(({ reader, game: { playing, sampling } }) => {
      if (!reader || playing || sampling) return;
      const stop = () => reader.cancel();
      window.addEventListener('offline', stop);
      document.addEventListener('visibilitychange', stop);
      return () => {
        stop();
        window.removeEventListener('offline', stop);
        document.removeEventListener('visibilitychange', stop);
      };
    });

    // On touch or a keyboard draw, overlap lookup with the committed fall.
    this.get(({ reader, next, game: { moving, playing, sampling } }) => {
      if (reader && next && moving && !playing && !sampling && canPrefetch())
        void reader.prefetch(next.after);
    });
  }
}

/** Intent belongs to the hovered control. A click can claim an already
 * started transfer even if pointer-down cleared the hover first. */
export function anticipate(reader?: PositionReader, target?: Position) {
  if (!reader || !target || !canPrefetch()) return;
  const timer = window.setTimeout(() => {
    if (canPrefetch()) void reader.prefetch(target);
  }, INTENT_MS);
  return () => window.clearTimeout(timer);
}
