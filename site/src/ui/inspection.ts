import { get, Model } from '@expressive/mvc';
import { projectPartition } from '../engine/network';
import type { PositionReader, Position } from '../engine/position-reader';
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

/** Scope live numbering and optional prefetch to Interactive. Navigation owns
 * every confirmed position, so an in-flight selection cannot change the family. */
export class Inspection extends Model {
  game = get(Explorer);

  get live() {
    return this.game.navigation.displayed?.source === 'live';
  }

  get visible() {
    return this.game.navigation.displayed!.current;
  }

  get next() {
    const {
      playing,
      moving,
      navigation: { displayed },
    } = this.game;
    if (displayed?.source === 'live' && (playing || moving)) return displayed.selected;
  }

  get groupId() {
    return projectPartition(this.visible.state);
  }

  get group() {
    return this.game.navigation.archive?.groups[this.groupId];
  }

  get reading() {
    const {
      playing,
      busy,
      moving,
      navigation: { interactive, pending },
    } = this.game;
    return interactive && !playing && !busy && !moving && pending !== 'random';
  }

  private get needsOrdinal() {
    const { ordinal, liveIssue, pending } = this.game.navigation;
    return (
      this.reading &&
      this.live &&
      !!this.group?.count &&
      ordinal === undefined &&
      !liveIssue &&
      !pending
    );
  }

  get loading() {
    return this.game.navigation.pending === 'inspect' || this.needsOrdinal;
  }

  get issue() {
    if (!this.reading) return;
    const { index, indexNotice, failure, liveIssue } = this.game.navigation;
    if (index.status === 'unavailable') return indexNotice;
    if (failure?.lookup.kind === 'inspect') return failure.message;
    return liveIssue;
  }

  private get reader() {
    const {
      playing,
      navigation: { reader, pending },
    } = this.game;
    if (!playing && pending !== 'random') return reader;
  }

  get previews() {
    const { ordinal, pending } = this.game.navigation;
    if (this.reading && !pending && ordinal !== undefined && !this.issue) return this.reader;
  }

  retry() {
    const { index, loadIndex, retry } = this.game.navigation;
    if (index.status === 'unavailable') return void loadIndex();
    void retry();
  }

  protected new() {
    this.get(
      ({
        needsOrdinal,
        visible,
        game: {
          navigation: { locate },
        },
      }) => {
        if (!needsOrdinal) return;
        const controller = new AbortController();
        void locate(visible, controller.signal);
        return () => controller.abort();
      },
    );

    this.get(({ reader }) => {
      if (!reader) return;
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
    this.get(({ reader, next, game: { moving } }) => {
      if (reader && next && moving && canPrefetch()) void reader.prefetch(next.after);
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
