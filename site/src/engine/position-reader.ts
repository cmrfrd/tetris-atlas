import { physicalKey, type Archive, type RecordNode } from './archive';
import type { State } from './board';

export type Position = State | { group: number; index: number };

function key(target: Position) {
  // A worker reply is a new object. Match its complete board and normalized
  // bag, never a pointer, the piece alone or just a partition.
  return 'board' in target ? physicalKey(target) : `${target.group}:${target.index}`;
}

/** One verified destination per Interactive view. The archive owns the page cache. */
export class PositionReader {
  private pending?: {
    key: bigint | string;
    controller: AbortController;
    result: Promise<RecordNode | undefined>;
  };

  constructor(private readonly archive: Archive) {}

  private lookup(target: Position, signal: AbortSignal) {
    return 'board' in target
      ? this.archive.find(target, signal)
      : this.archive.at(target.group, target.index, signal);
  }

  cancel(target?: Position) {
    if (target && this.pending?.key !== key(target)) return;
    this.pending?.controller.abort();
    this.pending = undefined;
  }

  async prefetch(target: Position) {
    const id = key(target);
    if (id === undefined) return;
    if (this.pending?.key !== id) {
      this.cancel();
      const controller = new AbortController();
      this.pending = { key: id, controller, result: this.lookup(target, controller.signal) };
    }
    const pending = this.pending;
    try {
      return await pending.result;
    } catch {
      // Hover failures are silent. A click sharing this read handles its own error.
      if (this.pending === pending) this.pending = undefined;
      return undefined;
    }
  }

  async open(target: Position, signal: AbortSignal) {
    signal.throwIfAborted();
    const pending = this.pending;
    if (!pending || pending.key !== key(target)) {
      this.cancel();
      return this.lookup(target, signal);
    }
    // Transfer ownership before awaiting. A later hover cannot cancel a click.
    this.pending = undefined;
    const abort = () => pending.controller.abort();
    signal.addEventListener('abort', abort, { once: true });
    try {
      const node = await pending.result;
      signal.throwIfAborted();
      return node;
    } catch (error) {
      signal.throwIfAborted();
      // A stalled read already used the request deadline. Offer Retry immediately
      // instead of making the user wait for a second full timeout.
      if (
        error instanceof DOMException &&
        (error.name === 'TimeoutError' || error.name === 'AbortError')
      )
        throw error;
      return this.lookup(target, signal);
    } finally {
      signal.removeEventListener('abort', abort);
    }
  }
}
