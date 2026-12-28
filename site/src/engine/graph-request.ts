const LOOKUP_TIMEOUT_MS = 8_000;

/** Only a failed integrity check on an adopted preview warrants a fresh read. */
export class CorruptPage extends Error {}

/** One position lookup may touch several directories and bundles. All transfers
 * share the same deadline and single retry, even when a click adopts a preview. */
export class GraphRequest {
  private deadline?: AbortSignal;
  private retried = false;

  constructor(private readonly parent?: AbortSignal) {}

  get signal() {
    return this.deadline ?? this.parent;
  }

  takeRetry() {
    this.signal?.throwIfAborted();
    if (this.retried) return false;
    this.retried = true;
    return true;
  }

  async fetch(url: URL, headers?: HeadersInit) {
    // In-memory hits and native file reads need no network timer.
    if (!this.deadline) {
      const timeout = AbortSignal.timeout(LOOKUP_TIMEOUT_MS);
      this.deadline = this.parent ? AbortSignal.any([this.parent, timeout]) : timeout;
    }
    const signal = this.deadline;
    signal.throwIfAborted();
    const send = () =>
      fetch(url, {
        signal,
        headers,
        cache: url.pathname.endsWith('/index.json') ? 'no-cache' : 'default',
      });
    let response: Response;
    try {
      response = await send();
    } catch (error) {
      if (!(error instanceof TypeError) || !navigator.onLine || !this.takeRetry()) throw error;
      return send();
    }
    if (![502, 503, 504].includes(response.status) || !this.takeRetry()) return response;
    await response.body?.cancel();
    signal.throwIfAborted();
    return send();
  }
}
