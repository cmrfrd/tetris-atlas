// The worker's behaviour, kept apart from the worker entry so it can be
// tested without a real worker or an inlined asset.
import { FAMILY_PIN, Family, sha256Hex } from './family';
import type { FromWorker, ToWorker } from './protocol';
import { Session, cryptoRandom } from './session';

export interface HostDeps {
  /** The embedded board list. */
  bytes(): Uint8Array;
  post(message: FromWorker): void;
  random?: () => number;
}

export function createHost(deps: HostDeps): (message: ToWorker) => void {
  let session: Session | null = null;

  const load = (): void => {
    try {
      const bytes = deps.bytes();
      if (bytes.length !== FAMILY_PIN.bytes || sha256Hex(bytes) !== FAMILY_PIN.sha256) {
        throw new Error('board list does not match its pin');
      }
      const family = Family.decode(bytes);
      if (family.boards !== FAMILY_PIN.boards) throw new Error('unexpected board count');
      session = new Session(family, deps.random ?? cryptoRandom);
      deps.post({ type: 'ready', boards: family.boards });
    } catch {
      session = null;
      deps.post({ type: 'failed' });
    }
  };

  return (message) => {
    if (message.type === 'load') load();
    else if (message.type === 'next' && session) deps.post({ type: 'step', step: session.next() });
  };
}
