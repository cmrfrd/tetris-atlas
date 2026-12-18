// The worker's behaviour, kept apart from the worker entry so it can be
// tested without a real worker or an inlined asset.
import { densityRaster } from './address';
import { FAMILY_PIN, Family, sha256Hex } from './family';
import type { FromWorker, ToWorker } from './protocol';
import { Session, cryptoRandom } from './session';

export interface HostDeps {
  /** The embedded board list. */
  bytes(): Uint8Array;
  post(message: FromWorker, transfer?: Transferable[]): void;
  random?: () => number;
}

export function createHost(deps: HostDeps): (message: ToWorker) => void {
  let session: Session | null = null;
  let family: Family | null = null;

  const load = (): void => {
    try {
      const bytes = deps.bytes();
      if (bytes.length !== FAMILY_PIN.bytes || sha256Hex(bytes) !== FAMILY_PIN.sha256) {
        throw new Error('board list does not match its pin');
      }
      const decoded = Family.decode(bytes);
      if (decoded.boards !== FAMILY_PIN.boards) throw new Error('unexpected board count');
      family = decoded;
      session = new Session(decoded, deps.random ?? cryptoRandom);
      deps.post({ type: 'ready', boards: decoded.boards });
    } catch {
      session = null;
      family = null;
      deps.post({ type: 'failed' });
    }
  };

  return (message) => {
    if (message.type === 'load') load();
    else if (message.type === 'next' && session) deps.post({ type: 'step', step: session.next() });
    else if (message.type === 'raster' && family) {
      const counts = densityRaster(family, message.size);
      deps.post({ type: 'raster', size: message.size, counts }, [counts.buffer]);
    }
  };
}
