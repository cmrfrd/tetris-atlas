import { FAMILY_PIN, Family, sha256Hex } from './family';
import type { FromWorker, ToWorker } from './protocol';
import { continuations } from './player';
import type { DrawDepth, Vertex } from './routes';
import { Session } from './session';

interface HostDeps {
  bytes(): Uint8Array;
  post(message: FromWorker): void;
}

// A preview failure must leave the validated move and session intact.
function expand(root: Vertex, depth: DrawDepth, family: Family) {
  try {
    return continuations(root, depth, family);
  } catch {
    return undefined;
  }
}

export function createHost(deps: HostDeps): (message: ToWorker) => void {
  let family: Family | undefined;
  let session: Session | undefined;
  return (message) => {
    try {
      if (message.type === 'load') {
        const bytes = deps.bytes();
        if (bytes.length !== FAMILY_PIN.bytes || sha256Hex(bytes) !== FAMILY_PIN.sha256) {
          throw new Error('board list does not match its pin');
        }
        family = Family.decode(bytes);
        if (family.boards !== FAMILY_PIN.boards || !family.hasKey(0)) {
          throw new Error('unexpected board family');
        }
        session = undefined;
        deps.post({ type: 'ready', boards: family.boards });
      } else if (message.type === 'expand') {
        if (!family) return;
        const replies = expand(message.root, message.depth, family);
        deps.post({ type: 'branches', request: message.request, replies });
      } else if (family) {
        if (message.type === 'start') session = new Session(family, message.at);
        else if (message.type === 'draw') {
          for (const piece of message.pieces) session?.advance(piece);
        } else session?.back();
        if (!session) return;
        const current = session.choices();
        const { depth } = message;
        // Send all requested rings with the new board so playback never
        // paints a single ring between two fully expanded positions.
        const expansion =
          depth && depth > 1 ? { depth, replies: expand(current, depth, family) } : undefined;
        deps.post({
          type: 'scene',
          token: message.token,
          snapshot: session.snapshot,
          current,
          expansion,
        });
        session.prepareRefill();
      }
    } catch {
      family = undefined;
      session = undefined;
      deps.post({ type: 'failed', reason: message.type === 'load' ? 'data' : 'play' });
    }
  };
}
