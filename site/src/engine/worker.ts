// Worker entry. The board list is inlined into the bundle as a base64 data
// URL, so the page makes no request for it.
import gapsUrl from '../family/leaf.gaps?inline';
import { createHost } from './host';
import type { FromWorker, ToWorker } from './protocol';

function embeddedBytes(): Uint8Array {
  const text = atob(gapsUrl.slice(gapsUrl.indexOf(',') + 1));
  const bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
  return bytes;
}

const scope = self as unknown as DedicatedWorkerGlobalScope;
const handle = createHost({
  bytes: embeddedBytes,
  post: (message: FromWorker, transfer: Transferable[] = []) => scope.postMessage(message, transfer),
});
scope.onmessage = (event: MessageEvent<ToWorker>) => handle(event.data);
