import { vi } from 'bun:test';

/** Scope browser globals to a single Bun test, including on assertion failure. */
export function browserGlobals(values: Record<string, unknown>) {
  const saved = new Map<string, PropertyDescriptor | undefined>();
  for (const [key, value] of Object.entries(values)) {
    saved.set(key, Object.getOwnPropertyDescriptor(globalThis, key));
    Object.defineProperty(globalThis, key, { configurable: true, writable: true, value });
  }
  return {
    [Symbol.dispose]() {
      for (const [key, descriptor] of saved) {
        if (descriptor) Object.defineProperty(globalThis, key, descriptor);
        else Reflect.deleteProperty(globalThis, key);
      }
    },
  };
}

/** A fresh fetch queue and abort signal for one archive test. */
export function mockBrowser(url = 'https://example.test/') {
  const request = vi.fn();
  return {
    ...browserGlobals({ location: new URL(url), fetch: request }),
    request,
    signal: new AbortController().signal,
  };
}
