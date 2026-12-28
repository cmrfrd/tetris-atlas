import { expect, test, vi } from 'bun:test';
import { GraphRequest } from '../src/engine/graph-request';
import { browserGlobals } from './globals';

const directory = new URL('https://example.test/atlas/pages.bin');
const bundle = new URL('https://example.test/atlas/layer.bin');

test('online transport failures get one retry across all files', async () => {
  const fetch = vi
    .fn()
    .mockRejectedValueOnce(new TypeError('Connection reset'))
    .mockResolvedValueOnce(new Response('directory'))
    .mockRejectedValueOnce(new TypeError('Connection lost'));
  using _browser = browserGlobals({ fetch, navigator: { onLine: true } });
  const request = new GraphRequest();
  expect(await (await request.fetch(directory)).text()).toBe('directory');
  await expect(request.fetch(bundle)).rejects.toThrow('Connection lost');
  expect(fetch.mock.calls.map(([url]) => url)).toEqual([directory, directory, bundle]);
});

test('offline requests and non-transport errors never retry', async () => {
  const offline = new TypeError('Offline');
  const unexpected = new Error('Unexpected error');
  const fetch = vi.fn().mockRejectedValueOnce(offline).mockRejectedValueOnce(unexpected);
  const navigator = { onLine: false };
  using _browser = browserGlobals({ fetch, navigator });
  await expect(new GraphRequest().fetch(directory)).rejects.toBe(offline);
  navigator.onLine = true;
  await expect(new GraphRequest().fetch(directory)).rejects.toBe(unexpected);
  expect(fetch).toHaveBeenCalledTimes(2);
});

test('cancelling a request prevents both the first send and a transport retry', async () => {
  const selection = new AbortController();
  const fetch = vi.fn(async () => {
    selection.abort();
    throw new TypeError('Connection lost');
  });
  using _browser = browserGlobals({ fetch, navigator: { onLine: true } });
  const request = new GraphRequest(selection.signal);
  await expect(request.fetch(directory)).rejects.toHaveProperty('name', 'AbortError');
  await expect(request.fetch(bundle)).rejects.toHaveProperty('name', 'AbortError');
  expect(fetch).toHaveBeenCalledTimes(1);
});

test('the failed gateway body is released before retry and cancellation can still stop it', async () => {
  const selection = new AbortController();
  const discard = vi.fn(() => selection.abort());
  const body = new ReadableStream({ cancel: discard });
  const fetch = vi.fn().mockResolvedValueOnce(new Response(body, { status: 503 }));
  using _browser = browserGlobals({ fetch });
  const request = new GraphRequest(selection.signal);
  await expect(request.fetch(directory)).rejects.toHaveProperty('name', 'AbortError');
  expect(discard).toHaveBeenCalledTimes(1);
  expect(fetch).toHaveBeenCalledTimes(1);
});
