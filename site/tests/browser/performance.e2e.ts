import { expect, type Page } from '@playwright/test';
import { setConnection, test } from './fixtures';
import { HISTORY_LIMIT } from '../../src/engine/session';
import { stateId } from '../../src/engine/state-id';
import { loadGame } from '../fixture';
import { checkIndexedBoard } from './board';

const DRAW_P95_MS = 100;
const WORKER_BYTES = 32 * 1024 * 1024;
const SAMPLE_EVERY = Math.ceil(HISTORY_LIMIT / 4);
const READ_DELAY_MS = 50;
const SHORT_PREVIEW_MS = 150;
const START_DRAW = 21;
const MOVE_COUNT = 20;
const VISITS_PER_CYCLE = 32;
const WARMUP_CYCLES = 4;
const MEASURED_CYCLES = 12;
const RETAINED_PAGE_BYTES = 1.5 * 1024 * 1024;

/** Inspect the real inline game worker. A page heap sample would omit its strategy and history. */
async function watchWorker(page: Page) {
  const client = await page.context().newCDPSession(page);
  const { targetInfos } = await client.send('Target.getTargets');
  const worker = targetInfos.find((t) => t.type === 'worker' && t.url === page.workers()[0]?.url());
  if (!worker) throw new Error('Missing game worker');
  const { sessionId } = await client.send('Target.attachToTarget', { targetId: worker.targetId });
  let id = 0;
  return () =>
    new Promise<number>((resolve, reject) => {
      const request = ++id;
      const receive = (event: { sessionId: string; message: string }) => {
        const response = JSON.parse(event.message);
        if (event.sessionId !== sessionId || response.id !== request) return;
        client.off('Target.receivedMessageFromTarget', receive);
        if (!response.result) return reject(new Error('Unable to sample the worker heap'));
        resolve(response.result.usedSize + response.result.backingStorageSize);
      };
      client.on('Target.receivedMessageFromTarget', receive);
      void client
        .send('Target.sendMessageToTarget', {
          sessionId,
          message: JSON.stringify({ id: request, method: 'Runtime.getHeapUsage' }),
        })
        .catch((error) => {
          client.off('Target.receivedMessageFromTarget', receive);
          reject(error);
        });
    });
}

test('the production game worker plays past the undo window with bounded memory and responsive draws', async ({
  page,
  browserName,
}) => {
  test.skip(browserName !== 'chromium', 'Worker heap inspection uses Chromium DevTools.');
  await page.route('**/atlas/index.json', (route) => route.fulfill({ status: 204 }));
  await page.goto('/');
  await expect(page.locator('.neighborhood')).toHaveAttribute('data-state', '3Z');
  const heap = await watchWorker(page);
  const samples = [await heap()];
  const timings: number[] = [];
  const game = loadGame().slice(0, 2 * HISTORY_LIMIT);
  expect(game).toHaveLength(2 * HISTORY_LIMIT);
  for (let i = 0; i < game.length; i += SAMPLE_EVERY) {
    const moves = game.slice(i, i + SAMPLE_EVERY).map(({ piece, columns, remaining }) => ({
      piece,
      id: stateId({ board: new Uint32Array(columns), remaining }),
    }));
    const elapsed = await page.evaluate(async (moves) => {
      const board = document.querySelector('#board')!;
      const elapsed = [];
      for (const { piece, id } of moves) {
        const before = performance.now();
        await new Promise<void>((resolve, reject) => {
          const change = new MutationObserver(() => {
            change.disconnect();
            if (board.getAttribute('data-state') !== id)
              reject(new Error('Unexpected reply to ' + piece));
            else resolve();
          });
          change.observe(board, { attributes: true, attributeFilter: ['data-state'] });
          window.dispatchEvent(new KeyboardEvent('keydown', { key: piece }));
        });
        elapsed.push(performance.now() - before);
      }
      return elapsed;
    }, moves);
    timings.push(...elapsed);
    samples.push(await heap());
    expect(await checkIndexedBoard(page)).toBe(moves.at(-1)!.id);
  }
  timings.sort((a, b) => a - b);
  const p95 = timings[Math.ceil(timings.length * 0.95) - 1]!;
  const peak = Math.max(...samples);
  console.log(
    `Game worker · ${timings.length} draws · p95 ${p95.toFixed(1)} ms to board update · largest sampled heap ${(peak / 1024 / 1024).toFixed(1)} MiB`,
  );
  expect(p95).toBeLessThan(DRAW_P95_MS);
  expect(peak).toBeLessThan(WORKER_BYTES);
});

// Begin on an indexed board, so the visible move itself depends on the archive.
// This stretch includes refills and destinations that span two archive runs.
async function inspectSequence(page: Page, preview: 'cold' | 'short' | number[]) {
  const game = loadGame().slice(START_DRAW - 1, START_DRAW + MOVE_COUNT);
  const ids = game.map(({ columns, remaining }) =>
    stateId({ board: new Uint32Array(columns), remaining }),
  );
  await page.goto('/');
  await expect(page.locator('#ordinal:enabled')).toHaveValue('1');
  await page.getByRole('button', { name: 'Find by State ID' }).press('Enter');
  const field = page.getByRole('textbox', { name: 'State ID' });
  await field.fill(ids[0]!);
  await field.press('Enter');
  await expect(page.locator('#board')).toHaveAttribute('data-state', ids[0]!);
  await expect(page.locator('.detail')).toHaveAttribute('data-live', 'false');
  const times: number[] = [];
  const reads: number[] = [];
  const files: [string, number][] = [];
  let afterSelection = 0;
  for (const [i, { piece }] of game.slice(1).entries()) {
    await page.evaluate(() => performance.clearResourceTimings());
    const choice = page.locator(`.choice[data-path="${piece}"]`);
    if (Array.isArray(preview)) {
      await choice.focus();
      // Wait only for the transfers observed for this exact cold destination.
      await page.waitForFunction(
        (count) =>
          performance.getEntriesByType('resource').filter((entry) => entry.name.endsWith('.bin'))
            .length >= count,
        preview[i]!,
        { timeout: 10_000 },
      );
    }
    const sample = await choice.evaluate(
      async (el, { id, dwell }) => {
        if (dwell) {
          // Keep focus and click in the same browser task sequence. A runner
          // round trip here would give the prefetch extra time under load.
          el.focus();
          await new Promise((resolve) => setTimeout(resolve, dwell));
        }
        const board = document.querySelector('#board')!;
        const start = performance.now();
        await new Promise<void>((resolve, reject) => {
          const observer = new MutationObserver(() => {
            observer.disconnect();
            if (board.getAttribute('data-state') === id) resolve();
            else reject(new Error('Wrong indexed destination'));
          });
          observer.observe(board, { attributes: true, attributeFilter: ['data-state'] });
          el.dispatchEvent(new MouseEvent('click', { bubbles: true }));
        });
        const elapsed = performance.now() - start;
        const requests = (
          performance.getEntriesByType('resource') as PerformanceResourceTiming[]
        ).filter((entry) => entry.name.endsWith('.bin'));
        return {
          elapsed,
          files: requests.map(
            ({ name, encodedBodySize }) =>
              [new URL(name).pathname, encodedBodySize] as [string, number],
          ),
          afterSelection: requests.filter((entry) => entry.startTime >= start).length,
        };
      },
      { id: ids[i + 1]!, dwell: preview === 'short' ? SHORT_PREVIEW_MS : 0 },
    );
    await expect(page.locator('#ordinal:enabled')).toHaveValue(/^\d+$/);
    times.push(sample.elapsed);
    files.push(...sample.files);
    reads.push(sample.files.length);
    afterSelection += sample.afterSelection;
  }
  expect(await checkIndexedBoard(page)).toBe(ids.at(-1)!);
  times.sort((a, b) => a - b);
  const p50 = times[Math.ceil(times.length * 0.5) - 1]!;
  const p95 = times[Math.ceil(times.length * 0.95) - 1]!;
  const bytes = files.reduce((sum, [, size]) => sum + size, 0);
  console.log(
    `Interactive ${Array.isArray(preview) ? 'prefetched' : preview === 'short' ? SHORT_PREVIEW_MS + ' ms preview' : 'cold'} · ${times.length} selections · ${READ_DELAY_MS} ms added per read · p50 ${p50.toFixed(1)} ms · p95 ${p95.toFixed(1)} ms · ${files.length} requests (${afterSelection} after selection) · ${bytes} bytes`,
  );
  return { p50, p95, reads, files, afterSelection, bytes };
}

test('Interactive prefetch shortens indexed selections without extra transfers', async ({
  page,
  browserName,
}) => {
  test.skip(browserName !== 'chromium', 'The benchmark uses Chromium resource timing.');
  test.setTimeout(120_000);
  // Routing disables the browser HTTP cache for all runs. Only the viewer's
  // own verified cache survives between moves, and navigation resets it.
  await page.route('**/atlas/*.bin', async (route) => {
    await Bun.sleep(READ_DELAY_MS);
    await route.continue();
  });
  await setConnection(page);
  const cold = await inspectSequence(page, 'cold');
  expect(cold.reads).toHaveLength(MOVE_COUNT);
  expect(cold.reads.every((count) => count >= 2)).toBe(true);
  expect(cold.bytes).toBeGreaterThan(0);
  expect(cold.afterSelection).toBe(cold.files.length);
  const short = await inspectSequence(page, 'short');
  expect(short.files).toEqual(cold.files);
  expect(short.afterSelection).toBeLessThan(cold.afterSelection);
  const warm = await inspectSequence(page, cold.reads);
  expect(warm.files).toEqual(cold.files);
  expect(warm.afterSelection).toBe(0);
  expect(warm.p50).toBeLessThan(cold.p50 / 2);
  expect(warm.p95).toBeLessThan(cold.p95);
});

// Exercise the page's subscriptions separately from the game worker. Reuse the
// same cached records and return to the same board before each heap sample.
test('indexed navigation releases old views after Back', async ({ page, browserName }) => {
  test.skip(browserName !== 'chromium', 'Page heap inspection uses Chromium DevTools.');
  await setConnection(page, { saveData: true, effectiveType: '4g' });
  await page.goto('/');
  await expect(page.locator('#ordinal:enabled')).toHaveValue('1');
  const initial = await checkIndexedBoard(page);
  const client = await page.context().newCDPSession(page);

  async function sample(cycles: number) {
    await page.evaluate(
      async ({ cycles, visits }) => {
        const board = document.querySelector<HTMLCanvasElement>('#board')!;
        const next = document.querySelector<HTMLButtonElement>(
          'button[aria-label="Next board in group"]',
        )!;
        const move = (back: boolean) =>
          new Promise<string>((resolve) => {
            const observer = new MutationObserver(() => {
              observer.disconnect();
              resolve(board.dataset.state!);
            });
            observer.observe(board, { attributes: true, attributeFilter: ['data-state'] });
            if (back) window.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft' }));
            else next.click();
          });
        for (let cycle = 0; cycle < cycles; cycle++) {
          const ids = [board.dataset.state!];
          for (let i = 0; i < visits; i++) ids.push(await move(false));
          for (let i = visits - 1; i >= 0; i--)
            if ((await move(true)) !== ids[i]) throw new Error('Back restored the wrong State ID');
        }
      },
      { cycles, visits: VISITS_PER_CYCLE },
    );
    await expect(page.locator('#ordinal:enabled')).toHaveValue('1');
    expect(await checkIndexedBoard(page)).toBe(initial);
    await client.send('HeapProfiler.collectGarbage');
    return (await client.send('Runtime.getHeapUsage')).usedSize;
  }

  const baseline = await sample(WARMUP_CYCLES);
  const reads: string[] = [];
  page.on('request', (request) => {
    if (request.url().endsWith('.bin')) reads.push(request.url());
  });
  const growth = (await sample(MEASURED_CYCLES)) - baseline;
  console.log(
    `Navigation · ${2 * MEASURED_CYCLES * VISITS_PER_CYCLE} actions · ${Math.round(growth / 1024)} KiB retained`,
  );
  expect(reads).toEqual([]);
  expect(growth).toBeLessThan(RETAINED_PAGE_BYTES);
});
