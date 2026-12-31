import { expect } from '@playwright/test';
import { button, enabledPosition, test } from '../fixtures';
import { PARTITIONS, partition } from '../../../src/engine/network';
import { checkIndexedBoard } from '../board';
import {
  neighborhood,
  marker,
  nativeIndex,
  nextSamples,
  openExplorer,
  openNetwork,
  start,
} from './support';

test(
  'Network locks outgoing draws while Random is waiting and restores the new bag',
  { tag: '@indexed' },
  async ({ page }) => {
    await openNetwork(page);
    await expect(button(page, 'Random')).toBeEnabled();
    await nextSamples(page, 0);
    const gate = Promise.withResolvers<void>();
    await page.route('**/atlas/layer-*', async (route) => {
      await gate.promise;
      await route.continue();
    }, { times: 1 });
    const outgoing = page.locator('.outgoing');
    try {
      const pending = page.waitForRequest('**/atlas/layer-*');
      await button(page, 'Random').click();
      await pending;
      await expect(button(page, 'Step forward')).toBeDisabled();
      await expect(page.locator('.draw:enabled')).toHaveCount(0);
      await expect(outgoing.locator('[aria-disabled=true]')).toHaveCount(7);
      await expect(outgoing.locator('[tabindex="0"]')).toHaveCount(0);
      const arrow = outgoing.locator('[data-piece=I]');
      await arrow.dispatchEvent('click');
      await arrow.press('Enter');
      await page.keyboard.press('ArrowRight');
      await expect(marker(page)).toHaveAttribute('data-state', start);
    } finally {
      gate.resolve();
    }
    await expect(marker(page)).toHaveAttribute('data-state', 'U1');
    await expect(button(page, 'Step forward')).toBeEnabled();
    await expect(outgoing.locator('[tabindex="0"]')).toHaveCount(1);
    await outgoing.locator('[data-piece=O]').press('Enter');
    await expect(button(page, 'Back one piece')).toBeEnabled();
  },
);

test(
  'Random waits for the position index without delaying Interactive or Restart',
  { tag: '@indexed' },
  async ({ page }) => {
    let release!: () => void;
    const blocked = new Promise<void>((end) => {
      release = end;
    });
    await page.route('**/atlas/index.json', async (route) => {
      await blocked;
      await route.continue();
    });
    try {
      await openExplorer(page);
      await expect(button(page, 'Random')).toBeDisabled();
      await button(page, 'Step forward').click();
      await expect(page.locator('.choice')).toHaveCount(6);
      await button(page, 'Restart').click();
      await expect(neighborhood(page)).toHaveAttribute('data-state', start);
      await expect(button(page, 'Random')).toBeDisabled();
    } finally {
      release();
    }
    await expect(button(page, 'Random')).toBeEnabled();
    await nextSamples(page, 0);
    await button(page, 'Random').click();
    await expect(page.locator('.bag-name')).toHaveText('O');
    await expect(page.locator('#ordinal')).toHaveValue('1');
    await checkIndexedBoard(page);
  },
);

test(
  'Random starts a live position in either view and Restart always clears the full game',
  { tag: '@indexed' },
  async ({ page, request }) => {
    const { nodes, runs } = await nativeIndex(request);
    const beforeGroup = (id: number) =>
      runs.reduce((sum, [part, , , count]) => sum + (part < id ? count : 0), 0);
    await openExplorer(page);
    const rank = page.locator('#ordinal');
    await expect(rank).toHaveValue('1');
    await button(page, 'Speed up').click();
    await button(page, 'Play T').click();
    await expect(button(page, 'Back one piece')).toBeEnabled();
    await expect(rank).toBeEnabled();
    const reads: string[] = [];
    page.on('request', (r) => {
      if (/\/atlas\/(pages|layer-)/.test(r.url())) reads.push(r.url());
    });
    await nextSamples(page, beforeGroup(partition(84, 4)) + 142178);
    await button(page, 'Random').click();
    await expect(rank).toHaveValue('142179');
    await expect(page.locator('.detail')).toHaveAttribute('data-live', 'true');
    await expect(page.locator('.bag-name')).toHaveText('J O S T');
    await expect(page.locator('.choice')).toHaveCount(4);
    await expect(button(page, 'Copy state ID')).toHaveText('8MXPQMVJN');
    await expect(button(page, 'Play')).toBeEnabled();
    await expect(button(page, 'Back one piece')).toBeDisabled();
    const picked = await checkIndexedBoard(page);
    expect(reads.length).toBeLessThanOrEqual(2);
    await expect(marker(page)).toHaveAttribute('data-state', picked);
    await button(page, 'Step forward').click();
    await expect(button(page, 'Back one piece')).toBeEnabled();
    await button(page, 'Back one piece').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', picked);
    await expect(button(page, 'Back one piece')).toBeDisabled();
    await button(page, 'Network view').click();
    await expect(marker(page)).toHaveAttribute('data-state', picked);
    await nextSamples(page, 0, nodes - 1);
    await button(page, 'Random').click();
    const firstPartition = 0;
    await expect(marker(page)).toHaveAttribute('data-current', String(firstPartition));
    await expect(page.locator('.outgoing .ink')).toHaveCount(1);
    await expect(button(page, 'Play O')).toBeEnabled();
    await button(page, 'Interactive').click();
    await expect(rank).toHaveValue('1');
    await expect(page.locator('.bag-name')).toHaveText('O');
    await checkIndexedBoard(page);
    await button(page, 'Random').click();
    await expect(rank).toHaveValue(String(nodes - beforeGroup(PARTITIONS - 1)));
    await expect(page.locator('.bag-name')).toHaveText('I J L O S T Z');
    await expect(button(page, 'Next board in group')).toBeDisabled();
    await checkIndexedBoard(page);
    await button(page, 'Previous board in group').click();
    await expect(page.locator('.detail')).toHaveAttribute('data-live', 'false');
    await expect(button(page, 'Previous inspected position')).toBeEnabled();
    await button(page, 'Restart').click();
    await expect(rank).toHaveValue('1');
    await expect(page.locator('.detail')).toHaveAttribute('data-live', 'true');
    await expect(button(page, 'Back one piece')).toBeDisabled();
    await expect(page.locator('.choice')).toHaveCount(7);
    await expect(page.locator('output')).toHaveText('2×');
    expect(await checkIndexedBoard(page)).toBe(start);
    await button(page, 'Network view').click();
    await button(page, 'Play O').click();
    await expect(marker(page)).not.toHaveAttribute('data-state', start);
    await button(page, 'Restart').click();
    await expect(marker(page)).toHaveAttribute('data-state', start);
    await expect(button(page, 'Back one piece')).toBeDisabled();
    await expect(button(page, 'Interactive')).toBeVisible();
  },
);

test(
  'an older Restart reply cannot cancel a more recent Random selection',
  { tag: '@indexed' },
  async ({ page }) => {
    // Queue the actual worker reply so the order of events is deterministic.
    await page.addInitScript(() => {
      let hold = false;
      window.addEventListener('hold-start', () => (hold = true));
      window.Worker = class extends Worker {
        constructor(...args: ConstructorParameters<typeof Worker>) {
          super(...args);
          this.addEventListener('message', (event) => {
            if (!hold || event.data.type !== 'scene') return;
            hold = false;
            event.stopImmediatePropagation();
            document.body.dataset.queued = 'true';
            window.addEventListener(
              'deliver-start',
              () => {
                this.dispatchEvent(new MessageEvent('message', { data: event.data }));
              },
              { once: true },
            );
          });
        }
      };
    });
    await openExplorer(page);
    await expect(enabledPosition(page)).toHaveValue('1');
    await page.keyboard.press('I');
    await expect(neighborhood(page)).toHaveAttribute('data-state', '297X');
    await expect(enabledPosition(page)).toHaveValue('1');
    await page.evaluate(() => window.dispatchEvent(new Event('hold-start')));
    const queued = page.waitForFunction(() => document.body.dataset.queued === 'true');
    await button(page, 'Restart').click();
    await queued;
    await nextSamples(page, 0);
    const gate = Promise.withResolvers<void>();
    await page.route('**/atlas/layer-*', async (route) => {
      await gate.promise;
      await route.continue();
    });
    try {
      const lookup = page.waitForRequest('**/atlas/layer-*');
      await button(page, 'Random').click();
      await lookup;
      await page.evaluate(() => window.dispatchEvent(new Event('deliver-start')));
      await expect(neighborhood(page)).toHaveAttribute('data-state', start);
      await expect(page.locator('#board')).toHaveAttribute('aria-busy', 'true');
      await expect(button(page, 'Play')).toBeDisabled();
    } finally {
      gate.resolve();
    }
    await expect(page.locator('.bag-name')).toHaveText('O');
    await expect(marker(page)).toHaveAttribute('data-current', '0');
    await expect(button(page, 'Back one piece')).toBeDisabled();
    await checkIndexedBoard(page);
  },
);

for (const action of ['Restart', 'Random'] as const) {
  test(
    `${action} supersedes a blocked random position without losing the confirmed board`,
    { tag: '@indexed' },
    async ({ page, request }) => {
      const { nodes } = await nativeIndex(request);
      await openExplorer(page);
      await expect(page.locator('#ordinal')).toHaveValue('1');
      await button(page, 'Play J').click();
      await expect(page.locator('.choice')).toHaveCount(6);
      await expect(enabledPosition(page)).toHaveValue(/^\d+$/);
      const last = await checkIndexedBoard(page);
      await nextSamples(page, 0, nodes - 1);
      let release!: () => void;
      const blocked = new Promise<void>((end) => {
        release = end;
      });
      await page.route(
        '**/atlas/layer-*',
        async (route) => {
          await blocked;
          await route.continue();
        },
        { times: 1 },
      );
      try {
        const lookup = page.waitForRequest('**/atlas/layer-*');
        await button(page, 'Random').click();
        await lookup;
        await expect(button(page, 'Play')).toBeDisabled();
        await expect(button(page, 'Step forward')).toBeDisabled();
        await expect(neighborhood(page)).toHaveAttribute('data-state', last);
        await expect(page.locator('#board')).toHaveAttribute('data-state', last);
        await expect(page.locator('#ordinal')).toBeDisabled();
        await button(page, action).click();
        await expect(page.locator('.choice')).toHaveCount(7);
        await expect(button(page, 'Back one piece')).toBeDisabled();
      } finally {
        release();
      }
      await page.unrouteAll({ behavior: 'wait' });
      await expect(button(page, 'Play')).toBeEnabled();
      await expect(page.locator('.detail')).toHaveAttribute('data-live', 'true');
      await expect(page.locator('#ordinal')).toBeEnabled();
      const actual = await checkIndexedBoard(page);
      if (action === 'Restart') expect(actual).toBe(start);
      else {
        await expect(button(page, 'Next board in group')).toBeDisabled();
        expect(actual).not.toBe(start);
      }
      await expect(marker(page)).toHaveAttribute('data-state', actual);
    },
  );
}

test(
  'failed Random keeps the current board playable and a retry can succeed',
  { tag: '@indexed' },
  async ({ page }) => {
    await openExplorer(page);
    await expect(page.locator('#ordinal')).toHaveValue('1');
    await nextSamples(page, 0);
    await page.route(
      '**/atlas/layer-*',
      (route) => route.fulfill({ status: 500, body: 'no data' }),
      {
        times: 1,
      },
    );
    await button(page, 'Random').click();
    await expect(page.getByText('Couldn’t load a random position. Try again.')).toBeVisible();
    await expect(button(page, 'Step forward')).toBeEnabled();
    expect(await checkIndexedBoard(page)).toBe(start);
    await button(page, 'Step forward').click();
    await expect(page.locator('.sample-error')).toHaveCount(0);
    await expect(neighborhood(page)).not.toHaveAttribute('data-state', start);
    await nextSamples(page, 0);
    await button(page, 'Random').click();
    await expect(page.locator('.bag-name')).toHaveText('O');
    await expect(page.locator('.sample-error')).toHaveCount(0);
    await expect(button(page, 'Play O')).toBeEnabled();
    await checkIndexedBoard(page);
  },
);
