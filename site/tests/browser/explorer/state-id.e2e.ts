import { expect, type Page } from '@playwright/test';
import { button, enabledPosition, holdRequests, positionInput, test } from '../fixtures';
import { PARTITIONS } from '../../../src/engine/network';
import { checkIndexedBoard } from '../board';
import {
  hoverTarget,
  marker,
  nativeIndex,
  network,
  openExplorer,
  openNetwork,
  start,
  tabKey,
} from './support';

// Exercise the real group and ordinal controls rather than relying on a
// particular initial game to put the inspector in a four-draw bag.
async function inspectFourDraws(page: Page) {
  await openNetwork(page);
  await expect(network(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
  await network(page).locator('[data-group="84"][data-class="4"] .hit').click();
  const rank = positionInput(page);
  await expect(rank).toHaveValue('1');
  await rank.fill('142179');
  await rank.press('Enter');
  await expect(rank).toHaveValue('142179');
}

test(
  'two bags on the same board have distinct State IDs and legal draws',
  { tag: '@indexed' },
  async ({ page }) => {
    await openNetwork(page);
    await expect(network(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
    for (const [id, bag, expected] of [
      [61, 'I L S T Z', 'V9Y'],
      [90, 'I J O T Z', 'VAV'],
    ] as const) {
      const dot = network(page).locator(`[data-group="${id}"][data-class="8"] .hit`);
      await hoverTarget(dot);
      await expect(page.locator('.tip')).toContainText(bag + ' available');
      await expect(page.locator('.tip')).toContainText('State ID ' + expected);
      await dot.click();
      await expect(page.locator('.detail-heading .bag-name')).toHaveText(bag);
      await expect(button(page, 'Copy state ID')).toHaveText(expected);
      await expect(page.locator('.board-heading .board-residue')).toHaveText('8 ≡ 8 (mod 10)');
      expect(await checkIndexedBoard(page)).toBe(expected);
      await page.keyboard.press('Escape');
    }
  },
);

test(
  'ID lookup and history restore the page containing the selected position',
  { tag: '@indexed' },
  async ({ page }) => {
    await inspectFourDraws(page);

    const strip = page.getByRole('region', { name: 'Position browser' });
    const find = strip.getByRole('button', { name: 'Find by State ID' });
    const rank = strip.getByRole('spinbutton', { name: 'Position in group' });
    await expect(rank).toHaveValue('142179');
    const original = await checkIndexedBoard(page);
    const dots = strip.locator('canvas');
    await expect(dots).toHaveAccessibleName('Positions 142001 through 142200');

    await expect(button(page, 'Find by State ID')).toHaveCount(1);
    await expect(button(page, 'Show current board')).toHaveCount(0);
    await find.hover();
    await expect(page.getByRole('tooltip')).toHaveText('Find by State ID');
    await find.press('Enter');
    const dialog = page.getByRole('dialog', { name: 'Find by State ID' });
    await expect(dialog).toContainText('Search all bags.');
    const field = dialog.getByRole('textbox', { name: 'State ID' });
    await expect(field).toBeFocused();
    await expect(dialog).toBeInViewport({ ratio: 1 });
    const lowerBoard = page.locator('.choice[data-piece="S"] rect[fill="transparent"]');
    const target = await lowerBoard.boundingBox();
    expect((await dialog.boundingBox())!.x).toBeGreaterThan(target!.x + target!.width);
    await field.fill('6N');
    await field.press('Enter');
    await expect(field).toHaveAccessibleDescription(/No indexed position/);
    await field.press('Escape');
    await expect(dialog).toHaveCount(0);
    await expect(find).toBeFocused();
    await expect(rank).toHaveValue('142179');
    await expect(dots).toHaveAccessibleName('Positions 142001 through 142200');
    expect(await checkIndexedBoard(page)).toBe(original);

    await find.press('Enter');
    await expect(field).toHaveValue('');
    await expect(dialog.getByRole('status')).toHaveCount(0);
    await field.fill('2N');
    await field.press('Enter');
    await expect(rank).toHaveValue('3211');
    await expect(dots).toHaveAccessibleName('Positions 3201 through 3400');
    const playback = page.getByRole('group', { name: 'Playback' });
    await expect(button(page, 'Previous inspected position')).toHaveCount(1);
    await playback.getByRole('button', { name: 'Previous inspected position' }).click();
    await expect(rank).toHaveValue('142179');
    await expect(dots).toHaveAccessibleName('Positions 142001 through 142200');
    expect(await checkIndexedBoard(page)).toBe(original);
    await rank.focus();
    await page.keyboard.press('Tab');
    // WebKit can skip native buttons when tabbing through form controls.
    if (await button(page, 'Next board in group').evaluate((el) => el === document.activeElement))
      await page.keyboard.press('Tab');
    await expect(find).toBeFocused();
    await expect(page.getByRole('tooltip')).toHaveText('Find by State ID');
    await find.press('Enter');
    await expect(field).toBeFocused();
    // Returning focus to Find should leave Escape free to exit inspection.
    await field.press('Escape');
    await expect(find).toBeFocused();
    await expect(page.getByRole('tooltip')).toHaveCount(0);
    await page.keyboard.press('Escape');
    await expect(marker(page)).toHaveAttribute('data-state', start);
    await expect(strip).toHaveCount(0);
  },
);

test(
  'a one-board index still supports ID lookup without enabling navigation',
  { tag: '@indexed' },
  async ({ page, request }) => {
    const index = await nativeIndex(request);
    // Keep the original first range and its digest. Only the empty board is indexed.
    await page.route('**/atlas/index.json', (route) =>
      route.fulfill({
        json: {
          ...index,
          complete: false,
          nodes: 1,
          edges: 7,
          runs: [index.runs[0]],
          hashes: [index.hashes[0]],
        },
      }),
    );
    await openExplorer(page);

    await expect(positionInput(page)).toHaveValue('1');
    await expect(button(page, 'Previous board in group')).toBeDisabled();
    await expect(button(page, 'Next board in group')).toBeDisabled();
    await expect(button(page, 'Previous page')).toBeDisabled();
    await expect(button(page, 'Next page')).toBeDisabled();
    await expect(page.locator('.shelf canvas')).toHaveAttribute('data-count', '1');
    await button(page, 'Find by State ID').click();
    const field = page.getByRole('textbox', { name: 'State ID' });
    await field.fill('3Z');
    await field.press('Enter');
    await expect(page.getByRole('dialog')).toHaveCount(0);
    await expect(page.locator('.detail')).toHaveAttribute('data-live', 'true');
    await expect(button(page, 'Previous inspected position')).toHaveCount(0);
    expect(await checkIndexedBoard(page)).toBe(start);
    await button(page, 'Random').click();
    await expect(enabledPosition(page)).toHaveValue('1');
    expect(await checkIndexedBoard(page)).toBe(start);

    // The other four full bags share this mask. None can use the one
    // class-zero board to stand in for a missing class.
    await button(page, 'Network view').click();
    const missing = network(page).locator('[data-group="126"][data-class="8"]');
    await expect(missing).toHaveAttribute('data-positions', '0');
    await hoverTarget(missing.locator('.hit'));
    await expect(page.locator('.tip')).toContainText('Outside the indexed preview');
    await expect(page.locator('.tip .state-facts')).toHaveCount(0);
    await missing.locator('.hit').click();
    await expect(page.locator('.detail')).toHaveCount(0);
    await expect(marker(page)).toHaveAttribute('data-state', start);
  },
);

test(
  'copy and find restore compact and legacy State IDs and keep the selection on a miss',
  { tag: '@indexed' },
  async ({ page }) => {
    // A local stub lets this test run in engines without clipboard grants and
    // leaves the visitor’s actual clipboard unchanged.
    await page.addInitScript(() => {
      Object.defineProperty(navigator, 'clipboard', {
        value: {
          writeText: async (text: string) => {
            document.documentElement.dataset.copied = text;
          },
        },
      });
    });
    await inspectFourDraws(page);
    const search = button(page, 'Find by State ID');
    const input = page.getByRole('textbox', { name: 'State ID' });
    const rank = positionInput(page);

    await expect(rank).toHaveValue('142179');
    await rank.fill('6674');
    await rank.press('Enter');
    await expect(button(page, 'Previous board in group')).toBeEnabled();
    const saved = await checkIndexedBoard(page);
    await button(page, 'Copy state ID').click();
    const id = (await page.locator('html').getAttribute('data-copied'))!;
    // The original decimal ID for this position exceeds Number.MAX_SAFE_INTEGER.
    expect(id).toBe('93M1YTN');
    await button(page, 'Next board in group').click();
    await expect(rank).toHaveValue('6675');
    const next = await checkIndexedBoard(page);
    expect(next).not.toBe(saved);
    await search.click();
    await input.fill('2.N');
    await input.press('Enter');
    await expect(page.getByRole('dialog')).toContainText('valid State ID');
    // A single occupied cell is impossible. Empty is reachable even mid-bag.
    await input.fill('6N');
    await input.press('Enter');
    await expect(page.getByRole('dialog')).toContainText('No indexed position');
    expect(await checkIndexedBoard(page)).toBe(next);
    await input.fill(id.toLowerCase());
    await input.press('Enter');
    await expect(page.getByRole('dialog')).toHaveCount(0);
    await expect(rank).toHaveValue('6674');
    expect(await checkIndexedBoard(page)).toBe(saved);
    await button(page, 'Previous inspected position').click();
    await expect(rank).toHaveValue('6675');
    expect(await checkIndexedBoard(page)).toBe(next);
    await search.click();
    await input.fill('593613700911480078293');
    await input.press('Enter');
    await expect(rank).toHaveValue('6674');
    expect(await checkIndexedBoard(page)).toBe(saved);
    await search.click();
    await input.fill('85');
    await input.press('Enter');
    await expect(rank).toHaveValue('3211');
    expect(await checkIndexedBoard(page)).toBe('2N');
    await expect(page.locator('.bag-name')).toHaveText('J O S T');
    await expect(page.locator('.choice')).toHaveCount(4);
    await search.click();
    await input.fill('u13');
    await input.press('Enter');
    await expect(page.locator('.bag-name')).toHaveText('I L O');
    expect(await checkIndexedBoard(page)).toBe('U13');
  },
);

test(
  'State ID search and Back restore both the board and the bag across groups',
  { tag: '@indexed' },
  async ({ page }) => {
    await openExplorer(page);
    const search = button(page, 'Find by State ID');
    const input = page.getByRole('textbox', { name: 'State ID' });
    const back = button(page, 'Previous inspected position');
    for (const [id, bag, rank] of [
      ['2N', 'J O S T', '3211'],
      ['3Z', 'I J L O S T Z', '1'],
    ] as const) {
      await search.click();
      await input.fill(id);
      await input.press('Enter');
      await expect(search).toBeFocused();
      await expect(page.locator('#ordinal')).toHaveValue(rank);
      await expect(page.locator('.bag-name')).toHaveText(bag);
      await expect(button(page, 'Copy state ID')).toHaveText(id);
      expect(await checkIndexedBoard(page)).toBe(id);
    }
    await back.click();
    await expect(page.locator('#ordinal')).toHaveValue('3211');
    expect(await checkIndexedBoard(page)).toBe('2N');
    await back.click();
    await expect(page.locator('#ordinal')).toHaveValue('1');
    expect(await checkIndexedBoard(page)).toBe(start);
  },
);

test(
  'closing an ID search cancels a pending lookup without changing the inspector',
  { tag: '@indexed' },
  async ({ page }) => {
    await openExplorer(page);

    const rank = positionInput(page);
    await expect(rank).toHaveValue('1');
    await holdRequests(page, '**/atlas/layer-7', 'all', async (started) => {
      await button(page, 'Find by State ID').click();
      const input = page.getByRole('textbox', { name: 'State ID' });
      await input.fill('9CQZ');
      await input.press('Enter');
      await started;
      await page.keyboard.press('Escape');
      await expect(page.getByRole('dialog')).toHaveCount(0);
    });
    await expect(rank).toHaveValue('1');
    expect(await checkIndexedBoard(page)).toBe(start);
    await expect(page.locator('.detail')).toHaveAttribute('data-live', 'true');
  },
);

test('late clipboard feedback cannot select or label a different board', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', {
      value: {
        writeText: () =>
          new Promise<void>((_, reject) => {
            window.addEventListener('deny-copy', () => reject(new Error('No access')), {
              once: true,
            });
          }),
      },
    });
  });
  await openExplorer(page);
  const copy = button(page, 'Copy game state ID');
  const status = copy.getByRole('status');
  await copy.click();
  await button(page, 'Play I').click();
  await expect(copy).toHaveAttribute('aria-description', '297X');
  await page.evaluate(() => window.dispatchEvent(new Event('deny-copy')));
  await expect(status).toBeEmpty();
  expect(await page.evaluate(() => window.getSelection()?.toString())).toBe('');
  await copy.click();
  await page.evaluate(() => window.dispatchEvent(new Event('deny-copy')));
  await expect(status).toHaveText('Select and copy the ID');
  expect(await page.evaluate(() => window.getSelection()?.toString())).toBe('297X');
});

test(
  'Tab leaves State ID search without submitting a draft or changing the board',
  { tag: '@indexed' },
  async ({ page, browserName }) => {
    await openExplorer(page);
    const tab = await tabKey(page, browserName);
    await button(page, 'Find by State ID').click();
    const field = page.getByRole('textbox', { name: 'State ID' });
    await expect(field).toBeFocused();
    await field.fill('297X');
    await page.keyboard.press(tab);
    await expect(button(page, 'Find')).toBeFocused();
    await page.keyboard.press(tab);
    await expect(field).toHaveCount(0);
    await expect(button(page, 'Next page')).toBeFocused();
    await expect(positionInput(page)).toHaveValue('1');
    expect(await checkIndexedBoard(page)).toBe(start);
  },
);
