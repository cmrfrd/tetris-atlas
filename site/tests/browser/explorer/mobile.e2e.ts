import { expect } from '@playwright/test';
import { button, enabledPosition, positionInput, test } from '../fixtures';
import { checkIndexedBoard } from '../board';
import {
  neighborhood,
  marker,
  network,
  nextSamples,
  openExplorer,
  outlinedSpokes,
  standalone,
  start,
} from './support';

test.use({ hasTouch: true, isMobile: true, viewport: { width: 390, height: 844 } });

test('tap a colored destination and return from inspection on a narrow screen', async ({
  page,
  browserName,
}) => {
  test.skip(browserName === 'firefox', 'Playwright does not emulate mobile Firefox');

  await openExplorer(page);
  await button(page, 'About Tetris Atlas').tap();
  const intro = page.getByRole('dialog', { name: 'About Tetris Atlas' });
  await expect(intro).toBeInViewport({ ratio: 0.99 });
  const contact = intro.getByRole('link', { name: 'alex@taoa.io' });
  await contact.scrollIntoViewIfNeeded();
  await expect(contact).toBeInViewport({ ratio: 0.99 });
  await page.locator('h1').tap();
  await expect(intro).toHaveCount(0);
  await button(page, 'Reading the interactive view').tap();
  await expect(page.getByRole('dialog')).toContainText('Draw depth');
  await page.locator('h1').tap();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  if (!standalone) {
    await button(page, 'Play').tap();
    await button(page, 'Pause to browse').tap();
    await expect(button(page, 'Play')).toBeEnabled();
    await expect(enabledPosition(page)).toHaveValue(/^\d+$/);
    await expect(page.locator('#ordinal')).not.toBeFocused();
    await nextSamples(page, 0);
  }
  await button(page, 'Random').tap();
  if (!standalone) await expect(page.locator('.bag-name')).toHaveText('O');
  await button(page, 'Restart').tap();
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await button(page, 'Network view').tap();
  const preview = button(page, 'Interactive').locator('.interactive-preview');
  for (const [width, height] of [
    [320, 568],
    [375, 667],
    [568, 320],
    [390, 844],
  ] as const) {
    await page.setViewportSize({ width, height });
    await expect(preview).toBeInViewport({ ratio: 0.99 });
    await preview.tap();
    await expect(neighborhood(page)).toHaveAttribute('data-state', start);
    await button(page, 'Network view').tap();
    await button(page, 'Reading the network').tap();
    const legend = page.getByRole('dialog', { name: 'Reading the network' });
    await expect(legend).toBeInViewport({ ratio: 0.99 });
    await expect(legend.getByRole('button', { name: 'Current position' })).toBeInViewport();
    expect(await legend.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
    await page.locator('h1').tap();
    await expect(legend).toHaveCount(0);
    // At fit scale a mobile browser can redirect an exact I tap to the J beside it.
    await page.locator('.outgoing [data-piece="I"] circle').tap();
    await expect(marker(page)).toHaveAttribute('data-state', '297X');
    await button(page, 'Back one piece').tap();
    await expect(marker(page)).toHaveAttribute('data-state', start);
  }
  const world = page.locator('svg.atlas > g');
  const fit = (await world.getAttribute('transform'))!;
  const spoke = page.locator('.atlas .spoke[data-draw="2"] .class-target');
  expect((await spoke.boundingBox())!.width).toBeGreaterThanOrEqual(24);
  await spoke.tap();
  await expect.poll(() => outlinedSpokes(page)).toEqual([2, 7, 12, 17, 22, 27, 32]);
  await page.locator('.atlas .spoke[data-draw="4"] .class-target').tap();
  await expect.poll(() => outlinedSpokes(page)).toEqual([4, 9, 14, 19, 24, 29, 34]);
  await page.locator('h1').tap();
  await expect.poll(() => outlinedSpokes(page)).toEqual([]);
  await expect(marker(page)).toHaveAttribute('data-state', start);
  await expect(world).toHaveAttribute('transform', fit);
  const selected = page.locator('.outgoing [data-piece="I"]');
  const destination = await selected.getAttribute('data-to');
  await selected.locator('circle').tap();
  await expect(marker(page)).toHaveAttribute('data-current', destination!);
  await expect(world).toHaveAttribute('transform', fit);
  await button(page, 'Interactive').tap();
  await expect(page.locator('.choice')).toHaveCount(6);
  await page.locator('.game-id .help').tap();
  await expect(page.getByRole('dialog')).toContainText('occupied board cells');
  await expect(page.locator('.state-formula')).toHaveText('base32((pack(board) << 7n) | bag)');
  await page.locator('h1').tap();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await button(page, 'Network view').tap();
  if (!standalone) {
    await button(page, 'Fit whole graph').tap();
    await network(page).locator('[data-group="126"][data-class="0"] .hit').tap();
    await expect(page.locator('.detail')).toBeVisible();
    await expect(page.locator('.choice')).toHaveCount(7);
    await checkIndexedBoard(page);
    const id = await neighborhood(page).getAttribute('data-state');
    await button(page, 'How to browse positions').tap();
    await expect(page.getByRole('dialog')).toContainText('purple dot');
    await page.locator('h1').tap();
    await expect(page.getByRole('dialog')).toHaveCount(0);
    await expect(neighborhood(page)).toHaveAttribute('data-state', id!);
    const rank = positionInput(page);
    await button(page, 'Next page').tap();
    await expect(rank).toHaveValue('201');
    await button(page, 'Next board in group').tap();
    await expect(rank).toHaveValue('202');
    await button(page, 'Previous page').tap();
    await expect(rank).toHaveValue('2');
    const dots = page.locator('.shelf canvas');
    const rect = (await dots.boundingBox())!;
    await dots.tap({
      position: { x: rect.width / 2 - rect.width / 100, y: (rect.height * 5) / 8 },
    });
    await expect(rank).toHaveValue('125');
    await checkIndexedBoard(page);
    const find = button(page, 'Find by State ID');
    await expect(find.locator('span')).toBeHidden();
    await find.tap();
    const dialog = page.getByRole('dialog', { name: 'Find by State ID' });
    await expect(dialog).toBeInViewport({ ratio: 1 });
    const field = dialog.getByRole('textbox', { name: 'State ID' });
    await field.tap();
    await field.fill('3Z');
    await dialog.getByRole('button', { name: 'Find', exact: true }).tap();
    await expect(dialog).toHaveCount(0);
    expect(await checkIndexedBoard(page)).toBe(start);
  }
});
