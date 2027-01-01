import { expect } from '@playwright/test';
import { button, indexResponse, test } from '../fixtures';
import { PIECE_COLOR } from '../../../src/ui/tokens';
import { checkIndexedBoard, openAtlas, openJoinedBoard, JOIN_ID, THREE_DRAWS } from '../board';
import {
  neighborhood,
  hoverTarget,
  marker,
  openExplorer,
  openNetwork,
  standalone,
  start,
  tabKey,
} from './support';

test('reduced motion opens Interactive paused on the empty board with a full bag', async ({ page }) => {
  await openAtlas(page);
  await expect(button(page, 'Play')).toBeEnabled();
  await expect(button(page, 'Back one piece')).toBeDisabled();
  await expect(neighborhood(page)).toHaveAttribute('data-depth', '3');
  await expect(neighborhood(page)).toHaveAttribute('data-merged', 'true');
  await expect(page.locator('.choice')).toHaveCount(THREE_DRAWS.emptyBoardStates);
  await expect(marker(page)).toHaveAttribute('data-state', start);
  expect(await checkIndexedBoard(page)).toBe(start);
});

test('playing I, S, J reaches the shared destinations with real draw history', async ({ page }) => {
  await openJoinedBoard(page);
  const graph = neighborhood(page);
  await expect(graph).toHaveAttribute('data-depth', '3');
  await expect(graph).toHaveAttribute('data-merged', 'true');
  await expect(button(page, 'Play')).toBeEnabled();
  await expect(page.locator('.bag-name')).toHaveText('L O T Z');
  await expect(graph.locator('.choice[data-direct]')).toHaveCount(4);
  await expect(graph.locator('.choice[data-paths="2"]')).toHaveCount(6);
  await expect(graph.locator('.choice[data-paths="6"]')).toHaveCount(4);
  await expect(page.locator('iframe, .draw-motion')).toHaveCount(0);
  expect(await checkIndexedBoard(page)).toBe(JOIN_ID);
  for (const id of ['KPH7S', '297X', start]) {
    await button(page, 'Back one piece').click();
    await expect(graph).toHaveAttribute('data-state', id);
    expect(await checkIndexedBoard(page)).toBe(id);
  }
  await expect(button(page, 'Back one piece')).toBeDisabled();
  await expect(button(page, 'Show 3 draws')).toHaveAttribute('aria-pressed', 'true');
});

test('Restart returns to the empty board with one action per legal draw', async ({ page }) => {
  await openExplorer(page);
  const header = page.locator('header');
  await expect(header.getByRole('button')).toHaveCount(2);
  await expect(header.getByRole('button', { name: 'Theme' })).toBeVisible();
  await expect(header.getByRole('button', { name: 'About Tetris Atlas' })).toBeVisible();
  await expect(page.locator('header nav, .decisions, .origin, .menu')).toHaveCount(0);
  await expect(page.getByText('Starting position')).toHaveCount(0);
  await expect(button(page, 'Network view')).toBeVisible();
  await expect(page.locator('.surface')).toHaveAttribute('inert', '');
  await expect(page.locator('.bag-name')).toHaveText('I J L O S T Z');
  await expect(button(page, 'Copy state ID')).toHaveText('3Z');
  await expect(page.getByRole('group', { name: 'New game' }).getByRole('button')).toHaveText([
    'Restart',
    'Random',
  ]);
  await expect(button(page, 'Back one piece')).toBeDisabled();
  expect(await checkIndexedBoard(page)).toBe(start);
  // Random becomes enabled once the viewer has chosen its source of positions.
  await expect(button(page, 'Random')).toBeEnabled();
  expect((await indexResponse(page)).status()).toBe(standalone ? 204 : 200);
  await expect(page.getByRole('region', { name: 'Position browser' })).toHaveCount(
    standalone ? 0 : 1,
  );
  await hoverTarget(button(page, 'Reading the interactive view'));
  await expect(page.getByRole('dialog', { name: 'Reading the interactive view' })).toContainText(
    'current game board',
  );
  await page.keyboard.press('Escape');
  await expect(neighborhood(page)).toBeVisible();
});

test('offline file works without a network or a position archive', async ({ page, context }) => {
  const external: string[] = [];
  page.on('request', (r) => {
    if (/^https?:/.test(r.url())) external.push(r.url());
  });
  await context.setOffline(true);
  await openExplorer(page, Bun.pathToFileURL('dist/index.html').href);
  const html = await Bun.file('dist/index.html').text();
  expect(html).toMatch(/<!--\s*For Eden,.*little lizard.*🦎[^<>]*-->/);
  await expect(page.locator('body')).not.toContainText('Eden', { useInnerText: true });
  await expect(page.getByRole('link', { name: 'alex@taoa.io' })).toHaveAttribute(
    'href',
    'mailto:alex@taoa.io',
  );
  await expect(page.getByRole('link', { name: 'Report a bug' })).toHaveAttribute(
    'href',
    /^mailto:alex\+atlas@taoa\.io\?/,
  );

  await button(page, 'Random').click();
  await expect(neighborhood(page)).not.toHaveAttribute('data-state', start);
  const picked = await checkIndexedBoard(page);
  await expect(button(page, 'Back one piece')).toBeDisabled();
  await button(page, 'Step forward').click();
  await expect(neighborhood(page)).not.toHaveAttribute('data-state', picked);
  await button(page, 'Back one piece').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', picked);
  await button(page, 'Restart').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await expect(page.locator('.choice')).toHaveCount(7);
  await expect(page.locator('.collection')).toHaveCount(0);
  await expect(button(page, 'Find by State ID')).toHaveCount(0);
  await expect(button(page, 'Copy state ID')).toHaveText('3Z');
  await expect(page.locator('.board-residue')).toHaveText('0 ≡ 0 (mod 10)');
  await button(page, 'Show 3 draws').click();
  await expect(page.locator('.choice')).toHaveCount(THREE_DRAWS.emptyBoardStates);
  await button(page, 'Play').click();
  await expect(neighborhood(page)).not.toHaveAttribute('data-state', start);
  await button(page, 'Pause').click();
  await expect(neighborhood(page)).toHaveAttribute('data-depth', '3');
  await expect(page.locator('.choice').last()).toHaveAttribute('data-path', /^.{3}$/);
  await button(page, 'Restart').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await expect(page.locator('.choice')).toHaveCount(THREE_DRAWS.emptyBoardStates);
  await button(page, 'Network view').click();
  const old = await marker(page).getAttribute('data-state');
  await page.keyboard.press('J');
  await expect(marker(page)).not.toHaveAttribute('data-state', old!);
  await button(page, 'Back one piece').click();
  await expect(marker(page)).toHaveAttribute('data-state', old!);
  expect(external).toEqual([]);
});

test('Interactive and Network switch in place and preserve the camera and paused board', async ({
  page,
}) => {
  await openNetwork(page);
  const world = page.locator('svg.atlas > g');
  const interactive = button(page, 'Interactive');
  const network = button(page, 'Network view');
  const board = page.locator('#board');

  await expect(neighborhood(page)).toHaveCount(0);
  await page.evaluate(() => document.fonts.ready);
  for (const [width, height] of [
    [1280, 810],
    [390, 844],
    [568, 320],
  ] as const) {
    await page.setViewportSize({ width, height });
    await button(page, 'Zoom in').click();
    await expect(page.locator('.overview-map')).toBeVisible();
    const transform = (await world.getAttribute('transform'))!;
    const corner = await interactive.boundingBox();
    await button(page, 'Play').click();
    await interactive.click();
    await expect(button(page, 'Play')).toBeEnabled();
    const paused = (await board.getAttribute('data-state'))!;
    await expect(neighborhood(page)).toHaveAttribute('data-state', paused);
    await expect(network).toHaveText('Network');
    await expect(network.locator('.lucide-arrow-left')).toHaveCount(0);
    expect(await network.boundingBox()).toEqual(corner);
    await network.click();
    await expect(interactive).toBeVisible();
    await expect(world).toHaveAttribute('transform', transform);
    await expect(marker(page)).toHaveAttribute('data-state', paused);
    await expect(button(page, 'Play')).toBeEnabled();
    await button(page, 'Fit whole graph').click();
    await expect(page.locator('.overview-map')).toHaveCount(0);
  }
});

test('a piece that disappears in a clear still has four visible landing cells before play', async ({
  page,
}) => {
  await openExplorer(page);
  await page.keyboard.press('L');
  await expect(neighborhood(page)).not.toHaveAttribute('data-state', start);
  await page.keyboard.press('J');
  await expect(neighborhood(page)).toHaveAttribute('data-state', '4MH4Z');
  const choice = page.locator('.choice[data-piece=I]');
  await expect(choice.locator('[data-placed=I]')).toBeVisible();
  await expect(choice.locator('[data-clear-row]')).toHaveAttribute('data-clear-row', '0');
  await expect(choice).toHaveAccessibleDescription(/Clears 1 row/);
  await expect(choice.locator('[data-placed=I]')).toHaveAttribute(
    'd',
    'M6 -1h1v1h-1ZM7 -1h1v1h-1ZM8 -1h1v1h-1ZM9 -1h1v1h-1Z',
  );
  // The well keeps its usual translucent ghost. No clearing color or outline
  // should alter any of the six cells already on the floor.
  const floor = () =>
    page.locator('#board').evaluate((el: HTMLCanvasElement) => {
      const unit = el.width / 10;
      const ctx = el.getContext('2d')!;
      return {
        // Sample inside the cells. Canvas edges can have different subpixel coverage after a repaint.
        filled: Array.from({ length: 6 }, (_, x) =>
          Array.from(ctx.getImageData((x + 0.5) * unit, el.height - 0.5 * unit, 1, 1).data),
        ),
        ghostAlpha: ctx.getImageData(unit * 7.5, el.height - 0.5 * unit, 1, 1).data[3],
      };
    });
  const before = await floor();
  const hit = choice.locator('rect[fill="transparent"]');
  await hoverTarget(hit);
  await expect(button(page, 'Play I')).toHaveAttribute('aria-pressed', 'true');
  await expect(choice.locator('[data-clear-row]')).toHaveCSS('fill', 'rgb(216, 221, 229)');
  const after = await floor();
  expect(after.filled).toEqual(before.filled);
  expect(before.ghostAlpha).toBe(0);
  expect(after.ghostAlpha).toBeGreaterThan(0);
  expect(after.ghostAlpha).toBeLessThan(128);
  await expect(page.locator('#board')).toHaveAttribute('aria-label', /I at column/);
  await expect(page.locator('#board')).not.toHaveAttribute('aria-label', /Clears/);
  expect(await checkIndexedBoard(page)).toBe('4MH4Z');
  await button(page, 'Show 2 draws').click();
  const landing = page.locator('.choice[data-path=I] rect[fill="transparent"]');
  await hoverTarget(landing);
  const preview = page.locator('.path-preview [data-clear-row]');
  await expect(preview).toHaveCSS('fill', 'rgb(216, 221, 229)');
  await expect(preview).toHaveCSS('stroke', 'rgba(0, 0, 0, 0)');
  await expect(preview).toHaveAttribute('data-clear-row', '0');
  await landing.click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', '280X');
  expect(await checkIndexedBoard(page)).toBe('280X');
  await expect(page.locator('.center-board [data-clear-row]')).toHaveCount(0);
});

test(
  'indexed previews show every clearing row, including nonadjacent ones, before settling',
  { tag: '@indexed' },
  async ({ page }) => {
    await openExplorer(page);
    for (const [from, piece, rows, to] of [
      ['6KNXPKPKC8', 'Z', [2], '10A88TBZ'],
      ['VESE8WM2', 'I', [1, 2], 'GB54AFZ'],
      ['11SZDDQ1W2', 'I', [0, 1, 3], 'J3D4KQZ'],
      ['5P0W77RY3HW2', 'I', [0, 1, 2, 3], '28DV3KZ'],
    ] as const) {
      await button(page, 'Find by State ID').click();
      const input = page.getByRole('textbox', { name: 'State ID' });
      await input.fill(from);
      await input.press('Enter');
      await expect(neighborhood(page)).toHaveAttribute('data-state', from);
      const target = page.locator(`.choice[data-piece="${piece}"]`);
      await target.focus();
      const bands = target.locator('[data-clear-row]');
      await expect(bands).toHaveCount(rows.length);
      expect(
        await bands.evaluateAll((elements) =>
          elements.map((el) => Number(el.getAttribute('data-clear-row'))),
        ),
      ).toEqual(rows);
      for (const [i, row] of rows.entries()) {
        await expect(bands.nth(i)).toBeVisible();
        await expect(bands.nth(i)).toHaveCSS('fill', 'rgb(216, 221, 229)');
        await expect(bands.nth(i)).toHaveCSS('stroke', 'rgba(0, 0, 0, 0)');
        await expect(bands.nth(i)).toHaveCSS('fill-opacity', '0.68');
        const y = Number(await bands.nth(i).getAttribute('y'));
        const height = Number(await bands.nth(i).getAttribute('height'));
        expect(y + height / 2).toBeCloseTo(-row - 0.5);
        expect(height).toBeGreaterThan(0.75);
        expect(height).toBeLessThan(1);
      }
      await expect(target.locator('[data-placed]')).toHaveAttribute('fill', PIECE_COLOR[piece]);
      expect(await checkIndexedBoard(page)).toBe(from);
      await page.keyboard.press('Enter');
      await expect(neighborhood(page)).toHaveAttribute('data-state', to);
      expect(await checkIndexedBoard(page)).toBe(to);
    }
  },
);

test('choosing a successor highlights its board without outlining the arrow', async ({
  page,
  browserName,
}) => {
  await openExplorer(page);

  const choice = page.locator('.choice[data-piece="J"]');
  const target = choice.locator('.cutout');
  const inactive = await target.evaluate((el) => getComputedStyle(el).fill);
  await choice.locator('rect[fill="transparent"]').hover();
  await expect(target).not.toHaveCSS('fill', inactive);
  await page.mouse.down();
  try {
    await expect(choice).toHaveCSS('outline-style', 'none');
  } finally {
    await page.mouse.up();
  }
  await expect(page.locator('.choice')).toHaveCount(6);
  await expect(choice).toHaveCount(0);
  const next = page.locator('.choice').first();
  await page.mouse.move(0, 0);
  await next.focus();
  const tab = await tabKey(page, browserName);
  await page.keyboard.press(tab);
  await expect(button(page, 'Return to graph')).toBeFocused();
  await page.keyboard.press('Shift+' + tab);
  await expect(next).toBeFocused();
  await expect(next).toHaveCSS('outline-style', 'none');
  await expect(next.locator('.cutout')).not.toHaveCSS('fill', inactive);
  await page.keyboard.press('Enter');
  await expect(page.locator('.choice')).toHaveCount(5);
});

test('camera stays in the same corner and controls the active diagram', async ({ page }) => {
  await openNetwork(page);
  const camera = page.getByRole('group', { name: 'Graph camera' });
  const initial = await camera.boundingBox();
  const exercise = async (selector: string) => {
    await expect(camera).toHaveCount(1);
    await expect(camera.getByRole('button')).toHaveCount(4);
    await expect(button(page, 'Follow play')).toHaveCount(0);
    expect(await camera.boundingBox()).toEqual(initial);
    const world = page.locator(selector);
    const fit = (await world.getAttribute('transform'))!;
    await button(page, 'Zoom in').click();
    await expect(world).not.toHaveAttribute('transform', fit);
    await button(page, 'Zoom out').click();
    await expect(world).toHaveAttribute('transform', fit);
    await button(page, 'Zoom out').click();
    await expect(world).not.toHaveAttribute('transform', fit);
    await button(page, 'Fit whole graph').click();
    await expect(world).toHaveAttribute('transform', fit);
  };
  await exercise('.atlas > g');
  await button(page, 'Inspect current board').click();
  await expect(page.locator('.choice')).toHaveCount(7);

  await exercise('.neighborhood > g');
  await button(page, 'Return to graph').click();
  await expect(marker(page)).toBeVisible();
});
