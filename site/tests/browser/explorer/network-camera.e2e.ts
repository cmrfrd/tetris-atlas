import { expect } from '@playwright/test';
import { button, test } from '../fixtures';
import { initState } from '../../../src/engine/board';
import { stateFromId, stateId } from '../../../src/engine/state-id';
import { BAG_ORDER } from '../../../src/engine/pieces';
import { Family } from '../../../src/engine/family';
import { reply } from '../../../src/engine/player';
import { PIECE_COLOR } from '../../../src/ui/tokens';
import { readGaps } from '../../fixture';
import { checkIndexedBoard } from '../board';
import {
  neighborhood,
  firstBag,
  hoverTarget,
  marker,
  network,
  openExplorer,
  openNetwork,
  start,
} from './support';

test('hovering the current marker previews the live board and clicking opens that same state', async ({
  page,
}) => {
  await openNetwork(page);
  const tip = page.locator('.tip');
  const reads: string[] = [];
  page.on('request', (request) => {
    if (/\/atlas\/(pages|layer-)/.test(request.url())) reads.push(request.url());
  });

  await hoverTarget(marker(page));
  await expect(tip.locator('.state-facts')).toHaveAttribute('data-state-id', start);
  await expect(tip).toContainText('Current position');
  await expect(tip.locator('svg .cutout')).toBeVisible();
  await expect(tip.locator('[data-placed]')).toHaveCount(0);
  await expect(tip).toContainText('Bag 1 · Draw 1 of 35');

  // A keyboard draw leaves the pointer parked on the previous position.
  await page.keyboard.press('I');
  await expect(marker(page)).toHaveAttribute('data-state', '297X');
  await expect(tip).toHaveCount(0);

  await page.keyboard.press('O');
  await expect(marker(page)).not.toHaveAttribute('data-state', '297X');
  await page.keyboard.press('S');
  const live = 'KPKFR';
  await expect(marker(page)).toHaveAttribute('data-state', live);
  await button(page, 'Zoom in').click();
  await hoverTarget(marker(page));
  await expect(tip.locator('.state-facts')).toHaveAttribute('data-state-id', live);
  await expect(tip).toContainText('Cell class 12 ≡ 2 (mod 10)');
  await expect(tip).toContainText('J L T Z available');
  await expect(tip).toContainText('Bag 1 · Draw 4 of 35');
  await expect(tip.locator('svg [data-placed]')).toHaveCount(0);
  // Compare the drawn thumbnail with the exact occupied cells of the live state.
  const columns = await tip.locator('svg path[fill="currentColor"]').evaluate((path) => {
    const shape = new Path2D(path.getAttribute('d')!);
    const ctx = document.createElement('canvas').getContext('2d')!;
    return Array.from({ length: 10 }, (_, x) => {
      let mask = 0;
      for (let y = 0; y < 20; y++) if (ctx.isPointInPath(shape, x + 0.5, -y - 0.5)) mask |= 1 << y;
      return mask;
    });
  });
  expect(columns).toEqual(Array.from(stateFromId(live)!.board));

  await page.mouse.move(1, 1);
  await expect(tip).toHaveCount(0);
  await hoverTarget(marker(page));
  await expect(tip.locator('.state-facts')).toHaveAttribute('data-state-id', live);
  expect(reads).toEqual([]);
  await marker(page).click();
  await expect(tip).toHaveCount(0);
  await expect(neighborhood(page)).toHaveAttribute('data-state', live);
  await button(page, 'Network view').click();
  await expect(tip).toHaveCount(0);
});

test(
  'Cycle inspection and previews resolve the exact class within one bag',
  { tag: '@indexed' },
  async ({ page }) => {
    await openNetwork(page);
    const ring = network(page).locator('[data-group="126"][data-class="8"] .hit');
    await hoverTarget(ring);
    await expect(page.locator('.tip')).toContainText('209,107 distinct boards');
    await expect(page.locator('.tip')).toContainText('Bag 2 · Draw 8 of 35');
    await expect(page.locator('.atlas .spoke[data-preview]')).toHaveAttribute('data-draw', '8');
    await expect(page.locator('.atlas .spoke[aria-current=true]')).toHaveAttribute(
      'data-draw',
      '1',
    );
    await expect(page.locator('.tip .state-facts')).toContainText('9CQZ');
    await ring.click();
    await expect(page.locator('.board-residue')).toHaveText('18 ≡ 8 (mod 10)');
    await expect(page.locator('.detail #ordinal')).toHaveValue('1');
    await expect(page.locator('.game-id .id-digits')).toHaveText('9CQZ');
    await checkIndexedBoard(page);
    await expect(page.locator('.overview-map circle')).toHaveCount(2);
    await expect(page.locator('.overview-map .sector > .tint')).toHaveCount(5);
    await expect(page.locator('.overview-map text')).toHaveCount(0);
    await expect(page.locator('.overview-map .spoke')).toHaveCount(0);
    await button(page, 'Network view').click();
    await expect(page.locator('.atlas .cycle-guide')).toBeVisible();
    await expect(page.locator('.atlas .spoke[data-preview]')).toHaveCount(0);
    await expect(marker(page)).toHaveAttribute('data-state', start);
    for (const { piece, columns, remaining } of firstBag) {
      await page.keyboard.press(piece);
      await expect(marker(page)).toHaveAttribute(
        'data-state',
        stateId({ board: Uint32Array.from(columns), remaining }),
      );
    }
    await expect(page.locator('.cycle-guide .cell-value')).toHaveText('8 mod 10');
    const target = network(page).locator('[data-group="61"][data-class="6"] .hit');
    await hoverTarget(target);
    await expect(page.locator('.tip .state-facts')).toContainText('≡ 6');
    const id = (await page.locator('.tip .state-facts').getAttribute('data-state-id'))!;
    await target.click();
    await expect(page.locator('.bag-name')).toHaveText('I L S T Z');
    await expect(page.locator('.board-residue')).toContainText('≡ 6');
    await expect(page.locator('.game-id .id-digits')).toHaveText(id);
    await checkIndexedBoard(page);
  },
);

test('Cycle zooms from bag labels to real board thumbnails without loading a page', async ({
  page,
}) => {
  await openNetwork(page);
  await page.mouse.move(1, 1);
  const reads: string[] = [];
  page.on('request', (r) => {
    if (/\/atlas\/(pages|layer-)/.test(r.url())) reads.push(r.url());
  });
  const svg = page.locator('.atlas');
  await expect(svg).toHaveAttribute('data-detail', 'overview');
  for (let i = 0; i < 4; i++) await button(page, 'Zoom in').click();
  await expect(svg).toHaveAttribute('data-detail', 'labels');
  await expect(svg.locator('.web text')).toHaveCount(635);
  await expect(svg.locator('.outgoing .choice-label')).toHaveText([...BAG_ORDER]);
  await button(page, 'Zoom in').click();
  await expect(svg).toHaveAttribute('data-detail', 'boards');
  await expect(svg.locator('.choice-label .cutout')).toHaveCount(7);
  await expect(svg.locator('.relations path[visibility="hidden"]')).toHaveCount(7);
  for (const piece of BAG_ORDER) {
    await expect(svg.locator(`[data-piece="${piece}"] [data-placed="${piece}"]`)).toHaveAttribute(
      'fill',
      PIECE_COLOR[piece],
    );
  }
  await button(page, 'Fit whole graph').click();
  await expect(svg.locator('.web text,.choice-label')).toHaveCount(0);
  await expect(marker(page)).toHaveAttribute('data-state', start);
  expect(reads).toEqual([]);
  await button(page, 'Zoom in').click();
  await button(page, 'Interactive').click();
  const view = page.locator('.atlas > g');
  const transform = (await view.getAttribute('transform'))!;
  await button(page, 'Network view').click();
  await expect(page.locator('.atlas .cycle-guide')).toBeVisible();
  await expect(view).toHaveAttribute('transform', transform);
});

test('Cycle keeps the camera steady when hovering and playing a thumbnail', async ({ page }) => {
  await openNetwork(page);
  const family = Family.decode(readGaps());
  const z = reply(initState(), 'Z', family);
  const l = reply(z.after, 'L', family);
  const j = reply(l.after, 'J', family);
  for (const edge of [z, l]) {
    await page.keyboard.press(edge.piece);
    await expect(marker(page)).toHaveAttribute('data-state', edge.to);
  }
  await button(page, 'Play I').hover();
  for (let i = 0; i < 5; i++) await button(page, 'Zoom in').click();
  const world = page.locator('.atlas > g');
  const transform = (await world.getAttribute('transform'))!;
  const target = page.locator('.outgoing [data-piece="J"] .choice-label');
  await target.hover();
  await expect(page.locator('.outgoing .selected')).toHaveAttribute('data-piece', 'J');
  await expect(world).toHaveAttribute('transform', transform);
  await target.click();
  await expect(marker(page)).toHaveAttribute('data-state', j.to);
  await expect(world).toHaveAttribute('transform', transform);
  await button(page, 'Back one piece').click();
  await expect(marker(page)).toHaveAttribute('data-state', l.to);
  await expect(world).toHaveAttribute('transform', transform);
});

test('Cycle standalone follows legal draws to the selected refill class', async ({
  page,
  context,
}) => {
  await context.setOffline(true);
  await openExplorer(page, Bun.pathToFileURL('dist/index.html').href);
  await button(page, 'Network view').click();
  for (let i = 0; i < 3; i++) await button(page, 'Speed up').click();
  const target = network(page).locator('[data-group="126"][data-class="8"]');
  await target.locator('.hit').click();
  await expect(marker(page)).toHaveAttribute('data-current', '634');
  await expect(page.locator('.draw-number')).toHaveText('Draw 8 / 35');
  await expect(page.locator('.outgoing [data-piece]')).toHaveCount(7);
  await expect(button(page, 'Play')).toBeEnabled();
  await hoverTarget(marker(page));
  const live = await marker(page).getAttribute('data-state');
  await expect(page.locator('.tip .state-facts')).toHaveAttribute('data-state-id', live!);
  await expect(page.locator('.tip')).toContainText('Bag 2 · Draw 8 of 35');
  await expect(page.locator('.tip svg .cutout')).toBeVisible();
  await button(page, 'Interactive').click();
  await expect(page.locator('.board-residue')).toContainText('≡ 8');
});

test('camera zoom, pan, fit, keyboard and speed limits', async ({ page }) => {
  await openNetwork(page);
  const world = page.locator('svg.atlas > g');
  const fit = await world.getAttribute('transform');
  await button(page, 'Zoom in').click();
  await expect(world).not.toHaveAttribute('transform', fit!);
  const close = await world.getAttribute('transform');
  await page.mouse.move(750, 325);
  await page.mouse.down();
  await page.mouse.move(686, 386, { steps: 6 });
  await page.mouse.up();
  await expect(world).not.toHaveAttribute('transform', close!);
  const panned = await world.getAttribute('transform');
  const before = await marker(page).getAttribute('data-state');
  await button(page, 'Step forward').click();
  await expect(marker(page)).not.toHaveAttribute('data-state', before!);
  await expect(world).toHaveAttribute('transform', panned!);
  await button(page, 'Back one piece').click();
  await expect(marker(page)).toHaveAttribute('data-state', before!);
  await button(page, 'Fit whole graph').click();
  await expect(world).toHaveAttribute('transform', fit!);
  for (let n = 0; n < 3; n++) await button(page, 'Speed up').click();
  await expect(button(page, 'Speed up')).toBeDisabled();
  await expect(page.locator('output')).toHaveText('8×');
  for (let n = 0; n < 5; n++) await page.keyboard.press('[');
  await expect(button(page, 'Slow down')).toBeDisabled();
  await expect(page.locator('output')).toHaveText('0.25×');
  await page.keyboard.press(']');
  await expect(page.locator('output')).toHaveText('0.5×');
  await hoverTarget(button(page, 'Reading the network'));
  await expect(page.getByRole('dialog')).toContainText('colored arrow');
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  await expect(page.locator('header nav')).toHaveCount(0);
  await expect(button(page, 'Decisions')).toHaveCount(0);
  await expect(page.getByRole('status').filter({ hasText: /Opening/ })).toHaveCount(0);
});

test('a moving marker leaves the graph fixed and avoids previews under a parked pointer', async ({
  page,
}) => {
  await openNetwork(page);

  await expect(marker(page)).toHaveAttribute('data-state', start);
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  for (let n = 0; n < 3; n++) await button(page, 'Speed up').click();
  const box = (await marker(page).locator('.pin').boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await expect(page.locator('.tip .state-facts')).toHaveAttribute('data-state-id', start);
  const readings = await page.evaluate(async () => {
    const marker = document.querySelector('.atlas .marker .pin')!;
    const world = document.querySelector('.atlas > g')!;
    const origin = world.getAttribute('transform');
    const center = marker.getBoundingClientRect();
    const board = document.querySelector<HTMLCanvasElement>('#board')!;
    const start = performance.now();
    let state = board.dataset.state,
      moves = 0,
      movingFrames = 0,
      tips = 0;
    document.querySelector<HTMLButtonElement>('[aria-label="Play"]')!.click();
    while (moves < 7) {
      await new Promise(requestAnimationFrame);
      if (performance.now() - start > 10000) throw Error('playback stalled');
      // A frame can run before React commits the click. Start sampling at
      // the first rendered playback frame, while the pointer is still parked.
      if (!document.querySelector('.player[data-playing=true]')) continue;
      if (state !== board.dataset.state) {
        moves++;
        state = board.dataset.state;
      }
      if (document.querySelector('.tip')) tips++;
      const rect = marker.getBoundingClientRect();
      if (world.getAttribute('transform') !== origin) throw Error('camera moved during playback');
      if (Math.hypot(rect.x - center.x, rect.y - center.y) > 1) movingFrames++;
    }
    document.querySelector<HTMLButtonElement>('[aria-label="Pause"]')!.click();
    return { movingFrames, tips };
  });
  expect(readings.movingFrames).toBeGreaterThan(0);
  expect(readings.tips).toBe(0);
});
