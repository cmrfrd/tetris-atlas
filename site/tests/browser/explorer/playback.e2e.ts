import { expect } from '@playwright/test';
import { button, test } from '../fixtures';
import { stateId } from '../../../src/engine/state-id';
import { BAG_ORDER } from '../../../src/engine/pieces';
import { RETURN_TO_EMPTY } from '../../fixture';
import { checkIndexedBoard, OPENING_ID } from '../board';
import {
  neighborhood,
  firstBag,
  hoverTarget,
  marker,
  network,
  nextSamples,
  openExplorer,
  openNetwork,
  start,
} from './support';

test('a failed draw disables both diagrams and shortcuts until reload', async ({ page }) => {
  const failure = await page.addInitScript(() => {
    window.Worker = class extends Worker {
      postMessage(message: { type: string }) {
        if (message.type !== 'draw') return super.postMessage(message);
        const data = { type: 'failed', reason: 'play' };
        queueMicrotask(() => this.dispatchEvent(new MessageEvent('message', { data })));
      }
    };
  });
  await openExplorer(page);
  await button(page, 'Step forward').click();
  await expect(page.getByRole('alert')).toContainText('Could not verify this move');
  await expect(button(page, 'Step forward')).toBeDisabled();
  await expect(page.locator('.draw:enabled')).toHaveCount(0);
  await expect(page.locator('.choice[aria-disabled=true]')).toHaveCount(7);
  await expect(page.locator('.choice[tabindex="0"]')).toHaveCount(0);
  await button(page, 'Network view').click();
  await expect(page.locator('.outgoing [aria-disabled=true]')).toHaveCount(7);
  await expect(page.locator('.outgoing [tabindex="0"]')).toHaveCount(0);
  await page.keyboard.press('I');
  await expect(marker(page)).toHaveAttribute('data-state', start);
  await failure.dispose();
  await button(page, 'Reload').click();
  await expect(button(page, 'Step forward')).toBeEnabled();
  await expect(neighborhood(page)).toHaveAttribute('data-state', OPENING_ID);
  await button(page, 'Restart').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await expect(page.locator('.choice[data-direct][aria-disabled=false]')).toHaveCount(7);
  await button(page, 'Play I').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', '297X');
});

test('two draw commands in one event commit only the first piece', async ({ page }) => {
  await openExplorer(page);
  await page.evaluate(() => {
    for (const key of ['I', 'O']) {
      document.body.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true }));
    }
  });
  await expect(neighborhood(page)).toHaveAttribute('data-state', '297X');
  await expect(page.locator('.draw:enabled')).toHaveCount(6);
  await button(page, 'Back one piece').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await expect(button(page, 'Back one piece')).toBeDisabled();
});

test('switching views during a draw preserves the selected piece and undo path', async ({
  page,
}) => {
  await openExplorer(page);
  await button(page, 'Play I').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', '297X');
  await button(page, 'Network view').click();
  await expect(page.locator('.outgoing .ink')).toHaveCount(6);
  await hoverTarget(button(page, 'Play L'));
  await button(page, 'Interactive').click();
  await expect(page.locator('.choice')).toHaveCount(6);
  await expect(button(page, 'Play L')).toHaveAttribute('aria-pressed', 'true');
  await button(page, 'Back one piece').click();
  await expect(page.locator('.choice')).toHaveCount(7);
  await expect(button(page, 'Play I')).toHaveAttribute('aria-pressed', 'true');
  await button(page, 'Network view').click();
  await expect(marker(page)).toHaveAttribute('data-state', start);
  await expect(page.locator('.outgoing .selected')).toHaveAttribute('data-piece', 'I');
});

test('Step forward and → draw from the remaining bag independently of the preview', async ({
  page,
}) => {
  await openExplorer(page);
  const step = button(page, 'Step forward');
  await step.hover();
  await expect(page.getByRole('tooltip')).toContainText('random piece');
  const bag = [...BAG_ORDER];
  for (const [i, { piece, columns, remaining }] of firstBag.entries()) {
    const other = bag.find((p) => p !== piece);
    if (other) await hoverTarget(button(page, 'Play ' + other));
    await nextSamples(page, bag.indexOf(piece));
    if (i % 2) await page.keyboard.press('ArrowRight');
    else await step.click();
    await expect(neighborhood(page)).toHaveAttribute(
      'data-state',
      stateId({ board: Uint32Array.from(columns), remaining }),
    );
    await expect(button(page, 'Play')).toBeEnabled();
    await expect(page.locator('.draw[data-last=true]')).toHaveText(piece);
    await expect(page.locator('.draw[aria-pressed=true]')).toHaveCount(0);
    bag.splice(bag.indexOf(piece), 1);
  }
  await expect(page.locator('.draw:enabled')).toHaveCount(7);
  await nextSamples(page, BAG_ORDER.indexOf('Z'), BAG_ORDER.indexOf('L'));
  await step.click();
  await expect(page.locator('.bag-name')).toHaveText('I J L O S T');
  await button(page, 'Back one piece').click();
  await expect(button(page, 'Play Z')).toHaveAttribute('aria-pressed', 'true');
  await page.keyboard.press('ArrowRight');
  await expect(page.locator('.bag-name')).toHaveText('I J O S T Z');
});

test('Step forward highlights only the sampled piece during the fall and after landing', async ({
  page,
}) => {
  await openExplorer(page);
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await button(page, 'Slow down').click();
  await button(page, 'Slow down').click();
  await hoverTarget(button(page, 'Play T'));
  await expect(button(page, 'Play T')).toHaveAttribute('aria-pressed', 'true');
  await nextSamples(page, BAG_ORDER.indexOf('Z'));
  const bag = page.locator('.draws');
  // Record every change, including a stray selection too brief for polling.
  await bag.evaluate((el) => {
    const observer = new MutationObserver(() => {
      const selected = el.querySelector('.draw[aria-pressed=true]');
      const last = el.querySelector('.draw[data-last=true]');
      const highlight = selected ? selected.textContent : 'landed ' + last?.textContent;
      el.dataset.trace = (el.dataset.trace ?? '') + highlight + ',';
      if (last) observer.disconnect();
    });
    observer.observe(el, { subtree: true, attributeFilter: ['aria-pressed', 'data-last'] });
  });
  await button(page, 'Step forward').click();
  await expect(neighborhood(page).locator('[aria-current=step]')).toHaveAttribute('data-path', 'Z');
  await expect(page.locator('#board')).toHaveAttribute('data-state', '52ZQ');
  await expect(neighborhood(page).locator('[aria-current=step]')).toHaveCount(0);
  await expect(bag).toHaveAttribute('data-trace', 'Z,landed Z,');
  await expect(button(page, 'Play Z')).toBeDisabled();
  await expect(button(page, 'Play Z')).toHaveAccessibleDescription('Last piece drawn');
  await expect(page.locator('#board')).not.toHaveAttribute('aria-label', /at column/);
  await expect(page.locator('.draw[aria-pressed=true]')).toHaveCount(0);
  await button(page, 'Network view').click();
  await expect(page.locator('.outgoing .selected')).toHaveCount(0);
  const group = await marker(page).getAttribute('data-current');
  const dot = network(page).locator(`[data-node="${group}"]`);
  await expect(marker(page)).toHaveAttribute('transform', (await dot.getAttribute('transform'))!);
  await hoverTarget(button(page, 'Play J'));
  await expect(page.locator('.draw[data-last=true]')).toHaveCount(0);
  await expect(page.locator('.outgoing .selected')).toHaveAttribute('data-piece', 'J');
  await expect(page.locator('#board')).toHaveAttribute('aria-label', /J at column/);
});

test('animated playback pauses, steps and restarts without leaving a trail', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await openExplorer(page);
  const home = await marker(page).getAttribute('data-state');
  for (let n = 0; n < 3; n++) await button(page, 'Speed up').click();
  await button(page, 'Play').click();
  await expect(marker(page)).not.toHaveAttribute('data-state', home!);
  await button(page, 'Pause').click();
  await expect(button(page, 'Step forward')).toBeEnabled();
  const paused = await marker(page).getAttribute('data-state');
  await page.waitForTimeout(560);
  await expect(marker(page)).toHaveAttribute('data-state', paused!);
  await button(page, 'Restart').click();
  await expect(marker(page)).toHaveAttribute('data-state', home!);
});

test('pausing a falling piece freezes the marker and board at the same instant', async ({
  page,
}) => {
  await openNetwork(page);
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  const begin = await marker(page).getAttribute('transform');
  const home = await marker(page).getAttribute('data-state');
  await button(page, 'Slow down').click();
  await button(page, 'Slow down').click();
  await button(page, 'Play').click();
  await expect(marker(page)).not.toHaveAttribute('transform', begin!, { timeout: 15000 });
  await button(page, 'Pause').click();
  const frozen = await marker(page).getAttribute('transform');
  const shot = () => page.locator('#board').evaluate((el) => (el as HTMLCanvasElement).toDataURL());
  const board = await shot();
  expect(frozen).not.toBe(begin);
  await page.waitForTimeout(180);
  await expect(marker(page)).toHaveAttribute('transform', frozen!);
  expect(await shot()).toBe(board);
  await button(page, 'Step forward').click();
  await expect(marker(page)).not.toHaveAttribute('data-state', home!);
  await expect(button(page, 'Play')).toBeEnabled();
  await button(page, 'Back one piece').click();
  await expect(marker(page)).toHaveAttribute('data-state', home!);
});

test('a five-bag round trip restores all seven arrows at the empty board with no trail', async ({
  page,
}) => {
  await openNetwork(page);

  const arrows = page.locator('.outgoing .ink');
  const snapshot = async () => {
    // Use the same highlight before and after the loop so path widths agree.

    await hoverTarget(button(page, 'Play T'));
    await expect(page.locator('.outgoing .selected')).toHaveAttribute('data-piece', 'T');
    return arrows.evaluateAll((paths) =>
      paths.map((p) => [
        p.parentElement!.getAttribute('data-to'),
        p.parentElement!.querySelector('.hit')!.getAttribute('d'),
        p.getAttribute('d'),
        p.getAttribute('fill'),
      ]),
    );
  };
  const original = await snapshot();
  expect(original).toHaveLength(7);
  for (const [depth, piece] of RETURN_TO_EMPTY.entries()) {
    const edge = page.locator(`.outgoing [data-piece="${piece}"]`);
    const to = await edge.getAttribute('data-to');
    await edge.locator('circle').click();
    await expect(marker(page)).toHaveAttribute('data-current', to!);
    expect(await arrows.count()).toBe(7 - ((depth + 1) % 7));
  }
  await expect(marker(page)).toHaveAttribute('data-state', start);
  expect(await snapshot()).toEqual(original);
  await expect(page.locator('.outgoing, .marker, .trail, .tail')).toHaveCount(2);
  await button(page, 'Back one piece').click();
  await expect(marker(page)).toHaveAttribute(
    'data-state',
    stateId({ board: Uint32Array.of(3, 3, 0, 0, 3, 3, 3, 3, 3, 3), remaining: 1 }),
  );
  await expect(arrows).toHaveCount(1);
});

test('Interactive keeps the exact board and outgoing draws through a refill', async ({ page }) => {
  await openExplorer(page);
  for (const [i, row] of firstBag.entries()) {
    await expect(page.locator('.choice')).toHaveCount(7 - i);
    const choice = page.locator(`.choice[data-piece="${row.piece}"]`);
    await expect(choice).toHaveAccessibleName(
      `Play ${row.piece}, column ${row.column}, ${row.degrees} degrees`,
    );
    await choice.locator('rect[fill="transparent"]').click();
    const id = stateId({ board: Uint32Array.from(row.columns), remaining: row.remaining });
    await expect(neighborhood(page)).toHaveAttribute('data-state', id);
    expect(await checkIndexedBoard(page)).toBe(id);
  }
  await expect(page.locator('.choice')).toHaveCount(7);
  await expect(page.locator('.bag-name')).toHaveText('I J L O S T Z');
});

test('fast playback keeps board headings fixed and controls steady', async ({ page }) => {
  await openExplorer(page);
  await expect(neighborhood(page)).toBeVisible();

  await page.emulateMedia({ reducedMotion: 'no-preference' });
  for (let n = 0; n < 3; n++) await button(page, 'Speed up').click();
  const result = await page.evaluate(async () => {
    await document.fonts.ready;
    const nodes = Array.from(
      document.querySelectorAll(
        '.well,.state-number .control-label,.copy-id,.copy-id svg,.bag,.classification',
      ),
    );
    const initial = nodes.map((el) => el.getBoundingClientRect());
    const plot = document.querySelector('.field')!.getBoundingClientRect();
    const next = document.querySelector('[aria-label="Step forward"]')!;
    const board = document.querySelector<HTMLCanvasElement>('#board')!;
    let moves = 0,
      drift = 0,
      state = board.dataset.state;
    const start = performance.now();
    document.querySelector<HTMLButtonElement>('[aria-label="Play"]')!.click();
    while (moves < 9) {
      await new Promise(requestAnimationFrame);
      if (performance.now() - start > 10000) throw Error('playback stalled');
      if (board.dataset.state !== state) {
        moves++;
        state = board.dataset.state;
      }
      const current = document.querySelector<SVGSVGElement>('.neighborhood');
      if (!current || current.dataset.state !== state)
        throw Error('interactive diagram lost its current board');
      const visible = current.querySelector('.center-board .cutout')!.getBoundingClientRect();
      if (
        visible.left < plot.left ||
        visible.right > plot.right ||
        visible.top < plot.top ||
        visible.bottom > plot.bottom
      )
        throw Error('the camera lost the current board');
      if (getComputedStyle(next).opacity !== '1') throw Error('step button flashed');
      for (const [i, el] of nodes.entries()) {
        if (!el.isConnected) throw Error('control was remounted');
        const r = el.getBoundingClientRect();
        drift = Math.max(drift, Math.abs(r.x - initial[i]!.x), Math.abs(r.y - initial[i]!.y));
      }
    }
    document.querySelector<HTMLButtonElement>('[aria-label="Pause"]')!.click();
    return drift;
  });
  expect(result).toBeLessThan(0.5);
});
