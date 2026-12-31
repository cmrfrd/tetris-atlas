import { expect } from '@playwright/test';
import { button, positionInput, test } from '../fixtures';
import { PARTITIONS } from '../../../src/engine/network';
import { checkIndexedBoard } from '../board';
import { network, openExplorer, openNetwork } from './support';

test('touch-sized layouts keep the game, graph, and camera on screen', async ({ page }) => {
  await openExplorer(page);
  for (const [width, height] of [
    [320, 568],
    [375, 667],
    [390, 844],
    [667, 375],
    [768, 600],
    [1024, 639],
    [1380, 720],
  ] as const) {
    await page.setViewportSize({ width, height });
    await expect(page.locator('#board')).toBeInViewport({ ratio: 0.99 });
    await expect(page.locator('.camera')).toBeInViewport({ ratio: 0.99 });
    for (const name of ['Restart', 'Random'])
      await expect(button(page, name)).toBeInViewport({ ratio: 0.99 });
    const size = await page.evaluate(() => ({
      width: document.body.scrollWidth,
      height: document.body.scrollHeight,
    }));
    expect(size.width).toBeLessThanOrEqual(width);
    expect(size.height).toBeLessThanOrEqual(height);
  }
});

test(
  'short-screen controls and board browser retain space at both breakpoints',
  { tag: '@indexed' },
  async ({ page }) => {
    await openExplorer(page);
    await expect(positionInput(page)).toBeEnabled();
    const map = page.locator('.detail + .overview-map');
    const shelf = page.locator('.shelf canvas');
    // Width, height, expected bottom clearance. Landscape wins in the overlap.
    for (const [width, height, clearance] of [
      [740, 635, 39], [740, 636, 0], [741, 635, 0], [741, 521, 36],
      [741, 522, 0], [535, 521, 36], [535, 522, 39], [534, 521, 39],
    ] as const) {
      await page.setViewportSize({ width, height });
      await expect(shelf).toBeInViewport({ ratio: 0.99 });
      if (clearance) {
        await expect(map).toHaveCSS('display', 'none');
        await expect(shelf).toHaveCSS('height', '26px');
        await expect(page.locator('.detail')).toHaveCSS('padding-bottom', clearance + 'px');
        for (const selector of ['.view-controls', '.depth-selector'])
          await expect(page.locator(selector)).toHaveCSS('top', '4px');
        await expect(page.locator('.collection-heading')).toHaveCSS('padding-bottom', '1px');
      } else {
        await expect(map).toBeVisible();
        await expect(shelf).not.toHaveCSS('height', '26px');
      }
    }
  },
);

test('game ID, remaining bag and cell class stay in sync across both views', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', {
      value: {
        writeText: async (value: string) => {
          document.documentElement.dataset.copied = value;
        },
      },
    });
  });
  await openExplorer(page);
  const copy = button(page, 'Copy game state ID');
  const digits = copy.locator('.id-digits');
  await expect(digits).toHaveText('3Z');
  await digits.click();
  await expect(page.locator('html')).toHaveAttribute('data-copied', '3Z');

  const heading = page.getByRole('group', { name: 'Position details' });
  await expect(heading).toContainText('Remaining bag');
  await expect(heading.locator('.bag-name')).toHaveText('I J L O S T Z');
  await expect(heading.locator('.board-residue')).toHaveText('0 ≡ 0 (mod 10)');
  await button(page, 'Play I').click();
  const id = '297X';
  await expect(digits).toHaveText(id);
  await expect(button(page, 'Copy state ID')).toHaveText(id);
  await expect(heading.locator('.bag-name')).toHaveText('J L O S T Z');
  await expect(heading.locator('.board-residue')).toHaveText('4 ≡ 4 (mod 10)');
  await button(page, 'Network view').click();
  await expect(digits).toHaveText(id);
  await button(page, 'Inspect current board').click();
  await expect(button(page, 'Copy state ID')).toHaveText(id);
  await button(page, 'Back one piece').click();
  await expect(digits).toHaveText('3Z');
  await expect(heading.locator('.bag-name')).toHaveText('I J L O S T Z');
  await expect(heading.locator('.board-residue')).toHaveText('0 ≡ 0 (mod 10)');
});

test(
  'cell class stays anchored through 28 → 8 → 28 in Interactive',
  { tag: '@indexed' },
  async ({ page }) => {
    await openExplorer(page);
    await expect(network(page).locator('[data-positions]')).toHaveCount(PARTITIONS);

    const rank = positionInput(page);
    await button(page, 'Network view').click();
    await network(page).locator('[data-group="126"][data-class="8"] .hit').click();
    await expect(rank).toHaveValue('1');
    const formula = page.locator('.board-residue');
    const anchor = async (count: number) => {
      await expect(formula).toHaveText(`${count} ≡ 8 (mod 10)`);
      // Measure the text itself. A stationary parent can still recenter its contents.
      return formula.evaluate((el) => {
        const text = el.lastChild!;
        const range = document.createRange();
        const offset = text.textContent!.indexOf('≡');
        range.setStart(text, offset);
        range.setEnd(text, offset + 1);
        const sign = range.getBoundingClientRect();
        return [sign.x, sign.y, el.querySelector('.cell-count')!.getBoundingClientRect().right];
      });
    };
    await page.evaluate(() => document.fonts.ready);
    for (const [width, height] of [
      [1340, 820],
      [390, 844],
    ] as const) {
      await page.setViewportSize({ width, height });
      const interactive = [];

      for (const [ordinal, count] of [
        ['7', 28],
        ['21', 8],
        ['7', 28],
      ] as const) {
        await expect(rank).toBeEnabled();
        await rank.fill(ordinal);
        await rank.press('Enter');
        await expect(rank).toHaveValue(ordinal);
        interactive.push(await anchor(count));
      }
      expect(interactive[1]).toEqual(interactive[0]);
      expect(interactive[2]).toEqual(interactive[0]);
    }
  },
);

test('game and position details share the same label and value typography', async ({ page }) => {
  await openExplorer(page);

  for (const [width, height] of [
    [1280, 810],
    [390, 844],
    [320, 568],
    [568, 320],
  ] as const) {
    await page.setViewportSize({ width, height });
    await expect(page.locator('.game-id .control-label')).toHaveText('State ID', {
      useInnerText: true,
    });
    const sizes = await page.evaluate(() => {
      const fonts = (selector: string) => {
        const values = Array.from(document.querySelectorAll(selector), (el) => {
          const css = getComputedStyle(el);
          return [css.fontFamily, css.fontSize].join(' ');
        });
        return [...new Set(values)];
      };
      return {
        labels: fonts('.control-label'),
        values: fonts(
          '.id-digits,.board-residue,.bag-name,.view-switch,.play,.speed output,.new-game button,.draw',
        ),
      };
    });
    expect(sizes.labels).toHaveLength(1);
    expect(sizes.values).toHaveLength(1);
  }
});

test(
  'the full State ID label and a long game ID fit one row without shifting the heading',
  { tag: '@indexed' },
  async ({ page }) => {
    await openNetwork(page);
    await expect(network(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
    await network(page).locator('[data-group="2"][data-class="6"] .hit').click();
    const rank = positionInput(page);
    await expect(rank).toHaveValue('1');
    await rank.fill('2956438');
    await rank.press('Enter');
    await expect(button(page, 'Copy state ID')).toHaveText('3QKVYFGZDM03');
    // One of the longest compact IDs in the complete index.
    const id = '2A7KS7KS7GS7KS7GXYSXYSW1';
    await button(page, 'Find by State ID').click();
    const input = page.getByRole('textbox', { name: 'State ID' });
    await input.fill(id);
    await input.press('Enter');
    await expect(rank).toHaveValue('653540');
    await expect(page.locator('.game-id .id-digits')).toHaveText(id);
    await expect(button(page, 'Copy state ID')).toHaveText(id);
    await checkIndexedBoard(page);
    for (const [width, height] of [
      [1200, 690],
      [768, 1024],
      [741, 530],
      [740, 546],
      [820, 420],
      [535, 350],
      [568, 320],
      [461, 1090],
      [390, 844],
      [320, 568],
    ] as const) {
      await page.setViewportSize({ width, height });
      await expect
        .poll(() =>
          page.evaluate(() => {
            const heading = document.querySelector('.board-heading')!.getBoundingClientRect();
            const diagram = document.querySelector('.focus')!.getBoundingClientRect();
            const game = document.querySelector('.game-id')!;
            const caption = game.querySelector<HTMLElement>('.control-label')!;
            const label = caption.getBoundingClientRect();
            const number = game.querySelector('.id-digits')!;
            const digits = number.getBoundingClientRect();
            const help = game.querySelector('.help')!.getBoundingClientRect();
            const icon = game.querySelector('.copy-id svg')!.getBoundingClientRect();
            const oneRow =
              caption.innerText === 'State ID' &&
              caption.scrollHeight <= caption.clientHeight &&
              label.left >= game.getBoundingClientRect().left - 0.5 &&
              label.right < digits.left &&
              digits.right < help.left &&
              help.right < icon.left &&
              icon.right <= game.getBoundingClientRect().right + 0.5 &&
              digits.height <= parseFloat(getComputedStyle(number).lineHeight) + 1 &&
              Math.abs(label.top + label.height / 2 - digits.top - digits.height / 2) < 1 &&
              Math.abs(icon.top + icon.height / 2 - digits.top - digits.height / 2) < 1;
            const ids = Array.from(document.querySelectorAll('.copy-id'));
            const centered = ids.every((button) => {
              const box = button.getBoundingClientRect();
              const text = button.querySelector('.id-digits')!;
              const digits = text.getBoundingClientRect();
              const lineHeight = parseFloat(getComputedStyle(text).lineHeight);
              return (
                Math.abs(box.left + box.width / 2 - digits.left - digits.width / 2) < 0.5 &&
                digits.height <= lineHeight * (button.closest('.game-id') ? 1 : 2) + 1 &&
                text.scrollWidth <= text.clientWidth + 1 &&
                digits.height <= box.height + 1
              );
            });
            return (
              oneRow &&
              centered &&
              heading.bottom <= diagram.top + 1 &&
              document.body.scrollHeight <= innerHeight &&
              ids.every((el) => el.scrollWidth <= el.clientWidth + 1)
            );
          }),
        )
        .toBe(true);
    }
  },
);

test('short and narrow screens keep the camera, current board and arrow tips visible', async ({
  page,
}) => {
  await openExplorer(page);

  for (const [width, height] of [
    [568, 320],
    [320, 568],
    [390, 844],
    [960, 656],
    [768, 600],
    [1280, 720],
  ] as const) {
    await page.setViewportSize({ width, height });
    const tools = (await page.locator('.view-controls').boundingBox())!;
    const depth = (await page.locator('.depth-selector').boundingBox())!;
    const bag = (await page.locator('.bag .control-label').boundingBox())!;
    expect(tools.x + tools.width).toBeLessThan(depth.x);
    expect(tools.y + tools.height <= bag.y || tools.x + tools.width < bag.x).toBe(true);
    await expect
      .poll(() =>
        page.evaluate(() => {
          const plot = document.querySelector('.neighborhood')!.getBoundingClientRect();
          const root = document.querySelector('.center-board .cutout')?.getBoundingClientRect();
          if (!root) return false;
          const camera = document.querySelector('.camera')!.getBoundingClientRect();
          return (
            root.left >= plot.left - 1 &&
            root.right <= plot.right + 1 &&
            camera.bottom <= innerHeight &&
            document.body.scrollWidth <= innerWidth &&
            document.body.scrollHeight <= innerHeight
          );
        }),
      )
      .toBe(true);

    await expect(page.locator('.choice')).toHaveCount(7);
    await expect(page.locator('.camera')).toBeInViewport({ ratio: 0.99 });
    await expect(page.locator('.game-id')).toBeInViewport({ ratio: 0.99 });
    const arrows = page.locator('.choice .arrow');
    await expect(arrows).toHaveCount(7);
    await expect
      .poll(() =>
        arrows.evaluateAll((paths) =>
          paths.every((path) => {
            const shape = path as SVGPathElement;
            // A spoke points right in its own coordinates, then rotates toward its board.
            const box = shape.getBBox();
            const tip = new DOMPoint(box.x + box.width, 0).matrixTransform(shape.getScreenCTM()!);
            const target = path
              .closest('.choice')!
              .querySelector('.cutout')!
              .getBoundingClientRect();
            return (
              tip.x < target.left - 0.5 ||
              tip.x > target.right + 0.5 ||
              tip.y < target.top - 0.5 ||
              tip.y > target.bottom + 0.5
            );
          }),
        ),
      )
      .toBe(true);
  }
});
