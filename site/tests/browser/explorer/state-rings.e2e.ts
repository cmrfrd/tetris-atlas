import { expect, type Page } from '@playwright/test';
import { button, positionInput, test } from '../fixtures';
import { checkIndexedBoard, openJoinedBoard, JOIN_ID, THREE_DRAWS } from '../board';
import { TIP_LENGTH } from '../../../src/ui/state-rings';
import { neighborhood, openExplorer, openMerged, start, trackGraphReads } from './support';

const merge = (page: Page) => button(page, 'Merge paths');
const choice = (page: Page, id: string) =>
  neighborhood(page).locator(`.choice[data-target="${id}"]`);
const picker = (page: Page) => page.getByRole('dialog', { name: 'Choose a path' });

// Count the rendered destinations and the draw orders they represent.
async function expectRing(page: Page, depth: number, paths: number, states: number) {
  await expect
    .poll(() =>
      neighborhood(page)
        .locator('.choice[data-paths]')
        .evaluateAll((nodes, depth) => {
          const ring = nodes.filter((node) => node.getAttribute('data-path')!.length === depth);
          return [
            ring.reduce((n, node) => n + Number(node.getAttribute('data-paths')), 0),
            ring.length,
          ];
        }, depth),
    )
    .toEqual([paths, states]);
}

test('deeper previews merge by default without a path summary and remember an opt-out', async ({
  page,
}) => {
  await openExplorer(page);
  await expect(merge(page)).toHaveCount(0);
  await button(page, 'Show 2 draws').click();
  await expect(merge(page)).toHaveAttribute('aria-pressed', 'true');
  await expect(neighborhood(page).locator('.draw-link')).toHaveCount(42);
  await button(page, 'Show 3 draws').click();
  await expect(choice(page, 'KPKFR')).toHaveCount(1);
  await expect(neighborhood(page).locator('.choice[data-shared]')).toHaveCount(15);
  await expect(page.locator('.detail')).not.toContainText(/\d+ paths\s*\d+ states/);

  await merge(page).click();
  await expect(choice(page, 'KPKFR')).toHaveCount(2);
  await button(page, 'Show 1 draw').click();
  await expect(merge(page)).toHaveCount(0);
  await button(page, 'Network view').click();
  await page.locator('.interactive-preview').click();
  await button(page, 'Show 3 draws').click();
  await expect(merge(page)).toHaveAttribute('aria-pressed', 'false');
  await expect(choice(page, 'KPKFR')).toHaveCount(2);
  await expect(neighborhood(page).locator('.draw-link')).toHaveCount(0);
});

test('folding keeps the camera, first ring, complete state IDs and exact move count', async ({
  page,
}) => {
  await openExplorer(page);
  await expect(merge(page)).toHaveCount(0);
  await button(page, 'Show 3 draws').click();
  await merge(page).click();
  await expect(choice(page, 'KPKFR')).toHaveCount(2);
  await button(page, 'Zoom in').click();
  const group = neighborhood(page).locator(':scope > g');
  const transform = await group.getAttribute('transform');
  const direct = neighborhood(page).locator('.choice[data-direct] .landing');
  const first = await direct.evaluateAll((nodes) =>
    nodes.map((el) => el.getAttribute('transform')),
  );
  const reads = trackGraphReads(page);
  await merge(page).click();
  await expect(merge(page)).toHaveAttribute('aria-pressed', 'true');
  await expectRing(page, 3, 210, 195);
  await expect(choice(page, 'KPKFR')).toHaveCount(1);
  await expect(page.locator('.draw-link')).toHaveCount(42 + 210);
  const rendered = await page
    .locator('.choice')
    .evaluateAll((choices) => choices.map((el) => el.getAttribute('data-target')));
  expect(new Set(rendered).size).toBe(THREE_DRAWS.emptyBoardStates);
  expect(rendered.length).toBe(new Set(rendered).size);
  await expect(page.locator('.choice[data-shared]')).toHaveCount(15);
  expect(
    await direct.evaluateAll((nodes) => nodes.map((el) => el.getAttribute('transform'))),
  ).toEqual(first);
  await expect(group).toHaveAttribute('transform', transform!);
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await merge(page).click();
  await expect(choice(page, 'KPKFR')).toHaveCount(2);
  await expect(page.locator('.choice')).toHaveCount(THREE_DRAWS.fullBagPaths);
  await expect(neighborhood(page).locator('.draw-links')).toHaveCount(0);
  await expect(group).toHaveAttribute('transform', transform!);
  expect(reads).toEqual([]);
});

async function expectClearArrows(page: Page) {
  // A vertical SVG shaft has a zero-width box. Check the painted stroke and
  // its length instead of treating a flat bounding box as a hidden arrow.
  await expect(neighborhood(page).locator('.draw-link').first()).toBeAttached();
  const problems = await neighborhood(page).evaluate((svg, tipLength) => {
    const errors: string[] = [];
    const boxes = new Map(
      Array.from(svg.querySelectorAll('.choice[data-paths]'), (node) => [
        node.getAttribute('data-target')!,
        node.querySelector('.cutout,.state-dot')!.getBoundingClientRect(),
      ]),
    );
    const badges = Array.from(svg.querySelectorAll('.draw-links g[data-move] circle'), (circle) =>
      circle.getBoundingClientRect(),
    );
    const arrows = svg.querySelectorAll<SVGPathElement>('.draw-link');
    if (!arrows.length) throw Error('No later draws');
    for (const line of arrows) {
      const { piece, to } = line.dataset;
      const marker = svg.querySelector(`marker#draw-${piece} path`);
      if (
        !marker ||
        line.getAttribute('marker-end') !== `url(#draw-${piece})` ||
        marker.getAttribute('fill') !== line.getAttribute('stroke')
      ) {
        errors.push('missing ' + piece);
        continue;
      }
      const box = boxes.get(to!)!;
      const length = line.getTotalLength();
      const style = getComputedStyle(line);
      if (
        length <= 0 ||
        parseFloat(style.strokeWidth) <= 0 ||
        style.stroke === 'none' ||
        !line.checkVisibility({ opacityProperty: true, visibilityProperty: true })
      ) {
        errors.push('missing shaft ' + to);
        continue;
      }
      const end = line.getPointAtLength(length);
      const prev = line.getPointAtLength(Math.max(0, length - 0.2));
      const axis = Math.atan2(end.y - prev.y, end.x - prev.x);
      const width = Number(line.getAttribute('stroke-width'));
      const point = (distance: number) =>
        new DOMPoint(
          end.x + Math.cos(axis) * distance,
          end.y + Math.sin(axis) * distance,
        ).matrixTransform(line.getScreenCTM()!);
      const tip = point(tipLength * width);
      const source = point(0);
      // The closest point on the arrowhead's axis must clear every label.
      const dx = tip.x - source.x;
      const dy = tip.y - source.y;
      for (const badge of badges) {
        const x = badge.x + badge.width / 2 - source.x;
        const y = badge.y + badge.height / 2 - source.y;
        const t = Math.max(0, Math.min(1, (x * dx + y * dy) / (dx * dx + dy * dy)));
        if (Math.hypot(x - dx * t, y - dy * t) < badge.width / 2)
          errors.push('covered by badge ' + to);
      }
      if (tip.x >= box.x && tip.x <= box.right && tip.y >= box.y && tip.y <= box.bottom)
        errors.push('hidden ' + to);
      const gap = (point: DOMPoint) =>
        Math.hypot(point.x - box.x - box.width / 2, point.y - box.y - box.height / 2);
      if (gap(tip) >= gap(source)) errors.push('reversed ' + to);
    }
    return errors;
  }, TIP_LENGTH);
  expect(problems).toEqual([]);
}

async function findState(page: Page, id: string) {
  await expect(positionInput(page)).toBeEnabled();
  await button(page, 'Find by State ID').click();
  await page.getByRole('textbox', { name: 'State ID' }).fill(id);
  await button(page, 'Find').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', id);
}

for (const [id, width, height] of [
  ['CFH', 568, 320], // A compressed L arrow used to shrink to a zero-length shaft.
  ['1DE', 820, 1180], // An adjacent label used to cover the incoming I arrow.
] as const) {
  test(
    `merged arrows clear their targets and labels for ${id} at ${width}×${height}`,
    { tag: '@indexed' },
    async ({ page }) => {
      await page.setViewportSize({ width, height });
      await openMerged(page);
      await findState(page, id);
      await expectClearArrows(page);
    },
  );
}

test('merged arrows point to the right board and stop outside its opaque surface', async ({
  page,
}) => {
  await openMerged(page);
  for (const id of [start, JOIN_ID]) {
    if (id !== start) await choice(page, id).click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', id);
    if (id === start) await expectRing(page, 3, 210, 195);
    else await expectRing(page, 3, 24, 4);
    await expectClearArrows(page);
  }
  await page.locator('.choice[data-paths="6"]').first().focus();
  const board = page.locator('.choice[data-muted] .cutout').first();
  await expect(board).toBeVisible();
  const opaque = () =>
    board.evaluate((el) => {
      let opacity = Number(getComputedStyle(el).fillOpacity);
      for (let p: Element | null = el; p; p = p.parentElement)
        opacity *= Number(getComputedStyle(p).opacity);
      return opacity;
    });
  expect(await opaque()).toBe(1);
  await page.mouse.move(0, 0);
  await page.clock.install();
  await page.clock.pauseAt(new Date(Date.now() + 1000));
  await button(page, 'Play').click();
  const playing = page.locator('.neighborhood[data-playing] .choice:not([aria-current])').first();
  await expect(playing).toHaveCSS('opacity', '1');
  await expect(playing.locator('.cutout')).toHaveCSS('opacity', '1');
  await expect(playing.locator('.board-ink')).toHaveCSS('opacity', '0.54');
});

test('hover shows both orders and a settled board, choosing either preserves the exact live history', async ({
  page,
}) => {
  await openMerged(page);
  const state = choice(page, 'KPKFR');
  const inset = page.locator('.overview-map .preview-route');
  const back = button(page, 'Back one piece');
  for (const [order, prior] of [
    ['ISO', 'KPH7S'],
    ['IOS', '2BFW'],
  ] as const) {
    await state.locator('.landing').hover();
    await expect(page.locator('.shared-preview')).toContainText('2 paths · 1 state');
    await expect(page.locator('.shared-preview .draw-order')).toHaveText(['IOS', 'ISO']);
    await expect(page.locator('.shared-preview [data-placed]')).toHaveCount(0);
    await expect(page.locator('.shared-preview .state-facts > span')).toHaveText([
      'State ID KPKFR',
      'Remaining bag J L T Z',
      'Cell class 12 ≡ 2 (mod 10)',
    ]);
    await expect(inset).toHaveCount(2);
    await expect(page.locator('.draw-link[data-lit=true]')).toHaveCount(4);
    await expect(back).toBeDisabled();
    await state.click();
    await expect(picker(page)).toContainText('KPKFR');
    await expect(neighborhood(page)).toHaveAttribute('data-state', start);
    const row = picker(page).locator(`button[data-route="${order}"]`);
    await row.hover();
    await expect(inset).toHaveAttribute('data-route', order);
    await expect(page.locator('.draw-link[data-lit=true]')).toHaveCount(2);
    expect(
      await row
        .locator('[data-placed]')
        .evaluateAll((els) => els.map((e) => e.getAttribute('data-placed'))),
    ).toEqual([...order]);
    await row.click();
    await expect(picker(page)).toHaveCount(0);
    await expect(neighborhood(page)).toHaveAttribute('data-state', 'KPKFR');
    expect(await checkIndexedBoard(page)).toBe('KPKFR');
    for (const id of [prior, '297X', start]) {
      await back.click();
      await expect(neighborhood(page)).toHaveAttribute('data-state', id);
    }
  }
});

test('keyboard exploration retains the incoming prefix, isolates shortcuts and restores focus on Escape', async ({
  page,
}) => {
  await openMerged(page);
  const stops = neighborhood(page).locator('.choice[tabindex="0"]');
  const endpoint = choice(page, 'KPKFR');
  await expect(stops).toHaveCount(1);
  const is = choice(page, 'KPH7S');
  await is.focus();
  for (const key of ['ArrowDown', 'ArrowRight', 'ArrowRight']) await page.keyboard.press(key);
  await expect(endpoint).toBeFocused();
  await expect(stops).toHaveAttribute('data-target', 'KPKFR');
  await page.keyboard.press('ArrowUp');
  await expect(is).toBeFocused();
  await endpoint.focus();
  await page.keyboard.press('Enter');
  await expect(picker(page)).toBeVisible();
  await page.keyboard.press('J');
  await page.keyboard.press('ArrowRight');
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await page.keyboard.press('Escape');
  await expect(picker(page)).toHaveCount(0);
  await expect(endpoint).toBeFocused();
  await expect(stops).toHaveCount(1);
  await page.keyboard.press('Space');
  const route = picker(page).locator('[data-route=ISO]');
  await expect(picker(page).locator('[data-route=IOS]')).toBeFocused();
  await page.keyboard.press('ArrowDown');
  await expect(route).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(neighborhood(page)).toHaveAttribute('data-state', 'KPKFR');
  await button(page, 'Back one piece').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', 'KPH7S');
});

test('second-ring joins keep one set of outgoing edges through the refill, including clear previews', async ({
  page,
}) => {
  await openJoinedBoard(page);
  await expectRing(page, 3, 24, 4);
  await expect(page.locator('.choice[data-paths="6"]')).toHaveCount(4);
  await choice(page, 'D74MKPKCR').click();
  await picker(page).locator('[data-route=OL]').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', 'D74MKPKCR');
  await expectRing(page, 3, 14, 7);
  await expect(page.locator('.draw-link[data-to="10A88TBZ"]')).toHaveCount(2);
  await expect(page.locator('.draw-link[data-from="10A88TBZ"]')).toHaveCount(7);
  await expect(page.locator('.choice[data-paths="2"]')).toHaveCount(8);
  await choice(page, '10A88TBZ').locator('.landing').hover();
  await expect(page.locator('.shared-preview .state-facts > span')).toHaveText([
    'State ID 10A88TBZ',
    'Remaining bag I J L O S T Z',
    'Cell class 18 ≡ 8 (mod 10)',
  ]);
  await choice(page, '10ADRT9Z').click();
  await expect(picker(page).locator('.state-facts > span')).toHaveText([
    'State ID 10ADRT9Z',
    'Remaining bag I L O S T Z',
    'Cell class 22 ≡ 2 (mod 10)',
  ]);
  const rows = picker(page).locator('.path-options button');
  await expect(rows).toHaveCount(2);
  await expect(rows.locator('[data-clear-row]')).toHaveCount(2);
  await picker(page).locator('[data-route=ZTJ]').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', '10ADRT9Z');
  await button(page, 'Back one piece').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', '10A88TBZ');
  await expect(page.locator('.draw:enabled')).toHaveCount(7);
});

test('changing depth, playing or switching views does not reset the merge preference', async ({
  page,
}) => {
  await openMerged(page);
  await button(page, 'Show 2 draws').click();
  await expectRing(page, 2, 42, 42);
  await button(page, 'What is draw depth?').hover();
  await expect(page.locator('.info')).toContainText('same board and remaining bag');
  await page.keyboard.press('Escape');
  await button(page, 'Show 1 draw').click();
  await expect(neighborhood(page).locator('.draw-links')).toHaveCount(0);
  await expect(page.locator('.choice')).toHaveCount(7);
  await button(page, 'Show 3 draws').click();
  await expect(merge(page)).toHaveAttribute('aria-pressed', 'true');
  await button(page, 'Network view').click();
  await page.locator('.interactive-preview').click();
  await expectRing(page, 3, 210, 195);
  await expect(button(page, 'Play')).toBeEnabled();
  await button(page, 'Play').click();
  await expect(neighborhood(page)).not.toHaveAttribute('data-state', start);
  await expect(merge(page)).toHaveAttribute('aria-pressed', 'true');
  await expect(neighborhood(page).locator('.draw-link').first()).toBeAttached();
  await merge(page).click();
  await expect(button(page, 'Pause')).toBeVisible();
  await expect(neighborhood(page).locator('.draw-links')).toHaveCount(0);
});

test(
  'an indexed path is one reversible inspection and leaves the paused game alone',
  { tag: '@indexed' },
  async ({ page }) => {
    await openMerged(page);
    await findState(page, JOIN_ID);
    await choice(page, '6KNXPKPKC8').click();
    await expect(picker(page).getByRole('button', { name: /^Inspect / })).toHaveCount(6);
    await picker(page).locator('[data-route=TOL]').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', '6KNXPKPKC8');
    expect(await checkIndexedBoard(page)).toBe('6KNXPKPKC8');
    await button(page, 'Previous inspected position').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', JOIN_ID);
    await page.keyboard.press('Escape');
    await button(page, 'Interactive').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', start);
    await expect(button(page, 'Back one piece')).toBeDisabled();
  },
);

test('an incoming curve previews its own landing and opens with that draw order selected', async ({
  page,
}) => {
  await openMerged(page);
  const line = page.locator('.draw-link[data-to=KPKFR][data-piece=O]');
  // Several curves cross here. Choose a painted pixel where this stroke is on top.
  const point = await line.evaluate((el: SVGPathElement) => {
    const length = el.getTotalLength();
    const screen = el.getScreenCTM()!;
    // Firefox and WebKit deliver integer pointer coordinates.
    for (let percent = 25; percent <= 80; percent += 5) {
      const point = el.getPointAtLength((length * percent) / 100).matrixTransform(screen);
      const x = Math.round(point.x);
      const y = Math.round(point.y);
      if (document.elementFromPoint(x, y) === el) return { x, y };
    }
    throw new Error('The incoming O curve is covered');
  });
  await page.mouse.move(point.x, point.y);
  await expect(page.locator('.path-preview')).toContainText('I → S → O');
  await expect(page.locator('.path-preview [data-placed]')).toHaveAttribute('data-placed', 'O');
  await expect(page.locator('.path-preview .state-facts > span')).toHaveText([
    'State ID KPKFR',
    'Remaining bag J L T Z',
    'Cell class 12 ≡ 2 (mod 10)',
  ]);
  await expect(page.locator('.preview-route')).toHaveAttribute('data-route', 'ISO');
  await page.mouse.click(point.x, point.y);
  await expect(picker(page).locator('[data-route=ISO]')).toBeFocused();
  await expect(picker(page).locator('[data-route]')).toHaveCount(2);
  await button(page, 'Close paths').click();
  await expect(picker(page)).toHaveCount(0);
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await expect(button(page, 'Back one piece')).toBeDisabled();
});

test('the whole condensed graph stays clickable at phone, landscape, tablet and desktop sizes', async ({
  page,
}) => {
  await openMerged(page);
  for (const [width, height] of [
    [320, 568],
    [568, 320],
    [390, 844],
    [768, 1024],
    [1024, 740],
    [1360, 850],
  ] as const) {
    await page.setViewportSize({ width, height });
    await expect
      .poll(() =>
        neighborhood(page).evaluate((svg) => {
          const box = (s: string) => document.querySelector(s)!.getBoundingClientRect();
          const failures: string[] = [];
          if (box('.view-controls').right >= box('.depth-selector').left) failures.push('selector');
          for (const node of svg.querySelectorAll('.choice')) {
            const hit = node.querySelector('.landing')!.getBoundingClientRect();
            const x = hit.x + hit.width / 2;
            const y = hit.y + hit.height / 2;
            if (
              !node.contains(document.elementFromPoint(x, y)) ||
              !node.contains(document.elementFromPoint(Math.round(x), Math.round(y)))
            )
              failures.push(node.getAttribute('data-target')!);
          }
          return failures;
        }),
      )
      .toEqual([]);
  }
  const state = choice(page, 'KPKFR');
  await expect(state.locator('.state-dot')).toBeVisible();
  await expect(state.locator('.state-board')).toHaveCount(0);
  await button(page, 'Zoom in').click();
  await button(page, 'Zoom in').click();
  await expect(state.locator('.state-dot')).toBeHidden();
  await expect(state.locator('.state-board')).toBeVisible();
  await button(page, 'Fit whole graph').click();
  await expect(state.locator('.state-dot')).toBeVisible();
});

test.describe('touch paths', () => {
  test.use({ hasTouch: true, viewport: { width: 390, height: 844 }, colorScheme: 'dark' });

  test('a shared dot on the densest ring accepts a whole-pixel tap in landscape', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 568, height: 320 });
    await openMerged(page);
    const dot = choice(page, 'KPKFR').locator('.landing');
    await expect(dot.locator('.state-dot')).toBeVisible();
    // WebKit's tap hit test can truncate both coordinates to whole pixels.
    await dot.tap();
    await expect(picker(page).locator('button[data-route]')).toHaveCount(2);
  });

  test('tap to compare all six orders, dismiss and choose one in landscape', async ({ page }) => {
    await openJoinedBoard(page);
    const target = choice(page, '6KNXPKPKC8');
    await target.tap();
    await expect(picker(page)).toBeInViewport({ ratio: 0.99 });
    await expect(picker(page).locator('button[data-route]')).toHaveCount(6);
    await expect(page.locator('.path-preview')).toHaveCount(0);
    await page.touchscreen.tap(3, 3);
    await expect(picker(page)).toHaveCount(0);
    await expect(neighborhood(page)).toHaveAttribute('data-state', JOIN_ID);
    await target.tap();
    await expect(picker(page)).toBeVisible();
    await page.setViewportSize({ width: 568, height: 320 });
    await expect(picker(page)).toHaveCount(0);
    await target.tap();
    await expect(picker(page)).toBeInViewport({ ratio: 0.99 });
    await picker(page).locator('button[data-route=TOL]').tap();
    await expect(neighborhood(page)).toHaveAttribute('data-state', '6KNXPKPKC8');
    await button(page, 'Back one piece').tap();
    await expect(neighborhood(page)).toHaveAttribute('data-state', '5XPKPKD8');
  });
});
