import { expect } from '@playwright/test';
import { button, enabledPosition, setConnection, test, waitForLayer } from '../fixtures';
import { initState } from '../../../src/engine/board';
import { stateId } from '../../../src/engine/state-id';
import { Family } from '../../../src/engine/family';
import { reply } from '../../../src/engine/player';
import { PIECE_COLOR } from '../../../src/ui/tokens';
import { readGaps, RETURN_TO_EMPTY } from '../../fixture';
import { PARTITIONS, projectPartition } from '../../../src/engine/network';
import {
  firstBag,
  hoverTarget,
  marker,
  network,
  openExplorer,
  openNetwork,
  start,
} from './support';

test('the network controls and crossing arrows leave every node clickable', async ({ page }) => {
  await openNetwork(page);
  // Test physical hit targets in the overview. Triggering clicks on DOM
  // nodes directly would miss arrows layered over unrelated boards.
  for (const [width, height] of [
    [1280, 810],
    [320, 568],
    [667, 375],
  ] as const) {
    await page.setViewportSize({ width, height });
    await expect
      .poll(() =>
        network(page).evaluate((network) => {
          const active = document.querySelector('.marker')!.getAttribute('data-current');
          const targets = new Set(
            Array.from(document.querySelectorAll('.outgoing [data-to]'), (e) =>
              e.getAttribute('data-to'),
            ),
          );
          let correct = 0;
          for (const dot of network.querySelectorAll('[data-node]')) {
            const id = dot.getAttribute('data-node');
            const rect = dot.querySelector('.hit')!.getBoundingClientRect();
            const hit = document.elementFromPoint(
              rect.x + rect.width / 2,
              rect.y + rect.height / 2,
            );
            if (
              id === active
                ? hit?.closest('.marker')
                : targets.has(id)
                  ? hit?.closest('[data-to]')?.getAttribute('data-to') === id
                  : hit?.closest('[data-group]') === dot
            )
              correct++;
          }
          return correct;
        }),
      )
      .toBe(PARTITIONS);
  }
});

test('overview displays every group and highlights only the current choices with piece colors', async ({
  page,
}) => {
  await openNetwork(page);
  await expect(network(page).locator('g')).toHaveCount(PARTITIONS);
  await expect(network(page).locator('.hub')).toHaveCount(5);
  await expect(network(page).locator('.dot')).toHaveCount(630);
  await expect(page.locator('.relations path[marker-end]')).toHaveCount(2240);

  for (const [i, row] of firstBag.entries()) {
    const { piece, column, columns, remaining, degrees, lines } = row;
    const destination = stateId({ board: Uint32Array.from(columns), remaining });
    await expect(page.locator('.outgoing path.ink')).toHaveCount(7 - i);
    await expect(page.locator('.draw[data-used="false"]')).toHaveCount(7 - i);
    const choice = page.locator(`.outgoing [data-piece="${piece}"]`);
    await expect(choice.locator('.ink')).toHaveAttribute('fill', PIECE_COLOR[piece]);
    await expect(choice.locator('.ink')).toHaveAttribute('d', /^M[^M]+Z$/);
    await hoverTarget(choice.locator('circle'));
    const tip = page.locator('.tip');
    await expect(tip).toContainText('Draw ' + piece);
    await expect(tip).toContainText(`Column ${column} · ${degrees}°`);
    await expect(tip.locator('.state-facts')).toHaveAttribute('data-state-id', destination);
    await expect(tip.locator('[data-placed]')).toHaveAttribute('data-placed', piece);
    await expect(tip.locator('[data-clear-row]')).toHaveCount(0);
    if (lines) {
      await expect(tip).toContainText('Clears 1 row');
      // The last Z in the recorded first bag loses a cell to the clear.
      const placed = await tip.locator('[data-placed]').getAttribute('d');
      expect(placed?.match(/M/g)).toHaveLength(3);
    } else await expect(tip).not.toContainText('Clears');
    await expect(page.locator('#board')).toHaveAttribute(
      'aria-label',
      new RegExp(`${piece} at column ${column},`),
    );
    await choice.locator('circle').click();
    await expect(marker(page)).toHaveAttribute('data-state', destination);
    await expect(marker(page)).toHaveCount(1);
    await expect(page.locator('g.outgoing')).toHaveCount(1);
    await expect(page.locator('.relations path[style*="stroke:"],.trail,.tail')).toHaveCount(0);
  }
  await expect(page.locator('.outgoing path.ink')).toHaveCount(7);
  await button(page, 'Back one piece').click();
  await expect(page.locator('.outgoing path.ink')).toHaveCount(1);
  await page.keyboard.press('ArrowRight');
  await expect(page.locator('.outgoing path.ink')).toHaveCount(7);
});

test(
  'Network opens directly on the cycle without changing the game or reading graph pages',
  { tag: '@indexed' },
  async ({ page }) => {
    await setConnection(page);
    await openExplorer(page);
    await page.keyboard.press('Z');
    await expect(marker(page)).not.toHaveAttribute('data-state', start);
    const id = (await marker(page).getAttribute('data-state'))!;
    // Paused Interactive reads Z's ordinal, then previews Z → T on intent.
    // Finish both reads before measuring the switch to Network.
    await expect(enabledPosition(page)).toHaveValue(/^\d+$/);
    await Promise.all([
      waitForLayer(page, /^\/atlas\/layer-2$/),
      hoverTarget(button(page, 'Play T')),
    ]);
    await button(page, 'Speed up').click();
    const reads: string[] = [];
    page.on('request', (r) => {
      if (/\/atlas\/(pages|layer-)/.test(r.url())) reads.push(r.url());
    });
    await button(page, 'Network view').click();
    await expect(page.getByRole('group', { name: 'Network layout' })).toHaveCount(0);
    await expect(page.locator('.atlas .cycle-guide')).toBeVisible();
    await expect(page.locator('.draw-number')).toHaveText('Draw 2 / 35');
    await expect(marker(page)).toHaveAttribute('data-state', id);
    await expect(page.locator('#board')).toHaveAttribute('data-state', id);
    await expect(page.locator('.outgoing .selected')).toHaveAttribute('data-piece', 'T');
    await expect(page.locator('.outgoing .ink')).toHaveCount(6);
    await expect(page.locator('output')).toHaveText('2×');
    await button(page, 'Back one piece').click();
    await expect(marker(page)).toHaveAttribute('data-state', start);
    await button(page, 'Play').click();
    await expect(button(page, 'Pause')).toBeEnabled();
    await expect(marker(page)).not.toHaveAttribute('data-state', start);
    await button(page, 'Pause').click();
    expect(reads).toEqual([]);
  },
);

test('the network legend explains cell class and highlights the graph without changing play', async ({
  page,
}) => {
  await openNetwork(page);
  const key = button(page, 'Reading the network');
  const diagram = page.locator('.atlas');
  const legend = page.getByRole('dialog', { name: 'Reading the network' });
  const reads: string[] = [];
  page.on('request', (r) => {
    if (/\/atlas\/(pages|layer-)/.test(r.url())) reads.push(r.url());
  });
  await hoverTarget(key);
  await expect(legend).toBeVisible();
  await expect(legend).toContainText('Same remaining pieces and cell class');
  await expect(legend).toContainText('For 24 cells, the class is 4');
  await expect(legend).toContainText('35 draws');
  const hub = await diagram.locator('.draw-number').boundingBox();
  const popup = await legend.boundingBox();
  expect(popup!.x + popup!.width).toBeLessThan(hub!.x);
  for (const [name, layer] of [
    ['Board family', 'family'],
    ['Bag refill', 'refill'],
    ['Possible draw', 'draw'],
    ['Bag', 'bag'],
    ['Cell class', 'class'],
    ['Current position', 'current'],
  ] as const) {
    await hoverTarget(button(page, name));
    await expect(diagram).toHaveAttribute('data-emphasis', layer);
    await expect(diagram.locator('.relations')).toHaveCSS('opacity', '0.18');
  }
  await button(page, 'Cell class').focus();
  await expect(diagram.locator('.spoke:not([aria-current]) line').first()).toHaveCSS(
    'stroke-opacity',
    '0.86',
  );
  await page.keyboard.press('Escape');
  await expect(legend).toHaveCount(0);
  await expect(diagram).not.toHaveAttribute('data-emphasis', /.+/);
  await expect(marker(page)).toHaveAttribute('data-state', start);
  await expect(button(page, 'Play')).toBeEnabled();
  expect(reads).toEqual([]);
  await button(page, 'Zoom in').click();
  await expect(key).toBeInViewport({ ratio: 1 });
  await button(page, 'Interactive').click();
  await expect(key).toHaveCount(0);
});

test('Cycle labels each sector by bag and shows the live class in the center', async ({ page }) => {
  await openNetwork(page);
  const guide = page.locator('.atlas .cycle-guide');
  const bags = ['Bag 1', 'Bag 2', 'Bag 3', 'Bag 4', 'Bag 5'];
  await expect(guide.locator('.bag-label')).toHaveText(bags);
  expect(
    await guide
      .locator('.sector')
      .evaluateAll((sectors) => sectors.map((g) => g.getAttribute('aria-label'))),
  ).toEqual(bags);
  await expect(guide.locator('.sector > .class-band')).toHaveCount(5);
  await expect(guide.locator('.sector > .tint')).toHaveCount(5);
  await expect(guide.locator('[marker-end]')).toHaveCount(0);
  await expect(guide.locator('[stroke-dasharray]')).toHaveCount(0);
  const inks = await guide
    .locator('.sector')
    .evaluateAll((groups) => groups.map((g) => getComputedStyle(g).color));
  expect(new Set(inks).size).toBe(5);
  const contrast = await guide.evaluate((g) => {
    const labels = g.querySelectorAll('.bag-label');
    return Array.from(g.querySelectorAll('.sector .tint'), (tint, i) => ({
      tint: Number(getComputedStyle(tint).opacity),
      weight: Number(getComputedStyle(labels[i]!).fontWeight),
    }));
  });
  for (const other of contrast.slice(1)) {
    expect(contrast[0]!.tint).toBeGreaterThan(other.tint);
    expect(contrast[0]!.weight).toBeGreaterThan(other.weight);
  }
  const activeBag = guide.locator('.bag-label[data-active]');
  await expect(activeBag).toHaveText('Bag 1');
  await expect(guide.locator('.cell-value')).toHaveText('0 mod 10');
  for (const [i, { piece, columns, remaining }] of firstBag.entries()) {
    const edge = page.locator(`.outgoing [data-piece="${piece}"]`);
    await expect(edge.locator('.ink')).toHaveAttribute('fill', PIECE_COLOR[piece]);
    await expect(edge.locator('.ink')).toHaveAttribute('d', /^M[^M]+Z$/);
    await page.keyboard.press(piece);
    await expect(marker(page)).toHaveAttribute(
      'data-state',
      stateId({ board: Uint32Array.from(columns), remaining }),
    );
    await expect(guide.locator('.cell-value')).toHaveText(`${(4 * (i + 1)) % 10} mod 10`);
    await expect(activeBag).toHaveText(i < 6 ? 'Bag 1' : 'Bag 2');
  }
  await button(page, 'Back one piece').click();
  await expect(activeBag).toHaveText('Bag 1');
  await expect(guide.locator('.spoke[aria-current=true]')).toHaveAttribute('data-draw', '7');
  await expect(guide.locator('.cell-value')).toHaveText('4 mod 10');
  await hoverTarget(button(page, 'Reading the network'));
  await expect(page.locator('.info')).toContainText('seven draws from one bag');
  await expect(page.locator('.info')).toContainText('current cell class');
  await expect(page.locator('.info')).toContainText('every spoke');
  await page.keyboard.press('Escape');
});

test('Cycle aligns each class number with the right spoke and keeps the rim clear', async ({
  page,
}) => {
  await openNetwork(page);
  const guide = page.locator('.atlas .cycle-guide');
  await expect(guide.locator('.class-set')).toHaveCount(5);
  await expect(guide.locator('.spoke')).toHaveCount(35);
  const spokes = await guide.locator('.spoke').evaluateAll((nodes) =>
    nodes.map((node) => {
      const circle = node.querySelector<SVGCircleElement>('.class-mark')!;
      const label = node.querySelector('text')!;
      const line = node.querySelector('line')!;
      return {
        draw: Number(node.getAttribute('data-draw')),
        digit: label.textContent,
        color: getComputedStyle(node).color,
        x: circle.cx.baseVal.value,
        y: circle.cy.baseVal.value,
        lineX: line.x2.baseVal.value,
        lineY: line.y2.baseVal.value,
      };
    }),
  );
  const colors = await guide
    .locator('.sector')
    .evaluateAll((groups) => groups.map((g) => getComputedStyle(g).color));
  for (const [i, s] of spokes.sort((a, b) => a.draw - b.draw).entries()) {
    expect(s.draw).toBe(i + 1);
    expect(s.digit).toBe(String((4 * i) % 10));
    expect(s.color).toBe(colors[Math.floor(i / 7)]);
    const angle = (i * 2 * Math.PI) / 35;
    for (const [x, y] of [
      [s.x, s.y],
      [s.lineX, s.lineY],
    ] as const) {
      expect(x / Math.hypot(x, y)).toBeCloseTo(Math.sin(angle), 5);
      expect(y / Math.hypot(x, y)).toBeCloseTo(-Math.cos(angle), 5);
    }
  }
  for (const [width, height] of [
    [1280, 810],
    [390, 844],
    [360, 640],
    [320, 568],
    [667, 375],
  ] as const) {
    await page.setViewportSize({ width, height });
    await expect
      .poll(() =>
        guide.evaluate((g) => {
          const targets = Array.from(g.querySelectorAll('.class-target'));
          const boxes = targets.map((node) => node.getBoundingClientRect());
          const tools = Array.from(
            document.querySelectorAll('.network .camera, .field .view-controls'),
            (n) => n.getBoundingClientRect(),
          );
          const clear = (a: DOMRect, b: DOMRect) =>
            a.right < b.left || b.right < a.left || a.bottom < b.top || b.bottom < a.top;
          return targets.filter((circle, i) => {
            const box = boxes[i]!;
            return (
              tools.every((b) => clear(box, b)) &&
              boxes.slice(0, i).every((b) => Math.hypot(box.x - b.x, box.y - b.y) >= box.width) &&
              document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2) === circle
            );
          }).length;
        }),
      )
      .toBe(35);
  }
});

test('Cycle compares one cell class without changing the live draw or looking up boards', async ({
  page,
}) => {
  await openNetwork(page);
  const guide = page.locator('.atlas .cycle-guide');
  const current = guide.locator('.spoke[aria-current=true]');
  const ink = await current.locator('.class-mark').evaluate((node) => getComputedStyle(node).fill);
  const reads: string[] = [];
  page.on('request', (r) => {
    if (/\/atlas\/(pages|layer-)/.test(r.url())) reads.push(r.url());
  });
  const outlined = () =>
    guide
      .locator('.spoke:not([aria-current])')
      .evaluateAll((spokes) =>
        spokes
          .filter((s) => getComputedStyle(s.querySelector('.class-mark')!).stroke !== 'none')
          .map((s) => Number(s.getAttribute('data-draw'))),
      );
  const rim = (draw: number) => guide.locator(`.spoke[data-draw="${draw}"] .class-target`);
  await hoverTarget(rim(7));
  await expect(page.getByRole('tooltip')).toHaveText('Cell class 4 · Bag 1 · 1 piece left');
  expect(await outlined()).toEqual([2, 7, 12, 17, 22, 27, 32]);
  await hoverTarget(rim(11));
  await expect(page.getByRole('tooltip')).toHaveText('Cell class 0 · Bag 2 · 4 pieces left');
  expect(await outlined()).toEqual([6, 11, 16, 21, 26, 31]);
  await expect(current.locator('.class-mark')).toHaveCSS('fill', ink);
  await page.mouse.move(1, 1);
  await expect(page.getByRole('tooltip')).toHaveCount(0);
  expect(await outlined()).toEqual([]);
  await page.keyboard.press('Tab');
  await guide.getByRole('group', { name: 'Cell class 6 across all bags' }).focus();
  expect(await outlined()).toEqual([5, 10, 15, 20, 25, 30, 35]);
  await page.keyboard.press('Tab');
  expect(await outlined()).toEqual([3, 8, 13, 18, 23, 28, 33]);
  await expect(current).toHaveAttribute('data-draw', '1');
  await expect(marker(page)).toHaveAttribute('data-state', start);
  expect(reads).toEqual([]);
});

test('Cycle follows a complete 35-draw route, including five distinct full bags', async ({
  page,
}) => {
  await openNetwork(page);
  const family = Family.decode(readGaps());
  let state = initState();
  const live = page.locator('.atlas .spoke[aria-current=true]');
  for (const [i, piece] of RETURN_TO_EMPTY.entries()) {
    await expect(page.locator('.draw-number')).toHaveText(`Draw ${i + 1} / 35`);
    const cell = (i * 4) % 10;
    await expect(page.locator('.cycle-guide .cell-value')).toHaveText(`${cell} mod 10`);
    await expect(live).toHaveText(String(cell));
    await expect(live).toHaveAttribute('data-draw', String(i + 1));
    await expect(live).toHaveAccessibleName(
      new RegExp(
        `^Bag ${1 + Math.floor(i / 7)}, draw ${i + 1} of 35, ${7 - (i % 7)} pieces? left, cell class ${cell}$`,
      ),
    );
    if (i % 7 === 0) {
      await expect(marker(page)).toHaveAttribute('data-current', String(126 + (127 * cell) / 2));
      const currentBag = page.locator('.atlas .cycle-guide [aria-current=step]');
      await expect(page.locator('.atlas .bag-label[data-active]')).toHaveText('Bag ' + (1 + i / 7));
      await expect(currentBag).toHaveAttribute('aria-label', `Bag ${1 + i / 7}`);
    }
    // Hit the actual screen coordinate once. A successful draw removes
    // this target immediately, so retrying a click can hit a different node.
    const target = page.locator(`.outgoing [data-piece="${piece}"] circle`);
    const { x, y, hit } = await target.evaluate((dot) => {
      const bounds = dot.getBoundingClientRect();
      const x = Math.round(bounds.left + bounds.width / 2);
      const y = Math.round(bounds.top + bounds.height / 2);
      const hit = document.elementFromPoint(x, y)?.closest('[data-piece]');
      return { x, y, hit: hit?.getAttribute('data-piece') };
    });
    expect(hit).toBe(piece);
    state = reply(state, piece, family).after;
    await page.mouse.click(x, y);
    await expect(marker(page)).toHaveAttribute('data-state', stateId(state));
    await expect(marker(page)).toHaveAttribute('data-current', String(projectPartition(state)));
  }
  await expect(marker(page)).toHaveAttribute('data-state', start);
  await expect(page.locator('.draw-number')).toHaveText('Draw 1 / 35');
  await expect(live).toHaveAttribute('data-draw', '1');
});
