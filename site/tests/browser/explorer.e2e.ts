import { expect, type Locator, type Page } from '@playwright/test';
import { blockMailLinks, setConnection, test, waitForLayer } from './fixtures';
import { initState } from '../../src/engine/board';
import { stateFromId, stateId } from '../../src/engine/state-id';
import { available, BAG_ORDER, ROTATIONS, shape } from '../../src/engine/pieces';
import { Family } from '../../src/engine/family';
import { reply } from '../../src/engine/player';
import { PIECE_COLOR } from '../../src/ui/tokens';
import { loadGame, readGaps, RETURN_TO_EMPTY } from '../fixture';
import { PARTITIONS, partition, project, projectPartition } from '../../src/engine/network';
import { checkIndexedBoard } from './board';

const start = stateId(initState());
const first = loadGame().slice(0, 7);
const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true });
const marker = (page: Page) => page.locator('.atlas .marker');
const pile = (page: Page) => page.locator('.neighborhood');
const graph = (page: Page) => page.locator('.web');

test.beforeEach(async ({ page }) => {
  page.on('pageerror', (e) => {
    throw e;
  });
});
test.afterEach(async ({ page }) => {
  await expect(page.getByRole('alert')).toHaveCount(0);
});

async function open(page: Page, url = '/') {
  await page.goto(url);
  await expect(marker(page)).toHaveCount(1);
  await expect(pile(page)).toHaveAttribute('data-state', start);
  await expect(page.locator('.choice')).toHaveCount(7);
  await expect(button(page, 'Play')).toBeEnabled();
}

async function openNetwork(page: Page) {
  await open(page);
  await button(page, 'Network view').click();
  await expect(marker(page)).toBeVisible();
}

// Exercise the real group and ordinal controls rather than relying on a
// particular initial game to put the inspector in a four-draw bag.
async function inspectFourDraws(page: Page) {
  await openNetwork(page);
  await expect(graph(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
  await graph(page).locator('[data-group="84"][data-class="4"] .hit').click();
  const rank = page.getByRole('spinbutton', { name: 'Position in group' });
  await expect(rank).toHaveValue('1');
  await rank.fill('142179');
  await rank.press('Enter');
  await expect(rank).toHaveValue('142179');
}

// The camera can move between the actionability check and pointer delivery.
// Confirm the browser's hit test separately from the tooltip assertions.
async function hoverTarget(target: Locator) {
  await expect
    .poll(async () => {
      await target.hover();
      return target.evaluate((el) => el.matches(':hover'));
    })
    .toBe(true);
}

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
        graph(page).evaluate((network) => {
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
  await expect(graph(page).locator('g')).toHaveCount(PARTITIONS);
  await expect(graph(page).locator('.hub')).toHaveCount(5);
  await expect(graph(page).locator('.dot')).toHaveCount(630);
  await expect(page.locator('.relations path[marker-end]')).toHaveCount(2240);

  for (const [i, row] of first.entries()) {
    const { piece, column, columns, remaining } = row;
    await expect(page.locator('.outgoing path.ink')).toHaveCount(7 - i);
    await expect(page.locator('.draw[data-used="false"]')).toHaveCount(7 - i);
    const choice = page.locator(`.outgoing [data-piece="${piece}"]`);
    await expect(choice.locator('.ink')).toHaveAttribute('fill', PIECE_COLOR[piece]);
    await expect(choice.locator('.ink')).toHaveAttribute('d', /^M[^M]+Z$/);
    await hoverTarget(choice.locator('circle'));
    await expect(page.locator('.tip')).toContainText('Draw ' + piece);
    await expect(page.locator('.tip')).toContainText('Column ' + column);
    await expect(page.locator('#board')).toHaveAttribute(
      'aria-label',
      new RegExp(`${piece} at column ${column},`),
    );
    await choice.locator('circle').click();
    await expect(marker(page)).toHaveAttribute(
      'data-state',
      stateId({ board: Uint32Array.from(columns), remaining }),
    );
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

test('Network opens directly on the cycle without changing the game or reading graph pages', async ({
  page,
}) => {
  await setConnection(page);
  await open(page);
  await page.keyboard.press('Z');
  await expect(marker(page)).not.toHaveAttribute('data-state', start);
  const id = (await marker(page).getAttribute('data-state'))!;
  // Paused Interactive reads Z's ordinal, then previews Z → T on intent.
  // Finish both reads before measuring the switch to Network.
  await expect(page.locator('#ordinal:enabled')).toHaveValue(/^\d+$/);
  await Promise.all([waitForLayer(page, /^\/atlas\/layer-2$/), hoverTarget(button(page, 'Play T'))]);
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
});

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
  for (const [i, { piece, columns, remaining }] of first.entries()) {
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
  await expect(pile(page)).toHaveAttribute('data-state', live);
  await button(page, 'Network view').click();
  await expect(tip).toHaveCount(0);
});

test('Cycle inspection and previews resolve the exact class within one bag', async ({
  page,
  request,
}) => {
  const response = await request.get('/atlas/index.json');
  test.skip(response.status() === 204 || !(await response.json()).complete, 'Requires full graph');
  await openNetwork(page);
  const ring = graph(page).locator('[data-group="126"][data-class="8"] .hit');
  await hoverTarget(ring);
  await expect(page.locator('.tip')).toContainText('209,107 distinct boards');
  await expect(page.locator('.tip')).toContainText('Bag 2 · Draw 8 of 35');
  await expect(page.locator('.atlas .spoke[data-preview]')).toHaveAttribute('data-draw', '8');
  await expect(page.locator('.atlas .spoke[aria-current=true]')).toHaveAttribute('data-draw', '1');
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
  for (const { piece, columns, remaining } of first) {
    await page.keyboard.press(piece);
    await expect(marker(page)).toHaveAttribute(
      'data-state',
      stateId({ board: Uint32Array.from(columns), remaining }),
    );
  }
  await expect(page.locator('.cycle-guide .cell-value')).toHaveText('8 mod 10');
  const target = graph(page).locator('[data-group="61"][data-class="6"] .hit');
  await hoverTarget(target);
  await expect(page.locator('.tip .state-facts')).toContainText('≡ 6');
  const id = (await page.locator('.tip .state-facts').getAttribute('data-state-id'))!;
  await target.click();
  await expect(page.locator('.bag-name')).toHaveText('I L S T Z');
  await expect(page.locator('.board-residue')).toContainText('≡ 6');
  await expect(page.locator('.game-id .id-digits')).toHaveText(id);
  await checkIndexedBoard(page);
});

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
  await open(page, Bun.pathToFileURL('dist/index.html').href);
  await button(page, 'Network view').click();
  for (let i = 0; i < 3; i++) await button(page, 'Speed up').click();
  const target = graph(page).locator('[data-group="126"][data-class="8"]');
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

test('Interactive opens on the empty board with one action per legal draw', async ({ page }) => {
  await open(page);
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
  await hoverTarget(button(page, 'Reading the interactive view'));
  await expect(page.getByRole('dialog', { name: 'Reading the interactive view' })).toContainText(
    'current game board',
  );
  await page.keyboard.press('Escape');
  await expect(pile(page)).toBeVisible();
});

test('the author credit fits beside or below the title without covering header controls', async ({
  page,
}) => {
  await open(page);
  const header = page.locator('header');
  const title = header.getByRole('heading', { name: 'Tetris Atlas', exact: true });
  const contact = header.getByRole('link', { name: 'alex@taoa.io' });
  const theme = button(page, 'Theme');
  const report = header.getByRole('link', { name: 'Report a bug' });
  await expect(header.getByRole('img', { name: 'love' })).toBeVisible();
  await expect(header.getByRole('img', { name: 'robots' })).toBeVisible();
  await expect(contact).toHaveAttribute('href', 'mailto:alex@taoa.io');
  await page.evaluate(() => document.fonts.ready);
  for (const [width, height, stacked] of [
    [320, 568, true],
    [381, 635, true],
    [390, 844, true],
    [568, 320, false],
    [768, 1024, false],
    [1440, 900, false],
  ] as const) {
    await page.setViewportSize({ width, height });
    const bar = (await header.boundingBox())!;
    const name = (await title.boundingBox())!;
    const credit = (await header.locator('.byline').boundingBox())!;
    const link = (await contact.boundingBox())!;
    if (stacked) {
      expect(credit.x).toBeCloseTo(name.x);
      expect(credit.y).toBeGreaterThanOrEqual(name.y + name.height - 0.1);
    } else {
      expect(credit.x).toBeGreaterThan(name.x + name.width);
      expect(credit.y + credit.height / 2).toBeCloseTo(name.y + name.height / 2, 0);
    }
    const switcher = (await theme.boundingBox())!;
    expect(credit.x + credit.width).toBeLessThan(switcher.x);
    expect(switcher.x + switcher.width).toBeLessThanOrEqual((await report.boundingBox())!.x);
    await expect(theme).toBeInViewport({ ratio: 0.99 });
    expect(link.height).toBeGreaterThanOrEqual(24);
    expect(link.y + link.height).toBeLessThanOrEqual(bar.y + bar.height);
    await expect(contact).toBeInViewport();
    await expect(report).toBeInViewport();
    await button(page, 'About Tetris Atlas').click({ trial: true });
  }
});

test('header links expose the correct addresses without launching an email client', async ({
  page,
}) => {
  await open(page);
  const contact = page.getByRole('link', { name: 'alex@taoa.io' });
  const report = page.getByRole('link', { name: 'Report a bug' });
  const info = button(page, 'About Tetris Atlas');
  const tip = page.getByRole('tooltip');
  const address = 'mailto:alex+atlas@taoa.io?subject=Tetris%20Atlas%20bug%20report';
  await expect(contact).toHaveAttribute('href', 'mailto:alex@taoa.io');
  await expect(report).toHaveAttribute('href', address);
  await expect(report.locator('svg')).toBeVisible();
  // A plain Event checks cancellation from the nested icon without a native
  // mouse or keyboard activation, even if the fixture regresses.
  const blocked = await report.locator('svg').evaluate((icon) =>
    ['click', 'auxclick'].map((type) => {
      const event = new Event(type, { bubbles: true, cancelable: true });
      icon.dispatchEvent(event);
      return event.defaultPrevented;
    }),
  );
  expect(blocked).toEqual([true, true]);
  await hoverTarget(report);
  await expect(tip).toHaveText('Report a bug');
  await page.mouse.move(0, 0);
  await page.keyboard.press('Tab');
  await report.focus();
  await expect(report).toBeFocused();
  await expect(tip).toHaveText('Report a bug');
  await report.blur();
  await expect(button(page, 'Play')).toBeVisible();
  await expect(pile(page)).toHaveAttribute('data-state', start);
  await button(page, 'Network view').click();
  await expect(contact).toHaveAttribute('href', 'mailto:alex@taoa.io');
  await expect(report).toHaveAttribute('href', address);
  for (const [width, height] of [
    [1280, 810],
    [320, 568],
    [568, 320],
  ] as const) {
    await page.setViewportSize({ width, height });
    await expect(report).toBeInViewport({ ratio: 0.99 });
    const link = (await report.boundingBox())!;
    const about = (await info.boundingBox())!;
    expect(link.x + link.width).toBeLessThanOrEqual(about.x);
    expect(link.y + link.height / 2).toBeCloseTo(about.y + about.height / 2);
    expect(Math.min(link.width, link.height)).toBeGreaterThanOrEqual(24);
  }
  await expect(marker(page)).toHaveAttribute('data-state', start);
});

test('the site introduction stays the same while help follows the current view', async ({
  page,
}) => {
  await open(page);
  const about = page.locator('header').getByRole('button', { name: 'About Tetris Atlas' });
  const introduction = page.getByRole('dialog', { name: 'About Tetris Atlas' });
  const local = page.locator('.view-controls .help');
  let text: string | undefined;
  for (const [title, detail] of [
    ['Reading the interactive view', 'Draw depth'],
    ['Reading the network', 'Board family'],
  ] as const) {
    await hoverTarget(about);
    await expect(introduction).toBeVisible();
    const paragraphs = await introduction.locator('p:not(.keys)').allTextContents();
    expect(paragraphs).toEqual([
      'You’re watching a verified infinite game of Tetris.',
      'The Tetris Atlas is a site for exploring and interacting with this infinite game to better understand and investigate its structure.',
      'Feel free to watch the infinite game or hit pause and explore the proof interactively, piece by piece, to see the strategies’ next reply.',
      'This game uses a 10 × 20 board and the seven-bag rule (the most common variant of Tetris).',
      'Each bag contains all seven pieces, which get picked at random. The bag is refilled when empty. The only choice the player has is to pick a rotation and column for a hard drop. There’s no piece holding or preview.',
      'Solving Tetris means from the start of the game—no matter what pieces we’re given—we always have a way to place them without topping out.',
      'The Atlas is what’s called a “weak solution,” meaning it is “a” solution for Tetris, not “the” solution to Tetris.',
      'There are likely more optimal and interesting solutions out there! Let’s try and find them!',
    ]);
    await expect(
      introduction.getByRole('heading', { name: "How it's built (WIP description)", exact: true }),
    ).toBeVisible();
    await expect(introduction.getByRole('link', { name: '10 × 20 board' })).toHaveAttribute(
      'href',
      'https://tetris.wiki/Tetris_Guideline',
    );
    await expect(introduction.getByRole('listitem')).toHaveCount(4);
    await expect(introduction.getByRole('link', { name: 'weak solution' })).toHaveAttribute(
      'href',
      'https://en.wikipedia.org/wiki/Solved_game#Weak_solution',
    );
    await expect(introduction.getByRole('link', { name: 'seven-bag rule' })).toHaveAttribute(
      'href',
      'https://tetris.wiki/Random_Generator',
    );
    await expect(introduction).not.toContainText('Restart');
    await expect(introduction.getByRole('link', { name: 'alex@taoa.io' })).toHaveAttribute(
      'href',
      'mailto:alex@taoa.io',
    );
    text ??= await introduction.innerText();
    expect(await introduction.innerText()).toBe(text);
    await page.keyboard.press('Escape');
    await expect(introduction).toHaveCount(0);
    await expect(local).toHaveAccessibleName(title);
    await hoverTarget(local);
    const guide = page.getByRole('dialog', { name: title });
    await expect(guide).toContainText(detail);
    if (title === 'Reading the interactive view') {
      await expect(guide).toContainText('current game board');
      await expect(guide).not.toContainText(/remaining bag|State ID|cell class|bold arrow/i);
    }
    await expect(guide).not.toContainText(/Restart|Drag to pan/);
    await expect(guide).not.toContainText('weak solution');
    await page.keyboard.press('Escape');
    await expect(guide).toHaveCount(0);
    await expect(marker(page)).toHaveAttribute('data-state', start);
    await page.locator('.view-switch').click();
  }
  await expect(pile(page)).toHaveAttribute('data-state', start);
});

test('switching views during a draw preserves the selected piece and undo path', async ({
  page,
}) => {
  await open(page);
  await button(page, 'Play I').click();
  await expect(pile(page)).toHaveAttribute('data-state', '297X');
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

// Supply exact draw indices or global ranks on the UI thread. The worker still computes
// the placement for each draw and the archive still reads real pages.
async function nextSamples(page: Page, ...samples: number[]) {
  await page.evaluate((values) => {
    const original = crypto.getRandomValues.bind(crypto);
    Object.defineProperty(crypto, 'getRandomValues', {
      configurable: true,
      value: (words: ArrayBufferView<ArrayBuffer>) => {
        if (words instanceof Uint32Array && words.length === 1 && values.length) {
          words[0] = values.shift()!;
          if (!values.length) Reflect.deleteProperty(crypto, 'getRandomValues');
          return words;
        }
        return original(words);
      },
    });
  }, samples);
}

test('Step forward and → draw from the remaining bag independently of the preview', async ({
  page,
}) => {
  await open(page);
  const step = button(page, 'Step forward');
  await step.hover();
  await expect(page.getByRole('tooltip')).toContainText('random piece');
  const bag = [...BAG_ORDER];
  for (const [i, { piece, columns, remaining }] of first.entries()) {
    const other = bag.find((p) => p !== piece);
    if (other) await hoverTarget(button(page, 'Play ' + other));
    await nextSamples(page, bag.indexOf(piece));
    if (i % 2) await page.keyboard.press('ArrowRight');
    else await step.click();
    await expect(pile(page)).toHaveAttribute(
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
  await open(page);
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
  await expect(pile(page).locator('[aria-current=step]')).toHaveAttribute('data-path', 'Z');
  await expect(page.locator('#board')).toHaveAttribute('data-state', '52ZQ');
  await expect(pile(page).locator('[aria-current=step]')).toHaveCount(0);
  await expect(bag).toHaveAttribute('data-trace', 'Z,landed Z,');
  await expect(button(page, 'Play Z')).toBeDisabled();
  await expect(button(page, 'Play Z')).toHaveAccessibleDescription('Last piece drawn');
  await expect(page.locator('#board')).not.toHaveAttribute('aria-label', /at column/);
  await expect(page.locator('.draw[aria-pressed=true]')).toHaveCount(0);
  await button(page, 'Network view').click();
  await expect(page.locator('.outgoing .selected')).toHaveCount(0);
  const group = await marker(page).getAttribute('data-current');
  const dot = graph(page).locator(`[data-node="${group}"]`);
  await expect(marker(page)).toHaveAttribute('transform', (await dot.getAttribute('transform'))!);
  await hoverTarget(button(page, 'Play J'));
  await expect(page.locator('.draw[data-last=true]')).toHaveCount(0);
  await expect(page.locator('.outgoing .selected')).toHaveAttribute('data-piece', 'J');
  await expect(page.locator('#board')).toHaveAttribute('aria-label', /J at column/);
});

test('Random waits for the position index without delaying Interactive or Restart', async ({
  page,
  request,
}) => {
  const response = await request.get('/atlas/index.json');
  test.skip(response.status() === 204 || !(await response.json()).complete, 'Requires full graph');
  let release!: () => void;
  const blocked = new Promise<void>((end) => {
    release = end;
  });
  await page.route('**/atlas/index.json', async (route) => {
    await blocked;
    await route.continue();
  });
  try {
    await open(page);
    await expect(button(page, 'Random')).toBeDisabled();
    await button(page, 'Step forward').click();
    await expect(page.locator('.choice')).toHaveCount(6);
    await button(page, 'Restart').click();
    await expect(pile(page)).toHaveAttribute('data-state', start);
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
});

test('Random starts a live position in either view and Restart always clears the full game', async ({
  page,
  request,
}) => {
  const response = await request.get('/atlas/index.json');
  test.skip(response.status() === 204 || !(await response.json()).complete, 'Requires full graph');
  const { nodes, runs } = (await response.json()) as { nodes: number; runs: number[][] };
  const beforeGroup = (id: number) =>
    runs.reduce((sum, [part, , , count]) => sum + (part! < id ? count! : 0), 0);
  await open(page);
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
  await expect(pile(page)).toHaveAttribute('data-state', picked);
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
});

test('an older Restart reply cannot cancel a more recent Random selection', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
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
  await open(page);
  await expect(page.locator('#ordinal:enabled')).toHaveValue('1');
  await page.keyboard.press('I');
  await expect(pile(page)).toHaveAttribute('data-state', '297X');
  await expect(page.locator('#ordinal:enabled')).toHaveValue('1');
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
    await expect(pile(page)).toHaveAttribute('data-state', start);
    await expect(page.locator('#board')).toHaveAttribute('aria-busy', 'true');
    await expect(button(page, 'Play')).toBeDisabled();
  } finally {
    gate.resolve();
  }
  await expect(page.locator('.bag-name')).toHaveText('O');
  await expect(marker(page)).toHaveAttribute('data-current', '0');
  await expect(button(page, 'Back one piece')).toBeDisabled();
  await checkIndexedBoard(page);
});

for (const action of ['Restart', 'Random'] as const) {
  test(`${action} supersedes a blocked random position without losing the confirmed board`, async ({
    page,
    request,
  }) => {
    const response = await request.get('/atlas/index.json');
    test.skip(
      response.status() === 204 || !(await response.json()).complete,
      'Requires full graph',
    );
    const { nodes } = await response.json();
    await open(page);
    await expect(page.locator('#ordinal')).toHaveValue('1');
    await button(page, 'Play J').click();
    await expect(page.locator('.choice')).toHaveCount(6);
    await expect(page.locator('#ordinal:enabled')).toHaveValue(/^\d+$/);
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
      await expect(pile(page)).toHaveAttribute('data-state', last);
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
  });
}

test('failed Random keeps the current board playable and a retry can succeed', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await open(page);
  await expect(page.locator('#ordinal')).toHaveValue('1');
  await nextSamples(page, 0);
  await page.route('**/atlas/layer-*', (route) => route.fulfill({ status: 500, body: 'no data' }), {
    times: 1,
  });
  await button(page, 'Random').click();
  await expect(page.getByText('Couldn’t load a random position. Try again.')).toBeVisible();
  await expect(button(page, 'Step forward')).toBeEnabled();
  expect(await checkIndexedBoard(page)).toBe(start);
  await button(page, 'Step forward').click();
  await expect(page.locator('.sample-error')).toHaveCount(0);
  await expect(pile(page)).not.toHaveAttribute('data-state', start);
  await nextSamples(page, 0);
  await button(page, 'Random').click();
  await expect(page.locator('.bag-name')).toHaveText('O');
  await expect(page.locator('.sample-error')).toHaveCount(0);
  await expect(button(page, 'Play O')).toBeEnabled();
  await checkIndexedBoard(page);
});

test('offline file works without a network or a position archive', async ({ page, context }) => {
  const external: string[] = [];
  page.on('request', (r) => {
    if (/^https?:/.test(r.url())) external.push(r.url());
  });
  await context.setOffline(true);
  await open(page, Bun.pathToFileURL('dist/index.html').href);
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
  await expect(pile(page)).not.toHaveAttribute('data-state', start);
  const picked = await checkIndexedBoard(page);
  await expect(button(page, 'Back one piece')).toBeDisabled();
  await button(page, 'Step forward').click();
  await expect(pile(page)).not.toHaveAttribute('data-state', picked);
  await button(page, 'Back one piece').click();
  await expect(pile(page)).toHaveAttribute('data-state', picked);
  await button(page, 'Restart').click();
  await expect(pile(page)).toHaveAttribute('data-state', start);
  await expect(page.locator('.choice')).toHaveCount(7);
  await expect(page.locator('.collection')).toHaveCount(0);
  await expect(button(page, 'Find by State ID')).toHaveCount(0);
  await expect(button(page, 'Copy state ID')).toHaveText('3Z');
  await expect(page.locator('.board-residue')).toHaveText('0 ≡ 0 (mod 10)');
  await button(page, 'Show 3 draws').click();
  await expect(page.locator('.choice')).toHaveCount(259);
  await button(page, 'Play').click();
  await expect(pile(page)).not.toHaveAttribute('data-state', start);
  await button(page, 'Pause').click();
  await expect(pile(page)).toHaveAttribute('data-depth', '3');
  await expect(page.locator('.choice').last()).toHaveAttribute('data-path', /^.{3}$/);
  await button(page, 'Restart').click();
  await expect(pile(page)).toHaveAttribute('data-state', start);
  await expect(page.locator('.choice')).toHaveCount(259);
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

  await expect(pile(page)).toHaveCount(0);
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
    await expect(pile(page)).toHaveAttribute('data-state', paused);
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

test('two bags on the same board have distinct State IDs and legal draws', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await openNetwork(page);
  await expect(graph(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
  for (const [id, bag, expected] of [
    [61, 'I L S T Z', 'V9Y'],
    [90, 'I J O T Z', 'VAV'],
  ] as const) {
    const dot = graph(page).locator(`[data-group="${id}"][data-class="8"] .hit`);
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
});

test('the browser stays in one network family across all five refill classes', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await open(page);
  const hubs = graph(page).locator('[data-group="126"][data-positions]');
  await expect(hubs).toHaveCount(5);
  const positions = await hubs.evaluateAll((dots) =>
    dots.reduce((sum, dot) => sum + Number(dot.getAttribute('data-positions')), 0),
  );
  expect(positions).toBe(1045331);

  const rank = page.getByRole('spinbutton', { name: 'Position in group' });
  await expect(rank).toHaveValue('1');
  await expect(page.locator('.bag-name')).toHaveText('I J L O S T Z');
  for (const [residue, id, total] of [
    [0, '3Z', 210005],
    [8, '9CQZ', 209107],
    [6, '2KZ', 209217],
    [4, 'KZ', 208006],
    [2, 'BZ', 208996],
  ] as const) {
    await button(page, 'Network view').click();
    const dot = hubs.and(page.locator('[data-class="' + residue + '"]'));
    await expect(dot).toHaveAttribute('data-positions', String(total));
    await (residue === 0 ? marker(page) : dot.locator('.hit')).click();
    await expect(rank).toHaveValue('1');
    await expect(rank).toHaveAttribute('max', String(total));
    await expect(page.locator('.total')).toHaveText('of ' + total.toLocaleString('en-US'));
    await expect(button(page, 'Copy state ID')).toHaveText(id);
    for (const ordinal of [2, total]) {
      await rank.fill(String(ordinal));
      await rank.press('Enter');
      await expect(rank).toHaveValue(String(ordinal));
      await expect(page.locator('.board-residue')).toContainText('≡ ' + residue + ' (mod 10)');
      await expect(page.locator('.bag-name')).toHaveText('I J L O S T Z');
      await expect(page.locator('.choice')).toHaveCount(7);
      const board = await checkIndexedBoard(page);
      if (ordinal === 2 && residue === 0) expect(board).toBe('CQZ');
      expect(projectPartition(stateFromId(board)!)).toBe(partition(126, residue));
    }
    await expect(button(page, 'Next page')).toBeDisabled();
    await expect(button(page, 'Next board in group')).toBeDisabled();
  }
});

test('stepping changes one board while paging moves 200 within a bag and cell class', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await open(page);
  await expect(graph(page).locator('[data-positions]')).toHaveCount(PARTITIONS);

  const rank = page.getByRole('spinbutton', { name: 'Position in group' });
  const dots = page.locator('.shelf canvas');
  const previous = button(page, 'Previous page');
  const next = button(page, 'Next page');
  const minus = button(page, 'Previous board in group');
  const plus = button(page, 'Next board in group');
  await expect(rank).toHaveValue('1');
  await expect(minus).toBeDisabled();
  await expect(previous).toBeDisabled();
  await expect(dots).toHaveAccessibleName('Positions 1 through 200');
  await rank.fill('200');
  await rank.press('Enter');
  await expect(rank).toHaveValue('200');
  await plus.click();
  await expect(rank).toHaveValue('201');
  await expect(dots).toHaveAccessibleName('Positions 201 through 400');
  await minus.click();
  await expect(rank).toHaveValue('200');
  await expect(previous).toBeDisabled();

  await button(page, 'Network view').click();
  await graph(page).locator('[data-group="126"][data-class="8"] .hit').click();
  await expect(rank).toHaveValue('1');
  // Three neighboring boards in this family have different occupancies.
  await rank.fill('34215');
  await rank.press('Enter');
  const check = async (number: string, id: string) => {
    await expect(rank).toHaveValue(number);
    await expect(dots).toHaveAccessibleName('Positions 34201 through 34400');
    await expect(page.locator('.bag-name')).toHaveText('I J L O S T Z');
    await expect(page.locator('.board-residue')).toHaveText('18 ≡ 8 (mod 10)');
    await expect(button(page, 'Copy state ID')).toHaveText(id);
    await checkIndexedBoard(page);
  };
  await check('34215', 'GJ52VFZ');
  await minus.click();
  await check('34214', 'GJ513FZ');
  await plus.click();
  await check('34215', 'GJ52VFZ');
  await plus.click();
  await check('34216', 'GJ544KZ');
  await next.click();
  await expect(rank).toHaveValue('34416');
  await expect(dots).toHaveAccessibleName('Positions 34401 through 34600');
  await checkIndexedBoard(page);
  await previous.click();
  await check('34216', 'GJ544KZ');

  // The final page has 107 entries. Its unused space must never open another record.
  await rank.fill('209000');
  await rank.press('Enter');
  await expect(rank).toHaveValue('209000');
  await next.click();
  await expect(rank).toHaveValue('209107');
  await expect(dots).toHaveAccessibleName('Positions 209001 through 209107');
  await expect(next).toBeDisabled();
  await expect(plus).toBeDisabled();
  const last = await checkIndexedBoard(page);
  const { width, height } = (await dots.boundingBox())!;
  await dots.hover({ position: { x: width / 100, y: height / 8 } });
  await expect(dots).toHaveCSS('cursor', 'pointer');
  await dots.click({ position: { x: width - 3, y: height - 3 } });
  await expect(dots).not.toHaveCSS('cursor', 'pointer');
  await expect(page.locator('.hover-board')).toHaveCount(0);
  expect(await checkIndexedBoard(page)).toBe(last);
  await previous.click();
  await expect(rank).toHaveValue('208907');
  await next.click();
  await expect(rank).toHaveValue('209107');
  expect(await checkIndexedBoard(page)).toBe(last);
});

test('the four rows of 50 dots preview and open the same exact positions', async ({
  page,
  request,
}) => {
  const response = await request.get('/atlas/index.json');
  test.skip(response.status() === 204 || !(await response.json()).complete, 'Requires full graph');
  await open(page);
  await expect(graph(page).locator('[data-positions]')).toHaveCount(PARTITIONS);

  const rank = page.getByRole('spinbutton', { name: 'Position in group' });
  await expect(rank).toHaveValue('1');
  const dots = page.locator('.shelf canvas');
  for (const [width, height] of [
    [1570, 900],
    [390, 844],
  ] as const) {
    await page.setViewportSize({ width, height });
    const rect = (await dots.boundingBox())!;
    for (const [row, col, ordinal] of [
      [0, 49, 50],
      [1, 0, 51],
      [2, 24, 125],
      [3, 49, 200],
    ] as const) {
      const position = { x: ((col + 0.5) * rect.width) / 50, y: ((row + 0.5) * rect.height) / 4 };
      await dots.hover({ position });
      const preview = page.locator('.hover-board');
      await expect(preview).toContainText(`Position ${ordinal}`);
      const facts = preview.locator('.state-facts');
      await expect(facts).toBeVisible();
      await expect(facts).toContainText('≡ 0 (mod 10)');
      const board = await facts.getAttribute('data-state-id');
      await dots.click({ position });
      await expect(rank).toHaveValue(String(ordinal));
      await expect(button(page, 'Copy state ID')).toHaveText(board!);
      await expect(page.locator('.hover-board')).toHaveCount(0);
      await checkIndexedBoard(page);
    }
  }
});

test('ID lookup and history restore the page containing the selected position', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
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
});

test('a one-board index still supports ID lookup without enabling navigation', async ({
  page,
  request,
}) => {
  const response = await request.get('/atlas/index.json');
  test.skip(response.status() === 204, 'No local graph');
  const index = await response.json();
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
  await open(page);

  await expect(page.getByRole('spinbutton', { name: 'Position in group' })).toHaveValue('1');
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
  await expect(page.locator('#ordinal:enabled')).toHaveValue('1');
  expect(await checkIndexedBoard(page)).toBe(start);

  // The other four full bags share this mask. None can use the one
  // class-zero board to stand in for a missing class.
  await button(page, 'Network view').click();
  const missing = graph(page).locator('[data-group="126"][data-class="8"]');
  await expect(missing).toHaveAttribute('data-positions', '0');
  await hoverTarget(missing.locator('.hit'));
  await expect(page.locator('.tip')).toContainText('Outside the indexed preview');
  await expect(page.locator('.tip .state-facts')).toHaveCount(0);
  await missing.locator('.hit').click();
  await expect(page.locator('.detail')).toHaveCount(0);
  await expect(marker(page)).toHaveAttribute('data-state', start);
});

test('copy and find restore compact and legacy State IDs and keep the selection on a miss', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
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
  const rank = page.getByRole('spinbutton', { name: 'Position in group' });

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
});

test('State ID search and Back restore both the board and the bag across groups', async ({
  page,
  request,
}) => {
  const response = await request.get('/atlas/index.json');
  test.skip(response.status() === 204 || !(await response.json()).complete, 'Requires full graph');
  await open(page);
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
});

test('closing an ID search cancels a pending lookup without changing the inspector', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await open(page);

  const rank = page.getByRole('spinbutton', { name: 'Position in group' });
  await expect(rank).toHaveValue('1');
  let release!: () => void;
  const block = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route('**/atlas/layer-7', async (route) => {
    await block;
    await route.continue();
  });
  try {
    await button(page, 'Find by State ID').click();
    const input = page.getByRole('textbox', { name: 'State ID' });
    await input.fill('9CQZ');
    const lookup = page.waitForRequest('**/atlas/layer-7');
    await input.press('Enter');
    await lookup;
    await page.keyboard.press('Escape');
    await expect(page.getByRole('dialog')).toHaveCount(0);
  } finally {
    release();
  }
  await page.unrouteAll({ behavior: 'wait' });
  await expect(rank).toHaveValue('1');
  expect(await checkIndexedBoard(page)).toBe(start);
  await expect(page.locator('.detail')).toHaveAttribute('data-live', 'true');
});

test('the inset never blocks a landing on an outer ring', async ({ page }) => {
  await open(page);
  for (const depth of [2, 3]) {
    await button(page, `Show ${depth} draws`).click();
    await expect(page.locator('.choice')).toHaveCount(depth === 2 ? 49 : 259);
    for (const [width, height] of [
      [1280, 810],
      [1024, 740],
      [390, 844],
    ] as const) {
      await page.setViewportSize({ width, height });
      await expect
        .poll(() =>
          page.locator('.choice').evaluateAll((choices) =>
            choices
              .filter((choice) => {
                const box = choice.querySelector('.cutout')!.getBoundingClientRect();
                return !choice.contains(
                  document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2),
                );
              })
              .map((el) => el.getAttribute('data-path')),
          ),
        )
        .toEqual([]);
    }
  }
});

test('draw depth help explains the rings and leaves the selected depth alone', async ({ page }) => {
  await open(page);
  await button(page, 'Show 2 draws').click();
  await button(page, 'What is draw depth?').hover();
  const info = page.locator('.info');
  await expect(info).toContainText('how many pieces ahead you can preview');
  await expect(info).toContainText('every possible next piece');
  await expect(info).toContainText('Choose 2 or 3 to add a ring');
  await expect(info).toContainText('change depth while playing');
  await expect(info).toContainText('without seeing future draws');
  await page.keyboard.press('Escape');
  await expect(info).toHaveCount(0);
  await expect(page.locator('.choice')).toHaveCount(49);
  await expect(pile(page)).toHaveAttribute('data-state', start);
});

test('deep previews follow the pointer, flip at the edge and anchor keyboard focus to the board', async ({
  page,
}) => {
  await open(page);
  const card = page.locator('.path-preview');
  const branch = (code: string) => page.locator(`[data-path="${code}"]`);
  const hit = (code: string) => branch(code).locator('rect[fill="transparent"]');
  await hit('I').hover();
  await expect(card).toHaveCount(0);
  await button(page, 'Show 2 draws').click();
  await hit('IO').hover();
  await expect(card).toContainText('I → O');
  await expect(card).toHaveCSS('pointer-events', 'none');
  async function gap(code: string) {
    const source = (await branch(code).locator('.cutout').boundingBox())!;
    const preview = (await card.boundingBox())!;
    return Math.round(
      Math.max(preview.x - source.x - source.width, source.x - preview.x - preview.width),
    );
  }
  expect(await gap('IO')).toBeGreaterThan(0);
  expect(await gap('IO')).toBeLessThan(26);
  const box = (await hit('IO').boundingBox())!;
  const before = (await card.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2 + 6);
  await expect
    .poll(async () => Math.round((await card.boundingBox())!.y - before.y))
    .toBeGreaterThanOrEqual(5);
  await hit('LO').hover();
  await expect(card).toContainText('L → O');
  const edge = (await hit('LO').boundingBox())!;
  const left = (await card.boundingBox())!;
  expect(left.x + left.width).toBeLessThan(edge.x + edge.width / 2);
  expect(left.x).toBeGreaterThan(0);
  await page.mouse.move(0, 0);
  await expect(card).toHaveCount(0);
  await button(page, 'Show 3 draws').click();
  await branch('IOS').focus();
  await expect(card).toContainText('I → O → S');
  expect(await gap('IOS')).toBeGreaterThan(0);
  await button(page, 'Zoom in').click();
  await hit('I').hover();
  await expect(card).toBeInViewport({ ratio: 0.99 });
  expect(await gap('I')).toBeGreaterThan(0);
  await button(page, 'Show 1 draw').click();
  await expect(card).toHaveCount(0);
  await expect(pile(page)).toHaveAttribute('data-state', start);
});

test('one Tab stop reaches the whole diagram, and arrows only preview paths inside it', async ({
  page,
}) => {
  await open(page);
  const depth = button(page, 'Show 3 draws');
  const branch = (path: string) => pile(page).locator(`.choice[data-path="${path}"]`);
  const stops = pile(page).locator('.choice[tabindex="0"]');
  await depth.click();
  await expect(pile(page).locator('.choice')).toHaveCount(259);
  await expect(stops).toHaveCount(1);
  await depth.focus();
  for (const [key, path] of [
    ['Tab', 'I'],
    ['ArrowUp', 'I'],
    ['ArrowLeft', 'Z'],
    ['ArrowRight', 'I'],
    ['ArrowRight', 'J'],
    ['ArrowDown', 'JI'],
    ['ArrowLeft', 'JZ'],
    ['ArrowRight', 'JI'],
    ['ArrowDown', 'JIL'],
    ['ArrowDown', 'JIL'],
    ['ArrowUp', 'JI'],
  ] as const) {
    await page.keyboard.press(key);
    await expect(branch(path)).toBeFocused();
    await expect(stops).toHaveAttribute('data-path', path);
  }
  await expect(page.locator('.path-preview')).toContainText('J → I');
  await expect(pile(page)).toHaveAttribute('data-state', start);
  await expect(button(page, 'Back one piece')).toBeDisabled();
  await page.keyboard.press('Tab');
  await expect(button(page, 'Return to graph')).toBeFocused();
  await page.keyboard.press('Shift+Tab');
  await expect(branch('JI')).toBeFocused();
  await page.keyboard.press('Shift+Tab');
  await expect(depth).toBeFocused();

  await button(page, 'Show 1 draw').click();
  await expect(stops).toHaveAttribute('data-path', 'J');
  await depth.focus();
  await page.keyboard.press('Tab');
  await expect(branch('J')).toBeFocused();
  const target = await branch('J').getAttribute('data-target');
  await page.keyboard.press('Enter');
  await expect(pile(page)).toHaveAttribute('data-state', target!);
  await expect(stops).toHaveCount(1);
  await button(page, 'Return to graph').focus();
  await page.keyboard.press('ArrowLeft');
  await expect(pile(page)).toHaveAttribute('data-state', start);
  await page.keyboard.press('ArrowRight');
  await expect(pile(page)).not.toHaveAttribute('data-state', start);
});

test('Space follows the focused path even when another path has the same target', async ({ page }) => {
  await open(page);
  await button(page, 'Show 3 draws').click();
  const path = pile(page).locator('.choice[data-path="ISO"]');
  await path.focus();
  const prior = await pile(page).locator('.choice[data-path="IS"]').getAttribute('data-target');
  await page.keyboard.press('Space');
  await expect(pile(page)).toHaveAttribute('data-state', 'KPKFR');
  await expect(button(page, 'Play')).toBeEnabled();
  await button(page, 'Back one piece').click();
  await expect(pile(page)).toHaveAttribute('data-state', prior!);
});

test('draw depth traces convergent paths without playing them and undo visits each intermediate board', async ({
  page,
}) => {
  await open(page);
  const choices = page.locator('.choice');
  const route = (path: string) => page.locator(`.choice[data-path="${path}"]`);
  await expect(button(page, 'Show 1 draw')).toHaveAttribute('aria-pressed', 'true');
  await button(page, 'Show 2 draws').click();
  await expect(choices).toHaveCount(7 + 42);
  const middle = await route('IO').getAttribute('data-target');
  await button(page, 'Show 3 draws').click();
  await expect(choices).toHaveCount(7 + 42 + 210);
  await expect(route('IOS')).toHaveAttribute('data-target', 'KPKFR');
  await expect(route('ISO')).toHaveAttribute('data-target', 'KPKFR');
  const landing = route('IOS').locator('rect[fill="transparent"]');
  await landing.hover();
  await expect(page.locator('.path-preview')).toContainText('I → O → S');
  await expect(page.locator('.path-preview')).toContainText('Also via I → S → O');
  await expect(route('ISO')).not.toHaveAttribute('data-muted', 'true');
  await expect(route('J')).toHaveAttribute('data-muted', 'true');
  await expect(pile(page)).toHaveAttribute('data-state', start);
  await expect(button(page, 'Play I')).toHaveAttribute('aria-pressed', 'true');
  await landing.click();
  await expect(pile(page)).toHaveAttribute('data-state', 'KPKFR');
  await expect(page.locator('.path-preview')).toHaveCount(0);
  await expect(choices).toHaveCount(4 + 12 + 24);
  await button(page, 'Show 1 draw').click();
  for (const id of [middle!, '297X', start]) {
    await button(page, 'Back one piece').click();
    await expect(pile(page)).toHaveAttribute('data-state', id);
  }
  await expect(button(page, 'Back one piece')).toBeDisabled();
});

test('depth changes supersede pending branches and never pause or reset playback', async ({
  page,
}) => {
  await open(page);
  const selector = (n: number) => button(page, `Show ${n} draw${n === 1 ? '' : 's'}`);
  await selector(3).click();
  await selector(2).click();
  await expect(page.locator('.choice')).toHaveCount(49);
  await button(page, 'Play').click();
  await expect(selector(2)).toHaveAttribute('aria-pressed', 'true');
  await expect(pile(page)).not.toHaveAttribute('data-state', start);
  for (const depth of [3, 1, 2]) {
    const before = await pile(page).getAttribute('data-state');
    await selector(depth).click();
    await expect(button(page, 'Pause')).toBeVisible();
    await expect(selector(depth)).toHaveAttribute('aria-pressed', 'true');
    await expect(pile(page)).toHaveAttribute('data-depth', String(depth));
    await expect(pile(page)).not.toHaveAttribute('data-state', before!);
    await expect
      .poll(() =>
        pile(page).evaluate((el) =>
          Math.max(
            ...Array.from(
              el.querySelectorAll('.choice'),
              (c) => c.getAttribute('data-path')!.length,
            ),
          ),
        ),
      )
      .toBe(depth);
  }
  await button(page, 'Pause').click();
  await expect(selector(2)).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('.focus')).toHaveAttribute('aria-busy', 'false');
});

test('a paused bag preview has the same emphasis as hovering its successor at every depth', async ({
  page,
}) => {
  await open(page);
  const choice = pile(page).locator('.choice[data-path=T]');
  const other = pile(page).locator('.choice[data-path=I]');
  const emphasis = async () => ({
    color: await choice.evaluate((el) => getComputedStyle(el).color),
    fill: await choice.locator('.cutout').evaluate((el) => getComputedStyle(el).fill),
    arrow: await choice.locator('.arrow').getAttribute('d'),
    other: await other.evaluate((el) => getComputedStyle(el).opacity),
  });
  for (const depth of [1, 2, 3]) {
    await button(page, depth === 1 ? 'Show 1 draw' : `Show ${depth} draws`).click();
    await expect(pile(page).locator('.choice')).toHaveCount([7, 49, 259][depth - 1]!);
    await hoverTarget(button(page, 'Play I'));
    await expect(other).toHaveAttribute('data-preview', 'true');
    const inactive = await emphasis();
    await hoverTarget(button(page, 'Play T'));
    await expect(choice).toHaveAttribute('data-preview', 'true');
    const fromBag = await emphasis();
    expect(fromBag.color).not.toBe(inactive.color);
    expect(fromBag.fill).not.toBe(inactive.fill);
    await expect(pile(page).locator('[aria-current=step]')).toHaveCount(0);
    await choice.locator('rect[fill=transparent]').hover();
    expect(await emphasis()).toEqual(fromBag);
  }
});

test('Interactive emphasizes only the live draw at every depth', async ({ page }) => {
  await open(page);
  // Inspect the same draw at all three depths, even on a busy runner. The next
  // test exercises real-time animation through a complete bag.
  await page.clock.install();
  await page.clock.pauseAt(new Date(Date.now() + 1000));
  const current = pile(page).locator('.choice[aria-current=step]');
  const letter = page.locator('.bag-name [aria-current=true]');
  const other = pile(page).locator('.choice[data-path=I]');
  for (const depth of [1, 2, 3]) {
    await button(page, depth === 1 ? 'Show 1 draw' : `Show ${depth} draws`).click();
    await expect(pile(page).locator('.choice')).toHaveCount([7, 49, 259][depth - 1]!);
    await hoverTarget(button(page, 'Play T'));
    await expect(current).toHaveCount(0);
    await expect(letter).toHaveCount(0);
    await button(page, 'Play').click();
    await expect(current).toHaveAttribute('data-path', 'T');
    await expect(letter).toHaveText('T');
    await expect(current).toHaveCSS('opacity', '1');
    await expect(other).not.toHaveCSS('opacity', '1');
    const background = await other.locator('.cutout').evaluate((el) => getComputedStyle(el).fill);
    await expect(current.locator('.cutout')).not.toHaveCSS('fill', background);
    await expect(
      page.locator('.outgoing [aria-current=step], .game [aria-current=step]'),
    ).toHaveCount(0);
    await button(page, 'Pause').click();
    await expect(current).toHaveCount(0);
    await expect(letter).toHaveCount(0);
    await expect(other).toHaveCSS('opacity', '1');
  }
});

test('fast animated playback paints every ring with the game board through a refill', async ({
  page,
}) => {
  await open(page);
  await button(page, 'Show 3 draws').click();
  await expect(page.locator('.choice')).toHaveCount(259);
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  for (let n = 0; n < 3; n++) await button(page, 'Speed up').click();
  const roots = await page.evaluate(async () => {
    const graph = document.querySelector<SVGSVGElement>('.neighborhood')!;
    const board = document.querySelector<HTMLCanvasElement>('#board')!;
    const roots: { id: string; counts: number[] }[] = [];
    const start = performance.now();
    document.querySelector<HTMLButtonElement>('[aria-label=Play]')!.click();
    while (roots.length < 9) {
      await new Promise(requestAnimationFrame);
      if (performance.now() - start > 15000) throw Error('playback stalled');
      const id = graph.dataset.state;
      if (!id || id !== board.dataset.state || graph.dataset.depth !== '3')
        throw Error('board and graph diverged');
      const piece = document.querySelector('.draw[aria-pressed=true]')?.textContent;
      const current = graph.querySelectorAll<SVGGElement>('.choice[aria-current=step]');
      const letter = document.querySelector('.bag-name [aria-current]')?.textContent?.trim();
      // A frame can arrive before React commits the Play click. The paused
      // board must have no highlight, and every frame after that must have one.
      if (document.querySelector('.player[data-playing=false]')) {
        if (roots.length || piece || letter || current.length)
          throw Error('unexpected paused frame');
        continue;
      }
      if (!piece || letter !== piece || current.length !== 1 || current[0]!.dataset.path !== piece)
        throw Error('the highlighted branch and the falling piece diverged');
      if (roots.at(-1)?.id === id) continue;
      const counts = [0, 0, 0];
      for (const choice of graph.querySelectorAll('.choice')) {
        const level = choice.getAttribute('data-path')!.length - 1;
        counts[level] = counts[level]! + 1;
      }
      roots.push({ id, counts });
    }
    document.querySelector<HTMLButtonElement>('[aria-label=Pause]')!.click();
    return roots;
  });
  for (const { id, counts } of roots) {
    let n = available(stateFromId(id)!.remaining).length;
    let width = 1;
    expect(counts).toEqual(
      [1, 2, 3].map(() => {
        width *= n;
        n = n === 1 ? 7 : n - 1;
        return width;
      }),
    );
  }
  expect(roots.some((r) => r.counts[0] === 1)).toBe(true);
  await expect(button(page, 'Show 3 draws')).toHaveAttribute('aria-pressed', 'true');
});

test('an indexed depth-three path crosses the refill and returns to its exact parent', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await openNetwork(page);
  const id = project({ remaining: first[5]!.remaining });
  await graph(page).locator(`[data-group="${id}"][data-class="4"] .hit`).click();
  await expect(page.locator('.choice')).toHaveCount(1);
  const root = await checkIndexedBoard(page);
  await button(page, 'Show 3 draws').click();
  await expect(page.locator('.choice')).toHaveCount(1 + 7 + 42);
  const code = first[6]!.piece + 'IJ';
  const path = page.locator(`[data-path="${code}"]`);
  const target = await path.getAttribute('data-target');
  await path.focus();
  await page.keyboard.press('Enter');
  await expect(pile(page)).toHaveAttribute('data-state', target!);
  expect(await checkIndexedBoard(page)).toBe(target);
  await expect(page.locator('.bag-name')).toHaveText('L O S T Z');
  await expect(marker(page)).toHaveAttribute('data-state', start);
  await button(page, 'Previous inspected position').click();
  await expect(pile(page)).toHaveAttribute('data-state', root);
  await expect(page.locator('.choice')).toHaveCount(50);
  // Only one draw is legal here. Starting this game must show the exact
  // refill we previewed, with three complete rings from the new full bag.
  const forced = page.locator(`[data-path="${first[6]!.piece}"]`);
  const refill = await forced.getAttribute('data-target');
  await button(page, 'Slow down').click();
  await button(page, 'Play').click();
  await expect(page.locator('.detail')).toHaveAttribute('data-live', 'true');
  await expect(pile(page)).toHaveAttribute('data-state', refill!);
  await button(page, 'Pause').click();
  await expect(button(page, 'Show 3 draws')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('.choice')).toHaveCount(259);
  expect(await checkIndexedBoard(page)).toBe(refill);
});

test('the current-board inspector plays a draw and follows undo', async ({ page, request }) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204, 'No local graph');
  const reads: string[] = [];
  page.on('request', (r) => {
    if (/\/atlas\/(layer-|pages)/.test(r.url())) reads.push(r.headers()['range'] ?? '');
  });
  await open(page);

  await expect(pile(page)).toHaveAttribute('data-state', start);
  await expect(page.locator('.choice')).toHaveCount(7);
  await expect.poll(() => reads.length).toBeGreaterThan(1);
  await page.locator('.choice[data-piece=I]').click();
  await expect(pile(page)).toHaveAttribute('data-state', '297X');
  await expect(page.locator('.choice')).toHaveCount(6);
  await button(page, 'Back one piece').click();
  await expect(pile(page)).toHaveAttribute('data-state', start);
  await page.keyboard.press('Escape');
  await expect(marker(page)).toBeVisible();
  expect(reads.every((r) => /^bytes=\d+-\d+$/.test(r))).toBe(true);
});

test('exploring another board leaves playback paused at the same marker', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204, 'No local graph');
  const document = await manifest.json();
  test.skip(!document.complete, 'Requires full graph');
  await open(page);
  const saved = await marker(page).getAttribute('data-state');

  const rank = page.getByRole('spinbutton', { name: 'Position in group' });
  await expect(rank).toHaveValue('1');
  const head = await checkIndexedBoard(page);
  await button(page, 'Next board in group').click();
  await expect(rank).toHaveValue('2');
  await expect(pile(page)).not.toHaveAttribute('data-state', head!);
  await checkIndexedBoard(page);
  await rank.fill('103');
  await rank.press('Enter');
  await expect(rank).toHaveValue('103');
  const branch = await checkIndexedBoard(page);
  await page.locator('.choice[data-piece=O]').click();
  await expect(page.locator('.choice')).toHaveCount(6);
  await checkIndexedBoard(page);
  await expect(button(page, 'Play O')).toBeDisabled();
  await button(page, 'Previous inspected position').click();
  await expect(pile(page)).toHaveAttribute('data-state', branch!);
  await checkIndexedBoard(page);
  await button(page, 'Network view').click();
  await expect(marker(page)).toHaveAttribute('data-state', saved!);
  await expect(page.locator('#board')).toHaveAttribute('data-state', saved!);
  await expect(button(page, 'Play')).toBeEnabled();
  await button(page, 'Interactive').click();
  await expect(pile(page)).toHaveAttribute('data-state', saved!);
  await expect(button(page, 'Previous inspected position')).toHaveCount(0);
});

test('a position strip selection updates the well and can become a playable starting board', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await open(page);
  await expect(graph(page).locator('[data-positions]')).toHaveCount(PARTITIONS);

  const rank = page.getByRole('spinbutton', { name: 'Position in group' });
  await expect(rank).toHaveValue('1');
  const strip = page.locator('.shelf canvas');
  const rect = (await strip.boundingBox())!;
  await strip.click({ position: { x: rect.width * 0.72, y: rect.height / 2 } });
  await expect(rank).toHaveValue(/^[2-9]$|^\d{2,}$/);
  const root = await checkIndexedBoard(page);
  await hoverTarget(button(page, 'Play L'));
  await expect(page.locator('#board')).toHaveAttribute('aria-label', /L at column/);
  expect(await checkIndexedBoard(page)).toBe(root);
  await nextSamples(page, BAG_ORDER.indexOf('T'));
  await button(page, 'Step forward').click();
  await expect(page.locator('.choice')).toHaveCount(6);
  const child = await checkIndexedBoard(page);
  await expect(button(page, 'Play T')).toBeDisabled();
  await expect(page.locator('.draw[data-last=true]')).toHaveText('T');
  await expect(page.locator('.draw[aria-pressed=true]')).toHaveCount(0);
  await button(page, 'Previous inspected position').click();
  await expect(pile(page)).toHaveAttribute('data-state', root);
  await expect(button(page, 'Play T')).toHaveAttribute('aria-pressed', 'true');
  await page.keyboard.press('t');
  await expect(pile(page)).toHaveAttribute('data-state', child);
  await checkIndexedBoard(page);
  // Inspect the new undo root before autoplay can add a piece. Worker
  // replies are real and the clock resumes before the next manual step.
  await page.clock.install();
  await page.clock.pauseAt(new Date(Date.now() + 1000));
  await button(page, 'Play').click();
  await expect(page.locator('.detail')).toHaveAttribute('data-live', 'true');
  await expect(marker(page)).toHaveAttribute('data-state', child);
  await button(page, 'Pause').click();
  await expect(button(page, 'Back one piece')).toBeDisabled();
  await page.clock.resume();
  await button(page, 'Step forward').click();
  await expect(page.locator('.choice')).toHaveCount(5);
  await checkIndexedBoard(page);
  await button(page, 'Back one piece').click();
  await expect(pile(page)).toHaveAttribute('data-state', child);
  await button(page, 'Restart').click();
  await expect(pile(page)).toHaveAttribute('data-state', start);
  expect(await checkIndexedBoard(page)).toBe(start);
  await expect(marker(page)).toHaveAttribute('data-state', start);
  await expect(button(page, 'Back one piece')).toBeDisabled();
});

test('a solid dot with one piece left reaches the same refill in the index and the player', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await openNetwork(page);
  await expect(graph(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
  const { remaining } = first[5]!;
  const id = project({ remaining });
  const group = graph(page).locator(`[data-group="${id}"][data-class="4"]`);
  await expect(group.locator('.dot')).toHaveCount(1);
  await hoverTarget(group.locator('.hit'));
  await expect(page.locator('.tip')).toContainText('Bag 1 · Draw 7 of 35');
  await expect(page.locator('.tip')).toContainText('distinct boards');
  await group.locator('.hit').click();
  await expect(page.locator('.detail')).toHaveAttribute('data-live', 'false');
  await expect(page.locator('.choice')).toHaveCount(1);
  const selected = await checkIndexedBoard(page);
  expect(stateFromId(selected)!.remaining).toBe(remaining);
  await button(page, 'Step forward').click();
  await expect(page.locator('.choice')).toHaveCount(7);
  const refill = await checkIndexedBoard(page);
  await page.keyboard.press('ArrowLeft');
  await expect(pile(page)).toHaveAttribute('data-state', selected);
  await button(page, 'Play').click();
  await expect(page.locator('.detail')).toHaveAttribute('data-live', 'true');
  await button(page, 'Pause').click();
  await expect(marker(page)).toHaveAttribute('data-state', selected);
  await button(page, 'Step forward').click();
  await expect(pile(page)).toHaveAttribute('data-state', refill);
  await checkIndexedBoard(page);
  await button(page, 'Back one piece').click();
  await expect(pile(page)).toHaveAttribute('data-state', selected);
  await expect(button(page, 'Back one piece')).toBeDisabled();
});

test('a slow lookup cannot flash the original game or commit an outdated selection', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await open(page);
  await expect(graph(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
  const board = page.locator('#board');
  const saved = (await board.getAttribute('data-state'))!;

  const rank = page.getByRole('spinbutton', { name: 'Position in group' });
  await expect(rank).toHaveValue('1');
  const firstBoard = await checkIndexedBoard(page);
  const picture = () => board.evaluate((el: HTMLCanvasElement) => el.toDataURL());
  const before = await picture();
  let release!: () => void;
  const blocked = new Promise<void>((resolve) => {
    release = resolve;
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
    await rank.fill('150000');
    await rank.press('Enter');
    await lookup;
    await expect(board).toHaveAttribute('aria-busy', 'true');
    await expect(button(page, 'Step forward')).toBeDisabled();
    await expect(button(page, 'Play')).toBeDisabled();
    await page.keyboard.press('i');
    await page.keyboard.press('ArrowRight');
    await expect(board).toHaveAttribute('data-state', firstBoard);
    await expect(pile(page)).toHaveAttribute('data-state', firstBoard);
    await expect(page.locator('.focus')).toHaveAttribute('inert', '');
    await expect(rank).toBeDisabled();
    await expect(rank).toHaveValue('1');
    expect(await picture()).toBe(before);
    await button(page, 'Previous inspected position').click();
    await expect(rank).toHaveValue('1');
    await expect(board).toHaveAttribute('aria-busy', 'false');
  } finally {
    release();
  }
  await button(page, 'Next board in group').click();
  await expect(rank).toHaveValue('2');
  await checkIndexedBoard(page);
  await button(page, 'Network view').click();
  await expect(board).toHaveAttribute('data-state', saved);
  await expect(page.locator('.detail')).toHaveCount(0);
});

test('a malformed page cannot replace the live game', async ({ page, request }) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204, 'No local graph');
  await page.route('**/atlas/pages', (route) => route.fulfill({ status: 200, body: 'bad' }));
  await open(page);

  await expect(page.getByText('Couldn’t read this part of the graph.')).toBeVisible();
  await expect(pile(page)).toHaveAttribute('data-state', start);
  await button(page, 'Network view').click();
  await expect(marker(page)).toHaveAttribute('data-state', start);
});

test('touch-sized layouts keep the game, graph, and camera on screen', async ({ page }) => {
  await open(page);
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

test('animated playback pauses, steps and restarts without leaving a trail', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.goto('/');
  await expect(marker(page)).toHaveCount(1);
  await button(page, 'Pause').click();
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

test('the overview accounts for every indexed position and draw', async ({ page, request }) => {
  const response = await request.get('/atlas/index.json');
  test.skip(response.status() === 204, 'No local graph');
  const manifest = await response.json();
  await openNetwork(page);
  await expect(graph(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
  const nodes = await graph(page)
    .locator('[data-positions]')
    .evaluateAll((nodes) =>
      nodes.reduce((n, e) => n + Number(e.getAttribute('data-positions')), 0),
    );
  const moves = await page
    .locator('.relations [data-moves]')
    .evaluateAll((paths) => paths.reduce((n, e) => n + Number(e.getAttribute('data-moves')), 0));
  expect(nodes).toBe(manifest.nodes);
  expect(moves).toBe(manifest.edges);
  if (manifest.complete) {
    await hoverTarget(button(page, 'About Tetris Atlas'));
    await expect(page.getByRole('dialog', { name: 'About Tetris Atlas' })).toContainText(
      nodes.toLocaleString('en-US'),
    );
  }
});

test('open the largest group and reach its last page with bounded reads', async ({
  page,
  request,
}) => {
  const response = await request.get('/atlas/index.json');
  test.skip(response.status() === 204, 'No local graph');
  const { runs } = (await response.json()) as { runs: number[][] };
  const groups = new Map<number, number>();
  for (const record of runs) {
    const group = record[0]!;
    groups.set(group, (groups.get(group) ?? 0) + record[3]!);
  }
  const [group, count] = [...groups].sort((a, b) => b[1] - a[1])[0]!;
  test.skip(count < 2048, 'Small preview');
  await openNetwork(page);

  await button(page, 'Inspect current board').waitFor();
  const reads: number[] = [];
  page.on('response', (r) => {
    if (/\/atlas\/(layer-|pages)/.test(r.url())) reads.push(Number(r.headers()['content-length']));
  });
  const firstPartition = group;
  const dot = graph(page).locator(`[data-node="${firstPartition}"] .hit`);
  const rect = await dot.boundingBox();
  if (!rect) throw new Error('group has no coordinates');
  await page.mouse.move(rect.x + rect.width / 2, rect.y + rect.height / 2);
  await page.mouse.wheel(0, -2000);
  await expect(page.locator('.detail')).toHaveAttribute('data-group', String(group));
  const rank = page.getByRole('spinbutton', { name: 'Position in group' });
  await expect(rank).toHaveValue('1');
  await rank.fill(String(count));
  await rank.press('Enter');
  await expect(button(page, 'Next board in group')).toBeDisabled();
  await expect(rank).toHaveValue(String(count));
  await expect(button(page, 'Next page')).toBeDisabled();
  await expect(button(page, 'Previous page')).toBeEnabled();
  await button(page, 'Previous board in group').click();
  await expect(rank).toHaveValue(String(count - 1));
  expect(reads.length).toBeGreaterThanOrEqual(3);
  expect(reads.length).toBeLessThan(10);
  expect(Math.max(...reads)).toBeLessThanOrEqual(1024 * 1024);
  await button(page, 'Return to the whole network').click();
  await expect(page.locator('.detail')).toHaveCount(0);
  await expect(marker(page)).toHaveAttribute('data-state', start);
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

test('Shift-click follows a real arrow in inspection without committing it', async ({
  page,
  request,
}) => {
  const response = await request.get('/atlas/index.json');
  test.skip(response.status() === 204, 'No local graph');
  const { runs } = await response.json();
  test.skip(runs.length <= 1, 'One layer preview');
  await openNetwork(page);

  await expect(graph(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
  await page.locator('.outgoing [data-piece=I] circle').click({ modifiers: ['Shift'] });
  await expect(pile(page)).toHaveAttribute('data-state', '297X');
  await checkIndexedBoard(page);
  await expect(page.locator('.detail')).toHaveAttribute('data-live', 'false');
  await expect(button(page, 'Show current board')).toHaveCount(0);
  await button(page, 'Network view').click();
  await expect(marker(page)).toHaveAttribute('data-state', start);
  await button(page, 'Interactive').click();
  await expect(pile(page)).toHaveAttribute('data-state', start);
  await checkIndexedBoard(page);
  await button(page, 'Network view').click();
  await expect(marker(page)).toHaveAttribute('data-state', start);
});

test('tap a colored destination and return from inspection on a narrow screen', async ({
  browser,
  browserName,
  request,
}) => {
  test.skip(browserName === 'firefox', 'Playwright does not emulate mobile Firefox');
  const page = await browser.newPage({
    hasTouch: true,
    isMobile: true,
    reducedMotion: 'reduce',
    viewport: { width: 390, height: 844 },
  });
  try {
    await blockMailLinks(page);
    const response = await request.get('/atlas/index.json');
    await open(page);
    const complete = response.status() !== 204 && (await response.json()).complete;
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
    if (complete) {
      await button(page, 'Play').tap();
      await button(page, 'Pause to browse').tap();
      await expect(button(page, 'Play')).toBeEnabled();
      await expect(page.locator('#ordinal:enabled')).toHaveValue(/^\d+$/);
      await expect(page.locator('#ordinal')).not.toBeFocused();
      await nextSamples(page, 0);
    }
    await button(page, 'Random').tap();
    if (complete) await expect(page.locator('.bag-name')).toHaveText('O');
    await button(page, 'Restart').tap();
    await expect(pile(page)).toHaveAttribute('data-state', start);
    await button(page, 'Network view').tap();
    for (const [width, height] of [
      [320, 568],
      [375, 667],
      [568, 320],
      [390, 844],
    ] as const) {
      await page.setViewportSize({ width, height });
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
    await expect(page.locator('.class-set:hover .spoke text')).toHaveText(Array(7).fill('4'));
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
    if (response.status() !== 204) {
      await button(page, 'Fit whole graph').tap();
      await graph(page).locator('[data-group="126"][data-class="0"] .hit').tap();
      await expect(page.locator('.detail')).toBeVisible();
      await expect(page.locator('.choice')).toHaveCount(7);
      await checkIndexedBoard(page);
      const id = await pile(page).getAttribute('data-state');
      await button(page, 'How to browse positions').tap();
      await expect(page.getByRole('dialog')).toContainText('purple dot');
      await page.locator('h1').tap();
      await expect(page.getByRole('dialog')).toHaveCount(0);
      await expect(pile(page)).toHaveAttribute('data-state', id!);
      const rank = page.getByRole('spinbutton', { name: 'Position in group' });
      if (complete) {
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
      }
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
    await expect(page.getByRole('alert')).toHaveCount(0);
  } finally {
    await page.close();
  }
});

test('autoplay keeps the position browser visible without fetching or selecting boards', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204, 'No local graph');

  const reads: string[] = [];
  page.on('request', (r) => {
    if (/\/atlas\/(pages|layer-)/.test(r.url())) reads.push(r.url());
  });
  await open(page);
  await expect(page.locator('#ordinal:enabled')).toHaveValue('1');
  await expect.poll(() => reads.length).toBeGreaterThan(1);
  const browser = page.getByRole('region', { name: 'Position browser' });
  const diagram = page.locator('.focus');
  const layout = async () =>
    Promise.all([
      browser.boundingBox(),
      diagram.boundingBox(),
      browser.locator('canvas').boundingBox(),
    ]);
  const initial = await layout();
  for (let n = 0; n < 3; n++) await button(page, 'Speed up').click();
  const prior = reads.length;
  await button(page, 'Play').click();
  await expect.poll(() => page.locator('.choice').count(), { intervals: [30] }).toBe(4);
  await expect(browser).toBeVisible();
  const browse = button(page, 'Pause to browse');
  await expect(browse).toBeEnabled();
  await expect(browser.locator('.strip')).toHaveAttribute('inert', '');
  await expect(browser.locator('.position-tools')).toHaveAttribute('inert', '');
  await expect(browser.locator('.find-state')).toBeVisible();
  await expect(browser.locator('#ordinal')).toHaveCount(0);
  await expect(button(page, 'Next board in group')).toHaveCount(0);
  await expect(button(page, 'Previous board in group')).toHaveCount(0);
  expect(await layout()).toEqual(initial);
  const dots = browser.locator('canvas');
  await expect(dots).toBeVisible();
  const box = (await dots.boundingBox())!;
  await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
  await expect(browser.locator('.hover-board')).toHaveCount(0);
  await expect(button(page, 'Pause')).toBeVisible();
  await browse.hover();
  await expect(page.getByRole('tooltip')).toHaveText('Pause on the current board · Space');
  expect(reads).toHaveLength(prior);
  await browse.click();
  await expect(button(page, 'Play')).toBeEnabled();
  await expect.poll(() => reads.length).toBeGreaterThan(prior);
  await expect(browse).toHaveCount(0);
  await expect(page.getByRole('tooltip')).toHaveCount(0);
  await expect(browser.locator('#ordinal:enabled')).toHaveValue(/^\d+$/);
  await expect(button(page, 'Find by State ID')).toBeEnabled();
  await expect(browser.locator('.strip')).not.toHaveAttribute('inert', '');
  expect(await layout()).toEqual(initial);
  await expect(pile(page)).toHaveAttribute(
    'data-state',
    (await marker(page).getAttribute('data-state'))!,
  );
});

test('the muted position browser explains itself on first load and restores the paused page', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.goto('/');
  const browser = page.getByRole('region', { name: 'Position browser' });
  await expect(browser.getByText('Pause to browse')).toBeVisible();
  await expect(button(page, 'Pause')).toBeVisible();
  await button(page, 'How to browse positions').click();
  await expect(page.getByRole('dialog')).toContainText('Pause to browse');
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  const frame = await browser.boundingBox();
  const browse = button(page, 'Pause to browse');
  await browse.press('Enter');
  await expect(button(page, 'Play')).toBeEnabled();
  const rank = browser.getByRole('spinbutton', { name: 'Position in group' });
  await expect(rank).toHaveValue(/^\d+$/);
  expect(await browser.boundingBox()).toEqual(frame);
  const current = Number(await rank.inputValue()) - 1;
  const canvas = browser.locator('canvas');
  const first = Number(await canvas.getAttribute('data-first'));
  const count = Number(await canvas.getAttribute('data-count'));
  expect(first).toBeLessThanOrEqual(current);
  expect(current).toBeLessThan(first + count);
  await canvas.hover();
  await expect(page.locator('.hover-board')).toBeVisible();
  await button(page, 'Play').click();
  await expect(browse).toBeEnabled();
  await expect(page.locator('.hover-board')).toHaveCount(0);
  await browse.press('Space');
  await expect(rank).toHaveValue(/^\d+$/);
  await expect(button(page, 'Play')).toBeEnabled();
  await button(page, 'Restart').click();
  await expect(rank).toHaveValue('1');
  await expect(canvas).toHaveAttribute('data-first', '0');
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

test('a piece that disappears in a clear still has four visible landing cells before play', async ({
  page,
}) => {
  await open(page);
  await page.keyboard.press('L');
  await expect(pile(page)).not.toHaveAttribute('data-state', start);
  await page.keyboard.press('J');
  await expect(pile(page)).toHaveAttribute('data-state', '4MH4Z');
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
  await expect(pile(page)).toHaveAttribute('data-state', '280X');
  expect(await checkIndexedBoard(page)).toBe('280X');
  await expect(page.locator('.center-board [data-clear-row]')).toHaveCount(0);
});

test('indexed previews show every clearing row, including nonadjacent ones, before settling', async ({
  page,
  request,
}) => {
  const response = await request.get('/atlas/index.json');
  test.skip(response.status() === 204 || !(await response.json()).complete, 'Requires full graph');
  await open(page);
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
    await expect(pile(page)).toHaveAttribute('data-state', from);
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
    await expect(pile(page)).toHaveAttribute('data-state', to);
    expect(await checkIndexedBoard(page)).toBe(to);
  }
});

test('Interactive keeps the exact board and outgoing draws through a refill', async ({ page }) => {
  await open(page);
  for (const [i, row] of first.entries()) {
    await expect(page.locator('.choice')).toHaveCount(7 - i);
    const choice = page.locator(`.choice[data-piece="${row.piece}"]`);
    await expect(choice).toHaveAccessibleName(
      `Play ${row.piece}, column ${row.column}, ${row.degrees} degrees`,
    );
    await choice.locator('rect[fill="transparent"]').click();
    const id = stateId({ board: Uint32Array.from(row.columns), remaining: row.remaining });
    await expect(pile(page)).toHaveAttribute('data-state', id);
    expect(await checkIndexedBoard(page)).toBe(id);
  }
  await expect(page.locator('.choice')).toHaveCount(7);
  await expect(page.locator('.bag-name')).toHaveText('I J L O S T Z');
});

test('the header and favicon use each actual piece once in one gapless mark', async ({ page }) => {
  await open(page);
  const icon = await page.locator('header img').getAttribute('src');
  expect(icon).toMatch(/^data:image\/svg\+xml/);
  await expect(page.locator('link[rel=icon]')).toHaveAttribute('href', icon!);
  const parts = await page.locator('header img').evaluate(async (el: HTMLImageElement) => {
    await el.decode();
    const svg = await (await fetch(el.src)).text();
    const drawing = new DOMParser().parseFromString(svg, 'image/svg+xml');
    const ctx = document.createElement('canvas').getContext('2d')!;
    return Array.from(drawing.querySelectorAll('path'), (p) => {
      const path = new Path2D(p.getAttribute('d')!);
      const cells: number[] = [];
      for (let row = 0; row < 6; row++) {
        for (let x = 0; x < 7; x++) {
          if (ctx.isPointInPath(path, x + 0.5, row + 0.5)) cells.push(row * 7 + x);
        }
      }
      return { piece: p.id, color: p.getAttribute('fill'), cells };
    });
  });
  expect(parts.map(({ piece }) => piece).sort()).toEqual(BAG_ORDER);
  expect(new Set(parts.flatMap(({ cells }) => cells)).size).toBe(28);
  for (const piece of BAG_ORDER) {
    const part = parts.find((p) => p.piece === piece)!;
    expect(part.color).toBe(PIECE_COLOR[piece]);
    expect(part.cells).toHaveLength(4);
    const x = Math.min(...part.cells.map((cell) => cell % 7));
    const offset = Math.floor(part.cells[0]! / 7) * 7 + x;
    const expected = ROTATIONS.map((rotation) =>
      shape(piece, rotation)
        .flatMap((bits, col) =>
          [0, 1, 2, 3].flatMap((row) =>
            (bits >>> (31 - row)) & 1 ? [offset + row * 7 + col] : [],
          ),
        )
        .sort((a, b) => a - b),
    );
    expect(expected).toContainEqual(part.cells);
  }
});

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
  await open(page);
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
  await open(page);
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

test('button hints follow hover and keyboard focus without blocking the controls', async ({
  page,
}) => {
  await openNetwork(page);
  const tip = page.getByRole('tooltip');
  for (const name of ['Inspect current board', 'Zoom out', 'Zoom in', 'Fit whole graph']) {
    await button(page, name).hover();
    await expect(tip).toHaveText(name);
    await expect(tip).toBeInViewport({ ratio: 0.99 });
  }
  await button(page, 'Speed up').hover();
  await expect(tip).toContainText('Speed up');
  await button(page, 'Speed up').click();
  await expect(page.locator('output')).toHaveText('2×');
  await expect(tip).toHaveCount(0);
  await button(page, 'Inspect current board').click();
  // Use the keyboard, then focus the same control regardless of the browser's tab order.
  await page.mouse.move(0, 0);
  await page.keyboard.press('Tab');
  await button(page, 'Zoom out').focus();
  await expect(button(page, 'Zoom out')).toBeFocused();
  await expect(tip).toHaveText('Zoom out');
  await page.keyboard.press('Escape');
  await expect(tip).toHaveCount(0);
  await expect(pile(page)).toBeVisible();
});

test('choosing a successor highlights its board without outlining the arrow', async ({ page }) => {
  await open(page);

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
  await page.keyboard.press('Tab');
  await page.keyboard.press('Shift+Tab');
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

test('game actions and help buttons explain their context', async ({ page, request }) => {
  await open(page);
  await expect(page.locator('.controls')).toContainText('Bag state');
  await expect(page.locator('.transport')).toContainText('Playback');
  await expect(page.locator('.new-game')).toContainText('Restart');
  await button(page, 'How to read the bag').focus();
  const bagHelp = page.getByRole('dialog', { name: 'How to read the bag' });
  await expect(bagHelp).toContainText('Faded pieces');
  await expect(bagHelp).toContainText('Click a piece to play it.');
  await expect(bagHelp).not.toContainText(/After a step|press its letter|Atlas chooses/);
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  for (const [name, hint] of [
    ['Restart', 'empty board'],
    ['Random', 'random'],
  ] as const) {
    await hoverTarget(button(page, name));
    await expect(page.getByRole('tooltip')).toContainText(hint);
  }

  await hoverTarget(button(page, 'What is a cell class?'));
  await expect(page.getByRole('dialog')).toContainText('remainder');
  await expect(page.getByRole('dialog')).toContainText('skip the other four');
  await page.keyboard.press('Escape');

  if ((await request.get('/atlas/index.json')).status() !== 204) {
    const browser = page.getByRole('region', { name: 'Position browser' });
    await expect(browser).toBeVisible();
    await hoverTarget(button(page, 'How to browse positions'));
    await expect(page.getByRole('dialog')).toContainText('purple dot');
    await expect(page.getByRole('dialog')).toContainText('pages of 200 boards');
    await page.keyboard.press('Escape');
    await expect(page.getByRole('dialog')).toHaveCount(0);
    await expect(browser).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(marker(page)).toBeVisible();
  }
});

test('each position detail explains its meaning without changing the board or leaving Interactive', async ({
  page,
}) => {
  await open(page);

  const id = (await pile(page).getAttribute('data-state'))!;
  const dialog = page.getByRole('dialog');
  const details = page.getByRole('group', { name: 'Position details' });
  await expect(details.locator('.help')).toHaveCount(3);
  for (const [label, explanation] of [
    ['What is the remaining bag?', 'all seven are available again'],
    ['What is a state ID?', 'different bags'],
    ['What is a cell class?', 'skip the other four'],
  ] as const) {
    const help = details.getByRole('button', { name: label });
    await hoverTarget(help);
    await expect(dialog).toContainText(explanation);
    if (label === 'What is a state ID?') {
      await expect(dialog.locator('code')).toHaveText('base32((pack(board) << 7n) | bag)');
      await expect(dialog).not.toContainText('Select the ID to copy it.');
    }
    await expect(dialog).toBeInViewport({ ratio: 0.99 });
    await page.keyboard.press('Escape');
    await expect(dialog).toHaveCount(0);
    await expect(pile(page)).toHaveAttribute('data-state', id);
    await expect(page.locator('#board')).toHaveAttribute('data-state', id);
  }
  await page.mouse.move(0, 0);
  await page.keyboard.press('Tab');
  await page.locator('.game-id .help').focus();
  // A previously focused popover may still be finishing its exit.
  await expect(page.getByRole('dialog', { name: 'What is a state ID?' })).toBeVisible();
  await expect(dialog.locator('code')).toHaveText('base32((pack(board) << 7n) | bag)');
  await expect(dialog).toHaveCount(1);
  await expect(dialog).toContainText('An empty board with a full bag is 3Z.');
  await expect(dialog).not.toContainText('Select the ID to copy it.');
  await page.keyboard.press('Escape');
  await expect(dialog).toHaveCount(0);
  await expect(pile(page)).toHaveAttribute('data-state', id);
});

test('cell class stays anchored through 28 → 8 → 28 in Interactive', async ({ page, request }) => {
  const response = await request.get('/atlas/index.json');
  test.skip(response.status() === 204 || !(await response.json()).complete, 'Requires full graph');
  await open(page);
  await expect(graph(page).locator('[data-positions]')).toHaveCount(PARTITIONS);

  const rank = page.getByRole('spinbutton', { name: 'Position in group' });
  await button(page, 'Network view').click();
  await graph(page).locator('[data-group="126"][data-class="8"] .hit').click();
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
});

test('game and position details share the same label and value typography', async ({ page }) => {
  await open(page);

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

test('the full State ID label and a long game ID fit one row without shifting the heading', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await openNetwork(page);
  await expect(graph(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
  await graph(page).locator('[data-group="2"][data-class="6"] .hit').click();
  const rank = page.getByRole('spinbutton', { name: 'Position in group' });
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
});

test('short and narrow screens keep the camera, current board and arrow tips visible', async ({
  page,
}) => {
  await open(page);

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

test('the position strip stays centered on the diagram and clear of the camera', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await open(page);

  const strip = page.locator('.shelf canvas');
  await expect(strip).toBeVisible();
  for (const [width, height] of [
    [1512, 982],
    [1330, 820],
    [1119, 659],
    [535, 350],
    [568, 320],
    [390, 844],
    [320, 568],
  ] as const) {
    await page.setViewportSize({ width, height });
    await expect
      .poll(() =>
        strip.evaluate((canvas) => {
          const rect = (selector: string) =>
            document.querySelector(selector)!.getBoundingClientRect();
          const center = (box: DOMRect) => box.left + box.width / 2;
          const browser = rect('.collection');
          const camera = rect('.camera');
          const title = rect('.collection-heading .control-label');
          const previous = rect('.strip button:first-child');
          const next = rect('.strip button:last-child');
          const search = rect('.find-state');
          return (
            Math.abs(center(canvas.getBoundingClientRect()) - center(rect('.focus'))) < 0.5 &&
            Math.abs(center(rect('.address')) - center(rect('.focus'))) < 0.5 &&
            (browser.right <= camera.left || browser.bottom <= camera.top) &&
            Math.abs(center(title) - center(previous)) < 0.5 &&
            Math.abs(center(search) - center(next)) < 0.5 &&
            title.right <= rect('.address').left &&
            rect('.address').right <= search.left &&
            previous.right <= canvas.getBoundingClientRect().left &&
            canvas.getBoundingClientRect().right <= next.left &&
            previous.left >= browser.left - 1 &&
            next.right <= browser.right + 1 &&
            [previous, next, search].every((box) => box.width >= 24 && box.height >= 24)
          );
        }),
      )
      .toBe(true);
  }
  await expect(button(page, 'Zoom into positions')).toHaveCount(0);
  await expect(button(page, 'Zoom out of positions')).toHaveCount(0);
  await button(page, 'Next board in group').hover();
  await expect(page.getByRole('tooltip')).toHaveText('Next position · +1');
  await button(page, 'Next page').hover();
  await expect(page.getByRole('tooltip')).toHaveText('Next page · 201–400');
});

test('position previews start without a timer and discard an older read', async ({
  page,
  request,
}) => {
  const manifest = await request.get('/atlas/index.json');
  test.skip(manifest.status() === 204 || !(await manifest.json()).complete, 'Requires full graph');
  await open(page);
  await expect(graph(page).locator('[data-positions]')).toHaveCount(PARTITIONS);

  await expect(page.locator('#ordinal')).toHaveValue('1');
  const strip = page.locator('.shelf canvas');
  const facts = page.locator('.hover-board .state-facts');
  const { width, height } = (await strip.boundingBox())!;
  // The first page straddles two archive layers. Position 1 is already
  // loaded, while the next records in this class first appear at depth 35.
  const first = { x: width / 100, y: height / 8 };
  await strip.hover({ position: first });
  await expect(facts).toHaveAttribute('data-state-id', '3Z');

  let release!: () => void;
  const blocked = new Promise<void>((resolve) => {
    release = resolve;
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
    await strip.hover({ position: { x: width * 0.76, y: height / 2 } });
    await lookup;
    await expect(facts).toHaveCount(0);
    // Prevent a delayed preview from passing just because the browser waited for it.
    await page.clock.install();
    await page.clock.pauseAt(new Date(Date.now() + 1000));
    await strip.evaluate((canvas, point) => {
      const r = canvas.getBoundingClientRect();
      canvas.dispatchEvent(
        new PointerEvent('pointermove', {
          bubbles: true,
          pointerType: 'mouse',
          clientX: r.left + point.x,
          clientY: r.top + point.y,
        }),
      );
    }, first);
    await expect(facts).toHaveAttribute('data-state-id', '3Z');
  } finally {
    release();
    await page.clock.resume();
  }
  await page.unrouteAll({ behavior: 'wait' });
  await expect(facts).toHaveAttribute('data-state-id', '3Z');
  await expect(page.locator('#ordinal')).toHaveValue('1');
  await page.mouse.move(0, 0);
  await expect(page.locator('.hover-board')).toHaveCount(0);
});

test('fast playback keeps board headings fixed and controls steady', async ({ page }) => {
  await open(page);
  await expect(pile(page)).toBeVisible();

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
