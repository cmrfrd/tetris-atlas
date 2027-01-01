import { expect } from '@playwright/test';
import { button, test } from '../fixtures';
import { BAG_ORDER, ROTATIONS, shape } from '../../../src/engine/pieces';
import { PIECE_COLOR } from '../../../src/ui/tokens';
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

test('the author credit fits beside or below the title without covering header controls', async ({
  page,
}) => {
  await openExplorer(page);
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
  context,
}) => {
  await openExplorer(page);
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
  const other = await context.newPage();
  await openExplorer(other);
  for (const link of [report, other.getByRole('link', { name: 'Report a bug' })]) {
    const blocked = await link.locator('svg').evaluate((icon) =>
      ['click', 'auxclick'].map((type) => {
        const event = new Event(type, { bubbles: true, cancelable: true });
        icon.dispatchEvent(event);
        return event.defaultPrevented;
      }),
    );
    expect(blocked).toEqual([true, true]);
  }
  await other.close();
  await hoverTarget(report);
  await expect(tip).toHaveText('Report a bug');
  await page.mouse.move(0, 0);
  await page.keyboard.press('Tab');
  await report.focus();
  await expect(report).toBeFocused();
  await expect(tip).toHaveText('Report a bug');
  await report.blur();
  await expect(button(page, 'Play')).toBeVisible();
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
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
  await openExplorer(page);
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
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
});

test('the header and favicon use each actual piece once in one gapless mark', async ({ page }) => {
  await openExplorer(page);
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
  await expect(neighborhood(page)).toBeVisible();
});

test('game actions and help buttons explain their context', async ({ page, browserName }) => {
  await openExplorer(page);
  await expect(page.locator('.controls')).toContainText('Bag state');
  await expect(page.locator('.transport')).toContainText('Playback');
  await expect(page.locator('.new-game')).toContainText('Restart');
  await button(page, 'Copy game state ID').focus();
  await page.keyboard.press(await tabKey(page, browserName));
  await expect(button(page, 'How to read the bag')).toBeFocused();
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

  if (!standalone) {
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
  await openExplorer(page);

  const id = (await neighborhood(page).getAttribute('data-state'))!;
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
    await expect(neighborhood(page)).toHaveAttribute('data-state', id);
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
  await expect(neighborhood(page)).toHaveAttribute('data-state', id);
});

test('Tab leaves a keyboard-opened help popup and Shift+Tab returns to its trigger', async ({
  page,
  browserName,
}) => {
  await openExplorer(page);
  const tab = await tabKey(page, browserName);
  const help = button(page, 'What is draw depth?');
  const popup = page.getByRole('dialog', { name: 'What is draw depth?' });
  await page.keyboard.press(tab);
  await help.focus();
  await expect(popup).toBeVisible();
  await page.keyboard.press(tab);
  await expect(button(page, 'Show 1 draw')).toBeFocused();
  await expect(popup).toHaveCount(0);
  await page.keyboard.press('Shift+' + tab);
  await expect(help).toBeFocused();
  await expect(popup).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(popup).toHaveCount(0);
  await expect(help).toBeFocused();
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
});

test('About links stay keyboard-accessible through the last link and release focus on Tab', async ({
  page,
  browserName,
}) => {
  await openExplorer(page);
  const tab = await tabKey(page, browserName);
  await page.keyboard.press(tab);
  await button(page, 'About Tetris Atlas').focus();
  const popup = page.getByRole('dialog', { name: 'About Tetris Atlas' });
  await expect(popup).toBeVisible();
  const links = popup.getByRole('link');
  await expect(links).toHaveCount(4);
  for (const link of await links.all()) {
    await page.keyboard.press(tab);
    await expect(link).toBeFocused();
  }
  await page.keyboard.press(tab);
  await expect(popup).toHaveCount(0);
  await expect(page.locator('.game-id .help')).toBeFocused();
  await page.keyboard.press('Escape');

  const about = button(page, 'About Tetris Atlas');
  await about.focus();
  await expect(popup).toBeVisible();
  await page.keyboard.press(tab);
  await expect(links.first()).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(popup).toHaveCount(0);
  await expect(about).toBeFocused();
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
});
