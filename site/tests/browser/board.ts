import { expect, type Page } from '@playwright/test';
import { available } from '../../src/engine/pieces';
import { stateFromId } from '../../src/engine/state-id';

/** Read the actual paint, ignoring the translucent landing preview and
 * the four spawn rows. The archive permits at most twelve occupied rows. */
export async function checkIndexedBoard(page: Page) {
  const board = page.locator('#board');
  const id = (await page.locator('.neighborhood').getAttribute('data-state'))!;
  await expect(board).toHaveAttribute('data-state', id);
  const { board: columns, remaining } = stateFromId(id)!;
  const drawn = await board.evaluate((el: HTMLCanvasElement) => {
    const cell = el.width / 10;
    const ctx = el.getContext('2d')!;
    const pixels = ctx.getImageData(0, 0, el.width, el.height).data;
    return Array.from({ length: 10 }, (_, x) => {
      let bits = 0;
      for (let row = 0; row < 16; row++) {
        const index = Math.floor((19.5 - row) * cell) * el.width + Math.floor((x + 0.5) * cell);
        if (pixels[4 * index + 3]! > 200) bits |= 1 << row;
      }
      return bits;
    });
  });
  expect(drawn).toEqual(Array.from(columns));
  await expect(page.locator('.game-id .id-digits')).toHaveText(id);
  const enabled = await page.locator('.draw:enabled').allTextContents();
  expect(enabled).toEqual(available(remaining));
  return id;
}
