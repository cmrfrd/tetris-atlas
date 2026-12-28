import { test as base, type Page } from '@playwright/test';

// A browser's network estimate can change while the suite runs. Pin it
// only for tests that explicitly exercise a prefetch decision.
export async function setConnection(
  page: Page,
  connection = { saveData: false, effectiveType: '4g' },
) {
  await page.addInitScript((value) => {
    Object.defineProperty(navigator, 'connection', { value });
  }, connection);
}

// Subscribe before the gesture. A small local response may have finished
// by the time Playwright returns from the hover or key press.
export function waitForLayer(page: Page, path = /^\/atlas\/layer-.*\.bin$/) {
  return page.waitForEvent('requestfinished', {
    predicate: (request) => path.test(new URL(request.url()).pathname),
    timeout: 10_000,
  });
}

// External protocols can reach the host OS without making a network request.
// Install this before navigation, including for links added by a later render.
export async function blockMailLinks(page: Page) {
  await page.addInitScript(() => {
    function cancelMail(event: MouseEvent) {
      const link = event.target instanceof Element && event.target.closest('a');
      if (link && link.protocol === 'mailto:') event.preventDefault();
    }
    window.addEventListener('click', cancelMail, true);
    window.addEventListener('auxclick', cancelMail, true);
  });
}

export const test = base.extend({
  page: async ({ page }, use) => {
    await blockMailLinks(page);
    await use(page);
  },
});
