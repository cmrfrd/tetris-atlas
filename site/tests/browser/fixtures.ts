import { expect, test as base, type Page } from '@playwright/test';

export const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true });
export const enabledPosition = (page: Page) => page.locator('#ordinal:enabled');
export const positionInput = (page: Page) =>
  page.getByRole('spinbutton', { name: 'Position in group' });

// Inspect the request the viewer made, after its controls are ready. Waiting
// for a response before navigation would count page startup against the request.
export async function indexResponse(page: Page) {
  const requests = await page.requests();
  const index = requests.find((r) => new URL(r.url()).pathname === '/atlas/index.json');
  const response = await index?.response();
  if (!response) throw new Error('The viewer received no position index response');
  return response;
}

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
function blockMailLinks() {
  function cancelMail(event: MouseEvent) {
    const link = event.target instanceof Element && event.target.closest('a');
    if (link && link.protocol === 'mailto:') event.preventDefault();
  }
  window.addEventListener('click', cancelMail, true);
  window.addEventListener('auxclick', cancelMail, true);
}

export const test = base.extend({
  context: async ({ context }, use, info) => {
    // Cover every tab, including ones opened after the first navigation.
    await context.addInitScript(blockMailLinks);
    context.on('weberror', (event) => {
      throw event.error();
    });
    await use(context);
    if (info.status === 'passed') {
      for (const page of context.pages()) await expect(page.getByRole('alert')).toHaveCount(0);
    }
  },
});
