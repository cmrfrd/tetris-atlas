import { checkGraphInventory } from '../../server/graph/inventory';
import { preview } from '../../server/preview';
import { RELEASE } from '../../server/site';
import { buildViewer, GRAPH_BUDGET } from '../../server/viewer';

/** Rebuild only the viewer, then serve it alongside a link to the
 * packaged graph. Keep the temporary directory out of Wrangler's release. */
export default async function setup() {
  await checkGraphInventory(`${RELEASE}/atlas`, GRAPH_BUDGET, 'reuse');
  const directory = `${RELEASE}.viewer-${crypto.randomUUID()}`;
  let runtime: Awaited<ReturnType<typeof preview>> | undefined;
  async function cleanup() {
    try {
      await runtime?.dispose();
    } finally {
      await Bun.$`rm -rf ${directory}`;
    }
  }
  try {
    await buildViewer(directory);
    await Bun.$`ln -s ${RELEASE}/atlas ${directory}/atlas`;
    runtime = await preview({ directory });
    Bun.env.PLAYWRIGHT_TEST_BASE_URL = (await runtime.ready).origin;
    return cleanup;
  } catch (error) {
    await cleanup();
    throw error;
  }
}
