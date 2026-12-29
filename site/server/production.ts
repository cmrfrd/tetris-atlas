import { lstatSync, readdirSync } from 'fs';
import { checkGraphInventory } from './graph/inventory';
import { packageGraph } from './graph/package';
import { graphRoot } from './graph/source';
import { ARTIFACTS, RELEASE } from './site';
import { buildViewer, GRAPH_BUDGET, VIEWER_FILES } from './viewer';

/** Only replace a generated release. Reject links, hidden files and unrelated data. */
async function existingRelease(output: string) {
  if (!output.startsWith(ARTIFACTS) || !/^[\w-]+$/.test(output.slice(ARTIFACTS.length)))
    throw new Error('Use a dedicated production directory under artifacts/explorer');
  const release = lstatSync(output, { throwIfNoEntry: false });
  if (!release) return false;
  if (release.isSymbolicLink()) throw new Error('Refusing to replace a linked release');
  if (!release.isDirectory()) throw new Error(`Unrecognized release at ${output}`);

  const owned = new Set([...VIEWER_FILES, '_headers']);
  for (const entry of readdirSync(output, { withFileTypes: true })) {
    if (entry.name === 'atlas' && entry.isDirectory()) continue;
    if (!entry.isFile() || !owned.delete(entry.name))
      throw new Error(`Unexpected release entry: ${entry.name}`);
  }
  if (owned.has('index.html')) throw new Error(`Unrecognized release at ${output}`);
  await checkGraphInventory(`${output}/atlas`, GRAPH_BUDGET, 'replace');
  return true;
}

/** Stage next to the release. The serving directory changes only after all checks pass. */
export async function buildProduction({ source = graphRoot(), output = RELEASE } = {}) {
  await Bun.$`mkdir -p ${ARTIFACTS}`;
  const replacing = await existingRelease(output);
  const stage = `${output}.tmp-${crypto.randomUUID()}`;
  const previous = `${stage}.previous`;
  try {
    await buildViewer(stage);
    console.log('Packaging and checking the graph…');
    const graph = await packageGraph(source, `${stage}/atlas`, GRAPH_BUDGET);
    // Packaging can take minutes. Check again before moving a directory
    // that may have acquired new files since the build started.
    if (replacing !== (await existingRelease(output)))
      throw new Error('Production directory changed during packaging');
    if (replacing) await Bun.$`mv ${output} ${previous}`;
    try {
      await Bun.$`mv ${stage} ${output}`;
    } catch (error) {
      if (replacing) await Bun.$`mv ${previous} ${output}`;
      throw error;
    }
    if (replacing) await Bun.$`rm -r ${previous}`;
    console.log(`Built ${output} (${graph.nodes} positions, ${graph.edges} moves)`);
  } finally {
    await Bun.$`rm -rf ${stage}`;
  }
}

if (import.meta.main) await buildProduction();
