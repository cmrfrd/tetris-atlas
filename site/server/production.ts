import { packagedAssets, packageGraph } from './graph/package';
import { graphRoot } from './graph/source';
import { ARTIFACTS, RELEASE } from './site';
import { buildViewer, GRAPH_BUDGET, VIEWER_FILES } from './viewer';

const entries = new Bun.Glob('**/*');

/** Only replace a generated release. Reject links, hidden files and unrelated data. */
async function existingRelease(output: string) {
  if (!output.startsWith(ARTIFACTS) || !/^[\w-]+$/.test(output.slice(ARTIFACTS.length)))
    throw new Error('Use a dedicated production directory under artifacts/explorer');
  if ((await Bun.$`test -L ${output}`.quiet().nothrow()).exitCode === 0)
    throw new Error('Refusing to replace a linked release');
  if ((await Bun.$`test -e ${output}`.quiet().nothrow()).exitCode !== 0) return false;

  const scan = { cwd: output, dot: true, followSymlinks: false };
  const files = new Set(entries.scanSync({ ...scan, onlyFiles: true }));
  if (!files.has('index.html') || !files.has('atlas/index.json'))
    throw new Error(`Unrecognized release at ${output}`);
  const owned = new Set([...VIEWER_FILES, '_headers']);
  for (const file of await packagedAssets(`${output}/atlas`, GRAPH_BUDGET))
    owned.add(`atlas/${file}`);
  for (const path of entries.scanSync({ ...scan, onlyFiles: false })) {
    if (path === 'atlas') continue;
    if (!files.has(path) || !owned.has(path)) throw new Error(`Unexpected release entry: ${path}`);
  }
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
