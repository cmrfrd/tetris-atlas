import { afterAll, beforeAll, expect, test } from 'bun:test';
import { checkGraphInventory } from '../server/graph/inventory';
import { openNativeGraph } from '../server/graph/native';
import { packageGraph } from '../server/graph/package';
import { buildProduction } from '../server/production';
import { ARTIFACTS, MAX_SITE_FILES } from '../server/site';
import { first } from './graph-fixture';
import { openArchive } from '../src/engine/archive';
import {
  bundleName,
  BUNDLE_PAGES,
  GRAPH_READ_BYTES,
  KEY_BYTES,
  type Manifest,
} from '../src/engine/archive-format';
import { FAMILY_PIN } from '../src/engine/family';
import { classAfter, classOf, cycle } from '../src/engine/network';
import { initState } from '../src/engine/board';
import { browserGlobals } from './globals';

// A full fixture writes over a thousand files, including on late failure paths.
const PACKAGE_TIMEOUT = 30_000;
const root = ARTIFACTS + 'pack-' + crypto.randomUUID();
const source = root + '/graph';
const output = root + '-release';
const index: Manifest = {
  format: 'atlas/1',
  family: FAMILY_PIN.sha256,
  pageRows: 1024,
  nodes: 0,
  edges: 0,
  complete: true,
  runs: [],
  hashes: [],
};

// Exercise all 635 groups without the real graph. Only the root is played.
beforeAll(async () => {
  const pages: Uint8Array[] = [];
  for (let depth = 0; depth < 35; depth++) {
    const layer: Uint8Array[] = [];
    let rows = 0;
    for (const { id, edges } of cycle) {
      if (edges.length !== 7 - (depth % 7) || classOf(id) !== classAfter(depth)) continue;
      const count = depth === 1 && !rows ? index.pageRows * BUNDLE_PAGES + 1 : 1;
      const stride = 16 + edges.length;
      const data = depth ? new Uint8Array(count * stride).fill(id) : first;
      if (count > 1) data[data.length - 1] = 1;
      const page = pages.length;
      for (let i = 0; i < count; i += index.pageRows) {
        const bytes = data.subarray(i * stride, (i + index.pageRows) * stride);
        const entry = new Uint8Array(48);
        entry.set(bytes.subarray(0, 16));
        Bun.SHA256.hash(bytes, entry.subarray(16));
        pages.push(entry);
      }
      index.runs.push([id, depth, rows, count, page]);
      index.hashes.push(Bun.SHA256.hash(Bun.concatArrayBuffers(pages.slice(page)), 'hex'));
      index.nodes += count;
      index.edges += count * edges.length;
      rows += count;
      layer.push(data);
    }
    await Bun.write(`${source}/layer-${depth}`, Bun.concatArrayBuffers(layer));
  }
  await Bun.write(source + '/pages', Bun.concatArrayBuffers(pages));
  await Bun.write(source + '/index.json', JSON.stringify({ ...index, buildNotes: 'private' }));
  for (const name of ['complete', 'layer-35', 'layer-0.partial', 'private.txt'])
    await Bun.write(`${source}/${name}`, 'private');
});

afterAll(async () => {
  await Bun.$`rm -rf ${root} ${output}`;
});

test('static files reconstruct every run and open without range requests', async () => {
  const output = root + '/published';
  expect(await packageGraph(source, output, MAX_SITE_FILES)).toEqual({
    nodes: index.nodes,
    edges: index.edges,
  });
  await checkGraphInventory(output, MAX_SITE_FILES, 'reuse');
  const names = new Set(new Bun.Glob('*').scanSync(output));
  // Pin the original atlas/1 encoding, including the field order and the
  // pairing of hashes with the run that ends in a one-row second bundle.
  const packed = await Bun.file(output + '/index.json').bytes();
  expect(Bun.SHA256.hash(packed, 'hex')).toBe(
    '2926b06612d11d66cc0246517871912ad57789e72c01d4835dd13bc039027586',
  );
  expect(JSON.parse(new TextDecoder().decode(packed))).toEqual({
    ...index,
    storage: 'gzip-bundles',
  });
  names.delete('index.json');
  for (const [i, [, depth, start, count]] of index.runs.entries()) {
    const hash = index.hashes[i]!;
    const dir = bundleName(hash);
    names.delete(dir);
    expect(Bun.SHA256.hash(await Bun.file(`${output}/${dir}`).bytes(), 'hex')).toBe(hash);
    const stride = 16 + 7 - (depth % 7);
    const pieces = [];
    for (let n = 0; n < Math.ceil(count / (index.pageRows * BUNDLE_PAGES)); n++) {
      const name = bundleName(hash, n);
      names.delete(name);
      pieces.push(Bun.gunzipSync(await Bun.file(`${output}/${name}`).bytes()));
    }
    const rows = await Bun.file(`${source}/layer-${depth}`)
      .slice(start * stride, (start + count) * stride)
      .bytes();
    expect(new Uint8Array(Bun.concatArrayBuffers(pieces))).toEqual(rows);
  }
  expect(names.size).toBe(0);

  using _browser = browserGlobals({
    location: new URL('https://example.test/demo/'),
    fetch(url: URL, init: RequestInit) {
      expect(new Headers(init.headers).has('range')).toBe(false);
      expect(url.pathname).toStartWith('/demo/atlas/');
      return new Response(Bun.file(`${output}/${url.pathname.split('/').pop()}`));
    },
  });
  const archive = await openArchive(new AbortController().signal);
  expect((await archive?.find(initState()))?.id).toBe('3Z');
}, PACKAGE_TIMEOUT);

test('the indexed reader requires an original index and every native layer', async () => {
  const input = root + '/indexed';
  const file = input + '/index.json';
  await Bun.write(file, '{');
  await expect(openNativeGraph(input)).rejects.toThrow(file);
  await Bun.write(file, JSON.stringify({ ...index, storage: 'gzip-bundles' }));
  await expect(openNativeGraph(input)).rejects.toThrow('original graph');
  await Bun.write(file, JSON.stringify(index));
  await expect(openNativeGraph(input)).rejects.toThrow('Missing graph file');

  const { archive, read } = await openNativeGraph(source);
  expect(archive.complete).toBe(true);
  // Read the distinct move bytes so an ignored offset cannot pass on the empty key.
  expect(await read('layer-0', KEY_BYTES, 3)).toEqual(first.slice(KEY_BYTES, KEY_BYTES + 3));
});

test('the file budget is checked before writing graph data', async () => {
  const output = root + '/over-budget';
  await expect(packageGraph(source, output, 1)).rejects.toThrow('budget');
  expect(await Bun.file(output + '/index.json').exists()).toBe(false);
  expect((await Bun.$`test -e ${output}`.quiet().nothrow()).exitCode).toBe(1);
});

test('both packaging paths reject a malformed final run before reading graph data', async () => {
  const input = root + '/malformed';
  const destination = root + '/not-published';
  const runs = [...index.runs.slice(0, -1), null];
  await Bun.write(input + '/index.json', JSON.stringify({ ...index, runs }));
  await expect(packageGraph(input, destination, MAX_SITE_FILES)).rejects.toThrow(
    'Invalid Atlas range',
  );
  expect((await Bun.$`test -e ${destination}`.quiet().nothrow()).exitCode).toBe(1);

  await Bun.write(
    input + '/index.json',
    JSON.stringify({ ...index, runs, storage: 'gzip-bundles' }),
  );
  await expect(checkGraphInventory(input, MAX_SITE_FILES, 'reuse')).rejects.toThrow(
    'Invalid Atlas range',
  );
});

test('preserve a release on failure and repair missing bundles on rebuild', async () => {
  await buildProduction({ source, output });
  const html = Bun.file(output + '/index.html');
  const image = Bun.file(output + '/social-preview.png');
  const graph = Bun.file(output + '/atlas/index.json');
  expect(await html.text()).toContain('property="og:image"');
  expect(await image.bytes()).toEqual(await Bun.file('assets/social-preview.png').bytes());
  expect(await graph.json()).toEqual({ ...index, storage: 'gzip-bundles' });

  await Bun.write(html, 'previous build');
  await expect(buildProduction({ source: root + '/missing', output })).rejects.toThrow(
    'ATLAS_GRAPH',
  );
  expect(await html.text()).toBe('previous build');
  expect(await graph.json()).toEqual({ ...index, storage: 'gzip-bundles' });
  const stages = new Bun.Glob(output.slice(ARTIFACTS.length) + '.tmp-*');
  expect([...stages.scanSync({ cwd: ARTIFACTS, onlyFiles: false })]).toEqual([]);

  // A release with a missing final bundle needs a rebuild before viewer reuse.
  const last = bundleName(index.hashes[1]!, 1);
  const asset = Bun.file(output + '/atlas/' + last);
  const bytes = await asset.bytes();
  await asset.delete();
  await expect(checkGraphInventory(output + '/atlas', MAX_SITE_FILES, 'reuse')).rejects.toThrow(
    last,
  );
  await buildProduction({ source, output });
  expect(await asset.bytes()).toEqual(bytes);
  await checkGraphInventory(output + '/atlas', MAX_SITE_FILES, 'reuse');
  expect(await html.text()).toContain('property="og:image"');
  expect([...stages.scanSync({ cwd: ARTIFACTS, onlyFiles: false })]).toEqual([]);
}, PACKAGE_TIMEOUT);

test('refuse unrelated data, lookalike bundles and links in the release directory', async () => {
  const output = root + '-protected';
  try {
    await Bun.write(output + '/index.html', 'keep me');
    await Bun.write(
      output + '/atlas/index.json',
      JSON.stringify({ ...index, storage: 'gzip-bundles' }),
    );
    for (const name of ['.private', 'atlas/' + bundleName('0'.repeat(64), 0)]) {
      const file = Bun.file(output + '/' + name);
      await Bun.write(file, 'private data');
      await expect(buildProduction({ source, output })).rejects.toThrow('Unexpected release entry');
      expect(await file.text()).toBe('private data');
      await file.delete();
    }
    for (const name of ['robots.txt', 'atlas/' + bundleName(index.hashes[0]!)]) {
      const link = output + '/' + name;
      await Bun.$`ln -s ${source}/pages ${link}`;
      await expect(buildProduction({ source, output })).rejects.toThrow('Unexpected release entry');
      await Bun.$`rm ${link}`;
    }
    await Bun.$`mv ${output}/atlas ${root}/original && ln -s ${root}/original ${output}/atlas`;
    await expect(buildProduction({ source, output })).rejects.toThrow('Unexpected release entry');
    expect(await Bun.file(output + '/index.html').text()).toBe('keep me');
    await expect(buildProduction({ source, output: root + '/../unsafe' })).rejects.toThrow(
      'dedicated',
    );
  } finally {
    await Bun.$`rm -rf ${output}`;
  }
});

test('a release must be a real directory with a viewer before replacement', async () => {
  const link = root + '-link';
  try {
    await Bun.$`ln -s ${root} ${link}`;
    await expect(buildProduction({ source, output: link })).rejects.toThrow('linked release');
    await Bun.$`rm ${link} && mkdir ${link}`;
    await expect(buildProduction({ source, output: link })).rejects.toThrow('Unrecognized release');
  } finally {
    await Bun.$`rm -rf ${link}`;
  }
});

test('a missing, partial, oversized or incompatible manifest cannot be published', async () => {
  const input = root + '/invalid';
  const output = root + '/failed';
  await expect(packageGraph(input, output, MAX_SITE_FILES)).rejects.toThrow('ATLAS_GRAPH');
  const file = input + '/index.json';
  await Bun.write(file, 'null');
  await expect(packageGraph(input, output, MAX_SITE_FILES)).rejects.toThrow(
    'Incorrect Atlas directory',
  );
  await expect(checkGraphInventory(input, MAX_SITE_FILES, 'reuse')).rejects.toThrow(
    'Incorrect Atlas directory',
  );
  await Bun.write(file, JSON.stringify({ ...index, complete: false }));
  await expect(packageGraph(input, output, MAX_SITE_FILES)).rejects.toThrow('complete');
  await Bun.write(file, JSON.stringify({ ...index, family: 'wrong' }));
  await expect(packageGraph(input, output, MAX_SITE_FILES)).rejects.toThrow('directory');
  await Bun.write(file, new Uint8Array(GRAPH_READ_BYTES + 1));
  await expect(packageGraph(input, output, MAX_SITE_FILES)).rejects.toThrow('Oversized');
  expect(await Bun.file(output + '/index.json').exists()).toBe(false);
});

test('reject symlinks, truncated files and same-size corruption, even in the last layer', async () => {
  const input = root + '/broken';
  await Bun.$`cp -R ${source} ${input}`;
  const last = input + '/layer-34';
  const original = await Bun.file(last).bytes();
  await Bun.$`mv ${last} ${root + '/other'}`;
  await Bun.$`ln -s ../other ${last}`;
  await expect(packageGraph(input, root + '/link', MAX_SITE_FILES)).rejects.toThrow(
    'Missing graph file layer-34',
  );
  await Bun.$`rm ${last}`;
  await Bun.write(last, original.subarray(1));
  await expect(packageGraph(input, root + '/short', MAX_SITE_FILES)).rejects.toThrow(
    'size for layer-34',
  );
  await Bun.write(last, new Uint8Array(original.length));
  await expect(packageGraph(input, root + '/data', MAX_SITE_FILES)).rejects.toThrow(
    'Incorrect layer-34',
  );
  await Bun.write(last, original);
  const pages = await Bun.file(input + '/pages').bytes();
  pages[pages.length - 1] = pages[pages.length - 1]! ^ 1;
  await Bun.write(input + '/pages', pages);
  await expect(packageGraph(input, root + '/directory', MAX_SITE_FILES)).rejects.toThrow(
    'Incorrect pages',
  );
  expect(await Bun.file(root + '/directory/index.json').exists()).toBe(false);
  // A directory can match its own digest while pointing to the wrong first key.
  pages[pages.length - 1] = pages[pages.length - 1]! ^ 1;
  const lastPage = pages.subarray(-48);
  lastPage[0] = lastPage[0]! ^ 1;
  const hashes = index.hashes.slice();
  hashes[hashes.length - 1] = Bun.SHA256.hash(lastPage, 'hex');
  await Bun.write(input + '/pages', pages);
  await Bun.write(input + '/index.json', JSON.stringify({ ...index, hashes }));
  await expect(packageGraph(input, root + '/first-key', MAX_SITE_FILES)).rejects.toThrow(
    'Incorrect layer-34',
  );
}, PACKAGE_TIMEOUT);
