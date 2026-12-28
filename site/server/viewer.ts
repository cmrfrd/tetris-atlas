import { build, type Plugin } from 'vite';
import { FAMILY_PIN } from '../src/engine/family';
import { MAX_SITE_FILES, PREVIEW_IMAGE, SITE_ROOT, SITE_URL } from './site';

export const VIEWER_FILES = ['index.html', PREVIEW_IMAGE, 'robots.txt', 'sitemap.xml'];
export const GRAPH_BUDGET = MAX_SITE_FILES - VIEWER_FILES.length;
const sitemap = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>${SITE_URL}</loc></url>
</urlset>
`;

/** Emit files that crawlers and Cloudflare read outside the self-contained HTML. */
const hosting: Plugin = {
  name: 'atlas-hosting',
  enforce: 'post',
  async buildStart() {
    const family = await Bun.file(new URL('../src/family/leaf.gaps', import.meta.url)).bytes();
    if (Bun.SHA256.hash(family, 'hex') !== FAMILY_PIN.sha256)
      this.error('Viewer strategy does not match the pinned family');
  },
  generateBundle: {
    order: 'post',
    async handler() {
      const emit = (fileName: string, source: string | Uint8Array) =>
        this.emitFile({ type: 'asset', fileName, source });
      emit('robots.txt', `Sitemap: ${SITE_URL}sitemap.xml\n`);
      emit('sitemap.xml', sitemap);
      emit(PREVIEW_IMAGE, await Bun.file(`${SITE_ROOT}assets/${PREVIEW_IMAGE}`).bytes());
      emit('_headers', await Bun.file(new URL('_headers', import.meta.url)).text());
    },
  },
};

/** Use the same Vite config as the portable viewer. Never clear an existing directory. */
export async function buildViewer(directory: string) {
  await Bun.$`mkdir ${directory}`;
  await build({
    root: SITE_ROOT,
    plugins: [hosting],
    build: { outDir: directory, emptyOutDir: false },
  });
  const expected = new Set([...VIEWER_FILES, '_headers']);
  for (const file of new Bun.Glob('*').scanSync({ cwd: directory, dot: true, onlyFiles: false })) {
    if (!expected.delete(file)) throw new Error(`Unexpected viewer file ${file}`);
  }
  if (expected.size) throw new Error(`Missing viewer files: ${[...expected].join(', ')}`);
}
