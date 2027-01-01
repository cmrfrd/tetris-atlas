import config from '../wrangler.json' with { type: 'json' };

// Resolve paths from the project, regardless of the caller's working directory.
const project = new URL('../', import.meta.url);
export const SITE_ROOT = Bun.fileURLToPath(project);
export const ARTIFACTS = Bun.fileURLToPath(new URL('../artifacts/explorer/', project));
export const RELEASE = Bun.fileURLToPath(new URL(config.assets.directory, project));

// Workers Static Assets on the Free plan. The _headers file is a routing rule.
export const MAX_SITE_FILES = 20_000;

// Crawlers need absolute public URLs even when the build is previewed locally.
export const SITE_URL = new URL(`https://${config.routes[0]!.pattern}/`).href;
export const PREVIEW_IMAGE = 'social-preview.png';

export const sharing = {
  title: 'Can Tetris Last Forever? — Tetris Atlas',
  description:
    'Explore a verified strategy that plays forever from an empty board for every seven-bag order.',
  imageAlt:
    'Tetris can last forever. Explore the proof. A pink I piece drops into a gap in the Tetris Atlas board to clear two rows.',
};
