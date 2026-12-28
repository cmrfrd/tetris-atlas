import { serveGraph } from './server/graph/serve.ts';
import { PREVIEW_IMAGE, sharing, SITE_URL } from './server/site.ts';
import { PALETTES, THEME_KEY } from './src/ui/tokens.ts';
import react from '@vitejs/plugin-react';
import expressive from '@expressive/react/vite';
import { defineConfig } from 'vite';
import { viteSingleFile } from 'vite-plugin-singlefile';

// One self-contained dist/index.html: script, worker, styles, fonts and the
// board list are all inlined so the page runs from disk with no server.
export default defineConfig({
  base: './',
  publicDir: false,
  // Vite replaces the matching HTML tokens before inlining the viewer.
  define: {
    'import.meta.env.THEME_KEY': JSON.stringify(THEME_KEY),
    'import.meta.env.LIGHT_PAPER': JSON.stringify(PALETTES.light.paper),
    'import.meta.env.DARK_PAPER': JSON.stringify(PALETTES.dark.paper),
    'import.meta.env.SITE_URL': JSON.stringify(SITE_URL),
    'import.meta.env.PAGE_TITLE': JSON.stringify(sharing.title),
    'import.meta.env.PAGE_DESCRIPTION': JSON.stringify(sharing.description),
    'import.meta.env.PREVIEW_URL': JSON.stringify(SITE_URL + PREVIEW_IMAGE),
    'import.meta.env.PREVIEW_ALT': JSON.stringify(sharing.imageAlt),
  },
  plugins: [serveGraph(), react(), expressive(), viteSingleFile()],
  assetsInclude: ['**/*.gaps'],
  // The file build plays offline. HTTP also supports on-demand graph pages.
  build: { target: 'es2022', modulePreload: false },
  worker: { format: 'iife' },
});
