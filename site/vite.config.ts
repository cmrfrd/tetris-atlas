import { defineConfig } from 'vitest/config';
import { viteSingleFile } from 'vite-plugin-singlefile';

// One self-contained dist/index.html: script, worker, styles, fonts and the
// board list are all inlined so the page runs from disk with no server.
export default defineConfig({
  base: './',
  plugins: [viteSingleFile()],
  assetsInclude: ['**/*.gaps'],
  // No preload polyfill: it is the only code that would call fetch.
  build: { assetsInlineLimit: 100_000_000, target: 'es2022', modulePreload: false },
  worker: { format: 'iife' },
  test: { include: ['tests/**/*.test.ts'], testTimeout: 30_000 },
});
