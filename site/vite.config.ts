import { serveGraph } from './server/graph/serve.ts';
import react from '@vitejs/plugin-react';
import expressive from '@expressive/react/vite';
import { defineConfig } from 'vite';
import { viteSingleFile } from 'vite-plugin-singlefile';

// One self-contained dist/index.html: script, worker, styles, fonts and the
// board list are all inlined so the page runs from disk with no server.
export default defineConfig({
  base: './',
  publicDir: false,
  plugins: [serveGraph(), react(), expressive(), viteSingleFile()],
  assetsInclude: ['**/*.gaps'],
  // The file build plays offline. HTTP also supports on-demand graph pages.
  build: { target: 'es2022', modulePreload: false },
  worker: { format: 'iife' },
});
