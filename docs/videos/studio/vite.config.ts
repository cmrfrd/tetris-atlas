import tailwindcss from '@tailwindcss/vite';
import {fileURLToPath} from 'node:url';
import canvasCommons from '@canvas-commons/vite-plugin';
import webcodecs from '@canvas-commons/webcodecs';
import {defineConfig} from 'vite';

import {gallery} from './gallery/server.ts';

const slides = './src/films/tetris-slides';
const chapters = new Bun.Glob('./src/films/**/*-[0-9][0-9].ts');
const projects = [
  `${slides}/sequence.ts`,
  `${slides}/deck.ts`,
  `${slides}/work.ts`,
  `${slides}/motifs.ts`,
  './src/films/uniform/uniform.ts',
  ...Array.from(chapters.scanSync()).sort(),
];

export default defineConfig({
  resolve: {alias: {'@': fileURLToPath(new URL('./gallery', import.meta.url))}},
  plugins: [gallery(), tailwindcss(), canvasCommons({project: projects}), webcodecs()],
  server: {strictPort: true},
});
