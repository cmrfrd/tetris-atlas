import {existsSync} from 'node:fs';
import {resolve} from 'node:path';
import serveStatic from 'serve-static';
import type {Plugin} from 'vite';

/** Mount the gallery and its saved media beside the Canvas Commons editor. */
export function gallery(): Plugin {
  return {
    name: 'studio-gallery',
    enforce: 'pre',
    // Canvas Commons configures JSX for animation scenes. Gallery components use React.
    transform(code, id) {
      if (id.includes('/gallery/') && id.endsWith('.tsx')) return '/** @jsxImportSource react */\n' + code;
    },
    configureServer(server) {
      const media = resolve(server.config.root, '../../../artifacts/output/videos/studio');
      server.middlewares.use('/artifacts/output/videos/studio', serveStatic(media));
      server.middlewares.use('/gallery/media.json', async (_req, res, next) => {
        try {
          const files = [];
          const renders = new Bun.Glob('**/*.{mp4,png}');
          if (existsSync(media)) {
            for await (const path of renders.scan(media)) files.push(path);
          }
          res.setHeader('Content-Type', 'application/json');
          res.setHeader('Cache-Control', 'no-store');
          res.end(JSON.stringify(files));
        } catch (error) {
          next(error);
        }
      });
      server.middlewares.use((req, _res, next) => {
        const path = req.url?.split('?')[0];
        if (path === '/') req.url = '/gallery/index.html';
        if (path === '/editor' || path === '/editor/') req.url = '/';
        next();
      });
    },
  };
}
