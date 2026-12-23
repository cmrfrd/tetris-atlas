import '@fontsource/stix-two-text/latin-400.css';
import '@fontsource/inconsolata/latin-400.css';
import {COLOR, FONT} from '../src/components/base/tokens';
import './style.css';
import {collections} from './catalog';
import {createRoot} from 'react-dom/client';
import {VideoGrid} from './components/video-grid';
import {Screening} from './components/screening';
import {Button} from './components/ui/button';
import conventions from './assets/slide-conventions.html?raw';

const theme = document.documentElement.style;
for (const [name, value] of Object.entries(COLOR)) theme.setProperty('--' + name, value);
theme.setProperty('--serif', '"' + FONT.serif + '", Georgia, serif');
theme.setProperty('--mono', '"' + FONT.mono + '", monospace');

const root = createRoot(document.getElementById('gallery')!);
const back = <Button variant="link" asChild><a href="#library">← Film library</a></Button>;

function render(files: Set<string>) {
  const [id, sceneId] = location.hash.slice(1).split('/');
  const collection = collections.find(item => item.id === id);
  if (collection) {
    const selected = collection.scenes.find(scene => scene.id === sceneId) ?? collection.whole ?? collection.scenes[0];
    document.title = selected.title + ' · ' + collection.title;
    root.render(<>{back}<h1>{collection.title}</h1>
      <Screening collection={collection} selected={selected} files={files} />
      {collection.id === 'slides' && <details><summary>Slide conventions</summary>
        <div dangerouslySetInnerHTML={{__html: conventions}} /></details>}
    </>);
  } else {
    document.title = 'Film library · Tetris Atlas';
    root.render(<><h1>Film library</h1><VideoGrid files={files} /></>);
  }
}

try {
  const response = await fetch('/gallery/media.json');
  if (!response.ok) throw new Error('Gallery media unavailable');
  const files = new Set<string>(await response.json());
  render(files);
  window.addEventListener('hashchange', () => {
    render(files);
    window.scrollTo(0, 0);
  });
} catch {
  root.render(<><p>The gallery could not load. Refresh to try again.</p><a href="/editor">Open studio editor</a></>);
}
