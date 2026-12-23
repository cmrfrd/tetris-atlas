import slides from '../src/films/tetris-slides/slides.json';
import motifs from '../src/films/tetris-slides/motifs/catalog.json';

export interface Scene {
  id: string;
  title: string;
  note?: string;
  clip: string;
  poster: string;
  editor?: string;
}

export interface Collection {
  id: string;
  title: string;
  description?: string;
  group: 'Films' | 'Slide collections';
  scenes: Scene[];
  whole?: Scene;
  editor?: string;
}

interface Script {
  film: string;
  description: string;
  chapters: {number: number; id: string; title: string; description?: string}[];
}

function scene(id: string, title: string, path: string, note?: string, editor?: string): Scene {
  return {id, title, clip: path + '.mp4', poster: path + '.png', note, editor};
}

const scripts = import.meta.glob<Script>('../src/films/*/script.json', {eager: true, import: 'default'});
const films = Object.entries(scripts).map(([path, script]): Collection => {
  const id = path.split('/').at(-2)!;
  const scenes = script.chapters.map(chapter => {
    const number = String(chapter.number).padStart(2, '0');
    return scene(id === 'uniform' ? chapter.id : number, chapter.title, id + '/chapters/' + number,
      chapter.description, '/src/films/' + id + '/' + id + '-' + number);
  });
  return {
    id, editor: id === 'uniform' ? '/src/films/uniform/uniform' : undefined, title: script.film, description: script.description, group: 'Films', scenes,
    whole: {...scene('film', 'Full film', id + '/' + id), poster: scenes[0].poster},
  };
});

const slideEditor = '/src/films/tetris-slides/';
const titleCase = (name: string) => name[0].toUpperCase() + name.slice(1);
export const collections: Collection[] = [
  ...films,
  {
    id: 'slides', title: 'Tetris slides', group: 'Slide collections', editor: slideEditor + 'deck',
    scenes: Object.entries(slides).map(([id, note]) => scene(id, titleCase(id),
      id === 'sequence' ? id : 'slides/' + id, note, slideEditor +
        (id === 'sequence' ? 'sequence' : ['rate','corridor','graph'].includes(id) ? 'work' : 'deck'))),
  },
  {
    id: 'motifs', title: 'Visual motifs', group: 'Slide collections', editor: slideEditor + 'motifs',
    scenes: Object.entries(motifs).map(([id, [title, note]]) => scene(id, title, 'motifs/' + id, note)),
  },
];
export const mediaUrl = (path: string) => path.startsWith('/') ? path : '/artifacts/output/videos/studio/' + path;
