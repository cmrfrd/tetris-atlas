import {type Collection, type Scene, mediaUrl} from '../catalog';
import {Button} from './ui/button';

export function Screening({collection, selected, files}: {
  collection: Collection; selected: Scene; files: Set<string>;
}) {
  const editor = selected.editor ?? collection.editor;
  const entries = collection.whole ? [collection.whole, ...collection.scenes] : collection.scenes;
  return <div className="screening">
    <section>
      {files.has(selected.clip)
        ? <video key={selected.clip} controls playsInline preload="metadata" aria-label={selected.title}
            poster={files.has(selected.poster) ? mediaUrl(selected.poster) : undefined} src={mediaUrl(selected.clip)} />
        : <p className="empty">No saved render yet.</p>}
      <h2>{selected.title}</h2>
      {selected.note && <p>{selected.note}</p>}
      {editor && <Button variant="link" asChild><a href={editor}>
        {selected.editor && collection.group === 'Films' ? 'Edit chapter ↗' : 'Open collection in editor ↗'}
      </a></Button>}
    </section>
    <nav className="playlist" aria-label="Scene selection">
      {entries.map(entry => <a key={entry.id} href={'#' + collection.id + '/' + entry.id}
        aria-current={entry === selected ? 'page' : undefined}>
        <small>{entry === collection.whole ? '▶' : String(collection.scenes.indexOf(entry) + 1).padStart(2, '0')}</small>
        <span>{entry.title}</span>
      </a>)}
    </nav>
  </div>;
}
