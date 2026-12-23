import {useRef, useState} from 'react';
import {collections, mediaUrl, type Collection, type Scene} from '../catalog';
import {Button} from './ui/button';
import {Card, CardTitle} from './ui/card';

interface PlayerProps {
  files: Set<string>;
  onPlay: (player: HTMLVideoElement) => void;
}

function Video({scene, collection, files, onPlay}: PlayerProps & {scene: Scene; collection: Collection}) {
  if (!files.has(scene.clip)) return <p className="empty">No saved render yet.</p>;
  return <video controls playsInline preload="none" src={mediaUrl(scene.clip)}
    poster={files.has(scene.poster) ? mediaUrl(scene.poster) : undefined}
    aria-label={collection.title + ' — ' + scene.title} onPlay={event => onPlay(event.currentTarget)} />;
}

function CollectionCard({collection, ...player}: PlayerProps & {collection: Collection}) {
  const [expanded, setExpanded] = useState(false);
  const scenes = <div className="grid scene-grid">{collection.scenes.map(scene =>
    <article key={scene.id}>
      <Video collection={collection} scene={scene} {...player} />
      <h4><a href={'#' + collection.id + '/' + scene.id}>{scene.title}</a></h4>
      {scene.editor && collection.group === 'Films' &&
        <Button asChild variant="link"><a href={scene.editor}><small>Edit chapter ↗</small></a></Button>}
    </article>
  )}</div>;

  if (collection.group === 'Slide collections') {
    return <section className="slide-collection"><h3>{collection.title}</h3>{scenes}</section>;
  }

  return <Card asChild><article className="film-card">
    <div className="film-preview">
      {collection.whole && <Video collection={collection} scene={collection.whole} {...player} />}
      <div>
        <CardTitle><h3><a href={'#' + collection.id}>{collection.title}</a></h3></CardTitle>
        <p className="film-description">{collection.description}</p>
      </div>
    </div>
    <details onToggle={event => setExpanded(event.currentTarget.open)}>
      <summary aria-label={collection.title + ' scenes'}>{collection.scenes.length} scenes</summary>
      {expanded && scenes}
    </details>
  </article></Card>;
}

export function VideoGrid({files}: {files: Set<string>}) {
  const playing = useRef<HTMLVideoElement | null>(null);
  function onPlay(player: HTMLVideoElement) {
    if (playing.current !== player) playing.current?.pause();
    playing.current = player;
  }
  return <>{(['Films', 'Slide collections'] as const).map(group => <section key={group}>
    <h2>{group}</h2>
    <div>{collections.filter(collection => collection.group === group).map(collection =>
      <CollectionCard key={collection.id} collection={collection} files={files} onPlay={onPlay} />
    )}</div>
  </section>)}</>;
}
