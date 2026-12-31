import { Component, get } from '@expressive/mvc';
import { Navigation } from './navigation';
import { Inspection } from './inspection';
import type { Edge, Vertex } from '../engine/routes';
import { StateFacts } from './state-info';
import { Silhouette } from './graphics';

/** Keep the frame while an indexed board loads. Only a move has a colored placement. */
export function BoardPreview(props: { node?: Vertex } | { edge: Edge }) {
  const node = 'node' in props ? props.node : undefined;
  return (
    <>
      <svg width="72" height="68" viewBox="-36 -34 72 68" aria-hidden="true">
        {node && <Silhouette board={node.state.board} size={50} />}
        {'edge' in props && <Silhouette placement={props.edge} phase="settled" size={50} />}
      </svg>
      {node && <StateFacts id={node.id} board={node.state.board} />}
    </>
  );
}

/** Network thumbnails own their read. An Interactive dot shares its
 * pending read with the inspector so a click can claim it immediately. */
export class PositionPreview extends Component {
  navigation = get(Navigation);
  inspector = get(Inspection, false);
  group!: number;
  index!: number;
  node?: Vertex;

  protected new() {
    this.get(({ group, index, inspector, navigation: { archive } }) => {
      const reader = inspector?.previews;
      if (!archive || (inspector && !reader)) return;
      const controller = new AbortController();
      const request = reader
        ? reader.prefetch({ group, index })
        : archive.at(group, index, controller.signal);

      request
        .then((node) => {
          if (!controller.signal.aborted) this.node = node;
        })
        .catch(() => {
          // The inspector reports errors only on an explicit selection.
        });
      return () => controller.abort();
    });
  }

  render() {
    const { node } = this;
    return <BoardPreview node={node} />;
  }
}
