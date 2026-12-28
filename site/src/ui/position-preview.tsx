import { Component, get } from '@expressive/mvc';
import { Navigation } from './navigation';
import { Inspection } from './inspection';
import type { Vertex } from '../engine/routes';
import { StateFacts } from './state-info';
import { Silhouette } from './graphics';

/** The live game already has a vertex. Indexed previews fill it in after the read. */
export function BoardPreview({ node }: { node?: Vertex }) {
  return (
    <>
      <svg width="72" height="68" viewBox="-36 -34 72 68" aria-hidden="true">
        {node && <Silhouette board={node.state.board} size={50} />}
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
