import { get, Model } from '@expressive/mvc';
import { cycle, projectPartition } from '../engine/network';
import type { Edge, Vertex } from '../engine/routes';
import { Explorer } from './explorer';
import { diagram, liveLink } from './network-layout';
import type { LegendItem } from './network-legend';

interface Hover {
  group: number;
  edge?: Edge;
  current?: Vertex;
  x: number;
  y: number;
}

/** Shared by the graph, the moving marker, the legend and the hover card. */
export class NetworkFocus extends Model {
  game = get(Explorer, (game) =>
    game.set((key) => {
      if (key === 'inspection' || key === 'playing') this.hover = undefined;
    }),
  );
  emphasis?: LegendItem;
  hover?: Hover;

  get active() {
    const { scene } = this.game;
    return scene ? projectPartition(scene.snapshot.state) : 0;
  }

  get links() {
    return new Map(
      diagram.outgoing[this.active]!.map((link) => [link.piece, { link, ...liveLink(link) }]),
    );
  }

  get group() {
    const { inspection, scene } = this.game;
    const hover = this.hover;
    if (
      !inspection &&
      hover &&
      (!hover.current || hover.current === scene?.current) &&
      (!hover.edge || scene?.current.edges.includes(hover.edge))
    )
      return cycle[hover.group];
  }

  // Keep the card anchored over one target while the pointer is moving.
  preview(next?: Hover) {
    const old = this.hover;
    if (old?.group !== next?.group || old?.edge !== next?.edge || old?.current !== next?.current)
      this.hover = next;
  }
}
