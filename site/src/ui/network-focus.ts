import { get, Model } from '@expressive/mvc';
import { cycle, projectPartition } from '../engine/network';
import type { Edge, Vertex } from '../engine/routes';
import { Explorer } from './explorer';
import { DrawTree } from './draw-tree';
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
  game = get(Explorer, (game) => {
    // A stationary pointer must not keep a preview from the previous view or draw.
    const clear = () => this.preview();
    const playback = game.set('playing', clear);
    const view = game.navigation.set('interactive', clear);
    return () => {
      playback();
      view();
    };
  });
  tree = get(DrawTree, true, false);
  emphasis?: LegendItem;
  hover?: Hover;

  get active() {
    const { displayed } = this.game.navigation;
    return displayed ? projectPartition(displayed.current.state) : 0;
  }

  get links() {
    return new Map(
      diagram.outgoing[this.active]!.map((link) => [link.piece, { link, ...liveLink(link) }]),
    );
  }

  get group() {
    const { interactive, displayed } = this.game.navigation;
    const hover = this.hover;
    if (
      !interactive &&
      hover &&
      (!hover.current || hover.current === displayed?.current) &&
      (!hover.edge || displayed?.current.edges.includes(hover.edge))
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
