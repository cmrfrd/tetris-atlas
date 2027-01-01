import type { DrawDepth, Edge, Vertex } from '../engine/routes';

const TURN = 2 * Math.PI;
const RADII = { 1: [1], 2: [0.48, 1], 3: [0.32, 0.64, 1] };

interface Point {
  angle: number;
  x: number;
  y: number;
  size: number;
}

export interface Branch extends Point {
  parent: Point;
  edge: Edge;
  path: Edge[];
  code: string;
}

/** Navigate by draw prefix. Distinct paths can reach the same board. */
export function adjacentBranch(branches: Branch[], current: Branch, key: string) {
  switch (key) {
    case 'ArrowUp':
      return branches.find((branch) => branch === current.parent) ?? current;
    case 'ArrowDown':
      return branches.find((branch) => branch.parent === current) ?? current;
    case 'ArrowLeft':
    case 'ArrowRight': {
      const siblings = branches.filter((branch) => branch.parent === current.parent);
      const step = key === 'ArrowLeft' ? -1 : 1;
      return siblings.at((siblings.indexOf(current) + step) % siblings.length);
    }
  }
}

/** One sector per prefix. The children of a forced draw fan out instead of
 * wrapping around the center, including when that draw refills the bag. */
export function drawLayout(
  node: Vertex,
  replies: ReadonlyMap<string, Edge[]> | undefined,
  depth: DrawDepth,
  width: number,
  height: number,
) {
  const spacing = Math.min(width / 2.8, height / 2.8, 245);
  const scale = Math.min(1, 0.58 + spacing / 240);
  const single = depth === 1;
  const radiusX = single
    ? Math.min(1.6 * spacing, width / 2 - spacing * 0.4, 245)
    : Math.min(width * 0.435, height * 0.72);
  const radiusY = single ? spacing : Math.min(height * 0.435, width * 0.62);
  const gap = Math.min(radiusX, radiusY) / depth;
  const root = {
    angle: 0,
    x: 0,
    y: 0,
    size: single ? Math.min(130, spacing * 0.57 * scale) : Math.min(112, gap * 0.72),
  };
  const branches: Branch[] = [];

  function visit(edges: Edge[], parent: Branch | undefined, angle: number, span: number) {
    const level = parent?.path.length ?? 0;
    const radius = RADII[depth][level];
    if (!radius) return;
    const pitch = span / edges.length;
    const size = single
      ? Math.min(96, spacing * 0.42 * scale)
      : Math.min(84, gap * 0.54, radius * Math.min(radiusX, radiusY) * pitch * 0.61);
    edges.forEach((edge, i) => {
      const theta = angle + (i + 0.5) * pitch;
      const branch: Branch = {
        angle: theta,
        parent: parent ?? root,
        edge,
        path: [...(parent?.path ?? []), edge],
        code: (parent?.code ?? '') + edge.piece,
        x: Math.cos(theta) * radiusX * radius,
        y: Math.sin(theta) * radiusY * radius,
        size,
      };
      branches.push(branch);
      const next = replies?.get(edge.to);
      if (next && level + 1 < depth) {
        const sector = Math.min(pitch, Math.PI / 2);
        visit(next, branch, theta - sector / 2, sector);
      }
    });
  }
  visit(node.edges, undefined, -Math.PI / 2 - Math.PI / node.edges.length, TURN);
  return { root, branches, radiusX, radiusY, gap, radii: RADII[depth] };
}
