import type { Link, Point } from './network-layout';
import type { arrow } from './arrows';

const TURN = 2 * Math.PI;

interface Spoke {
  link: Link;
  dest: Point;
}

function polar(origin: Point, target: Point) {
  const x = target.x - origin.x;
  const y = target.y - origin.y;
  return { angle: Math.atan2(y, x), radius: Math.hypot(x, y) };
}

/** The network and inspector both list draws clockwise. Unwrap the two fans
 * in that order and choose one winding for the whole family. Rounding each
 * spoke independently can send adjacent pieces through each other at ±π. */
export function openFan<T extends Spoke>(
  from: (id: number) => Point,
  center: Point,
  spokes: readonly T[],
) {
  let previousSource = -Infinity;
  let previousTarget = -Infinity;
  const fan = spokes.map((spoke) => {
    const { link, dest } = spoke;
    const source = polar(from(link.from), from(link.to));
    const target = polar(center, dest);
    if (source.angle < previousSource) source.angle += TURN;
    if (target.angle < previousTarget) target.angle += TURN;
    previousSource = source.angle;
    previousTarget = target.angle;
    return { spoke, source, target, turn: target.angle - source.angle };
  });
  // Minimize the longest arc, including when the network straddles the seam.
  const turns = fan.map((ray) => ray.turn);
  const middle = (Math.max(...turns) + Math.min(...turns)) / 2;
  const winding = TURN * Math.round(middle / TURN);
  for (const ray of fan) ray.turn -= winding;
  return fan;
}

/** Convert a sampled network arrow to the coordinate system of its straight
 * spoke. Both outlines have two shaft sides, two corners and one tip. */
export function straighten(border: readonly Point[], origin: Point, angle: number) {
  const c = Math.cos(angle),
    s = Math.sin(angle);
  const local = border.map(({ x, y }) => ({
    x: (x - origin.x) * c + (y - origin.y) * s,
    y: (y - origin.y) * c - (x - origin.x) * s,
  }));
  const tip = (border.length - 1) / 2;
  const steps = tip - 2;
  return (line: ReturnType<typeof arrow>, start: number, end: number, t: number) => {
    if (t >= 1) return line.d;
    const points = local.map((p, i) => {
      const delta = tip - i;
      const distance = Math.abs(delta);
      const x =
        distance === 0
          ? end
          : line.base - ((line.base - start) * Math.max(0, distance - 2)) / steps;
      const y = Math.sign(delta) * (distance === 1 ? line.head : line.radius);
      return (p.x + (x - p.x) * t).toFixed(2) + ',' + (p.y + (y - p.y) * t).toFixed(2);
    });
    return 'M' + points.join('L') + 'Z';
  };
}
