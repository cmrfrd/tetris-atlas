const TIP_LENGTH = 11;
const TIP_RADIUS = 5.5;

/** A single silhouette from the center board to the next board, drawn
 * horizontally before the entire spoke rotates into place. */
export function arrow(start: number, end: number, selected: boolean) {
  const length = Math.min(TIP_LENGTH, (end - start) * 0.36);
  const base = end - length;
  const head = Math.min(TIP_RADIUS, length * 0.7);
  const radius = Math.min(selected ? 2.6 : 1.8, head * 0.55);
  const d = `M${start},${-radius}H${base}V${-head}L${end},0L${base},${head}V${radius}H${start}Z`;
  return { d, base, head, radius };
}
