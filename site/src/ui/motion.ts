export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const ramp = (t: number, start = 0, end = 1) => {
  const x = Math.max(0, Math.min(1, (t - start) / (end - start)));
  return x * x * (3 - 2 * x);
};
