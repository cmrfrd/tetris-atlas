import { expect, test } from 'bun:test';
import { PALETTES, PIECE_COLOR } from '../src/ui/tokens';

// Relative luminance of a solid sRGB color. Exercise the actual token pairs
// that carry text, including labels drawn on pastel pieces.
function luminance(hex: string) {
  const [r, g, b] = [...Uint8Array.fromHex(hex.slice(1))].map((byte) => {
    const value = byte / 255;
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r! + 0.7152 * g! + 0.0722 * b!;
}

function contrast(a: string, b: string) {
  const first = luminance(a);
  const second = luminance(b);
  return (Math.max(first, second) + 0.05) / (Math.min(first, second) + 0.05);
}

for (const [scheme, palette] of Object.entries(PALETTES)) {
  test(`${scheme} text, bag sectors and draw letters retain contrast`, () => {
    const { paper, sky, field, wash, graphite, muted, accent, live, ink } = palette;
    for (const surface of [paper, sky, field, wash])
      for (const text of [graphite, muted, accent, live])
        expect(contrast(text, surface)).toBeGreaterThanOrEqual(4.5);

    for (const color of Object.values(PIECE_COLOR))
      expect(contrast(ink, color)).toBeGreaterThanOrEqual(4.5);

    const bags = [palette.bag0, palette.bag1, palette.bag2, palette.bag3, palette.bag4];
    expect(new Set(bags).size).toBe(bags.length);
    for (const color of bags) expect(contrast(color, paper)).toBeGreaterThanOrEqual(4.5);
  });
}
