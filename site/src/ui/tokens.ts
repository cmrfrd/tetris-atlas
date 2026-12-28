import type { Piece } from '../engine/pieces';

// The video studio's house inks and Tetris kit. Keep these local so the
// standalone viewer has no dependency on a neighbouring checkout.
export const COLOR = {
  sky: '#D8ECF7',
  graphite: '#2B2B48',
  muted: '#55557A',
  flash: '#FFFFFF',
  clearing: '#D8DDE5',
  paper: '#F4F8FB',
  wash: '#EAF3FA',
  rule: '#B7CAD8',
  accent: '#46409D',
  live: '#5246C6',
  rose: '#DF719B',
} as const;

export const PIECE_COLOR: Record<Piece, string> = {
  I: '#FF9CCB',
  O: '#7DBDE8',
  T: '#FFE873',
  S: '#B5A4F0',
  Z: '#8FD6A0',
  L: '#7FD3CF',
  J: '#FF9E7D',
};

export function applyTokens(root: HTMLElement): void {
  for (const [name, color] of Object.entries(COLOR)) root.style.setProperty('--' + name, color);
}
