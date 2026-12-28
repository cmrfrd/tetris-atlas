import type { Piece } from '../engine/pieces';

export const THEME_KEY = 'tetris-atlas.theme';

// The studio inks and Tetris kit stay local so the viewer works from disk.
// Keep the same piece colors and dark lettering on both backgrounds.
export const PIECE_COLOR: Record<Piece, string> = {
  I: '#FF9CCB',
  O: '#7DBDE8',
  T: '#FFE873',
  S: '#B5A4F0',
  Z: '#8FD6A0',
  L: '#7FD3CF',
  J: '#FF9E7D',
};

const light = {
  paper: '#F4F8FB',
  sky: '#D8ECF7',
  wash: '#EAF3FA',
  field: '#FFFFFF',
  surface: '#FFFFFF',
  graphite: '#2B2B48',
  muted: '#55557A',
  rule: '#B7CAD8',
  accent: '#46409D',
  live: '#5246C6',
  rose: '#DF719B',
  ink: '#2B2B48',
  flash: '#FFFFFF',
  clearing: '#D8DDE5',
  dots: '#B7CAD8',
  silhouette: '#2B2B48',
  shadow: '#2B2B4814',
  bag0: '#4943AE',
  bag1: '#05786E',
  bag2: '#A75732',
  bag3: '#8C476E',
  bag4: '#33669B',
};

export type Palette = typeof light;

const dark: Palette = {
  paper: '#121627',
  sky: '#1B263E',
  wash: '#212D45',
  field: '#101627',
  surface: '#3D5071',
  graphite: '#E2E9F7',
  muted: '#ADBBD4',
  rule: '#38455F',
  accent: '#C4B8FF',
  live: '#AC9AFF',
  rose: '#FF9CCB',
  ink: '#191C33',
  flash: '#CDD7F2',
  clearing: '#46506B',
  dots: '#647896',
  silhouette: '#A0B2D4',
  shadow: '#05081652',
  bag0: '#AD9EFF',
  bag1: '#63D6C5',
  bag2: '#FFA678',
  bag3: '#F69DC9',
  bag4: '#81C4FA',
};

export const PALETTES = { light, dark };
