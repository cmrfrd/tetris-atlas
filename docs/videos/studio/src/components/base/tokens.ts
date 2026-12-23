// The house style's values: the "soft and outlined" look. Nothing here knows
// about any one subject; a video's kit gives the accents their meanings.

export const COLOR = {
  /** The main ground: looking at the subject. */
  sky: '#D8ECF7',
  /** The other ground: stepping back from the subject. Recaps, formal statements, and the slides that divide or close a video. */
  lilac: '#E7DEF6',
  /** Text, lines and outlines. Dark, slightly softened. */
  ink: '#2B2B48',
  /**
   * Secondary text that must still be read: captions, axis labels, notes.
   * 5.8 to 1 against sky and 5.4 to 1 against lilac. Never used to mean
   * "not the focus"; that is `STEP_BACK`.
   */
  second: '#55557A',
  /** A flash of white at the instant something completes. Never a lasting fill. */
  flash: '#FFFFFF',
} as const;

/**
 * Seven pastel fills, named by hue. Each is outlined in ink where it is used.
 * A video gives a colour one meaning and keeps it; the kit of that video says
 * which (for Tetris, the seven pieces: `PIECE_COLOR` in the Tetris kit).
 */
export const ACCENT = {
  rose: '#FF9CCB',
  blue: '#7DBDE8',
  yellow: '#FFE873',
  violet: '#B5A4F0',
  green: '#8FD6A0',
  teal: '#7FD3CF',
  coral: '#FF9E7D',
} as const;

/** The frame is 32 by 18 units of 60 px at 1920 by 1080. */
export const U = 60;
export const FRAME = {width: 32 * U, height: 18 * U} as const;

/**
 * The type scale, in pixels. `fine` (30 px) is the floor: sources, keys, the smallest labels.
 * `small` is for labels inside a diagram; `text` is running text; `code` is a listing.
 */
export const TYPE = {fine: 0.5 * U, small: 0.56 * U, text: 0.62 * U, large: 0.92 * U, title: 1.24 * U, display: 1.7 * U, code: 40} as const;
export const FONT = {serif: 'STIX Two Text', mono: 'Inconsolata'} as const;

/**
 * Three stroke weights, each with a job, all with round ends and joins.
 * LINE: outlines, arrows, axes, anything drawn on its own.
 * FINE: one line among many (the edges of a fan, the outline of a miniature).
 * HAIR: a guide behind the content (grid lines, a ring that only places things).
 */
export const LINE = 5;
export const FINE = 3;
export const HAIR = 2;
/** A coloured line is cased in ink, like every filled shape: an ink line this wide lies under it. */
export const CASING = LINE + 6;
/** The dash of an outline that is still open, or an empty slot. */
export const DASH = [14, 14];
/** Corner radius for boxes, tiles and markers. Tetris cells stay square. */
export const RADIUS = U / 8;
/**
 * Focus: whatever the narration is about stays at full strength and
 * everything else steps back to this opacity.
 */
export const STEP_BACK = 0.4;
/** How far a thing slides as it fades in. */
export const SLIDE = 0.4 * U;

/**
 * Seconds, for the move of one element, with one easing. A process shown as it happens (a curve
 * drawn over its data, a count running, a run of pieces, the camera) takes as long as it needs.
 */
export const TIME = {quick: 1 / 3, move: 2 / 3, slow: 1} as const;

/** A pentatonic scale in cents above the one recorded note. */
export const SCALE = [0, 200, 400, 700, 900, 1200] as const;

/** Top-left unit coordinates to the engine's centred pixels. */
export const px = (ux: number, uy: number): [number, number] => [
  ux * U - FRAME.width / 2,
  uy * U - FRAME.height / 2,
];
