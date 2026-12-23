import '@fontsource/inconsolata/latin-400.css';
import '@fontsource/stix-two-text/latin-400-italic.css';
import '@fontsource/stix-two-text/latin-400.css';
// Superscripts, subscripts, ℕ, arrows and logic signs: the Latin subsets lack
// them, so they come from the full STIX Two fonts (tools/font-extras.py).
import './fonts-extra.css';

/** One character from each extra face, so that loading them is asked for by name. */
const EXTRAS = '⁰₂ℕ→∃';

// Canvas text falls back silently if a face is not loaded yet, so wait for
// every face the scenes use before the first frame is drawn. A face limited
// to a range of characters loads only when a page asks for those characters.
await Promise.all([
  ...['37px "STIX Two Text"', 'italic 37px "STIX Two Text"', '30px "Inconsolata"'].map(font => document.fonts.load(font)),
  ...['37px "STIX Two Text"', '30px "Inconsolata"'].map(font => document.fonts.load(font, EXTRAS)),
]);
