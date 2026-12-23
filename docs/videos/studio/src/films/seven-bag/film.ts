// The seven-bag film: its script, its voice, and its cue times. A chapter is
// one scene, timed to its spoken lines (base/film.ts).
import {film, lineUrls} from '../../components/base/film';
import {type Cue} from '../../components/base/narration';
import cues from './cues.json';
import script from './script.json';

const audio = lineUrls(import.meta.glob<string>('./assets/audio/*.wav', {eager: true, query: '?url', import: 'default'}));

export const {CHAPTERS, chapter} = film(script, cues as Record<string, Cue>, audio);
