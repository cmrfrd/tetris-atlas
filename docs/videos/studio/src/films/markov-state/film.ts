// The Markov-state film, "What does a perfect Tetris player need to remember?":
// its script, its voice (the earlier series' checked recording, brought in
// when the series was rebuilt), and its cue times.
import {film, lineUrls} from '../../components/base/film';
import {type Cue} from '../../components/base/narration';
import cues from './cues.json';
import script from './script.json';

const audio = lineUrls(import.meta.glob<string>('./assets/audio/*.wav', {eager: true, query: '?url', import: 'default'}));

export const {CHAPTERS, chapter} = film(script, cues as Record<string, Cue>, audio);
