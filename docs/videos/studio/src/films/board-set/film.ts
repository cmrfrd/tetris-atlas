// The BoardSet film, "BoardSet: from cells to exact membership": its script,
// its voice (the earlier video's checked recording, brought in when it was
// rebuilt; one chapter per line), and its cue times.
import {film, lineUrls} from '../../components/base/film';
import {type Cue} from '../../components/base/narration';
import cues from './cues.json';
import script from './script.json';

const audio = lineUrls(import.meta.glob<string>('./assets/audio/*.wav', {eager: true, query: '?url', import: 'default'}));

export const {CHAPTERS, chapter} = film(script, cues as Record<string, Cue>, audio);
