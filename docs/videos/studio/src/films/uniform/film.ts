import {film, lineUrls} from '../../components/base/film';
import type {Cue} from '../../components/base/narration';
import script from './script.json';
import cues from './cues.json';

const audio = lineUrls(import.meta.glob<string>('./assets/audio/*.wav', {eager: true, query: '?url', import: 'default'}));
export const {chapter} = film(script, cues as Record<string, Cue>, audio);
