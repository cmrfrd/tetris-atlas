// Narration: a scene is timed to its spoken lines.
//
// A scene says a line, waits for a word, and shows something; the engine
// plays the line's audio at that moment, so a rendered scene already has its
// voice. When each line started is recorded for the join, which needs it for
// subtitles and chapter marks.
import {sound, useTime, waitFor, type ThreadGenerator} from '@canvas-commons/core';

/** How long a spoken line lasts, and when each of its words starts, in seconds. */
export interface Cue {
  seconds: number;
  starts: number[];
}

export interface Spoken {
  key: string;
  text: string;
}

export interface Voice {
  /** The lines of this scene, in the order they are spoken. */
  lines: Spoken[];
  cues: Record<string, Cue>;
  /** The audio of each line, by key. */
  audio: Record<string, string>;
  /** Gain of the voice in dB. */
  gain?: number;
}

export interface Narration {
  /** Start a line, once the one before it has finished. */
  say(key: string, pause?: number): ThreadGenerator;
  /** Wait for a word or phrase of the line being spoken, or a share of it (0 to 1). */
  at(phrase: string | number, lead?: number): ThreadGenerator;
  /** Wait for the last line to finish. Fails if the scene did not say every line, in order. */
  end(pad?: number): ThreadGenerator;
}

declare global {
  interface Window {
    /** For the join: when each line of each scene starts. */
    __cues?: Record<string, {key: string; start: number}[]>;
  }
}

const bare = (word: string) => word.replace(/[.,?!:;]/g, '').toLowerCase();

export function narration(scene: string, voice: Voice): Narration {
  const text = new Map(voice.lines.map(line => [line.key, line.text]));
  const said: {key: string; start: number}[] = [];
  if (typeof window !== 'undefined') (window.__cues ??= {})[scene] = said;
  let [until, origin, current] = [0, 0, ''];
  function* holdTo(time: number): ThreadGenerator {
    const wait = time - useTime();
    if (wait > 1e-6) yield* waitFor(wait);
  }
  const cueOf = (key: string): Cue => {
    const cue = voice.cues[key];
    if (!cue || !text.has(key) || !voice.audio[key]) throw new Error(`${scene}: no line "${key}"`);
    return cue;
  };
  return {
    *say(key, pause = 0.33) {
      yield* holdTo(until);
      const cue = cueOf(key);
      [current, origin] = [key, useTime()];
      sound(voice.audio[key]!).gain(voice.gain ?? 0).play();
      said.push({key, start: origin});
      until = origin + cue.seconds + pause;
    },
    *at(phrase, lead = 0.16) {
      const cue = cueOf(current);
      let seconds: number;
      if (typeof phrase === 'number') {
        seconds = phrase * cue.seconds;
      } else {
        const words = text.get(current)!.split(/\s+/).map(bare);
        const wanted = phrase.split(/\s+/).map(bare);
        const index = words.findIndex((_, i) => wanted.every((word, j) => words[i + j] === word));
        if (index < 0) throw new Error(`${scene}: "${phrase}" is not in line "${current}"`);
        seconds = cue.starts[index]!;
      }
      yield* holdTo(origin + seconds - lead);
    },
    *end(pad = 0.3) {
      yield* holdTo(until + pad);
      const [spoken, written] = [said.map(line => line.key).join(' '), voice.lines.map(line => line.key).join(' ')];
      if (spoken !== written) throw new Error(`${scene}: said "${spoken}", but the script has "${written}"`);
    },
  };
}
