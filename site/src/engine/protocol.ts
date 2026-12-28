import type { Piece } from './pieces';
import type { DrawDepth, Edge, Vertex } from './routes';
import type { IndexedStart, Snapshot } from './session';

export type PlayCommand =
  | { type: 'start'; token: number; at?: IndexedStart | 'random' }
  | { type: 'draw'; token: number; pieces: Piece[] }
  | { type: 'back'; token: number };

export type ToWorker =
  | { type: 'load' }
  | { type: 'expand'; request: number; root: Vertex; depth: DrawDepth }
  | (PlayCommand & { depth?: DrawDepth });

export interface Expansion {
  depth: DrawDepth;
  replies?: Map<string, Edge[]>;
}

export type FromWorker =
  | { type: 'ready'; boards: number }
  | { type: 'scene'; token: number; snapshot: Snapshot; current: Vertex; expansion?: Expansion }
  | { type: 'branches'; request: number; replies?: Map<string, Edge[]> }
  | { type: 'failed'; reason: 'data' | 'play' };
