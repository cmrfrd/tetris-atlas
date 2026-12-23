// What the BoardSet film draws from, written by src/films/board-set/tools/check.py from
// the archive branch and a run of the real encoder.
import data from './data/board-set.json';

/** The running example: a 2 x 2 block in the bottom-left corner, as ten column integers. */
export const KEY = data.key;
/** Its record from the real encoder: two header bytes and one payload byte. */
export const RECORD = data.record;
export const WIDTHS = data.widths;
/** Bytes: the record, the record without nibble packing, and the raw key. */
export const SIZES = {record: data.recordBytes, bytes: data.byteCandidate, raw: data.rawBytes};
/** The common directory slot: four bytes, a five-bit tag and a 27-bit offset. */
export const SLOT = data.slot;
/** Where the crate lives: archived research, not on main. */
export const ARCHIVE = data.archive;
