import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {closeSync, fstatSync, openSync, readSync} from "node:fs";
import {endianness} from "node:os";

const columns = 10;
const stride = columns * Uint32Array.BYTES_PER_ELEMENT;
const maximumRows = 600_000;

function hash(words, offset) {
    let value = 0x811c9dc5;
    for (let i = 0; i < columns; i++) {
        value = Math.imul(value ^ words[offset + i], 0x01000193);
    }
    return (value ^ (value >>> 16)) >>> 0;
}

class BoardIndex {
    #words;
    #slots;
    #mask;

    constructor(words) {
        const size = words.length / columns;
        assert(Number.isInteger(size) && size <= maximumRows);
        this.#words = words;
        this.size = size;
        let capacity = 1;
        while (capacity < 2 * size) capacity *= 2;
        this.#slots = new Uint32Array(capacity);
        this.#mask = capacity - 1;
        for (let row = 0; row < size; row++) {
            const slot = this.#position(words, row * columns);
            assert.equal(this.#slots[slot], 0, "duplicate board");
            this.#slots[slot] = row + 1;
        }
    }

    #position(words, offset) {
        let slot = hash(words, offset) & this.#mask;
        while (this.#slots[slot]) {
            const at = (this.#slots[slot] - 1) * columns;
            let matched = 0;
            while (matched < columns && words[offset + matched] === this.#words[at + matched]) {
                matched++;
            }
            if (matched === columns) break;
            slot = (slot + 1) & this.#mask;
        }
        return slot;
    }

    has(words) {
        return this.#slots[this.#position(words, 0)] !== 0;
    }

    *rows() {
        for (let offset = 0; offset < this.#words.length; offset += columns) {
            yield Array.from(this.#words.subarray(offset, offset + columns));
        }
    }
}

// Build an exact index over ten little-endian column words per board.
export function loadPackedBoardIndex(descriptor) {
    assert(Number.isInteger(descriptor.rows) && descriptor.rows >= 0 && descriptor.rows <= maximumRows);
    const expectedBytes = stride * descriptor.rows;
    const handle = openSync(descriptor.file, "r");
    let bytes;
    try {
        const info = fstatSync(handle);
        assert(info.isFile());
        assert.equal(info.size, expectedBytes);
        bytes = Buffer.allocUnsafe(expectedBytes);
        for (let offset = 0; offset < expectedBytes;) {
            const count = readSync(handle, bytes, offset, expectedBytes - offset, offset);
            assert(count > 0, "truncated board carrier");
            offset += count;
        }
        assert.equal(fstatSync(handle).size, expectedBytes);
    } finally {
        closeSync(handle);
    }
    assert.equal(createHash("sha256").update(bytes).digest("hex"), descriptor.sha256);
    // The binary layer carries canonical little-endian column words.
    if (endianness() === "LE" && bytes.byteOffset % Uint32Array.BYTES_PER_ELEMENT === 0) {
        return new BoardIndex(new Uint32Array(bytes.buffer, bytes.byteOffset, descriptor.rows * columns));
    }
    const words = new Uint32Array(descriptor.rows * columns);
    for (let i = 0; i < words.length; i++) words[i] = bytes.readUInt32LE(i * 4);
    return new BoardIndex(words);
}
