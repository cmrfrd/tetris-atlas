import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {closeSync, fstatSync, openSync, readSync} from "node:fs";

const pairs = 5;
const columns = 2 * pairs;
const columnLimit = 1 << 20;
const columnMask = columnLimit - 1;
const rawStride = 4 * columns;
const packedStride = 5 * pairs;
const readRows = 4096;
const maxSourceRows = 600_000;
const defaultBackingLimit = rawStride * maxSourceRows + (1 << 21) * 4;

function hash(words) {
    let value = 0x811c9dc5;
    for (let i = 0; i < columns; i++) {
        const word = words[i];
        if (!Number.isInteger(word) || word < 0 || word >= columnLimit) return null;
        value = Math.imul(value ^ word, 0x01000193);
    }
    return (value ^ (value >>> 16)) >>> 0;
}

function pairWord(left, right) {
    return (left | (right << 20)) >>> 0;
}

export function loadCompactBoardIndex(parts, backingLimit = defaultBackingLimit) {
    assert(Array.isArray(parts) && parts.length > 0);
    assert(Number.isSafeInteger(backingLimit) && backingLimit <= defaultBackingLimit && backingLimit >= 4);
    let size = 0;
    for (const part of parts) {
        assert(Number.isInteger(part.rows) && part.rows >= 0 && part.rows <= maxSourceRows);
        assert(/^[0-9a-f]{64}$/.test(part.sha256));
        size += part.rows;
        assert(size * packedStride <= backingLimit);
    }
    let capacity = 1;
    while (capacity < 2 * size) capacity *= 2;
    const backingBytes = packedStride * size + 4 * capacity;
    assert(backingBytes <= backingLimit, "board-index backing cap");

    const low = new Uint32Array(size * pairs);
    const high = new Uint8Array(size * pairs);
    const slots = new Uint32Array(capacity);
    const mask = capacity - 1;

    function match(words, offset) {
        for (let pair = 0; pair < pairs; pair++) {
            const right = words[pair * 2 + 1];
            if (low[offset + pair] !== pairWord(words[pair * 2], right) ||
                high[offset + pair] !== right >>> 12) return false;
        }
        return true;
    }

    function position(words, code) {
        let slot = code & mask;
        while (slots[slot] && !match(words, (slots[slot] - 1) * pairs)) {
            slot = (slot + 1) & mask;
        }
        return slot;
    }

    const input = Buffer.allocUnsafe(rawStride * readRows);
    const words = new Uint32Array(columns);
    let stored = 0;
    for (const part of parts) {
        const byteCount = rawStride * part.rows;
        const digest = createHash("sha256");
        const handle = openSync(part.file, "r");
        try {
            const info = fstatSync(handle);
            assert(info.isFile() && info.size === byteCount, "invalid carrier size");
            for (let base = 0; base < byteCount; base += input.length) {
                const length = Math.min(byteCount - base, input.length);
                for (let read = 0; read < length;) {
                    const count = readSync(handle, input, read, length - read, base + read);
                    assert(count > 0, "truncated board carrier");
                    read += count;
                }
                digest.update(input.subarray(0, length));
                for (let offset = 0; offset < length; offset += rawStride) {
                    for (let x = 0; x < columns; x++) {
                        words[x] = input.readUInt32LE(offset + 4 * x);
                    }
                    const code = hash(words);
                    assert(code !== null, "column exceeds playable bits");
                    const slot = position(words, code);
                    assert.equal(slots[slot], 0, "duplicate board");
                    for (let pair = 0; pair < pairs; pair++) {
                        const right = words[pair * 2 + 1];
                        low[stored * pairs + pair] = pairWord(words[pair * 2], right);
                        high[stored * pairs + pair] = right >>> 12;
                    }
                    slots[slot] = ++stored;
                }
            }
            assert.equal(fstatSync(handle).size, byteCount, "changed board carrier");
            assert.equal(digest.digest("hex"), part.sha256, "board carrier digest");
        } finally {
            closeSync(handle);
        }
    }
    assert.equal(stored, size);
    return {
        size,
        backingBytes,
        has(words) {
            const code = hash(words);
            return code !== null && slots[position(words, code)] !== 0;
        },
        *rows() {
            for (let offset = 0; offset < low.length; offset += pairs) {
                const words = Array(columns);
                for (let pair = 0; pair < pairs; pair++) {
                    const word = low[offset + pair];
                    words[pair * 2] = word & columnMask;
                    words[pair * 2 + 1] = (word >>> 20) | (high[offset + pair] << 12);
                }
                yield words;
            }
        },
    };
}
