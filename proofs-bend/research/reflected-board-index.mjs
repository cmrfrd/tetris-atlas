import assert from "node:assert/strict";
import {loadPackedBoardIndex} from "./packed-board-index.mjs";

const columns = 10;
const maximumRows = 600_000;

export function reflectMask(mask) {
    return (mask & 19) | ((mask & 4) << 1) | ((mask & 8) >>> 1)
        | ((mask & 32) << 1) | ((mask & 64) >>> 1);
}

function byteOrderWord(word) {
    return ((word << 24) | ((word & 0xff00) << 8) | ((word >>> 8) & 0xff00) | (word >>> 24)) >>> 0;
}

// The pack orders the forty little-endian bytes, rather than numeric columns.
function reverseComesFirst(words) {
    for (let i = 0; i < columns / 2; i++) {
        const left = words[i];
        const right = words[columns - 1 - i];
        if (left !== right) return byteOrderWord(right) < byteOrderWord(left);
    }
    return false;
}

// Consume a coverage-checked pack manifest. Excluded masks have no index.
export function loadReflectedBoardIndexes(manifest) {
    assert.equal(manifest.status, "PASS_EXACT_REFLECTION_CARRIER_PACK");
    const descriptors = new Map();
    for (const [key, desc] of Object.entries(manifest.descriptors)) {
        const {mask, paired, rows} = desc;
        assert.equal(key, String(mask));
        assert(Number.isInteger(mask) && mask >= 0 && mask < 128);
        assert.equal(paired, reflectMask(mask));
        assert(mask <= paired && !descriptors.has(mask) && !descriptors.has(paired));
        assert(Number.isInteger(rows) && rows >= 0 && rows <= maximumRows);
        descriptors.set(mask, desc);
        descriptors.set(paired, desc);
    }
    const stored = new Map();
    const views = new Map();
    const reversed = new Uint32Array(columns);
    let loadedRows = 0;

    return {
        get loadedRows() { return loadedRows; },
        indexFor(mask) {
            if (views.has(mask)) return views.get(mask);
            const desc = descriptors.get(mask);
            if (desc === undefined) return undefined;
            let index = stored.get(desc.mask);
            if (index === undefined) {
                index = loadPackedBoardIndex(desc);
                stored.set(desc.mask, index);
                loadedRows += desc.rows;
            }
            const paired = desc.mask !== desc.paired;
            const view = {
                has(words) {
                    if (paired ? mask === desc.mask : !reverseComesFirst(words)) return index.has(words);
                    for (let i = 0; i < columns; i++) reversed[i] = words[columns - 1 - i];
                    return index.has(reversed);
                },
            };
            views.set(mask, view);
            return view;
        },
    };
}
