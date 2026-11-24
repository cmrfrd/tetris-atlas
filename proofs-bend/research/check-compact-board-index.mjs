import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {mkdtempSync, rmSync, writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";

import {loadCompactBoardIndex} from "./compact-board-index.mjs";

const directory = mkdtempSync(join(tmpdir(), "tetris-compact-index-"));
function carrier(name, boards) {
    const file = join(directory, name);
    const bytes = Buffer.alloc(40 * boards.length);
    for (const [i, row] of boards.entries()) {
        for (const [j, word] of row.entries()) bytes.writeUInt32LE(word, (10 * i + j) * 4);
    }
    writeFileSync(file, bytes);
    return {file, rows:boards.length, sha256:createHash("sha256").update(bytes).digest("hex")};
}
try {
    const empty = Array(10).fill(0);
    const board = [0xfffff, 0x84217, 0x10000, 0xff005, 0x012ab, 0xc0111, 0x12345, 0x54321, 0xaaaaa, 0x55555];
    const changed = board.with(9, 0x55554);
    const zero = carrier("zero", []);
    const left = carrier("left", [empty, board]);
    const right = carrier("right", [changed]);
    const parts = [zero, left, right];
    const index = loadCompactBoardIndex(parts);
    assert.equal(index.size, 3);
    assert.deepEqual([...index.rows()], [empty, board, changed]);
    assert([empty, board, changed].every(words => index.has(words)));
    assert(!index.has(board.with(9, 0x155555)));
    assert(!index.has(board.with(9, 0x55556)));
    assert(!index.has(board.slice(0, 9)));
    assert(!loadCompactBoardIndex([zero], 4).has(empty));
    assert.equal(loadCompactBoardIndex(parts, index.backingBytes).size, 3);
    assert.throws(() => loadCompactBoardIndex(parts, index.backingBytes - 1), /backing cap/);
    assert.throws(() => loadCompactBoardIndex([left, left]), /duplicate board/);
    assert.throws(() => loadCompactBoardIndex([{...left, sha256:zero.sha256}]), /carrier digest/);
    assert.throws(() => loadCompactBoardIndex([{...left, rows:1}]), /carrier size/);
    const overflow = carrier("overflow", [board.with(2, 1 << 20)]);
    assert.throws(() => loadCompactBoardIndex([overflow]), /column exceeds playable bits/);
    console.log("PASS_COMPACT_BOARD_INDEX_CONTROLS");
} finally {
    rmSync(directory, {recursive:true, force:true});
}
