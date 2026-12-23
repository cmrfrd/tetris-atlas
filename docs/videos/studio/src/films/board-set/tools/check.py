"""Check the facts behind the BoardSet film and write what its scenes draw.

    python3 src/films/board-set/tools/check.py [path to the main tetris-atlas checkout]

BoardSet is not on main: it is archived research on the branch ARCHIVE. Everything here is read
from that branch with git, and the encoder is run, not quoted:

- the slot layout the narration states (four bytes: a five-bit tag and a 27-bit offset), from the
  crate's README and `lookup.rs`;
- the column type (a 32-bit integer), from the game crate on the same branch and on main;
- the running example. `arena.rs` is compiled from the branch with the pinned nightly and asked to
  encode the key [3,3,0,...,0]: the record must be 1D 20 33, three bytes, and must decode back to
  the key. It is also asked to encode [255,255,0,...,0], which has the same widths but values too
  big for a nibble: that record is the whole-byte version of the same shape, and its length is the
  "4 bytes with whole bytes" the film shows.

`arena.rs` needs two things from its sibling crates. From `tetris_game`, only the column type,
supplied here as `u32` after checking the branch says the same. From `tetris_utils`, only the macro
`repeat_idx_unroll!(@bounded N, i, { .. })`, which unrolls a loop over 0..N; it is supplied as that
plain loop (an unrolled body cannot hold `break` or `continue`, so the two run the same steps).

Writes src/films/board-set/data/board-set.json.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

FILM = Path(__file__).resolve().parent.parent
OUT = FILM / "data/board-set.json"
ARCHIVE = "experiment/board-set-archive-20261123"
CRATE = "crates/tetris-board-set"
KEY = [3, 3, 0, 0, 0, 0, 0, 0, 0, 0]
WIDE = [255, 255, 0, 0, 0, 0, 0, 0, 0, 0]

STAND_INS = {
    "tetris_game.rs": "pub mod constants { pub type BackingColType = u32; }\n",
    "tetris_utils.rs": "#[macro_export]\nmacro_rules! repeat_idx_unroll {\n"
                       "    (@bounded $N:expr, $i:ident, $b:block) => {{ for $i in 0..$N $b }};\n}\n",
}

PROBE = """#![feature(generic_const_exprs)]
#![allow(incomplete_features, dead_code, non_snake_case)]
mod arena;
fn main() {
    for key in [%s, %s] {
        let mut a = arena::Arena::<10>::new();
        let at = a.append(&key);
        let bytes: Vec<String> = a.bytes[at..a.used].iter().map(|b| format!("{b:02X}")).collect();
        println!("{} {} {:?} {}", bytes.join(" "), a.record_len(at), a.key(at), a.matches(at, &key));
    }
}
""" % (KEY, WIDE)


def run_encoder(source, toolchain):
    """Compile `arena.rs` with the probe and return, for KEY and WIDE, (record bytes, length, decoded key, matches)."""
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        (work / "arena.rs").write_bytes(source)
        (work / "probe.rs").write_text(PROBE)
        rustc = ["rustup", "run", toolchain, "rustc", "--edition", "2024"]
        for name, text in STAND_INS.items():
            (work / name).write_text(text)
            subprocess.run(rustc + ["--crate-type", "lib", "--crate-name", name[:-3], "-o", f"lib{name[:-3]}.rlib", name],
                           cwd=work, check=True)
        subprocess.run(rustc + ["-O", "--extern", "tetris_game=libtetris_game.rlib", "--extern",
                                "tetris_utils=libtetris_utils.rlib", "-L", ".", "-o", "probe", "probe.rs"], cwd=work, check=True)
        out = subprocess.run([work / "probe"], check=True, capture_output=True, text=True).stdout.splitlines()
    results = []
    for line in out:
        # "1D 20 33 3 [3, 3, 0, ...] true": the record's bytes, its length, the key it decodes to, whether it matches.
        head, tail = line.split(" [", 1)
        parts = head.split(" ")
        decoded, matches = tail.split("] ")
        results.append(([int(b, 16) for b in parts[:-1]], int(parts[-1]), [int(v) for v in decoded.split(", ")], matches == "true"))
    return results


def main(atlas):
    git = lambda *args: subprocess.run(["git", "-C", str(atlas), *args], check=True, capture_output=True).stdout
    commit, date = git("log", "-1", "--format=%H %cs", ARCHIVE, "--", CRATE).decode().split()
    readme = " ".join(git("show", f"{ARCHIVE}:{CRATE}/README.md").decode().split())
    lookup = git("show", f"{ARCHIVE}:{CRATE}/src/lookup.rs").decode()
    assert "slot occupies four bytes: five fingerprint bits and a 27-bit byte offset" in readme
    assert "const TAG_BITS: u32 = 5;" in lookup and "const COMPACT_OFFSET_BITS: u32 = u32::BITS - TAG_BITS;" in lookup
    for ref in [ARCHIVE, "main"]:
        assert "pub type BackingColType = u32;" in git("show", f"{ref}:crates/tetris-game/src/config.rs").decode(), ref
    toolchain = next(line.split('"')[1] for line in (Path(atlas) / "rust-toolchain.toml").read_text().splitlines()
                     if line.startswith("channel"))
    (record, length, decoded, matches), (wide, wide_length, wide_decoded, wide_matches) = run_encoder(
        git("show", f"{ARCHIVE}:{CRATE}/src/arena.rs"), toolchain)
    assert record == [0x1D, 0x20, 0x33] and length == 3 and decoded == KEY and matches, (record, length, decoded)
    assert wide_length == 4 and wide_decoded == WIDE and wide_matches and wide[-2:] == [0xFF, 0xFF], wide
    # By hand: the bottom two cells of a column are bits worth 1 and 2, so the column is 3; a nibble holds it,
    # and the payload byte holds both columns' nibbles.
    assert KEY[0] == 0b11 == 1 + 2 and KEY[0] < 16 and record[2] == (KEY[0] << 4) | KEY[1]
    widths = [1 if v else 0 for v in KEY]
    data = dict(key=KEY, record=record, widths=widths, recordBytes=length, byteCandidate=wide_length, rawBytes=4 * len(KEY),
                slot=dict(bytes=4, tagBits=5, offsetBits=27), archive=dict(branch=ARCHIVE, commit=commit, date=date))
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"{ARCHIVE} ({commit[:8]}, {date}): record {' '.join(f'{b:02X}' for b in record)} ({length} bytes, decodes to "
          f"the key); whole-byte record {' '.join(f'{b:02X}' for b in wide)} ({wide_length} bytes); slot 4 bytes = 5 + 27 bits")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else FILM.parents[6] / "tetris-atlas")
