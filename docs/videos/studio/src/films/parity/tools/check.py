"""Check the numbers behind the parity film and write what its scenes draw.

    python3 src/films/parity/tools/check.py [path to the tetris-proofs checkout]

Replays the two games of proofs/Proofs/Invariants/CountSet.lean with the board model (tools/model.py),
checks every count the narration states, and reads the theorem `live_count_iff` from the Lean file
so that the film shows it as written. Writes src/films/parity/data/parity.json: each game move by move
(the cells each piece lands on, the rows it clears, the count after it), the counts, and the theorem
with the commit it was read at. No network access or compiler is needed.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

FILM = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FILM.parents[2] / "tools"))
from model import FOURS_GAME, OPENING, TWOS_REST, Sim  # noqa: E402

OUT = FILM / "data/parity.json"


def replay(moves):
    """Each move as {piece, cells, clears, count}: the cells it lands on before any clear, and the count after."""
    sim, steps = Sim(), []
    for move in moves:
        landed, full = sim.place(move)
        sim.clear(full)
        steps.append(dict(piece=move[0], cells=sorted([c, r] for c, r in landed), clears=list(full), count=sim.count))
    return steps


def main(proofs):
    fours, twos = replay(FOURS_GAME), replay(OPENING + TWOS_REST)
    # The first game never clears and passes through every multiple of four up to 180.
    assert [s["count"] for s in fours] == [4 * i for i in range(1, 46)] and not any(s["clears"] for s in fours)
    # The second opens L, J, I: 4, 8, then the I fills the bottom row (12 cells) and the clear leaves 2.
    assert [s["piece"] for s in twos[:3]] == ["L", "J", "I"] and [s["count"] for s in twos[:3]] == [4, 8, 2]
    assert twos[2]["clears"] == [0] and not any(s["clears"] for s in twos[3:])
    assert [s["count"] for s in twos[2:]] == [2 + 4 * i for i in range(45)]
    counts = {0} | {s["count"] for s in fours + twos[2:]}
    evens = set(range(0, 181, 2))
    assert counts == evens and len(evens) == 91 and 20 * 9 == 180
    # Boards with an even count and no full row: (1023^20 + 1) / 2, about half of the 2^200 patterns.
    fitting = (1023 ** 20 + 1) // 2
    half = fitting / 2 ** 200
    assert 0.48 < half < 0.5
    lean = Path(proofs) / "proofs/Proofs/Invariants/CountSet.lean"
    text = lean.read_text()
    start = text.index("theorem live_count_iff")
    statement = text[start:text.index(":= by", start)].rstrip()
    assert " ".join(statement.split()) == ("theorem live_count_iff {c : ℕ} : (∃ g, Reachable GameConfig.standard g ∧ "
                                           "¬ g.lost GameConfig.standard ∧ g.board.count = c) ↔ Even c ∧ c ≤ 180")
    commit = subprocess.run(["git", "-C", str(proofs), "log", "-1", "--format=%H %cs", "--", str(lean)],
                            capture_output=True, text=True, check=True).stdout.split()
    data = dict(fours=fours, twos=twos, candidates=len(evens), fitting=str(fitting), half=round(half, 4),
                theorem=dict(path="proofs/Proofs/Invariants/CountSet.lean", lines=statement.splitlines(), commit=commit[0], date=commit[1]))
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"games of {len(fours)} and {len(twos)} moves; {len(evens)} even counts up to 180; "
          f"fitting boards {half:.4f} of 2^200; theorem at {commit[0][:8]} ({commit[1]})")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else FILM.parents[6] / "tetris-atlas-proofs")
