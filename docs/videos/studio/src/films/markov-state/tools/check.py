"""Check the numbers and statements behind the Markov-state film and write what its scenes draw.

    python3 src/films/markov-state/tools/check.py [path to the tetris-proofs checkout]

Reads proofs/Proofs/Markov.lean from the branch feat/markov-state (with git, so nothing is checked
out), checks that every theorem the film names is there and that the file skips no proof, and keeps
the statements the film shows as written. Replays the film's boards with the board model
(tools/model.py): the example state, the move `step` makes from it, and the two games of
`board_alone_insufficient`, checking that the games build the same cells and leave different bags;
and the first twelve moves of a real game (the first game of CountSet.lean) for a history that grows.
Writes src/films/markov-state/data/markov.json. This does not build the Lean file: the branch's
last commit is recorded so the film can say exactly which version it describes.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

FILM = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FILM.parents[2] / "tools"))
from model import FOURS_GAME, Sim  # noqa: E402

OUT = FILM / "data/markov.json"
BRANCH = "feat/markov-state"
FILE = "proofs/Proofs/Markov.lean"
NAMES = ["game_is_markov", "same_state_same_futures", "same_state_same_capped_futures", "board_alone_insufficient",
         "bitsEquiv", "standard_state_card", "standard_with_terminal_card", "history_survival_iff_memoryless",
         "drawProbability", "drawProbability_sum", "decision_phase_bag_update", "endpoint_append"]
# The example state the film keeps (one hole), the move it steps with, and the two games of board_alone_insufficient.
KEEP = [("I", 0, 4), ("S", 0, 0), ("O", 0, 8), ("T", 2, 5)]
STEP = ("L", 3, 2)
# The same four placements in another order: a different history with the same endpoint.
OTHER = [KEEP[1], KEEP[0], KEEP[2], KEEP[3]]
GAME_ONE = [("J", 3, 0), ("L", 1, 2)]
GAME_TWO = [("I", 0, 0), ("O", 0, 1)]


def replay(moves, sim=None):
    sim = sim or Sim()
    steps = []
    for move in moves:
        landed, full = sim.place(move)
        sim.clear(full)
        steps.append(dict(piece=move[0], cells=sorted([c, r] for c, r in landed), clears=list(full)))
    return sim, steps


def holes(sim):
    return sum(1 for c in range(10) for r in range(sim.height(c)) if (c, r) not in sim.cells)


def statement(text, name):
    start = text.index(f"theorem {name}")
    end = text.index(":=", start)
    return [line.rstrip() for line in text[start:end].rstrip().splitlines()]


def main(proofs):
    git = lambda *args: subprocess.run(["git", "-C", str(proofs), *args], capture_output=True, text=True, check=True).stdout
    text = git("show", f"{BRANCH}:{FILE}")
    commit, date = git("log", "-1", "--format=%H %cs", BRANCH, "--", FILE).split()
    for name in NAMES:
        assert re.search(rf"\b(theorem|def|abbrev) {name}\b", text), name
    assert not re.search(r"\b(sorry|admit)\b", text), "the file skips a proof"
    assert "2 ^ 207" in text and "2 ^ 207 + 1" in text
    # The memoryless player is the library's safeSolver, defined in Safety/SafeSet.lean.
    assert "safeSolver" in text and "noncomputable def safeSolver" in git("show", f"{BRANCH}:proofs/Proofs/Safety/SafeSet.lean")
    # A terminal state and three bits for the announced piece: (2^207 + 1) states times 7 pieces fit in 2^210.
    assert (2 ** 207 + 1) * 7 <= 2 ** 210
    # The example state, with one hole, and the move step makes from it.
    sim, keep = replay(KEEP)
    assert holes(sim) == 1 and sim.count == 16
    bag = sorted(sim.bag)
    other, other_steps = replay(OTHER)
    assert other.cells.keys() == sim.cells.keys() and other.bag == sim.bag, "the other history must end in the same state"
    _, step = replay([STEP], sim)
    # The two games: the same eight cells, no holes, and only the first can still draw an I.
    one, game_one = replay(GAME_ONE)
    two, game_two = replay(GAME_TWO)
    assert set(one.cells) == set(two.cells) and one.count == 8 and holes(one) == holes(two) == 0
    assert "I" in one.bag and "I" not in two.bag
    data = dict(
        keep=keep, keepBag=bag, other=other_steps, step=step, stepBag=sorted(sim.bag),
        longer=replay(FOURS_GAME[:12])[1],
        gameOne=game_one, gameTwo=game_two, bagOne=sorted(one.bag), bagTwo=sorted(two.bag),
        bits=dict(board=200, bag=7, state=207, terminal="2^207 + 1", piece=3, bound=210),
        statements={name: statement(text, name) for name in ["game_is_markov", "board_alone_insufficient", "history_survival_iff_memoryless", "standard_state_card"]},
        source=dict(path=FILE, branch=BRANCH, commit=commit, date=date),
    )
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"{len(NAMES)} names found in {FILE} at {BRANCH} {commit[:8]} ({date}); no proof skipped; "
          f"example state 16 cells, 1 hole; the two games share 8 cells, bags {''.join(one.bag and sorted(one.bag))} and {''.join(sorted(two.bag))}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else FILM.parents[6] / "tetris-atlas-proofs")
