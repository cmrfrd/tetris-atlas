.PHONY: bootstrap check test bench compare guide version verdict research-cycle

bootstrap:
	./scripts/bootstrap.sh

check:
	python3 ./scripts/check.py PROOF.bend --check-only

test: check
	./scripts/check-negative.sh
	python3 ./scripts/check-mutations.py
	./scripts/check-game.sh

bench:
	python3 ./scripts/bench.py

compare:
	python3 ./scripts/compare.py

guide:
	./scripts/bend guide

version:
	./scripts/bend version

# Optional upstream kernel recheck; see README for its separate dependency.
verdict:
	python3 ./scripts/check.py PROOF.bend --verdict

# Offline witness search; this is separate from the proof gate.
research-cycle:
	mkdir -p ../artifacts/five-bag-search
	./scripts/bend Tetris/Game.bend -o ../artifacts/five-bag-search/game.mjs
	bun --no-env-file --config=scripts/bunfig.toml --no-install research/five-bag-search.mjs ../artifacts/five-bag-search/game.mjs 5000 ../artifacts/five-bag-search/repro.json > ../artifacts/five-bag-search/repro.log
