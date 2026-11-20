.PHONY: bootstrap check test bench compare guide version verdict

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
