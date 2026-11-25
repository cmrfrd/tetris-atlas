.PHONY: bootstrap check test test-inverse-programs test-inverse-carrier test-compact-board-index test-proof-cases test-proof-entries test-native-return test-sqlite test-sqlite-dag test-sqlite-bounded-dag test-state-universe test-boundary-interface test-disk-suffix-plans test-bounded-suffix-plans test-suffix-root-bank test-return-obstruction test-return-obstruction-forest test-membership-bits bench compare guide version verdict research-cycle research-return

bootstrap:
	./scripts/bootstrap.sh

CHECK_JOBS ?= 2

check:
	python3 ./scripts/check-proof-entries.py --jobs $(CHECK_JOBS)

test: check test-proof-cases test-proof-entries test-compact-board-index
	python3 ./research/check-inverse-carrier.py
	python3 ./research/check-inverse-programs.py
	./scripts/check-negative.sh
	python3 ./scripts/check-mutations.py --jobs $(CHECK_JOBS)
	./scripts/check-game.sh
	./scripts/check-solid.sh
	./scripts/check-potential.sh
	./scripts/check-return.sh
	./scripts/check-bounded-return.sh
	./scripts/check-return-budget.sh

test-inverse-programs:
	python3 ./research/check-inverse-programs.py

test-inverse-carrier:
	python3 ./research/check-inverse-carrier.py

test-compact-board-index:
	bun --smol --no-env-file --config=scripts/bunfig.toml --no-install ./research/check-compact-board-index.mjs

test-proof-cases:
	python3 ./scripts/check-proof-cases.py

test-proof-entries:
	python3 ./scripts/check-proof-entry-controls.py

# Optional native producer integration; requires the native compiler toolchain.
test-native-return:
	./scripts/check-native-return.sh

# Optional native SQLite compatibility checks. Use a fresh artifact path.
SQLITE_OUT ?= ../artifacts/sqlite-check
test-sqlite:
	python3 ./research/check-sqlite.py "$(SQLITE_OUT)"

SQLITE_DAG_OUT ?= ../artifacts/sqlite-dag-check
test-sqlite-dag:
	python3 ./research/check-sqlite-dag.py "$(SQLITE_DAG_OUT)"

SQLITE_BOUNDED_OUT ?= ../artifacts/sqlite-bounded-dag-check
test-sqlite-bounded-dag:
	python3 ./research/check-sqlite-bounded-dag.py "$(SQLITE_BOUNDED_OUT)"

STATE_UNIVERSE_OUT ?= ../artifacts/state-universe-check
test-state-universe:
	python3 ./research/check-state-universe.py "$(STATE_UNIVERSE_OUT)"

BOUNDARY_INTERFACE_OUT ?= ../artifacts/boundary-interface-check
test-boundary-interface:
	python3 ./research/check-boundary-interface.py "$(BOUNDARY_INTERFACE_OUT)"

DISK_PLANS_OUT ?= ../artifacts/disk-plan-check
test-disk-suffix-plans:
	bun --smol --no-env-file --config=scripts/bunfig.toml --no-install ./research/check-disk-suffix-plans.mjs "$(DISK_PLANS_OUT)"

BOUNDED_PLANS_OUT ?= ../artifacts/bounded-suffix-plan-check
test-bounded-suffix-plans:
	bun --smol --no-env-file --config=scripts/bunfig.toml --no-install ./research/check-bounded-suffix-plans.mjs "$(BOUNDED_PLANS_OUT)"

SUFFIX_ROOT_BANK_OUT ?= ../artifacts/suffix-root-bank-check
test-suffix-root-bank:
	python3 ./research/check-suffix-root-bank-fixtures.py "$(SUFFIX_ROOT_BANK_OUT)"

# Optional finite negative-certificate controls, using the actual compiled Game.
OBSTRUCTION_OUT ?= ../artifacts/return-obstruction-check
test-return-obstruction:
	python3 ./research/check-return-obstruction.py "$(OBSTRUCTION_OUT)"

OBSTRUCTION_FOREST_OUT ?= ../artifacts/return-obstruction-forest-check
test-return-obstruction-forest:
	python3 ./research/check-return-obstruction-forest-fixtures.py "$(OBSTRUCTION_FOREST_OUT)"

MEMBERSHIP_OUT ?= ../artifacts/membership-bits-check
MEMBERSHIP_DB ?= ../artifacts/external-exact-return/target.sqlite
MEMBERSHIP_FILTER ?= ../artifacts/external-phase-six/filter.json
test-membership-bits:
	python3 ./research/check-membership-bits.py "$(MEMBERSHIP_OUT)" --database "$(MEMBERSHIP_DB)" --descriptor "$(MEMBERSHIP_FILTER)"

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
	python3 ./scripts/check-proof-entries.py --verdict

# Offline witness search; this is separate from the proof gate.
research-cycle:
	mkdir -p ../artifacts/five-bag-search
	./scripts/bend Tetris/Game.bend -o ../artifacts/five-bag-search/game.mjs
	bun --no-env-file --config=scripts/bunfig.toml --no-install research/five-bag-search.mjs ../artifacts/five-bag-search/game.mjs 5000 ../artifacts/five-bag-search/repro.json > ../artifacts/five-bag-search/repro.log

# Bounded online search; use a new output path to retain earlier evidence.
RETURN_OUT ?= ../artifacts/parallel-return/repro
research-return:
	mkdir -p ../artifacts/parallel-return
	./scripts/bend Tetris/Game.bend -o ../artifacts/parallel-return/game.mjs
	bun --no-env-file --config=scripts/bunfig.toml --no-install research/parallel-return.mjs --engine ../artifacts/parallel-return/game.mjs --out "$(RETURN_OUT)" --depth 7 --height 3 --workers 4 --cache 8192 --work 10000000
