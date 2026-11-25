.PHONY: bootstrap check test guide version verdict

ENTRIES = PROOF.bend Examples/ALL.bend

bootstrap:
	./scripts/bootstrap.sh

check:
	@for entry in $(ENTRIES); do \
		printf 'Checking %s\n' "$$entry"; \
		./scripts/check.sh "$$entry" || exit 1; \
	done

test: check
	./scripts/check-negative.sh

guide:
	./scripts/bend guide

version:
	./scripts/bend version

# Optional independent kernel gate; requires the separately installed backend.
verdict:
	@for entry in $(ENTRIES); do \
		printf 'Checking kernel verdict for %s\n' "$$entry"; \
		./scripts/check.sh "$$entry" --verdict || exit 1; \
	done
