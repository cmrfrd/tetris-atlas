"""One complete entry list for ordinary and optional kernel proof gates."""
from proof_cases import imports

ENTRIES = ("PROOF.bend", "Examples/ALL.bend",
           "Examples/T24Return.bend", "Examples/T24LeafJReturn.bend")


def closure(files, entries):
    pending = list(entries)
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        if name not in files:
            raise RuntimeError(f"Missing proof source: {name}")
        seen.add(name)
        pending.extend(imports(name, files[name]))
    return seen


def require_coverage(files, entries=ENTRIES):
    if len(set(entries)) != len(entries):
        raise RuntimeError("Duplicate proof entries.")
    reached = closure(files, entries)
    missing = sorted(files.keys() - reached)
    if missing:
        raise RuntimeError(f"Bend sources outside the checked entries: {missing}")
    return reached
