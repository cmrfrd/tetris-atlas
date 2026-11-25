"""Frozen, independently checked source trees for ordinary Bend proof controls."""
from concurrent.futures import ThreadPoolExecutor

import hashlib
import json
import posixpath
import re
from pathlib import Path
import subprocess
import tempfile
import time


def bounded_map(function, values, jobs):
    """Keep at most two bounded checker subprocesses active; preserve input order."""
    if jobs not in (1, 2):
        raise ValueError("Proof jobs must be 1 or 2.")
    if jobs == 1:
        yield from map(function, values)
        return
    pool = ThreadPoolExecutor(max_workers=jobs)
    try:
        yield from pool.map(function, values)
    finally:
        # On an error, cancel queued work and join the at-most-two bounded checks.
        pool.shutdown(wait=True, cancel_futures=True)


def imports(name, data):
    for line in data.decode().splitlines():
        if line.lstrip().startswith("import "):
            target = line.split()[1]
            if target != "Base":
                yield posixpath.normpath(str(Path(name).parent / target))


def source_files(project, extra_files):
    names = [Path("LAWS.bend"), Path("PROOF.bend")]
    for directory in ("Tetris", "Proofs", "Examples"):
        names.extend(file.relative_to(project)
                     for file in (project / directory).rglob("*.bend"))
    files = {str(name): (project / name).read_bytes() for name in sorted(names)}
    if files.keys() & extra_files.keys():
        raise RuntimeError("An extra control would replace a project source.")
    files |= extra_files
    for name, data in files.items():
        if Path(name).is_absolute() or ".." in Path(name).parts or not name.endswith(".bend"):
            raise RuntimeError(f"Proof source needs a local Bend path: {name}")
        for imported in imports(name, data):
            if imported not in files:
                raise RuntimeError(f"Import outside the frozen proof sources: {name}: {imported}")
    return files


def file_identities(files):
    return {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in sorted(files.items())}


def write_case(case, files):
    case.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        file = case / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
    require_case(case, files)


def require_case(case, files):
    actual = {str(file.relative_to(case)): file.read_bytes()
              for file in case.rglob("*.bend")}
    if actual != files:
        different = sorted(name for name in actual.keys() | files.keys()
                           if actual.get(name) != files.get(name))
        raise RuntimeError(f"Proof source snapshot mismatch in {case}: {different}")


def accepted(result):
    return result.returncode == 0 and "ALL PROOFS CHECK" in result.stdout.splitlines()


def rejected(result, location):
    lines = result.stdout.splitlines()
    return (result.returncode != 0 and "SOME PROOFS FAIL" in lines
            and f"Location: {location}" in lines)


def public_sections(data, kind):
    """Accept only the declaration-only root format; never guess at new syntax."""
    imports_by_alias, sections = {}, {}
    current = None
    for line in data.decode().splitlines(keepends=True):
        code = line.split("#", 1)[0].rstrip()
        if not code.strip():
            if current is not None:
                sections[current] += line
            continue
        if line[0].isspace():
            if current is None:
                raise RuntimeError("Indented text outside a public declaration.")
            sections[current] += line
            continue
        imported = re.fullmatch(r"import (Base|\S+ as [A-Za-z_][A-Za-z_0-9]*)", code)
        if imported and current is None:
            alias = "Base" if code == "import Base" else code.split()[-1]
            if alias in imports_by_alias:
                raise RuntimeError(f"Duplicate public import: {alias}")
            imports_by_alias[alias] = line
            continue
        pattern = r"law ([A-Za-z_][A-Za-z_0-9]*):" if kind == "law" else r"def Laws\.([A-Za-z_][A-Za-z_0-9]*)\(.*"
        declared = re.fullmatch(pattern, code)
        if not declared or declared[1] in sections:
            raise RuntimeError(f"Unsupported or duplicate public declaration: {code}")
        current = declared[1]
        sections[current] = line
    return imports_by_alias, sections


def public_slice(files, law):
    """Copy exact public statements/bodies, retaining referenced public laws too."""
    law_imports, laws = public_sections(files["LAWS.bend"], "law")
    proof_imports, proofs = public_sections(files["PROOF.bend"], "proof")
    if laws.keys() != proofs.keys():
        raise RuntimeError("Public statements and implementations do not match.")
    selected, pending = set(), [law]
    while pending:
        name = pending.pop()
        if name in selected:
            continue
        if name not in laws:
            raise RuntimeError(f"Missing public law: {name}")
        selected.add(name)
        pending.extend(re.findall(r"\bLaws\.([A-Za-z_][A-Za-z_0-9]*)", laws[name] + proofs[name]))

    def render(imports_by_alias, sections):
        body = "\n".join(text for name, text in sections.items() if name in selected)
        needed = set(re.findall(r"\b([A-Za-z_][A-Za-z_0-9]*)\.", body)) | {"Base"}
        return ("".join(text for alias, text in imports_by_alias.items() if alias in needed)
                + "\n" + body).encode()

    return files | {"LAWS.bend": render(law_imports, laws),
                    "PROOF.bend": render(proof_imports, proofs)}


def run_mutations(project, mutations, extra_files, repeat_positives=False, whole_public=False, jobs=1):
    """Check fresh per-entry baselines and every isolated mutant, retaining evidence."""
    scratch = Path(tempfile.mkdtemp(prefix="bend-mutations-", dir=project.parent / "artifacts"))

    def check(case, entry):
        # check.py keeps the same ten-CPU / sixty-wall limits for every invocation.
        for name, data in checker_files.items():
            if (project / name).read_bytes() != data:
                raise RuntimeError(f"Checker input changed during the run: {name}")
        start = time.monotonic()
        result = subprocess.run(["python3", str(project / "scripts" / "check.py"),
                                 str(case / entry), "--check-only"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, check=False)
        return result, time.monotonic() - start

    # Freeze all inputs once. No positive verdict is imported from another run.
    files = source_files(project, extra_files)
    checker_names = ("scripts/check.py", "scripts/bend", "scripts/common.sh",
                     "scripts/check-mutations.py", "scripts/proof_cases.py", "toolchain.env")
    checker_files = {name: (project / name).read_bytes() for name in checker_names}

    # Resolve every selector before starting any proof. All cases use the same bytes.
    target_sources = {}
    seen_names = set()
    for name, old, new, law, entry, *changed_file in mutations:
        relative = changed_file[0] if changed_file else "Tetris/Game.bend"
        if name in seen_names or Path(name).name != name or name in (".", "..", "baselines"):
            raise RuntimeError(f"Mutation needs a distinct local name: {name}")
        seen_names.add(name)
        if entry not in files or relative not in files:
            raise RuntimeError(f"Mutation {name} names a source outside the snapshot.")
        target_sources[relative] = files[relative].decode()
        if target_sources[relative].count(old) != 1 or old == new:
            raise RuntimeError(f"Mutation {name} needs one changed site; update it for the final core.")

    report = {"status": "RUNNING", "jobs": jobs, "positivePerMutation": repeat_positives, "wholePublic": whole_public,
              "sources": file_identities(files), "checker": file_identities(checker_files),
              "baselines": [], "mutations": []}
    started = time.monotonic()
    baselines = {}


    def save_report():
        (scratch / "report.json").write_text(json.dumps(report, indent=2) + "\n")


    baseline_cases = {}
    prepared = []
    for mutation in mutations:
        name, old, new, law, entry, *changed_file = mutation
        focused = entry == "PROOF.bend" and not whole_public
        key = name if repeat_positives else (f"public/{law}" if focused else entry)
        if key not in baseline_cases:
            case_files = public_slice(files, law) if focused else files
            baseline_cases[key] = (name, entry, law if focused else None, case_files)
        prepared.append((mutation, key))

    def positive(item):
        key, (name, entry, law, case_files) = item
        baseline = scratch / "baselines" / key.removesuffix(".bend")
        write_case(baseline, case_files)
        got, seconds = check(baseline, entry)
        log = baseline / "positive.log"
        log.write_text(got.stdout)
        if not accepted(got):
            raise RuntimeError(f"Positive control {name} failed:\n{got.stdout}")
        require_case(baseline, case_files)
        return key, {"entry": entry, "law": law,
                     "generated": file_identities({key: case_files[key] for key in ("LAWS.bend", "PROOF.bend")}) if law else {},
                     "case": str(baseline.relative_to(scratch)),
                     "seconds": seconds, "logSha256": hashlib.sha256(log.read_bytes()).hexdigest()}

    def negative(item):
        mutation, key = item
        name, old, new, law, entry, *changed_file = mutation
        relative = changed_file[0] if changed_file else "Tetris/Game.bend"
        case_files = baseline_cases[key][3]
        positive = baselines[key]
        require_case(scratch / positive["case"], case_files)
        # Every worker gets a full independent copy; no source or receipt is shared
        # mutably. Only the coordinator below updates the report.
        case = scratch / name
        mutated = target_sources[relative].replace(old, new, 1).encode()
        mutated_files = files | {relative: mutated}
        if entry == "PROOF.bend" and not whole_public:
            mutated_files = public_slice(mutated_files, law)
        if mutated_files == case_files:
            raise RuntimeError(f"Mutation {name} disappeared from the selected law.")
        write_case(case, mutated_files)
        got, seconds = check(case, entry)
        log = case / "rejection.log"
        log.write_text(got.stdout)
        location = "Laws." + law if entry == "PROOF.bend" else law
        if not rejected(got, location):
            raise RuntimeError(f"Mutation {name} was not rejected at {location}:\n{got.stdout}")
        require_case(case, mutated_files)
        return {"name": name, "entry": entry, "target": relative,
                "kind": "certificate" if changed_file else "core", "expectedLocation": location,
                "positive": positive["case"], "seconds": seconds,
                "mutatedSha256": hashlib.sha256(mutated_files[relative]).hexdigest(),
                "sourceMutationSha256": hashlib.sha256(mutated).hexdigest(),
                "logSha256": hashlib.sha256(log.read_bytes()).hexdigest()}

    save_report()
    try:
        # Complete fresh positives before any mutant can borrow them. The map is
        # immutable during the negative phase, including for shared-entry cases.
        for key, receipt in bounded_map(positive, baseline_cases.items(), jobs):
            baselines[key] = receipt
            report["baselines"].append(receipt)
            save_report()
        for receipt in bounded_map(negative, prepared, jobs):
            report["mutations"].append(receipt)
            save_report()
            print(f"Rejected {receipt['kind']} mutation {receipt['name']}: {receipt['expectedLocation']}", flush=True)

        # A source or checker edit while the suite runs invalidates this run.
        if source_files(project, extra_files) != files:
            raise RuntimeError("Project proof sources changed during the mutation suite.")
        for name, data in checker_files.items():
            if (project / name).read_bytes() != data:
                raise RuntimeError(f"Checker input changed during the run: {name}")
        for positive in baselines.values():
            require_case(scratch / positive["case"], public_slice(files, positive["law"]) if positive["law"] else files)
        report["status"] = "PASS_ALL_ISOLATED_MUTATIONS"
    except BaseException as error:
        report["status"] = "FAILED"
        report["error"] = str(error)
        raise
    finally:
        report["seconds"] = time.monotonic() - started
        save_report()
    print(f"Positive proof checks: {len(baselines)}; isolated mutations: {len(mutations)}; report: {scratch / 'report.json'}")
    return scratch / "report.json"
