"""Frozen, independently checked source trees for ordinary Bend proof controls."""
import hashlib
import json
import posixpath
from pathlib import Path
import subprocess
import tempfile
import time


def imports(name, data):
    for line in data.decode().splitlines():
        if line.lstrip().startswith("import "):
            target = line.split()[1]
            if target != "Base":
                yield posixpath.normpath(str(Path(name).parent / target))


def source_files(project, extra_files):
    names = [Path("Tetris/Game.bend"), Path("LAWS.bend"), Path("PROOF.bend")]
    for directory in ("Rules", "Proofs", "Examples"):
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


def run_mutations(project, mutations, extra_files, repeat_positives=False):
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

    report = {"status": "RUNNING", "positivePerMutation": repeat_positives,
              "sources": file_identities(files), "checker": file_identities(checker_files),
              "baselines": [], "mutations": []}
    started = time.monotonic()
    baselines = {}


    def save_report():
        (scratch / "report.json").write_text(json.dumps(report, indent=2) + "\n")


    save_report()
    try:
        for name, old, new, law, entry, *changed_file in mutations:
            relative = changed_file[0] if changed_file else "Tetris/Game.bend"
            baseline_key = name if repeat_positives else entry
            if baseline_key not in baselines:
                baseline = scratch / "baselines" / baseline_key.removesuffix(".bend")
                write_case(baseline, files)
                got, seconds = check(baseline, entry)
                log = baseline / "positive.log"
                log.write_text(got.stdout)
                if not accepted(got):
                    raise RuntimeError(f"Positive control {name} failed:\n{got.stdout}")
                require_case(baseline, files)
                receipt = {"entry": entry, "case": str(baseline.relative_to(scratch)),
                           "seconds": seconds, "logSha256": hashlib.sha256(log.read_bytes()).hexdigest()}
                baselines[baseline_key] = receipt
                report["baselines"].append(receipt)
            positive = baselines[baseline_key]
            require_case(scratch / positive["case"], files)

            # Independent full copies and exact byte comparison keep a stale or
            # incomplete case from borrowing another entry's positive verdict.
            case = scratch / name
            write_case(case, files)
            mutated = target_sources[relative].replace(old, new, 1).encode()
            (case / relative).write_bytes(mutated)
            require_case(case, files | {relative: mutated})
            got, seconds = check(case, entry)
            log = case / "rejection.log"
            log.write_text(got.stdout)
            location = "Laws." + law if entry == "PROOF.bend" else law
            if not rejected(got, location):
                raise RuntimeError(f"Mutation {name} was not rejected at {location}:\n{got.stdout}")
            require_case(case, files | {relative: mutated})
            kind = "certificate" if changed_file else "core"
            report["mutations"].append({"name": name, "entry": entry, "target": relative,
                "kind": kind, "expectedLocation": location, "positive": positive["case"],
                "seconds": seconds, "mutatedSha256": hashlib.sha256(mutated).hexdigest(),
                "logSha256": hashlib.sha256(log.read_bytes()).hexdigest()})
            save_report()
            print(f"Rejected {kind} mutation {name}: {law}", flush=True)

        # A source or checker edit while the suite runs invalidates this run.
        if source_files(project, extra_files) != files:
            raise RuntimeError("Project proof sources changed during the mutation suite.")
        for name, data in checker_files.items():
            if (project / name).read_bytes() != data:
                raise RuntimeError(f"Checker input changed during the run: {name}")
        for positive in baselines.values():
            require_case(scratch / positive["case"], files)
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
