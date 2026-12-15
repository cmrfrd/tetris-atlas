#!/usr/bin/env python3
"""Pack or integrity-check the frozen seven-bag witness. No game semantics live here."""
import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
import zipfile
import zlib
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCE = "dadf694f595eac3952d07ce352df6d011be219d7"
SOURCE_PATHS = ("Cargo.toml", "Cargo.lock", "LICENSE", "rust-toolchain.toml", "crates", "scripts", "proofs-bend")
VERSION = 1
FOLDER = f"tetris-atlas-7bag-v{VERSION}"
DATA = "artifacts/certificate"
CHUNKS = 47
# SHA-256 of the sorted checksum list for the frozen inputs, including evidence
# and verifier source. Never infer this value from a directory being packed.
INPUT_SHA256 = "771be71dddbe1347e7a2eb50f444ae8c89b5d2a6d4fc6364c63ab6500535af3d"
# The exact name, uncompressed size and executable mode of each ZIP member.
# Reject an unexpected layout before decompressing even the first member.
LAYOUT_SHA256 = "ce05028d212ed881fa5af80554b837f0ad51b960f8655b4a9ffd0b6973fea529"
ENTRY = ("Boundary.bend", "Opening.bend", "Closure.bend", "empty.bin", "empty.txt",
         "ends.txt", "generated.sha256", "audit-export.py")
EVIDENCE = (
    "run/logs/full.rust", "run/logs/full.bend", "run/logs/domain.bend",
    "run/logs/header-audit.log", "run/header-audit.rs", "entry-zero/Closure.verdict.log",
    "integrated-controls.log", "integrated-entry.log", "integrated-export.log", "kernel-trace.log",
)


def files(directory):
    """Read only named witness inputs. The local family link becomes ordinary file bytes."""
    for path in ("family.txt", "family.sha256", "representatives.txt", "streams.sha256"):
        yield f"{DATA}/run/{path}", directory / "run" / path
    for name in ENTRY:
        yield f"{DATA}/entry-zero/{name}", directory / "entry-zero" / name
    for name in EVIDENCE:
        yield f"evidence/{name}", directory / name
    for i in range(CHUNKS):
        for name in (f"logs/{i:03}.sha256", f"roots/{i:03}.txt", f"streams/{i:03}.bin"):
            yield f"{DATA}/run/{name}", directory / "run" / name


def checksums(hashes):
    return "".join(f"{hashes[key]}  {key}\n" for key in sorted(hashes)).encode()


def metadata(hashes, sizes):
    if hashlib.sha256(checksums(hashes)).hexdigest() != INPUT_SHA256:
        raise ValueError("inputs differ from the frozen witness, evidence or verifier sources")
    chunks = []
    for i in range(CHUNKS):
        stream = f"{DATA}/run/streams/{i:03}.bin"
        roots = f"{DATA}/run/roots/{i:03}.txt"
        chunks.append(dict(id=i, roots=roots, roots_sha256=hashes[roots],
                           stream=stream, bytes=sizes[stream], sha256=hashes[stream]))
    manifest = {
        "format": "tetris-atlas-seven-bag", "version": VERSION,
        "source_commit": SOURCE, "input_list_sha256": INPUT_SHA256,
        "rules": {"width": 10, "height": 20, "drop": "hard", "hold": False,
                  "preview": 0, "bag": "IJLOSTZ", "remaining_bag_visible": True,
                  "clear_before_loss": True},
        "verification": {"rust_full_replay": "passed", "bend_native_full_replay": "passed",
                         "bend_kernel_opening": "passed", "bend_kernel_conditional_reduction": "passed",
                         "bend_kernel_concrete_return": "open", "formal_rust_correspondence": "open"},
        "family": f"{DATA}/run/family.txt", "family_sha256": hashes[f"{DATA}/run/family.txt"],
        "representatives": f"{DATA}/run/representatives.txt",
        "opening": f"{DATA}/entry-zero/Opening.bend", "reduction": f"{DATA}/entry-zero/Closure.bend",
        "counts": {"boards": 4628646, "representatives": 2314655, "self_mirrors": 664,
                   "positions": 2863882979, "moves": 6119978143, "leaves": 958749506,
                   "cleared_lines": 2948301876, "stream_bytes": sum(c["bytes"] for c in chunks)},
        "chunks": chunks,
    }
    docs = {"README.md": (HERE / "README.md").read_bytes(),
            "manifest.json": (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()}
    docs["SHA256SUMS"] = checksums({**hashes, **{k: hashlib.sha256(v).hexdigest() for k, v in docs.items()}})
    return docs


def transfer(source, target=None):
    digest = hashlib.sha256()
    while block := source.read(1024 * 1024):
        digest.update(block)
        if target is not None:
            target.write(block)
    return digest.hexdigest()


def write_bundle(directory, output):
    inputs = dict(files(directory))
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    source = subprocess.check_output(["git", "archive", "--format=tar", SOURCE, "--", *SOURCE_PATHS],
                                     cwd=REPO)
    hashes, sizes = {}, {}
    with zipfile.ZipFile(output, "w", allowZip64=True) as archive:
        def add(name, reader, executable=False):
            member = zipfile.ZipInfo(f"{FOLDER}/{name}")
            member.create_system = 3
            member.external_attr = (0o100755 if executable else 0o100644) << 16
            member.compress_type = zipfile.ZIP_DEFLATED
            if hasattr(member, "compress_level"):
                member.compress_level = 4
            with closing(reader), archive.open(member, "w") as dest:
                hashes[name] = transfer(reader, dest)
            sizes[name] = member.file_size

        with tarfile.open(fileobj=io.BytesIO(source), mode="r:") as tree:
            for item in tree:
                if item.isfile():
                    add(item.name, tree.extractfile(item), bool(item.mode & 0o111))
        for name, path in inputs.items():
            add(name, path.open("rb"))
            if name.endswith(".bin") and "/streams/" in name:
                print("packed", name, flush=True)
        for name, content in metadata(hashes, sizes).items():
            add(name, io.BytesIO(content))


def layout(archive):
    members = {}
    for item in archive.infolist():
        name = item.filename.removeprefix(f"{FOLDER}/")
        if name == item.filename or name in members:
            raise ValueError(f"unexpected or duplicate archive entry {item.filename!r}")
        members[name] = item
    inventory = "".join(
        f"{item.external_attr >> 16:o} {item.file_size} {name}\n"
        for name, item in sorted(members.items())
    )
    if hashlib.sha256(inventory.encode()).hexdigest() != LAYOUT_SHA256:
        raise ValueError("unexpected archive layout")
    return members


def check(path):
    """Read back the whole ZIP without extracting it or running anything inside it."""
    hashes, sizes = {}, {}
    with zipfile.ZipFile(path) as archive:
        for name, item in layout(archive).items():
            sizes[name] = item.file_size
            if name not in ("SHA256SUMS", "README.md", "manifest.json"):
                with archive.open(item) as source:
                    hashes[name] = transfer(source)
        for name, expected in metadata(hashes, sizes).items():
            if sizes.get(name) != len(expected) or archive.read(f"{FOLDER}/{name}") != expected:
                raise ValueError(f"wrong or missing {name}")
    with path.open("rb") as stream:
        return transfer(stream)


def pack(directory, output):
    if output.exists():
        raise FileExistsError(output)
    # Link only after a complete readback. A concurrent publisher also wins safely.
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "witness.zip"
        write_bundle(directory, path)
        digest = check(path)
        os.link(path, output)
        return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    create = modes.add_parser("pack", help="create a new ZIP from a saved certificate directory")
    create.add_argument("directory", type=Path)
    create.add_argument("archive", type=Path)
    modes.add_parser("check", help="check the frozen bytes only").add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        digest = pack(args.directory, args.archive) if args.mode == "pack" else check(args.archive)
    except (ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{digest}  {args.archive}")


if __name__ == "__main__":
    main()
