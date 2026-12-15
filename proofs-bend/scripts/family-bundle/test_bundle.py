"""Transport controls using tiny stand-ins. These tests do not replay a strategy."""
import hashlib
import io
import importlib.util
import tarfile
import tempfile
import unittest
import warnings
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("bundle", Path(__file__).with_name("bundle.py"))
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


class BundleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.source = root / "input"
        self.output = root / "witness.zip"
        hashes = {}
        for name, path in bundle.files(self.source):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            hashes[name] = hashlib.sha256(name.encode()).hexdigest()

        tree = io.BytesIO()
        with tarfile.open(fileobj=tree, mode="w") as tar:
            script = tarfile.TarInfo("proofs-bend/scripts/bend")
            script.mode, script.size = 0o755, 3
            tar.addfile(script, io.BytesIO(b"run"))
        hashes[script.name] = hashlib.sha256(b"run").hexdigest()
        pin = hashlib.sha256(bundle.checksums(hashes)).hexdigest()
        source = patch("subprocess.check_output", return_value=tree.getvalue())
        source.start()
        self.addCleanup(source.stop)
        config = patch.object(bundle, "INPUT_SHA256", pin)
        config.start()
        self.addCleanup(config.stop)
        sizes = {name: len(name.encode()) for name in hashes}
        sizes[script.name] = script.size
        for name, data in bundle.metadata(hashes, sizes).items():
            sizes[name] = len(data)
        layout = "".join(
            f"{100755 if name == script.name else 100644} {size} {name}\n"
            for name, size in sorted(sizes.items())
        )
        index = patch.object(bundle, "LAYOUT_SHA256", hashlib.sha256(layout.encode()).hexdigest())
        index.start()
        self.addCleanup(index.stop)

    def pack(self):
        with redirect_stdout(io.StringIO()):
            return bundle.pack(self.source, self.output)

    def test_round_trip(self):
        family = self.source / "run/family.txt"
        family.rename(self.source / "frozen.txt")
        family.symlink_to("../frozen.txt")
        (self.source / "unrelated").touch()
        checksum = self.pack()
        self.assertEqual(checksum, bundle.check(self.output))
        self.assertEqual(checksum, hashlib.sha256(self.output.read_bytes()).hexdigest())
        with zipfile.ZipFile(self.output) as archive:
            prefix = bundle.FOLDER + "/"
            self.assertEqual(archive.getinfo(prefix + "proofs-bend/scripts/bend").external_attr >> 16, 0o100755)
            name = prefix + "artifacts/certificate/run/family.txt"
            self.assertEqual(archive.getinfo(name).external_attr >> 16, 0o100644)
            self.assertEqual(archive.read(name), family.read_bytes())
            self.assertFalse(any("unrelated" in k for k in archive.namelist()))
        with self.assertRaises(FileExistsError):
            self.pack()
        self.assertEqual(checksum, bundle.check(self.output))
        self.output.unlink()
        self.assertEqual(self.pack(), checksum)

    def test_changed_input_never_published(self):
        for name in ("run/streams/012.bin", "run/roots/044.txt", "entry-zero/Closure.bend", "run/logs/full.rust"):
            with self.subTest(name=name):
                path = self.source / name
                original = path.read_bytes()
                path.write_bytes(original + b"!")
                with self.assertRaisesRegex(ValueError, "frozen"):
                    self.pack()
                self.assertFalse(self.output.exists())
                path.write_bytes(original)
        (self.source / "run/streams/046.bin").unlink()
        with self.assertRaises(FileNotFoundError):
            self.pack()
        self.assertFalse(self.output.exists())

    def test_changed_permissions(self):
        self.pack()
        original = self.output.read_bytes()
        with zipfile.ZipFile(io.BytesIO(original)) as source, zipfile.ZipFile(self.output, "w") as dest:
            for info in source.infolist():
                contents = source.read(info)
                if info.filename.endswith("/scripts/bend"):
                    info.external_attr = 0o100644 << 16
                dest.writestr(info, contents)
        with self.assertRaisesRegex(ValueError, "layout"):
            bundle.check(self.output)

    def test_malformed_archive(self):
        self.pack()
        original = self.output.read_bytes()
        self.output.write_bytes(original[:-1])
        with self.assertRaises(zipfile.BadZipFile):
            bundle.check(self.output)
        with zipfile.ZipFile(io.BytesIO(original)) as source, zipfile.ZipFile(self.output, "w") as dest:
            for info in source.infolist():
                contents = source.read(info)
                if info.filename.endswith("/manifest.json"):
                    contents = b"!" + contents[1:]
                dest.writestr(info, contents)
        with self.assertRaisesRegex(ValueError, "manifest"):
            bundle.check(self.output)
        with warnings.catch_warnings(), zipfile.ZipFile(self.output, "a") as archive:
            warnings.simplefilter("ignore", UserWarning)
            name = bundle.FOLDER + "/manifest.json"
            archive.writestr(archive.getinfo(name), b"{}")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            bundle.check(self.output)


if __name__ == "__main__":
    unittest.main()
