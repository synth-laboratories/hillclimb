"""Offline negative controls for release selection, usable with retained qualification bytes."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from release_set import (
    DAEMON_MAX_MIB,
    PLATFORMS,
    canonical,
    expected_native_profile,
)
from verify_publish import verify, verify_registry_files


class NativeProfileSelection(unittest.TestCase):
    def test_v02_and_v03_profiles_and_unknown_refusal(self):
        self.assertEqual(expected_native_profile("0.2.2"), (["gepa"], None))
        self.assertEqual(
            expected_native_profile("0.3.0"),
            (
                ["gepa", "autoresearch", "autoresearch-swarms"],
                {
                    "gepa": "supported",
                    "autoresearch": "experimental",
                    "autoresearch-swarms": "experimental",
                },
            ),
        )
        self.assertEqual(
            expected_native_profile("0.3.1.dev4")[0],
            ["gepa", "autoresearch", "autoresearch-swarms"],
        )
        self.assertGreaterEqual(DAEMON_MAX_MIB, 64)
        with self.assertRaisesRegex(ValueError, "no native algorithm profile"):
            expected_native_profile("0.4.0")
        with self.assertRaisesRegex(ValueError, "invalid release version"):
            expected_native_profile("not-a-version")


class RegistrySelection(unittest.TestCase):
    def test_exact_three_and_legacy_one(self):
        for expected in ({"one": "1"}, {"one": "1", "two": "2", "three": "3"}):
            records = [
                {"filename": n, "digests": {"sha256": v}} for n, v in expected.items()
            ]
            verify_registry_files(records[::-1], expected)
            for invalid in (
                records[:-1],
                records + records[:1],
                records + [{"filename": "extra", "digests": {"sha256": "0"}}],
            ):
                with self.assertRaisesRegex(ValueError, "registry wheel mismatch"):
                    verify_registry_files(invalid, expected)


@unittest.skipUnless(
    os.environ.get("HC_TEST_RELEASE_ASSETS"), "requires frozen release wheel set"
)
class RealCohort(unittest.TestCase):
    def test_mutated_selection_and_custody(self):
        root = Path(os.environ["HC_TEST_RELEASE_ASSETS"])
        for mutation in ("extra", "missing", "daemon", "source", "tag", "RECORD"):
            with self.subTest(mutation=mutation), TemporaryDirectory() as d:
                tmp = Path(d)
                for w in root.glob("*.whl"):
                    # Independent copies allow a modified ZIP without mutating a retained wheel.
                    import shutil

                    shutil.copyfile(w, tmp / w.name)
                manifest = json.loads((root / "publish-manifest.json").read_bytes())
                tag = f"v{manifest['version']}"
                channel = manifest["channel"]
                cohort = json.loads((root / "cohort.json").read_bytes())
                if mutation == "extra":
                    (tmp / "extra.whl").touch()
                elif mutation == "missing":
                    next(tmp.glob("*.whl")).unlink()
                elif mutation == "daemon":
                    cohort["qualification"]["platforms"][PLATFORMS[0]][
                        "daemon_sha256"
                    ] = "0" * 64
                elif mutation == "source":
                    cohort["qualification"]["source"]["git_ls_tree_sha256"] = "0" * 64
                elif mutation == "tag":
                    manifest["release_commit"] = "0" * 40
                else:
                    import zipfile

                    w = next(tmp.glob("*.whl"))
                    old = w.with_suffix(".bak")
                    w.rename(old)
                    with (
                        zipfile.ZipFile(old) as src,
                        zipfile.ZipFile(w, "w", zipfile.ZIP_DEFLATED) as out,
                    ):
                        for item in src.infolist():
                            data = src.read(item.filename)
                            if item.filename == "hillclimb/__init__.py":
                                data += b"\n"
                            out.writestr(item, data)
                (tmp / "cohort.json").write_bytes(canonical(cohort))
                manifest["cohort_sha256"] = hashlib.sha256(
                    canonical(cohort)
                ).hexdigest()
                raw = canonical(manifest)
                (tmp / "publish-manifest.json").write_bytes(raw)
                with self.assertRaises(ValueError):
                    verify(tmp, tag, channel, hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    unittest.main()
