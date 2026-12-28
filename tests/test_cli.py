import csv
import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from crypto_ofi.cli import main
from tests.fixtures import write_days


class CommandTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "TBBO sample"
        self.out = self.root / "reports"

    def invoke(self, source, *flags):
        argv = [str(source), "--out", str(self.out), *flags]
        self.output = StringIO()
        with redirect_stdout(self.output), redirect_stderr(self.output):
            return main(argv)

    def test_scan_skips_decoding(self):
        self.data.mkdir()
        (self.data / "20250519.tbbo.dbn.zst").write_bytes(b"bad")
        self.assertEqual(self.invoke(self.data, "--scan"), 0)
        self.assertIn("2025-05-19", self.output.getvalue())
        self.assertFalse(self.out.exists())
        self.assertEqual(self.invoke(self.data), 1)
        self.assertFalse(self.out.exists())

    def test_incomplete_report(self):
        write_days(self.data, days=4)
        self.assertEqual(self.invoke(self.data), 2)
        with ZipFile(self.out / "crypto_ofi_incomplete.zip") as archive:
            status = json.loads(archive.read("run.json"))["status"]
            self.assertEqual(status, "incomplete")
            self.assertIn("coverage.csv", archive.namelist())
            self.assertNotIn("summary.csv", archive.namelist())

    def test_zip_folder_parity(self):
        write_days(self.data)
        packed = self.root / "combined.zip"
        with ZipFile(packed, "w") as archive:
            for path in sorted(self.data.rglob("*.zst"), reverse=True):
                archive.write(path, path.relative_to(self.data))
        self.assertEqual(self.invoke(self.data), 0)
        first = self.out / "crypto_ofi_results.zip"
        original = first.read_bytes()
        self.assertEqual(self.invoke(packed), 0)
        self.assertEqual(original, first.read_bytes())
        second = self.out / "crypto_ofi_results_2.zip"
        with ZipFile(first) as a, ZipFile(second) as b:
            self.assertIsNone(a.testzip())
            self.assertEqual(set(a.namelist()), {
                "summary.csv", "scales.csv", "coverage.csv", "quarters.csv",
                "spreads.csv", "report.html", "methods.txt", "run.json",
            })
            for name in a.namelist():
                self.assertEqual(a.read(name), b.read(name))
                self.assertNotIn(str(self.root).encode(), a.read(name))
            html = a.read("report.html").decode()
            self.assertEqual(html.count("<svg"), 2)
            self.assertNotIn("<script", html)
            manifest = json.loads(a.read("run.json"))
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["totals"]["files"], 218)
            summary = csv.DictReader(StringIO(a.read("summary.csv").decode()))
            matched = [r for r in summary if r["scope"] == "matched"]
            self.assertEqual(len(matched), 4)
            self.assertEqual({r["train_days"] for r in matched}, {"31"})
            self.assertEqual({r["test_days"] for r in matched}, {"21"})
