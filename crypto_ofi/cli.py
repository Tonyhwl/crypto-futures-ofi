import argparse
import logging
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from .dbn import Archive
from .panel import Feed
from .report import Report
from .study import Analysis


def run(source: Path, folder: Path, scan: bool = False) -> int:
    start = time.monotonic()
    with ExitStack() as stack:
        archive = Archive(source, stack)
        archive.inventory()
        if scan:
            return 0
        work = stack.enter_context(TemporaryDirectory())
        feed = Feed(Path(work))
        feed.ingest(archive)
        study = Analysis(feed)
        study.run()
    for note in study.notes:
        print(note)
    dest = Report(study).export(folder)
    print(f"Saved {dest} ({dest.stat().st_size:,} bytes)")
    print(f"Elapsed: {time.monotonic() - start:.1f}s")
    return 0 if study.complete else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="crypto-ofi",
        description="Analyse order flow in CME crypto futures.",
    )
    parser.add_argument(
        "source", type=Path, nargs="?", default=Path("data"),
        help="TBBO directory or combined ZIP (default: data/)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("runs"),
        help="Results directory (default: runs/)",
    )
    parser.add_argument(
        "--scan", action="store_true",
        help="Show date ranges without decoding records",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        return run(args.source.expanduser(), args.out.expanduser(), args.scan)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, BadZipFile) as exc:
        print(exc, file=sys.stderr)
        return 1
