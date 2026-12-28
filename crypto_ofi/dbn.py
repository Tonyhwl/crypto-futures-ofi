from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import BinaryIO, Callable
from zipfile import ZipFile

import databento_dbn as db
import numpy as np
import zstandard as zstd

from .market import DAY, EPOCH, MULTIPLIERS, NS, OUTRIGHT, day_number, iso

DAILY_FILE = re.compile(r"(\d{8})\.tbbo\.dbn(?:\.zst)?$", re.I)
MAX_DAILY_BYTES = 1024**3

# DBN v1-v3 TBBO uses the 80-byte MBP-1 layout.
WIRE = np.dtype([
    ("length", "u1"), ("rtype", "u1"), ("publisher_id", "<u2"),
    ("instrument_id", "<u4"), ("ts_event", "<u8"), ("price", "<i8"),
    ("size", "<u4"), ("action", "S1"), ("side", "S1"), ("flags", "u1"),
    ("depth", "u1"), ("ts_recv", "<u8"), ("ts_in_delta", "<i4"),
    ("sequence", "<u4"), ("bid_px_00", "<i8"), ("ask_px_00", "<i8"),
    ("bid_sz_00", "<u4"), ("ask_sz_00", "<u4"),
    ("bid_ct_00", "<u4"), ("ask_ct_00", "<u4"),
])


def _require(condition: bool, msg: str) -> None:
    if not condition:
        raise ValueError(msg)


@dataclass(frozen=True)
class Source:
    day: int
    hint: str
    read: Callable[[], BinaryIO]


class Archive:
    def __init__(self, path: Path, stack: ExitStack):
        self.files: dict[int, list[Source]] = defaultdict(list)
        if path.is_dir():
            for entry in sorted(path.rglob("*")):
                if entry.is_file():
                    self.add(entry.as_posix(), lambda p=entry: p.open("rb"))
        elif path.is_file() and path.suffix.lower() == ".zip":
            archive = stack.enter_context(ZipFile(path))
            for item in archive.infolist():
                if not item.is_dir():
                    self.add(item.filename, lambda i=item: archive.open(i))
        else:
            raise ValueError(f"Expected a data folder or ZIP at {path}")
        _require(bool(self.files), "No YYYYMMDD.tbbo.dbn.zst files found")

    def add(self, name: str, opener: Callable) -> None:
        parts = name.replace("\\", "/").split("/")
        match = DAILY_FILE.search(parts[-1])
        if not match or "__MACOSX" in parts or parts[-1].startswith("._"):
            return
        hint = ""
        for folder in reversed(parts[:-1]):
            key = re.sub("[ _-]", "", folder.upper()).removesuffix("TBBO")
            if key in MULTIPLIERS:
                hint = key
                break
        day = day_number(match[1])
        self.files[day].append(Source(day, hint, opener))

    def inventory(self) -> None:
        dates: dict[str, list] = defaultdict(list)
        for day, sources in self.files.items():
            for source in sources:
                dates[source.hint or "Other"].append(day)
        for key, days in sorted(dates.items()):
            print(f"{key:5}  {len(days):5,} files   "
                  f"{iso(min(days))} to {iso(max(days))}")


class DailyDBN:
    def __init__(self, src: Source):
        self.day = src.day
        self.hint = src.hint
        with src.read() as stream:
            raw = self.inflate(stream)
        _require(raw[:3] == b"DBN" and len(raw) >= 8, "Invalid DBN prefix")
        end = int.from_bytes(raw[4:8], "little") + 8
        _require(8 < end <= len(raw), "Incomplete DBN metadata")
        self.digest = hashlib.sha256(raw).digest()
        self.meta = db.Metadata.decode(
            bytes(raw[:end]), db.VersionUpgradePolicy.AS_IS
        )
        _require(self.meta.dataset == "GLBX.MDP3", "Expected GLBX.MDP3")
        _require(str(self.meta.schema) == "tbbo", "Expected TBBO schema")
        self.rows = self.records(raw, end)
        self.symbols = self.mapping()

    @staticmethod
    def inflate(stream: BinaryIO) -> bytearray:
        block = stream.read(65536)
        output = bytearray()
        if block[:3] == b"DBN":
            while block:
                output.extend(block)
                _require(len(output) <= MAX_DAILY_BYTES,
                         "Daily file exceeds 1 GiB")
                block = stream.read(65536)
            return output
        decoder = None
        while block:
            if decoder is None or decoder.eof:
                decoder = zstd.ZstdDecompressor().decompressobj()
            output.extend(decoder.decompress(block))
            _require(len(output) <= MAX_DAILY_BYTES,
                     "Daily file exceeds 1 GiB decoded")
            block = decoder.unused_data or stream.read(65536)
        _require(decoder is not None and decoder.eof, "Incomplete Zstd frame")
        return output

    def records(self, raw: bytearray, offset: int) -> np.ndarray:
        if self.meta.version == 4:
            return self.records_v4(raw)
        _require(self.meta.version in (1, 2, 3), "Unsupported DBN version")
        dtype = WIRE
        if self.meta.ts_out:
            dtype = np.dtype(WIRE.descr + [("ts_out", "<u8")])
        _require((len(raw) - offset) % dtype.itemsize == 0,
                 "Incomplete MBP-1 record")
        data = np.frombuffer(raw, dtype, offset=offset)
        _require(np.all(data["length"] == dtype.itemsize // 4)
                 and np.all(data["rtype"] == 1), "Unexpected record layout")
        return data

    @staticmethod
    def records_v4(raw: bytearray) -> np.ndarray:
        decoder = db.DBNDecoder(upgrade_policy=db.VersionUpgradePolicy.AS_IS)
        batches = []
        fields = ("instrument_id", "ts_recv", "price", "size", "flags",
                  "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00")
        for start in range(0, len(raw), 2**20):
            decoder.write(bytes(raw[start:start + 2**20]))
            rows = [m for m in decoder.decode()
                    if not isinstance(m, db.Metadata)]
            if not rows:
                continue
            _require(all(int(m.rtype) == 197 and str(m.action) == "T"
                         for m in rows), "Unexpected DBN v4 record")
            batch = np.zeros(len(rows), WIRE)
            batch["action"] = b"T"
            for name in fields:
                batch[name] = [getattr(m, name) for m in rows]
            batches.append(batch)
        _require(not decoder.buffer(), "Partial DBN v4 record")
        return np.concatenate(batches) if batches else np.empty(0, WIRE)

    def mapping(self) -> dict[int, str]:
        pairs = set()
        if self.meta.version == 4:
            start = self.day * DAY * NS
            for row in self.meta.intervals:
                if row["start_ts"] >= start + DAY * NS:
                    continue
                if row["end_ts"] <= start:
                    continue
                for key in ("stype_in_symbol", "stype_out_symbol"):
                    if row[key] and not row[key].isdigit():
                        pairs.add((row["instrument_id"], row[key]))
        else:
            when = EPOCH + timedelta(days=self.day)
            for raw, intervals in self.meta.mappings.items():
                for item in intervals:
                    if item["start_date"] <= when < item["end_date"]:
                        symbol = item["symbol"]
                        if symbol.isdigit():
                            pairs.add((int(symbol), raw))
                        elif raw.isdigit():
                            pairs.add((int(raw), symbol))
        result = {}
        for ident, symbol in sorted(pairs):
            name = symbol.strip().upper()
            if ident in result and result[ident] != name:
                raise ValueError("Ambiguous instrument mappings for date")
            result[ident] = name
        return result

    def outrights(self) -> dict[str, dict[int, str]]:
        groups: dict[str, dict] = defaultdict(dict)
        for ident, symbol in self.symbols.items():
            match = OUTRIGHT.fullmatch(symbol)
            if match:
                groups[match[1]][ident] = symbol
        if not len(self.rows):
            return {}
        ids = np.unique(self.rows["instrument_id"])
        unknown = set(ids) - self.symbols.keys()
        _require(not unknown, f"{len(unknown)} unmapped instrument IDs")
        if not groups:
            names = [self.symbols[i] for i in ids]
            if all("-" in s or ":" in s for s in names):
                return {}
            raise ValueError("No standard outright symbols in metadata. "
                             "Expected raw contracts such as ETHM5.")
        if self.hint:
            _require(self.hint in groups,
                     "Folder and contract root disagree")
        return groups
