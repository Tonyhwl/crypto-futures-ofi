from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Iterator

import databento_dbn as db
import numpy as np

from .dbn import Archive, DailyDBN, Source
from .market import DAY, EPOCH, GAP, MULTIPLIERS, NS, contract_month, iso

log = logging.getLogger(__name__)
LEVEL = np.dtype([
    ("ts", "<i8"), ("reset", "?"), ("mid", "<f8"), ("flow", "<i8"),
    ("spread", "<f8"), ("usd", "<f8"), ("trades", "<i8"),
])


def quote_flow(bid: np.ndarray, ask: np.ndarray, qty_bid: np.ndarray,
               qty_ask: np.ndarray) -> np.ndarray:
    dbid, dask = np.diff(bid), np.diff(ask)
    b, a = qty_bid.astype("i8"), qty_ask.astype("i8")
    return (b[1:] * (dbid >= 0) - b[:-1] * (dbid <= 0)
            - a[1:] * (dask <= 0) + a[:-1] * (dask >= 0))


def aggregate(rows: np.ndarray, seconds: int) -> np.ndarray:
    clock = rows["ts"] // seconds
    start = np.flatnonzero(np.r_[True, np.diff(clock) != 0] | rows["reset"])
    end = np.r_[start[1:] - 1, len(rows) - 1]
    buckets = rows[end].copy()
    buckets["ts"] = clock[start] * seconds
    buckets["reset"] = rows["reset"][start]
    for name in ("flow", "usd", "trades"):
        buckets[name] = np.add.reduceat(rows[name], start)
    return buckets


@dataclass
class Book:
    key: tuple[str, int] | None = None
    last: np.ndarray | None = None

    def consume(self, rows: np.ndarray, symbol: str, lot: int) -> np.ndarray:
        key = (symbol, int(rows["instrument_id"][0]))
        carry = self.key == key and self.last is not None
        data = np.concatenate([self.last if carry else rows[:1], rows])
        bid, ask = data["bid_px_00"], data["ask_px_00"]
        flow = quote_flow(bid, ask, data["bid_sz_00"], data["ask_sz_00"])
        times = data["ts_recv"].astype("i8")
        gaps = np.diff(times)
        if np.any(gaps < 0):
            raise ValueError("Inverted receive timestamps")
        self.key, self.last = key, rows[-1:].copy()
        reset = gaps > GAP * NS
        if not carry:
            reset[0] = True
        flow[reset] = 0
        out = np.empty(len(rows), LEVEL)
        out["ts"] = times[1:] // NS
        out["reset"] = reset
        out["mid"] = (bid[1:].astype(float) + ask[1:]) / (2 * NS)
        out["flow"] = flow
        out["spread"] = (ask[1:] - bid[1:]) / NS / out["mid"] * 1e4
        out["usd"] = (rows["price"] / NS) * rows["size"] * lot
        out["trades"] = 1
        return aggregate(out, 10)


@dataclass
class Asset:
    root: str
    panel_path: Path
    counts: Counter = field(default_factory=Counter)
    ranges: dict[int, tuple[int, int]] = field(default_factory=dict)
    daily: dict[int, float] = field(default_factory=dict)
    book: Book = field(default_factory=Book)
    leader: str = ""
    last_day: int = -1

    def process(self, file: DailyDBN, contracts: dict[int, str]) -> None:
        day, data = file.day, file.rows
        if day <= self.last_day:
            raise ValueError(f"Duplicate or unsorted {self.root} {iso(day)}")
        self.last_day = day
        self.counts["nonempty_files"] += 1
        trade = self._trade_mask(data, contracts)
        if not trade.any():
            self.counts["no_outright_trades"] += 1
            return
        ids = data["instrument_id"]
        selected = self._select(ids[trade], data["size"][trade], contracts)
        if selected is None:
            return
        quotes = self._clean_quotes(data[trade & (ids == selected)])
        if not len(quotes):
            self.counts["no_valid_quotes"] += 1
            return
        symbol = contracts[selected]
        if self.book.key and self.book.key[0] != symbol:
            self.counts["contract_switches"] += 1
        panel = self.book.consume(quotes, symbol, MULTIPLIERS[self.root])
        self.counts["valid_selected_trades"] += len(quotes)
        self._append(day, panel)

    def _trade_mask(self, data: np.ndarray, contracts: dict) -> np.ndarray:
        outright = np.isin(data["instrument_id"], list(contracts))
        self.counts["outright_records"] += int(outright.sum())
        trade = (
            outright & (data["action"] == b"T") & (data["size"] > 0)
            & (data["size"] < 2**32 - 1) & (data["price"] > 0)
            & (data["price"] < 2**63 - 1)
            & (data["ts_recv"] // (DAY * NS) == self.last_day)
            & ((data["flags"] & db.F_BAD_TS_RECV) == 0)
        )
        self.counts["invalid_trades"] += int(outright.sum() - trade.sum())
        return trade

    def _select(self, ids: np.ndarray, quantities: np.ndarray,
                contracts: dict[int, str]) -> int | None:
        unique, inverse = np.unique(ids, return_inverse=True)
        sizes = np.bincount(inverse, weights=quantities)
        volume = {contracts[i]: v for i, v in zip(unique, sizes)}
        if len(volume) != len(unique):
            raise ValueError("Multiple IDs for one outright")
        year = (EPOCH + timedelta(days=self.last_day)).year
        chosen = self.leader
        self.leader = min(
            volume, key=lambda s: (-volume[s], contract_month(s, year), s)
        )
        if chosen not in volume:
            reason = "no_prior_leader" if not chosen else "leader_absent"
            self.counts[reason] += 1
            return None
        return next(int(i) for i in unique if contracts[i] == chosen)

    def _clean_quotes(self, quotes: np.ndarray) -> np.ndarray:
        bid, ask = quotes["bid_px_00"], quotes["ask_px_00"]
        valid = (
            (bid > 0) & (ask > bid) & (ask < 2**63 - 1)
            & ((quotes["flags"] & db.F_MAYBE_BAD_BOOK) == 0)
        )
        for side in ("bid_sz_00", "ask_sz_00"):
            valid &= (quotes[side] > 0) & (quotes[side] < 2**32 - 1)
        self.counts["invalid_quotes"] += int((~valid).sum())
        q = quotes[valid]
        if np.any(q["ts_recv"][1:] < q["ts_recv"][:-1]):
            self.counts["reordered_days"] += 1
            q = q[np.argsort(q["ts_recv"], kind="stable")]
        return q

    def _append(self, day: int, panel: np.ndarray) -> None:
        self.counts["resets"] += int(panel["reset"].sum())
        self.counts["bridged_midnights"] += int(not panel["reset"][0])
        offset = self.counts["active_10s"]
        self.ranges[day] = (offset, offset + len(panel))
        self.daily[day] = float(panel["usd"].sum())
        self.counts["active_10s"] += len(panel)
        with self.panel_path.open("ab") as handle:
            panel.tofile(handle)

    def chunks(self, days: list[int]) -> Iterator[np.ndarray]:
        with self.panel_path.open("rb") as handle:
            for day in days:
                start, end = self.ranges[day]
                handle.seek(start * LEVEL.itemsize)
                rows = np.fromfile(handle, LEVEL, end - start)
                if len(rows) != end - start:
                    raise ValueError("Truncated temporary panel")
                yield rows

    def minutes(self, days: list[int]) -> np.ndarray:
        rows = np.concatenate([aggregate(x, 60) for x in self.chunks(days)])
        rows["reset"][0] = True
        rows["reset"][1:] |= np.diff(rows["ts"]) > GAP + 60
        return rows

    def coverage(self) -> dict:
        dates = sorted(self.ranges)
        fields = (
            "nonempty_files", "outright_records", "invalid_trades",
            "no_outright_trades", "no_prior_leader", "leader_absent",
            "invalid_quotes", "no_valid_quotes", "reordered_days",
            "contract_switches", "valid_selected_trades", "resets",
            "bridged_midnights", "active_10s",
        )
        return {
            "asset": self.root, "multiplier": MULTIPLIERS[self.root],
            "first_used": iso(dates[0]) if dates else "",
            "last_used": iso(dates[-1]) if dates else "",
            "used_days": len(dates), **{k: self.counts[k] for k in fields}
        }


class Feed:
    def __init__(self, temp: Path):
        self.assets = {r: Asset(r, temp / r) for r in MULTIPLIERS}
        self.hashes: list[bytes] = []
        self.counts = Counter()

    def ingest(self, archive: Archive) -> None:
        total = sum(map(len, archive.files.values()))
        start = time.monotonic()
        for day in sorted(archive.files):
            for source in archive.files[day]:
                try:
                    self.consume(source)
                except Exception as exc:
                    hint = source.hint or "TBBO"
                    msg = f"{hint} {iso(day)}: {exc}"
                    raise ValueError(msg) from exc
                done = self.counts["files"]
                if done % 250 == 0 or done == total:
                    elapsed = int(time.monotonic() - start)
                    log.info(f"Read {done:,}/{total:,} files in {elapsed}s")

    def consume(self, src: Source) -> None:
        file = DailyDBN(src)
        self.hashes.append(file.digest)
        self.counts["files"] += 1
        self.counts["records"] += len(file.rows)
        self.counts[f"dbn_v{file.meta.version}"] += 1
        if not len(file.rows):
            self.counts["empty_files"] += 1
            return
        groups = file.outrights()
        if not groups:
            self.counts["spread_only_files"] += 1
        for root, contracts in groups.items():
            self.assets[root].process(file, contracts)
