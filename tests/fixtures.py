from datetime import date, timedelta
from io import BytesIO
from types import SimpleNamespace

import databento_dbn as db
import numpy as np
import zstandard as zstd

from crypto_ofi.dbn import DailyDBN, Source

START = date(2025, 5, 19)
DAY = (START - date(1970, 1, 1)).days
NS = 10**9
PRICES = {"BTC": 90_000, "ETH": 3000, "SOL": 150, "XRP": 2}


def encode(root="BTC", day=DAY, version=3, count=120):
    start = day * 86400 * NS
    when = date(1970, 1, 1) + timedelta(days=day)
    mappings = []
    for ident, suffix in enumerate(("M5", "U5", f"M5-{root}U5"), 1):
        interval = SimpleNamespace(
            start_date=when, end_date=when + timedelta(days=1),
            symbol=str(ident),
        )
        mappings.append(SimpleNamespace(
            raw_symbol=root + suffix, intervals=[interval],
        ))
    meta = db.Metadata(
        "GLBX.MDP3", start, db.SType.PARENT, db.SType.INSTRUMENT_ID,
        db.Schema.TBBO, symbols=[root + ".FUT"], mappings=mappings,
        version=version,
    )
    raw = bytearray(bytes(meta))
    rng = np.random.default_rng(day + PRICES[root])
    tick = PRICES[root] * NS // 10000
    bid = tick * 10000
    for i in range(count):
        ts = start + i * 10 * NS
        bid += tick * int(rng.integers(-1, 2))
        ask = bid + tick * int(rng.integers(1, 5))
        qty = int(rng.integers(1, 5))
        book = db.BidAskPair(
            bid, ask, int(rng.integers(1, 9)), int(rng.integers(1, 9))
        )
        msg = db.MBP1Msg(
            1, 1, ts, bid, qty, db.Action.TRADE, db.Side.ASK, 0,
            ts + 500, flags=db.F_LAST, levels=book,
        )
        raw.extend(bytes(msg))
    return bytes(raw)


def decode(raw, day=DAY, root="BTC"):
    return DailyDBN(Source(day, root, lambda: BytesIO(raw)))


def write_days(folder, days=56):
    compressor = zstd.ZstdCompressor()
    for i, root in enumerate(PRICES):
        directory = folder / f"{root.lower()}_tbbo"
        directory.mkdir(parents=True)
        for t in range(i, days):
            when = START + timedelta(days=t)
            path = directory / f"glbx-mdp3-{when:%Y%m%d}.tbbo.dbn.zst"
            raw = encode(root, DAY + t, version=1 + (t % 3))
            path.write_bytes(compressor.compress(raw))
