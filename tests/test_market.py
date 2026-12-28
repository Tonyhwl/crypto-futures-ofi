from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import databento_dbn as db
import numpy as np
import zstandard as zstd

from crypto_ofi.market import contract_month
from crypto_ofi.panel import Asset, Book, quote_flow
from tests.fixtures import DAY, NS, decode, encode


class DecodeTests(TestCase):
    def test_wire_layout(self):
        for version in (1, 2, 3):
            with self.subTest(version=version):
                file = decode(encode(version=version))
                rows = file.rows
                self.assertEqual(len(rows), 120)
                self.assertEqual(rows["ts_recv"][1], (DAY * 86400 + 10) * NS
                                 + 500)
                self.assertEqual(rows["action"][0], b"T")
                self.assertTrue(np.all(rows["price"] == rows["bid_px_00"]))
                self.assertEqual(file.outrights(),
                                 {"BTC": {1: "BTCM5", 2: "BTCU5"}})

    def test_concatenated_frames_and_truncation(self):
        raw = encode()
        compress = zstd.ZstdCompressor().compress
        frames = compress(raw[:512]) + compress(raw[512:])
        self.assertEqual(decode(raw).digest, decode(frames).digest)
        for data in (raw[:-1], frames[:-1], raw[:50], b""):
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                decode(data)

    def test_metadata_mismatch(self):
        file = decode(encode(), root="ETH")
        with self.assertRaisesRegex(ValueError, "root disagree"):
            file.outrights()
        file.rows["instrument_id"][0] = 999
        with self.assertRaisesRegex(ValueError, "unmapped"):
            file.outrights()

    def test_spreads_and_empty_days(self):
        file = decode(encode())
        file.rows["instrument_id"] = 3
        file.symbols = {3: "BTCM5-BTCU5"}
        self.assertFalse(file.outrights())
        self.assertFalse(decode(encode(count=0)).outrights())


class ContractTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.asset = Asset("BTC", Path(temp.name) / "panel")

    def add_day(self, offset, ids, sizes):
        day = DAY + offset
        file = decode(encode(day=day, count=len(ids)), day)
        file.rows["instrument_id"] = ids
        file.rows["size"] = sizes
        self.asset.process(file, file.outrights()["BTC"])

    def test_prior_volume_leader(self):
        self.add_day(0, [1, 2, 3], [10, 5, 99])
        self.assertFalse(self.asset.daily)
        self.add_day(1, [1, 2, 3], [1, 60, 99])
        self.assertEqual(self.asset.book.key, ("BTCM5", 1))
        self.assertEqual(self.asset.leader, "BTCU5")
        self.add_day(2, [1, 2], [1, 1])
        self.assertEqual(self.asset.book.key, ("BTCU5", 2))
        self.assertEqual(self.asset.leader, "BTCM5")
        self.assertEqual(self.asset.counts["contract_switches"], 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.add_day(2, [1], [1])

    def test_absent_leader(self):
        self.add_day(0, [1], [1])
        self.add_day(1, [2], [1])
        self.assertFalse(self.asset.daily)
        self.add_day(2, [2], [1])
        self.assertEqual(list(self.asset.daily), [DAY + 2])

    def test_month_tie_break_at_decade_boundary(self):
        dec = contract_month("BTCZ9", 2029)
        jan = contract_month("BTCF0", 2029)
        self.assertEqual(jan, dec + 1)
        self.assertEqual(jan, contract_month("BTCF2030", 2029))

    def test_bad_trades_and_quotes(self):
        self.add_day(0, [1], [1])
        file = decode(encode(day=DAY + 1, count=8), DAY + 1)
        rows = file.rows
        rows["flags"][0] |= db.F_BAD_TS_RECV
        rows["flags"][1] |= db.F_MAYBE_BAD_BOOK
        rows["ask_px_00"][2] = rows["bid_px_00"][2]
        rows["bid_sz_00"][3] = 0
        rows["size"][4] = 0
        rows["ts_recv"][5:] = rows["ts_recv"][5:][::-1].copy()
        self.asset.process(file, file.outrights()["BTC"])
        counts = self.asset.counts
        self.assertEqual(counts["invalid_trades"], 2)
        self.assertEqual(counts["invalid_quotes"], 3)
        self.assertEqual(counts["reordered_days"], 1)
        self.assertEqual(counts["valid_selected_trades"], 3)


class FlowTests(TestCase):
    def test_price_moves_and_unsigned_depth_changes(self):
        bid = np.array([10, 11, 11, 10, 10])
        ask = np.array([13, 14, 14, 12, 12])
        bids = np.array([4, 5, 1, 7, 9], dtype="u4")
        asks = np.array([6, 8, 9, 2, 1], dtype="u4")
        np.testing.assert_array_equal(
            quote_flow(bid, ask, bids, asks), [11, -5, -3, 3]
        )

    def test_midnight_gap_and_roll(self):
        rows = decode(encode(count=5)).rows
        offsets = np.array([-1, 1, 2, 2000, 2010])
        rows["ts_recv"] = (DAY * 86400 + offsets) * NS
        rows["bid_px_00"] = np.arange(10, 15) * NS
        rows["ask_px_00"] = np.arange(11, 16) * NS
        rows["bid_sz_00"] = 3
        rows["ask_sz_00"] = 4
        book = Book()
        first = book.consume(rows[:1], "BTCM5", 5)
        after = book.consume(rows[1:4], "BTCM5", 5)
        rolled = book.consume(rows[4:], "BTCU5", 5)
        self.assertEqual(after["flow"].tolist(), [14, 0])
        self.assertEqual(rolled["flow"].tolist(), [0])
        np.testing.assert_array_equal(
            np.concatenate([first, after]),
            Book().consume(rows[:4], "BTCM5", 5),
        )
