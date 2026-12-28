from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
from html import escape
from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .study import Analysis

PACKAGE = Path(__file__).parent
STYLE = (PACKAGE / "report.css").read_text(encoding="utf-8")
METHODS = (PACKAGE / "methods.txt").read_text(encoding="utf-8")


def package_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(PACKAGE.iterdir(), key=lambda p: p.name):
        if path.suffix in {".py", ".txt", ".css"}:
            body = path.read_text(encoding="utf-8").encode("utf-8")
            digest.update(path.name.encode("utf-8"))
            digest.update(hashlib.sha256(body).digest())
    return digest.hexdigest()


def numeric(x: object) -> bool:
    return isinstance(x, (float, int, np.number)) and np.isfinite(x)


def fmt(value: object, digits: int = 3, pct: bool = False) -> str:
    if not numeric(value):
        return "n/a"
    if pct:
        return f"{value:.{digits}%}"
    return f"{value:,.{digits}f}"


def table(headers: list[str], rows: list[list]) -> str:
    def cells(data: list, tag: str) -> str:
        items = (f"<{tag}>{escape(str(c))}</{tag}>" for c in data)
        return "<tr>" + "".join(items) + "</tr>"

    head = cells(headers, "th")
    body = "".join(cells(r, "td") for r in rows)
    return (f"<table><thead>{head}</thead>"
            f"<tbody>{body}</tbody></table>")


def chart(rows: list[dict], key: str, label: str, digits: int) -> str:
    points = [(r["asset"], r.get(key)) for r in rows if numeric(r.get(key))]
    if not points:
        return ""
    values = [v for _, v in points]
    left, right = min(0, min(values)), max(0, max(values))
    width = right - left or 1.0

    def xpos(val: float) -> float:
        return 90 + (val - left) / width * 620

    height = 40 * len(points) + 10
    zero = xpos(0)
    parts = [f'<svg role="img" aria-label="{escape(label)}" '
             f'viewBox="0 0 850 {height}">',
             f'<path d="M{zero},0 V{height}" stroke="#bbc9d3"/>']
    for i, (root, v) in enumerate(points):
        y, end = 40 * i + 6, xpos(v)
        colour = "#067969" if v >= 0 else "#b24a26"
        parts.extend([
            f'<text x="2" y="{y+19}" font-weight="650">{root}</text>',
            f'<rect x="{min(zero, end)}" y="{y}" rx="3" '
            f'width="{abs(end-zero)}" height="27" fill="{colour}"/>',
            f'<text x="845" y="{y+19}" text-anchor="end">'
            f'{fmt(v, digits, True)}</text>',
        ])
    return "".join(parts) + "</svg>"


class Report:
    def __init__(self, study: Analysis):
        self.study = study
        self.rows = [row for row in study.tables["summary"]
                     if row["scope"] == "matched"]

    def html(self) -> str:
        out = [
            '<!doctype html><html lang="en"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width">',
            "<title>Crypto futures | Order flow imbalance</title>",
            f"<style>{STYLE}</style><body>",
            "<header><small>CME FUTURES &nbsp; / &nbsp; TBBO</small>",
            "<h1>Order flow imbalance</h1>",
        ]
        if self.rows:
            r = self.rows[0]
            out.append(
                f'<p>Calibration &nbsp; {r["train_start"]} to '
                f'{r["train_end"]} &nbsp; · &nbsp; {r["train_days"]} days'
                f'<br>Evaluation &nbsp; {r["test_start"]} to '
                f'{r["test_end"]} &nbsp; · &nbsp; {r["test_days"]} days</p>'
            )
        out.append("</header>")
        if self.study.notes:
            out.append('<section class="warn"><h2>Coverage notes</h2>')
            out += [f"<p>{escape(t)}</p>" for t in self.study.notes]
            out.append("</section>")
        if self.rows:
            out += self.comparison()
        out += ["<section><h2>Input coverage</h2>", table(
            ["Asset", "First date used", "Last date used", "Days",
             "Trades used", "Rolls", "Leader absent"],
            [[c["asset"], c["first_used"], c["last_used"], c["used_days"],
              fmt(c.get("valid_selected_trades", 0), 0),
              c.get("contract_switches", 0), c.get("leader_absent", 0)]
             for c in self.study.tables["coverage"]]),
            "<p>Dates follow UTC. Each day uses the previous active "
            "day’s volume leader.</p></section>",
            "<details><summary>Methods and column definitions</summary>"]
        for para in METHODS.split("\n\n"):
            title, body = para.split("\n", 1)
            out.append(f"<h3>{escape(title)}</h3><p>{escape(body)}</p>")
        return "".join(out) + "</details></body></html>"

    def comparison(self) -> list[str]:
        rows = self.rows
        data = []
        for r in rows:
            power = fmt(r.get("power"), 2)
            if numeric(r.get("power_low")):
                power += (f' [{r["power_low"]:.2f}, '
                          f'{r["power_high"]:.2f}]')
            data.append([
                r["asset"], fmt(r["test_n"], 0),
                fmt(r["median_minutes"], 1),
                fmt(r["bp_per_train_sd"], 2), power,
                fmt(r.get("spread_t"), 2),
            ])
        errors = []
        for r in rows:
            limits = "n/a"
            if numeric(r.get("next_bar_r2_low")):
                limits = (f'{r["next_bar_r2_low"]:.3%} to '
                          f'{r["next_bar_r2_high"]:.3%}')
            errors.append([
                r["asset"], fmt(r.get("forecast_rmse_bp"), 3),
                fmt(r.get("benchmark_rmse_bp"), 3), limits,
            ])
        spread = {r["asset"]: {} for r in rows}
        for v in self.study.tables["spreads"]:
            if v["scope"] == "matched":
                spread[v["asset"]][v["group"]] = v.get("bp_per_contract")
        return [
            "<section><h2>Same-bar fit</h2>"
            "<p>Regress mid-price changes on current and prior OFI "
            "using evaluation pairs.</p>",
            chart(rows, "same_bar_r2", "Same-bar R-squared", 2),
            "</section><section><h2>Next-bar forecast</h2>",
            "<p>Predict the next move in basis points from prior OFI. "
            "A negative R² favours the calibration mean.</p>",
            chart(rows, "next_bar_r2", "Next-bar R-squared", 4),
            table(["Asset", "Model RMSE (bp)", "Benchmark RMSE (bp)",
                   "Next-bar R² (95% CI)"], errors),
            "<p>Intervals resample whole evaluation days "
            "with the forecast model held fixed.</p>",
            "</section><section><h2>Impact across markets</h2>",
            table(["Asset", "Test pairs", "Median min", "Impact (bp)",
                   "Power [95% CI]", "Spread t"], data),
            "<p>Impact is the fitted move for one calibration standard "
            "deviation of OFI. Spread t tests the interaction between OFI "
            "and the previous bar’s closing spread.</p></section>",
            "<section><h2>Impact by spread (bp per contract)</h2>",
            table(["Asset", "Narrow", "Middle", "Wide"],
                  [[r] + [fmt(d.get(k), 2)
                          for k in ("narrow", "middle", "wide")]
                   for r, d in spread.items()]),
            "<p>Group by prior closing spread using calibration "
            "terciles.</p></section>",
        ]

    @staticmethod
    def csv_bytes(rows: list[dict]) -> bytes:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, keys, lineterminator="\n")
        w.writeheader()
        for row in rows:
            clean = {}
            for key, val in row.items():
                if isinstance(val, (np.floating, float)):
                    val = format(val, ".12g") if np.isfinite(val) else ""
                clean[key] = val
            w.writerow(clean)
        return buf.getvalue().encode("utf-8")

    def export(self, folder: Path) -> Path:
        study = self.study
        feed = study.feed
        full = study.complete
        manifest = {
            "status": "complete" if full else "incomplete",
            "input_sha256": hashlib.sha256(
                b"".join(sorted(feed.hashes))
            ).hexdigest(),
            "package_sha256": package_digest(),
            "versions": {p: version(p) for p in (
                "databento-dbn", "numpy", "zstandard"
            )},
            "python": sys.version.split()[0],
            "totals": dict(sorted(feed.counts.items())),
            "notes": study.notes,
        }
        items = {
            "report.html": self.html().encode("utf-8"),
            "run.json": json.dumps(manifest, indent=2).encode("utf-8"),
            "methods.txt": METHODS.encode("utf-8"),
        }
        for name, rows in study.tables.items():
            if rows:
                items[name + ".csv"] = self.csv_bytes(rows)
        buffer = io.BytesIO()
        with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
            for name, body in items.items():
                archive.writestr(name, body)
        with ZipFile(buffer) as archive:
            for name, body in items.items():
                if archive.read(name) != body:
                    raise OSError(f"Failed to verify {name}")
        folder.mkdir(parents=True, exist_ok=True)
        stem = "crypto_ofi_results" if full else "crypto_ofi_incomplete"
        for num in range(1, 10000):
            identifier = "" if num == 1 else f"_{num}"
            dest = folder / f"{stem}{identifier}.zip"
            try:
                with dest.open("xb") as f:
                    f.write(buffer.getbuffer())
                    f.flush()
                    os.fsync(f.fileno())
            except FileExistsError:
                continue
            if dest.read_bytes() != buffer.getvalue():
                raise OSError(f"Read-back failed for {dest.name}")
            return dest
        raise ValueError("Choose another output directory")
