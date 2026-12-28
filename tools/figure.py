import csv
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from xml.sax.saxutils import escape


RESULTS = Path(__file__).resolve().parents[1] / 'results'


@dataclass(frozen=True)
class Scores:
    asset: str
    fit: float
    forecast: float
    low: float
    high: float

    @classmethod
    def load(cls, path: Path) -> list['Scores']:
        with path.open(encoding='utf-8', newline='') as source:
            return [
                cls(row['asset'], float(row['same_bar_r2']),
                    float(row['next_bar_r2']), float(row['next_bar_r2_low']),
                    float(row['next_bar_r2_high']))
                for row in csv.DictReader(source)
                if row['scope'] == 'matched' and row['target'] == '10'
            ]


class Comparison:
    def __init__(self, scores: list[Scores]):
        self.scores = scores
        self.fit_limit = max(.6, ceil(max(s.fit for s in scores) * 5) / 5)
        bound = max(max(abs(s.low), abs(s.high)) for s in scores)
        self.limit = max(1, ceil(bound * 100)) / 100

    def x(self, value: float) -> float:
        return 682 + 154 * value / self.limit

    def axis(self, x: float, value: float) -> str:
        colour = '#899bab' if x == 682 else '#dde5eb'
        end = 74 + 52 * len(self.scores)
        tick = f'{100 * value:g}%'
        return (
            f'<path d="M{x} 74V{end}" stroke="{colour}"/>'
            f'<text class="tick" x="{x}" y="{end + 26}">{tick}</text>'
        )

    def row(self, score: Scores, y: int) -> str:
        length = 298 * score.fit / self.fit_limit
        lo, hi = self.x(score.low), self.x(score.high)
        point = self.x(score.forecast)
        return f'''<g transform="translate(0 {y})">
  <text x="22" y="6" class="asset">{escape(score.asset)}</text>
  <rect x="94" y="-11" width="{length:.2f}" height="22" rx="3"
        fill="#08786b"/>
  <text class="value" x="462" y="6">{score.fit:.1%}</text>
  <path d="M{lo:.2f} 0H{hi:.2f}M{lo:.2f} -6v12M{hi:.2f} -6v12"
        stroke="#4160a1" stroke-width="2.5"/>
  <circle cx="{point:.2f}" cy="0" r="6" fill="#284c95"
          stroke="white" stroke-width="1.5"/>
  <text class="value" x="938" y="6">{score.forecast:+.3%}</text>
</g>'''

    def svg(self) -> str:
        height = 125 + 52 * len(self.scores)
        elements = [f'''<svg xmlns="http://www.w3.org/2000/svg"
     viewBox="0 0 960 {height}" role="img" aria-labelledby="title desc">
<title id="title">Same-bar fit and next-bar forecast scores</title>
<desc id="desc">The bars show descriptive R². Dots show forecast R².
Lines show 95% confidence intervals from resampling evaluation dates.</desc>
<style>
text {{ font:16px Arial, Helvetica, sans-serif; fill:#162d44 }}
.title {{ font-weight:700; font-size:21px }}
.asset {{ font-weight:700; font-size:18px }}
.value {{ text-anchor:end; font-size:18px; font-variant-numeric:tabular-nums }}
.tick {{ text-anchor:middle; font-size:15px }}
.note, .tick {{ fill:#53677b }}
</style>
<rect x=".5" y=".5" width="959" height="{height-1}" rx="12"
      fill="#fff" stroke="#d7e1e9"/>
<text class="title" x="22" y="31">Same-bar fit</text>
<text class="note" x="22" y="55">R² using current and previous imbalance</text>
<path d="M489 18V{height-18}" stroke="#d7e1e9"/>
<text class="title" x="515" y="31">Next-bar forecast</text>
<text class="note" x="515" y="55">R² vs training mean, 95% intervals</text>''']
        for i in range(5):
            elements.append(self.axis(94 + i * 74.5, self.fit_limit * i / 4))
            elements.append(self.axis(528 + i * 77, self.limit * (i - 2) / 2))
        elements.extend(self.row(s, 100 + i * 52)
                        for i, s in enumerate(self.scores))
        return '\n'.join([*elements, '</svg>', ''])


if __name__ == '__main__':
    chart = Comparison(Scores.load(RESULTS / 'summary.csv'))
    (RESULTS / 'fit.svg').write_text(chart.svg(), encoding='utf-8')
