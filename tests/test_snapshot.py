import csv
import json
import unittest
from pathlib import Path
from xml.etree import ElementTree

from tools.figure import Comparison, Scores


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


def rows(name):
    with (RESULTS / f'{name}.csv').open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = rows('summary')
        cls.matched = [r for r in cls.summary if r['scope'] == 'matched']
        cls.groups = {k: rows(k) for k in ('scales', 'quarters', 'spreads')}

    def group(self, name, row):
        return [r for r in self.groups[name]
                if (r['asset'], r['scope']) == (row['asset'], row['scope'])]

    def test_calendar_and_totals(self):
        manifest = json.loads((RESULTS / 'run.json').read_text('utf-8'))
        self.assertEqual(manifest['status'], 'complete')
        self.assertEqual(manifest['totals']['records'], 25_407_193)
        coverage = rows('coverage')
        trades = sum(int(r['valid_selected_trades']) for r in coverage)
        self.assertEqual(trades, 19_900_224)
        self.assertEqual(len(self.matched), 4)
        self.assertEqual({r['asset'] for r in self.matched},
                         {'BTC', 'ETH', 'SOL', 'XRP'})
        self.assertEqual(sum(int(r['test_n']) for r in self.matched), 2877)
        for row in self.matched:
            self.assertEqual(row['train_days'], '183')
            self.assertEqual(row['test_days'], '123')
            self.assertLess(row['train_end'], row['test_start'])
            self.assertEqual(row['target'], '10')

    def test_forecast_loss(self):
        for row in self.summary:
            with self.subTest(asset=row['asset'], scope=row['scope']):
                model = float(row['forecast_rmse_bp'])
                base = float(row['benchmark_rmse_bp'])
                score = 1 - (model / base) ** 2
                self.assertAlmostEqual(score, float(row['next_bar_r2']), 10)

    def test_groups_and_scales(self):
        for row in self.summary:
            count = int(row['test_n'])
            for name, key in [('quarters', 'test_n'), ('spreads', 'n')]:
                subsample = self.group(name, row)
                self.assertEqual(sum(int(g[key]) for g in subsample), count)
            base = [s for s in self.group('scales', row)
                    if s['target'] == row['target']]
            self.assertEqual(len(base), 1)
            for key in ('same_bar_r2', 'next_bar_r2', 'same_bar_fixed_r2'):
                self.assertAlmostEqual(float(base[0][key]), float(row[key]))

    def test_readme_fit(self):
        doc = (ROOT / 'README.md').read_text(encoding='utf-8')
        text = ' '.join(doc.split())
        for row in self.matched:
            score = float(row['same_bar_r2'])
            self.assertIn(f"{score:.1%} in {row['asset']}", text)

    def test_readme_table(self):
        doc = (ROOT / 'README.md').read_text(encoding='utf-8')
        for row in self.matched:
            impact = {r['group']: float(r['bp_per_contract'])
                      for r in self.group('spreads', row)}
            cells = [row['asset'], row['test_n']]
            cells += [f'{impact[k]:.2f}' for k in ('narrow', 'middle', 'wide')]
            cells.append(f"{float(row['spread_t']):.2f}")
            self.assertIn('| ' + ' | '.join(cells) + ' |', doc)
            if row['asset'] == 'XRP':
                ratio = impact['wide'] / impact['narrow']
                self.assertIn(f'{ratio:.2f} times', doc)

    def test_figure(self):
        scores = Scores.load(RESULTS / 'summary.csv')
        chart = Comparison(scores).svg()
        self.assertEqual(chart, (RESULTS / 'fit.svg').read_text('utf-8'))
        ElementTree.fromstring(chart)
        for item in scores:
            self.assertLess(item.low, 0)
            self.assertGreater(item.high, 0)
