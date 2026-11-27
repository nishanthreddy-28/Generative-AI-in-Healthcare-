"""Standalone model-output illustration, not a browser screenshot."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
from healthcare_app.documents import extract_document
from healthcare_app.analysis import build_analysis
from healthcare_app.report_scenarios import ReportScenarioSimulator
from healthcare_app.glucose_summary import simulated_summary
from healthcare_app.charts import scenario_examples, SCENARIO_COLORS

text = 'Report date: 2026-10-16\nDiagnosis: Type 1 diabetes\nHbA1c 8.1 % 4.0-5.6\nFasting glucose 162 mg/dL 70-99'
analysis = build_analysis([extract_document(text.encode(), 'fictional_report.txt').to_dict()], user_reviewed=True)
result = ReportScenarioSimulator().run(analysis)
summary = simulated_summary(result)
examples = scenario_examples(result)
weekly_means = [sum(day['glucose'] for day in example['values'])/7 for example in examples]
fig = plt.figure(figsize=(10.5, 7.4), facecolor='white')
grid = fig.add_gridspec(7, 1, height_ratios=[.7, 1.05, .2, 3.3, .6, .55, .8], hspace=.23,
                        left=.08, right=.96, bottom=.055, top=.97)
title = fig.add_subplot(grid[0]); title.axis('off')
title.text(0, .7, 'ClinicaGen | Report-based research scenarios', fontsize=17, weight='bold', color='#163d45')
title.text(0, .15, 'Fictional report | 3 example paths from 100 generated scenarios | No measured glucose history', fontsize=10, color='#536a70')
cards = fig.add_subplot(grid[1]); cards.axis('off')
entries = [('HbA1c | from report', '8.1 %'), ('Average glucose | simulated', f"{summary['mean']:.0f} mg/dL"),
           ('Time in range | simulated', f"{summary['in_range']:.1f}%")]
for i, (label, value) in enumerate(entries):
    x = i/3+.005
    cards.add_patch(FancyBboxPatch((x, .05), .31, .88, boxstyle='round,pad=0.01,rounding_size=.04',
                                 transform=cards.transAxes, facecolor='#f1f6f6', edgecolor='none'))
    cards.text(x+.02, .68, label, fontsize=9, color='#536a70')
    cards.text(x+.02, .25, value, fontsize=22, color='#163d45')
chart = fig.add_subplot(grid[3]); dates = result['point'].index
chart.fill_between(dates, result['core_interval_low'].glucose_mean, result['core_interval_high'].glucose_mean,
                   color='#8ba6af', alpha=.15)
chart.plot(dates, result['point'].glucose_mean, ':', color='#718487', linewidth=1.5)
for example, color, style in zip(examples, SCENARIO_COLORS, ['-', '--', ':']):
    chart.plot(dates, [day['glucose'] for day in example['values']], linestyle=style,
               marker='o', color=color, linewidth=2.1, markersize=3.8, label=example['name'])
chart.set_title('Multiple possible daily glucose patterns | 7 days after the report', loc='left', fontsize=12, pad=12, color='#163d45')
chart.set_ylabel('mg/dL', color='#536a70')
chart.xaxis.set_major_locator(mdates.DayLocator())
chart.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
chart.tick_params(colors='#536a70', labelsize=9)
chart.grid(axis='y', alpha=.15)
chart.spines[['top', 'right']].set_visible(False)
chart.spines[['left', 'bottom']].set_color('#d8e2e3')
chart.legend(loc='lower center', ncol=3, fontsize=9, frameon=True, facecolor='white', edgecolor='none')
label = fig.add_subplot(grid[4]); label.axis('off')
label.text(0, .4, 'Generated glucose ranges', fontsize=11, weight='bold', color='#163d45')
label.text(1, .4, f"Low {summary['low']:.1f}%  |  In range {summary['in_range']:.1f}%  |  High {summary['high']:.1f}%", ha='right', fontsize=10, color='#536a70')
bar = fig.add_subplot(grid[5]); offset = 0
for key, color in [('low', '#d89445'), ('in_range', '#21958b'), ('high', '#a889b4')]:
    bar.barh([0], summary[key], left=offset, color=color, height=.65)
    offset += summary[key]
bar.set_xlim(0,100); bar.axis('off')
note = fig.add_subplot(grid[6]); note.axis('off')
note.text(0, .8, f"Reported: HbA1c 8.1%. The three example weekly averages span {min(weekly_means):.0f}-{max(weekly_means):.0f} mg/dL.", fontsize=10, color='#163d45')
note.text(0, .4, 'Shading: experimental 80% marginal daily interval. Dotted grey line: central summary.', fontsize=9, color='#536a70')
note.text(0, 0, 'All glucose is simulated. Diet, exercise and insulin effects are not modelled.', fontsize=9, color='#536a70')
target = ROOT/'docs/verification/multiple_scenarios_example.png'
target.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(target, dpi=160, facecolor='white')
plt.close(fig)
print(target)
