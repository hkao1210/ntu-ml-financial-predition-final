"""Run with Python 3.10+ in the original checkout layout. No model fits or network access."""
import csv
import gzip
import hashlib
import re
import shutil
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

out = Path(__file__).resolve().parent
repo = out.parents[1]
root = repo.parent / 'artifacts'
tables = out / 'tables'
tables.mkdir(exist_ok=True)

def save(name, header, rows):
    with (tables / name).open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def read(path):
    with path.open() as f:
        yield from csv.DictReader(f)

manifest = []
daily = []
for path in sorted(root.rglob('*')):
    if not path.is_file() or path.name.startswith('.'):
        continue
    run = path.relative_to(root).parts[0]
    manifest.append([path.relative_to(root.parent), path.stat().st_size,
                     hashlib.sha256(path.read_bytes()).hexdigest()])
    if path.name in {'daily_results.csv','selection_daily.csv'}:
        for r in read(path):
            daily.append([run, r.get('block',''), r['date'], r.get('method') or r['config'],
                          float(r['score'])*10000, r.get('accuracy',''), r.get('rows',r.get('n',''))])
    if path.name in {'model_ranking.csv','summary.csv','fold_metrics.csv','backtest_folds.csv',
                     'selection_ranking.csv','selection_folds.csv','exploratory_2026.csv',
                     'monthly_results.csv','postproc_grid.csv','uncertainty.csv','period_comparison.csv'}:
        shutil.copyfile(path,tables / (run+'__'+path.name))
    if path.name == 'predictions.csv.gz' and run.endswith('_cv'):
        groups = defaultdict(list)
        with gzip.open(path,'rt') as f:
            for r in csv.DictReader(f):
                groups[r['block'],r['date'],r['method']].append((float(r['score']),float(r['correct'])))
        for (block,date,method), vals in groups.items():
            scores,hits = zip(*vals)
            daily.append([run,block,date,method,10000*sum(scores)/len(vals),sum(hits)/len(vals),len(vals)])
assert len({tuple(r[:4]) for r in daily}) == len(daily)
save('local_daily.csv',['run','block','date','method_or_config','score_bps','accuracy','rows'],sorted(daily))
save('artifacts.csv',['project_path','bytes','sha256'],manifest)

lines = (repo / 'REPORT_MASTER_DOSSIER.md').read_text().splitlines()
cols = ['all_up','M12','M16_MSE','M16_WLL','M19','Meta_Hard','Actual_Sub']
team = []
for line in lines:
    if line.startswith('| `2026-') or line.startswith('| **29 日總和'):
        values = [Decimal(re.search(r'([+-]?\d+\.\d+)%',v)[1]) for v in line.split('|')[2:9]]
        if '總和' in line:
            reported = values
        else:
            team.append([line.split('`')[1],*values])
assert len(team)==len(set(r[0] for r in team))==29
save('team_daily_pct.csv',['date',*cols],team)
checks = []
for start,totals in [(0,reported),(10,['-7.65','4.83',None,None,None,'5.88','3.07'])]:
    for i,total in enumerate(totals):
        if total is None:
            continue
        observed = sum(r[i+1] for r in team[start:])
        delta = observed-Decimal(total)
        limit = Decimal('0.005')*(len(team)-start+1)
        checks.append([team[start][0],cols[i],total,observed,delta,limit,abs(delta)>limit])
save('team_checks.csv',['start','series','reported_pct','sum_daily_pct','gap_pp','rounding_bound_pp','flag'],checks)
local = {r[2]:r[4] for r in daily if r[0]=='decomposed_phase2_through_dec4' and r[3]=='catboost_xs'}
assert set(local)==set(r[0] for r in team[:15])
save('matched_days_bps.csv',['date','local_catboost_xs','team_actual_rounded','team_selector_rounded','team_all_up_rounded'],
     [[r[0],local[r[0]],100*r[7],100*r[6],100*r[1]] for r in team[:15]])
print(len(manifest),len(daily),len(set(r[0] for r in daily)))
models = [s.strip('| ').split(' | ') for s in lines if s.startswith('| **`') and ' | ' in s and len(s.strip('| ').split(' | ')) == 9 and not s.startswith('| **`2026')]
assert len(models)==22
save('team_models.csv',['model','family','features','objective','settings','phase1_daily','validation','phase2','runtime'],models)
