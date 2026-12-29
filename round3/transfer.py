"""Post hoc repeatability check. Select gates using A only, then score B."""
from pathlib import Path
from statistics import median, mean
from itertools import product
from datetime import datetime, timezone
import argparse
import json
import analyze as a

def offer(root):
    d, _ = a.scan(root, 'a')
    rows = []
    for m, r, q, k in product((0, 1), a.R, a.Q, a.K):
        def wall(f):
            return median(x[0] for x in d['pipe', r, q, k, f, m])
        best = min(a.F, key=wall)
        rows.append(dict(mode=a.M[m], r=r, q=q, backend=k, a_best=best))
    return rows

def seal(root):
    if (root / 'choice.csv').exists() or (root / 'choice.json').exists():
        raise FileExistsError('This selection has already been frozen')
    rows = offer(root)
    a.write(root / 'choice.csv', rows)
    meta = dict(utc=datetime.now(timezone.utc).isoformat(),
                rule='Minimum A median of sweep medians, lower F breaks ties. Compare to always F1 on B.',
                a_sha=a.sha(root / 'a/timing.csv'), choice_sha=a.sha(root / 'choice.csv'),
                script_sha=a.sha(Path(__file__)))
    (root / 'choice.json').write_bytes((json.dumps(meta, indent=2) + '\n').encode())
    print(meta['utc'], 'A choices frozen', len(rows), 'non-F1', sum(x['a_best']!=1 for x in rows))

def evaluate(root, out):
    lock = a.load(root / 'choice.json')
    assert a.sha(root / 'a/timing.csv') == lock['a_sha']
    assert a.sha(root / 'choice.csv') == lock['choice_sha']
    assert a.sha(Path(__file__)) == lock['script_sha']
    assert a.load(root / 'a/done.json')['utc'] < lock['utc'] < a.load(root / 'b/done.json')['utc']
    rows = offer(root)
    assert list(a.read(root / 'choice.csv')) == [{k:str(v) for k,v in x.items()} for x in rows]
    b, _ = a.scan(root, 'b')
    scores = []
    for row in rows:
        m = a.M.index(row['mode'])
        z = {f:median(x[0] for x in b['pipe',row['r'],row['q'],row['backend'],f,m]) for f in a.F}
        best = min(z.values())
        using_a, fixed = z[row['a_best']], z[1]
        scores.append(dict(**row, b_best=min(z,key=z.get), b_oracle_us=a.fmt(best),
                          b_fixed_us=a.fmt(fixed), b_selected_us=a.fmt(using_a),
                          fixed_loss_pct=a.fmt(100*(fixed/best-1)), selected_loss_pct=a.fmt(100*(using_a/best-1)),
                          saved_pct=a.fmt(100*(1-using_a/fixed))))
    out.mkdir(parents=True,exist_ok=True)
    a.write(out / 'transfer.csv', scores)
    for k in a.K:
        cells = [t for t in scores if t['backend']==k]
        print(k, 'A choice vs always F1, unweighted mean B wall saving %', round(mean(x['saved_pct'] for x in cells),4))
    return scores

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['seal','score'])
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent / 'raw')
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'results')
    args = p.parse_args()
    if args.action=='seal': seal(args.root)
    else: evaluate(args.root, args.out)
