"""Build the offline viewer from measured summaries. Python stdlib only."""
import sys, csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
D=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
def data(name):
    with (D/(name+'.csv')).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
tables={n:data(n) for n in ('map','sweeps','regret','barrier','followup','sensitivity')}
tables['meta']=json.loads((D/'verified.json').read_text(encoding='utf8'))
assert len(tables['map'])==192 and len(tables['sweeps'])==768
assert {x["mode"] for x in tables['map']}=={'eager','graph'}
body=(ROOT/'scripts/view.html').read_text(encoding='utf8')
assert body.count('__TABLES__')==1
doc=body.replace('__TABLES__',json.dumps(tables,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
(D/'index.html').write_text(doc,encoding='utf8')
print('Wrote',D/'index.html',len(doc),'characters')
