"""Read-only extraction of supplied workbooks using the bundled Python runtime."""
from pathlib import Path
import json, hashlib
import openpyxl
ROOT = Path(__file__).resolve().parents[1]
(ROOT/'results').mkdir(parents=True,exist_ok=True)
audit = {}
for p in (ROOT/'附件').rglob('*.xlsx'):
    if p.name.startswith('~'): continue
    wb = openpyxl.load_workbook(p, data_only=True)
    audit[str(p.relative_to(ROOT))] = {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'sheets': []}
    for s in wb:
        rows = list(s.values)
        audit[str(p.relative_to(ROOT))]['sheets'].append({'name': s.title, 'rows':s.max_row,'columns':s.max_column,'head':rows[:4]})
        if p.name in ['附件1.xlsx','附件2.xlsx']:
            a = rows[1:]
            assert all(isinstance(x,(int,float)) for row in a for x in row)
            times = [row[0] for row in a]
            assert all(b>a for a,b in zip(times,times[1:]))
            audit[str(p.relative_to(ROOT))].update({'missing':0,'duplicate_times':0,'time_range':[times[0],times[-1]],'min':[min(c) for c in zip(*a)],'max':[max(c) for c in zip(*a)]})
            (ROOT/'results'/('environment.json' if p.name=='附件1.xlsx' else 'radius_input.json')).write_text(json.dumps(a,ensure_ascii=False),encoding='utf-8')
(ROOT/'results/data_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(f'Read {len(audit)} input/template workbooks; time axes strictly increasing; no missing numeric input.')
