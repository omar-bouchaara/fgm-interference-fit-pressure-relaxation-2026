"""Check the three session logs and export the matched-error comparison.
Usage: python -B summarize.py [output_dir] (defaults to this file's directory)
"""
from pathlib import Path
import hashlib, json, csv, sys
from statistics import median
src=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else src
out.mkdir(exist_ok=True,parents=True)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(f):
    with f.open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))
def emit(name,rows):
    with (out/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def key(r): return (r['method'],int(r['nodes_per_wall']),int(r['divisions_per_decade']))
order=load(src/'order.csv')
assert len(order)==1344
sessions=[1,2,3]
groups={}
errors={}
summary=[]
blocks=[]
for s in sessions:
    file=src/('session-%s.csv'%s)
    meta=json.loads(file.with_suffix('.json').read_text(encoding='utf8'))
    assert meta['complete'] and meta['session']==s and meta['raw_sha256']==sha(file)
    assert meta['program_sha256']==sha(src/'serial_timing.py') and meta['order_sha256']==sha(src/'order.csv')
    raw=load(file)
    assert len(raw)==448 and all({k:x[k] for k in y}==y for x,y in zip(raw,order[448*(s-1):448*s]))
    print(s,meta['quiet_start'],meta['idle_samples_pct'][-3:],meta['cpu'],meta['OS'],meta['power_scheme'])
    for ix,b in enumerate(meta['blocks']):
        assert all(x['num_threads']==1 for x in b['pools'])
        assert ix==b['block'] and len(set(key(x) for x in raw[ix*56:ix*56+56]))==56
        blocks.append(dict(session=s,block=ix,AC=b['AC'] and b['end']['AC'],start=b['utc'],end=b['end']['utc'],
                       wall_s=b['timed_s'],process_cpu_s=b['process_s'],other_cpu_est_pct=b['other_cpu_est_pct']))
    for k in sorted({key(r) for r in raw}):
        rows=[r for r in raw if key(r)==k]
        assert len(rows)==8 and [int(r['round']) for r in rows]==list(range(8))
        times=[float(x['wall_s']) for x in rows]
        assert min(times)>0
        for r in rows:
            e=(float(r['pressure_pct']),float(r['stress_pct']))
            if k in errors:assert max(abs(a-b) for a,b in zip(errors[k],e))<1e-9
            errors[k]=e
        groups.setdefault(k,[]).append(median(times[1:]))
        summary.append(dict(session=s,method=k[0],N=k[1],Md=k[2],pressure_pct=e[0],stress_pct=e[1],
                     cleared_s=times[0],warm_min_s=min(times[1:]),warm_median_s=median(times[1:]),warm_max_s=max(times[1:])))
assert len(groups)==56 and len(blocks)==24
emit('candidates.csv',summary)
emit('blocks.csv',blocks)
winners=[]
for tol in (1,.1,.01,.001):
    for method in ('green','strong2_factorized'):
        eligible=[k for k in groups if k[0]==method and max(errors[k])<=tol]
        best=min(eligible,key=lambda k:median(groups[k]))
        score=median(groups[best])
        row=dict(target_pct=tol,method=method,N=best[1],Md=best[2],pressure_pct=errors[best][0],stress_pct=errors[best][1],
                 median_s=score)
        for i in range(3):
            win=min(eligible,key=lambda k:groups[k][i])
            row.update({f'S{i+1}_fixed_s':groups[best][i],f'S{i+1}_best_N':win[1],f'S{i+1}_best_Md':win[2],
                        f'S{i+1}_best_s':groups[win][i]})
        winners.append(row)
        print(tol,method,best[1:],'%0.5f'%score,'fixed',*[round(x,5) for x in groups[best]],
              'session best',*['%d/%d %.5f'%(row[f'S{s}_best_N'],row[f'S{s}_best_Md'],row[f'S{s}_best_s']) for s in sessions])
emit('selected.csv',winners)
print('AC',set(b['AC'] for b in blocks),'other CPU min/median/max',*[round(f([b['other_cpu_est_pct'] for b in blocks]),3) for f in (min,median,max)])
for s in sessions:print('Block totals',s,*[round(b['wall_s'],2) for b in blocks if b['session']==s])
