"""Replay the matched and graded cases, observing RK4 trials in memory."""
import argparse
import csv, sys, math
from pathlib import Path
from unittest.mock import patch
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="Path for a new CSV file")
out = parser.parse_args().output
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "revision"))
import verify as v
def read(k):
    with (ROOT / k).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
original=v.cs.Fit.recover
points=[]
def capture(self,*a,**kw):
    p,u,s=original(self,*a,**kw)
    points.append(float(p))
    return p,u,s
checks=[]
def finish(group,name,n,d,final):
    steps=6*d
    assert len(points)==5*steps+1,(name,len(points))
    assert all(math.isfinite(p) and p>0 for p in points)
    assert abs(points[-1]-final)<1e-9
    k,p=min(((i,x)for i,x in enumerate(points) if i%5),key=lambda y:y[1])
    checks.append(dict(group=group,case=name,nodes=n,divisions=d,trials=4*steps,minimum_MPa=p,step=k//5+1,stage=k%5,endpoint_error_MPa=abs(points[-1]-final)))
    points.clear()
with patch.object(v.cs.Fit,'recover',capture):
    for x in read('revision-export/matching.csv'):
        f,j,n,d,m=[int(float(x[k]))for k in ('family','design','nodes','div','match_MPa')]
        shape=x['alternative']
        v.matched(f,j,n,d,float(m),shape)
        finish('matched '+str(m),f'F{f}/D{j} '+shape,n,d,float(x['alternative_final_MPa']))
    for x in read('revision-export/hub.csv'):
        n,d=int(x['nodes']),int(x['div'])
        c=x['control']
        if c=='graded':
            v.gh.run_case(v.gh.HUB_BETA,n,d)
        else:
            with patch.object(v.gh,'HUB_INNER_MPA',float(x['uniform_GPa'])*1000):
                v.gh.run_case(0,n,d)
        finish('graded example',c,n,d,float(x['final_MPa']))
assert len(checks)==126
for g in dict.fromkeys(x['group'] for x in checks):
    cohort=[x for x in checks if x['group']==g]
    print(g,len(cohort),sum(x['trials']for x in cohort),min(x['minimum_MPa'] for x in cohort),max(x['endpoint_error_MPa']for x in cohort),flush=True)
with out.open('x',newline='',encoding='utf-8')as f:
    w=csv.DictWriter(f,fieldnames=list(checks[0]))
    w.writeheader()
    w.writerows(checks)
