"""Serial F3/D4 timing replication. Run from V2 or extracted reproduction root.
python -B serial_timing.py order.csv new_folder
Requires psutil and threadpoolctl as well as pinned NumPy and SciPy. No database writes.
"""
from pathlib import Path
import os,sys,time,sqlite3,subprocess,csv,json,hashlib,platform,datetime
for k in ('OPENBLAS_NUM_THREADS','OPENBLAS_DEFAULT_NUM_THREADS','MKL_NUM_THREADS',
          'OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['MKL_DOMAIN_NUM_THREADS']='MKL_DOMAIN_ALL=1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
root=Path.cwd()
def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='milliseconds')
def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def read_schedule(order,session):
    with order.open(encoding='utf-8-sig',newline='') as f:
        runs=[row for row in csv.DictReader(f) if int(row['session'])==session]
    assert len(runs)==448
    expected=[(m,n,d) for m,nn in (('green',(20,40,80,120,200,300)),
                    ('strong2_factorized',(20,40,80,120,200,300,600,900))) for n in nn for d in (2,4,8,16)]
    for ix,row in enumerate(runs):
        assert int(row['round'])==ix//56 and int(row['run_in_round'])==1+ix%56
        assert row['case']=='F3/D4' and int(row['intervals'])==6*int(row['divisions_per_decade'])
        assert row['phase']==('cache-cleared' if ix<56 else 'warm')
    for start in range(0,448,56):
        assert set((row['method'],int(row['nodes_per_wall']),int(row['divisions_per_decade'])) for row in runs[start:start+56])==set(expected)
    return runs,expected

def run_session(schedule,out,session):
    import psutil,threadpoolctl
    import numpy as np,scipy
    from scipy.interpolate import CubicSpline
    sys.path.insert(0,str(root/'code/src'))
    import creep_solver as solver
    from results_db import _reference_arrays
    runs,cases=read_schedule(schedule,session)
    filename=out/('session-%d'%session)
    def save(meta):
        filename.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    cpu=platform.processor()
    scheme=None
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as reg:
            cpu=winreg.QueryValueEx(reg,'ProcessorNameString')[0].strip()
        scheme=subprocess.check_output(['powercfg','/getactivescheme']).decode('utf8','replace').strip()
    def telemetry():
        power=psutil.sensors_battery()
        freq=psutil.cpu_freq()
        return dict(utc=utc(),AC=power.power_plugged if power else None,
                    battery_pct=power.percent if power else None,
                    reported_MHz=freq.current if freq else None,available_MB=psutil.virtual_memory().available//1000000)
    def pools():
        x=[{k:r.get(k) for k in ('internal_api','version','num_threads','threading_layer','architecture')} for r in threadpoolctl.threadpool_info()]
        assert x and all(r['num_threads']==1 for r in x),x
        return x
    db=sqlite3.connect((root/'data/results.sqlite').resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    ref=_reference_arrays(db,'reference.npz')
    published=_reference_arrays(db,'evidence/timing.npz')
    db.close()
    control={(str(m),int(n),int(d)):(p,s) for m,n,d,p,s in zip(*[published[k] for k in
        ('method','nodes','divisions','pressure_error_pct','stress_error_pct')])}
    pressure=ref['p'][::96].copy()
    assert len(pressure)==13
    interp=[CubicSpline(ref['r'][b],ref['stress'][::96,b],axis=-1) for b in range(2)]
    del ref
    for method in ('green','strong2_factorized'):
        solver.run(family=3,design=solver.DESIGNS[4],N=20,steps=12,method=method)
    meta=dict(session=session,seed=int(runs[0]['seed']),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
              psutil=psutil.__version__,threadpoolctl=threadpoolctl.__version__,pools=pools(),OS=platform.platform(),cpu=cpu,
              logical_CPUs=psutil.cpu_count(),physical_CPUs=psutil.cpu_count(logical=False),power_scheme=scheme,
              order_sha256=sha(schedule),solver_sha256=sha(root/'code/src/creep_solver.py'),program_sha256=sha(__file__),
              preparation=telemetry(),idle_samples_pct=[],blocks=[],complete=False)
    print('Session',session,'primed',cpu,meta['pools'],flush=True)
    # Sample total load for up to a minute and seek three consecutive quiet intervals.
    for _ in range(30):
        meta['idle_samples_pct'].append(psutil.cpu_percent(interval=2))
        if len(meta['idle_samples_pct'])>=3 and max(meta['idle_samples_pct'][-3:])<=15:
            break
    meta['quiet_start']=max(meta['idle_samples_pct'][-3:])<=15
    save(meta)
    print('Start',session,meta['idle_samples_pct'][-3:],meta['preparation']['AC'],flush=True)
    def system():
        s=psutil.cpu_times()
        return (s.user+s.system,s.idle)
    values={}
    with filename.with_suffix('.csv').open('x',encoding='utf8',newline='') as f:
        wr=csv.writer(f)
        wr.writerow([*runs[0].keys(),'start_utc','wall_s','process_cpu_s','call_elapsed_s','system_busy_pct','other_cpu_est_pct','pressure_pct','stress_pct'])
        for block in range(8):
            if block==1:
                for n in sorted({n for m,n,d in cases if m=='green'}):
                    solver.second_derivative_map(n)
            obs=telemetry()
            obs.update(block=block,pools=pools())
            wall=0.
            busy,idles,cpus=0.,0.,0.
            for row in runs[56*block:56*(block+1)]:
                m,n,d=row['method'],int(row['nodes_per_wall']),int(row['divisions_per_decade'])
                if block==0:
                    solver.second_derivative_map.cache_clear()
                stamp=utc()
                sys0=system()
                start=time.perf_counter()
                c0=time.process_time()
                record=solver.run(family=3,design=solver.DESIGNS[4],N=n,steps=6*d,method=m)
                cpu_s=time.process_time()-c0
                outer=time.perf_counter()-start
                sys1=system()
                b=sys1[0]-sys0[0]
                idle=sys1[1]-sys0[1]
                total=b+idle
                busy+=b;idles+=idle;cpus+=cpu_s
                if not block:
                    stride=d//2
                    target=np.stack([interp[k](record['r'][k]) for k in range(2)],axis=1)
                    ep=100*np.max(np.abs((record['p'][::stride]-pressure)/pressure))
                    es=100*np.linalg.norm(record['stress'][::stride]-target)/np.linalg.norm(target)
                    np.testing.assert_allclose([ep,es],control[m,n,d],atol=1e-9,rtol=1e-9)
                    values[m,n,d]=(ep,es)
                assert record['seconds']>0 and record['min_pressure']>0
                wall+=record['seconds']
                wr.writerow([*row.values(),stamp,record['seconds'],cpu_s,outer,
                             100*b/total if total else '',100*max(0,b-cpu_s)/total if total else '',*values[m,n,d]])
                del record
            f.flush()
            obs.update(end=telemetry(),timed_s=wall,process_s=cpus,system_busy_pct=100*busy/(busy+idles),
                       other_cpu_est_pct=100*max(0,busy-cpus)/(busy+idles))
            meta['blocks'].append(obs)
            save(meta)
            print('session',session,'round',block,'time',round(wall,3),'s, other CPU estimate',round(obs['other_cpu_est_pct'],2),'%',flush=True)
    meta.update(complete=True,final=telemetry(),raw_sha256=sha(filename.with_suffix('.csv')))
    save(meta)

if __name__=='__main__':
    schedule,out=Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve()
    if len(sys.argv)==4:
        run_session(schedule,out,int(sys.argv[3]))
    else:
        out.mkdir(parents=True,exist_ok=False)
        for session in (1,2,3):
            if session>1:time.sleep(20)
            subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),str(schedule),str(out),str(session)],check=True)
        print('Three serial sessions completed',flush=True)

