"""Single-thread CPU, batch one. Each trial runs in a fresh, serial subprocess."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import sys,subprocess,platform,time,json,csv,re
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .utils import norm

def table(dst, rows):
    with dst.open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure(key,dst,nwarm,ntest):
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    opt.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    net=ort.InferenceSession(str(R/(key+'.onnx')),opt,providers=['CPUExecutionProvider'])
    ids=np.load(R/'benchmark_ids.npy')
    with np.load(R/'val.npz') as f:
        idx={int(x):j for j,x in enumerate(f['ids'])}
        ix=[idx[int(x)] for x in ids]
        assert len(set(ix))==1000 and (np.bincount(f['y'][ix])==100).all()
        images=f['rgb'][ix].copy()
    def predict(im):
        z=net.run(['logits'],{'images':norm(im[None])})[0]
        return int(z.argmax(1)[0])
    for im in images[:nwarm]:predict(im)
    records=[]
    for i,im in enumerate(images[:ntest]):
        t=time.perf_counter_ns()
        pred=predict(im)
        elapsed=time.perf_counter_ns()-t
        records.append(dict(id=int(ids[i]),ns=elapsed,pred=pred))
    table(dst,records)
def run(tag,quick):
    meta=json.loads((R/"export.json").read_text())
    if not quick and any(r["smoke"] or abs(r["pytorch_correct"]-r["onnx_correct"])*100/r["n"]>=.2 for r in meta.values()):
        raise ValueError("Checkpoints or ONNX gap do not qualify for timing")
    dst=R/'results'/tag
    dst.mkdir(parents=True,exist_ok=False)
    orders=['MGD','GDM','DMG','DGM']
    cfg=dict(protocol='smoke' if quick else 'formal',orders=orders,threads=1,batch=1,ort=ort.__version__,
       numpy=np.__version__,system=platform.platform(),cpu=platform.processor(),warmup=1 if quick else 100,measured=2 if quick else 1000)
    (dst/'settings.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    all_times={m:[] for m in 'MGD'}
    summary=[]
    for j,order in enumerate(orders,1):
        for k in order:
            target=dst/f'round{j}_{k}.csv'
            subprocess.run([sys.executable,'-B','-m','deployment.benchmark',str(R),'worker',k,str(target),str(cfg['warmup']),str(cfg['measured'])],check=True)
            with target.open(encoding='utf-8-sig') as f:raw=list(csv.DictReader(f))
            assert len(raw)==len({q['id'] for q in raw})==cfg['measured']
            vals=[int(q['ns'])/1e6 for q in raw]
            assert min(vals)>0
            all_times[k].extend(vals)
            if not quick:
                summary.append(dict(model=k,trial=j,order=order,n=len(vals),p50_ms=np.median(vals),p95_ms=np.percentile(vals,95)))
                print(j,k,summary[-1]['p95_ms'],flush=True)
        if quick:
            print('Smoke test only. No performance results.')
            return
    for k,v in all_times.items():
        assert len(v)==4000
        summary.append(dict(model=k,trial='pooled',order='all',n=len(v),p50_ms=np.median(v),p95_ms=np.percentile(v,95)))
    table(dst/'latency.csv',summary)
if __name__=='__main__':
    R=Path(sys.argv.pop(1)).resolve()
    if sys.argv[1:2]==['worker']:
        measure(sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]))
    elif len(sys.argv)==2 and re.fullmatch('[A-Za-z0-9_-]+',sys.argv[1]):run(sys.argv[1],sys.argv[1]=='smoke')
    else:sys.exit('Run python -m deployment.benchmark EXPORT_DIR smoke or python -B bench.py timing1')
