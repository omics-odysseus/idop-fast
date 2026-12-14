"""Reproduce the single-cell CPU benchmarks from GEO expression matrices."""
import argparse
import csv
import gc
import gzip
import heapq
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import warnings

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
            "LOKY_MAX_CPU_COUNT", "RAYON_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pandas as pd
import psutil
from scipy import sparse
from scipy.io import mmread
from threadpoolctl import threadpool_limits
import torch

from idopnetwork_app.curve_fitting_workflow import fit_uploaded_csv
from idopnetwork.clustering.funclu import FunClu, compute_bic_scores
from idopnetwork.curve_fitting import get_power_function_params, preprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qd_fast import FastIDOP, IDOPRegressor, align_response_to_design
from sparse_counts import fit_counts

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
threadpool_limits(limits=1)
if os.name == "nt":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

SEED = 20261214
WIDTH = 320
SPECS = {
    "GSE172577": ("GSM5258385_SYSMH1_matrix.mtx.gz", 10000, 0, np.int32),
    "GSE181919": ("GSE181919_UMI_counts.txt.gz", 12000, 0, np.int32),
    "GSE103322": ("GSE103322_HNSCC_all_data.txt.gz", 5902, 5, np.float64),
}


def load_dataset(folder,code):
    name,large,skip,dtype=SPECS[code]
    path=folder/name
    rng=np.random.default_rng(SEED)
    # Sample once, then use nested prefixes for the smaller settings.
    if code=="GSE172577":
        with threadpool_limits(limits=1):
            raw=mmread(str(path)).tocsr()
        raw.eliminate_zeros()
        rows,n=raw.shape
        ci=rng.permutation(n)[:large]
        eligible=np.flatnonzero(np.diff(raw.indptr)>=.05*n)
        ng=len(eligible)
        gi=rng.permutation(eligible)[:WIDTH]
        x=raw[gi][:,ci].T.astype(dtype).tocsc()
    else:
        # Uniform gene sampling without keeping a dense copy of the whole dataset.
        heap=[]
        rows=ng=0
        with gzip.open(path,"rb") as src:
            n=len(next(src).rstrip(b"\r\n").split(b"\t"))-int(skip!=0)
            for _ in range(skip): next(src)
            ci=rng.permutation(n)[:large]
            for buf in src:
                if not buf.strip(): continue
                rows+=1
                v=np.fromstring(buf.partition(b"\t")[2],sep="\t",dtype=dtype)
                if v.size!=n or not np.isfinite(v).all() or v.min()<0:
                    raise ValueError(f"Unexpected numeric row in {code}: {rows} ({v.size}/{n})")
                if np.count_nonzero(v)<.05*n: continue
                ng+=1
                key=-rng.random()
                if len(heap)<WIDTH:
                    heapq.heappush(heap,(key,rows,v[ci]))
                elif key>heap[0][0]:
                    heapq.heapreplace(heap,(key,rows,v[ci]))
        x=sparse.csc_matrix(np.column_stack([v for _,_,v in sorted(heap,reverse=True)]))
    if x.shape!=(large,WIDTH): raise ValueError("Not enough eligible rows or cells")
    count_fractional=int(np.count_nonzero(x.data%1))
    meta=dict(dataset=code,source_rows=rows,source_cells=n,eligible=ng,
              panel_fractional_values=count_fractional)
    print("panel",meta,x.shape,flush=True)
    return x,meta


def layers(quasi,curves,model):
    xs,ys=model.get_cluster_curves(0)
    names=[f"M{i+1}" for i in range(model.n_components)]
    centers=pd.DataFrame(ys.T,index=xs,columns=names)
    means=pd.DataFrame(index=quasi.index)
    parts=[]
    sizes=[]
    for k,name in enumerate(names):
        cols=list(np.asarray(model.common_cols)[model.labels.cpu().numpy()==k])
        sizes.append(len(cols))
        means[name]=quasi[cols].mean(axis=1)
        if len(cols)>=2: parts.append((curves[cols],quasi[cols]))
    return [(centers,means)]+parts,sizes


def inputs(a,n,p):
    x=a[:n,:p].tocsc()
    genes=[f"g{i}" for i in range(p)]
    csvbytes=pd.DataFrame(x.toarray(),columns=genes).to_csv().encode()
    return x,genes,csvbytes


def run(inp,route,order=1,flat=False,kmax=6):
    """Measure the same steps, including prediction and decomposition, in both routes."""
    x,genes,buf=inp
    gc.collect()
    clock={}
    def timed(name,fn,*args,**kwargs):
        t=perf_counter()
        value=fn(*args,**kwargs)
        clock[name]=clock.get(name,0.)+perf_counter()-t
        return value
    start=perf_counter()
    if route=="full":
        raw=timed("input",fit_counts,x,genes)
    else:
        raw=timed("input",fit_uploaded_csv,buf)
    q,s=raw["quasi_dynamic"],raw["curve_sample"]
    bic=model=None
    sizes=[]
    if flat:
        pieces=[(s,q)]
    else:
        start_cluster=perf_counter()
        bic=compute_bic_scores([s],k_min=2,k_max=kmax,random_state=42,
                               parameter_data=[get_power_function_params(q)])
        ok=bic.converged & (bic.empty_cluster_count==0) & np.isfinite(bic.BIC)
        k=int(bic.loc[bic.loc[ok,"BIC"].idxmin(),"K"])
        model=FunClu(n_components=k,random_state=42).fit([s],parameter_data=[get_power_function_params(q)])
        pieces,sizes=layers(q,s,model)
        clock["cluster"]=perf_counter()-start_cluster
    results=[]
    for curves,resp in pieces:
        params=timed("params",get_power_function_params,resp)
        opts=dict(max_order=order,mix=.5,fix_mix=False,nonneg_self=True,max_interactions=0,adaptive_weights=False)
        if route=="origin":
            m=IDOPRegressor(**opts)
        else:
            m=FastIDOP(**opts,templates=route!="effect_only",sparse_effect=route!="template_only",
                       reuse_basis=route in ("full","cached"))
        timed("fit",m.fit,curves,resp,power_function_params=params)
        pred=timed("predict",m.predict,curves)
        effects=timed("effect",m.effect,curves)
        adj=timed("adjacency",m.adjacency_matrix,curves,aggregation="mean")
        design=timed("design_out",m._design,curves)
        response=timed("align",align_response_to_design,resp,design.index)
        results.append((m,pred,effects,adj,design,response))
    elapsed=perf_counter()-start
    metrics=dict(route=route,wall_s=elapsed,**{tag+"_s":clock.get(tag,0.) for tag in
            ("input","cluster","params","fit","predict","effect","adjacency","design_out","align")})
    metrics.update(retained=len(q),sizes="|".join(map(str,sizes)),nets=len(results),
                   edges=sum(int(mask(r[3].to_numpy()).sum()) for r in results),
                   pairs=sum(r[3].size for r in results),grid=len(s),
                   orders="|".join(str(r[0].max_order) for r in results),
                   basis_builds=sum(getattr(r[0],"basis_builds",0) for r in results) if route!="origin" else "",
                   templates=sum(getattr(r[0],"templates_built",0) for r in results) if route!="origin" else "")
    return metrics,(raw,bic,model,results)


def mask(array):
    return (np.abs(array)>1e-12)&~np.eye(len(array),dtype=bool)


def compare(ref,alt):
    """Compare unrounded values on matching labelled axes, including zeros."""
    a,ab,am,ar=ref
    b,bb,bm,br=alt
    metrics=dict(raw_max=0.,module_max=0.,design_max=0.,coef_max=0.,pred_max=0.,adj_max=0.,effect_max=0.,
                 edge_delta=0,sign_delta=0,effect_neq=0,adj_neq=0,changed_labels=0,
                 changed_orders=0,changed_directions=0,curve_values=0,weights=0)
    def diff(tag,x,y):
        if isinstance(x,pd.DataFrame):
            assert x.columns.equals(y.columns) and x.index.equals(y.index),tag+" has different labels"
            x,y=x.to_numpy(),y.to_numpy()
        assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),tag
        metrics[tag+"_max"]=max(metrics[tag+"_max"],float(np.max(np.abs(x-y),initial=0)))
        if tag in ("effect","adj"):
            metrics[tag+"_neq"]+=int(np.count_nonzero(x!=y))
    for key in ("quasi_dynamic","curve_params","curve_sample"):
        diff("raw",a[key],b[key])
    if am is not None:
        assert list(am.common_cols)==list(bm.common_cols)
        assert am.converged and bm.converged
        assert np.array_equal(ab.K,bb.K)
        diff("module",ab.BIC.to_numpy(),bb.BIC.to_numpy())
        metrics["changed_labels"]=int(np.count_nonzero(am.labels.numpy()!=bm.labels.numpy()))
    assert len(ar)==len(br)
    for (m,p,e,g,x,y),(mm,pp,ee,gg,xx,yy) in zip(ar,br):
        metrics["changed_orders"]+=int(m.max_order!=mm.max_order)
        metrics["changed_directions"]+=int((m.effect_constraint_directions_!=mm.effect_constraint_directions_).sum())
        for name,left,right in [("design",x,xx),("design",y,yy),("coef",m.coef_,mm.coef_),
                                ("pred",p,pp),("adj",g,gg)]:
            diff(name,left,right)
        v,u=g.to_numpy(),gg.to_numpy()
        metrics["edge_delta"]+=int(np.count_nonzero(mask(v)!=mask(u)))
        metrics["sign_delta"]+=int(np.count_nonzero((np.sign(v)!=np.sign(u))&(mask(v)|mask(u))))
        metrics["weights"]+=v.size
        assert len(e)==len(ee)==len(g)
        for curve,other in zip(e,ee):
            diff("effect",curve,other)
            metrics["curve_values"]+=curve.size
    return metrics


def prepare(a,n,p):
    inp=inputs(a,n,p)
    x,genes,buf=inp
    csv_frame=pd.read_csv(io.BytesIO(buf),index_col=0)
    csv_changes=int(np.count_nonzero(csv_frame.to_numpy()!=x.toarray()))
    values=preprocess(preprocess(csv_frame,"Z_min_add1"),"Log10_1p")
    order=np.argsort(values.sum(axis=1).to_numpy(),kind="stable")
    positions=order[int(len(order)*.01):]
    desc=dict(cells=n,genes=p,zeros_pct=100*(1-x.nnz/(n*p)),csv_input_neq=csv_changes)
    return inp,positions,desc


def audit(a,z,positions):
    # Full, unrounded arrays. All axes and feature identifiers must agree first.
    metrics=compare(a,z)
    metrics["cell_order_delta"]=int(np.count_nonzero(z[0]["cell_ids"]!=positions))
    metrics["changed_curves"]=metrics["edge_weight_neq"]=0
    metrics["offdiag_abs_max"]=0.
    for net,fast in zip(a[3],z[3]):
        adj=net[3].to_numpy()
        other=fast[3].to_numpy()
        offdiag=~np.eye(len(adj),dtype=bool)
        metrics["edge_weight_neq"]+=int(np.count_nonzero((adj!=other)&offdiag))
        metrics["offdiag_abs_max"]=max(metrics["offdiag_abs_max"],float(np.max(np.abs(adj-other)[offdiag],initial=0)))
        for s,t in zip(net[2],fast[2]):
            metrics["changed_curves"]+=int((s.to_numpy()!=t.to_numpy()).any(axis=0).sum())
    return metrics


def pair(prepared,flat,first):
    inp,positions,info=prepared
    test_order=("origin","full") if first else ("full","origin")
    timed={}
    for tag in test_order:
        with warnings.catch_warnings(record=True) as alerts:
            stats,result=run(inp,tag,order=1,flat=flat,kmax=6)
        stats["warnings"]=";".join(sorted({w.category.__name__+":"+Path(w.filename).name+":"+str(w.lineno) for w in alerts}))
        timed[tag]=stats,result
    orig,a=timed["origin"]
    fast,z=timed["full"]
    check=audit(a,z,positions)
    row=dict(**info,mode="flat" if flat else "layers",first=test_order[0],
             ratio=orig["wall_s"]/fast["wall_s"])
    for stats,tag in ((orig,"original"),(fast,"fast")):
        for name in ("wall_s","input_s","cluster_s","fit_s","effect_s","retained","sizes","nets","edges","pairs","orders","warnings"):
            row[f"{tag}_{name}"]=stats[name]
    return {**row,**check}


def timing_suite(code,folder,out,writer,offset):
    a,meta=load_dataset(folder,code)
    # Validate each new input and warm both implementations before timing.
    p=pair(prepare(a,500,24),False,True)
    print("warm-up",code,p["original_edges"],"edges",p["adj_max"],p["effect_max"],flush=True)
    cases=[(4000,192,False),(a.shape[0],192,False),(a.shape[0],320,False),(4000,192,True)]
    for rep in range(3):
        order=list(range(len(cases)))
        if rep==1: order.reverse()
        for ix in order:
            n,p,flat=cases[ix]
            pre=prepare(a,n,p)
            trial=pair(pre,flat,(rep+ix+offset)%2==0)
            row=dict(**meta,rep=rep+1,**trial)
            if writer is None:
                writer=csv.DictWriter(out,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            print(code,rep+1,n,p,row["mode"],
                  "sec",round(row["original_wall_s"],3),round(row["fast_wall_s"],3),
                  "ratio",round(row["ratio"],2),"edges",row["original_edges"],
                  "diff",row["edge_delta"],row["sign_delta"],row["adj_max"],row["effect_max"],flush=True)
            del pre
            gc.collect()
    return writer


def component_trial(inp,order,flat,rep,routes,kmax=6):
    x=inp[0]
    out={}
    for key in routes:
        with warnings.catch_warnings(record=True) as alerts:
            value,result=run(inp,key,order,flat,kmax)
        value["warnings"]=len(alerts)
        out[key]=value,result
    ref=out["origin"][1]
    rows=[]
    for key,(stats,result) in out.items():
        d=compare(ref,result) if key!="origin" else {}
        rows.append(dict(rep=rep,cells=x.shape[0],genes=x.shape[1],mode="flat" if flat else "layers",
                         max_order=order,**stats,**d))
    return rows


def component_suite(folder, out):
    panel = mmread(str(folder / "GSM6634869_OSCC_matrix.mtx.gz")).tocsr()
    panel.eliminate_zeros()
    rng = np.random.default_rng(SEED)
    cells = rng.permutation(panel.shape[1])
    genes = np.flatnonzero(np.diff(panel.indptr) >= 0.05 * panel.shape[1])
    keep = rng.permutation(genes)[:1024]
    a = panel[keep][:, cells].T.astype(np.int32)
    pilot = component_trial(inputs(a, 500, 24), 1, False, 0, ["origin", "full"], 4)[1]
    cases = [(500,48,1,False), (4000,48,1,False), (4000,96,1,False),
             (4000,192,1,False), (4000,96,3,False), (4000,192,1,True)]
    with (out / "components.csv").open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(pilot))
        writer.writeheader()
        for i in range(3):
            for n,p,order,flat in (cases if i != 1 else reversed(cases)):
                routes = ["origin","core","full"]
                if p == 192 and not flat:
                    routes.extend(["effect_only","template_only","cached"])
                step = i * (len(routes) // 3)
                routes = routes[step:] + routes[:step]
                rows = component_trial(inputs(a,n,p), order, flat, i+1, routes)
                writer.writerows(rows)
                fp.flush()
                print(i+1, n, p, order, "flat" if flat else "layers",
                      {v["route"]: round(v["wall_s"], 3) for v in rows}, flush=True)


def summaries(results):
    # Adjacency rows are sources, columns are targets. Exclude self-edges.
    w, selected = {}, {}
    for k, (_, _, effects, adj, _, _) in enumerate(results):
        a = adj.to_numpy()
        for i, j in zip(*np.where(mask(a))):
            key = f"{k}:{i}:{j}"
            v = float(a[i,j])
            w[key] = v
            if k == 0:  # do not pool module and gene trajectories
                continue
            label = "positive" if v > 0 else "negative"
            if label not in selected or abs(v) > abs(selected[label]["w"]):
                f = effects[j]
                selected[label] = dict(w=v, key=key, x=f.index.to_numpy(float).tolist(),
                                       y=f.iloc[:,i].to_numpy(float).tolist())
    return w, selected


def worker(route, n, p, nnz, dtype):
    proc = psutil.Process()
    def read_array(length, dt):
        a = np.empty(length, dtype=dt)
        if sys.stdin.buffer.readinto(a) != a.nbytes:
            raise EOFError("incomplete input")
        return a
    if route == "origin":
        x = None
        # Fixed size read to avoid a second copy of the CSV on Windows.
        buf = sys.stdin.buffer.read(nnz)
        assert len(buf) == nnz
    else:
        v = read_array(nnz,dtype)
        ix = read_array(nnz,np.int32)
        ptr = read_array(p+1,np.int32)
        x = sparse.csc_matrix((v,ix,ptr),shape=(n,p),copy=False)
        buf = None
    inp = (x,[f"g{i}" for i in range(p)],buf)
    gc.collect()
    initial = proc.memory_info()
    with warnings.catch_warnings(record=True) as caught:
        stats, output = run(inp,route,order=1,flat=False,kmax=6)
    end = proc.memory_info()
    data = dict(route=route,start_mib=initial.rss/2**20, prior_peak_mib=initial.peak_wset/2**20,
                peak_mib=end.peak_wset/2**20, final_mib=end.rss/2**20,
                nets=stats["nets"],edges=stats["edges"],grid=stats["grid"],retained=stats["retained"],
                pairs=stats["pairs"],sizes=stats["sizes"],warnings=sorted(set(t.category.__name__ for t in caught)))
    w, sel = summaries(output[3])
    print(json.dumps([data,w,sel],allow_nan=False))


def run_one(route,x,buf):
    n,p = x.shape
    payload = buf if route=="origin" else (
        x.data.tobytes()+x.indices.astype(np.int32,copy=False).tobytes()+x.indptr.astype(np.int32,copy=False).tobytes())
    cmd = [sys.executable,"-I","-B","-X","utf8",__file__,"--worker",route,str(n),str(p),
           str(len(buf) if route=="origin" else x.nnz),str(x.dtype)]
    msg = subprocess.check_output(cmd,input=payload)
    return json.loads(msg.decode("utf-8").splitlines()[-1])


def memory_trial(x,buf,swap):
    routes = ["full","origin"] if swap else ["origin","full"]
    outputs = {r:run_one(r,x,buf) for r in routes}
    orig,wa,ca = outputs["origin"]
    fast,wb,cb = outputs["full"]
    for field in ("nets","edges","grid","retained","pairs","sizes"):
        assert orig[field] == fast[field],field
    assert wa == wb and ca == cb
    return [outputs[r][0] for r in routes],wa,wb,ca,cb


def memory_suite(folder, out, codes):
    prev = pd.read_csv(out/"results.csv")
    with (out/"peak_memory.csv").open("x",encoding="utf-8",newline="") as fp, \
         (out/"plot_pairs.csv").open("x",encoding="utf-8",newline="") as fq:
        plot = csv.writer(fq)
        plot.writerow(["dataset","series","edge","ei","original","optimized"])
        writer = None
        for code in codes:
            d = list(SPECS).index(code)
            a,_ = load_dataset(folder,code)
            n,p = a.shape
            x,_,buf = inputs(a,n,p)
            old = prev[(prev.dataset==code)&(prev.genes==p)&(prev.cells==n)&(prev["mode"]=="layers")]
            for rep in range(1,4):
                rows,wa,wb,ca,cb = memory_trial(x,buf,(rep+d)%2==0)
                assert len(old)==3 and (old.original_edges==len(wa)).all()
                assert (old.original_pairs==rows[0]["pairs"]).all() and (old.original_sizes==rows[0]["sizes"]).all()
                for data in rows:
                    row=dict(dataset=code,cells=n,genes=p,rep=rep,**data)
                    if writer is None:
                        writer = csv.DictWriter(fp,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                fp.flush()
                if rep==1:
                    for key in wa:
                        plot.writerow([code,"weight",key,"",wa[key],wb[key]])
                    for label,a1 in ca.items():
                        for xx,y1,y2 in zip(a1["x"],a1["y"],cb[label]["y"]):
                            plot.writerow([code,label,a1["key"],xx,y1,y2])
                    fq.flush()
                print(code,rep,[(r["route"],round(r["peak_mib"],1),r["warnings"]) for r in rows],
                      len(wa),"edges; identical weights and selected curves",flush=True)
            del a,x,buf
            gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="GEO supplementary files (still gzipped)")
    parser.add_argument("--out", type=Path, required=True, help="Directory for new CSV files")
    parser.add_argument("--suite", choices=["time", "memory", "components"], default="time")
    parser.add_argument("--datasets", nargs="+", choices=list(SPECS), default=list(SPECS),
                        help="Subset for time or memory; components uses GSE215403")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.suite == "components":
        component_suite(args.folder, args.out)
    elif args.suite == "memory":
        if os.name != "nt":
            parser.error("The peak working set benchmark uses Windows process counters.")
        memory_suite(args.folder, args.out, args.datasets)
    else:
        with (args.out / "results.csv").open("x", encoding="utf-8-sig", newline="") as fp:
            writer = None
            for code in args.datasets:
                writer = timing_suite(code, args.folder, fp, writer, list(SPECS).index(code))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2], *map(int, sys.argv[3:6]), sys.argv[6])
    else:
        main()
