#!/usr/bin/env python3
"""Compute weighted conservation and evolutionary epistasis pseudo-labels from an MSA."""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
AA20="ACDEFGHIKLMNPQRSTVWY"; AA_MAP={c:i for i,c in enumerate(AA20)}
def read_fasta(path):
    seqs=[]; cur=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        line=line.strip()
        if not line: continue
        if line.startswith(">"):
            if cur: seqs.append("".join(cur)); cur=[]
        else: cur.append(line)
    if cur: seqs.append("".join(cur))
    return seqs
def main():
    p=argparse.ArgumentParser(description="Compute GEMME-style evolutionary scores from an MSA.")
    p.add_argument("--msa_fasta",default="target_msa.fasta"); p.add_argument("--out_csv",default="gemme_scores.csv")
    p.add_argument("--eval_csv",default=None); p.add_argument("--eval_batch",default=None); a=p.parse_args()
    seqs=read_fasta(Path(a.msa_fasta)); wt=seqs[0]; M,L=len(seqs),len(wt)
    if any(len(s)!=L for s in seqs): raise ValueError("All MSA rows must have equal length.")
    msa=np.array([[AA_MAP.get(c,20) for c in s] for s in seqs],dtype=np.int32)
    oh=np.eye(21,dtype=np.float32)[msa][:,:,:20]; flat=oh.reshape(M,L*20); matches=flat@flat.T
    non_gap=(msa!=20).sum(axis=1,keepdims=True).clip(min=1); denom=np.minimum(non_gap,non_gap.T)
    weights=1.0/((matches/denom)>=.80).sum(axis=1).astype(np.float32); meff=float(weights.sum())
    counts=np.einsum("m,mla->la",weights,oh); nongap=counts.sum(axis=1,keepdims=True); gap=1-(nongap[:,0]/meff).clip(0,1)
    probs=(counts+.01)/(nongap+.20); entropy=-(probs*np.log(probs)/np.log(20)).sum(axis=1)
    ident=(msa==msa[0:1,:]).mean(axis=1); shells=[]
    for threshold in (.65,.50,.35,.20):
        sub=msa[ident>=threshold]
        if len(sub)>=5: shells.append((sub==msa[0:1,:]).mean(axis=0))
    shell=np.mean(shells,axis=0) if shells else 1-entropy; jet=((1-gap)*(.5*(1-entropy)+.5*shell)).clip(.05,1)
    wi=msa[0]; wp=probs[np.arange(L),wi][:,None]; ind=jet[:,None]*(np.log(probs)-np.log(wp))
    tree=((msa!=msa[0:1,:]).astype(np.float32)*jet[None,:]).sum(axis=1); maxd=float(tree.max())+1
    epi=np.zeros((L,20),dtype=np.float32)
    for i in range(L):
        for aa in range(20):
            if aa==wi[i]: continue
            idx=np.where(msa[:,i]==aa)[0]; epi[i,aa]=-float(np.sort(tree[idx])[:3].mean()) if len(idx) else -(maxd+5*float(jet[i]))
    mask=np.ones((L,20),dtype=bool); mask[np.arange(L),wi]=False
    combo=.4*((ind-ind[mask].mean())/(ind[mask].std()+1e-8))+.6*((epi-epi[mask].mean())/(epi[mask].std()+1e-8))
    pred={}; out=Path(a.out_csv); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["mutant","DMS_score"])
        for i in range(L):
            for aa in range(20):
                if aa!=wi[i]:
                    name=f"{AA20[wi[i]]}{i+1}{AA20[aa]}"; score=float(combo[i,aa]); pred[name]=score; w.writerow([name,f"{score:.6f}"])
    valid=[]; y=[]
    if a.eval_csv:
        with open(a.eval_csv,encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                if a.eval_batch and row.get("batch_id")!=a.eval_batch: continue
                name=row.get("mutant",""); raw=row.get("raw_score",row.get("DMS_score",""))
                if name in pred and raw:
                    try: y.append(float(raw)); valid.append(pred[name])
                    except ValueError: pass
    if len(y)>=4: print(f"[Verify] zero-shot Spearman rho={spearmanr(y,valid).statistic:.4f} (n={len(y)})")
    print(f"[OK] Saved {out} ({len(pred)} mutants from M={M}, Meff={meff:.1f})")
if __name__=="__main__": main()
