#!/usr/bin/env python3
"""Build a fixed-length homolog alignment from an offline structure JSON or MSA service."""
import argparse, io, json, math, tarfile, time, urllib.parse, urllib.request
from pathlib import Path

def read_fasta(path):
    entries=[]; name=None; seq=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        line=line.strip()
        if not line: continue
        if line.startswith(">"):
            if name is not None: entries.append((name,"".join(seq)))
            name=line[1:]; seq=[]
        else: seq.append(line)
    if name is not None: entries.append((name,"".join(seq)))
    return entries

def main():
    p=argparse.ArgumentParser(description="Build a fixed-length homolog MSA.")
    p.add_argument("--wt_json",default="prepared_wt.json"); p.add_argument("--fasta",default=None)
    p.add_argument("--af3_json",default=None); p.add_argument("--min_cov_ratio",type=float,default=.50)
    p.add_argument("--max_seqs",type=int,default=3000); p.add_argument("--out",default="target_msa.fasta")
    a=p.parse_args()
    if Path(a.wt_json).exists(): wt=json.loads(Path(a.wt_json).read_text(encoding="utf-8"))["aa_seq"]
    elif a.fasta: wt=read_fasta(Path(a.fasta))[0][1]
    else: raise FileNotFoundError("Provide --wt_json or --fasta.")
    if a.af3_json:
        data=json.loads(Path(a.af3_json).read_text(encoding="utf-8")); msa_text=data["sequences"][0]["protein"]["unpairedMsa"]
    else:
        req_data=urllib.parse.urlencode({"q":f">query\n{wt}\n","mode":"all"}).encode()
        req=urllib.request.Request("https://api.colabfold.com/ticket/msa",data=req_data,headers={"User-Agent":"saprot-fsfp/1.0"})
        ticket=json.loads(urllib.request.urlopen(req,timeout=30).read().decode()); jid=ticket["id"]
        while True:
            st=json.loads(urllib.request.urlopen(urllib.request.Request(f"https://api.colabfold.com/ticket/{jid}",headers={"User-Agent":"saprot-fsfp/1.0"}),timeout=30).read().decode())
            if st.get("status")=="COMPLETE": break
            if st.get("status")=="ERROR": raise RuntimeError(f"MSA service error: {st}")
            time.sleep(3)
        raw=urllib.request.urlopen(urllib.request.Request(f"https://api.colabfold.com/result/download/{jid}",headers={"User-Agent":"saprot-fsfp/1.0"}),timeout=60).read()
        with tarfile.open(fileobj=io.BytesIO(raw),mode="r:gz") as tar:
            member=next(m for m in tar.getmembers() if m.name.endswith("uniref.a3m")); msa_text=tar.extractfile(member).read().decode(errors="ignore")
    aa=set("ACDEFGHIKLMNPQRSTVWY-"); raw=[]; cur=[]
    for line in msa_text.replace("\x00","").splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        if line.startswith(">"):
            if cur: raw.append("".join(cur)); cur=[]
        else: cur.append(line)
    if cur: raw.append("".join(cur))
    minimum=math.ceil(len(wt)*a.min_cov_ratio); cleaned=[wt]; seen={wt}
    for s in raw:
        norm="".join(c if c in aa else "-" for c in "".join(c for c in s if not c.islower() and c!=".").upper())
        if len(norm)==len(wt) and norm not in seen and len(wt)-norm.count("-")>=minimum: seen.add(norm); cleaned.append(norm)
    if len(cleaned)>a.max_seqs:
        step=(len(cleaned)-1)/max(1,a.max_seqs-1); cleaned=[cleaned[0]]+[cleaned[1+int(i*step)] for i in range(a.max_seqs-1)]
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("".join(f">{'query' if i==0 else f'homolog_{i}'}\n{s}\n" for i,s in enumerate(cleaned)),encoding="utf-8")
    print(f"[OK] Wrote {out} with {len(cleaned)} aligned sequences (L={len(wt)}).")
if __name__=="__main__": main()
