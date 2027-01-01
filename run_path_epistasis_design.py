#!/usr/bin/env python3
"""Configurable bidirectional path-conditioned FSFP training, epistasis audit, and multi-scaffold design."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.checkpoint import checkpoint

from step2_train_and_predict_fsfp import (
    AA20, DEFAULT_PROTECTED_POSITIONS, ParsedMutant, SaProtScorer, TotalOrderAuxTask,
    apply_parent_to_seq, canonicalize_mutant, compute_ca_distance, compute_residual_sites,
    inner_sgd_adapt_aux, listmle_loss, load_aux_tasks, min_ca_distance_to_set,
    parse_protected_positions, score_compiled_mutants, set_seed,
)



def ensure_msa_and_gemme_aligned(
    wt_aa_seq: str, msa_fasta: Optional[Path], gemme_csv: Optional[Path],
    compute_gemme_script: Path,
) -> Optional[Path]:
    """Align the working MSA. The existing GEMME script uses fixed filenames."""
    if msa_fasta is None or gemme_csv is None:
        raise ValueError("Full_FSFP requires MSA and GEMME paths.")
    lines, end, seq = read_msa_query(msa_fasta)
    if len(seq) != len(wt_aa_seq):
        raise ValueError(f"MSA query length {len(seq)} != WT length {len(wt_aa_seq)}")
    if seq != wt_aa_seq or not gemme_csv.exists():
        aligned = "\n".join([lines[0], wt_aa_seq, *lines[end:]]) + "\n"
        print(f"[MSA] Aligning query to AF3 WT and recomputing {gemme_csv}")
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "target_msa.fasta").write_text(aligned, encoding="utf-8")
            subprocess.run([sys.executable, str(compute_gemme_script.resolve()), "--msa_fasta", str((work / "target_msa.fasta").resolve()), "--out_csv", str((work / "gemme_scores.csv").resolve())], cwd=work, check=True)
            gemme_csv.write_bytes((work / "gemme_scores.csv").read_bytes())
        if seq != wt_aa_seq:
            msa_fasta.write_text(aligned, encoding="utf-8")
    return gemme_csv


def read_msa_query(msa_fasta):
    lines = msa_fasta.read_text(encoding="utf-8-sig").strip().splitlines()
    if not lines or not lines[0].startswith(">"):
        raise ValueError(f"Invalid MSA: {msa_fasta}")
    end = next((i for i in range(1, len(lines)) if lines[i].startswith(">")), len(lines))
    return lines, end, "".join(s.strip() for s in lines[1:end])


def load_evolution(path, wt):
    matrix = np.full((len(wt), 20), np.nan)
    matrix[np.arange(len(wt)), [AA20.index(aa) for aa in wt]] = 0.0
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pm = canonicalize_mutant(row["mutant"], wt)
            (pos, aa, _), = pm.sites
            matrix[pos, aa] = float(row.get("DMS_score") or row.get("gemme_score") or row["score"])
    if not np.isfinite(matrix).all():
        raise ValueError(f"Incomplete or non-finite GEMME matrix: {path}")
    return matrix


def compile_path(contexts, parent_sa, parent_aa, sites):
    """Compile one or two paths, sharing identical sequence pairs across batches."""
    terms = []
    if not sites:
        return terms
    paths = (sites,) if len(sites) == 1 else (sites, sites[::-1])
    for path in paths:
        sa, aa = parent_sa, parent_aa
        for pos, idx, _ in path:
            ctx = contexts.setdefault((sa, aa), len(contexts))
            terms.append((ctx, pos, idx, 1.0 / len(paths)))
            aa = aa[:pos] + AA20[idx] + aa[pos + 1:]
            sa = sa[:2 * pos] + AA20[idx] + sa[2 * pos + 1:]
    return terms


def encode_contexts(scorer, contexts, length):
    if not contexts:
        return tuple(torch.empty((0, n), dtype=torch.long, device=scorer.device)
                     for n in (length + 2, length + 2, length))
    ids, mask, refs = zip(*(scorer.encode_seq(sa, aa) for sa, aa in contexts))
    return torch.cat(ids), torch.cat(mask), torch.stack(refs)


def compute_batched_delta_matrices(scorer, ctx_ids, ctx_mask, ctx_ref_aa, chunk_size=16):
    """Return differentiable float32 [N, L, 20] log odds, including empty subsets."""
    length = ctx_ref_aa.size(1)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if not len(ctx_ids):
        return torch.empty((0, length, 20), device=scorer.device, dtype=torch.float32)

    def forward(ids, mask, ref):
        use_bf16 = ids.is_cuda and getattr(scorer, "dtype", None) == torch.bfloat16
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = scorer.model(input_ids=ids, attention_mask=mask).logits
        logp = F.log_softmax(logits[:, 1:length + 1, :].float(), dim=-1)
        aa = logp[:, :, scorer.vocab_mat].mean(dim=-1)
        return aa - aa.gather(2, ref.long().unsqueeze(-1))

    parts = []
    for start in range(0, len(ctx_ids), chunk_size):
        inputs = tuple(x[start:start + chunk_size].to(scorer.device)
                       for x in (ctx_ids, ctx_mask, ctx_ref_aa))
        # Keep the full gradient graph without retaining several 650M activation sets.
        if torch.is_grad_enabled() and len(ctx_ids) > chunk_size:
            parts.append(checkpoint(forward, *inputs, use_reentrant=False))
        else:
            parts.append(forward(*inputs))
    return torch.cat(parts) if len(parts) > 1 else parts[0]


def score_paths(scorer, encoded, terms, active, chunk_size):
    """Compact active context indices on CPU before indexing the GPU encoding table."""
    local = {}
    samples, ctx, pos, aa, weights = [], [], [], [], []
    for i in dict.fromkeys(active):
        for c, p, a, w in terms[i]:
            samples.append(i)
            ctx.append(local.setdefault(c, len(local)))
            pos.append(p)
            aa.append(a)
            weights.append(w)
    scores = torch.zeros(len(terms), dtype=torch.float32, device=scorer.device)
    if not samples:
        return scores
    # Queue the small host indices together before starting the expensive model pass.
    take = torch.tensor(list(local), dtype=torch.long).to(scorer.device, non_blocking=True)
    si, ci, pi, ai = torch.tensor([samples, ctx, pos, aa], dtype=torch.long).to(
        scorer.device, non_blocking=True
    )
    weight = torch.tensor(weights, dtype=torch.float32).to(scorer.device, non_blocking=True)
    delta = compute_batched_delta_matrices(
        scorer, *(x.index_select(0, take) for x in encoded), chunk_size=chunk_size
    )
    values = delta[ci, pi, ai] * weight
    return scores.index_add_(0, si, values)


def make_splits(non_anchor, anchor, reach, seed):
    rng = random.Random(seed)
    fraction = 0.25 if len(non_anchor) >= 50 else 0.5
    pos = [i for i in non_anchor if anchor is not None and reach[i, anchor]]
    neg = [i for i in non_anchor if anchor is not None and reach[anchor, i]]
    other = [i for i in non_anchor if i not in pos and i not in neg]
    base = [] if anchor is None else [anchor]
    splits = []
    for _ in range(5):
        train, val = base[:], base[:]
        for pool in (pos, neg, other):
            nodes = pool[:]
            rng.shuffle(nodes)
            cut = max(1, round(len(nodes) * fraction)) if len(nodes) >= 2 else 0
            val.extend(nodes[:cut])
            train.extend(nodes[cut:])
        if min(len(train), len(val)) < 2:
            nodes = non_anchor[:]
            rng.shuffle(nodes)
            cut = max(1 if base else 2, len(nodes) // 2)
            val, train = base + nodes[:cut], base + nodes[cut:]
        splits.append((train, val))
    return splits


@dataclass
class PathBatch:
    batch_id: str
    parent_pm: ParsedMutant
    mutants: List[ParsedMutant]
    offset: int
    numeric_proxy: np.ndarray
    reach: np.ndarray
    mccv_splits: list

    def chains(self, subset, list_n, batch_m, rng):
        # The strict numeric DAG is a total order of tied tiers.
        tiers = []
        for i in sorted(subset, key=lambda j: -self.numeric_proxy[j]):
            if not tiers or self.reach[tiers[-1][0], i]:
                tiers.append([])
            tiers[-1].append(i)
        n = min(list_n, len(tiers))
        if n < 2:
            return []
        return [[self.offset + rng.choice(tiers[k]) for k in sorted(rng.sample(range(len(tiers)), n))]
                for _ in range(batch_m)]


class PathConditionalMultiBatchDataset:
    def __init__(self, csv_path, wt_sa_seq, wt_aa_seq, scorer, seed=42, chunk_size=16):
        self.wt_aa_seq = wt_aa_seq
        self.wt_sa_seq = wt_sa_seq
        self.chunk_size = chunk_size
        self.batches = []
        self.terms = []
        self.tested_history = defaultdict(list)
        self.tested_positions = set()
        by_batch = defaultdict(list)
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                by_batch[row["batch_id"].strip()].append(row)
        if not by_batch:
            raise ValueError("No experimental rows")
        contexts = {}
        for bid, rows in by_batch.items():
            parents = [canonicalize_mutant(r["parent"], wt_aa_seq) for r in rows]
            types = {r["metric_type"].strip().lower() for r in rows}
            if len(types) != 1 or len({p.name for p in parents}) != 1:
                raise ValueError(f"{bid}: mixed metric_type or parent")
            mtype = types.pop()
            if mtype not in ("value", "value_low", "rank"):
                raise ValueError(f"{bid}: unsupported metric_type {mtype}")
            parent = parents[0]
            sa, aa = apply_parent_to_seq(wt_sa_seq, wt_aa_seq, parent)
            offset = len(self.terms)
            mutants, proxy = [], []
            anchor = None
            for i, row in enumerate(rows):
                pm = canonicalize_mutant(row["mutant"], wt_aa_seq)
                raw_s = row["raw_score"].strip()
                raw_val = float(raw_s)
                if not math.isfinite(raw_val):
                    raise ValueError(f"{bid}: invalid data for {pm.name}")
                proxy.append(raw_val if mtype == "value" else -raw_val)
                tag = {"value": "", "value_low": "low=", "rank": "rank="}[mtype]
                self.tested_history[pm.name].append(f"{bid}:{tag}{raw_s}")
                self.tested_positions.update(p + 1 for p, _, _ in pm.sites)
                mutants.append(pm)
                residual = compute_residual_sites(pm, parent, wt_aa_seq)
                if not residual.sites:
                    anchor = i
                self.terms.append(compile_path(contexts, sa, aa, residual.sites))
            numeric_proxy = np.asarray(proxy, dtype=np.float64)
            reach = numeric_proxy[:, None] > numeric_proxy[None, :] + 1e-9
            nodes = [i for i in range(len(rows)) if i != anchor]
            splits = make_splits(nodes, anchor, reach, seed)
            self.batches.append(PathBatch(bid, parent, mutants, offset, numeric_proxy, reach, splits))
        self.input_ids, self.attn_mask, self.ref_aa_idxs = encode_contexts(
            scorer, contexts, len(wt_aa_seq)
        )
        print(f"[Dataset] {len(self.terms)} rows, {len(self.tested_history)} variants, "
              f"{len(contexts)} distinct contexts")

    def subsets(self, fold=None, side=0):
        return {b.batch_id: range(len(b.mutants)) if fold is None else b.mccv_splits[fold][side]
                for b in self.batches}

    def scores(self, scorer, active):
        encoded = self.input_ids, self.attn_mask, self.ref_aa_idxs
        return score_paths(scorer, encoded, self.terms, active, self.chunk_size)


def compute_path_multibatch_loss(scorer, dataset, subsets, list_n, batch_m, rng):
    # Equal chain counts per batch allow a single ListMLE call per distinct list length.
    groups = defaultdict(list)
    for b in dataset.batches:
        chains = b.chains(subsets[b.batch_id], list_n, batch_m, rng)
        if chains:
            groups[len(chains[0])].extend(chains)
    if not groups:
        raise ValueError("No strictly ordered training chains")
    indices = [torch.tensor(g, dtype=torch.long).to(scorer.device, non_blocking=True)
               for g in groups.values()]
    active = (i for group in groups.values() for chain in group for i in chain)
    scores = dataset.scores(scorer, active)
    total = sum(len(index) for index in indices)
    return sum(listmle_loss(scores[index]) * (len(index) / total) for index in indices)


def batch_metrics(batch, scores, subset):
    idx = list(subset)
    u, v = np.where(batch.reach[np.ix_(idx, idx)])
    values = scores[idx]
    diff = values[u] - values[v]
    conc = float(np.where(np.abs(diff) < 1e-8, 0.5, diff > 0).mean()) if len(u) else 0.5
    rho = None
    if len(u) and len(idx) >= 4 and np.ptp(values) > 0:
        rho = float(spearmanr(batch.numeric_proxy[idx], values).statistic)
    return conc, rho


@torch.no_grad()
def eval_path_multibatch(scorer, dataset, subsets):
    training = scorer.model.training
    scorer.model.eval()
    try:
        active = (b.offset + i for b in dataset.batches for i in subsets[b.batch_id])
        scores = dataset.scores(scorer, active).cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite validation scores")
        per_batch = {b.batch_id: batch_metrics(b, scores[b.offset:], subsets[b.batch_id])
                     for b in dataset.batches}
        return float(np.mean([m[0] for m in per_batch.values()])), per_batch
    finally:
        scorer.model.train(training)


def target_step(scorer, dataset, subsets, opt, args, rng):
    opt.zero_grad(set_to_none=True)
    loss = compute_path_multibatch_loss(scorer, dataset, subsets, args.list_n, args.batch_m, rng)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(scorer.lora_params, 1.0, error_if_nonfinite=True)
    opt.step()


def inner_sgd_adapt_path_target(scorer, dataset, subsets, args, rng):
    opt = torch.optim.SGD(scorer.lora_params, lr=args.inner_lr)
    for _ in range(args.inner_steps):
        target_step(scorer, dataset, subsets, opt, args, rng)


def aux_path_loss(scorer, task: TotalOrderAuxTask, split, args, ref_len: int):
    """Compile only sampled paths for DMS tasks containing multi-site variants."""
    chains = task.sample_ordered_chains(split, args.aux_list_n, args.aux_batch_m)
    selected, inverse = torch.unique(chains, return_inverse=True)
    contexts = {}
    terms = [compile_path(contexts, task.sa_seq, task.aa_seq, task.mutants[i].sites)
             for i in selected.tolist()]
    encoded = encode_contexts(scorer, contexts, len(task.aa_seq))
    chunk = max(1, min(args.chunk_size, 16 * (ref_len ** 2) // max(1, len(task.aa_seq) ** 2)))
    scores = score_paths(scorer, encoded, terms, range(len(terms)), chunk)
    return listmle_loss(scores[inverse.to(scorer.device)])


def fomaml(scorer, dataset, tasks, args):
    # For single substitutions the legacy auxiliary loss is exactly the one-step path.
    single = {t: scorer.encode_seq(t.sa_seq, t.aa_seq) for t in tasks
              if all(len(m.sites) == 1 for m in t.mutants)}
    theta = [p.detach().clone().requires_grad_(True) for p in scorer.lora_params]
    outer = torch.optim.Adam(theta, lr=args.meta_lr)
    rng = random.Random(args.seed)
    best, best_score, stale = None, -1.0, 0
    scorer.model.train()
    for step in range(1, args.max_meta_steps + 1):
        task = rng.choice(tasks)
        scorer.load_lora_state(theta)
        if task in single:
            enc = single[task]
            inner_sgd_adapt_aux(scorer, *enc, task, args.aux_list_n, args.aux_batch_m,
                                args.inner_steps, args.inner_lr)
            delta = scorer.compute_delta_matrix(*enc)
            scores = score_compiled_mutants(delta, task.compiled)
            chains = task.sample_ordered_chains("query", args.aux_list_n, args.aux_batch_m)
            query = listmle_loss(scores[chains.to(scorer.device)])
        else:
            inner = torch.optim.SGD(scorer.lora_params, lr=args.inner_lr)
            ref_len = len(dataset.wt_aa_seq)
            for _ in range(args.inner_steps):
                inner.zero_grad(set_to_none=True)
                aux_path_loss(scorer, task, "support", args, ref_len).backward()
                torch.nn.utils.clip_grad_norm_(scorer.lora_params, 1.0, error_if_nonfinite=True)
                inner.step()
            query = aux_path_loss(scorer, task, "query", args, ref_len)
        outer.zero_grad(set_to_none=True)
        for p, g in zip(theta, torch.autograd.grad(query, scorer.lora_params)):
            p.grad = g.detach()
        torch.nn.utils.clip_grad_norm_(theta, 1.0, error_if_nonfinite=True)
        outer.step()

        if step % 5 and step != args.max_meta_steps:
            continue
        folds = []
        for fold in range(5):
            scorer.load_lora_state(theta)
            fold_rng = random.Random(args.seed + 1000 * step + fold)
            inner_sgd_adapt_path_target(scorer, dataset, dataset.subsets(fold), args, fold_rng)
            folds.append(eval_path_multibatch(scorer, dataset, dataset.subsets(fold, 1))[0])
        mean = float(np.mean(folds))
        print(f"[Gate 1] meta step {step}, MCCV5={mean:.5f}")
        if mean > best_score + 1e-4:
            best_score, stale = mean, 0
            best = [p.detach().clone() for p in theta]
        else:
            stale += 1
            if stale >= args.meta_patience:
                break
    if best is None:
        raise RuntimeError("No valid FOMAML checkpoint")
    return best, best_score


def train_ensemble(scorer, dataset, init, args, label):
    """Choose the earliest maximum on the mean five-fold curve, then refit five times."""
    def reset(seed):
        set_seed(seed)
        scorer.model.train()
        scorer.load_lora_state(init)
        if label == "Quick":
            opt = torch.optim.Adam(scorer.lora_params, lr=args.adam_lr)
        else:
            opt = torch.optim.SGD(scorer.lora_params, lr=args.sgd_lr)
        return opt, random.Random(seed)

    curve = defaultdict(list)
    for fold in range(5):
        opt, rng = reset(args.seed + 100 + fold)
        train, val = dataset.subsets(fold), dataset.subsets(fold, 1)
        for step in range(1, args.max_transfer_steps + 1):
            target_step(scorer, dataset, train, opt, args, rng)
            if step % args.eval_every == 0 or step == args.max_transfer_steps:
                curve[step].append(eval_path_multibatch(scorer, dataset, val)[0])
        print(f"[Gate 2 / {label}] fold {fold + 1}/5 complete")
    t_star = max(curve, key=lambda t: (np.mean(curve[t]), -t))
    cv = float(np.mean(curve[t_star]))
    print(f"[{label}] T*={t_star}, MCCV5={cv:.5f}")
    states = []
    full = dataset.subsets()
    for member in range(5):
        opt, rng = reset(args.seed + 17 * member)
        for _ in range(t_star):
            target_step(scorer, dataset, full, opt, args, rng)
        states.append(scorer.clone_lora_state())
        print(f"[{label}] ensemble {member + 1}/5 complete")
    return states, t_star, cv


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def publish_pair_atomically(out: Path, quick_states, full_states, summary: dict) -> None:
    """Stage both ensembles and summary metadata before replacing any previous complete run."""
    run_id = uuid.uuid4().hex
    with TemporaryDirectory(prefix=".epistasis_stage_", dir=out) as tmp:
        stage = Path(tmp)
        q_tmp = stage / "quick_ensemble.pt"
        f_tmp = stage / "full_fsfp_ensemble.pt"
        s_tmp = stage / "epistasis_summary.json"
        torch.save([[p.cpu() for p in st] for st in quick_states], q_tmp)
        torch.save([[p.cpu() for p in st] for st in full_states], f_tmp)
        summary["run_id"] = run_id
        summary["ensemble_sha256"] = {
            "quick": sha256_file(q_tmp),
            "full_fsfp": sha256_file(f_tmp),
        }
        s_tmp.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(q_tmp, out / "quick_ensemble.pt")
        os.replace(f_tmp, out / "full_fsfp_ensemble.pt")
        os.replace(s_tmp, out / "epistasis_summary.json")


@torch.no_grad()
def epistasis_audit(scorer, dataset, full_states, quick_states, checks=None):
    reports = []
    scorer.model.eval()
    for batch in dataset.batches:
        active = range(batch.offset, batch.offset + len(batch.mutants))
        pred = []
        for state in full_states + quick_states:
            scorer.load_lora_state(state)
            pred.append(dataset.scores(scorer, active)[batch.offset:batch.offset + len(batch.mutants)])
        mean = torch.stack(pred).mean(0).cpu().numpy()
        concordance, rho = batch_metrics(batch, mean, range(len(batch.mutants)))
        scores = {pm.name: float(v) for pm, v in zip(batch.mutants, mean)}
        reports.append(dict(batch_id=batch.batch_id, spearman_rho=rho,
                            pairwise_concordance=concordance, n=len(batch.mutants)))
        print(f"{batch.batch_id}: Spearman rho={rho}, Pairwise Concordance={concordance:.5f}")
    verified = []
    by_batch = {r['batch_id']: r for r in reports}
    for item in checks or []:
        batch = next((b for b in dataset.batches if b.batch_id == item['batch_id']), None)
        if batch is None: raise ValueError(f"Unknown epistasis check batch: {item['batch_id']}")
        active = range(batch.offset, batch.offset + len(batch.mutants)); preds=[]
        for state in full_states + quick_states:
            scorer.load_lora_state(state); preds.append(dataset.scores(scorer, active)[batch.offset:batch.offset + len(batch.mutants)])
        vals=torch.stack(preds).mean(0).cpu().numpy(); lookup={pm.name:float(v) for pm,v in zip(batch.mutants,vals)}
        higher=canonicalize_mutant(item['higher'],dataset.wt_aa_seq).name
        lower=canonicalize_mutant(item['lower'],dataset.wt_aa_seq).name
        if higher not in lookup or lower not in lookup: raise ValueError('Configured epistasis check variants must occur in their batch.')
        verified.append(dict(batch_id=item['batch_id'],higher=higher,lower=lower,passed=lookup[higher]>lookup[lower]))
    return dict(batches=reports, checks=verified)

@torch.no_grad()
def delta_stack(scorer, encoded, states):
    scorer.model.eval()
    stack = []
    for state in states:
        scorer.load_lora_state(state)
        stack.append(scorer.compute_delta_matrix(*encoded))
    result = torch.stack(stack).cpu().numpy().astype(np.float64)
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite scaffold predictions")
    return result


def rank_rows(rows, prefix, scope):
    """Use the same site and global rank conventions as rank_all_sites_19aa."""
    fields = (("full", "full_ucb"), ("quick", "quick_ucb"),
              ("deb", "debiased_score"), ("evol", "evol_score"))
    for key, field in fields:
        for rank, row in enumerate(sorted(rows, key=lambda r: -r[field]), 1):
            row[prefix + key] = rank
    for row in rows:
        rf, rq, rd, re = (row[prefix + key] for key, _ in fields)
        row[scope + "_consensus"] = 0.35 * rf + 0.25 * rq + 0.25 * rd + 0.15 * re
    rows.sort(key=lambda r: (r[scope + "_consensus"], -r["debiased_score"]))
    for rank, row in enumerate(rows, 1):
        row[scope + "_rank"] = rank


def scan_scaffold(scorer, meta, dataset, scaffold, pretrained, full_states, quick_states, evol, protected):
    wt = meta["aa_seq"]
    parent = canonicalize_mutant(scaffold, wt)
    sa, aa = apply_parent_to_seq(meta["sa_seq"], wt, parent)
    encoded = scorer.encode_seq(sa, aa)
    zs = delta_stack(scorer, encoded, [pretrained])[0]
    full = delta_stack(scorer, encoded, full_states)
    quick = delta_stack(scorer, encoded, quick_states)
    fm, qm = full.mean(0), quick.mean(0)
    fu, qu = fm + 0.5 * full.std(0), qm + 0.5 * quick.std(0)
    # Average over all positions where the target amino acid is a substitution.
    mask = np.array([AA20.index(c) for c in aa])[:, None] != np.arange(20)
    fs = ((fm - zs) * mask).sum(0) / mask.sum(0)
    qs = ((qm - zs) * mask).sum(0) / mask.sum(0)
    deb = 0.5 * (fm - fs) + 0.5 * (qm - qs)
    shifts = dict(full_aa_shift=dict(zip(AA20, fs.tolist())),
                  quick_aa_shift=dict(zip(AA20, qs.tolist())))
    parent_sites = {p: AA20[a] for p, a, _ in parent.sites}
    coords = meta["ca_coords"]
    rows = []
    for p, cur in enumerate(aa):
        pos = p + 1
        others = [j for j in parent_sites if j != p]
        dist = min_ca_distance_to_set(coords, p, others)
        if any(coords[j] is None for j in others):
            dist = None
        site = []
        for idx, alt in enumerate(AA20):
            if alt == cur:
                continue
            sites = parent_sites.copy()
            sites[p] = alt
            name = ":".join(f"{wt[j]}{j + 1}{a}" for j, a in sorted(sites.items())
                            if a != wt[j]) or "WT"
            history = "|".join(dataset.tested_history.get(name, []))
            site.append(dict(
                scaffold=scaffold, pos=pos, step_from_scaffold=f"{cur}{pos}{alt}",
                full_mutant=name, wt_aa=wt[p], scaffold_aa=cur, mut_aa=alt,
                full_ucb=float(fu[p, idx]), quick_ucb=float(qu[p, idx]),
                debiased_score=float(deb[p, idx]), zeroshot=float(zs[p, idx]),
                evol_score=float(evol[p, idx] - evol[p, AA20.index(cur)]),
                plddt=meta["plddt"][p], ca_dist_to_scaffold_A=dist,
                is_protected_catalytic=pos in protected, tested_history=history,
            ))
        rank_rows(site, "r_", "site")
        rows.extend(site)
    rank_rows(rows, "g_", "global")
    return rows, shifts


def select_shortlist(scans, dataset, args):
    excluded=set(dataset.tested_history) | {canonicalize_mutant(x,dataset.wt_aa_seq).name for x in args.exclude_mutants.split(',') if x.strip()}
    protected=parse_protected_positions(args.protected_positions); partners=set(canonicalize_mutant(x,dataset.wt_aa_seq).name for x in args.partner_mutations.split(',') if x.strip())
    hotspots=set(args.hotspot_positions); selected=[]; shared=Counter()
    per_scaffold={}
    for scaffold,rows in scans.items():
        chosen=[]; seen=set()
        def eligible(r):
            return r['full_mutant'] not in excluded and r['full_mutant'] not in seen and r['pos'] not in protected
        pools=[
            ('partner', [r for r in rows if r['step_from_scaffold'] in partners]),
            ('hotspot', [r for r in rows if r['pos'] in hotspots]),
            (
                'novel',
                [
                    r for r in rows
                    if r['pos'] not in dataset.tested_positions
                    and (r['ca_dist_to_scaffold_A'] is None or r['ca_dist_to_scaffold_A'] >= args.min_ca_dist)
                    and r['plddt'] is not None
                    and r['plddt'] >= args.min_plddt
                ],
            ),
        ]
        for category,pool in pools:
            pool=sorted(pool,key=lambda r:r['global_rank'])
            for row in pool:
                if len(chosen)>=args.shortlist_per_track: break
                if eligible(row): chosen.append(dict(track=scaffold,category=category,**row)); seen.add(row['full_mutant']); shared[row['pos']]+=1
        per_scaffold[scaffold]=chosen; selected.extend(chosen)
    return selected,dict(sorted(shared.items())),per_scaffold

def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report_shortlist(rows, by_track):
    for scaffold, group in by_track.items():
        print(f"\n=== Track {scaffold} ({len(group)}) ===")
        print(" #  Category  Full mutant                         Rank   Debiased")
        for i, r in enumerate(group, 1):
            print(f"{i:2}  {r['category']:<9} {r['full_mutant']:<34} "
                  f"{r['global_rank']:5} {r['debiased_score']:+10.4f}")
    print(f"\n=== Combined Shortlist ({len(rows)} variants) ===")


def parse_args():
    parser=argparse.ArgumentParser(description="Configurable path-conditioned multi-batch protein design.")
    parser.add_argument('--config',type=Path,default=None)
    parser.add_argument('--wt_json',default=None); parser.add_argument('--csv',default=None)
    parser.add_argument('--aux_dms_dir',default=None); parser.add_argument('--msa_fasta',default=None); parser.add_argument('--gemme_csv',default=None)
    parser.add_argument('--scaffolds',default=None); parser.add_argument('--protected_positions',default=None)
    parser.add_argument('--exclude_mutants',default=None); parser.add_argument('--partner_mutations',default=None); parser.add_argument('--hotspot_positions',default=None)
    parser.add_argument('--shortlist_per_track',type=int,default=None); parser.add_argument('--min_ca_dist',type=float,default=None); parser.add_argument('--min_plddt',type=float,default=None); parser.add_argument('--min_aux_rows',type=int,default=40)
    parser.add_argument('--out_dir',default=None); parser.add_argument('--model_name',default='westlake-repl/SaProt_650M_PDB')
    parser.add_argument('--seed',type=int,default=42); parser.add_argument('--chunk_size',type=int,default=16); parser.add_argument('--max_transfer_steps',type=int,default=400); parser.add_argument('--eval_every',type=int,default=5)
    parser.add_argument('--list_n',type=int,default=4); parser.add_argument('--batch_m',type=int,default=4); parser.add_argument('--adam_lr',type=float,default=1e-4); parser.add_argument('--sgd_lr',type=float,default=5e-3)
    parser.add_argument('--max_meta_steps',type=int,default=120); parser.add_argument('--meta_patience',type=int,default=6); parser.add_argument('--meta_lr',type=float,default=1e-4); parser.add_argument('--inner_steps',type=int,default=5); parser.add_argument('--inner_lr',type=float,default=5e-3); parser.add_argument('--aux_list_n',type=int,default=12); parser.add_argument('--aux_batch_m',type=int,default=6)
    args=parser.parse_args(); cfg=json.loads(args.config.read_text(encoding='utf-8')) if args.config else {}
    for key in ('wt_json','csv','aux_dms_dir','msa_fasta','gemme_csv','scaffolds','protected_positions','exclude_mutants','partner_mutations','hotspot_positions','shortlist_per_track','min_ca_dist','min_plddt','out_dir'):
        if getattr(args,key) is None and key in cfg: setattr(args,key,cfg[key])
    args.shortlist_per_track=int(args.shortlist_per_track if args.shortlist_per_track is not None else 12)
    args.min_ca_dist=float(args.min_ca_dist if args.min_ca_dist is not None else 5.0)
    args.min_plddt=float(args.min_plddt if args.min_plddt is not None else 80.0)
    args.wt_json=Path(args.wt_json or 'prepared_wt.json'); args.csv=Path(args.csv or 'examples/toy_multibatch_assays.csv')
    args.aux_dms_dir=Path(args.aux_dms_dir) if args.aux_dms_dir else None
    args.msa_fasta=Path(args.msa_fasta) if args.msa_fasta else None; args.gemme_csv=Path(args.gemme_csv) if args.gemme_csv else None
    def csv_text(value): return ','.join(map(str,value)) if isinstance(value,list) else (value or '')
    args.scaffolds=csv_text(args.scaffolds); args.protected_positions=csv_text(args.protected_positions); args.exclude_mutants=csv_text(args.exclude_mutants); args.partner_mutations=csv_text(args.partner_mutations)
    args.hotspot_positions=[int(x) for x in (args.hotspot_positions or [])] if not isinstance(args.hotspot_positions,str) else [int(x) for x in args.hotspot_positions.split(',') if x.strip()]
    args.out_dir=Path(args.out_dir or 'outputs_path_epistasis'); args.epistasis_checks=cfg.get('epistasis_checks',[])
    return args

def main():
    args=parse_args(); set_seed(args.seed); out=args.out_dir; out.mkdir(parents=True,exist_ok=True)
    meta=json.loads(args.wt_json.read_text(encoding='utf-8-sig')); wt,sa=meta['aa_seq'],meta['sa_seq']
    if len(sa)!=2*len(wt) or sa[::2]!=wt: raise ValueError('Expected an aligned AA/SaProt sequence pair.')
    msa,gemme=args.msa_fasta,args.gemme_csv
    if msa and gemme: gemme=ensure_msa_and_gemme_aligned(wt,msa,gemme,Path(__file__).with_name('compute_gemme_from_msa.py'))
    evol=load_evolution(gemme,wt) if gemme else np.zeros((len(wt),20),dtype=np.float32)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); dtype=torch.bfloat16 if device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float32
    scorer=SaProtScorer(args.model_name,device=device,dtype=dtype,lora_r=16,lora_alpha=16); pretrained=scorer.clone_lora_state()
    dataset=PathConditionalMultiBatchDataset(args.csv,sa,wt,scorer,args.seed,args.chunk_size)
    quick_states,tq,cq=train_ensemble(scorer,dataset,pretrained,args,'Quick')
    tasks=load_aux_tasks(scorer,sa,wt,args.aux_dms_dir,gemme,args.min_aux_rows) if args.aux_dms_dir or gemme else []
    init,gate1=fomaml(scorer,dataset,tasks,args) if tasks else (pretrained,{})
    full_states,tf,cf=train_ensemble(scorer,dataset,init,args,'Full_FSFP')
    audit=epistasis_audit(scorer,dataset,full_states,quick_states,args.epistasis_checks)
    scaffolds=[x.strip() for x in args.scaffolds.split(',') if x.strip()]
    if not scaffolds: scaffolds=sorted({b.parent_pm.name for b in dataset.batches}) or ['WT']
    scans={}; shifts={}
    for i,scaffold in enumerate(scaffolds):
        rows,shift=scan_scaffold(scorer,meta,dataset,scaffold,pretrained,full_states,quick_states,evol,parse_protected_positions(args.protected_positions)); scans[scaffold]=rows; shifts[scaffold]=shift
        tag=scaffold.replace(':','_'); write_rows(out/f'track_{tag}_all.csv',rows)
    shortlist,shared,by_track=select_shortlist(scans,dataset,args)
    write_rows(out/'epistasis_synthesis_shortlist.csv',shortlist) if shortlist else (out/'epistasis_synthesis_shortlist.csv').write_text('track,category\n',encoding='utf-8')
    summary={'run_id':str(uuid.uuid4()),'T_star_quick':tq,'T_star_full':tf,'MCCV5_quick':cq,'MCCV5_full':cf,'MCCV5_meta':gate1,'epistasis_audit':audit,'aa_shifts':shifts,'shared_site_counts':shared,'scaffolds':scaffolds}
    publish_pair_atomically(out,quick_states,full_states,summary)
    report_shortlist(shortlist,by_track)
    print(json.dumps(summary,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()




