#!/usr/bin/env python3
"""
Step 2: Multi-Batch Parent-Conditioned SaProt 650M + FSFP
(LoRA + ListMLE + FOMAML + 5-fold MCCV + Ensemble + Multi-Scaffold Scan)

Supports heterogeneous wet-lab assay batches on any target protein:
  - Numeric activity measurements (`metric_type=value`, higher is better)
  - Inverse numeric measurements such as residual substrate (`metric_type=value_low`, lower is better)
  - Rank-only panels (`metric_type=rank`, 1 = best) and optional partial-order `better_than` edges
"""

import argparse
import csv
import itertools
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from scipy.stats import spearmanr
from transformers import EsmForMaskedLM, EsmTokenizer


AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA20)}
MUT_RE = re.compile(r"^([A-Za-z])(\d+)([A-Za-z])$")
WT_ALIASES = {"WT", "WILDTYPE", "WILD_TYPE"}
DEFAULT_PROTECTED_POSITIONS = ""


@dataclass
class ParsedMutant:
    """Normalized representation of WT or a sorted multi-site substitution."""
    name: str
    sites: Tuple[Tuple[int, int, str], ...]  # (pos0, mut_aa_idx, wt_aa)
    is_wt: bool = False


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch RNG seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def canonicalize_mutant(raw_mut: str, aa_seq: str) -> ParsedMutant:
    """Parse WT aliases or single/multi substitutions separated by :, -, /, +, ;."""
    s = raw_mut.strip()
    if not s or s.upper() in WT_ALIASES:
        return ParsedMutant(name="WT", sites=(), is_wt=True)

    parts = [p.strip() for p in re.split(r"[:,/+;\-]", s) if p.strip()]
    parsed_sites: List[Tuple[int, int, str, str]] = []
    seen_pos = set()
    for part in parts:
        m = MUT_RE.match(part)
        if not m:
            raise ValueError(f"Invalid mutation token '{part}' in '{raw_mut}'.")
        wt_aa, pos_str, mut_aa = m.group(1).upper(), m.group(2), m.group(3).upper()
        pos = int(pos_str)
        if pos < 1 or pos > len(aa_seq):
            raise ValueError(f"Position {pos} out of range [1, {len(aa_seq)}] in '{raw_mut}'.")
        if aa_seq[pos - 1] != wt_aa:
            raise ValueError(f"WT mismatch in '{raw_mut}': expected {wt_aa} at pos {pos}, got {aa_seq[pos - 1]}.")
        if mut_aa not in AA_TO_IDX:
            raise ValueError(f"Unsupported mutant amino acid '{mut_aa}' in '{raw_mut}'.")
        if pos in seen_pos:
            raise ValueError(f"Duplicate position {pos} in multi-mutant '{raw_mut}'.")
        seen_pos.add(pos)
        parsed_sites.append((pos - 1, AA_TO_IDX[mut_aa], wt_aa, f"{wt_aa}{pos}{mut_aa}"))

    parsed_sites.sort(key=lambda x: x[0])
    canon_name = ":".join(x[3] for x in parsed_sites)
    return ParsedMutant(
        name=canon_name,
        sites=tuple((x[0], x[1], x[2]) for x in parsed_sites),
        is_wt=False,
    )


def apply_parent_to_seq(wt_sa_seq: str, wt_aa_seq: str, parent_pm: ParsedMutant) -> Tuple[str, str]:
    """Substitute parent mutant amino acids into WT AA & SaProt sequences while keeping WT 3Di tokens."""
    if parent_pm.is_wt:
        return wt_sa_seq, wt_aa_seq
    sa_chars = list(wt_sa_seq)
    aa_chars = list(wt_aa_seq)
    for pos0, aa_idx, _ in parent_pm.sites:
        mut_aa = AA20[aa_idx]
        aa_chars[pos0] = mut_aa
        sa_chars[2 * pos0] = mut_aa
    return "".join(sa_chars), "".join(aa_chars)


def compute_residual_sites(mutant_pm: ParsedMutant, parent_pm: ParsedMutant, wt_aa_seq: str) -> ParsedMutant:
    """Return substitutions needed to transform `parent_pm` into `mutant_pm`."""
    parent_map = {pos0: AA20[a_idx] for pos0, a_idx, _ in parent_pm.sites}
    mut_map = {pos0: AA20[a_idx] for pos0, a_idx, _ in mutant_pm.sites}
    all_pos = sorted(set(parent_map.keys()) | set(mut_map.keys()))

    res_sites = []
    for pos0 in all_pos:
        p_aa = parent_map.get(pos0, wt_aa_seq[pos0])
        m_aa = mut_map.get(pos0, wt_aa_seq[pos0])
        if p_aa != m_aa:
            res_sites.append((pos0, AA_TO_IDX[m_aa], p_aa))
    return ParsedMutant(name=mutant_pm.name, sites=tuple(res_sites), is_wt=(len(res_sites) == 0))


class SaProtScorer:
    """Vectorized Eq. (8) Log-Odds scorer and LoRA wrapper for westlake-repl/SaProt_650M_PDB."""

    def __init__(
        self,
        model_name: str,
        device: torch.device,
        dtype: torch.dtype,
        lora_r: int = 16,
        lora_alpha: int = 16,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.tokenizer = EsmTokenizer.from_pretrained(model_name)
        base_model = EsmForMaskedLM.from_pretrained(model_name, torch_dtype=dtype)

        # Target Self-Attention & FFN matrices (~1.84% trainable parameters)
        target_regex = (
            r"esm\.encoder\.layer\.\d+\."
            r"(attention\.self\.(query|key|value)|attention\.output\.dense|intermediate\.dense|output\.dense)"
        )
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_regex,
            lora_dropout=0.0,
            bias="none",
            init_lora_weights=True,  # B=0 => step-0 strictly matches zero-shot
        )
        self.model = get_peft_model(base_model, lora_cfg).to(device)
        self.model.train()

        total_p = sum(p.numel() for p in self.model.parameters())
        train_p = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[Model] Loaded {model_name} on {device} ({dtype})")
        print(f"[LoRA] Trainable params: {train_p:,} / {total_p:,} ({100.0 * train_p / total_p:.2f}%)")

        self.vocab_mat = self._build_vocab_matrix().to(device)  # [20, 20]
        self.lora_params = [p for p in self.model.parameters() if p.requires_grad]

    def _build_vocab_matrix(self) -> torch.Tensor:
        """Collect token IDs for all 20 AA x 20 lowercase 3Di combinations for Eq. (8)."""
        vocab = self.tokenizer.get_vocab()
        rows = []
        ref_3di: Optional[List[str]] = None
        for aa in AA20:
            pairs = sorted(
                (tok[1], idx)
                for tok, idx in vocab.items()
                if len(tok) == 2 and tok[0] == aa and tok[1].islower() and tok[1].isalpha()
            )
            if len(pairs) != 20:
                raise RuntimeError(f"Expected 20 lowercase 3Di tokens for AA '{aa}', found {len(pairs)}.")
            cur_3di = [p[0] for p in pairs]
            if ref_3di is None:
                ref_3di = cur_3di
            elif cur_3di != ref_3di:
                raise RuntimeError(f"Inconsistent 3Di alphabet for AA '{aa}'.")
            rows.append([p[1] for p in pairs])
        return torch.tensor(rows, dtype=torch.long)

    def encode_seq(self, sa_seq: str, aa_seq: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tokenize a scaffold (WT or mutated parent) SaProt sequence."""
        enc = self.tokenizer(sa_seq, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device)
        attn_mask = enc["attention_mask"].to(self.device)
        L = len(aa_seq)
        if input_ids.shape[1] != L + 2:
            raise ValueError(f"Tokenized length mismatch: expected {L+2}, got {input_ids.shape[1]}.")
        aa_idxs = torch.tensor([AA_TO_IDX[a] for a in aa_seq], dtype=torch.long, device=self.device)
        return input_ids, attn_mask, aa_idxs

    def compute_delta_matrix(
        self, input_ids: torch.Tensor, attn_mask: torch.Tensor, ref_aa_idxs: torch.Tensor
    ) -> torch.Tensor:
        """Single forward pass yielding differentiable [L, 20] Eq. (8) log-odds relative to `ref_aa_idxs`."""
        L = ref_aa_idxs.shape[0]
        out = self.model(input_ids=input_ids, attention_mask=attn_mask)
        logits = out.logits[0, 1 : L + 1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        aa_mean_lp = log_probs[:, self.vocab_mat].mean(dim=-1)  # [L, 20]
        pos_idx = torch.arange(L, device=self.device)
        ref_lp = aa_mean_lp[pos_idx, ref_aa_idxs].unsqueeze(-1)
        return aa_mean_lp - ref_lp

    @torch.no_grad()
    def get_wt_embedding(self, input_ids: torch.Tensor, attn_mask: torch.Tensor, length: int) -> torch.Tensor:
        """Mean-pooled last hidden state vector (Eq. 5) for cosine retrieval."""
        was_training = self.model.training
        self.model.eval()
        out = self.model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
        last_h = out.hidden_states[-1][0, 1 : length + 1, :].float()
        vec = F.normalize(last_h.mean(dim=0), dim=-1)
        if was_training:
            self.model.train()
        return vec.cpu()

    @torch.no_grad()
    def score_conditional_multi(
        self,
        wt_sa_seq: str,
        wt_aa_seq: str,
        sites: Sequence[Tuple[int, int, str]],
    ) -> float:
        """
        Compute multi-site conditional Log-Odds relative to WT by averaging forward
        and reverse sequential mutation paths (keeping WT 3Di tokens fixed).
        """
        if not sites:
            return 0.0
        was_training = self.model.training
        self.model.eval()

        def _path_score(ordered_sites: Sequence[Tuple[int, int, str]]) -> float:
            cur_sa = list(wt_sa_seq)
            cur_aa = list(wt_aa_seq)
            total = 0.0
            for pos0, a_idx, _ in ordered_sites:
                ids, mask, ref_idxs = self.encode_seq("".join(cur_sa), "".join(cur_aa))
                delta = self.compute_delta_matrix(ids, mask, ref_idxs)
                total += float(delta[pos0, a_idx].item())
                new_aa = AA20[a_idx]
                cur_aa[pos0] = new_aa
                cur_sa[2 * pos0] = new_aa
            return total

        s_fwd = _path_score(sites)
        s_rev = _path_score(list(reversed(sites))) if len(sites) > 1 else s_fwd
        if was_training:
            self.model.train()
        return 0.5 * (s_fwd + s_rev)

    def clone_lora_state(self) -> List[torch.Tensor]:
        """Return detached clones of LoRA weights."""
        return [p.detach().clone() for p in self.lora_params]

    def load_lora_state(self, state: Sequence[torch.Tensor]) -> None:
        """Copy saved parameter tensors into live LoRA weights."""
        with torch.no_grad():
            for p, s in zip(self.lora_params, state):
                p.copy_(s)


def compile_mutant_tensors(
    mutants: Sequence[ParsedMutant], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Flatten residual site lists into GPU tensors for vectorized ListMLE scoring."""
    s_idx_list, pos_list, aa_list = [], [], []
    for i, m in enumerate(mutants):
        for pos0, aa_idx, _ in m.sites:
            s_idx_list.append(i)
            pos_list.append(pos0)
            aa_list.append(aa_idx)
    return (
        torch.tensor(s_idx_list, dtype=torch.long, device=device),
        torch.tensor(pos_list, dtype=torch.long, device=device),
        torch.tensor(aa_list, dtype=torch.long, device=device),
        len(mutants),
    )


def score_compiled_mutants(
    delta_mat: torch.Tensor, compiled: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]
) -> torch.Tensor:
    """Sum Eq. (8) log-odds deltas relative to the batch's parent scaffold."""
    s_idx, pos_t, aa_t, num_samples = compiled
    out = torch.zeros(num_samples, device=delta_mat.device, dtype=torch.float32)
    if s_idx.numel() > 0:
        out = out.index_add(0, s_idx, delta_mat[pos_t, aa_t])
    return out


def listmle_loss(ordered_scores: torch.Tensor) -> torch.Tensor:
    """Numerically stable Plackett-Luce ListMLE loss (Eq. 2-3)."""
    rev = ordered_scores.flip(dims=[1])
    suffix_lse = torch.logcumsumexp(rev, dim=1).flip(dims=[1])
    return (suffix_lse - ordered_scores).sum(dim=1).mean()


@dataclass
class BatchGroup:
    """Single isolated experimental batch with its own conditioned parent scaffold and preference DAG."""
    batch_id: str
    parent_pm: ParsedMutant
    parent_sa_seq: str
    parent_aa_seq: str
    mutants: List[ParsedMutant]           # Absolute mutant names (relative to WT)
    residual_mutants: List[ParsedMutant]  # Differential sites relative to parent_pm
    compiled: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]
    reach: np.ndarray                     # [n_b, n_b] strictly-better-than boolean matrix
    numeric_proxy: np.ndarray             # For Spearman diagnostic (+value or -rank)
    anchor_idx: Optional[int]             # Node matching parent_pm inside this batch
    non_anchor_indices: List[int]
    mccv_splits: List[Tuple[List[int], List[int]]]


class MultiBatchParentDataset:
    """
    Holds multiple wet-lab batches without cross-batch cycle conflicts.
    Each batch trains ListMLE strictly on intra-batch orderings conditioned on its parent scaffold.
    """

    def __init__(
        self, csv_path: Path, wt_sa_seq: str, wt_aa_seq: str, device: torch.device, seed: int = 42
    ) -> None:
        self.wt_sa_seq = wt_sa_seq
        self.wt_aa_seq = wt_aa_seq
        self.batches: List[BatchGroup] = []
        self.all_tested_mutants: Dict[str, ParsedMutant] = {}
        self.positive_singles: Dict[str, ParsedMutant] = {}

        raw_by_batch: Dict[str, List[Tuple[int, str, str, str, Optional[float], str]]] = {}
        with csv_path.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            cols = set(reader.fieldnames or [])
            req_cols = {"mutant", "batch_id", "metric_type", "raw_score"}
            if not req_cols.issubset(cols):
                raise ValueError(f"CSV must contain columns {sorted(req_cols)}, got {reader.fieldnames}")

            for row_num, row in enumerate(reader, start=2):
                raw_mut = (row.get("mutant") or "").strip()
                if not raw_mut:
                    continue
                batch_id = (row.get("batch_id") or "b1").strip()
                raw_parent = (row.get("parent") or "WT").strip() if "parent" in cols else "WT"
                mtype = (row.get("metric_type") or "value").strip().lower()
                raw_val_str = (row.get("raw_score") or "").strip()
                raw_val = float(raw_val_str) if raw_val_str else None
                bt_str = (row.get("better_than") or "").strip() if "better_than" in cols else ""
                raw_by_batch.setdefault(batch_id, []).append(
                    (row_num, raw_mut, raw_parent, mtype, raw_val, bt_str)
                )

        if not raw_by_batch:
            raise ValueError(f"No data rows found in {csv_path}.")

        for batch_id, rows in raw_by_batch.items():
            # Verify consistent parent within the batch
            parent_pms = [canonicalize_mutant(r[2], wt_aa_seq) for r in rows]
            parent_names = {p.name for p in parent_pms}
            if len(parent_names) > 1:
                raise ValueError(
                    f"Batch '{batch_id}' mixes different parents {sorted(parent_names)}. "
                    "Assign separate batch_id values for distinct parent scaffolds."
                )
            parent_pm = parent_pms[0]
            p_sa, p_aa = apply_parent_to_seq(wt_sa_seq, wt_aa_seq, parent_pm)

            mut_list: List[ParsedMutant] = []
            res_list: List[ParsedMutant] = []
            name_to_local: Dict[str, int] = {}
            scored_items: List[Tuple[int, str, float]] = []
            explicit_better: List[Tuple[int, str]] = []
            numeric_proxy: List[float] = []

            for row_num, raw_mut, _, mtype, raw_val, bt_str in rows:
                pm = canonicalize_mutant(raw_mut, wt_aa_seq)
                self.all_tested_mutants[pm.name] = pm
                if pm.name not in name_to_local:
                    idx = len(mut_list)
                    name_to_local[pm.name] = idx
                    mut_list.append(pm)
                    res_list.append(compute_residual_sites(pm, parent_pm, wt_aa_seq))
                    numeric_proxy.append(float("nan"))
                else:
                    idx = name_to_local[pm.name]

                if mtype in ("value", "value_low", "rank"):
                    if raw_val is None:
                        raise ValueError(f"Line {row_num}: metric_type='{mtype}' requires raw_score.")
                    scored_items.append((idx, mtype, raw_val))
                    numeric_proxy[idx] = raw_val if mtype == "value" else -raw_val
                elif mtype != "none":
                    raise ValueError(f"Line {row_num}: unsupported metric_type '{mtype}'.")

                if bt_str:
                    for t_raw in re.split(r"[;,]", bt_str):
                        if t_raw.strip():
                            explicit_better.append((idx, t_raw.strip()))

            # Build intra-batch strict DAG edges
            edges: List[Tuple[int, int]] = []
            if scored_items:
                mtypes = {x[1] for x in scored_items}
                if len(mtypes) > 1:
                    raise ValueError(f"Batch '{batch_id}' mixes metric types {sorted(mtypes)}.")
                mtype = next(iter(mtypes))
                key_fn = (lambda x: -x[2]) if mtype == "value" else (lambda x: x[2])
                sorted_items = sorted(scored_items, key=key_fn)

                tiers: List[List[int]] = []
                last_v = None
                for idx, _, val in sorted_items:
                    if last_v is None or abs(val - last_v) > 1e-9:
                        tiers.append([idx])
                        last_v = val
                    else:
                        tiers[-1].append(idx)
                for i in range(len(tiers)):
                    for j in range(i + 1, len(tiers)):
                        for u in tiers[i]:
                            for v in tiers[j]:
                                if u != v:
                                    edges.append((u, v))

            for u_idx, t_raw in explicit_better:
                t_pm = canonicalize_mutant(t_raw, wt_aa_seq)
                if t_pm.name not in name_to_local:
                    raise ValueError(f"Batch '{batch_id}': better_than target '{t_raw}' missing from batch.")
                v_idx = name_to_local[t_pm.name]
                if u_idx != v_idx:
                    edges.append((u_idx, v_idx))

            n_b = len(mut_list)
            reach = np.zeros((n_b, n_b), dtype=bool)
            for u, v in edges:
                reach[u, v] = True
            for k in range(n_b):
                reach |= np.outer(reach[:, k], reach[k, :])
            if any(reach[i, i] for i in range(n_b)):
                raise ValueError(f"Contradictory cycle inside batch '{batch_id}'.")

            anchor_idx = name_to_local.get(parent_pm.name)
            non_anchor = [i for i in range(n_b) if i != anchor_idx]
            if anchor_idx is not None:
                for idx in non_anchor:
                    m = mut_list[idx]
                    if parent_pm.is_wt and len(m.sites) == 1 and reach[idx, anchor_idx]:
                        self.positive_singles[m.name] = m

            splits = self._make_batch_mccv_splits(non_anchor, anchor_idx, reach, seed=seed)
            compiled = compile_mutant_tensors(res_list, device)
            bg = BatchGroup(
                batch_id=batch_id,
                parent_pm=parent_pm,
                parent_sa_seq=p_sa,
                parent_aa_seq=p_aa,
                mutants=mut_list,
                residual_mutants=res_list,
                compiled=compiled,
                reach=reach,
                numeric_proxy=np.array(numeric_proxy, dtype=np.float64),
                anchor_idx=anchor_idx,
                non_anchor_indices=non_anchor,
                mccv_splits=splits,
            )
            self.batches.append(bg)
            print(
                f"[Batch '{batch_id}'] parent={parent_pm.name}, N={n_b} items, "
                f"comparable_pairs={int(reach.sum())}"
            )

    @staticmethod
    def _make_batch_mccv_splits(
        non_anchor: List[int],
        anchor_idx: Optional[int],
        reach: np.ndarray,
        num_folds: int = 5,
        seed: int = 42,
    ) -> List[Tuple[List[int], List[int]]]:
        """Build 5 stratified 0.5:0.5 splits within a single batch, keeping parent anchor in both folds."""
        rng = random.Random(seed)
        val_frac = 0.5 if len(non_anchor) < 50 else 0.25
        pos_pool = [i for i in non_anchor if anchor_idx is not None and reach[i, anchor_idx]]
        neg_pool = [i for i in non_anchor if anchor_idx is not None and reach[anchor_idx, i]]
        oth_pool = [i for i in non_anchor if i not in pos_pool and i not in neg_pool]

        splits = []
        for _ in range(num_folds):
            base = [anchor_idx] if anchor_idx is not None else []
            sub_tr, sub_va = list(base), list(base)
            for pool in (pos_pool, neg_pool, oth_pool):
                if not pool:
                    continue
                shuf = pool[:]
                rng.shuffle(shuf)
                n_val = max(1, int(round(len(shuf) * val_frac))) if len(shuf) >= 2 else 0
                sub_va.extend(shuf[:n_val])
                sub_tr.extend(shuf[n_val:])

            if len(sub_va) < 2 or len(sub_tr) < 2:
                shuf = non_anchor[:]
                rng.shuffle(shuf)
                cut = max(1 if anchor_idx is not None else 2, len(shuf) // 2)
                sub_va = list(base) + shuf[:cut]
                sub_tr = list(base) + shuf[cut:]
            splits.append((sub_tr, sub_va))
        return splits

    @staticmethod
    def sample_batch_chains(
        bg: BatchGroup, subset: Sequence[int], list_n: int, batch_m: int, rng: random.Random
    ) -> Optional[List[List[int]]]:
        """Sample `batch_m` strictly descending comparable chains inside batch `bg`."""
        nodes = list(subset)
        adj = {u: [v for v in nodes if u != v and bg.reach[u, v]] for u in nodes}
        memo: Dict[int, int] = {}

        def longest_from(u: int) -> int:
            if u not in memo:
                memo[u] = 1 + max((longest_from(v) for v in adj[u]), default=0)
            return memo[u]

        max_chain = max((longest_from(u) for u in nodes), default=1)
        if max_chain < 2:
            return None
        target_n = min(list_n, max_chain)
        starts = [u for u in nodes if longest_from(u) >= target_n]
        chains = []
        for _ in range(batch_m):
            cur = rng.choice(starts)
            chain = [cur]
            for step in range(1, target_n):
                need = target_n - step
                cands = [v for v in adj[cur] if longest_from(v) >= need]
                cur = rng.choice(cands)
                chain.append(cur)
            chains.append(chain)
        return chains

    @staticmethod
    def eval_batch_metrics(bg: BatchGroup, scores: np.ndarray, subset: Sequence[int]) -> Tuple[float, Optional[float]]:
        """Pairwise concordance + Spearman rho inside batch `bg`."""
        pairs = [(u, v) for u in subset for v in subset if u != v and bg.reach[u, v]]
        if not pairs:
            return 0.5, None
        hits = 0.0
        for u, v in pairs:
            if scores[u] > scores[v]:
                hits += 1.0
            elif abs(scores[u] - scores[v]) < 1e-8:
                hits += 0.5
        conc = hits / len(pairs)

        valid = [i for i in subset if not math.isnan(bg.numeric_proxy[i])]
        sp = None
        if len(valid) >= 4:
            r = spearmanr([bg.numeric_proxy[i] for i in valid], [float(scores[i]) for i in valid]).statistic
            if not math.isnan(r):
                sp = float(r)
        return conc, sp

    def unique_parent_encodings(self, scorer: SaProtScorer) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Encode each unique parent scaffold (e.g. WT and D52A:L64V) once."""
        enc = {}
        for bg in self.batches:
            p_name = bg.parent_pm.name
            if p_name not in enc:
                enc[p_name] = scorer.encode_seq(bg.parent_sa_seq, bg.parent_aa_seq)
        return enc


class TotalOrderAuxTask:
    """Fast O(m*n log n) sampler for large numeric auxiliary datasets (DMS Top-2 & GEMME Task 3)."""

    def __init__(
        self,
        name: str,
        sa_seq: str,
        aa_seq: str,
        mutants: List[ParsedMutant],
        scores: np.ndarray,
        device: torch.device,
    ) -> None:
        self.name = name
        self.sa_seq = sa_seq
        self.aa_seq = aa_seq
        self.mutants = mutants
        self.scores = scores
        self.compiled = compile_mutant_tensors(mutants, device)

        idx = np.arange(len(mutants))
        np.random.shuffle(idx)
        mid = len(idx) // 2
        self.support_idx = idx[:mid]
        self.query_idx = idx[mid:]
        print(f"[AuxTask] '{name}': L={len(aa_seq)}, support={len(self.support_idx)}, query={len(self.query_idx)}")

    def sample_ordered_chains(self, split: str, list_n: int, batch_m: int) -> torch.Tensor:
        """Sample m random subsets of size n, sorted descending by fitness score."""
        pool = self.support_idx if split == "support" else self.query_idx
        n_eff = min(list_n, len(pool))
        rows = []
        for _ in range(batch_m):
            chosen = np.random.choice(pool, size=n_eff, replace=False)
            rows.append(chosen[np.argsort(-self.scores[chosen])])
        return torch.tensor(np.array(rows), dtype=torch.long)


def _parse_gemme_table(gemme_path: Path, wt_aa_seq: str) -> Tuple[List[ParsedMutant], np.ndarray]:
    """
    Parse either a standard CSV/TSV ('mutant' + score column) OR GEMME's raw
    R `write.table` matrix output ('normPred_evolCombi.txt': 20xL or Lx20).
    """
    L = len(wt_aa_seq)
    lines = [ln.strip() for ln in gemme_path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty GEMME file: {gemme_path}")

    # 1. Standard delimited file containing a 'mutant' column
    first_hdr = [c.strip().strip('"').strip("'") for c in re.split(r"[,\t]", lines[0])]
    if "mutant" in first_hdr:
        delim = "\t" if "\t" in lines[0] and "," not in lines[0] else ","
        with gemme_path.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, delimiter=delim)
            cols = set(reader.fieldnames or [])
            score_col = next((c for c in ("DMS_score", "gemme_score", "score") if c in cols), None)
            if score_col is None:
                raise ValueError(f"GEMME file {gemme_path} needs DMS_score/gemme_score/score column.")
            muts, vals = [], []
            for r in reader:
                try:
                    pm = canonicalize_mutant(r["mutant"], wt_aa_seq)
                    v = float(r[score_col])
                except Exception:
                    continue
                if not pm.is_wt and not math.isnan(v):
                    muts.append(pm)
                    vals.append(v)
            return muts, np.array(vals, dtype=np.float32)

    # 2. Raw GEMME matrix format (e.g., normPred_evolCombi.txt)
    def _toks(ln: str) -> List[str]:
        return [t.strip('"').strip("'") for t in ln.split()]

    hdr_toks = _toks(lines[0])
    body_rows = [_toks(ln) for ln in (lines if len(lines) == 20 else lines[1:])]
    muts: List[ParsedMutant] = []
    vals: List[float] = []

    # Case 2A: 20 AA rows x L position columns (R write.table default: col headers V1..VL, row names a..y)
    if len(body_rows) == 20:
        for row in body_rows:
            if len(row) == L + 1:
                row_aa, scores = row[0].upper(), row[1:]
            elif len(row) == L:
                raise ValueError(f"GEMME 20-row matrix missing row amino-acid label in {gemme_path}.")
            else:
                raise ValueError(f"Expected {L} position columns in GEMME row, got {len(row)} in {gemme_path}.")
            if row_aa not in AA_TO_IDX:
                continue
            aa_idx = AA_TO_IDX[row_aa]
            for pos0, raw_s in enumerate(scores):
                if raw_s.upper() in ("NA", "NAN", "NONE", "") or wt_aa_seq[pos0] == row_aa:
                    continue
                try:
                    v = float(raw_s)
                except ValueError:
                    continue
                if not math.isnan(v):
                    m_name = f"{wt_aa_seq[pos0]}{pos0 + 1}{row_aa}"
                    muts.append(ParsedMutant(name=m_name, sites=((pos0, aa_idx, wt_aa_seq[pos0]),), is_wt=False))
                    vals.append(v)
        return muts, np.array(vals, dtype=np.float32)

    # Case 2B: L position rows x 20 AA columns
    col_aas = [c.upper() for c in hdr_toks if len(c) == 1 and c.upper() in AA_TO_IDX]
    if len(col_aas) == 20 and len(body_rows) == L:
        aa_cols = [hdr_toks.index(c) for c in hdr_toks if len(c) == 1 and c.upper() in AA_TO_IDX]
        for pos0, row in enumerate(body_rows):
            offset = 1 if len(row) == len(hdr_toks) + 1 else 0
            for ci, mut_aa in zip(aa_cols, col_aas):
                raw_s = row[ci + offset]
                if raw_s.upper() in ("NA", "NAN", "NONE", "") or wt_aa_seq[pos0] == mut_aa:
                    continue
                try:
                    v = float(raw_s)
                except ValueError:
                    continue
                if not math.isnan(v):
                    m_name = f"{wt_aa_seq[pos0]}{pos0 + 1}{mut_aa}"
                    muts.append(ParsedMutant(name=m_name, sites=((pos0, AA_TO_IDX[mut_aa], wt_aa_seq[pos0]),), is_wt=False))
                    vals.append(v)
        return muts, np.array(vals, dtype=np.float32)

    raise ValueError(
        f"Unrecognized GEMME format in {gemme_path} (headers={len(hdr_toks)}, data_rows={len(body_rows)}, L={L})."
    )


def load_aux_tasks(
    scorer: SaProtScorer,
    wt_sa_seq: str,
    wt_aa_seq: str,
    aux_dms_dir: Optional[Path],
    gemme_csv: Optional[Path],
    min_aux_rows: int = 40,
) -> List[TotalOrderAuxTask]:
    """
    Build auxiliary tasks for meta-training:
      - With --gemme_csv: Top-2 cosine-retrieved DMS tasks + GEMME Task 3 (full FSFP).
      - Without --gemme_csv: Top-3 cosine-retrieved DMS tasks (paper Fig. 2a 'MTL no MSA').
    """
    tasks: List[TotalOrderAuxTask] = []
    has_gemme = bool(gemme_csv and gemme_csv.exists())
    num_dms_pick = 2 if has_gemme else 3

    if aux_dms_dir and aux_dms_dir.exists():
        wt_ids, wt_mask, _ = scorer.encode_seq(wt_sa_seq, wt_aa_seq)
        wt_vec = scorer.get_wt_embedding(wt_ids, wt_mask, len(wt_aa_seq))
        candidates: List[Tuple[float, Path, str, str, List[ParsedMutant], np.ndarray]] = []

        for csv_p in sorted(aux_dms_dir.rglob("*.csv")):
            with csv_p.open("r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                cols = set(reader.fieldnames or [])
                score_col = next((c for c in ("DMS_score", "fitness", "score") if c in cols), None)
                if "mutant" not in cols or score_col is None:
                    continue
                rows = list(reader)
                if len(rows) < min_aux_rows:
                    continue

                aux_sa = (rows[0].get("sa_seq") or "").strip()
                aux_aa = (rows[0].get("wt_seq") or "").strip()
                if not aux_aa and aux_sa:
                    aux_aa = aux_sa[0::2]
                if not aux_aa and "mutated_sequence" in cols:
                    seq_chars = list((rows[0].get("mutated_sequence") or "").strip())
                    ok_recon = bool(seq_chars)
                    for part in re.split(r"[:,/+;\-]", (rows[0].get("mutant") or "").strip()):
                        m = MUT_RE.match(part.strip())
                        if m and 1 <= int(m.group(2)) <= len(seq_chars):
                            seq_chars[int(m.group(2)) - 1] = m.group(1).upper()
                        elif part.strip() and part.strip().upper() not in WT_ALIASES:
                            ok_recon = False
                    if ok_recon:
                        aux_aa = "".join(seq_chars)
                if not aux_aa or len(aux_aa) > 1024:
                    continue
                if not aux_sa:
                    aux_sa = "".join(f"{a}#" for a in aux_aa)

                muts, vals = [], []
                for r in rows:
                    try:
                        pm = canonicalize_mutant(r["mutant"], aux_aa)
                        v = float(r[score_col])
                    except Exception:
                        continue
                    if not pm.is_wt and not math.isnan(v):
                        muts.append(pm)
                        vals.append(v)
                if len(muts) < min_aux_rows:
                    continue

                a_ids, a_mask, _ = scorer.encode_seq(aux_sa, aux_aa)
                a_vec = scorer.get_wt_embedding(a_ids, a_mask, len(aux_aa))
                cos_sim = float(torch.dot(wt_vec, a_vec).item())
                candidates.append((cos_sim, csv_p, aux_sa, aux_aa, muts, np.array(vals, dtype=np.float32)))

        candidates.sort(key=lambda x: -x[0])
        for rank_i, (cos_sim, csv_p, aux_sa, aux_aa, muts, vals) in enumerate(candidates[:num_dms_pick], start=1):
            print(f"[Retrieval] Top-{rank_i} DMS match: {csv_p.name} (cosine={cos_sim:.4f}, N={len(muts)})")
            tasks.append(TotalOrderAuxTask(csv_p.stem, aux_sa, aux_aa, muts, vals, scorer.device))

    if has_gemme:
        muts, vals = _parse_gemme_table(gemme_csv, wt_aa_seq)
        if len(muts) >= 40:
            tasks.append(
                TotalOrderAuxTask("GEMME_Target_MSA", wt_sa_seq, wt_aa_seq, muts, vals, scorer.device)
            )

    return tasks


def compute_multibatch_loss(
    scorer: SaProtScorer,
    dataset: MultiBatchParentDataset,
    parent_encs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    subsets_by_batch: Dict[str, Sequence[int]],
    list_n: int,
    batch_m: int,
    rng: random.Random,
) -> torch.Tensor:
    """Compute balanced mean ListMLE loss across batches using shared per-parent forward passes."""
    delta_cache: Dict[str, torch.Tensor] = {}
    losses: List[torch.Tensor] = []

    for bg in dataset.batches:
        sub = subsets_by_batch[bg.batch_id]
        chains = dataset.sample_batch_chains(bg, sub, list_n, batch_m, rng)
        if not chains:
            continue
        p_name = bg.parent_pm.name
        if p_name not in delta_cache:
            ids, mask, ref_idxs = parent_encs[p_name]
            delta_cache[p_name] = scorer.compute_delta_matrix(ids, mask, ref_idxs)
        scores = score_compiled_mutants(delta_cache[p_name], bg.compiled)
        chain_t = torch.tensor(chains, dtype=torch.long, device=scorer.device)
        losses.append(listmle_loss(scores[chain_t]))

    if not losses:
        raise RuntimeError("No active batch produced a valid ListMLE chain.")
    return torch.stack(losses).mean()


def eval_multibatch(
    scorer: SaProtScorer,
    dataset: MultiBatchParentDataset,
    parent_encs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    subsets_by_batch: Dict[str, Sequence[int]],
) -> Tuple[float, Dict[str, Tuple[float, Optional[float]]]]:
    """Evaluate macro-average concordance and per-batch concordance / Spearman rho."""
    was_training = scorer.model.training
    scorer.model.eval()
    delta_cache: Dict[str, torch.Tensor] = {}
    per_batch: Dict[str, Tuple[float, Optional[float]]] = {}

    with torch.no_grad():
        for bg in dataset.batches:
            p_name = bg.parent_pm.name
            if p_name not in delta_cache:
                ids, mask, ref_idxs = parent_encs[p_name]
                delta_cache[p_name] = scorer.compute_delta_matrix(ids, mask, ref_idxs)
            scores = score_compiled_mutants(delta_cache[p_name], bg.compiled).cpu().numpy()
            per_batch[bg.batch_id] = dataset.eval_batch_metrics(bg, scores, subsets_by_batch[bg.batch_id])

    if was_training:
        scorer.model.train()
    macro_conc = float(np.mean([v[0] for v in per_batch.values()]))
    return macro_conc, per_batch


def format_batch_metrics(per_batch: Dict[str, Tuple[float, Optional[float]]]) -> str:
    """Readable summary string of per-batch concordance and Spearman rho."""
    parts = []
    for bid, (conc, sp) in per_batch.items():
        sp_s = f"{sp:.3f}" if sp is not None else "NA"
        parts.append(f"{bid}(conc={conc:.3f}, rho={sp_s})")
    return " | ".join(parts)


def inner_sgd_adapt_aux(
    scorer: SaProtScorer,
    t_ids: torch.Tensor,
    t_mask: torch.Tensor,
    t_wt_idxs: torch.Tensor,
    task: TotalOrderAuxTask,
    list_n: int,
    batch_m: int,
    steps: int,
    inner_lr: float,
) -> None:
    """Inner-loop SGD ListMLE adaptation on an auxiliary task support split."""
    for _ in range(steps):
        delta = scorer.compute_delta_matrix(t_ids, t_mask, t_wt_idxs)
        all_scores = score_compiled_mutants(delta, task.compiled)
        chains = task.sample_ordered_chains("support", list_n, batch_m).to(scorer.device)
        loss = listmle_loss(all_scores[chains])
        grads = torch.autograd.grad(loss, scorer.lora_params)
        with torch.no_grad():
            for p, g in zip(scorer.lora_params, grads):
                p.sub_(inner_lr * g)


def inner_sgd_adapt_target(
    scorer: SaProtScorer,
    dataset: MultiBatchParentDataset,
    parent_encs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    tr_subsets: Dict[str, Sequence[int]],
    list_n: int,
    batch_m: int,
    steps: int,
    inner_lr: float,
    rng: random.Random,
) -> None:
    """Inner-loop SGD ListMLE adaptation on target MCCV sub-train splits."""
    for _ in range(steps):
        loss = compute_multibatch_loss(scorer, dataset, parent_encs, tr_subsets, list_n, batch_m, rng)
        grads = torch.autograd.grad(loss, scorer.lora_params)
        with torch.no_grad():
            for p, g in zip(scorer.lora_params, grads):
                p.sub_(inner_lr * g)


def run_fomaml_meta_training(
    scorer: SaProtScorer,
    aux_tasks: List[TotalOrderAuxTask],
    dataset: MultiBatchParentDataset,
    parent_encs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    args: argparse.Namespace,
) -> List[torch.Tensor]:
    """Stage b: First-Order MAML over auxiliary tasks with MCCV Gate-1 early stopping."""
    aux_encoded = {id(t): scorer.encode_seq(t.sa_seq, t.aa_seq) for t in aux_tasks}
    meta_theta = [p.detach().clone().requires_grad_(True) for p in scorer.lora_params]
    outer_opt = torch.optim.Adam(meta_theta, lr=args.meta_lr)

    best_val_conc = -1.0
    best_meta_state = [p.detach().clone() for p in meta_theta]
    no_improve = 0
    rng = random.Random(args.seed)

    print(f"[FOMAML] Meta-training on {len(aux_tasks)} aux task(s) (max {args.max_meta_steps} steps)...")
    for step in range(1, args.max_meta_steps + 1):
        task = rng.choice(aux_tasks)
        t_ids, t_mask, t_wt_idxs = aux_encoded[id(task)]

        scorer.load_lora_state(meta_theta)
        inner_sgd_adapt_aux(
            scorer, t_ids, t_mask, t_wt_idxs, task,
            args.aux_list_n, args.aux_batch_m, args.inner_steps, args.inner_lr,
        )

        q_delta = scorer.compute_delta_matrix(t_ids, t_mask, t_wt_idxs)
        q_scores = score_compiled_mutants(q_delta, task.compiled)
        q_chains = task.sample_ordered_chains("query", args.aux_list_n, args.aux_batch_m).to(scorer.device)
        q_loss = listmle_loss(q_scores[q_chains])
        q_grads = torch.autograd.grad(q_loss, scorer.lora_params)

        outer_opt.zero_grad()
        for m_p, q_g in zip(meta_theta, q_grads):
            m_p.grad = q_g.detach().clone()
        outer_opt.step()

        if step % 5 == 0:
            fold_concs = []
            for fold_i in range(5):
                tr_map = {bg.batch_id: bg.mccv_splits[fold_i][0] for bg in dataset.batches}
                va_map = {bg.batch_id: bg.mccv_splits[fold_i][1] for bg in dataset.batches}
                scorer.load_lora_state(meta_theta)
                fold_rng = random.Random(args.seed + 1000 * step + fold_i)
                inner_sgd_adapt_target(
                    scorer, dataset, parent_encs, tr_map,
                    args.list_n, args.batch_m, args.inner_steps, args.inner_lr, fold_rng,
                )
                c, _ = eval_multibatch(scorer, dataset, parent_encs, va_map)
                fold_concs.append(c)

            mean_conc = float(np.mean(fold_concs))
            if mean_conc > best_val_conc + 1e-4:
                best_val_conc = mean_conc
                best_meta_state = [p.detach().clone() for p in meta_theta]
                no_improve = 0
                mark = "*"
            else:
                no_improve += 1
                mark = ""
            print(f"  [Meta step {step:3d}] MCCV-5 probe macro-concordance={mean_conc:.4f} (best={best_val_conc:.4f}) {mark}")
            if no_improve >= args.meta_patience:
                print(f"[Gate 1] Early stopped FOMAML at step {step}.")
                break

    return best_meta_state


def make_transfer_optimizer(
    scorer: SaProtScorer, use_meta_sgd: bool, args: argparse.Namespace
) -> Tuple[torch.optim.Optimizer, bool]:
    """
    Create Stage-c transfer optimizer. When FOMAML meta-initialization is active, 'auto'
    uses SGD(lr=inner_lr) to match the inner-loop optimization geometry of FOMAML and Gate 1.
    """
    opt_mode = args.transfer_opt
    is_sgd = (opt_mode == "sgd") or (opt_mode == "auto" and use_meta_sgd)
    if is_sgd:
        return torch.optim.SGD(scorer.lora_params, lr=args.inner_lr), True
    return torch.optim.Adam(scorer.lora_params, lr=args.transfer_lr), False


def find_optimal_transfer_steps(
    scorer: SaProtScorer,
    meta_init_state: List[torch.Tensor],
    dataset: MultiBatchParentDataset,
    parent_encs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    use_meta_sgd: bool,
    args: argparse.Namespace,
) -> Tuple[int, float]:
    """Stage c Gate 2: Find optimal transfer step T* across 5 MCCV splits."""
    is_sgd = (args.transfer_opt == "sgd") or (args.transfer_opt == "auto" and use_meta_sgd)
    step_cap = min(args.max_transfer_steps, 200) if is_sgd else args.max_transfer_steps
    eval_points = list(range(5, step_cap + 1, 5))
    val_curves: Dict[int, List[float]] = {t: [] for t in eval_points}

    opt_label = f"SGD(lr={args.inner_lr})" if is_sgd else f"Adam(lr={args.transfer_lr})"
    print(f"[Gate 2] Searching optimal transfer step T* via 5-fold MCCV ({opt_label}, max {step_cap} steps)...")
    for fold_i in range(5):
        tr_map = {bg.batch_id: bg.mccv_splits[fold_i][0] for bg in dataset.batches}
        va_map = {bg.batch_id: bg.mccv_splits[fold_i][1] for bg in dataset.batches}
        scorer.load_lora_state(meta_init_state)
        opt, _ = make_transfer_optimizer(scorer, use_meta_sgd, args)
        rng = random.Random(args.seed + 100 + fold_i)

        for step in range(1, step_cap + 1):
            opt.zero_grad()
            loss = compute_multibatch_loss(scorer, dataset, parent_encs, tr_map, args.list_n, args.batch_m, rng)
            loss.backward()
            opt.step()

            if step % 5 == 0:
                conc, _ = eval_multibatch(scorer, dataset, parent_encs, va_map)
                val_curves[step].append(conc)

    mean_by_step = {t: float(np.mean(val_curves[t])) for t in eval_points}
    best_step = max(eval_points, key=lambda t: (mean_by_step[t], -t))
    best_conc = mean_by_step[best_step]
    print(f"[Gate 2] Selected T* = {best_step} (5-fold mean macro-concordance = {best_conc:.4f})")
    return best_step, best_conc


def train_full_ensemble(
    scorer: SaProtScorer,
    meta_init_state: List[torch.Tensor],
    dataset: MultiBatchParentDataset,
    parent_encs: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    target_steps: int,
    use_meta_sgd: bool,
    args: argparse.Namespace,
) -> List[List[torch.Tensor]]:
    """Train K LoRA ensemble members on 100% of all batches for T* steps."""
    full_map = {bg.batch_id: list(range(len(bg.mutants))) for bg in dataset.batches}
    states: List[List[torch.Tensor]] = []

    for ens_i in range(args.num_ensemble_seeds):
        rng = random.Random(args.seed + ens_i * 777)
        scorer.load_lora_state(meta_init_state)
        opt, _ = make_transfer_optimizer(scorer, use_meta_sgd, args)

        for _ in range(target_steps):
            opt.zero_grad()
            loss = compute_multibatch_loss(scorer, dataset, parent_encs, full_map, args.list_n, args.batch_m, rng)
            loss.backward()
            opt.step()

        conc, per_b = eval_multibatch(scorer, dataset, parent_encs, full_map)
        print(f"[Ensemble {ens_i + 1}/{args.num_ensemble_seeds}] Train fit macro-conc={conc:.4f} | {format_batch_metrics(per_b)}")
        states.append(scorer.clone_lora_state())

    return states


def parse_protected_positions(spec: str) -> set:
    """Parse 1-based protected residue indices like '1-based residue numbers'."""
    out = set()
    if not spec.strip():
        return out
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(tok))
    return out


def compute_ca_distance(ca_coords: List[Optional[List[float]]], pos1_0: int, pos2_0: int) -> Optional[float]:
    """Euclidean distance in Angstroms between CA atoms of two 0-based positions."""
    c1, c2 = ca_coords[pos1_0], ca_coords[pos2_0]
    if c1 is None or c2 is None:
        return None
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))


def min_ca_distance_to_set(
    ca_coords: List[Optional[List[float]]], pos0: int, other_pos0_list: Sequence[int]
) -> Optional[float]:
    """Minimum CA distance from pos0 to any residue in `other_pos0_list`."""
    dists = [compute_ca_distance(ca_coords, pos0, p) for p in other_pos0_list]
    valid = [d for d in dists if d is not None]
    return min(valid) if valid else None


def scan_single_on_parent(
    scorer: SaProtScorer,
    ensemble_states: List[List[torch.Tensor]],
    parent_pm: ParsedMutant,
    wt_meta: dict,
    tested_names: set,
    tested_single_positions: set,
    protected_positions: set,
    ucb_beta: float,
    max_per_pos: int,
) -> Tuple[List[dict], List[dict]]:
    """
    Scan all 19*L single-step additions on top of `parent_pm` across the LoRA ensemble.
    Returns (all_ranked_rows, diverse_top_rows).
    """
    wt_aa_seq = wt_meta["aa_seq"]
    wt_sa_seq = wt_meta["sa_seq"]
    ca_coords = wt_meta["ca_coords"]
    L = len(wt_aa_seq)

    p_sa, p_aa = apply_parent_to_seq(wt_sa_seq, wt_aa_seq, parent_pm)
    p_ids, p_mask, p_aa_idxs = scorer.encode_seq(p_sa, p_aa)
    parent_pos0s = [s[0] for s in parent_pm.sites]
    parent_pos_set = set(parent_pos0s)

    delta_stack = []
    scorer.model.eval()
    with torch.no_grad():
        for st in ensemble_states:
            scorer.load_lora_state(st)
            delta_stack.append(scorer.compute_delta_matrix(p_ids, p_mask, p_aa_idxs).cpu().numpy())
    delta_arr = np.stack(delta_stack, axis=0)  # [K, L, 20]
    mean_mat = delta_arr.mean(axis=0)
    std_mat = delta_arr.std(axis=0)

    rows = []
    for pos0 in range(L):
        pos1 = pos0 + 1
        if pos1 in protected_positions or pos0 in parent_pos_set:
            continue
        cur_parent_aa = p_aa[pos0]
        wt_aa = wt_aa_seq[pos0]
        d_parent = min_ca_distance_to_set(ca_coords, pos0, parent_pos0s)

        for a_idx, mut_aa in enumerate(AA20):
            if mut_aa == cur_parent_aa:
                continue
            step_mut = f"{wt_aa}{pos1}{mut_aa}"
            full_pm = canonicalize_mutant(
                f"{parent_pm.name}:{step_mut}" if not parent_pm.is_wt else step_mut, wt_aa_seq
            )
            if full_pm.name in tested_names:
                continue

            mu = float(mean_mat[pos0, a_idx])
            sd = float(std_mat[pos0, a_idx])
            rows.append({
                "added_mut": step_mut,
                "full_mutant": full_pm.name,
                "pos": pos1,
                "pos0": pos0,
                "aa_idx": a_idx,
                "pos_status": "tested_pos" if pos1 in tested_single_positions else "untested_pos",
                "plddt": wt_meta["plddt"][pos0],
                "min_ca_to_parent": d_parent,
                "mean_score": mu,
                "std_score": sd,
                "ucb_score": mu + ucb_beta * sd,
            })

    rows.sort(key=lambda r: -r["ucb_score"])
    diverse = []
    pos_cnt: Dict[int, int] = {}
    for r in rows:
        if pos_cnt.get(r["pos"], 0) >= max_per_pos:
            continue
        diverse.append(r)
        pos_cnt[r["pos"]] = pos_cnt.get(r["pos"], 0) + 1
    return rows, diverse


def write_parent_scan_csv(path: Path, rows: List[dict], include_parent_dist: bool) -> None:
    """Write ranked single-step scan results on a scaffold to CSV."""
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        hdr = ["rank", "added_mut", "full_mutant", "pos", "pos_status", "plddt"]
        if include_parent_dist:
            hdr.append("min_ca_dist_to_parent_A")
        hdr.extend(["mean_score", "std_score", "ucb_score"])
        w.writerow(hdr)
        for idx, r in enumerate(rows, start=1):
            row = [idx, r["added_mut"], r["full_mutant"], r["pos"], r["pos_status"], r["plddt"]]
            if include_parent_dist:
                d = r["min_ca_to_parent"]
                row.append(f"{d:.2f}" if d is not None else "NA")
            row.extend([f"{r['mean_score']:.5f}", f"{r['std_score']:.5f}", f"{r['ucb_score']:.5f}"])
            w.writerow(row)


def recommend_candidates(scorer, ensemble_states, wt_meta, dataset, out_dir, args):
    wt=wt_meta['aa_seq']; tested=set(dataset.all_tested_mutants); protected=parse_protected_positions(args.protected_positions)
    scaffolds=[x.strip() for x in args.scaffolds.split(',') if x.strip()]
    if not scaffolds: scaffolds=['WT']+sorted({b.parent_pm.name for b in dataset.batches if not b.parent_pm.is_wt})
    all_rows={}; shortlist=[]
    for scaffold in scaffolds:
        pm=canonicalize_mutant(scaffold,wt); rows,diverse=scan_single_on_parent(scorer,ensemble_states,pm,wt_meta,tested,set(),protected,args.ucb_beta,args.max_per_pos)
        tag=pm.name.replace(':','_'); all_rows[pm.name]=rows
        write_parent_scan_csv(out_dir/f'scan_on_{tag}.csv',rows,include_parent_dist=not pm.is_wt)
        for r in diverse[:args.top_k_per_track]: shortlist.append(dict(track=pm.name,mutant=r['full_mutant'],score_ucb=r['ucb_score'],mean=r['mean_score'],std=r['std_score'],notes=f"position={r['pos']}"))
    elite_tokens=[x.strip() for x in args.elite_singles.split(',') if x.strip()]
    if not elite_tokens: elite_tokens=sorted(dataset.positive_singles)
    wt_rows=all_rows.get('WT',[])
    for row in [r for r in wt_rows if r.get('pos_status')=='untested_pos'][:3]:
        if row['added_mut'] not in elite_tokens: elite_tokens.append(row['added_mut'])
    elite=[]
    for token in elite_tokens:
        pm=canonicalize_mutant(token,wt)
        if len(pm.sites)==1 and pm.name not in {x.name for x in elite}: elite.append(pm)
    combos=[]; seen=set(tested)
    for k in (2,3,4):
        for group in itertools.combinations(elite,k):
            if len({x.sites[0][0] for x in group})<k: continue
            pm=ParsedMutant(name=':'.join(sorted((x.name for x in group),key=lambda n:canonicalize_mutant(n,wt).sites[0][0])),sites=tuple(sorted((x.sites[0] for x in group),key=lambda x:x[0])))
            if pm.name in seen or any(p+1 in protected for p,_,_ in pm.sites): continue
            seen.add(pm.name); vals=[]
            for state in ensemble_states:
                scorer.load_lora_state(state); vals.append(scorer.score_conditional_multi(wt_meta['sa_seq'],wt,pm.sites))
            combos.append(dict(mutant=pm.name,order=k,cond_mean=float(np.mean(vals)),cond_std=float(np.std(vals)),cond_ucb=float(np.mean(vals)+args.ucb_beta*np.std(vals))))
    combos.sort(key=lambda r:-r['cond_ucb'])
    with (out_dir/'elite_cross_combos.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['mutant','order','cond_mean','cond_std','cond_ucb']);w.writeheader();w.writerows(combos)
    with (out_dir/'recommended_mutants.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['track','mutant','score_ucb','mean','std','notes']);w.writeheader();w.writerows(shortlist+[
            dict(track='elite_combo',mutant=r['mutant'],score_ucb=r['cond_ucb'],mean=r['cond_mean'],std=r['cond_std'],notes='conditional ensemble') for r in combos[:args.top_k_per_track]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-batch parent-conditioned SaProt 650M + FSFP.")
    parser.add_argument("--wt_json", default="prepared_wt.json", help="JSON output from step1_structure_to_saprot.py.")
    parser.add_argument("--csv", default="examples/toy_multibatch_assays.csv", help="Multi-batch wet-lab CSV.")
    parser.add_argument("--model_name", default="westlake-repl/SaProt_650M_PDB", help="HuggingFace ID or local path.")
    parser.add_argument("--aux_dms_dir", default=None, help="Directory containing ProteinGym/custom DMS CSVs for Task 1-2.")
    parser.add_argument("--gemme_csv", default=None, help="GEMME pseudo-label CSV for protein (Task 3).")
    parser.add_argument("--skip_meta", action="store_true", help="Skip FOMAML meta-training (fallback to LTR + LoRA).")
    parser.add_argument("--out_dir", default="outputs_fsfp", help="Output directory.")
    parser.add_argument("--min_aux_rows", type=int, default=40)
    parser.add_argument("--scaffolds", default="")

    # FSFP hyperparameters
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--list_n", type=int, default=4, help="ListMLE subset length n per batch.")
    parser.add_argument("--batch_m", type=int, default=8, help="Sampled chains m per batch per step.")
    parser.add_argument("--aux_list_n", type=int, default=16)
    parser.add_argument("--aux_batch_m", type=int, default=8)
    parser.add_argument("--inner_steps", type=int, default=5)
    parser.add_argument("--inner_lr", type=float, default=5e-3)
    parser.add_argument("--meta_lr", type=float, default=1e-4)
    parser.add_argument("--transfer_lr", type=float, default=1e-4)
    parser.add_argument(
        "--transfer_opt", default="auto", choices=["auto", "sgd", "adam"],
        help="Target transfer optimizer ('auto' picks SGD=inner_lr after FOMAML, Adam otherwise).",
    )
    parser.add_argument("--max_meta_steps", type=int, default=150)
    parser.add_argument("--meta_patience", type=int, default=20)
    parser.add_argument("--max_transfer_steps", type=int, default=500)
    parser.add_argument("--num_ensemble_seeds", type=int, default=5)

    # Multi-scaffold candidate selection options
    parser.add_argument(
        "--protected_positions", default=DEFAULT_PROTECTED_POSITIONS,
        help="1-based catalytic/substrate-pocket residues to protect (empty by default).",
    )
    parser.add_argument(
        "--elite_singles", default="",
        help="Comma-separated single substitutions to cross-combine for multi-mutant screening.",
    )
    parser.add_argument("--max_per_pos", type=int, default=2)
    parser.add_argument("--min_ca_dist", type=float, default=5.0)
    parser.add_argument("--ucb_beta", type=float, default=0.5)
    parser.add_argument("--top_k_per_track", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wt_meta = json.loads(Path(args.wt_json).read_text(encoding="utf-8"))
    aa_seq = wt_meta["aa_seq"]
    sa_seq = wt_meta["sa_seq"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    scorer = SaProtScorer(args.model_name, device=device, dtype=dtype, lora_r=args.lora_r, lora_alpha=args.lora_alpha)
    dataset = MultiBatchParentDataset(Path(args.csv), sa_seq, aa_seq, device=device, seed=args.seed)
    parent_encs = dataset.unique_parent_encodings(scorer)

    # Zero-shot diagnostic baseline across all 3 batches independently
    full_map = {bg.batch_id: list(range(len(bg.mutants))) for bg in dataset.batches}
    zs_macro, zs_per_b = eval_multibatch(scorer, dataset, parent_encs, full_map)
    print(f"[Zero-Shot Diagnostic] macro-concordance={zs_macro:.4f} | {format_batch_metrics(zs_per_b)}")

    # Stage a & b: Auxiliary tasks + FOMAML
    aux_tasks: List[TotalOrderAuxTask] = []
    if not args.skip_meta:
        aux_tasks = load_aux_tasks(
            scorer, sa_seq, aa_seq,
            Path(args.aux_dms_dir) if args.aux_dms_dir else None,
            Path(args.gemme_csv) if args.gemme_csv else None,
            args.min_aux_rows,
        )

    if aux_tasks and not args.skip_meta:
        meta_init_state = run_fomaml_meta_training(scorer, aux_tasks, dataset, parent_encs, args)
        use_meta_sgd = True
        mode_used = f"FSFP (FOMAML over {len(aux_tasks)} aux tasks)"
    else:
        print("[Notice] No auxiliary tasks active or --skip_meta set -> falling back cleanly to LTR + LoRA.")
        meta_init_state = scorer.clone_lora_state()
        use_meta_sgd = False
        mode_used = "LTR + LoRA (multi-batch parent-conditioned)"

    # Stage c: Gate 2 MCCV optimal step T* + full-data ensemble
    best_t_star, gate2_val_conc = find_optimal_transfer_steps(
        scorer, meta_init_state, dataset, parent_encs, use_meta_sgd, args
    )
    ensemble_states = train_full_ensemble(
        scorer, meta_init_state, dataset, parent_encs, best_t_star, use_meta_sgd, args
    )

    # Stage d: Round-4 multi-scaffold predictions
    recommend_candidates(scorer, ensemble_states, wt_meta, dataset, out_dir, args)

    summary = {
        "mode": mode_used,
        "model_name": args.model_name,
        "protein_length": len(aa_seq),
        "protected_positions": args.protected_positions,
        "batches": {bg.batch_id: {"parent": bg.parent_pm.name, "n": len(bg.mutants)} for bg in dataset.batches},
        "zero_shot_macro_concordance": zs_macro,
        "zero_shot_per_batch": {k: {"concordance": v[0], "spearman": v[1]} for k, v in zs_per_b.items()},
        "optimal_transfer_steps_T_star": best_t_star,
        "gate2_mccv5_macro_concordance": gate2_val_conc,
        "ensemble_size": args.num_ensemble_seeds,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[Summary]", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()


