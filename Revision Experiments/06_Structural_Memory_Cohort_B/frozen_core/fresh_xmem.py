#!/usr/bin/env python3
"""XMEM-R1-03: independent, paired complexity and held-out X-bit memory experiment.

NEW experimental protocol, not a re-creation of the historical Figures 6/7.
Dynamics copy the original ReCA C++ update formula with periodic square Moore sums.
Injection deliberately CORRECTS the source's `if (mode = 0)` defect via exact write.
Complexity is measured on independent, AUTONOMOUS seeded final states (one ensemble
for each full configuration); memory is measured on newly generated, held-out
X-bit sequences at precisely the same parameter settings. All choices are fixed
in `PROTOCOL.json` before results are generated.

Deps: numpy, scipy, pandas, scikit-learn, matplotlib. Python >=3.10.
"""
from __future__ import annotations

import argparse
import gzip
from itertools import permutations
import hashlib
import json
import lzma
import platform
import sys
import time
import warnings
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from scipy.special import expit
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

VERSION = "XMEM-R1-03/1.0.0"
SIGNS = {0: (0, 1, 0, 0), 1: (1, 0, 0, 0)}
DISTRACTOR = (0, 0, 1, 0)
CUE = (0, 0, 0, 1)
CODE_LENGTH = 4
NO_RECALL = "001"
REC_0 = "010"
REC_1 = "100"
COMPRESSORS = ("gzip", "lzma", "zlib")

# Chosen before viewing new memory outcomes: fixed 8 spatial configurations,
# intentionally sampling more/less inhibition and multiple radius pairs.
GEOMETRIES = (
    ("G01", 1, 2, 0.9, 0.2),
    ("G02", 1, 3, 0.8, 0.2),
    ("G03", 1, 4, 0.9, 0.1),
    ("G04", 2, 3, 0.8, 0.3),
    ("G05", 2, 4, 0.7, 0.3),
    ("G06", 2, 5, 0.9, 0.2),
    ("G07", 3, 4, 0.9, 0.4),
    ("G08", 3, 5, 0.7, 0.3),
)
TUNINGS = {
    "sigmoid": (0.5, 1.5, 3.0, 5.5, 10.0, 15.0),
    "step": (0.35, 0.65, 0.8, 1.0, 1.25, 1.6),
}


@dataclass(frozen=True)
class Protocol:
    side: int = 24
    input_bit_count: int = 5
    distractor_count: int = 19  # 5+19+1cue+5response = 30, as archived file.
    reservoir_updates_per_token: int = 2
    injection_fraction: float = 0.4
    pooled_block: int = 3  # 24x24 -> 8x8 = 64 fixed readout features
    alpha_ridge: float = 10.0
    memory_seeds: tuple[int, ...] = (1101, 1103, 1109, 1117, 1123)
    autonomous_replicates: int = 24
    autonomous_seed: int = 40211
    input_mask_seed: int = 7611
    input_projection: str = "fixed_per_seed_across_tokens_and_episodes"
    fold_seed: int = 90311
    cv_folds: int = 4
    dnos_legacy_p: int = 7  # as in provided P2 compression notebook GetStateSpace(...,7)
    dnos_alt_bins: int = 100  # separately labelled Fig 4/5 style sensitivity
    dpc_bins: int = 100
    permutation_seed: int = 70971
    permutations: int = 2000
    constant_state_norm: str = "zero_if_out_of_range_constant"
    snapshot: str = "independent_autonomous_final_state"
    dpc_bytes: str = "observed_uint8_RGB_triplicated (NOT historical PNG renderer)"
    primary_outcome: str = "fourfold_heldout_bit_accuracy"
    secondary_outcome: str = "immediate_bit_decoding_positive_control"
    primary_metrics: tuple[str, ...] = ("DNOS_p7", "DPC_three_codec")


@dataclass(frozen=True)
class Config:
    config_id: str
    family: str
    tuning: float
    geo_id: str
    Ra: int
    Ri: int
    Wa: float
    Wi: float


def configs() -> list[Config]:
    return [
        Config(f"{fam[:3]}_{geo_id}_t{t:g}", fam, float(t), geo_id, ra, ri, wa, wi)
        for fam, gains in TUNINGS.items()
        for t in gains
        for geo_id, ra, ri, wa, wi in GEOMETRIES
    ]


def protocol_dict(p: Protocol) -> dict:
    d = asdict(p)
    d.update({"version": VERSION, "geometries": GEOMETRIES, "tuning_grids": TUNINGS,
              "source_equations": ["C++ ReCALogTuringPStatesCore.cpp::cellular_automata",
                                   "C++ ReCASigmoidTuringPStatesCore.cpp::cellular_automata"],
              "injection_modification": "selected sites are exactly overwritten by their 4-bit token; a seeded input projection is held fixed across tokens and episodes (NOT historical random_shuffle per call)",
              "historical_reproduction": False,
              "dataset": "all 32 five-bit sequences, 19 distractors, one cue, five response tokens",
              "evaluation": "four disjoint held-out sequence groups, same folds across configs",
              "interpretation": "new matched computational experiment, not Figure 6/7 rerun"})
    return d


def all_sequences() -> np.ndarray:
    # Lexicographic order matches the set (not necessarily order) in historical input.
    return np.array([[int(c) for c in format(n, "05b")] for n in range(32)], dtype=np.int8)


def schedule() -> tuple[np.ndarray, np.ndarray]:
    """Returns token bits [30,32,4], labels [32,5]."""
    bits = all_sequences()
    tokens = np.zeros((30, 32, 4), dtype=np.int8)
    for t in range(5):
        tokens[t] = np.array([SIGNS[int(b)] for b in bits[:, t]], dtype=np.int8)
    tokens[5:24] = np.asarray(DISTRACTOR, dtype=np.int8)
    tokens[24] = np.asarray(CUE, dtype=np.int8)
    tokens[25:30] = np.asarray(DISTRACTOR, dtype=np.int8)
    return tokens, bits


def raw_task_file(out: Path) -> None:
    tokens, bits = schedule()
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for e in range(32):
            for t in range(30):
                token = "".join(map(str, tokens[t, e].tolist()))
                label = NO_RECALL if t < 25 else (REC_1 if bits[e, t-25] else REC_0)
                f.write(f"{token} {label}\n")
            f.write("\n")


def standard_folds(p: Protocol) -> np.ndarray:
    # Complementary pairs (b, 31-b) ensure that EACH held-out fold has
    # four zeros and four ones at every bit position. Train folds remain balanced.
    assert p.cv_folds == 4, "Predeclared paired-fold protocol requires four folds"
    paired = np.array([[i,31-i] for i in range(16)],dtype=int)
    order = np.random.default_rng(p.fold_seed).permutation(16)
    fold_for_episode = np.empty(32, dtype=np.int8)
    for k, pair_ids in enumerate(np.array_split(order,p.cv_folds)):
        fold_for_episode[paired[pair_ids].ravel()] = k
    return fold_for_episode


def masks_for_seed(p: Protocol, seed: int) -> np.ndarray:
    n = p.side*p.side
    if p.reservoir_updates_per_token < 1 or p.side % p.pooled_block:
        raise ValueError("Invalid pool/step parameters")
    m = CODE_LENGTH * (int(p.injection_fraction*n/ CODE_LENGTH) + 1)
    if m > n:
        raise ValueError("Historical mask formula exceeds lattice; choose smaller injection fraction")
    # A fixed random input projection is ESSENTIAL for a learnable X-bit task:
    # '0100' and '1000' each contain one 1, so if the permutation is freshly
    # re-randomised at every write (historical C++), their spatial distributions
    # are exchangeable and there is no stable input-to-site mapping.
    # This is an explicit fresh-protocol redesign, NOT a claim of source parity.
    rng = np.random.default_rng(p.input_mask_seed + int(seed))
    fixed_sites = rng.permutation(n)[:m].astype(np.int32)
    return np.broadcast_to(fixed_sites,(30,32,m)).copy()


def inject_overwrite(states: np.ndarray, token_batch: np.ndarray, sites: np.ndarray) -> None:
    """Exact code-bit writes, uses the SAME masks across all configurations.
    In-place array shape [episodes,L,L]; sites [episodes,M].
    """
    assert states.ndim == 3 and sites.shape[0] == states.shape[0]
    rows = np.arange(states.shape[0])[:, None]
    flat = states.reshape(states.shape[0], -1)
    values = token_batch[:, np.arange(sites.shape[1]) % CODE_LENGTH]
    flat[rows, sites] = values


def update(states: np.ndarray, cfg: Config) -> np.ndarray:
    """Nested periodic square Moore SUMS (including centre), C++ formula.

    scipy uniform_filter computes local averages, so multiply by window areas.
    This uses float64 spatial sums rather than the original C++ float32 sum
    accumulators; border-case threshold decisions can differ near B=0.
    """
    if states.ndim != 3:
        raise ValueError("Expected batched [episode,y,x] array")
    ra, ri = cfg.Ra, cfg.Ri
    sa = uniform_filter(states, size=(1,2*ra+1,2*ra+1), mode="wrap")*(2*ra+1)**2
    si = uniform_filter(states, size=(1,2*ri+1,2*ri+1), mode="wrap")*(2*ri+1)**2
    B = cfg.Wa*sa - cfg.Wi*si
    if cfg.family == "sigmoid":
        return expit(cfg.tuning*B)
    if cfg.family == "step":
        return (1-cfg.tuning)*states + cfg.tuning*(B > 0.0)
    raise ValueError(f"Unknown family {cfg.family}")


def episode_features(cfg: Config, p: Protocol, sites: np.ndarray,
                     tokens: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """Return (delayed X-bit recall, immediate-bit decoding probe).
    Each array [32 episodes,5 outputs,64 pooled features]. Readouts are
    trained independently; no past-bit target is used to build any feature.
    """
    n = tokens.shape[1]
    x = np.zeros((n,p.side,p.side), dtype=np.float64)
    pooled_side=p.side//p.pooled_block
    delayed=np.empty((n,5,pooled_side*pooled_side),dtype=np.float32)
    immediate=np.empty_like(delayed)
    for t in range(tokens.shape[0]):
        inject_overwrite(x,tokens[t],sites[t])
        for _ in range(p.reservoir_updates_per_token):
            x=update(x,cfg)
        if t<5 or t>=25:
            b=p.pooled_block
            feat=x.reshape(n,pooled_side,b,pooled_side,b).mean(axis=(2,4)).reshape(n,-1)
            if t<5:immediate[:,t,:]=feat
            else:delayed[:,t-25,:]=feat
    if not np.all(np.isfinite(delayed)) or not np.all(np.isfinite(immediate)):
        raise ValueError(f"Nonfinite features for {cfg}")
    return delayed,immediate


def memory_features(cfg: Config,p: Protocol,sites: np.ndarray,tokens: np.ndarray) -> np.ndarray:
    """Convenience wrapper for delayed X-bit readout only."""
    return episode_features(cfg,p,sites,tokens)[0]


def autonomous_initial_states(p: Protocol) -> np.ndarray:
    rng=np.random.default_rng(p.autonomous_seed)
    x=rng.uniform(0.0,1.0,size=(p.autonomous_replicates,p.side,p.side))
    return np.where(rng.uniform(size=x.shape)<0.5,x,0.)


def autonomous_final(cfg: Config,p: Protocol,initial:np.ndarray) -> np.ndarray:
    # Same state initialization across configs; 60 sigmoid, 30 step, per paper.
    t=60 if cfg.family=="sigmoid" else 30
    x=initial.copy()
    for _ in range(t):
        x=update(x,cfg)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"Nonfinite autonomous states {cfg}")
    return x.astype(np.float32)


def analysis_state(x: np.ndarray) -> tuple[np.ndarray,bool,bool]:
    x=np.asarray(x,dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Nonfinite state")
    outside=bool(np.min(x)<0 or np.max(x)>1)
    constant=bool(np.max(x)==np.min(x))
    if outside:
        if constant:
            return np.zeros_like(x),outside,constant
        return (x-np.min(x))/(np.max(x)-np.min(x)),outside,constant
    return x,outside,constant


def observed_dnos(x:np.ndarray,p:Protocol) -> tuple[int,int,float,bool,bool]:
    y,outside,constant=analysis_state(x)
    # EXACT numerical expression of the original notebook's 'precision 7':
    # np.unique(np.around(10**7 * y, 7)).  Does NOT mean 10**7 bins.
    unique_p7=int(np.unique(np.around(10**p.dnos_legacy_p*y,p.dnos_legacy_p)).size)
    bins=np.clip(np.floor(np.clip(y,0,1)*p.dnos_alt_bins).astype(int),0,p.dnos_alt_bins-1)
    unique_100=int(np.unique(bins).size)
    return unique_p7,unique_100,float(np.std(y)),outside,constant


def compression_ratios(x:np.ndarray) -> dict[str,float]:
    """Follows the THREE original compressor choices on RGB pixels but uses
    fixed 8-bit grayscale-to-RGB mapping instead of historical PNG colormap.
    Explicit and repeatable; don't compare its absolute values to old figures.
    """
    y,_,_=analysis_state(x)
    pix=np.rint(np.clip(y,0,1)*255).astype(np.uint8)
    raw=np.repeat(pix[:,:,None],3,axis=2).tobytes(order="C")
    n=len(raw)
    return {"gzip":len(gzip.compress(raw,mtime=0))/n,
            "lzma":len(lzma.compress(raw,preset=3))/n,
            "zlib":len(zlib.compress(raw,level=6))/n}


def heldout_memory(features:np.ndarray, bits:np.ndarray, folds:np.ndarray,
                   p:Protocol) -> dict:
    """Evaluate EVERY sequence exactly once on holdout per seed (4 folds).
    Learner alpha is fixed, scaler is fit ONLY on the training fold.
    """
    if features.shape!=(32,5,(p.side//p.pooled_block)**2):
        raise ValueError(f"Unexpected features shape: {features.shape}")
    if bits.shape!=(32,5):
        raise ValueError("Expected 32x5 labels")
    fold_scores=[]
    allpred=np.empty((32,5),dtype=np.int8)
    for fold in range(p.cv_folds):
        test=(folds==fold); train=~test
        assert not np.any(train & test) and sum(test)==8
        # Samples: one fixed readout across all 5 response steps per episode
        train_x=features[train].reshape(-1,features.shape[-1])
        test_x=features[test].reshape(-1,features.shape[-1])
        train_y=bits[train].reshape(-1)
        test_y=bits[test].reshape(-1)
        scaler=StandardScaler()
        X=scaler.fit_transform(train_x)
        Xt=scaler.transform(test_x)
        ridge=Ridge(alpha=p.alpha_ridge,fit_intercept=True)
        ridge.fit(X,train_y)
        pred=(ridge.predict(Xt)>=0.5).astype(np.int8)
        allpred[test]=pred.reshape(sum(test),5)
        fold_scores.append(float(np.mean(pred==test_y)))
    return {"accuracy":float(np.mean(allpred==bits)),
            "fold_accuracies":fold_scores,
            "bit_correct":int(np.sum(allpred==bits)),
            "bit_total":int(bits.size)}


def _occ_bins(vals:np.ndarray, vmin:float,vmax:float,nb:int) -> int:
    vals=np.asarray(vals,dtype=float)
    if vmax-vmin<=1e-15: return 1
    v=np.clip((vals-vmin)/(vmax-vmin),0.,1.)
    cell=np.minimum((nb*v).astype(int),nb-1)
    return int(np.unique(cell).size)


def add_dpc(compression:pd.DataFrame,summary:pd.DataFrame,p:Protocol) -> pd.DataFrame:
    # per-family and per-compressor GLOBAL pool is fixed over *all* configurations.
    rows=[]
    for fam,g in compression.groupby("family",sort=False):
        bounds={c:(float(g[c].min()),float(g[c].max())) for c in COMPRESSORS}
        for cfg,z in g.groupby("config_id",sort=False):
            rr={"config_id":cfg}
            for codec in COMPRESSORS:
                rr[f"DPC_{codec}"]=_occ_bins(z[codec].values,*bounds[codec],p.dpc_bins)
                rr[f"DPC_{codec}_range_min"]=bounds[codec][0]
                rr[f"DPC_{codec}_range_max"]=bounds[codec][1]
            rr["DPC_three_codec"]=float(np.mean([rr[f"DPC_{c}"] for c in COMPRESSORS]))
            rows.append(rr)
    dpc=pd.DataFrame(rows)
    out=summary.merge(dpc,on="config_id",how="left",validate="one_to_one")
    assert out["DPC_three_codec"].notna().all()
    return out


def _sp(a:np.ndarray,b:np.ndarray) -> float:
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    if np.std(a)<1e-12 or np.std(b)<1e-12: return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(spearmanr(a,b).statistic)


def _demean(x:np.ndarray,group:np.ndarray) -> np.ndarray:
    out=np.empty_like(x,dtype=float)
    for g in np.unique(group):
        mask=group==g
        out[mask]=x[mask]-np.mean(x[mask])
    return out


def _conditional_test(x:np.ndarray,y:np.ndarray,group:np.ndarray,
                      perms:int,rng:np.random.Generator) -> tuple[float,float]:
    # Exact Spearman equivalence: rank-data Pearson correlation. Under a
    # within-block permutation, the block mean does not change, and the
    # ranks of demeaned x can simply be permuted. This avoids repeated
    # scipy.stats.spearmanr calls in the Monte-Carlo loop.
    xr=_demean(x,group); yr=_demean(y,group)
    obs=_sp(xr,yr)
    if not np.isfinite(obs): return obs,float("nan")
    rx=rankdata(xr).astype(float); ry=rankdata(yr).astype(float)
    rx-=rx.mean(); ry-=ry.mean()
    rx/=np.linalg.norm(rx); ry/=np.linalg.norm(ry)
    check=float(np.dot(rx,ry))
    assert abs(obs-check)<1e-10,(obs,check)
    indices=[np.where(group==g)[0] for g in np.unique(group)]
    perm=np.empty_like(rx)
    extremal=0
    for _ in range(perms):
        for idx in indices:
            perm[idx]=rx[rng.permutation(idx)]
        rp=float(np.dot(perm,ry))
        if abs(rp)>=abs(obs)-1e-12: extremal+=1
    return obs,float((extremal+1)/(perms+1))


def _exact_cluster_permutation(g:pd.DataFrame,metric:str,outcome:str,
                               mode:str) -> tuple[float,float,int]:
    """Exact two-way-grid permutation test preserving replicated design factors.

    mode='geometry': de-mean within tuning; permute the EIGHT geometry profiles
      consistently across ALL SIX tuning levels. 8! = 40320 assignments.
    mode='tuning': de-mean within geometry; permute the SIX tuning profiles
      consistently across ALL EIGHT geometries. 6! = 720 assignments.

    This is more conservative than permuting geometry assignments separately in
    each tuning row, which wrongly treats repeated geometries as independent.
    Test is exploratory: conditional exchangeability remains an assumption.
    """
    tun=sorted(g.tuning.unique())
    geo=sorted(g.geo_id.unique())
    assert len(g)==len(tun)*len(geo),"Expected complete factorial design"
    xx=g.pivot(index="tuning",columns="geo_id",values=metric).loc[tun,geo].to_numpy(float)
    yy=g.pivot(index="tuning",columns="geo_id",values=outcome).loc[tun,geo].to_numpy(float)
    assert np.all(np.isfinite(xx)) and np.all(np.isfinite(yy))
    if mode=="geometry":
        rx=xx-xx.mean(axis=1,keepdims=True)
        ry=yy-yy.mean(axis=1,keepdims=True)
        n=len(geo)
    elif mode=="tuning":
        rx=xx-xx.mean(axis=0,keepdims=True)
        ry=yy-yy.mean(axis=0,keepdims=True)
        n=len(tun)
    else:raise ValueError(mode)
    obs=_sp(rx.ravel(),ry.ravel())
    if not np.isfinite(obs):return obs,float("nan"),0
    ranks_x=rankdata(rx.ravel()).reshape(rx.shape).astype(float)
    ranks_y=rankdata(ry.ravel()).reshape(ry.shape).astype(float)
    ranks_x-=ranks_x.mean();ranks_y-=ranks_y.mean()
    ranks_x/=np.linalg.norm(ranks_x)
    ranks_y/=np.linalg.norm(ranks_y)
    assert abs(float(np.sum(ranks_x*ranks_y))-obs)<1e-10
    extreme=0; total=0
    for perm in permutations(range(n)):
        if mode=="geometry":r=float(np.sum(ranks_x[:,perm]*ranks_y))
        else:r=float(np.sum(ranks_x[list(perm),:]*ranks_y))
        total+=1
        if abs(r)>=abs(obs)-1e-12:extreme+=1
    return obs,extreme/total,total


def _holm_primary(c:pd.DataFrame,pval:str,outcol:str,p:Protocol) -> None:
    c[outcol]=np.nan
    for fam in ("sigmoid","step"):
        rowidx=c.index[(c.family==fam)&(c.outcome=="memory_accuracy")&c.metric.isin(p.primary_metrics)].tolist()
        if len(rowidx)!=2:continue
        vals=c.loc[rowidx,pval].to_numpy(float)
        if not np.all(np.isfinite(vals)):continue
        order=np.argsort(vals)
        adj=np.zeros(2)
        adj[order[0]]=min(1.,2*vals[order[0]])
        adj[order[1]]=min(1.,max(adj[order[0]],vals[order[1]]))
        c.loc[rowidx,outcol]=adj


def _bootstrap_geometry_ci(g:pd.DataFrame,metric:str,outcome:str,
                           nboot:int=2000,seed:int=81237) -> tuple[float,float]:
    """Cluster-bootstrap uncertainty across the eight spatial geometries.
    Each resampled geometry brings its full SIX-tuning response profile.
    Bootstrap is descriptive and valid only under geometry-exchangeability.
    """
    tun=sorted(g.tuning.unique())
    geo=sorted(g.geo_id.unique())
    X=g.pivot(index="tuning",columns="geo_id",values=metric).loc[tun,geo].to_numpy(float)
    Y=g.pivot(index="tuning",columns="geo_id",values=outcome).loc[tun,geo].to_numpy(float)
    rng=np.random.default_rng(seed)
    vals=[]
    for _ in range(nboot):
        idx=rng.integers(0,len(geo),size=len(geo))
        xx=X[:,idx];yy=Y[:,idx]
        xx=xx-xx.mean(axis=1,keepdims=True)
        yy=yy-yy.mean(axis=1,keepdims=True)
        val=_sp(xx.ravel(),yy.ravel())
        if np.isfinite(val):vals.append(val)
    if len(vals)<nboot//2:return float('nan'),float('nan')
    return float(np.quantile(vals,.025)),float(np.quantile(vals,.975))


def correlations(summary:pd.DataFrame,p:Protocol) -> pd.DataFrame:
    result=[]
    for fam,g in summary.groupby("family",sort=False):
        assert g.shape[0]>=4
        tun=g["tuning"].to_numpy(float)
        geo=g["geo_id"].to_numpy(str)
        for outcome in ("memory_accuracy","probe_accuracy"):
            y=g[outcome].to_numpy(float)
            for metric in ("DNOS_p7","DNOS_bin100","DPC_three_codec","DPC_gzip","DPC_lzma","DPC_zlib"):
                x=g[metric].to_numpy(float)
                rng=np.random.default_rng(p.permutation_seed+1000*(fam=="step")+len(metric)*43+100000*(outcome=="probe_accuracy"))
                within_tun,p_tun=_conditional_test(x,y,tun,p.permutations,rng)
                within_geo,p_geo=_conditional_test(x,y,geo,p.permutations,rng)
                # Exact factorial-preserving p-values are the preferred tests.
                chk_tun, p_geoperm, n_geoperm=_exact_cluster_permutation(g,metric,outcome,"geometry")
                chk_geo, p_tuneperm, n_tuneperm=_exact_cluster_permutation(g,metric,outcome,"tuning")
                assert (np.isnan(chk_tun) and np.isnan(within_tun)) or abs(chk_tun-within_tun)<1e-10
                assert (np.isnan(chk_geo) and np.isnan(within_geo)) or abs(chk_geo-within_geo)<1e-10
                ci_low,ci_high=(float('nan'),float('nan'))
                if outcome=="memory_accuracy" and metric in p.primary_metrics:
                    ci_low,ci_high=_bootstrap_geometry_ci(g,metric,outcome,nboot=2000,
                         seed=p.permutation_seed+1000*(fam=="step")+len(metric))
                result.append({"family":fam,"outcome":outcome,"metric":metric,"n_configs":len(g),
                               "within_tuning_cluster_boot_ci95_low":ci_low,
                               "within_tuning_cluster_boot_ci95_high":ci_high,
                               "spearman_marginal":_sp(x,y),
                               "spearman_within_tuning":within_tun,
                               "p_naive_within_tuning":p_tun,
                               "p_exact_geometry_cluster_within_tuning":p_geoperm,
                               "n_exact_geometry_permutations":n_geoperm,
                               "spearman_within_geometry":within_geo,
                               "p_naive_within_geometry":p_geo,
                               "p_exact_tuning_cluster_within_geometry":p_tuneperm,
                               "n_exact_tuning_permutations":n_tuneperm,
                               "design_level":"configuration",
                               "p_interpretation":"exploratory exact restricted permutation preserving repeated factor profiles; no causal claim"})
    c=pd.DataFrame(result)
    _holm_primary(c,"p_exact_geometry_cluster_within_tuning",
                  "primary_holm_p_geometry_cluster",p)
    c["primary_holm_p_four_tests"]=np.nan
    four=c.index[(c.outcome=="memory_accuracy")&c.metric.isin(p.primary_metrics)].tolist()
    if len(four)==4:
        ps=c.loc[four,"p_exact_geometry_cluster_within_tuning"].to_numpy(float)
        if np.all(np.isfinite(ps)):
            order=np.argsort(ps)
            outadj=np.zeros(4)
            prev=0.
            for pos,k in enumerate(order):
                prev=max(prev,(4-pos)*ps[k])
                outadj[k]=min(1.,prev)
            c.loc[four,"primary_holm_p_four_tests"]=outadj
    return c


def fig_outputs(summary:pd.DataFrame, corr:pd.DataFrame,out:Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric,title in (("DNOS_p7","DNOS (precision p=7)"),
                         ("DNOS_bin100","DNOS (100 occupied bins)"),
                         ("DPC_three_codec","DPC (three-compressor occupied bins)")):
        fig,axs=plt.subplots(1,2,figsize=(11.8,4.5),constrained_layout=True)
        for ax,fam in zip(axs,("sigmoid","step")):
            g=summary[summary.family==fam]
            scatter=ax.scatter(g[metric],g["memory_accuracy"],c=g["tuning"],cmap="viridis",
                               s=40,edgecolors="black",linewidths=0.3)
            ax.axhline(0.5,ls="--",lw=1,color="gray",alpha=.8)
            ax.set_xlabel(title)
            ax.set_ylabel("Out-of-fold X-bit accuracy")
            ax.set_title(f"{fam} | {len(g)} parameter configurations")
            fig.colorbar(scatter,ax=ax,label=("gain Θ" if fam=="sigmoid" else "rate λ"),shrink=.75)
        fig.suptitle("Fresh matched configurations; correlation is exploratory",fontsize=12)
        stem="scatter_"+metric.lower()
        fig.savefig(out/f"{stem}.png",dpi=180)
        fig.savefig(out/f"{stem}.pdf")
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11.8,8.5),constrained_layout=True)
    for i,fam in enumerate(("sigmoid","step")):
        g=summary[summary.family==fam]
        by=g.groupby("tuning").agg(memory=("memory_accuracy","mean"),
                                    dnos=("DNOS_p7","mean"),dpc=("DPC_three_codec","mean"))
        for j,(field,label) in enumerate((("memory","Held-out accuracy"),("dpc","DPC (three codecs)"))):
            a=axes[i,j]
            a.plot(by.index,by[field],marker="o",lw=1.5)
            if field=="memory":a.axhline(.5,ls="--",color="gray",lw=1)
            a.set_xlabel("Gain Θ" if fam=="sigmoid" else "Relaxation λ")
            a.set_ylabel(label)
            a.set_title(fam+" / "+field)
    fig.suptitle("Trends marginalised over eight prespecified geometries; not paired correlations",fontsize=12)
    fig.savefig(out/"tuning_marginals.png",dpi=180)
    fig.savefig(out/"tuning_marginals.pdf")
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.5),constrained_layout=True)
    for ax,fam in zip(axes,("sigmoid","step")):
        g=summary[summary.family==fam]
        s=ax.scatter(g["probe_accuracy"],g["memory_accuracy"],c=g["tuning"],
                     cmap="viridis",edgecolors="black",linewidths=.3)
        ax.axhline(.5,color="gray",ls="--",lw=1)
        ax.axvline(.5,color="gray",ls="--",lw=1)
        ax.set_xlabel("Immediate-bit decoding accuracy (positive control)")
        ax.set_ylabel("Delayed X-bit recall accuracy")
        ax.set_title(fam)
        fig.colorbar(s,ax=ax,label="gain Θ" if fam=="sigmoid" else "relaxation λ",shrink=.75)
    fig.suptitle("Input decodability versus retention across 19 distractors",fontsize=12)
    fig.savefig(out/"immediate_vs_delayed.png",dpi=180)
    fig.savefig(out/"immediate_vs_delayed.pdf")
    plt.close(fig)


def file_sha256(p:Path) -> str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def build_report(summary:pd.DataFrame,corr:pd.DataFrame,p:Protocol,out:Path,elapsed:float) -> None:
    total_correct=int(summary["correct_bits_total"].sum())
    total_bits=int(summary["bit_total"].sum())
    lines=["# XMEM-R1-03 — New paired complexity–memory experiment",
           "", "**Status: FRESH EXPERIMENT, not a recreation of original Figures 6–7.**",
           "", "## What was run",
           f"- {len(summary)} complete `(family, tuning, Ra, Ri, Wa, Wi)` configurations: "
           f"{summary.family.value_counts().to_dict()}",
           f"- {p.autonomous_replicates} independent seeded, autonomous final-state patterns per configuration "
           f"(sigmoid 60 steps; logistic–step 30), as the structural calibration ensemble.",
           f"- {len(p.memory_seeds)} independent **write-mask** seeds, all 32 authentic 5-bit input sequences "
           f"and {p.cv_folds} disjoint sequence folds per configuration.",
           f"- Lattice {p.side}×{p.side}, {p.reservoir_updates_per_token} CA updates per token, "
           f"{p.injection_fraction:g} injection fraction, fixed seeded spatial projection "
           "and exact binary input overwriting; "
           f"spatial mean pool to {(p.side//p.pooled_block)**2} dimensions; fixed ridge α={p.alpha_ridge:g}.",
           "- The original 4-bit tokens and timeline (5 signal, 19 distractor, cue, 5 recall) are preserved. "
           "Episodes reset between sequences; historical stream processing did not reset.",
           "- `DNOS_p7` uses the original calculation notebook's round(10^7 * normalised_state, 7); "
           "`DNOS_bin100` is a *different* 100-bin discretisation sensitivity.",
           f"- `DPC_three_codec`: mean occupied-bin counts for gzip, lzma and zlib "
           f"(each globally normalised over all config×replicate compression ratios **within its own family**; "
           f"{p.dpc_bins} bins). The quantised 8-bit RGB byte representation is explicitly standardised; "
           "it is **not** the exact historical image-rendering path.",
           f"- Total across all configurations: {total_correct:,}/{total_bits:,} held-out bit predictions correct "
           "(this pooled total has correlated inputs and is not an independent-trial confidence interval).",
           f"- Runtime (including analysis): {elapsed:.1f} seconds.",
           "", "## Primary matched, configuration-level associations",
           "",
           "The following Spearman associations are exploratory. The conditional tests de-mean "
           "both variables within tuning values (or, separately, within geometries). "
           "The four prespecified primary metric × family tests are Holm-adjusted jointly. "
           "The preferred exact test permutes whole geometry profiles consistently across "
           "all six tuning values (8! assignments), respecting shared geometry identities. "
           "The complementary exact test permutes whole tuning profiles consistently "
           "across all eight geometries (6! assignments). This is not an intervention "
           "or proof of DNOS/DPC causally determining recall.",
           "",
           "| Family | Metric | Marginal rho | Within-tuning rho | 95% cluster bootstrap CI | Exact geom.-cluster p | Holm 4-test p | Within-geometry rho | Exact tuning-cluster p |",
           "|:--|:--|--:|--:|:--|--:|--:|--:|--:|",]
    for fam in ("sigmoid","step"):
        for metric in p.primary_metrics:
            row=corr[(corr.family==fam)&(corr.outcome=="memory_accuracy")&(corr.metric==metric)].iloc[0]
            def fmt(v):return "NA" if not np.isfinite(v) else f"{v:.3f}"
            lines.append(f"| {fam} | {metric} | {fmt(row.spearman_marginal)} | "
                         f"{fmt(row.spearman_within_tuning)} | "
                         f"[{fmt(row.within_tuning_cluster_boot_ci95_low)}, {fmt(row.within_tuning_cluster_boot_ci95_high)}] | "
                         f"{fmt(row.p_exact_geometry_cluster_within_tuning)} | "
                         f"{fmt(row.primary_holm_p_four_tests)} | "
                         f"{fmt(row.spearman_within_geometry)} | "
                         f"{fmt(row.p_exact_tuning_cluster_within_geometry)} |")
    lines.extend(["", "## Immediate-bit decoding (positive control)",
                  "", "The same independently held-out readout protocol is applied immediately "
                  "after each of the five signal-bit injections. This is NOT a memory test and is "
                  "not used to select configurations. It checks whether the encoding/readout "
                  "pipeline can decode recently written bits before 19 distractors intervene.",
                  "", "| Family | Mean immediate accuracy | Mean delayed accuracy |",
                  "|:--|--:|--:|"])
    for fam,g in summary.groupby("family",sort=False):
        lines.append(f"| {fam} | {g.probe_accuracy.mean():.3f} | {g.memory_accuracy.mean():.3f} |")
    lines.extend(["", "## Descriptive memory ranges by family",
                  "", "| Family | Lowest configuration accuracy | Median configuration accuracy | Highest configuration accuracy |",
                  "|:--|--:|--:|--:|"])
    for fam,g in summary.groupby("family",sort=False):
        lines.append(f"| {fam} | {g.memory_accuracy.min():.3f} | {g.memory_accuracy.median():.3f} | "
                     f"{g.memory_accuracy.max():.3f} |")
    lines += ["", "## Interpretive safeguards",
              "", "1. These are **fresh corrected-injection results**. They do not validate, overwrite, "
              "or explain away the historical X-bit injection defect or the published curves.",
              "2. DNOS and DPC come from independent *autonomous* terminal states; memory is evaluated "
              "with input-driven trajectories. Full nominal parameter configurations are identical, but "
              "the trajectories and observation protocols necessarily differ. This is a deliberate test "
              "of cross-protocol predictive usefulness, not a claim they measure the same trajectory.",
              "3. DPC is a **configuration-level ensemble metric**. Replicating it down rows and "
              "correlating it against per-episode memory would produce pseudoreplication; this study "
              "aggregates memory to the configuration level before correlating.",
              "4. The same 32 binary sequences recur across seeds, while injection masks change; "
              "seed-to-seed differences measure mask sensitivity, not independent draws from all "
              "possible tasks. Four-fold held-out evaluation separates sequences in every readout fit.",
              "5. This parameter grid is prespecified and finite; it supports exploratory association "
              "in this new benchmark, **not** a universal monotonic law or an experimentally established "
              "edge of chaos.",
              "6. C++ uses sequential float accumulators; the SciPy engine uses float64 uniform sums. "
              "The lattice update and periodic geometry are mathematically the same, but floating-point "
              "trajectories are not bitwise identical near threshold decisions.",
              "7. The measured DPC depends on the frozen cross-configuration compression pool, the "
              "observation rasterisation and bin count. Values are not inherently substrate-independent.",
              "8. Unlike the historical C++ random_shuffle on every write, this NEW benchmark "
              "holds one seeded input-to-site projection fixed across tokens and episodes. "
              "Without a stable projection, '0100' and '1000' have exchangeable random "
              "spatial encodings and even immediate decoding can fail. This is a deliberate "
              "causal identifiability repair, NOT a historical replication.",
              "9. The 24×24 lattice, exact-overwrite injection, fixed projection, 2 updates per "
              "input, pooled features, episode reset and ridge readout are declared new "
              "experimental settings; they do not replicate historical procedural choices.",
              "", "## Provenance and raw outputs",
              "", "`PROTOCOL.json` is a fixed design declaration; "
              "`raw_autonomous_states.npz` stores all final lattices; "
              "`raw_memory_features.npz` stores all readout observations and fold labels. "
              "`compression_per_pattern.csv` stores every unnormalised compressor ratio "
              "and state-occupancy measurement. `configuration_results.csv` has exactly "
              "one row per configuration with paired memory and complexity results. "
              "`memory_per_seed.csv` retains the independent write-mask seed dimension. "
              "`correlation_results.csv` includes marginal and conditional associations.",
              "", "## Recommended manuscript use",
              "", "Report the observed direction, magnitude and uncertainty of the fresh associations "
              "**only after** separately reviewing code and design choices. No claim that more complex "
              "patterns necessarily produce better memory is justified unless supported by these "
              "measured pairings. If no robust association is found, report that result and retain "
              "DNOS/DPC as *descriptive* diagnostics rather than validated memory predictors.", ""]
    (out/"RESULTS_REPORT.md").write_text("\n".join(lines),encoding="utf-8")


def run(p:Protocol,out:Path,originals:Path|None=None) -> None:
    t0=time.perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    confs=configs()
    protocol_json=protocol_dict(p)
    protocol_json["configs"]=[asdict(c) for c in confs]
    protocol_json["environment"]={"python":sys.version.split()[0],"numpy":np.__version__,
                                  "platform":platform.platform()}
    if originals:
        for name in ("ReCALogTuringPStatesCore.cpp","ReCASigmoidTuringPStatesCore.cpp"):
            file=originals/name
            if file.exists():
                protocol_json.setdefault("original_sources_sha256",{})[name]=file_sha256(file)
    (out/"PROTOCOL.json").write_text(json.dumps(protocol_json,indent=2)+"\n",encoding="utf-8")
    raw_task_file(out/"fresh_5_bit_20_dist_32.txt")
    folds=standard_folds(p)
    np.save(out/"fold_for_episode.npy",folds)
    initial=autonomous_initial_states(p)
    tokens,bits=schedule()
    masks={seed:masks_for_seed(p,seed) for seed in p.memory_seeds}
    ncfg=len(confs)
    ns=p.autonomous_replicates
    side=p.side
    featdim=(side//p.pooled_block)**2
    finals=np.empty((ncfg,ns,side,side),dtype=np.float32)
    readout_features=np.empty((ncfg,len(p.memory_seeds),32,5,featdim),dtype=np.float32)
    probe_features=np.empty_like(readout_features)
    configuration=[]; per_seed=[]; patterns=[]
    for ci,cfg in enumerate(confs):
        final=autonomous_final(cfg,p,initial)
        finals[ci]=final
        dnosvals=[]; binnedvals=[]; stdvals=[]; normalised=[]; constant=[]
        for k in range(ns):
            dn,db,sd,outside,const=observed_dnos(final[k],p)
            ratios=compression_ratios(final[k])
            patterns.append({"config_id":cfg.config_id,"family":cfg.family,"replicate":k,
                             "DNOS_p7":dn,"DNOS_bin100":db,"state_std":sd,
                             "outside_0_1":int(outside),"constant_pattern":int(const),**ratios})
            dnosvals.append(dn);binnedvals.append(db);stdvals.append(sd)
            normalised.append(outside);constant.append(const)
        scores=[];probes=[]
        for si,seed in enumerate(p.memory_seeds):
            feat,probe=episode_features(cfg,p,masks[seed],tokens)
            readout_features[ci,si]=feat
            probe_features[ci,si]=probe
            res=heldout_memory(feat,bits,folds,p)
            control=heldout_memory(probe,bits,folds,p)
            scores.append(res["accuracy"])
            probes.append(control["accuracy"])
            per_seed.append({"config_id":cfg.config_id,"family":cfg.family,"seed":seed,
                             "memory_accuracy":res["accuracy"],
                             "probe_accuracy":control["accuracy"],
                             "memory_baseline_adjusted":2*(res["accuracy"]-.5),
                             "bit_correct":res["bit_correct"],"bit_total":res["bit_total"],
                             "probe_bit_correct":control["bit_correct"],
                             **{f"fold_{j}_accuracy":v for j,v in enumerate(res["fold_accuracies"])}})
        sc=np.array(scores);ctrl=np.array(probes)
        configuration.append({**asdict(cfg),"memory_accuracy":float(np.mean(sc)),
                              "memory_seed_sd":float(np.std(sc,ddof=1)),
                              "probe_accuracy":float(np.mean(ctrl)),
                              "probe_seed_sd":float(np.std(ctrl,ddof=1)),
                              "memory_baseline_adjusted":float(2*(np.mean(sc)-.5)),
                              "correct_bits_total":int(round(float(np.sum(sc))*bits.size)),
                              "bit_total":int(len(p.memory_seeds)*bits.size),
                              "DNOS_p7":float(np.mean(dnosvals)),
                              "DNOS_p7_sd":float(np.std(dnosvals,ddof=1)),
                              "DNOS_bin100":float(np.mean(binnedvals)),
                              "DNOS_bin100_sd":float(np.std(binnedvals,ddof=1)),
                              "state_std":float(np.mean(stdvals)),
                              "fraction_outside_0_1":float(np.mean(normalised)),
                              "fraction_constant_patterns":float(np.mean(constant))})
        if (ci+1)%16==0:
            print(f"completed {ci+1}/{ncfg} configs ({time.perf_counter()-t0:.1f} s)",flush=True)
    compression=pd.DataFrame(patterns)
    memory_seed=pd.DataFrame(per_seed)
    summary=add_dpc(compression,pd.DataFrame(configuration),p)
    c=correlations(summary,p)
    compression.to_csv(out/"compression_per_pattern.csv",index=False)
    memory_seed.to_csv(out/"memory_per_seed.csv",index=False)
    summary.to_csv(out/"configuration_results.csv",index=False)
    c.to_csv(out/"correlation_results.csv",index=False)
    np.savez_compressed(out/"raw_autonomous_states.npz",final_states=finals,
                        initial_states=initial,config_ids=np.array([c.config_id for c in confs]))
    np.savez_compressed(out/"raw_memory_features.npz",features=readout_features,
                        immediate_features=probe_features,
                        labels=bits,folds=folds,config_ids=np.array([c.config_id for c in confs]),
                        seeds=np.array(p.memory_seeds))
    fig_outputs(summary,c,out)
    elapsed=time.perf_counter()-t0
    build_report(summary,c,p,out,elapsed)
    print(f"PASS: {len(summary)} configurations, {len(compression)} autonomous patterns, "
          f"{len(memory_seed)} memory seed results; {elapsed:.1f} sec",flush=True)
    print("Primary correlations:",flush=True)
    print(c[(c.outcome=="memory_accuracy")&c.metric.isin(p.primary_metrics)][["family","metric","spearman_marginal",
          "spearman_within_tuning","p_exact_geometry_cluster_within_tuning",
          "primary_holm_p_four_tests",
          "spearman_within_geometry","p_exact_tuning_cluster_within_geometry"]].to_string(index=False),flush=True)


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=Path("OUTPUT"))
    ap.add_argument("--sources",type=Path,default=None)
    ap.add_argument("--quick",action="store_true",help="Smoke test only, NOT publishable")
    args=ap.parse_args()
    p=Protocol()
    if args.quick:
        p=Protocol(memory_seeds=(1101,1103),autonomous_replicates=8,permutations=100)
    run(p,args.out,args.sources)

if __name__=="__main__":main()
