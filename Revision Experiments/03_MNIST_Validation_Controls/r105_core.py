"""R1-05 fixed-protocol MNIST reservoir study. No test-set model selection.

The AI update follows the original user's PyTorch source exactly:
  B = Wa * conv2d(circular_pad(X, Ra), ones) - Wi * conv2d(...Ri,...)
  X_next = where(B>0, X + lb*(1-X), X - lb*X)
The input mapping is generated *once per run* and shared between every candidate/control.
"""
from __future__ import annotations
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SOURCE_SHA256 = "4b42f379fafddf2fabe2ca284b8f019486db24bdd9767a54642cc7643eba6f67"
RELEASE = "MNIST-R1-05/1.0"
MODELS = ("ai", "leak", "linear", "random_ca", "identity")
ALPHA_GRID = (0.1, 10.0)  # frozen linear readout regularisation, validation-selected
RAW_C_GRID = (0.1, 1.0)   # frozen raw-pixel logistic regression regularisation

@dataclasses.dataclass(frozen=True)
class Configuration:
    name: str
    Ra: int
    Ri: int
    Wa: float
    Wi: float
    lb: float

    @property
    def nested(self) -> bool:
        return self.Ri >= self.Ra

    def asdict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["nested"] = self.nested
        return d

# Prespecified, small subset of the submitted paper's Ra/Ri, Wa/Wi, lambda ranges.
# Labels 'N' and 'A' mean nested and non-nested, NOT proven inactive/active.
CONFIGS = (
    Configuration("N1", 1, 3, 0.2, 0.8, 0.40),
    Configuration("N2", 1, 3, 0.2, 0.8, 0.80),
    Configuration("A1", 4, 2, 0.3, 0.6, 0.40),
    Configuration("A2", 4, 2, 0.3, 0.6, 0.80),
    Configuration("A3", 4, 2, 0.3, 0.6, 1.00),
    Configuration("A4", 4, 2, 0.3, 0.6, 1.20),
    Configuration("A5", 3, 2, 0.3, 0.6, 0.80),
    Configuration("A6", 4, 3, 0.3, 0.6, 0.80),
)
CONFIG_BY_NAME = {c.name: c for c in CONFIGS}


def digest_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def json_digest(o: Any) -> str:
    return digest_bytes(json.dumps(o, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode())


def sha_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def design_document(*, train_n: int, val_n: int, test_n: int, runs: int,
                    iterations: int, ld: int, rep: int, pool: int, readout: str,
                    base_seed: int, source_mode: str, include_mlp: bool,
                    include_cnn: bool) -> dict:
    if readout not in ("ridge", "logreg"):
        raise ValueError("readout must be ridge or logreg")
    if iterations < 1 or ld < 28 or rep < 1 or ld % rep or ld // rep < 28:
        raise ValueError("invalid lattice/replica dimensions")
    if pool < 1 or ld % pool:
        raise ValueError("pool must divide lattice size")
    if min(train_n, val_n, test_n) < 20 or runs < 1:
        raise ValueError("each split needs >=20 observations and at least one run")
    return {
        "release": RELEASE,
        "research_objective": "validation-selected paired MNIST comparison, Reviewer 1 points 3 and 4",
        "original_source_sha256": SOURCE_SHA256,
        "data_mode": source_mode,
        "official_train_pool_first": 60000 if source_mode == "mnist" else None,
        "official_test_pool_last": 10000 if source_mode == "mnist" else None,
        "train_n": train_n, "val_n": val_n, "test_n": test_n,
        "runs": runs, "iterations": iterations, "ld": ld, "rep": rep, "pool": pool,
        "readout": readout, "readout_grid": list(ALPHA_GRID if readout=="ridge" else RAW_C_GRID),
        "raw_logreg_grid": list(RAW_C_GRID),
        "base_seed": base_seed,
        "include_mlp": include_mlp, "include_cnn": include_cnn,
        "configs": [c.asdict() for c in CONFIGS],
        "reservoir_models": list(MODELS),
        "selection_groups": ["AI_NON_NESTED", "AI_NESTED", "LEAK", "LINEAR", "RANDOM_CA", "IDENTITY", "RAW_LOGREG"] + (["RAW_MLP"] if include_mlp else []) + (["RAW_CNN"] if include_cnn else []),
        "single_primary_contrast": "AI_NON_NESTED minus LEAK at the validation-selected AI configuration",
        "secondary_contrasts": ["AI_NON_NESTED minus LINEAR at same configuration", "AI_NON_NESTED minus RANDOM_CA at same configuration", "AI_NESTED minus LEAK at selected nested configuration"],
        "selection": "maximum validation accuracy per group, deterministic tie-breaking by key",
        "test_policy": "Only validation-selected models and prespecified matched controls; no test-selected maxima",
        "embedding": "MSB-to-LSB 8 bitplanes; per-image-per-plane random offsets frozen within run and shared across every model/configuration/split",
        "linear_control": "(1-lambda)x + lambda*(Wa*Na-Wi*Ni)/(Wa*area_a+Wi*area_i); unbounded linear map",
        "random_control": "fixed signed zero-mean random convolution stencil at max radius, thresholded; original lambda relaxation",
        "readout_preprocessing": "StandardScaler fit on training features only; same linear readout family/grid on every reservoir/control",
        "interpretation_boundaries": ["No claim of dynamical criticality", "No causal proof of activator-inhibitor superiority from correlations", "Not a reconstruction of historical MNIST figures"],
    }


def stratified_choose(labels: np.ndarray, indexes: np.ndarray, n: int,
                      rng: np.random.Generator) -> np.ndarray:
    """Class-balanced, no replacement. Classes fixed 0..9, distributes remainder."""
    labels = np.asarray(labels)
    indexes = np.asarray(indexes, dtype=np.int64)
    if n > len(indexes) or n < 10:
        raise ValueError("invalid stratified sample size")
    out = []
    base, rem = divmod(n, 10)
    for c in range(10):
        pool = indexes[labels[indexes] == c]
        take = base + int(c < rem)
        if len(pool) < take:
            raise ValueError(f"insufficient class {c} samples for n={n}")
        out.append(rng.choice(pool, size=take, replace=False))
    chosen = np.concatenate(out)
    return chosen[rng.permutation(len(chosen))]


def draw_splits(y: np.ndarray, train_pool_n: int, train_n: int,
                val_n: int, test_n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(y)
    if train_pool_n >= n:
        raise ValueError("no untouched test pool")
    in_train = np.arange(train_pool_n)
    train = stratified_choose(y, in_train, train_n, rng)
    val = stratified_choose(y, np.setdiff1d(in_train, train, assume_unique=True), val_n, rng)
    test = stratified_choose(y, np.arange(train_pool_n, n), test_n, rng)
    assert not set(train).intersection(val)
    assert max(train.max(),val.max()) < train_pool_n <= test.min()
    return {"train":train, "val":val, "test":test}


def bitplanes(images_u8: np.ndarray) -> np.ndarray:
    """(N,28,28) uint8 to (N,8,28,28), MSB to LSB."""
    images_u8 = np.asarray(images_u8, dtype=np.uint8)
    if images_u8.ndim != 3 or images_u8.shape[1:] != (28,28):
        raise ValueError("28x28 uint8 images required")
    shifts = np.arange(7, -1, -1, dtype=np.uint8)
    z = ((images_u8[...,None] >> shifts) & 1).astype(np.uint8)
    return z.transpose(0,3,1,2)


def frozen_embed(images_u8: np.ndarray, ld: int, rep: int,
                 seed: int) -> np.ndarray:
    """Precompute shared binary input lattice, (N,8,L,L), independently seeded.

    Random offsets are associated with sample position and bit plane, never with a
    candidate model or CA parameter. All train, validation and test embeddings for
    a run are generated before model search; no test labels influence embeddings.
    """
    if ld % rep or ld//rep < 28:
        raise ValueError("tile needs at least 28x28")
    bp = bitplanes(images_u8)
    n = len(images_u8)
    tile = ld//rep
    out = np.zeros((n*8,ld,ld), dtype=np.float32)
    source = bp.reshape(n*8,28,28)
    rng = np.random.default_rng(seed)
    a = np.arange(28)
    sample_index = np.arange(n*8)[:,None,None]
    for ty in range(rep):
        for tx in range(rep):
            off_x = rng.integers(0, tile-28+1, size=n*8)+tx*tile
            off_y = rng.integers(0, tile-28+1, size=n*8)+ty*tile
            row = off_y[:,None,None] + a[None,:,None]
            col = off_x[:,None,None] + a[None,None,:]
            out[sample_index,row,col] = source
    return out.reshape(n,8,ld,ld)


def make_random_kernel(c: Configuration, rng_seed: int, device: str) -> torch.Tensor:
    rr = max(c.Ra,c.Ri)
    rng = np.random.default_rng(rng_seed)
    z = rng.normal(0,1,size=(2*rr+1,2*rr+1)).astype(np.float32)
    z -= np.float32(z.mean())
    z /= np.float32(np.abs(z).sum())
    return torch.from_numpy(z).to(device).reshape(1,1,len(z),len(z))


def torch_padconv(x: torch.Tensor, kernel: torch.Tensor, r: int) -> torch.Tensor:
    return F.conv2d(F.pad(x,(r,r,r,r),mode="circular"),kernel)


def advance(x: torch.Tensor, c: Configuration, model: str,
            ka: torch.Tensor | None = None, ki: torch.Tensor | None = None,
            kr: torch.Tensor | None = None) -> tuple[torch.Tensor, float]:
    """Single synchronous update. Second output is fraction with strictly positive local balance.
    For non-AI models use NaN activity, since their balance is defined differently.
    """
    if model == "identity":
        return x, float("nan")
    if model == "leak":
        return (1.0-c.lb)*x, float("nan")
    if model == "random_ca":
        if kr is None: raise ValueError("random kernel required")
        rr=max(c.Ra,c.Ri)
        b=torch_padconv(x,kr,rr)
        return (1.0-c.lb)*x + c.lb*(b>0.0).to(x.dtype), float("nan")
    if model not in ("ai","linear"):
        raise ValueError(model)
    if ka is None or ki is None:
        raise ValueError("activator and inhibitor kernels required")
    na=torch_padconv(x,ka,c.Ra)
    ni=torch_padconv(x,ki,c.Ri)
    b=c.Wa*na - c.Wi*ni
    if model == "ai":
        positive=b>0.0
        # Precisely mirrors original: x+lb*(1-x), x-lb*x.
        z=torch.where(positive, x+c.lb*(1.0-x), x-c.lb*x)
        return z, float(positive.float().mean().item())
    denom=c.Wa*(2*c.Ra+1)**2+c.Wi*(2*c.Ri+1)**2
    # Linear evolution, no clipping, saturation or nonlinear activation.
    return (1.0-c.lb)*x+c.lb*b/denom, float("nan")

@torch.inference_mode()
def extract_features(x0: np.ndarray, config: Configuration,
                     model: str, iterations: int, pool: int,
                     batch_size: int, device: str, random_seed: int,
                     *, return_activity: bool = True) -> tuple[np.ndarray,float]:
    """Every model returns identically ordered and sized (N,8*T*pooled_area) features."""
    if model not in MODELS:
        raise ValueError(model)
    x0=np.asarray(x0, dtype=np.float32)
    if x0.ndim!=4 or x0.shape[1]!=8 or x0.shape[2]!=x0.shape[3]:
        raise ValueError("expected (N,8,L,L) input")
    n,_,ld,_=x0.shape
    if ld%pool:
        raise ValueError("pool must divide lattice size")
    d=8*iterations*(ld//pool)**2
    y=np.empty((n,d),dtype=np.float32)
    ka=ki=kr=None
    if model in ("ai","linear"):
        ka=torch.ones((1,1,2*config.Ra+1,2*config.Ra+1),device=device,dtype=torch.float32)
        ki=torch.ones((1,1,2*config.Ri+1,2*config.Ri+1),device=device,dtype=torch.float32)
    if model=="random_ca":
        kr=make_random_kernel(config, random_seed, device)
    acts=[]
    for start in range(0,n,batch_size):
        sub=x0[start:start+batch_size]
        bs=len(sub)
        x=torch.from_numpy(sub.reshape(bs*8,1,ld,ld)).to(device)
        pieces=[]
        for it in range(iterations):
            x,active=advance(x,config,model,ka,ki,kr)
            if model=="ai" and return_activity:
                acts.append((active,bs))
            z=F.max_pool2d(x,kernel_size=pool,stride=pool) if pool>1 else x
            pieces.append(z.reshape(bs,8,-1))
        y[start:start+bs]=torch.cat(pieces,dim=2).reshape(bs,-1).cpu().numpy()
    active_fraction=(sum(fr*bs for fr,bs in acts)/sum(bs for _,bs in acts)) if acts else float("nan")
    assert y.shape==(n,d) and np.isfinite(y).all(), "nonfinite reservoir features"
    return y, active_fraction


def synthetic_digit_data(seed: int = 776) -> tuple[np.ndarray,np.ndarray,int]:
    """Synthetic smoke-only images, never scientific evidence. Returns N=1400, 1000 training pool."""
    rng=np.random.default_rng(seed)
    n_train_pool,n_test_pool=1000,400
    n=n_train_pool+n_test_pool
    labels=np.tile(np.arange(10,dtype=np.int64),n//10)
    imgs=np.empty((n,28,28),dtype=np.uint8)
    yy,xx=np.mgrid[:28,:28]
    base=[]
    for c in range(10):
        pattern=np.zeros((28,28),dtype=np.float32)
        # Ten distinct fixed geometric blobs; controlled pixel noise creates genuine supervised signal.
        cx=5+5*(c%5);cy=7+12*(c//5)
        pattern=220*np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*3.0**2))
        pattern+=70*np.exp(-((xx-(25-cx))**2+(yy-(25-cy))**2)/(2*2.5**2))
        base.append(pattern)
    for i,c in enumerate(labels):
        im=base[int(c)]+rng.normal(0,15,size=(28,28))
        imgs[i]=np.clip(im,0,255).astype(np.uint8)
    return imgs,labels,n_train_pool


def load_mnist(mnist_npz: str | None = None) -> tuple[np.ndarray,np.ndarray,int,str]:
    """OpenML 70k order: first 60k official train, last 10k official test.

    An offline .npz may contain images/labels or X/y; enforce exactly same 70k shape.
    """
    if mnist_npz:
        with np.load(mnist_npz,allow_pickle=False) as z:
            names=set(z.files)
            x=z["images"] if "images" in names else z["X"]
            y=z["labels"] if "labels" in names else z["y"]
        origin=f"offline_npz:{str(Path(mnist_npz).resolve())}"
    else:
        from sklearn.datasets import fetch_openml
        mnist=fetch_openml("mnist_784",version=1,as_frame=False)
        x,y=mnist.data,mnist.target
        origin="OpenML mnist_784 version=1; first 60000 official train, final 10000 official test"
    x=np.asarray(x)
    if x.shape==(70000,784): x=x.reshape(70000,28,28)
    if x.shape!=(70000,28,28):
        raise ValueError(f"expected official 70k MNIST images in original order, got {x.shape}")
    if np.issubdtype(x.dtype,np.floating):
        if float(np.nanmax(x))<=1.0 and float(np.nanmin(x))>=0.0:
            x=np.rint(x*255.0)
    x=x.astype(np.uint8)
    y=np.asarray(y).astype(np.int64)
    if len(y)!=70000 or not set(np.unique(y))==set(range(10)):
        raise ValueError("invalid MNIST targets/classes")
    return x,y,60000,origin


def group_for(model: str, c: Configuration | None) -> str:
    if model=="ai":
        if c is None: raise ValueError("AI needs config")
        return "AI_NESTED" if c.nested else "AI_NON_NESTED"
    if model=="leak":return "LEAK"
    if model=="linear":return "LINEAR"
    if model=="random_ca":return "RANDOM_CA"
    if model=="identity":return "IDENTITY"
    raise ValueError(model)


def sort_select(validation_rows: list[dict]) -> dict[str,dict]:
    """Selection uses validation-only columns and no test accuracy anywhere."""
    chosen={}
    for row in validation_rows:
        group=row["group"]
        key=( -float(row["val_accuracy"]),str(row["config"]),float(row["readout_param"]),str(row["model"]))
        if group not in chosen or key < chosen[group]["_key"]:
            chosen[group]={**row,"_key":key}
    for v in chosen.values():v.pop("_key",None)
    return chosen
