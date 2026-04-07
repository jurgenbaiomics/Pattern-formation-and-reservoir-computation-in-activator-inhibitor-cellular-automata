import os

# Keep CPU libraries from oversubscribing threads (Windows-friendly)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import gc
import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Match original v1 spirit: fresh randomness unless --seed is provided.
np.random.seed(None)
random.seed(None)

CSV_HEADER = "run,lb,Ra,Ri,Wa,Wi,accuracy\n"


def ensure_parent_dir(path: str):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def open_results_file(path: str, resume: bool):
    ensure_parent_dir(path)
    if (not resume) and os.path.exists(path):
        os.remove(path)
    exists = os.path.exists(path)
    f = open(path, "a", newline="", buffering=1)
    if not exists:
        f.write(CSV_HEADER)
        f.flush()
    return f


def lb_tag(lb: float) -> str:
    return f"{float(lb):.3f}".replace(".", "p").replace("-", "m")


def make_grid(min_v, max_v, step, descending=False):
    if descending:
        vals = np.arange(max_v, min_v - 1e-12, -step)
    else:
        vals = np.arange(min_v, max_v + 1e-12, step)
    return [float(x) for x in np.round(vals, 10)]


def make_lambda_grid(lb_min, lb_max, lb_step, dense_near_one=False):
    if not dense_near_one:
        return [float(x) for x in np.round(np.arange(lb_min, lb_max + 1e-12, lb_step), 10)]
    a = np.arange(lb_min, 0.96, lb_step)
    b = np.arange(0.96, 1.05 + 1e-12, 0.01)
    c = np.arange(1.10, lb_max + 1e-12, lb_step)
    return [float(x) for x in np.round(np.concatenate([a, b, c]), 10)]


def precompute_bitplanes(images_float01: np.ndarray) -> np.ndarray:
    """
    images_float01: (N, 28, 28) float32 in [0,1]
    returns: (N, 8, 28, 28) uint8 bitplanes MSB->LSB
    """
    u8 = (images_float01 * 255.0).astype(np.uint8, copy=False)
    shifts = np.arange(7, -1, -1, dtype=np.uint8)
    planes = ((u8[..., None] >> shifts) & 1).astype(np.uint8, copy=False)  # (N,28,28,8)
    return np.transpose(planes, (0, 3, 1, 2))                               # (N,8,28,28)


def feature_dim_for_settings(iterations: int, Ld: int, pool_each: bool, pool_size: int) -> int:
    side = Ld // pool_size if pool_each else Ld
    return int(8 * iterations * side * side)


def is_oom_error(err: BaseException) -> bool:
    msg = str(err).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def safe_cuda_cleanup(verbose: bool = False):
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
        if verbose:
            alloc = torch.cuda.memory_allocated() / (1024 ** 2)
            reserved = torch.cuda.memory_reserved() / (1024 ** 2)
            print(f"[cuda] cleanup alloc={alloc:.1f}MB reserved={reserved:.1f}MB")


@torch.inference_mode()
def embed_v1_style_batch(
    bitplanes_u8: np.ndarray,
    Ld: int,
    rep: int,
    device: str,
) -> torch.Tensor:
    """
    v1-faithful embedding rule:

    - rep == 1:
        one random embedding of each 28x28 bit-plane into the full Ld x Ld lattice
    - rep > 1:
        split the lattice into rep x rep tiles; in each tile, embed the SAME bit-plane
        at a random valid local position, analogous to v1 within that tile

    bitplanes_u8: (B,8,28,28)
    returns: (B*8,1,Ld,Ld) float32 on device
    """
    B = bitplanes_u8.shape[0]
    img_size = 28

    if rep < 1:
        raise ValueError(f"rep must be >= 1, got {rep}")
    if Ld % rep != 0:
        raise ValueError(f"Ld must be divisible by rep. Got Ld={Ld}, rep={rep}")

    tile_side = Ld // rep
    if tile_side < img_size:
        raise ValueError(
            f"tile_side = Ld//rep = {tile_side} must be >= {img_size}. Got Ld={Ld}, rep={rep}"
        )

    x = torch.from_numpy(bitplanes_u8.astype(np.float32, copy=False)).to(device, non_blocking=False)
    M = B * 8
    x = x.reshape(M, img_size, img_size)

    grid = torch.zeros((M, Ld, Ld), device=device, dtype=torch.float32)

    max_off = tile_side - img_size
    m_idx = torch.arange(M, device=device)[:, None, None]
    ar = torch.arange(img_size, device=device)

    x_local = torch.randint(0, max_off + 1, (M, rep, rep), device=device)
    y_local = torch.randint(0, max_off + 1, (M, rep, rep), device=device)

    base_x = torch.arange(rep, device=device)[None, None, :] * tile_side
    base_y = torch.arange(rep, device=device)[None, :, None] * tile_side

    x0 = x_local + base_x
    y0 = y_local + base_y

    for ti in range(rep):
        for tj in range(rep):
            rows = y0[:, ti, tj][:, None] + ar[None, :]
            cols = x0[:, ti, tj][:, None] + ar[None, :]
            grid[m_idx, rows[:, :, None], cols[:, None, :]] = x

    return grid.unsqueeze(1)


@torch.inference_mode()
def ca_features_gpu_v1faithful_once(
    bitplanes_u8: np.ndarray,
    iterations: int,
    Ld: int,
    rep: int,
    pool_each: bool,
    pool_size: int,
    Ra: int,
    Ri: int,
    Wa: float,
    Wi: float,
    lb: float,
    batch_size: int,
    device: str,
    clear_cache_each_batch: bool = False,
) -> np.ndarray:
    """
    One pass at a fixed batch_size. Raises on CUDA OOM so caller can retry smaller.
    Returns: (N, feature_dim) float32 on CPU
    """
    N = bitplanes_u8.shape[0]
    feat_dim = feature_dim_for_settings(iterations, Ld, pool_each, pool_size)
    feats = np.empty((N, feat_dim), dtype=np.float32)

    Ka = torch.ones((1, 1, 2 * Ra + 1, 2 * Ra + 1), device=device, dtype=torch.float32)
    Ki = torch.ones((1, 1, 2 * Ri + 1, 2 * Ri + 1), device=device, dtype=torch.float32)

    Wa_t = torch.tensor(float(Wa), device=device, dtype=torch.float32)
    Wi_t = torch.tensor(float(Wi), device=device, dtype=torch.float32)
    lb_t = torch.tensor(float(lb), device=device, dtype=torch.float32)

    out_side = Ld // pool_size if pool_each else Ld
    per_iter_dim = out_side * out_side

    for start in range(0, N, batch_size):
        bp = bitplanes_u8[start:start + batch_size]
        B = bp.shape[0]
        M = B * 8

        x_state = embed_v1_style_batch(bp, Ld, rep, device)
        feat_b8 = torch.empty((M, iterations * per_iter_dim), device=device, dtype=torch.float32)

        for it in range(iterations):
            xa = F.pad(x_state, (Ra, Ra, Ra, Ra), mode="circular")
            xi = F.pad(x_state, (Ri, Ri, Ri, Ri), mode="circular")

            Na = F.conv2d(xa, Ka)
            Ni = F.conv2d(xi, Ki)

            bd = Na * Wa_t - Ni * Wi_t
            inc = lb_t * (1.0 - x_state)
            dec = lb_t * x_state
            x_state = torch.where(bd > 0.0, x_state + inc, x_state - dec)

            if pool_each:
                y = F.max_pool2d(x_state, kernel_size=pool_size, stride=pool_size)
            else:
                y = x_state

            s0 = it * per_iter_dim
            s1 = s0 + per_iter_dim
            feat_b8[:, s0:s1] = y.flatten(1)

            del xa, xi, Na, Ni, bd, inc, dec, y

        feat_b = feat_b8.view(B, 8, -1).reshape(B, -1)
        feats[start:start + B] = feat_b.cpu().numpy().astype(np.float32, copy=False)

        del x_state, feat_b8, feat_b, bp
        if clear_cache_each_batch and str(device).startswith("cuda"):
            safe_cuda_cleanup(verbose=False)

    del Ka, Ki, Wa_t, Wi_t, lb_t
    return feats


def ca_features_gpu_v1faithful_safe(
    bitplanes_u8: np.ndarray,
    iterations: int,
    Ld: int,
    rep: int,
    pool_each: bool,
    pool_size: int,
    Ra: int,
    Ri: int,
    Wa: float,
    Wi: float,
    lb: float,
    batch_size: int,
    device: str,
    min_batch_size: int,
    clear_cache_each_batch: bool,
    verbose: bool,
) -> tuple[np.ndarray, int]:
    """
    Retry with progressively smaller batch sizes on CUDA OOM.
    Returns features and the successful batch size.
    """
    bs = int(max(batch_size, min_batch_size))
    while True:
        try:
            feats = ca_features_gpu_v1faithful_once(
                bitplanes_u8,
                iterations,
                Ld,
                rep,
                pool_each,
                pool_size,
                Ra,
                Ri,
                Wa,
                Wi,
                lb,
                batch_size=bs,
                device=device,
                clear_cache_each_batch=clear_cache_each_batch,
            )
            return feats, bs
        except RuntimeError as err:
            if not (str(device).startswith("cuda") and is_oom_error(err)):
                raise
            safe_cuda_cleanup(verbose=False)
            if bs <= min_batch_size:
                raise RuntimeError(
                    f"CUDA OOM even at batch_size={bs}. Lower Ld/rep/iterations or use CPU."
                ) from err
            new_bs = max(min_batch_size, bs // 2)
            if new_bs == bs:
                new_bs = bs - 1
            if verbose:
                print(f"[warn] CUDA OOM at batch_size={bs}; retrying with batch_size={new_bs}")
            bs = new_bs


def conduct_experiment_protocol_faithful(
    Xall_u8: np.ndarray,
    yall: np.ndarray,
    Ra: int,
    Ri: int,
    Wa: float,
    Wi: float,
    lb: float,
    iterations: int,
    Ld: int,
    rep: int,
    pool_size: int,
    pool_each: bool,
    sample_size: int,
    test_frac: float,
    batch_size: int,
    min_batch_size: int,
    device: str,
    runtime_state: dict,
    clear_cache_each_batch: bool,
    verbose_oom: bool,
) -> tuple[float, int]:
    """
    Protocol-faithful one-setting evaluation:
      1) reshape/normalize MNIST
      2) sample sample_size
      3) train/test split
      4) bit-plane decomposition
      5) CA features + logistic regression
    """
    # 1) reshape/normalize within each evaluation (faithful to original protocol)
    X = Xall_u8.reshape(-1, 28, 28).astype(np.float32, copy=False) / 255.0
    y = yall.astype(int, copy=False)

    # 2) fresh sample each evaluation
    idx = np.random.choice(len(X), sample_size, replace=False)
    Xs = X[idx]
    ys = y[idx]

    # 3) fresh train/test split each evaluation (no fixed random_state; matches original v1 spirit)
    Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=test_frac)

    # 4) bit-plane decomposition inside each evaluation
    bit_tr = precompute_bitplanes(Xtr)
    bit_te = precompute_bitplanes(Xte)

    start_bs = int(runtime_state.get("batch_size", batch_size))
    tr, bs_used_tr = ca_features_gpu_v1faithful_safe(
        bit_tr, iterations, Ld, rep, pool_each, pool_size,
        Ra, Ri, Wa, Wi, lb,
        start_bs, device, min_batch_size, clear_cache_each_batch, verbose_oom,
    )
    te, bs_used_te = ca_features_gpu_v1faithful_safe(
        bit_te, iterations, Ld, rep, pool_each, pool_size,
        Ra, Ri, Wa, Wi, lb,
        min(bs_used_tr, start_bs), device, min_batch_size, clear_cache_each_batch, verbose_oom,
    )
    runtime_state["batch_size"] = min(bs_used_tr, bs_used_te)

    scaler = StandardScaler(copy=False)
    trS = scaler.fit_transform(tr)
    teS = scaler.transform(te)

    clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    clf.fit(trS, ytr)
    pred = clf.predict(teS)
    acc = accuracy_score(yte, pred)

    del pred, clf, scaler, trS, teS, tr, te, bit_tr, bit_te, Xtr, Xte, ytr, yte, Xs, ys, X, y, idx
    safe_cuda_cleanup(verbose=False)
    return float(acc), int(runtime_state["batch_size"])


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--Ld", type=int, default=28)
    p.add_argument("--rep", type=int, default=1,
                   help="number of tiles per row/column; rep=1 matches v1 exactly")

    p.add_argument("--pool-at-each-iter", dest="pool_each", action="store_true", default=True)
    p.add_argument("--no-pool", dest="pool_each", action="store_false")
    p.add_argument("--pool-size", type=int, default=2)

    p.add_argument("--sample-size", type=int, default=200)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--n-runs", type=int, default=5)
    p.add_argument("--seed", type=int, default=None,
                   help="Optional reproducibility seed. Default None keeps fresh randomness like original v1.")

    p.add_argument("--lb-min", type=float, default=0.10)
    p.add_argument("--lb-max", type=float, default=1.55)
    p.add_argument("--lb-step", type=float, default=0.05)
    p.add_argument("--dense-near-one", action="store_true")

    p.add_argument("--Ra-min", type=int, default=1)
    p.add_argument("--Ra-max", type=int, default=4)
    p.add_argument("--Ri-min", type=int, default=2)
    p.add_argument("--Ri-max", type=int, default=5)

    p.add_argument("--Wa-min", type=float, default=0.1)
    p.add_argument("--Wa-max", type=float, default=0.3)
    p.add_argument("--Wa-step", type=float, default=0.1)

    p.add_argument("--Wi-max", type=float, default=1.0)
    p.add_argument("--Wi-min", type=float, default=0.6)
    p.add_argument("--Wi-step", type=float, default=0.1)

    p.add_argument("--lambda-only", action="store_true",
                   help="Only sweep lb; keep Ra/Ri/Wa/Wi fixed (use --Ra --Ri --Wa --Wi).")
    p.add_argument("--Ra", type=int, default=3)
    p.add_argument("--Ri", type=int, default=5)
    p.add_argument("--Wa", type=float, default=0.2)
    p.add_argument("--Wi", type=float, default=0.8)

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--min-batch-size", type=int, default=1)
    p.add_argument("--gc-every", type=int, default=25)
    p.add_argument("--clear-cache-each-batch", action="store_true",
                   help="More conservative VRAM behavior; slightly slower but safer for long sweeps.")
    p.add_argument("--verbose-oom", action="store_true",
                   help="Print when adaptive batch-size fallback is triggered.")

    p.add_argument("--out", type=str, default="MNIST_Re2D_data_gpu/out/results_gpu.csv",
                   help="Path prefix; script writes per-run and per-lb-per-run files next to it.")
    p.add_argument("--resume", action="store_true")

    args = p.parse_args()

    torch.set_num_threads(1)
    if args.seed is not None:
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[warn] cuda requested but not available; using cpu")
        device = "cpu"
    else:
        device = args.device

    if args.Ld % args.rep != 0:
        raise ValueError(f"Ld must be divisible by rep. Got Ld={args.Ld}, rep={args.rep}")

    tile_side = args.Ld // args.rep
    if tile_side < 28:
        raise ValueError(
            f"tile_side = Ld//rep = {tile_side} must be >= 28. Got Ld={args.Ld}, rep={args.rep}"
        )

    if args.pool_each and (args.Ld % args.pool_size != 0):
        raise ValueError(f"With pooling, Ld={args.Ld} must be divisible by pool_size={args.pool_size}")

    if args.sample_size < 2:
        raise ValueError("sample-size must be at least 2")
    if not (0.0 < args.test_frac < 1.0):
        raise ValueError("test-frac must be in (0,1)")

    if str(device).startswith("cuda"):
        if args.seed is not None:
            torch.cuda.manual_seed_all(args.seed)
        # Stable memory behavior is more important than benchmark speed here.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False

    lb_values = make_lambda_grid(args.lb_min, args.lb_max, args.lb_step, args.dense_near_one)
    Ra_values = list(range(args.Ra_min, args.Ra_max + 1))
    Ri_values = list(range(args.Ri_min, args.Ri_max + 1))
    Wa_values = make_grid(args.Wa_min, args.Wa_max, args.Wa_step, descending=False)
    Wi_values = make_grid(args.Wi_min, args.Wi_max, args.Wi_step, descending=True)

    out_path = args.out
    base, ext = os.path.splitext(out_path)
    if ext == "":
        ext = ".csv"
    ensure_parent_dir(out_path)

    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    Xall_u8 = mnist.data.astype(np.uint8, copy=False).reshape(-1, 28, 28)
    yall = mnist.target.astype(int, copy=False)
    del mnist
    gc.collect()

    file_base = f"{base}_Ld{args.Ld}_rep{args.rep}_iter{args.iterations}"
    eval_count = 0
    runtime_state = {"batch_size": int(args.batch_size)}

    for run in range(1, args.n_runs + 1):
        out_run = f"{file_base}_run{run:03d}{ext}"
        f_run = open_results_file(out_run, resume=args.resume)

        try:
            if args.lambda_only:
                Ra0, Ri0 = int(args.Ra), int(args.Ri)
                Wa0, Wi0 = float(args.Wa), float(args.Wi)

                for lb in lb_values:
                    out_lb = f"{file_base}_run{run:03d}_lb{lb_tag(lb)}{ext}"
                    f_lb = open_results_file(out_lb, resume=args.resume)
                    try:
                        acc, bs_used = conduct_experiment_protocol_faithful(
                            Xall_u8, yall,
                            Ra0, Ri0, Wa0, Wi0, float(lb),
                            args.iterations, args.Ld, args.rep,
                            args.pool_size, args.pool_each,
                            args.sample_size, args.test_frac,
                            runtime_state["batch_size"], args.min_batch_size,
                            device, runtime_state,
                            args.clear_cache_each_batch,
                            args.verbose_oom,
                        )
                        row = [run, float(lb), Ra0, Ri0, Wa0, Wi0, float(acc)]
                        print(*row, f"batch_size={bs_used}")
                        line = ",".join(str(x) for x in row) + "\n"
                        f_run.write(line)
                        f_run.flush()
                        f_lb.write(line)
                        f_lb.flush()

                        eval_count += 1
                        if args.gc_every > 0 and (eval_count % args.gc_every == 0):
                            safe_cuda_cleanup(verbose=False)
                    finally:
                        f_lb.close()

            else:
                for lb in lb_values:
                    out_lb = f"{file_base}_run{run:03d}_lb{lb_tag(lb)}{ext}"
                    f_lb = open_results_file(out_lb, resume=args.resume)
                    try:
                        for Ra in Ra_values:
                            for Ri in Ri_values:
                                for Wa in Wa_values:
                                    for Wi in Wi_values:
                                        acc, bs_used = conduct_experiment_protocol_faithful(
                                            Xall_u8, yall,
                                            int(Ra), int(Ri), float(Wa), float(Wi), float(lb),
                                            args.iterations, args.Ld, args.rep,
                                            args.pool_size, args.pool_each,
                                            args.sample_size, args.test_frac,
                                            runtime_state["batch_size"], args.min_batch_size,
                                            device, runtime_state,
                                            args.clear_cache_each_batch,
                                            args.verbose_oom,
                                        )
                                        row = [run, float(lb), int(Ra), int(Ri), float(Wa), float(Wi), float(acc)]
                                        print(*row, f"batch_size={bs_used}")
                                        line = ",".join(str(x) for x in row) + "\n"
                                        f_run.write(line)
                                        f_run.flush()
                                        f_lb.write(line)
                                        f_lb.flush()

                                        eval_count += 1
                                        if args.gc_every > 0 and (eval_count % args.gc_every == 0):
                                            safe_cuda_cleanup(verbose=False)
                    finally:
                        f_lb.close()
        finally:
            f_run.close()

        safe_cuda_cleanup(verbose=False)


if __name__ == "__main__":
    main()
