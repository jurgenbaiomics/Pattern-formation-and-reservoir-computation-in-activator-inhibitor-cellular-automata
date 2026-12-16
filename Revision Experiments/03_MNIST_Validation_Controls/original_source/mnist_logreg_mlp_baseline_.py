import gc
import numpy as np
import pandas as pd

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# 1) Experiment settings
# -----------------------------
sample_sizes = [200, 500, 1000, 2000]
n_runs = 5
test_size = 0.2
out_csv = "mnist_logreg_mlp_baseline_samples_200_500_1000_2000.csv"

# None = fresh randomness each run
base_seed = None

# MLP settings
mlp_hidden = (1024, 512, 128)
mlp_max_iter = 1000

# -----------------------------
# 2) Load MNIST once
# -----------------------------
print("Loading MNIST from OpenML...")
mnist = fetch_openml("mnist_784", version=1, as_frame=False)
X0 = mnist.data.astype(np.float32) / 255.0
y0 = mnist.target.astype(int)

rows = []

# -----------------------------
# 3) Run benchmark
# -----------------------------
for sample_size in sample_sizes:
    print(f"\n===== sample_size = {sample_size} =====")

    for run in range(1, n_runs + 1):
        print(f"\n--- Run {run}/{n_runs} | sample_size={sample_size} ---")

        # Fresh randomness each run unless base_seed is set
        if base_seed is None:
            rng = np.random.default_rng()
            split_random_state = None
            mlp_random_state = None
        else:
            seed = base_seed + 1000 * sample_size + run
            rng = np.random.default_rng(seed)
            split_random_state = seed
            mlp_random_state = seed

        # -----------------------------
        # Sample subset
        # -----------------------------
        idx = rng.choice(len(X0), size=sample_size, replace=False)
        X = X0[idx]
        y = y0[idx]

        # -----------------------------
        # Train/test split
        # -----------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=y,
            random_state=split_random_state
        )

        # -----------------------------
        # Standardize
        # -----------------------------
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        # -----------------------------
        # Logistic Regression
        # -----------------------------
        clf_log = LogisticRegression(
            max_iter=2000,
            solver="lbfgs"
        )
        clf_log.fit(X_train_s, y_train)
        acc_log = accuracy_score(y_test, clf_log.predict(X_test_s))

        # -----------------------------
        # MLP
        # -----------------------------
        clf_mlp = MLPClassifier(
            hidden_layer_sizes=mlp_hidden,
            max_iter=mlp_max_iter,
            random_state=mlp_random_state
        )
        clf_mlp.fit(X_train_s, y_train)
        acc_mlp = accuracy_score(y_test, clf_mlp.predict(X_test_s))

        rows.append({
            "sample_size": sample_size,
            "run": run,
            "train_n": len(X_train),
            "test_n": len(X_test),
            "logreg_accuracy": float(acc_log),
            "mlp_accuracy": float(acc_mlp),
            "mlp_hidden": str(mlp_hidden),
            "mlp_max_iter": mlp_max_iter
        })

        print(
            f"sample_size={sample_size}, run={run}, "
            f"logreg={acc_log:.4f}, mlp={acc_mlp:.4f}"
        )

        del X, y, X_train, X_test, y_train, y_test, X_train_s, X_test_s
        del clf_log, clf_mlp, scaler
        gc.collect()

# -----------------------------
# 4) Save detailed results
# -----------------------------
df = pd.DataFrame(rows)
df.to_csv(out_csv, index=False)
print(f"\nSaved detailed results to: {out_csv}")

# -----------------------------
# 5) Print summaries
# -----------------------------
summary = (
    df.groupby("sample_size")[["logreg_accuracy", "mlp_accuracy"]]
      .agg(["mean", "std", "min", "max", "count"])
)

print("\nSummary by sample size:")
print(summary)