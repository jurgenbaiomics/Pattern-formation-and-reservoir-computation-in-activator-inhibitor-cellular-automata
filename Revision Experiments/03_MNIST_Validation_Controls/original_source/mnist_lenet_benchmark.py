import os
import time
import gc
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical

# -----------------------------
# 0) Safe GPU setup
# -----------------------------
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("GPU memory growth enabled.")
    except Exception as e:
        print("Could not set memory growth:", e)

print("TensorFlow version:", tf.__version__)
print("GPU available:", gpus[0].name if gpus else "No GPU")

# -----------------------------
# 1) Experiment settings
# -----------------------------
sample_sizes = [1000, 2000]
# sample_sizes = [200, 500, 1000, 2000]
n_runs = 5
test_size = 0.2
epochs = 20
batch_size = 128
out_csv = "mnist_lenet_benchmark_samples_200_500_1000_2000.csv"

# Leave None for fresh randomness each run, or set an int for reproducibility
base_seed = None

# -----------------------------
# 2) Load MNIST once
# -----------------------------
print("Loading MNIST from OpenML...")
X0, y0 = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
X0 = X0.astype(np.uint8)
y0 = y0.astype(int)

# -----------------------------
# 3) Simple LeNet-style CNN
# -----------------------------
def build_model():
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# -----------------------------
# 4) Run benchmark
# -----------------------------
rows = []

for sample_size in sample_sizes:
    print(f"\n===== sample_size = {sample_size} =====")

    for run in range(1, n_runs + 1):
        print(f"\n--- Run {run}/{n_runs} | sample_size={sample_size} ---")

        # Fresh randomness each run unless base_seed is specified
        if base_seed is None:
            rng = np.random.default_rng()
            tf_seed = int(rng.integers(0, 2**32 - 1, dtype=np.uint32))
            tf.keras.utils.set_random_seed(tf_seed)
        else:
            seed = int(base_seed + 1000 * sample_size + run)
            rng = np.random.default_rng(seed)
            tf.keras.utils.set_random_seed(seed)

        # -----------------------------
        # Sample subset
        # -----------------------------
        idx = rng.choice(len(X0), size=sample_size, replace=False)
        X = X0[idx].reshape(-1, 28, 28, 1).astype("float32") / 255.0
        y = to_categorical(y0[idx], num_classes=10)

        # -----------------------------
        # Train/test split
        # -----------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=None
        )

        # -----------------------------
        # Build/train/evaluate
        # -----------------------------
        model = build_model()

        start = time.time()
        history = model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=0,
        )
        end = time.time()

        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

        row = {
            "sample_size": sample_size,
            "run": run,
            "train_n": len(X_train),
            "test_n": len(X_test),
            "epochs": epochs,
            "batch_size": batch_size,
            "test_accuracy": float(test_acc),
            "test_loss": float(test_loss),
            "train_time_sec": float(end - start),
            "best_val_accuracy": float(max(history.history["val_accuracy"])),
            "final_val_accuracy": float(history.history["val_accuracy"][-1]),
        }
        rows.append(row)

        print(
            f"sample_size={sample_size}, run={run}, "
            f"test_acc={test_acc:.4f}, "
            f"best_val_acc={max(history.history['val_accuracy']):.4f}, "
            f"time={end - start:.2f}s"
        )

        # Cleanup to reduce VRAM/RAM pressure between runs
        del model, X, y, X_train, X_test, y_train, y_test, history
        tf.keras.backend.clear_session()
        gc.collect()

# -----------------------------
# 5) Save detailed results
# -----------------------------
df = pd.DataFrame(rows)
df.to_csv(out_csv, index=False)
print(f"\nSaved detailed results to: {out_csv}")

# -----------------------------
# 6) Print summary
# -----------------------------
summary = (
    df.groupby("sample_size")["test_accuracy"]
      .agg(["mean", "std", "min", "max", "count"])
      .reset_index()
)

print("\nSummary by sample size:")
print(summary.to_string(index=False))