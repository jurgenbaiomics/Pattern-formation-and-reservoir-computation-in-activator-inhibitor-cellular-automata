# Paper code README

## Repository overview

This archive contains the source code used to generate the main computational results for the paper:

**Computational Dynamics of Turing Patterns: Information Processing and Complexity in Activator–Inhibitor Reservoirs**

The codebase is organised into three main parts:

- **`Turing CA/`**: C++ cores and Python notebooks for parameter sweeps of the pattern-forming cellular automaton and post hoc complexity analysis.
- **`RC X-bit memory test/`**: C++ reservoir implementations for the X-bit memory task and a notebook for aggregating/visualising the memory results.
- **`RC MNIST/`**: Python scripts for MNIST reservoir experiments and non-reservoir baseline benchmarks.

The archive is a research-code snapshot prepared for paper reproduction. It is not a packaged software release. Several scripts and notebooks still contain hard-coded local paths from the original development environment and may require path editing before use.

---

## Directory structure

```text
.
├── RC MNIST/
│   ├── mnist_lenet_benchmark.py
│   ├── mnist_logreg_mlp_baseline_.py
│   └── mnist_rc_ca_cuda_v1faithful_stable_protocolsafe.py
├── RC X-bit memory test/
│   ├── P4 Visualize Results ReYoungCA cpp V2.ipynb
│   ├── ReCALogTuringPStatesCore.cpp
│   └── ReCASigmoidTuringPStatesCore.cpp
└── Turing CA/
    ├── CALogTuringPStatesCore.cpp
    ├── CASigmoidTuringPStatesCore.cpp
    ├── P2 Visualize pattern diversity density plot young CA model cpp.ipynb
    └── P2 feature classification patterns compression visualisation cpp.ipynb
```

---

## Scientific components represented in this archive

### 1. Pattern-forming activator–inhibitor cellular automata
The `Turing CA/` directory contains the C++ simulation cores for the two update families studied in the paper:

- **`CASigmoidTuringPStatesCore.cpp`**: continuous sigmoid update rule.
- **`CALogTuringPStatesCore.cpp`**: logistic-step / hard-target relaxation update rule.

Both programs implement a two-dimensional lattice CA with:

- activator radius `Ra`
- inhibitor radius `Ri`
- activator weight `Wa`
- inhibitor weight `Wi`
- synchronous updates with periodic boundary conditions
- random initial seeding with probability `prob`

The sigmoid core updates each site using a logistic sigmoid of the local balance. The logistic-step core updates each site by relaxing it toward `0` or `1` depending on the sign of the local activator–inhibitor balance.

The two notebooks in this directory provide downstream analysis and visualisation of the saved sweep outputs, including complexity summaries and state-space plots.

### 2. Reservoir computing with the X-bit memory task
The `RC X-bit memory test/` directory contains two C++ reservoir implementations:

- **`ReCASigmoidTuringPStatesCore.cpp`**
- **`ReCALogTuringPStatesCore.cpp`**

These programs inject binary strings into the CA state, evolve the lattice for a fixed number of steps, and write state trajectories/results for subsequent memory-score analysis.

The notebook:

- **`P4 Visualize Results ReYoungCA cpp V2.ipynb`**

loads the exported results, aggregates weighted recall scores, and produces the summary plots used for the X-bit memory analysis.

### 3. Reservoir computing for MNIST classification
The `RC MNIST/` directory contains three Python scripts:

- **`mnist_rc_ca_cuda_v1faithful_stable_protocolsafe.py`**: main MNIST reservoir experiment using the logistic-step CA reservoir with CUDA-accelerated feature extraction in PyTorch.
- **`mnist_logreg_mlp_baseline_.py`**: baseline comparison using logistic regression and MLP classifiers on raw MNIST pixels.
- **`mnist_lenet_benchmark.py`**: CNN baseline using a compact LeNet-style TensorFlow/Keras model.

The MNIST reservoir script:

- downloads MNIST from OpenML,
- decomposes images into 8 bit-planes,
- embeds each bit-plane into a larger CA lattice,
- evolves the CA for multiple iterations,
- pools/concatenates the resulting spatiotemporal states into feature vectors,
- standardises features,
- trains a multinomial logistic-regression readout,
- and logs accuracy for sweeps over `Ra`, `Ri`, `Wa`, `Wi`, and `lambda_b`.

---

## Software requirements

### Core requirements
The code was developed around:

- **Python 3.10**
- **C++17**

### Python packages used in the scripts/notebooks
Depending on which part of the codebase you want to run, you may need the following packages:

- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `torch`
- `tensorflow`
- `keras`
- `scipy`
- `seaborn`
- `Pillow`

Additional standard-library modules used include `argparse`, `gc`, `os`, `random`, `time`, `gzip`, `lzma`, `zlib`, `pickle`, and `shutil`.

### C++ compilation
The C++ files are standalone simulation programs. The comments in the source files use commands of the form:

```bash
g++ -O2 -std=c++17 CASigmoidTuringPStatesCore.cpp -o CASigmoidTuringPStatesCore.exe
g++ -O2 -std=c++17 CALogTuringPStatesCore.cpp -o CALogTuringPStatesCore.exe

g++ -O2 -std=c++17 ReCASigmoidTuringPStatesCore.cpp -o ReCASigmoidTuringPStatesCore.exe
g++ -O2 -std=c++17 ReCALogTuringPStatesCore.cpp -o ReCALogTuringPStatesCore.exe
```

On Linux/macOS you may omit the `.exe` suffix. If your compiler requires explicit OpenMP linking for local modifications, add the appropriate compiler flag (for example `-fopenmp`), although the files in this archive themselves do not currently show explicit OpenMP pragmas.

---

## Recommended environment setup

### Python environment
A minimal Conda-style environment for the Python parts of the repository could be:

```bash
conda create -n ai_ca_paper python=3.10 -y
conda activate ai_ca_paper
pip install numpy pandas matplotlib scikit-learn scipy seaborn pillow
pip install torch torchvision torchaudio
pip install tensorflow keras
pip install jupyter
```

If you only want to run the MNIST baselines and not the CUDA reservoir experiment, PyTorch CUDA support is not required. If you only want to run the C++ pattern sweeps, none of the Python packages above are needed except for the post-processing notebooks.

### GPU notes
The script `mnist_rc_ca_cuda_v1faithful_stable_protocolsafe.py` is written to use `torch` on GPU when `--device cuda` is selected and CUDA is available. It includes explicit cache clearing and adaptive batch-size fallback logic to reduce out-of-memory failures during large sweeps.

The TensorFlow baseline script also attempts to enable GPU memory growth when a GPU is available.

---

## What each file does

### `Turing CA/CASigmoidTuringPStatesCore.cpp`
Runs exhaustive CA sweeps for the **sigmoid** update family.

Main features:
- random initial lattice with partial seeding probability `prob`
- sweep over a built-in list of sigmoid gains
- sweep over `Ra`, `Ri`, `Wa`, `Wi`
- writes final lattice states to per-parameter output files

Expected command pattern from the source header:

```bash
./CASigmoidTuringPStatesCore.exe 80 60 0.5
```

Interpreted as:
- lattice size `80`
- number of iterations `60`
- seed probability `0.5`

### `Turing CA/CALogTuringPStatesCore.cpp`
Runs exhaustive CA sweeps for the **logistic-step** update family.

Main features:
- same lattice/seeding logic as the sigmoid version
- built-in list of logistic-step relaxation rates
- sweep over `Ra`, `Ri`, `Wa`, `Wi`
- writes final lattice states to per-parameter output files

Expected command pattern from the source header:

```bash
./CALogTuringPStatesCore.exe 80 30 0.5
```

### `Turing CA/P2 Visualize pattern diversity density plot young CA model cpp.ipynb`
Legacy post-processing notebook for loading saved pattern outputs and analysing/visualising diversity-density maps. It assumes results have already been computed and stored on disk.

### `Turing CA/P2 feature classification patterns compression visualisation cpp.ipynb`
Legacy notebook for loading precomputed complexity summaries and generating tuning/state-space visualisations such as DNOS/DPC plots.

### `RC X-bit memory test/ReCASigmoidTuringPStatesCore.cpp`
Sigmoid-based CA reservoir for the X-bit memory task.

The program:
- reads symbolic input strings from a text file,
- injects them into the CA lattice,
- evolves the sigmoid CA reservoir,
- writes per-step states/results to output files.

The header comment suggests a command style such as:

```bash
./ReCASigmoidTuringPStatesCore.exe 30 2 0.4 60 1 1 %%l %%a %%i %%w %%v
```

The exact argument semantics follow the code and calling scripts used in the original workflow; this is research code rather than a polished CLI.

### `RC X-bit memory test/ReCALogTuringPStatesCore.cpp`
Logistic-step CA reservoir for the X-bit memory task. Its structure parallels the sigmoid version, but updates the lattice using the hard-target relaxation rule.

### `RC X-bit memory test/P4 Visualize Results ReYoungCA cpp V2.ipynb`
Notebook for loading X-bit result files into pandas, averaging performance by source geometry and tuning parameter, and generating the summary figures used in the paper.

### `RC MNIST/mnist_rc_ca_cuda_v1faithful_stable_protocolsafe.py`
Main script for the MNIST CA reservoir experiments.

Key implementation details:
- downloads MNIST via `fetch_openml`
- converts images to 8 bit-planes
- embeds bit-planes into an `Ld x Ld` lattice
- evolves the lattice for `iterations` steps using the logistic-step rule
- optionally applies max-pooling after each iteration
- trains a multinomial logistic-regression readout
- writes CSV output by run and by `lambda_b`

Important command-line arguments include:

```text
--iterations
--Ld
--rep
--pool-at-each-iter / --no-pool
--pool-size
--sample-size
--test-frac
--n-runs
--seed
--lb-min --lb-max --lb-step
--dense-near-one
--Ra-min --Ra-max
--Ri-min --Ri-max
--Wa-min --Wa-max --Wa-step
--Wi-min --Wi-max --Wi-step
--lambda-only
--Ra --Ri --Wa --Wi
--device
--batch-size
--min-batch-size
--gc-every
--clear-cache-each-batch
--verbose-oom
--out
--resume
```

A typical full-sweep example is:

```bash
python mnist_rc_ca_cuda_v1faithful_stable_protocolsafe.py \
  --device cuda \
  --sample-size 200 \
  --n-runs 5 \
  --iterations 5 \
  --Ld 28 \
  --rep 1 \
  --pool-size 2 \
  --lb-min 0.10 --lb-max 1.55 --lb-step 0.05 \
  --Ra-min 1 --Ra-max 4 \
  --Ri-min 2 --Ri-max 5 \
  --Wa-min 0.1 --Wa-max 0.3 --Wa-step 0.1 \
  --Wi-min 0.6 --Wi-max 1.0 --Wi-step 0.1 \
  --out MNIST_Re2D_data_gpu/out/results_gpu.csv
```

A reduced `lambda-only` run at fixed spatial parameters is:

```bash
python mnist_rc_ca_cuda_v1faithful_stable_protocolsafe.py \
  --device cuda \
  --sample-size 200 \
  --lambda-only \
  --Ra 3 --Ri 5 --Wa 0.2 --Wi 0.8 \
  --out MNIST_Re2D_data_gpu/out/results_gpu.csv
```

### `RC MNIST/mnist_logreg_mlp_baseline_.py`
Benchmark script comparing raw-pixel:
- multinomial logistic regression
- MLP classifier

Default sample sizes are `[200, 500, 1000, 2000]`, with `5` runs per sample size. Results are written to:

```text
mnist_logreg_mlp_baseline_samples_200_500_1000_2000.csv
```

Run with:

```bash
python mnist_logreg_mlp_baseline_.py
```

### `RC MNIST/mnist_lenet_benchmark.py`
Benchmark script for a compact LeNet-style CNN on MNIST.

The current file contains:
- a default `sample_sizes = [1000, 2000]`
- a commented-out line for `[200, 500, 1000, 2000]`

If you want all four sample sizes, edit the script accordingly before running.

Run with:

```bash
python mnist_lenet_benchmark.py
```

---

## Expected outputs

Depending on which workflow you run, outputs may include:

- plain-text state files from the C++ sweep programs
- CSV summaries of CA sweep results
- CSV files of MNIST accuracies by run and hyperparameter setting
- figures generated interactively from the notebooks

The codebase does **not** currently provide a single unified output directory convention across all subprojects. Instead, each script/program writes to locations hard-coded in the original workflow or specified by a command-line argument.

---

## Reproducing the main parts of the paper

### A. Pattern-formation sweeps and complexity analysis
1. Compile the relevant C++ core:
   - `CASigmoidTuringPStatesCore.cpp`
   - `CALogTuringPStatesCore.cpp`
2. Run the executable with the desired lattice size, number of iterations, and seeding probability.
3. Update the notebook paths to point to your local output directories.
4. Run the notebooks in `Turing CA/` to compute/plot DNOS, DPC, and state-space summaries.

### B. X-bit memory experiments
1. Compile the reservoir C++ core you need:
   - `ReCASigmoidTuringPStatesCore.cpp`
   - `ReCALogTuringPStatesCore.cpp`
2. Prepare the symbolic input file expected by the code.
3. Run the program over the desired parameter settings.
4. Use `P4 Visualize Results ReYoungCA cpp V2.ipynb` to aggregate and plot the memory results.

### C. MNIST reservoir experiments
1. Install Python dependencies, including PyTorch.
2. Run `mnist_rc_ca_cuda_v1faithful_stable_protocolsafe.py` for each sample size of interest.
3. Aggregate the logged CSV outputs to construct the curves and contour summaries shown in the paper.
4. Run the baseline scripts for logistic-regression, MLP, and LeNet comparisons.

---

## Important caveats

1. **Hard-coded paths**
   Several notebooks and C++ programs still reference paths such as:
   - `C:/UCL Research/...`
   - `F:\Param_LogTuringP_60`
   - similar machine-specific output folders

   These must be edited before running the code on a new system.

2. **Research-code state**
   This archive preserves the working code used for the paper. It is not yet refactored into a portable package or workflow manager.

3. **No unified configuration file**
   Parameter grids are often embedded directly in source code or passed via command-line arguments.

4. **Legacy notebook assumptions**
   The notebooks assume that intermediate results such as `folder_arr.npy`, `feature_vecs_gzip.npy`, `num_clusters*.txt`, and similar files already exist.

5. **Potential platform dependence**
   The original code was developed with Windows-style file paths in several places. Some adaptation may be needed on Linux/macOS.

---

## Suggested citation

If you use this code, please cite the associated paper and, where appropriate, the archived code/data DOI.

Example placeholder:

```text
Riedel J, Barnes CP, Zaikin A. Computational Dynamics of Turing Patterns: Information Processing and Complexity in Activator–Inhibitor Reservoirs. [Journal / preprint details].
```

---

## Contact

For questions about the code or reproduction of the results, please contact the corresponding author listed in the manuscript.

