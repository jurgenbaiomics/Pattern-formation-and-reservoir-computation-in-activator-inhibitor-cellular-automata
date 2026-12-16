import nbformat as nbf
from pathlib import Path
p=Path(__file__).parent/'XMEM_R1_03_RESULTS_NOTEBOOK.ipynb'
nb=nbf.v4.new_notebook()
nb['metadata']['kernelspec']={'display_name':'Python 3 (ucl)','language':'python','name':'python3'}
nb['metadata']['language_info']={'name':'python'}
c=[]
c.append(nbf.v4.new_markdown_cell('''# XMEM–R1–03 · Fresh, paired complexity–memory experiment

**New evidence for Reviewer 1, Point 2.** This notebook opens the already-generated dataset and lets you examine the direct configuration-level DNOS/DPC–memory associations. It does **not** rerun the cellular automaton unless you explicitly execute the separate `fresh_xmem.py` script.

**Scope warning:** The new experiment uses the source CA equations and authentic X-bit codewords but **corrects the injector and uses a fixed input projection**. It is not a reconstruction of the submitted Figures 6–7. DNOS and DPC are computed on independent autonomous final patterns at the same parameter settings as the input-driven memory task.'''))
c.append(nbf.v4.new_code_cell('''from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Image

# Change to Path("RESULTS_WINDOWS") after running the Windows command.
OUT = Path("RESULTS_FULL")
if not OUT.exists():
    raise FileNotFoundError(f"Result directory not found: {OUT.resolve()}")

# Round-trip parsing matters: a DPC ratio can lie exactly on a 100-bin boundary.
summary = pd.read_csv(OUT / "configuration_results.csv", float_precision="round_trip")
correlations = pd.read_csv(OUT / "correlation_results.csv", float_precision="round_trip")
per_seed = pd.read_csv(OUT / "memory_per_seed.csv", float_precision="round_trip")
compression = pd.read_csv(OUT / "compression_per_pattern.csv", float_precision="round_trip")
assert len(summary) == 96 and len(per_seed) == 480 and len(compression) == 2304
display(summary[['family','tuning','geo_id','Ra','Ri','Wa','Wi','DNOS_p7',
                 'DNOS_bin100','DPC_three_codec','memory_accuracy','probe_accuracy']].head(8))'''))
c.append(nbf.v4.new_markdown_cell('''## The four prespecified comparisons

The primary association is **Spearman correlation after subtracting the mean within each tuning level**. The preferred exact permutation test shuffles the *whole geometry profile*, using the same geometry-label permutation across all six tuning values. This is stricter than treating 48 rows per family as independent. Holm adjustment covers all four primary comparisons.'''))
c.append(nbf.v4.new_code_cell('''primary = correlations[(correlations.outcome == "memory_accuracy") &
                       (correlations.metric.isin(["DNOS_p7","DPC_three_codec"]))]
columns = ['family','metric','spearman_marginal','spearman_within_tuning',
           'within_tuning_cluster_boot_ci95_low','within_tuning_cluster_boot_ci95_high',
           'p_exact_geometry_cluster_within_tuning','primary_holm_p_four_tests',
           'spearman_within_geometry','p_exact_tuning_cluster_within_geometry']
display(primary[columns].style.format(precision=4))'''))
c.append(nbf.v4.new_markdown_cell('''## Visual audit: matched observations

Each dot represents **one complete parameter configuration**, not one memory episode or one DPC pattern. Colours show the family-specific tuning parameter. Some points overlap exactly at DNOS/DPC = 1 and memory accuracy = 0.5.'''))
c.append(nbf.v4.new_code_cell('''for image in ['scatter_dnos_p7.png','scatter_dpc_three_codec.png',
              'immediate_vs_delayed.png','tuning_marginals.png']:
    print(image)
    display(Image(filename=str(OUT/image), width=900))'''))
c.append(nbf.v4.new_markdown_cell('''## Check the experimental unit and results by family

The immediate-bit task is a **positive control** for signal decodability, not evidence that previous bits survived distraction. The five memory seeds represent different **fixed input projections**; the same 32 binary words are used in each seed.'''))
c.append(nbf.v4.new_code_cell('''display(summary.groupby('family').agg(
    configurations=('config_id','size'),
    delayed_mean=('memory_accuracy','mean'),
    delayed_min=('memory_accuracy','min'),
    delayed_max=('memory_accuracy','max'),
    immediate_mean=('probe_accuracy','mean'),
    dnos_mean=('DNOS_p7','mean'),
    dpc_mean=('DPC_three_codec','mean'),
).style.format(precision=3))

print('A few high-scoring configurations (not selected on an independent test set):')
display(summary.sort_values('memory_accuracy',ascending=False)[
    ['config_id','family','tuning','Ra','Ri','Wa','Wi',
     'DNOS_p7','DPC_three_codec','memory_accuracy','memory_seed_sd']].head(10))'''))
c.append(nbf.v4.new_markdown_cell('''## Test whether correlation depends on the tuning direction

The sigmoid association is observable in both conditional comparisons. For logistic–step, the structural association is substantially weaker when **holding geometry fixed and varying λ**, which is why the result must not be described as a general monotone relationship between complexity and memory.'''))
c.append(nbf.v4.new_code_cell('''display(primary[['family','metric','spearman_within_tuning',
                 'p_exact_geometry_cluster_within_tuning',
                 'spearman_within_geometry',
                 'p_exact_tuning_cluster_within_geometry']]
        .style.format(precision=4))
print('The full ensemble-level DPC is computed over 24 independent patterns per configuration;')
print('its normalisation is global within each family and each compressor, as specified in PROTOCOL.json.')'''))
c.append(nbf.v4.new_markdown_cell('''## Reproduce the result from saved data, without running the CA

Run the separate verification script in the same directory. It reloads all saved arrays, recomputes every DNOS value, compressor ratio, fold readout and correlation, and emits `VERIFY_RECEIPT.json`. On a different OS, minor compression-library differences can change exact DPC bins; the packaged generated environment passed the audit.

```powershell
conda activate ucl
python verify_results.py --out RESULTS_FULL
```

To conduct a **new independent local simulation** (without overwriting the distributed results):

```powershell
python fresh_xmem.py --out RESULTS_WINDOWS --sources _original
python verify_results.py --out RESULTS_WINDOWS
```

These results address Reviewer 1's matched-measurement request under the new protocol only. They do not settle historical X-bit injector provenance, formal dynamical criticality, or MNIST controls.'''))
nb['cells']=c
p.write_text(nbf.writes(nb),encoding='utf-8')
print('wrote',p)
