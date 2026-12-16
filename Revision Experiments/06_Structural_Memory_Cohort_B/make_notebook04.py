"""Generate a portable read-only Jupyter review notebook for R1-04."""
import nbformat as nbf
from pathlib import Path
r=Path(__file__).resolve().parent
cells=[
 nbf.v4.new_markdown_cell('# XMEM–R1–04 | Independent-seed confirmation of paired complexity and memory\n\n**Frozen 96 parameter configurations.** New random streams, 10 projection seeds per configuration, 24 autonomous terminal patterns per configuration. The original R1-03 CA/readout/statistical engine is unchanged. **Not a reproduction of historical Figures 6–7.**'),
 nbf.v4.new_code_cell('''from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
OUT = Path('RESULTS_PC') if Path('RESULTS_PC/R1_04_ANALYSIS_RECEIPT.json').exists() else Path('RESULTS_CONFIRM')
print('Viewing:', OUT.resolve())
assert (OUT/'R1_04_VERIFY_RECEIPT.json').exists()
assert (OUT/'R1_04_ANALYSIS_RECEIPT.json').exists()
'''),
 nbf.v4.new_markdown_cell('## 1. Independent verification and frozen experiment'),
 nbf.v4.new_code_cell('''import json
for fn in ('R1_04_PREDECLARED_DESIGN.json','R1_04_VERIFY_RECEIPT.json','R1_04_ANALYSIS_RECEIPT.json'):
    x=json.loads((OUT/fn).read_text(encoding='utf-8'))
    print(fn, ':', x.get('status','PRESPECIFIED'))
print('Frozen core:', json.loads((OUT/'R1_04_VERIFY_RECEIPT.json').read_text())['frozen_core_sha256'])
'''),
 nbf.v4.new_markdown_cell('## 2. Reference versus independent-seed effect sizes\n\nEffects are **within-tuning, configuration-level Spearman correlations**. Intervals are geometry-cluster bootstraps over only eight geometries; consider their width when interpreting the findings.'),
 nbf.v4.new_code_cell('''compare=pd.read_csv(OUT/'R1_04_PRIMARY_COMPARISON.csv')
display(compare[['family','metric','reference_within_tuning_rho','confirmation_within_tuning_rho',
                 'confirmation_cluster_ci95_low','confirmation_cluster_ci95_high',
                 'confirmation_holm_four_p','same_positive_direction']].round(4))
display(Image(filename=str(OUT/'R1_04_REPLICATION_WITH_CI.png')))
'''),
 nbf.v4.new_markdown_cell('## 3. New seed stability\n\nThese are *seed-specific effect sizes*, not independent configuration-level experiments or an additional p-value family.'),
 nbf.v4.new_code_cell('''stability=pd.read_csv(OUT/'R1_04_SEED_STABILITY.csv')
display(stability.groupby(['family','metric']).spearman_within_tuning.agg(['min','median','max']).round(4))
fig,ax=plt.subplots(figsize=(8,4))
for (fam,metric),g in stability.groupby(['family','metric']):
    ax.scatter([fam+' / '+metric]*len(g),g.spearman_within_tuning,label=fam+' '+metric)
ax.axhline(0,color='gray',ls='--')
ax.set_ylabel('Within-tuning Spearman rho, one memory mask seed at a time')
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()
'''),
 nbf.v4.new_markdown_cell('## 4. DPC normalisation and codec sensitivity\n\nThe **first row per family** is the frozen primary DPC definition. All other rows are descriptive sensitivity tests; do not select the version with the largest effect post hoc.'),
 nbf.v4.new_code_cell('''s=pd.read_csv(OUT/'R1_04_DPC_SENSITIVITY.csv')
display(s.pivot(index='variant',columns='family',values='spearman_within_tuning').round(3))
display(Image(filename=str(OUT/'R1_04_DPC_SENSITIVITY.png')))
'''),
 nbf.v4.new_markdown_cell('## 5. Joint resampling uncertainty\n\nThis resamples geometry profiles, shared mask seeds and shared autonomous initial-pattern indices while **keeping the fitted DPC normalisation ranges fixed**. It is a design-conditional robustness interval, not a claim of universal parameter-space uncertainty.'),
 nbf.v4.new_code_cell('''joint=pd.read_csv(OUT/'R1_04_HIERARCHICAL_INTERVALS.csv')
display(joint[['family','metric','joint_resample_ci95_low','joint_resample_ci95_high']].round(3))
'''),
 nbf.v4.new_markdown_cell('## 6. Full numerical record\n\nThe paired configuration table and raw arrays are in the same output directory. In particular, sigmoid gain and logistic–step relaxation show different within-geometry tuning behaviour.'),
 nbf.v4.new_code_cell('''summary=pd.read_csv(OUT/'configuration_results.csv')
display(summary[['config_id','family','tuning','geo_id','Ra','Ri','Wa','Wi','DNOS_p7','DPC_three_codec','memory_accuracy']].head(12).round(4))
print('Complete measured rows:',len(summary))
'''),
 nbf.v4.new_markdown_cell('## Reporting boundary\n\n**Replicated associations under a new corrected input protocol** do not validate original Figures 6/7, prove that structural complexity *causes* memory, or establish a universal capacity law. The experiment keeps the same 96 configurations and 32 task sequences as R1-03 while changing the random streams. See `R1_04_RESULTS_REPORT.md`.')]
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}})
nbf.write(nb,str(r/'R1_04_RESULTS_NOTEBOOK.ipynb'))
print('created',r/'R1_04_RESULTS_NOTEBOOK.ipynb')
