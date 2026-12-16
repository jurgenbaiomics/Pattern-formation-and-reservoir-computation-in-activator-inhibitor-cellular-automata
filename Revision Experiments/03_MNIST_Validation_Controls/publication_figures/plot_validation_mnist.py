#!/usr/bin/env python3
"""Regenerate compact main-paper validated MNIST figures from frozen evidence CSVs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PLOT_LABELS = {
    'AI_NON_NESTED': 'Activator-inhibitor CA (non-nested)',
    'AI_NESTED': 'Activator-inhibitor CA (nested)',
    'LEAK': 'Leak only (independently selected)',
    'LINEAR': 'Linear-state CA + pooling',
    'RANDOM_CA': 'Generic nonlinear CA',
    'IDENTITY': 'Repeated-input identity',
    'RAW_LOGREG': 'Raw-pixel logistic regression',
    'RAW_MLP': 'Raw-pixel MLP',
    'RAW_CNN': 'LeNet-style CNN'
}
CTR_LABELS = {
    'LEAK_MATCHED': 'Leak-only dynamics',
    'LINEAR_MATCHED': 'Linear-state dynamics + pooling',
    'RANDOM_CA_MATCHED': 'Generic nonlinear CA'
}


def render(evidence: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(evidence / 'S1_VALIDATION_SELECTED_ACCURACY.csv')
    contrast = pd.read_csv(evidence / 'S2_PAIRED_CONTROL_EFFECTS.csv')
    paired = pd.read_csv(evidence / 'PAIRED_HELDOUT_DIFFERENCES.csv')
    assert len(summary) == 9 and len(contrast) == 3 and len(paired) == 15
    assert set(summary.group) == set(PLOT_LABELS) and set(contrast.comparison) == set(CTR_LABELS)
    assert paired.groupby('comparison')['run'].nunique().eq(5).all()
    # This is the frozen archived evidence. No new observations or inferences are created.
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'pdf.fonttype':42,
                         'axes.spines.top':False, 'axes.spines.right':False})
    ordered = list(PLOT_LABELS)
    rows = summary.set_index('group').loc[ordered]
    y = np.arange(len(ordered))[::-1]
    m = rows.mean_test_accuracy.to_numpy(dtype=float) * 100
    lo = rows.bootstrap_ci95_low.to_numpy(dtype=float) * 100
    hi = rows.bootstrap_ci95_high.to_numpy(dtype=float) * 100
    assert np.all(lo <= m) and np.all(m <= hi)
    fig, ax = plt.subplots(figsize=(10.5,5.5))
    for i, key in enumerate(ordered):
        color = '#276b9b' if key.startswith('AI_') else ('#c76b30' if key == 'RANDOM_CA' else '#555d66')
        ax.errorbar(m[i], y[i], xerr=np.array([[m[i]-lo[i]],[hi[i]-m[i]]]),
                    fmt='D', color=color, ecolor=color, elinewidth=2, capsize=3, markersize=6.8)
    ax.set_yticks(y, [PLOT_LABELS[k] for k in ordered])
    ax.set_xlim(38,98)
    ax.set_xlabel('Official MNIST held-out test accuracy (%)', fontsize=12)
    ax.grid(axis='x', alpha=.16)
    ax.tick_params(axis='both', labelsize=11)
    fig.text(.5,.015,'Diamonds: means across 5 seeded runs; intervals: descriptive 95% run bootstrap.',
             ha='center', fontsize=9.5)
    fig.subplots_adjust(left=.40,right=.98,bottom=.19,top=.97)
    fig.savefig(out/'Figure8_MNIST_Validation_Selected.png', dpi=300)
    fig.savefig(out/'Figure8_MNIST_Validation_Selected.pdf')
    plt.close(fig)
    ordered_c = list(CTR_LABELS)
    c = contrast.set_index('comparison').loc[ordered_c]
    yi = np.arange(len(ordered_c))[::-1]
    mean = c.mean_paired_delta_pp.to_numpy(float)
    low = c.bootstrap_ci95_low_pp.to_numpy(float)
    high = c.bootstrap_ci95_high_pp.to_numpy(float)
    assert np.all(low<=mean) and np.all(mean<=high)
    fig, ax = plt.subplots(figsize=(9.8,4.3))
    for i, k in enumerate(ordered_c):
        vals = (paired.loc[paired.comparison==k].sort_values('run').delta_accuracy.to_numpy(float)*100)
        # deterministic five-position jitter prevents perfect overlap of points
        jitter = np.array([-.10,-.05,0,.05,.10])
        ax.scatter(vals, yi[i]+jitter, s=23, alpha=.6, color='#7a9fb9', marker='o', zorder=2)
        ax.errorbar(mean[i], yi[i], xerr=np.array([[mean[i]-low[i]],[high[i]-mean[i]]]),
                    fmt='D', color='#205c87', ecolor='#205c87', linewidth=2, capsize=4, markersize=8, zorder=5)
    ax.axvline(0, ls='--', color='#888888', lw=1.2)
    ax.set_xlim(-12,58)
    ax.set_yticks(yi, [CTR_LABELS[k] for k in ordered_c])
    ax.set_ylim(-.55,2.55)
    ax.set_xlabel('Non-nested activator-inhibitor CA minus matched control (percentage points)', fontsize=11)
    ax.grid(axis='x', alpha=.16)
    fig.text(.5,.015,'Circles: paired runs; diamonds: 5-run means; intervals: descriptive 95% run bootstrap.',
             ha='center', fontsize=9.4)
    fig.subplots_adjust(left=.40, right=.98, bottom=.25, top=.95)
    fig.savefig(out/'Figure9_MNIST_Matched_Controls.png', dpi=300)
    fig.savefig(out/'Figure9_MNIST_Matched_Controls.pdf')
    plt.close(fig)
    print('PASS: regenerated main-paper MNIST plots from 9 model-family summaries and 15 paired differences')

if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--evidence', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a=ap.parse_args(); render(a.evidence,a.out)
