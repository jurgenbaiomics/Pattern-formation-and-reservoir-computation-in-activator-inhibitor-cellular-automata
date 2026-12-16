"""Regenerate Figure 1 from the original activation-analysis notebook.

Source notebook (zero-based cell indices):
  5: continuous sigmoid, gains 1--5;
  25: corrected smooth fixed-target surrogate, x0=.3, lambda=.5,
      Theta=10, times .1,.5,1,2,3,4,5;
  16: hard-target relaxation, x0=.3, lambda=.1,.2,...,1.
The original cell 16 plotted after each update, starting with a loop
index of zero. Here t counts completed updates: 1 and 5, with t=0
shown separately. The original cell 24 has an extra lambda factor in
its endpoint expressions and is superseded by cell 25.

Requires NumPy and Matplotlib. Outputs are written to OUTPUT_DIR.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

# Change this directory as desired (e.g. your Young CA Model folder).
OUTPUT_DIR = Path.cwd()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
STEM = 'Figure_1_Activation_Functions'

x0 = 0.3
smooth_lam = 0.5
smooth_theta = 10.0
gains = [1, 2, 3, 4, 5]
smooth_times = [0.1, 0.5, 1, 2, 3, 4, 5]
lambdas = np.round(np.arange(1, 11) / 10, 1)
hard_times = (1, 5)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fixed_target(h, lam, t, initial=x0):
    """Exact state after t completed updates for a constant target h.
    Fractional t is used only for the sub-unity smooth interpolation.
    """
    return h + (initial - h) * (1.0 - lam) ** t


def smooth(B, t, lam=smooth_lam, theta=smooth_theta, initial=x0):
    """Eqs. (6)--(7): fixed-target endpoints, sigmoid interpolation."""
    low = fixed_target(0.0, lam, t, initial)
    high = fixed_target(1.0, lam, t, initial)
    return low + (high - low) * sigmoid(theta * B)


def hard_target(B, lam, t, initial=x0):
    """Eq. (8), holding the local balance fixed; H(0)=0."""
    if int(t) != t or t < 0:
        raise ValueError('Hard-target t must count completed integer updates.')
    h = (np.asarray(B) > 0).astype(float)
    return fixed_target(h, lam, int(t), initial)


# Verify the analytic expressions against the discrete recurrence.
probe_B = np.array([-0.5, -0.1, 0.0, 0.1, 0.5])
assert np.allclose(smooth(probe_B, 0), x0)
for lam in lambdas:
    state = np.full(probe_B.shape, x0)
    h = (probe_B > 0).astype(float)
    for t in range(6):
        np.testing.assert_allclose(state, hard_target(probe_B, lam, t), atol=1e-14)
        state = (1.0 - lam) * state + lam * h
assert hard_target(0, 1.0, 1) == 0
assert hard_target(0.1, 1.0, 1) == 1
assert np.isclose(fixed_target(0, .1, 5), .177147)
assert np.isclose(fixed_target(1, .1, 5), .586657)

# Print-sized typography: the figure is designed for a 6.5-inch text width.
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.5,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 8.8,
    'legend.title_fontsize': 9.0,
    'axes.linewidth': 0.65,
    'lines.linewidth': 1.65,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.facecolor': 'white',
    'axes.facecolor': 'white',
    'mathtext.fontset': 'dejavusans',
})

# A two-row arrangement avoids the extreme reduction of the old four-across
# composite. Original viridis colour ordering retained; the palest yellow
# is omitted for contrast on white paper.
fig = plt.figure(figsize=(6.5, 5.85), facecolor='white')
gs = fig.add_gridspec(2, 2, left=.115, right=.975, top=.936, bottom=.20,
                      wspace=.34, hspace=.56)
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axC1, axC5 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])


def style(ax, xlim, xticks, ylabel):
    ax.set(xlim=xlim, ylim=(-.045, 1.045), xticks=xticks,
           yticks=np.linspace(0, 1, 6), xlabel=r'Local balance $B$', ylabel=ylabel)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.grid(True, color='#cbd2d9', linewidth=.45, alpha=.55)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(length=3, width=.65, pad=3)


def heading(ax, letter, title):
    ax.set_title(title, loc='left', pad=8, fontsize=10.6, fontweight='medium')
    if letter:
        ax.text(-.23, 1.12, letter, transform=ax.transAxes, fontsize=13,
                weight='bold', ha='left', va='top')

# A: original continuous sigmoid, with manuscript gain notation.
B = np.linspace(-5, 5, 1201)
for theta, color in zip(gains, plt.cm.viridis(np.linspace(.04, .89, len(gains)))):
    axA.plot(B, sigmoid(theta * B), color=color, label=rf'$\Theta={theta}$')
style(axA, (-5, 5), [-4, -2, 0, 2, 4], r'Updated state $x(t+1)$')
heading(axA, 'A', 'Continuous sigmoid')
axA.legend(loc='upper left', frameon=False, labelspacing=.22, handlelength=1.8,
           borderaxespad=.3)

# B: use the notebook's corrected cell 25, not its earlier cell 24.
B = np.linspace(-4, 4, 1201)
axB.axhline(x0, color='0.4', lw=1.05, linestyle='--', label=r'$t=0$')
for t, color in zip(smooth_times, plt.cm.viridis(np.linspace(.04, .89, len(smooth_times)))):
    axB.plot(B, smooth(B, t), color=color, label=rf'$t={t:g}$')
style(axB, (-4, 4), [-4, -2, 0, 2, 4], r'Smoothed state $f(B,t)$')
heading(axB, 'B', 'Smooth relaxation')
axB.legend(loc='upper left', frameon=False, labelspacing=.15, handlelength=1.6,
           borderaxespad=.25, fontsize=8.4)
axB.text(.97, .07, r'$\lambda=0.5,\ \Theta=10$'+'\n'+r'$x_0=0.3$',
         ha='right', va='bottom', transform=axB.transAxes, fontsize=8.7)

# C: two exact branches. The two horizontal segments are deliberately not
# joined by a sloped line. At B=0, the defined value belongs to the low branch.
colors = plt.cm.viridis(np.linspace(.04, .89, len(lambdas)))
for ax, t in zip((axC1, axC5), hard_times):
    ax.axhline(x0, color='0.4', lw=1.05, linestyle='--', zorder=1)
    ax.axvline(0, color='0.55', lw=.8, linestyle=':', zorder=1)
    for lam, color in zip(lambdas, colors):
        low = fixed_target(0, lam, t)
        high = fixed_target(1, lam, t)
        ax.plot([-.5, 0], [low, low], color=color, solid_capstyle='butt')
        ax.plot([0, .5], [high, high], color=color, solid_capstyle='butt')
    style(ax, (-.5, .5), [-.4, -.2, 0, .2, .4], r'Cell state $x(t)$')
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
heading(axC1, 'C', r'Hard-target: $t=1$')
heading(axC5, '', r'Hard-target: $t=5$')

# A single shared legend for the two hard-target plots, ordered in columns.
handles = [Line2D([0], [0], color=c, lw=1.9, label=rf'$\lambda={lam:.1f}$')
           for lam, c in zip(lambdas, colors)]
# Legend's native order fills columns; reorder to read left-to-right by row.
order = [0, 5, 1, 6, 2, 7, 3, 8, 4, 9]
fig.legend([handles[i] for i in order], [handles[i].get_label() for i in order],
           loc='lower center', bbox_to_anchor=(.54, .037), ncol=5,
           frameon=False, handlelength=1.8, columnspacing=1.45,
           labelspacing=.32, borderaxespad=0)
fig.text(.54, .019, r'Panel C: dashed line = initial state $x_0=0.3$; at $B=0$, use the lower branch.',
         ha='center', va='center', fontsize=8.1, color='0.3')

# Do not use bbox_inches='tight': preserve the print-width geometry.
for extension in ('png', 'pdf'):
    fig.savefig(OUTPUT_DIR / f'{STEM}.{extension}', dpi=600 if extension == 'png' else 300)
print('Saved verified figure files to', OUTPUT_DIR)
plt.show()
