"""Figures 2-4 for the manuscript (300 dpi PNG, print/light theme). Colours: reference categorical palette, fixed per
pipeline; the server reference is a neutral grey dashed line. Identity is also carried by line style / marker + legend."""
import sys, json, glob, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/root/eval/scripts'); from metrics import roc
LAB = '/root/eval/lab'; OUT = '/home/claude/figs'; import os; os.makedirs(OUT, exist_ok=True)
P = {  # entity -> (label, colour, linestyle, marker, width)
 'c2tiny': ('C2 + Tiny (selected)', '#2a78d6', '-', 'o', 2.4),
 'c2':     ('C2 + SSD', '#eb6834', '-', 's', 1.6),
 'c1tiny': ('C1 + Tiny', '#1baf7a', '--', '^', 1.6),
 'c1ssd':  ('C1 + SSD', '#eda100', '--', 'D', 1.6),
 'r50':    ('ResNet-50 server ref. (SSD)', '#52514e', ':', 'v', 1.6)}
ORDER = ['c2tiny', 'c2', 'c1tiny', 'c1ssd', 'r50']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': '#8a8984', 'axes.linewidth': 0.6,
                     'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.labelcolor': '#0b0b0b', 'axes.grid': True,
                     'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'legend.frameon': False, 'savefig.facecolor': 'white'})

# ---------- Figure 2: ROC (E1) ----------
exec(open('/root/eval/scripts/e1_analysis.py').read().split("R = {'per_dataset'")[0].replace("only = sys.argv[1].split(',') if len(sys.argv) > 1 else MODELS", "only = MODELS"))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
for j, d in enumerate(['lfw', 'calfw', 'cplfw']):
    Pp = json.load(open(f'/root/eval/out/pairs_{d}.json')); y = np.array([p[3] for p in Pp]); D = load_desc(d)
    for m in ORDER:
        s = scores(D, m, Pp); fpr, tpr, _ = roc(s, y); k = fpr > 0
        lab, c, ls, mk, w = P[m]; ax[j].plot(fpr[k], tpr[k], color=c, ls=ls, lw=w, label=lab)
    ax[j].set_xscale('log'); ax[j].set_xlim(1e-3, 1); ax[j].set_ylim(0, 1); ax[j].axvline(1e-3, color='#8a8984', lw=0.6)
    ax[j].set_title(d.upper(), fontsize=9, loc='left', color='#0b0b0b'); ax[j].set_xlabel('False accept rate (log)')
ax[0].set_ylabel('True accept rate')
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f'{OUT}/fig2_roc.png', dpi=300); plt.close(fig)

# ---------- Figure 3: E3 degradation (LFW) ----------
R = json.load(open(f'{LAB}/e3_results.json')); R.update(json.load(open(f'{LAB}/e3_results_c2tiny.json')))
panels = [('gblur', 'Gaussian blur σ (px)'), ('mblur', 'Motion blur length (px)'), ('down', 'Face width (px)'), ('jpeg', 'JPEG quality'),
          ('gamma', 'Darkening γ'), ('noise', 'Noise σ (0–255)'), ('occl', 'Face area covered (%)')]
fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.1), sharey=True); axs = axs.ravel()
for i, (cond, xl) in enumerate(panels):
    a = axs[i]
    for m in ORDER:
        C = R[m]['lfw']['conditions']; base = C['clean_0']['tar']
        lv = sorted({v['level'] for v in C.values() if v['cond'] == cond}); xs = ([0] if cond in ('gblur', 'mblur', 'noise', 'occl') else []) + lv
        if cond == 'gamma': xs = [1.0] + lv
        ys = ([base] if xs[0] in (0, 1.0) and cond != 'down' and cond != 'jpeg' else []) + [C[f'{cond}_{v}']['tar'] for v in lv]
        lab, c, ls, mk, w = P[m]; a.plot(xs, ys, color=c, ls=ls, lw=w, marker=mk, ms=3.2, label=lab)
    if cond == 'jpeg': a.invert_xaxis()
    if cond == 'down': a.invert_xaxis()
    a.set_xlabel(xl, fontsize=8); a.set_ylim(0, 0.9)
for a in (axs[0], axs[4]): a.set_ylabel('TAR at clean-image τ')
axs[7].axis('off'); h, l = axs[0].get_legend_handles_labels(); axs[7].legend(h, l, loc='center', fontsize=7.5)
fig.tight_layout(); fig.savefig(f'{OUT}/fig3_degradation.png', dpi=300); plt.close(fig)

# ---------- Figure 4: E7 per-face latency on phones ----------
PH = [('symphony_z30_v12', 'Symphony Z30\n(budget, 2 GB)'), ('redmi_note12', 'Redmi Note 12\n(lower mid-range)'),
      ('honor_x9b', 'Honor X9b\n(mid-range)'), ('iphone14pro', 'iPhone 14 Pro\n(upper)')]
pipes = [('c2_tiny', 'c2tiny'), ('c2_ssd', 'c2'), ('c1_tiny', 'c1tiny'), ('c1_ssd', 'c1ssd')]
fig, a = plt.subplots(figsize=(7.2, 2.8)); bw = 0.19
for k, (key, ent) in enumerate(pipes):
    vals = []
    for f, _ in PH:
        J = json.load(open(f'{LAB}/e7/{f}.json')); b = [x for x in J['backends'] if x['backend'] == 'webgl'][0]['per_face_ms']
        st = {q: v['median'] for q, v in [x for x in J['backends'] if x['backend'] == 'webgl'][0]['stages'].items()}
        if 'landmarks68_tiny' not in st and key in ('c2_tiny', 'c1_tiny'):
            # page v1.1 timed only the full landmark network: Tiny pipelines shown as an upper bound (hatched)
            ub = st['tiny_detect_416'] + st['landmarks68'] + (st['c2_align_112'] + st['c2_descriptor'] if key == 'c2_tiny' else st['c1_descriptor'])
            vals.append((ub / 1000, True))
        else: vals.append((b[key] / 1000, False))
    x = np.arange(len(PH)) + (k - 1.5) * bw
    lab, c, ls, mk, w = P[ent]
    for xi, (v, u) in zip(x, vals):
        a.bar(xi, v, bw * 0.92, color='white' if u else c, edgecolor=c, hatch='////' if u else None, linewidth=0.8, label=lab if xi == x[0] else None)
    vals = [v for v, u in vals]
    for xi, v in zip(x, vals):
        if not np.isnan(v): a.text(xi, v + 0.04, f'{v:.2f}', ha='center', va='bottom', fontsize=6.3, color='#52514e')
a.axhline(2.0, color='#e34948', lw=1, ls='--'); a.text(3.62, 2.03, '2 s limit', color='#0b0b0b', fontsize=7.5, ha='right', va='bottom')
a.set_xticks(range(len(PH))); a.set_xticklabels([p[1] for p in PH], fontsize=7.5); a.set_ylabel('Median time per face (s)')
a.set_ylim(0, 2.6); a.grid(axis='x', visible=False)
a.text(0.0, -0.33, 'Hatched: upper bound (full 68-point landmark network timed instead of the tiny one; page version 1.1).', transform=a.transAxes, fontsize=6.8, color='#52514e'); a.legend(ncol=4, fontsize=7.5, loc='upper right', bbox_to_anchor=(1, 1.16))
fig.tight_layout(); fig.savefig(f'{OUT}/fig4_phone_latency.png', dpi=300); plt.close(fig)
print('done')
