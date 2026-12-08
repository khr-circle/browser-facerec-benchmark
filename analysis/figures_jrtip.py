"""Figures 2 and 3 of the submitted manuscript (PDF and PNG, Liberation Sans ~ Arial), from the results/ JSON files."""
import json, math, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = 'results'; OUT = 'figures'   # run from the repository root; writes PDF and PNG
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica'], 'font.size': 8,
    'pdf.fonttype': 42, 'axes.edgecolor': '#8a8984', 'axes.linewidth': 0.6, 'xtick.color': '#52514e', 'ytick.color': '#52514e',
    'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.5, 'legend.frameon': False, 'savefig.facecolor': 'white'})
P = {'c2tiny': ('C2 + Tiny (selected)', '#2a78d6', '-', 'o', 2.0), 'c2': ('C2 + SSD', '#eb6834', '-', 's', 1.3),
     'c1tiny': ('C1 + Tiny', '#1baf7a', '--', '^', 1.3), 'c1ssd': ('C1 + SSD', '#eda100', '--', 'D', 1.3),
     'r50': ('ResNet-50 server ref. (SSD)', '#52514e', ':', 'v', 1.3)}
mm = 1 / 25.4
E1 = json.load(open(f'{R}/e1_results.json'))
# ---------- Fig 2: real-time deadline analysis ----------
PH = [('symphony_z30_v12', 'Symphony\nZ30\n(budget)'), ('redmi_note12', 'Redmi\nNote 12\n(lower mid)'), ('honor_x9b', 'Honor\nX9b\n(mid)'), ('iphone14pro', 'iPhone\n14 Pro\n(upper)')]
def stages(f):
    J = json.load(open(f'{R}/phones/{f}.json')); b = [x for x in J['backends'] if x['backend'] == 'webgl'][0]
    return {k: v['median'] for k, v in b['stages'].items()}
def pipe(st, k):
    lmt = st.get('landmarks68_tiny', st['landmarks68']); lb = 'landmarks68_tiny' not in st and 'tiny' in k
    det = st['tiny_detect_416'] if 'tiny' in k else st['ssd_detect_640x480']
    lm = lmt if 'tiny' in k else st['landmarks68']
    face = lm + (st['c2_align_112'] + st['c2_descriptor'] if k.startswith('c2') else st['c1_descriptor'])
    return det, face, lb
fig, ax = plt.subplots(1, 2, figsize=(174 * mm, 62 * mm), gridspec_kw={'width_ratios': [1, 1.25]})
st = stages('symphony_z30_v12'); a = ax[0]
for k in ['c2tiny', 'c2', 'c1tiny', 'c1ssd']:
    d, f, _ = pipe(st, k); t = (d + f) / 1000; p = E1['pooled'][k]; lab, c, ls, mk, w = P[k]
    a.errorbar(t, 100 * p['tar_1e3'], yerr=[[100 * (p['tar_1e3'] - p['tar_1e3_ci'][0])], [100 * (p['tar_1e3_ci'][1] - p['tar_1e3'])]],
               fmt=mk, color=c, ms=6 if k == 'c2tiny' else 5, capsize=2, lw=1, label=lab)
a.axhline(100 * E1['pooled']['r50']['tar_1e3'], color='#52514e', ls=':', lw=1); a.text(0.62, 100 * E1['pooled']['r50']['tar_1e3'] + 1.5, 'server reference (ResNet-50)', fontsize=8, color='#52514e')
a.axvline(2.0, color='#e34948', ls='--', lw=1); a.text(1.96, 6, '2 s deadline', color='#0b0b0b', fontsize=8, ha='right')
a.set_xlim(0.6, 2.5); a.set_ylim(0, 80); a.set_xlabel('Median time per face on the budget phone (s)'); a.set_ylabel('Pooled TAR at FAR = 10$^{-3}$ (%)')
a.set_title('(a) Accuracy against latency, Symphony Z30', fontsize=8, loc='left'); a.legend(fontsize=8, loc='center left', bbox_to_anchor=(0.2, 0.42))
b = ax[1]; bw = 0.19; ks = ['c2tiny', 'c2', 'c1tiny', 'c1ssd']
for j, k in enumerate(ks):
    lab, c, ls, mk, w = P[k]
    for i, (f, n) in enumerate(PH):
        d, fc, lb = pipe(stages(f), k); nmax = max(0, math.floor((2000 - d) / fc)); x = i + (j - 1.5) * bw
        b.bar(x, nmax, bw * 0.92, color='white' if lb else c, edgecolor=c, hatch='////' if lb else None, lw=0.7, label=lab if i == 0 else None)
        b.text(x, nmax * 1.08 + 0.15, str(nmax), ha='center', va='bottom', fontsize=8, color='#52514e')
b.set_yscale('symlog', linthresh=5); b.set_ylim(0, 600); b.set_yticks([0, 1, 2, 3, 5, 10, 20, 50, 100]); b.set_yticklabels(['0', '1', '2', '3', '5', '10', '20', '50', '100'])
b.set_xticks(range(4)); b.set_xticklabels([n for _, n in PH], fontsize=8); b.grid(axis='x', visible=False)
b.set_ylabel('Faces processed within 2 s'); b.set_title('(b) Estimated faces per photograph within the deadline', fontsize=8, loc='left')
b.legend(fontsize=8, ncol=2, loc='upper left', frameon=False)
fig.tight_layout(); fig.savefig(f'{OUT}/fig2_realtime.pdf'); fig.savefig(f'{OUT}/fig2_realtime.png', dpi=200); plt.close(fig)
# ---------- Fig 3: E3 degradation (LFW) ----------
E3 = json.load(open(f'{R}/e3_results.json')); E3.update(json.load(open(f'{R}/e3_results_c2tiny.json')))
panels = [('gblur', 'Gaussian blur σ (px)'), ('mblur', 'Motion blur length (px)'), ('down', 'Face width (px)'), ('jpeg', 'JPEG quality'),
          ('gamma', 'Darkening γ'), ('noise', 'Noise σ (0–255)'), ('occl', 'Face area covered (%)')]
fig, axs = plt.subplots(2, 4, figsize=(174 * mm, 82 * mm), sharey=True); axs = axs.ravel()
for i, (cond, xl) in enumerate(panels):
    a = axs[i]
    for k in ['c2tiny', 'c2', 'c1tiny', 'c1ssd', 'r50']:
        C = E3[k]['lfw']['conditions']; base = C['clean_0']['tar']
        lv = sorted({v['level'] for v in C.values() if v['cond'] == cond})
        if cond in ('gblur', 'mblur', 'noise', 'occl'): xs, ys = [0] + lv, [base] + [C[f'{cond}_{v}']['tar'] for v in lv]
        elif cond == 'gamma': xs, ys = [1.0] + lv, [base] + [C[f'{cond}_{v}']['tar'] for v in lv]
        else: xs, ys = lv, [C[f'{cond}_{v}']['tar'] for v in lv]
        lab, c, ls, mk, w = P[k]; a.plot(xs, [100 * y for y in ys], color=c, ls=ls, lw=w, marker=mk, ms=2.6, label=lab)
    if cond in ('jpeg', 'down'): a.invert_xaxis()
    a.set_xlabel(xl, fontsize=8); a.set_ylim(0, 90)
for a in (axs[0], axs[4]): a.set_ylabel('TAR (%)')
axs[7].axis('off'); h, l = axs[0].get_legend_handles_labels(); axs[7].legend(h, l, loc='center', fontsize=8)
fig.tight_layout(); fig.savefig(f'{OUT}/fig3_degradation.pdf'); fig.savefig(f'{OUT}/fig3_degradation.png', dpi=200); plt.close(fig)
print('ok')
