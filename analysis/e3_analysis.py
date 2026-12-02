"""E3 analysis (reduced protocol, fixed 13 Nov 2026). Pairs: folds 0-1 of LFW and CPLFW (1,200 each); image A clean,
image B degraded. Threshold per model and dataset: FMR = 1e-3 on the clean pairs of folds 2-9 (never the E3 folds).
Per condition: TAR, FMR, failure to detect on B, correct-decision rate; odds ratio of a correct decision vs the
'clean_0' (q95 re-encode) condition with 95% pair-cluster bootstrap CIs (1,000 resamples, seed 0); TAR bootstrap band.
Writes /root/eval/lab/e3_results.json."""
import sys, json, glob, numpy as np
sys.path.insert(0, '/root/eval/scripts'); from metrics import threshold_for_fmr
LAB = '/root/eval/lab'
models = sys.argv[1].split(',') if len(sys.argv) > 1 else ['c1ssd', 'c1tiny', 'c2', 'r50']
M = json.load(open('/root/eval/e3/manifest.json'))

def c1(fn, key):
    D = {}
    for l in open(fn):
        r = json.loads(l); s = r.get(key) or {}; D[r['img']] = np.array(s['desc'], np.float32) if s.get('desc') else None
    return D
def emb(pattern, key):
    D = {}
    for fn in sorted(glob.glob(pattern)):
        z = np.load(fn); names, ok, E = z['names'], z['ok'], z[key]
        for i, n in enumerate(names): D[str(n)] = E[i] if ok[i] else None
    return D
def score(m, A, B):
    if A is None or B is None: return -np.inf
    return -float(np.linalg.norm(A - B)) if m.startswith('c1') else float(A @ B)

rng = np.random.default_rng(0); out = {}
for m in models:
    out[m] = {}
    for d in ['lfw', 'cplfw']:
        if m.startswith('c1'):
            clean = c1(f'{LAB}/fa_{d}.jsonl', m[2:]); deg = c1(f'{LAB}/fa_e3.jsonl', m[2:])
        elif m == 'c2tiny':
            clean = emb(f'{LAB}/emb_tiny/{d}.*.npz', 'mbf'); deg = emb(f'{LAB}/emb_tiny/e3.*.npz', 'mbf')
        else:
            k = 'mbf' if m == 'c2' else 'r50'; clean = emb(f'{LAB}/emb/{d}.*.npz', k); deg = emb(f'{LAB}/emb/e3.*.npz', k)
        P = json.load(open(f'/root/eval/out/pairs_{d}.json'))
        cal = [p for p in P if p[0] >= 2]; test = [p for p in P if p[0] in (0, 1)]
        cs = np.array([score(m, clean[a], clean[b]) for _, a, b, _ in cal]); cy = np.array([p[3] for p in cal])
        tau = threshold_for_fmr(cs, cy, 1e-3)
        y = np.array([p[3] for p in test]); n = len(test)
        conds = {}
        for e in M:
            if e['dataset'] == d: conds.setdefault((e['cond'], e['level']), {})[e['src']] = e['runner_path']
        base = None; res = {}
        for (c, lev), paths in sorted(conds.items(), key=lambda t: (t[0][0] != 'clean', t[0])):
            s = np.array([score(m, clean[a], deg[paths[b]]) for _, a, b, _ in test])
            acc = s >= tau; correct = acc == (y == 1); ftd = float(np.mean([deg[paths[b]] is None for _, _, b, _ in test]))
            if base is None: base = correct
            boots_or, boots_tar = [], []
            for _ in range(1000):
                i = rng.integers(0, n, n); g = y[i] == 1
                p1, p0 = correct[i].mean(), base[i].mean()
                boots_or.append((p1 / max(1 - p1, 1e-9)) / (p0 / max(1 - p0, 1e-9))); boots_tar.append(acc[i][g].mean())
            p1, p0 = correct.mean(), base.mean()
            res[f'{c}_{lev}'] = dict(cond=c, level=lev, tar=float(acc[y == 1].mean()), fmr=float(acc[y == 0].mean()), ftd_b=ftd,
                                     correct=float(p1), odds_ratio=float((p1 / max(1 - p1, 1e-9)) / (p0 / max(1 - p0, 1e-9))),
                                     or_ci=[float(np.percentile(boots_or, 2.5)), float(np.percentile(boots_or, 97.5))],
                                     tar_ci=[float(np.percentile(boots_tar, 2.5)), float(np.percentile(boots_tar, 97.5))])
        out[m][d] = dict(tau=float(tau), conditions=res)
        print(m, d, 'tau %.4f' % tau, ' '.join(f"{k}:{v['tar']:.3f}" for k, v in res.items()), flush=True)
json.dump(out, open(f'{LAB}/e3_results{"_" + "_".join(models) if len(models) < 4 else ""}.json', 'w'), indent=1)
