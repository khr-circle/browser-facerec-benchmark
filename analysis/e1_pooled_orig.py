"""Pooled TAR at FAR 1e-3 (E1) with LFW replaced by the original release, at the pre-specified detection threshold 0.5.
CALFW and CPLFW scores are rebuilt exactly as in e1_analysis.py; LFW scores come from e1_sweep_scores.npz.
Also recomputes the published pooled values (deep-funnelled LFW) as a check. Writes lab/e1_pooled_orig.json."""
import sys, json, glob, numpy as np
sys.path.insert(0, '/home/claude/rerun'); from metrics import *
LAB = '/home/claude/rerun/lab'; MODELS = ['c1ssd', 'c1tiny', 'c2', 'r50', 'c2tiny']

def load_desc(d):   # as in e1_analysis.py
    D = {m: {} for m in MODELS}
    for l in open(f'{LAB}/fa_{d}.jsonl'):
        r = json.loads(l)
        for m, k in [('c1ssd', 'ssd'), ('c1tiny', 'tiny')]:
            s = r.get(k) or {}; D[m][r['img']] = np.array(s['desc'], np.float32) if s.get('desc') else None
    for f in sorted(glob.glob(f'{LAB}/emb/{d}.*.npz')):
        z = np.load(f); names, ok, E = z['names'], z['ok'], {k: z[k] for k in ('mbf', 'r50')}
        for i, n in enumerate(names):
            for m, k in [('c2', 'mbf'), ('r50', 'r50')]: D[m][str(n)] = E[k][i] if ok[i] else None
    for f in sorted(glob.glob(f'{LAB}/emb_tiny/{d}.*.npz')):
        z = np.load(f); names, ok, E = z['names'], z['ok'], z['mbf']
        for i, n in enumerate(names): D['c2tiny'][str(n)] = E[i] if ok[i] else None
    return D

def scores(D, m, P):
    s = np.empty(len(P))
    for i, (_, a, b, _) in enumerate(P):
        A, B = D[m][a], D[m][b]
        s[i] = -np.inf if A is None or B is None else (-float(np.linalg.norm(A - B)) if m.startswith('c1') else float(A @ B))
    return s

Z = np.load(f'{LAB}/e1_sweep_scores.npz')
S, Y = {m: [] for m in MODELS}, []
for d in ['calfw', 'cplfw']:
    P = json.load(open(f'/home/claude/rerun/out/pairs_{d}.json')); D = load_desc(d); Y.append(np.array([p[3] for p in P]))
    for m in MODELS: S[m].append(scores(D, m, P))
yl = np.array([p[3] for p in json.load(open('/home/claude/rerun/out/pairs_lfw.json'))])
R = {}
for rel in ['lfw_orig', 'lfw_df']:
    y = np.concatenate([yl] + Y); R[rel] = {}
    for m in MODELS:
        s = np.concatenate([Z[f'{rel}|0.5|{m}']] + S[m])
        R[rel][m] = dict(tar_1e3=tar_at_far(s, y, 1e-3), tar_1e3_ci=bootstrap_ci(lambda a, b: tar_at_far(a, b, 1e-3), s, y, 1000, 2), auc=auc(s, y))
    print(rel, {m: round(v['tar_1e3'], 4) for m, v in R[rel].items()})
json.dump(R, open(f'{LAB}/e1_pooled_orig.json', 'w'), indent=1)
