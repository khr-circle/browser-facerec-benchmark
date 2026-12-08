"""E1 on LFW (original and deep-funnelled releases) across detection confidence thresholds 0.5 (pre-specified) to 0.1.
Same metrics and conventions as e1_analysis.py: a pair with an undetected face is always rejected (score -inf);
C1 score = -L2 distance, C2/R50 score = cosine; C2/R50 aligned from the picked face's 68-point landmarks.
Writes lab/e1_sweep.json."""
import sys, json, glob, numpy as np
sys.path.insert(0, '/home/claude/rerun'); from metrics import *
LAB = '/home/claude/rerun/lab'; TS = ['0.5', '0.4', '0.3', '0.2', '0.1']
MODELS = ['c1ssd', 'c1tiny', 'c2', 'r50', 'c2tiny']
DF = 'LFW_archive/lfw-deepfunneled/lfw-deepfunneled/'
REL = {'lfw_orig': 'lfw_orig_x/lfw/', 'lfw_df': DF}

def emb(name, det, nets):
    E = {k: {} for k in nets}
    for f in sorted(glob.glob(f'{LAB}/sweepemb/{name}_{det}.*.npz')):
        z = np.load(f); names, ok = z['names'], z['ok']; A = {k: z[k] for k in nets}
        for i, n in enumerate(names):
            for k in nets: E[k][str(n)] = A[k][i] if ok[i] else None
    return E

def load(name):
    """per threshold: {model: {image: descriptor or None}}, plus detection counts"""
    Es, Et = emb(name, 'ssd', ['mbf', 'r50']), emb(name, 'tiny', ['mbf'])
    D = {t: {m: {} for m in MODELS} for t in TS}; info = {t: {'ssd_ftd': 0, 'tiny_ftd': 0, 'ssd_multi': 0, 'ssd_pick_changed': 0, 'tiny_pick_changed': 0} for t in TS}; n = 0
    for f in sorted(glob.glob(f'{LAB}/sweep_{name}.*.jsonl')):
        for l in open(f):
            r = json.loads(l); img = r['img']; n += 1
            for t in TS:
                for det, c1, others in [('ssd', 'c1ssd', [('c2', Es['mbf']), ('r50', Es['r50'])]), ('tiny', 'c1tiny', [('c2tiny', Et['mbf'])])]:
                    S = r[det]; p = S['pick'][t]
                    if p < 0:
                        info[t][det + '_ftd'] += 1; D[t][c1][img] = None
                        for m, _ in others: D[t][m][img] = None
                        continue
                    if p != S['pick']['0.5'] and S['pick']['0.5'] >= 0: info[t][det + '_pick_changed'] += 1
                    D[t][c1][img] = np.array(S['dets'][p]['desc'], np.float32)
                    for m, E in others: D[t][m][img] = E[f'{img}|{det}|{p}']
    for t in TS: info[t]['images'] = n
    return D, info

def scores(Dm, P):
    s = np.empty(len(P))
    for i, (_, a, b, _) in enumerate(P):
        A, B = Dm[a], Dm[b]
        s[i] = -np.inf if A is None or B is None else (float(A @ B) if A.shape[0] == 512 else -float(np.linalg.norm(A - B)))
    return s

P0 = json.load(open('/home/claude/rerun/out/pairs_lfw.json'))
y = np.array([p[3] for p in P0]); folds = np.array([p[0] for p in P0])
R = {'thresholds': TS, 'datasets': {}}
SC = {}
for name, rel in REL.items():
    P = [[f, a.replace(DF, rel), b.replace(DF, rel), lab] for f, a, b, lab in P0]
    D, info = load(name); R['datasets'][name] = {'detection': info, 'metrics': {}}
    for t in TS:
        R['datasets'][name]['metrics'][t] = {}
        for m in MODELS:
            s = scores(D[t][m], P); SC[(name, t, m)] = s
            acc, sd, _ = kfold_accuracy(s, y, folds)
            R['datasets'][name]['metrics'][t][m] = dict(acc=acc, acc_sd=sd, tar_1e3=tar_at_far(s, y, 1e-3), tar_1e2=tar_at_far(s, y, 1e-2), auc=auc(s, y),
                                                        pairs_with_ftd=int(np.isinf(s).sum()),
                                                        tar_1e3_ci=bootstrap_ci(lambda a, b: tar_at_far(a, b, 1e-3), s, y, 1000, 1) if t in ('0.5', '0.3') else None)
        print(name, t, info[t], {m: round(R['datasets'][name]['metrics'][t][m]['tar_1e3'], 4) for m in MODELS}, flush=True)
# paired comparison at the pre-specified threshold: original vs deep-funnelled release (McNemar at each fold's best-accuracy threshold)
R['tests'] = []
for m in MODELS:
    _, _, ca = kfold_accuracy(SC[('lfw_orig', '0.5', m)], y, folds); _, _, cb = kfold_accuracy(SC[('lfw_df', '0.5', m)], y, folds)
    b_, c_, p = mcnemar(ca, cb); R['tests'].append(dict(model=m, a='lfw_orig', b='lfw_df', threshold='0.5', test='McNemar', b_only=b_, c_only=c_, p=p))
adj = holm([t['p'] for t in R['tests']])
for t, a in zip(R['tests'], adj): t['p_holm'] = float(a)
np.savez_compressed(f'{LAB}/e1_sweep_scores.npz', **{f'{n}|{t}|{m}': s for (n, t, m), s in SC.items()})
json.dump(R, open(f'{LAB}/e1_sweep.json', 'w'), indent=1)
print('tests', [(t['model'], t['b_only'], t['c_only'], round(t['p_holm'], 6)) for t in R['tests']])
