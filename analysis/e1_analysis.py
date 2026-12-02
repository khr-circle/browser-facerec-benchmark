"""E1 / E2 (end-to-end) / E5 / E6 analysis. Writes /root/eval/lab/e1_results.json.
Models: c1ssd, c1tiny (face-api.js descriptors, score = -L2), c2 (w600k_mbf), r50 (w600k_r50) (score = cosine),
C2/R50 on the same SSD detections, aligned from SSD 68-point landmarks (5 points) to the ArcFace template.
Failure to detect on either image -> score -inf (always rejected), pre-specified."""
import sys, json, glob, numpy as np
sys.path.insert(0, '/root/eval/scripts'); from metrics import *
DS = ['lfw', 'calfw', 'cplfw']; LAB = '/root/eval/lab'
MODELS = ['c1ssd', 'c1tiny', 'c2', 'r50', 'c2tiny']   # c2tiny: C2 aligned from Tiny detector + tiny 68-point landmarks
only = sys.argv[1].split(',') if len(sys.argv) > 1 else MODELS

def load_desc(d):
    D = {m: {} for m in MODELS}
    for l in open(f'{LAB}/fa_{d}.jsonl'):
        r = json.loads(l)
        for m, k in [('c1ssd', 'ssd'), ('c1tiny', 'tiny')]:
            s = r.get(k) or {}; D[m][r['img']] = np.array(s['desc'], np.float32) if s.get('desc') else None
    for f in sorted(glob.glob(f'{LAB}/emb/{d}.*.npz')):
        z = np.load(f); names, ok, E = z['names'], z['ok'], {k: z[k] for k in ('mbf', 'r50')}   # load each array once
        for i, n in enumerate(names):
            for m, k in [('c2', 'mbf'), ('r50', 'r50')]: D[m][str(n)] = E[k][i] if ok[i] else None
    for f in sorted(glob.glob(f'{LAB}/emb_tiny/{d}.*.npz')):
        z = np.load(f); names, ok, E = z['names'], z['ok'], z['mbf']
        for i, n in enumerate(names): D['c2tiny'][str(n)] = E[i] if ok[i] else None
    return D

def scores(D, m, P):
    s = np.empty(len(P))
    for i, (_, a, b, _) in enumerate(P):
        A, B = D[m].get(a, 'MISSING'), D[m].get(b, 'MISSING')
        assert not (isinstance(A, str) or isinstance(B, str)), f'{m}: no result for {a} or {b}'
        if A is None or B is None: s[i] = -np.inf
        else: s[i] = -float(np.linalg.norm(A - B)) if m.startswith('c1') else float(A @ B)
    return s

R = {'per_dataset': {}, 'pooled': {}, 'tests': []}; allS = {m: [] for m in only}; allY = []; allF = []; corr = {}
for d in DS:
    P = json.load(open(f'/root/eval/out/pairs_{d}.json')); y = np.array([p[3] for p in P]); f = np.array([p[0] for p in P])
    D = load_desc(d); imgs = sorted({p[1] for p in P} | {p[2] for p in P}); R['per_dataset'][d] = {}
    S = {}
    for m in only:
        s = scores(D, m, P); S[m] = s; allS[m].append(s)
        acc, sd, c = kfold_accuracy(s, y, f); corr[(d, m)] = c
        e6 = kfold_fmr_threshold(s, y, f, 1e-3)
        r = dict(n_pairs=len(P), ftd_images=int(sum(D[m][i] is None for i in imgs)), n_images=len(imgs),
                 pairs_with_ftd=int(np.isinf(s).sum()), acc=acc, acc_sd=sd, auc=auc(s, y), eer=eer(s, y),
                 tar_1e2=tar_at_far(s, y, 1e-2), tar_1e3=tar_at_far(s, y, 1e-3),
                 tar_1e3_ci=bootstrap_ci(lambda a, b: tar_at_far(a, b, 1e-3), s, y, 1000, 1),
                 e6_fmr=e6[0], e6_fmr_sd=e6[1], e6_fnmr=e6[2], e6_fnmr_sd=e6[3])
        if m.startswith('c1'):
            d6 = kfold_fmr_threshold(s, y, f, fixed=-0.6); r.update(e6_default06_fmr=d6[0], e6_default06_fnmr=d6[2])
        # secondary (not pre-specified, labelled as such): pairs where both faces were detected
        k = np.isfinite(s); r['both_detected'] = dict(n=int(k.sum()), acc=kfold_accuracy(s[k], y[k], f[k])[0], tar_1e3=tar_at_far(s[k], y[k], 1e-3))
        R['per_dataset'][d][m] = r; print(d, m, {q: (round(v, 4) if isinstance(v, float) else v) for q, v in r.items() if q not in ('both_detected',)}, flush=True)
    for a, b in [('c1ssd', 'c2'), ('c2', 'r50'), ('c1ssd', 'r50'), ('c1ssd', 'c1tiny'), ('c1tiny', 'c2tiny'), ('c2', 'c2tiny')]:
        if a in S and b in S:
            bb, cc, pm = mcnemar(corr[(d, a)], corr[(d, b)]); a1, a2, pd = delong(S[a], S[b], y)
            R['tests'] += [dict(dataset=d, a=a, b=b, test='McNemar', b_only=bb, c_only=cc, p=pm), dict(dataset=d, a=a, b=b, test='DeLong', auc_a=a1, auc_b=a2, p=pd)]
    allY.append(y); allF.append(f)
y = np.concatenate(allY); f = np.concatenate(allF)
for m in only:
    s = np.concatenate(allS[m])
    R['pooled'][m] = dict(tar_1e3=tar_at_far(s, y, 1e-3), tar_1e3_ci=bootstrap_ci(lambda a, b: tar_at_far(a, b, 1e-3), s, y, 1000, 2), auc=auc(s, y))
    print('pooled', m, R['pooled'][m], flush=True)
if R['tests']:
    adj = holm([t['p'] for t in R['tests']])
    for t, a in zip(R['tests'], adj): t['p_holm'] = float(a)
json.dump(R, open(f'{LAB}/e1_results{"_" + "_".join(only) if only != MODELS else ""}.json', 'w'), indent=1)
