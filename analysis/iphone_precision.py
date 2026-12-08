"""How far the iPhone's descriptors were from the reference, and what descriptor deviations of that size would do to LFW accuracy.
1) For each face found on the iPhone in pass 3 of the photograph tests, match it to the nearest reference face of the same photograph
   (first 8 descriptor values, 4 dp), using only photographs where the iPhone found the same number of faces as the reference, and estimate 1 - cosine to the reference as 512 * mean(diff^2) / 2 (estimator_check.py on 217 LFW faces,
   float32 vs half-float WebGL: median 0.00071 estimated vs 0.00078 from all 512 values; per-face correlation 0.58).
2) Sensitivity: add isotropic Gaussian noise of the iPhone's per-element size to every LFW descriptor of E1 (independently for the two
   images of a pair), renormalise, and recompute TAR at FAR 1e-3 and accuracy over the 6,000 LFW pairs; 20 repetitions."""
import sys, json, glob, numpy as np
sys.path.insert(0, '/home/claude/rerun'); from metrics import tar_at_far, kfold_accuracy
D = '/home/claude/jrtip/checks/phone_e7v2/'
I = json.loads(open(D + 'iphone.json').read()); ref = json.load(open(D + 'headless_ref.json'))
res = {}
for key, det in [('test2', 'tiny'), ('test3', 'ssd')]:
    rd = {x[0]: x[1] for x in ref[det + '_desc8']}; rn = {x[0]: len(x[1]) for x in ref[det + '_desc8']}; dev = []
    for r in I[key]['runs']:
        if r['pass'] != 3 or r['n'] != rn[r['photo']]: continue   # only photographs where the iPhone found the same number of faces
        R = [np.array(v) for v in rd[r['photo']]]
        for v in r['desc8']:
            if not R: break
            v = np.array(v); j = int(np.argmin([np.abs(v - w).max() for w in R])); dev.append(float(np.mean((v - R[j]) ** 2)))
    dev = np.array(dev); res[det] = dict(faces=len(dev), one_minus_cos_median=float(np.median(512 * dev / 2)), one_minus_cos_p90=float(np.percentile(512 * dev / 2, 90)), elem_sd_median=float(np.sqrt(np.median(dev))))
    print(det, res[det])
# LFW sensitivity with E1 descriptors (deep-funnelled release, threshold 0.5)
LAB = '/home/claude/rerun/lab'
P0 = json.load(open('/home/claude/rerun/out/pairs_lfw.json')); y = np.array([p[3] for p in P0]); folds = np.array([p[0] for p in P0])
def load(det):
    E = {}
    for f in sorted(glob.glob(f'{LAB}/sweepemb/lfw_df_{det}.*.npz')):
        z = np.load(f); names, ok, mbf = z['names'], z['ok'], np.array(z['mbf'])   # read each array once
        for i, n in enumerate(names): E[str(n)] = mbf[i] if ok[i] else None
    pick = {}
    for f in sorted(glob.glob(f'{LAB}/sweep_lfw_df.*.jsonl')):
        for l in open(f):
            r = json.loads(l); p = r[det]['pick']['0.5']; pick[r['img']] = None if p < 0 else E[f"{r['img']}|{det}|{p}"]
    return pick
rng = np.random.default_rng(7)
for det, model in [('tiny', 'C2 + Tiny (selected)'), ('ssd', 'C2 + SSD')]:
    Dm = load(det); names = sorted(Dm); idx = {n: i for i, n in enumerate(names)}
    X = np.stack([Dm[n] if Dm[n] is not None else np.zeros(512, np.float32) for n in names]); ok = np.array([Dm[n] is not None for n in names])
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    a = np.array([idx[p[1]] for p in P0]); b = np.array([idx[p[2]] for p in P0]); both = ok[a] & ok[b]
    def score(XA, XB):
        s = np.full(len(P0), -np.inf); s[both] = np.sum(XA[a[both]] * XB[b[both]], axis=1); return s
    s0 = score(X, X); base = (tar_at_far(s0, y, 1e-3), kfold_accuracy(s0, y, folds)[0])
    out = {'base_tar': base[0], 'base_acc': base[1]}
    for lab, sd in [('median', res[det]['elem_sd_median']), ('p90', np.sqrt(2 * res[det]['one_minus_cos_p90'] / 512))]:
        T, A = [], []
        for _ in range(20):
            XA = X + rng.normal(0, sd, X.shape); XA /= np.linalg.norm(XA, axis=1, keepdims=True)
            XB = X + rng.normal(0, sd, X.shape); XB /= np.linalg.norm(XB, axis=1, keepdims=True)
            s = score(XA, XB); T.append(tar_at_far(s, y, 1e-3)); A.append(kfold_accuracy(s, y, folds)[0])
        out[lab] = dict(elem_sd=sd, tar_mean=float(np.mean(T)), tar_sd=float(np.std(T)), acc_mean=float(np.mean(A)))
    res['lfw_' + det] = out
    print(model, 'LFW TAR@1e-3 %.1f%% -> %.1f%% (sd %.2f) at the median iPhone deviation, %.1f%% at the 90th percentile; accuracy %.1f%% -> %.1f%%' % (
        100 * base[0], 100 * out['median']['tar_mean'], 100 * out['median']['tar_sd'], 100 * out['p90']['tar_mean'], 100 * base[1], 100 * out['median']['acc_mean']))
json.dump(res, open(D + 'iphone_precision.json', 'w'), indent=1)
