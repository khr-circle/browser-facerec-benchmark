"""Verification metrics for E1/E5/E6.
score convention: larger = more likely same person (we pass negative distances).
Failure to detect on either image -> score = -inf (always rejected), pre-specified."""
import numpy as np

def roc(scores, labels):
    o = np.argsort(-scores, kind='mergesort')
    s, y = scores[o], labels[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    P, N = y.sum(), (1 - y).sum()
    keep = np.r_[np.diff(s) != 0, True]
    tpr = np.r_[0, tp[keep] / P]; fpr = np.r_[0, fp[keep] / N]; thr = np.r_[np.inf, s[keep]]
    return fpr, tpr, thr

def tar_at_far(scores, labels, far):
    """TAR at the largest threshold whose FAR <= far (conservative)."""
    fpr, tpr, _ = roc(scores, labels)
    ok = fpr <= far + 1e-12
    return float(tpr[ok].max())

def eer(scores, labels):
    fpr, tpr, _ = roc(scores, labels)
    fnr = 1 - tpr; i = np.argmin(np.abs(fnr - fpr))
    return float((fnr[i] + fpr[i]) / 2)

def auc(scores, labels):
    fpr, tpr, _ = roc(scores, labels)
    return float(np.trapezoid(tpr, fpr))

def best_acc_threshold(scores, labels):
    f = np.isfinite(scores)
    cand = np.unique(scores[f])
    if len(cand) > 4000:
        cand = np.quantile(scores[f], np.linspace(0, 1, 4001))
    acc = [(((scores >= t) == labels).mean(), t) for t in cand]
    return max(acc)[1]

def kfold_accuracy(scores, labels, folds):
    accs, correct = [], np.zeros(len(scores), bool)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        t = best_acc_threshold(scores[tr], labels[tr])
        c = (scores[te] >= t) == labels[te]
        correct[te] = c; accs.append(c.mean())
    return float(np.mean(accs)), float(np.std(accs, ddof=1)), correct

def threshold_for_fmr(scores, labels, fmr):
    imp = np.sort(scores[labels == 0])[::-1]
    imp = imp[np.isfinite(imp)]
    k = int(np.floor(fmr * len(imp)))          # number of impostors allowed above threshold
    return imp[k] + 1e-9 if k < len(imp) else -np.inf

def kfold_fmr_threshold(scores, labels, folds, fmr=1e-3, fixed=None):
    """E6: choose tau on 9 folds for target FMR (or use a fixed one), report held-out FMR/FNMR."""
    fm, fnm = [], []
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        t = fixed if fixed is not None else threshold_for_fmr(scores[tr], labels[tr], fmr)
        acc = scores[te] >= t
        fm.append(acc[labels[te] == 0].mean()); fnm.append((~acc[labels[te] == 1]).mean())
    return float(np.mean(fm)), float(np.std(fm, ddof=1)), float(np.mean(fnm)), float(np.std(fnm, ddof=1))

def bootstrap_ci(fn, scores, labels, n=1000, seed=0):
    rng = np.random.default_rng(seed); pos = np.where(labels == 1)[0]; neg = np.where(labels == 0)[0]
    vals = []
    for _ in range(n):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]   # stratified
        vals.append(fn(scores[idx], labels[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def mcnemar(c1, c2):
    from scipy.stats import binomtest
    b = int((c1 & ~c2).sum()); c = int((~c1 & c2).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, float(p)

def delong(s1, s2, y):
    """DeLong test for two correlated AUCs (Sun & Xu fast version)."""
    from scipy.stats import norm, rankdata
    def comps(s):
        pos, neg = s[y == 1], s[y == 0]; m, n = len(pos), len(neg)
        allr = rankdata(np.r_[pos, neg]); pr = rankdata(pos); nr = rankdata(neg)
        v10 = (allr[:m] - pr) / n; v01 = 1 - (allr[m:] - nr) / m
        return v10.mean(), v10, v01
    s1 = np.where(np.isfinite(s1), s1, np.nanmin(s1[np.isfinite(s1)]) - 1)
    s2 = np.where(np.isfinite(s2), s2, np.nanmin(s2[np.isfinite(s2)]) - 1)
    a1, v10a, v01a = comps(s1); a2, v10b, v01b = comps(s2)
    S10 = np.cov(np.vstack([v10a, v10b])); S01 = np.cov(np.vstack([v01a, v01b]))
    S = S10 / len(v10a) + S01 / len(v01a)
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (a1 - a2) / np.sqrt(var) if var > 0 else 0.0
    return float(a1), float(a2), float(2 * norm.sf(abs(z)))

def holm(pvals):
    p = np.asarray(pvals); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj
