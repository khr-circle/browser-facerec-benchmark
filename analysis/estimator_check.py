"""Check of the 8-value estimate of 1 - cos: the selected pipeline on the first 40 LFW pair images, run at float32 (WebAssembly)
and with half-float WebGL textures from the same boxes (f16b); 1 - cos from all 512 values vs 512*mean(d^2)/2 from the first 8 values rounded to 4 dp."""
import json, sys, numpy as np
A = {json.loads(l)['img']: json.loads(l) for l in open(sys.argv[1])}; B = {json.loads(l)['img']: json.loads(l) for l in open(sys.argv[2])}
true, est = [], []
for k in A:
    if A[k].get('desc') and B.get(k, {}).get('desc'):
        a, b = np.array(A[k]['desc']), np.array(B[k]['desc']); a /= np.linalg.norm(a); b /= np.linalg.norm(b)
        true.append(1 - a @ b); d = np.round(a[:8], 4) - np.round(b[:8], 4); est.append(512 * np.mean(d ** 2) / 2)
true, est = np.array(true), np.array(est)
print(dict(images=len(A), faces=len(true), true_median=round(float(np.median(true)), 5), est_median=round(float(np.median(est)), 5), corr=round(float(np.corrcoef(true, est)[0, 1]), 2)))
