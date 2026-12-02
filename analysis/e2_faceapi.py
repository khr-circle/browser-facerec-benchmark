import sys, json, numpy as np; sys.path.insert(0, '/root/eval/scripts'); import wider_eval as W
R = [json.loads(l) for l in open('/root/eval/lab/det_wider.jsonl')]
res = {}
for k in ['ssd', 'tiny224', 'tiny320', 'tiny416', 'tiny608']:
    P = {r['img'].split('images/', 1)[1]: np.array(r[k], float).reshape(-1, 5) for r in R}
    res[k] = W.evaluate(P); print(k, {s: round(v, 4) for s, v in res[k].items()}, flush=True)
json.dump(res, open('/root/eval/lab/e2_faceapi.json', 'w'), indent=1)
