"""E4 open-set 1:N search. Writes /root/eval/lab/e4_results.json.
Gallery pool: first image (sorted by file name) of each of the 1,680 LFW people with >= 2 images (mated entries),
the single image of each of the 4,069 single-image LFW people, and bystander half A of the WIDER FACE crops
(split by a seeded permutation, seed 0). Mated probes: the other images of the 1,680 people. Non-mated probes:
bystander half B. Gallery sizes 100, 1,000, 5,000 and the whole pool, 10 seeded draws (seed = repetition).
A face that is not detected cannot match: probe score -inf (a miss for mated, never a false positive for non-mated);
gallery entry without descriptor never matches. FNIR at FPIR = rank-1 mate with score >= tau, tau set on the
non-mated probes' top-1 scores (all non-mated probes in the denominator)."""
import sys, os, json, glob, numpy as np
LAB = '/root/eval/lab'; ROOT = 'LFW_archive/lfw-deepfunneled/lfw-deepfunneled'
models = sys.argv[1].split(',') if len(sys.argv) > 1 else ['c1ssd', 'c1tiny', 'c2', 'r50', 'c2tiny']

def c1(files, key):
    D = {}
    for fn in files:
        for l in open(fn):
            r = json.loads(l); s = r.get(key) or {}; D[r.get('id', r['img'])] = np.array(s['desc'], np.float32) if s.get('desc') else None
    return D
def emb(pattern, key):
    D = {}
    for fn in sorted(glob.glob(pattern)):
        z = np.load(fn); names, ok, E = z['names'], z['ok'], z[key]
        for i, n in enumerate(names): D[str(n)] = E[i] if ok[i] else None
    return D
def load(m):
    D = _load(m); det = 'tiny' if m in ('c1tiny', 'c2tiny') else 'ssd'
    for cid in crops:
        if cid in D and not TARGET[(cid, det)]: D[cid] = None
    return D
def _load(m):
    lfw = [f'{LAB}/fa_lfw.jsonl', f'{LAB}/fa_lfw_extra.jsonl']
    if m in ('c1ssd', 'c1tiny'):
        k = m[2:]; D = c1(lfw, k); D.update(c1([f'{LAB}/fa_e4.jsonl'], k)); return D
    if m == 'c2tiny':
        D = emb(f'{LAB}/emb_tiny/lfw.*.npz', 'mbf'); D.update(emb(f'{LAB}/emb_tiny/lfw_extra.*.npz', 'mbf')); D.update(emb(f'{LAB}/emb_tiny/e4.*.npz', 'mbf')); return D
    k = 'mbf' if m == 'c2' else 'r50'
    D = emb(f'{LAB}/emb/lfw.*.npz', k); D.update(emb(f'{LAB}/emb/lfwx.*.npz', k)); D.update(emb(f'{LAB}/emb/e4.*.npz', k)); return D

# ---- protocol ----
people = {p: sorted(os.listdir(f'/root/data/{ROOT}/{p}')) for p in sorted(os.listdir(f'/root/data/{ROOT}'))}
multi = [p for p in people if len(people[p]) >= 2]; single = [p for p in people if len(people[p]) == 1]
CROPS = json.load(open('/root/eval/out/e4_crops.json')); crops = [e['id'] for e in CROPS]
# Bystander split by WIDER EVENT folder (seed 0), so faces from one photograph or one photographed event never sit on
# both sides (correction, 17 Nov 2026: a per-face split let the same person, from overlapping crops or from another photo
# of the same event, act as a 'non-mated' probe whose mate was in the gallery).
ev = lambda e: e['img'].split('/')[-2]
imgs = sorted({ev(e) for e in CROPS}); order = np.random.default_rng(0).permutation(len(imgs)); n_by = {}
for e in CROPS: n_by[ev(e)] = n_by.get(ev(e), 0) + 1
A_imgs, cum = set(), 0
for i in order:
    if cum >= len(CROPS) / 2: break
    A_imgs.add(imgs[i]); cum += n_by[imgs[i]]
byA = [e['id'] for e in CROPS if ev(e) in A_imgs]; byB = [e['id'] for e in CROPS if ev(e) not in A_imgs]
# Target check: in each crop, the detected face must be the annotated bystander (box centre inside the ground-truth box);
# otherwise the crop counts as a failure to detect its target.
GTC = {e['id']: (e['gt'][0] - e['crop'][0], e['gt'][1] - e['crop'][1], e['gt'][2], e['gt'][3]) for e in CROPS}
def on_target(cid, box):
    gx, gy, gw, gh = GTC[cid]; cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    return gx <= cx <= gx + gw and gy <= cy <= gy + gh
TARGET = {}
for l in open(f'{LAB}/fa_e4.jsonl'):
    r = json.loads(l)
    for k in ('ssd', 'tiny'):
        s = r.get(k) or {}; TARGET[(r['id'], k)] = bool(s.get('n')) and on_target(r['id'], s['box'])
gal_keys = [f'{ROOT}/{p}/{people[p][0]}' for p in multi] + [f'{ROOT}/{p}/{people[p][0]}' for p in single] + byA
gal_id = np.array(list(range(len(multi))) + [-1] * (len(single) + len(byA)))       # identity index for mated entries
mp_keys, mp_id = [], []
for i, p in enumerate(multi):
    for f in people[p][1:]: mp_keys.append(f'{ROOT}/{p}/{f}'); mp_id.append(i)
mp_id = np.array(mp_id); nm_keys = byB
print('pool', len(gal_keys), 'mated probes', len(mp_keys), 'non-mated probes', len(nm_keys), flush=True)
SIZES = [100, 1000, 5000, len(gal_keys)]; REPS = 10

def matrix(D, keys, l2):
    X = np.zeros((len(keys), 128 if l2 else 512), np.float32); ok = np.zeros(len(keys), bool)
    for i, k in enumerate(keys):
        assert k in D, f'no result for {k}'
        if D[k] is not None: X[i] = D[k]; ok[i] = True
    return X, ok

out = {'protocol': dict(pool=len(gal_keys), mated_probes=len(mp_keys), nonmated_probes=len(nm_keys), sizes=SIZES, reps=REPS), 'models': {}}
for m in models:
    D = load(m); l2 = m.startswith('c1')
    G, gok = matrix(D, gal_keys, l2); Pm, pok = matrix(D, mp_keys, l2); Pn, nok = matrix(D, nm_keys, l2)
    def sim(P, pk):
        S = (-np.sqrt(np.maximum((P ** 2).sum(1)[:, None] + (G ** 2).sum(1)[None] - 2 * P @ G.T, 0)) if l2 else P @ G.T).astype(np.float32)
        S[~pk] = -np.inf; S[:, ~gok] = -np.inf; return S
    Sm, Sn = sim(Pm, pok), sim(Pn, nok)
    res = dict(ftd=dict(gallery=int((~gok).sum()), mated_probes=int((~pok).sum()), nonmated_probes=int((~nok).sum())), by_size={})
    for g in SIZES:
        rows = []
        for rep in range(REPS):
            cols = np.sort(np.random.default_rng(1000 + rep).choice(len(gal_keys), g, replace=False)) if g < len(gal_keys) else np.arange(len(gal_keys))
            ids_in = set(gal_id[cols][gal_id[cols] >= 0].tolist())
            sel = np.array([i in ids_in for i in mp_id])
            sm = Sm[sel][:, cols]; sn = Sn[:, cols]; idc = gal_id[cols]
            mate_col = {v: j for j, v in enumerate(idc) if v >= 0}
            mc = np.array([mate_col[i] for i in mp_id[sel]])
            mate_s = sm[np.arange(len(mc)), mc]
            rank = (sm > mate_s[:, None]).sum(1) + 1; rank[~np.isfinite(mate_s)] = 10 ** 9     # undetected -> never found
            top_n = sn.max(1)
            r = dict(n_mated=int(sel.sum()), rank1=float((rank == 1).mean()), rank5=float((rank <= 5).mean()),
                     cmc=[float((rank <= k).mean()) for k in range(1, 21)])
            for fp in (0.01, 0.1):
                srt = np.sort(top_n)[::-1]; kk = int(np.floor(fp * len(srt)))
                tau = srt[kk] + 1e-6 if kk < len(srt) and np.isfinite(srt[kk]) else -np.inf
                r[f'fnir_fpir{fp}'] = float(1 - ((rank == 1) & (mate_s >= tau)).mean()); r[f'fpir_achieved{fp}'] = float((top_n >= tau).mean())
            rows.append(r)
        agg = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1))) for k in rows[0] if k != 'cmc'}
        agg['cmc'] = np.mean([r['cmc'] for r in rows], 0).tolist(); res['by_size'][g] = agg
        print(m, g, {k: tuple(round(x, 4) for x in v) for k, v in agg.items() if k != 'cmc'}, flush=True)
    out['models'][m] = res
json.dump(out, open(f'{LAB}/e4_results{"_" + "_".join(models) if len(models) < 5 else ""}.json', 'w'), indent=1)
