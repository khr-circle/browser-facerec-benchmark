"""Embed faces with InsightFace ONNX models via OpenCV DNN, aligned from face-api SSD 68-point landmarks.
usage: python3 -I embed_cv.py <fa_jsonl> <out_npz> <dataroot>"""
import sys, json, numpy as np, cv2
fa, outp, root = sys.argv[1:4]
REF = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
import os
DET = os.environ.get('DET', 'ssd')   # which face-api.js detection's landmarks to align from
nets = {k: cv2.dnn.readNetFromONNX(p) for k, p in [('mbf', '/home/claude/models/buffalo_s/w600k_mbf.onnx'), ('r50', '/home/claude/models/buffalo_l/w600k_r50.onnx')] if k in os.environ.get('NETS', 'mbf,r50').split(',')}
def five(lm):
    lm = np.array(lm, np.float32)
    return np.stack([lm[36:42].mean(0), lm[42:48].mean(0), lm[30], lm[48], lm[54]])
names, embs, ok = [], {k: [] for k in nets}, []
for line in open(fa):
    r = json.loads(line)
    names.append(r.get('id', r['img'])); s = r.get(DET) or {}
    if not s.get('n') or not s.get('lm'):
        ok.append(False); [embs[k].append(np.zeros(512, np.float32)) for k in nets]; continue
    img = cv2.imread(f"{root}/{r['img']}")
    if 'crop' in r:   # E4: reproduce the browser canvas crop (pixels outside the image are black)
        x, y, w, h = r['crop']; c = np.zeros((h, w, 3), np.uint8); H, W = img.shape[:2]
        sx0, sy0, sx1, sy1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        c[sy0 - y:sy1 - y, sx0 - x:sx1 - x] = img[sy0:sy1, sx0:sx1]; img = c
    M, _ = cv2.estimateAffinePartial2D(five(s['lm']), REF, method=cv2.LMEDS)
    crop = cv2.warpAffine(img, M, (112, 112), borderValue=0)
    blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
    for k, n in nets.items():
        n.setInput(blob); e = n.forward().reshape(-1); embs[k].append(e / np.linalg.norm(e))
    ok.append(True)
np.savez_compressed(outp, names=np.array(names), ok=np.array(ok), **{k: np.array(v, np.float32) for k, v in embs.items()})
print(outp, len(names), 'detected', sum(ok))
