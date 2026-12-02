"""E3 (reduced, decided 13 Nov 2026): seeded synthetic degradations of the second image of every pair in folds 0-1
of LFW and CPLFW (2 x 1,200 pairs). Output: /root/eval/e3/e3/<dataset>/<cond>_<level>/<file>.jpg, saved as JPEG
quality 95 (except the JPEG condition, saved at its own quality); 'clean_0' is the q95 re-encode of the original.
Face box for size-dependent degradations: face-api.js SSD box on the clean image (lab run), else the dataset's median box.
Seed per image and condition: crc32 of "<image>|<cond>|<level>"."""
import json, os, zlib, numpy as np, cv2
OUT = '/root/eval/e3/e3'; LAB = '/root/eval/lab'
CONDS = {'clean': [0], 'gblur': [1, 2, 3, 4],              # Gaussian sigma, px
         'mblur': [5, 9, 15, 21],                           # motion-blur length, px, random angle
         'down': [24, 32, 48, 64, 112],                     # face width after downsampling, px (then upsampled back)
         'jpeg': [10, 30, 50, 70, 90],                      # JPEG quality
         'gamma': [1.5, 2.0, 2.5, 3.0],                     # darkening: I' = 255 (I/255)^gamma
         'noise': [5, 10, 20, 30],                          # Gaussian noise sigma (0-255)
         'occl': [10, 20, 30, 40]}                          # % of face-box area covered by a grey band

def degrade(img, cond, lev, box, rng):
    x, y, w, h = box
    if cond == 'clean': return img
    if cond == 'gblur': return cv2.GaussianBlur(img, (0, 0), lev)
    if cond == 'mblur':
        k = np.zeros((lev, lev), np.float32); k[lev // 2, :] = 1
        M = cv2.getRotationMatrix2D(((lev - 1) / 2, (lev - 1) / 2), rng.uniform(0, 180), 1); k = cv2.warpAffine(k, M, (lev, lev)); k /= k.sum()
        return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)
    if cond == 'down':
        s = min(1.0, lev / w); H, W = img.shape[:2]
        small = cv2.resize(img, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    if cond == 'jpeg': return img    # applied at save time
    if cond == 'gamma': return np.clip(255 * (img / 255.0) ** lev, 0, 255).astype(np.uint8)
    if cond == 'noise': return np.clip(img + rng.normal(0, lev, img.shape), 0, 255).astype(np.uint8)
    if cond == 'occl':
        bh = max(1, round(h * lev / 100)); y0 = int(round(y + rng.uniform(0, max(0, h - bh)))); o = img.copy()
        x0, x1 = max(0, int(round(x))), min(img.shape[1], int(round(x + w))); o[max(0, y0):max(0, y0 + bh), x0:x1] = 128; return o

if __name__ == '__main__':
    manifest = []
    for d in ['lfw', 'cplfw']:
        P = json.load(open(f'/root/eval/out/pairs_{d}.json')); P = [p for p in P if p[0] in (0, 1)]
        boxes = {}
        for l in open(f'{LAB}/fa_{d}.jsonl'):
            r = json.loads(l); s = r.get('ssd') or {}
            if s.get('n'): boxes[r['img']] = s['box']
        med = np.median(np.array(list(boxes.values())), 0).tolist()
        for img in sorted({p[2] for p in P}):
            im = cv2.imread(f'/root/data/{img}'); box = boxes.get(img, med); base = os.path.basename(img)
            for cond, levs in CONDS.items():
                for lev in levs:
                    rng = np.random.default_rng(zlib.crc32(f'{img}|{cond}|{lev}'.encode()))
                    o = degrade(im, cond, lev, box, rng); rel = f'e3/{d}/{cond}_{lev}/{base}'
                    os.makedirs(os.path.dirname(f'/root/eval/e3/{rel}'), exist_ok=True)
                    cv2.imwrite(f'/root/eval/e3/{rel}', o, [cv2.IMWRITE_JPEG_QUALITY, lev if cond == 'jpeg' else 95])
                    manifest.append(dict(path=rel, src=img, dataset=d, cond=cond, level=lev, box_from='ssd' if img in boxes else 'median'))
    json.dump(manifest, open('/root/eval/e3/manifest.json', 'w'))
    print(len(manifest))
