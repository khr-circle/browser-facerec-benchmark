"""From threshold-sweep extraction files, write the unique picked detections as embed_cv.py inputs.
usage: python3 -I sweep_unique.py <name>   (reads lab/sweep_<name>.*.jsonl, writes lab/sweepu_<name>_{ssd,tiny}.jsonl)"""
import sys, json, glob
name = sys.argv[1]; LAB = '/home/claude/rerun/lab'
out = {k: open(f'{LAB}/sweepu_{name}_{k}.jsonl', 'w') for k in ('ssd', 'tiny')}; cnt = {'ssd': 0, 'tiny': 0}; imgs = 0
for f in sorted(glob.glob(f'{LAB}/sweep_{name}.*.jsonl')):
    for l in open(f):
        r = json.loads(l); imgs += 1
        for k in ('ssd', 'tiny'):
            for i, d in enumerate(r[k]['dets']):
                out[k].write(json.dumps({'id': f"{r['img']}|{k}|{i}", 'img': r['img'], k: {'n': 1, 'lm': d['lm']}}) + '\n'); cnt[k] += 1
print(name, 'images', imgs, 'unique detections', cnt)
