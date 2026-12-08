"""December 2026 phone runs (page e7-2.0): summary figures for the manuscript.
Symphony Z30: run of 5 Dec 2026 (unedited export); the 7 Dec Symphony export was altered after export and is not used."""
import json, numpy as np, sys
D = 'results/phones/december/'   # run from the repository root
FILES = {'Symphony Z30': 'symphony_z30_2026-12-05.json', 'Redmi Note 12': 'redmi_note12_2026-12-07.json', 'Honor X9b': 'honor_x9b_2026-12-07.json', 'iPhone 14 Pro': 'iphone14pro_2026-12-07.json'}
NOV = {'Symphony Z30': 'symphony_z30_v12.json', 'Redmi Note 12': 'redmi_note12.json', 'Honor X9b': 'honor_x9b.json', 'iPhone 14 Pro': 'iphone14pro.json'}
NOVDIR = 'results/phones/'
out = {}
for ph, f in FILES.items():
    d = json.loads(open(D + f).read()); b = d['test1']['backends'][0]; st = {k: v['median'] for k, v in b['stages'].items()}
    nv = json.load(open(NOVDIR + NOV[ph]))['backends'][0]
    o = {'date': d['started'][:10], 'test1_pf': b['per_face_ms'], 'nov_pf': nv['per_face_ms'], 'first_webgl_ms': b['first_inference_ms']}
    o['test1_change_pct'] = {k: round(100 * (b['per_face_ms'][k] - nv['per_face_ms'][k]) / nv['per_face_ms'][k], 1) for k in b['per_face_ms'] if nv['per_face_ms'].get(k)}
    for key, tag, det, lm in [('test2', 'tiny', 'tiny_detect_416', 'landmarks68_tiny'), ('test3', 'ssd', 'ssd_detect_640x480', 'landmarks68')]:
        Td, Tf = st[det], st[lm] + st['c2_align_112'] + st['c2_descriptor']
        R = [r for r in d[key]['runs'] if r['pass'] > 1]; n = np.array([r['n'] for r in R]); t = np.array([r['total'] for r in R])
        (a, bb), *_ = np.linalg.lstsq(np.vstack([np.ones_like(n), n]).T.astype(float), t, rcond=None)
        ratio = t / (Td + n * Tf)
        p1 = {r['photo']: r['total'] for r in d[key]['runs'] if r['pass'] == 1}; p23 = {}
        for r in R: p23.setdefault(r['photo'], []).append(r['total'])
        extra = np.array([p1[k] - np.mean(v) for k, v in p23.items()])
        o[tag] = dict(T_det=Td, T_face=Tf, fit_a=round(float(a), 1), fit_b=round(float(bb), 1),
                      ratio_med=round(float(np.median(ratio)), 4), ratio_min=round(float(ratio.min()), 2), ratio_max=round(float(ratio.max()), 2),
                      one_face_med_s=round(float(np.median(t[n == 1])) / 1000, 2), nmax_eq1=int((2000 - Td) // Tf), nmax_fit=int((2000 - a) // bb),
                      decode_med_ms=round(float(np.median([r['decode'] for r in R])), 1), first_pass_extra_med_s=round(float(np.median(extra)) / 1000, 2),
                      first_pass_extra_max_s=round(float(extra.max()) / 1000, 2), faces=int(n.sum() / 2), n_range=[int(n.min()), int(n.max())],
                      max_photo_s=round(float(t.max()) / 1000, 2))
    o['decode12mp_ms'] = {k: d['test4'][k]['median'] for k in ['decode_full', 'decode_resize_640', 'decode_then_canvas_640']}
    o['engines'] = {}
    for e in d['test5']:
        o['engines'][e['backend']] = {'error': e['error'], 'stage': e.get('stage')} if e.get('error') else {'per_face': e['per_face_ms'], 'first_ms': e['first_inference_ms'], 'ratio_vs_webgl': {k: round(e['per_face_ms'][k] / b['per_face_ms'][k], 2) for k in b['per_face_ms']}}
    t6 = d['test6']; pm = [m for m in t6['per_minute'] if m['n'] > 5]
    o['sustained'] = dict(runs=len(t6['iterations']), median_s=round(t6['overall']['median'] / 1000, 3), p95_s=round(t6['overall']['p95'] / 1000, 3), p99_s=round(t6['overall']['p99'] / 1000, 3),
                          max_s=round(t6['overall']['max'] / 1000, 3), minute_medians_s=[round(m['median'] / 1000, 3) for m in pm],
                          battery=[t6['battery_start'] and t6['battery_start'].get('level'), t6['battery_end'] and t6['battery_end'].get('level')])
    out[ph] = o
json.dump(out, open(D + 'summary.json', 'w'), indent=1)
for ph, o in out.items():
    print(ph, o['date'], 'test1', o['test1_pf']['c2_tiny'], o['test1_pf']['c2_ssd'], o['test1_change_pct'])
    for tag in ['tiny', 'ssd']: print('  ', tag, o[tag])
    print('  12MP', o['decode12mp_ms'], '| engines', o['engines'])
    print('  sustained', o['sustained'])
