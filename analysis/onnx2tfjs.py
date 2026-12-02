"""Minimal ONNX reader (no onnx package available): decodes the protobuf by hand and writes
graph.json (nodes, attributes, initializer layout) + weights.bin (float32, little-endian) for a TF.js interpreter.
usage: python3 onnx2tfjs.py model.onnx outdir"""
import sys, json, struct, os, numpy as np

def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7f) << s; s += 7
        if c < 0x80: return r, i

def fields(b):
    i, out = 0, []
    while i < len(b):
        k, i = varint(b, i); f, w = k >> 3, k & 7
        if w == 0: v, i = varint(b, i)
        elif w == 1: v = b[i:i + 8]; i += 8
        elif w == 5: v = b[i:i + 4]; i += 4
        elif w == 2: n, i = varint(b, i); v = b[i:i + n]; i += n
        else: raise ValueError(w)
        out.append((f, w, v))
    return out

def s64(v): return v - (1 << 64) if v >= 1 << 63 else v

def tensor(b):
    dims, dt, raw, name, fl, i64 = [], 1, None, '', [], []
    for f, w, v in fields(b):
        if f == 1: dims += [s64(x) for x in (packed(v) if w == 2 else [v])]
        elif f == 2: dt = v
        elif f == 9: raw = v
        elif f == 8: name = v.decode()
        elif f == 4: fl += list(np.frombuffer(v, '<f4')) if w == 2 else [struct.unpack('<f', v)[0]]
        elif f == 7: i64 += [s64(x) for x in (packed(v) if w == 2 else [v])]
    if dt == 1: a = np.frombuffer(raw, '<f4') if raw is not None else np.array(fl, np.float32)
    elif dt == 7: a = np.frombuffer(raw, '<i8') if raw is not None else np.array(i64, np.int64)
    else: raise ValueError(f'dtype {dt} for {name}')
    return name, a.reshape(dims) if dims else a

def packed(v):
    i, o = 0, []
    while i < len(v): x, i = varint(v, i); o.append(x)
    return o

def attr(b):
    name, a = '', None; d = {}
    for f, w, v in fields(b):
        if f == 1: name = v.decode()
        elif f == 2: d['f'] = struct.unpack('<f', v)[0]
        elif f == 3: d['i'] = s64(v)
        elif f == 4: d['s'] = v.decode()
        elif f == 5: d['t'] = tensor(v)[1].tolist()
        elif f == 7: d.setdefault('floats', []).extend(np.frombuffer(v, '<f4').tolist() if w == 2 else [struct.unpack('<f', v)[0]])
        elif f == 8: d.setdefault('ints', []).extend([s64(x) for x in packed(v)] if w == 2 else [s64(v)])
    for k in ('ints', 'floats', 'f', 'i', 's', 't'):
        if k in d: return name, d[k]
    return name, None

def main(path, out):
    model = fields(open(path, 'rb').read()); g = [v for f, w, v in model if f == 7][0]
    nodes, inits, inputs, outputs = [], {}, [], []
    for f, w, v in fields(g):
        if f == 1:
            n = {'in': [], 'out': [], 'attr': {}}
            for ff, ww, vv in fields(v):
                if ff == 1: n['in'].append(vv.decode())
                elif ff == 2: n['out'].append(vv.decode())
                elif ff == 3: n['name'] = vv.decode()
                elif ff == 4: n['op'] = vv.decode()
                elif ff == 5: k, a = attr(vv); n['attr'][k] = a
            nodes.append(n)
        elif f == 5: k, a = tensor(v); inits[k] = a
        elif f == 11: inputs.append([vv.decode() for ff, ww, vv in fields(v) if ff == 1][0])
        elif f == 12: outputs.append([vv.decode() for ff, ww, vv in fields(v) if ff == 1][0])
    os.makedirs(out, exist_ok=True); layout = {}; off = 0
    with open(f'{out}/weights.bin', 'wb') as fh:
        for k, a in inits.items():
            if a.dtype == np.int64: layout[k] = {'shape': list(a.shape), 'int': a.ravel().tolist()}; continue
            a = np.ascontiguousarray(a, '<f4'); fh.write(a.tobytes()); layout[k] = {'shape': list(a.shape), 'offset': off, 'n': int(a.size)}; off += a.size
    inputs = [i for i in inputs if i not in inits]
    json.dump({'inputs': inputs, 'outputs': outputs, 'nodes': nodes, 'init': layout}, open(f'{out}/graph.json', 'w'))
    from collections import Counter
    print('nodes', len(nodes), Counter(n['op'] for n in nodes), 'inputs', inputs, 'outputs', outputs, 'weights MB', off * 4 / 1e6)

if __name__ == '__main__': main(*sys.argv[1:3])
