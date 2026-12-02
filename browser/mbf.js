// MobileFaceNet-style network (InsightFace buffalo_s w600k_mbf.onnx) executed with TensorFlow.js.
// Interprets the ONNX graph exported by onnx2tfjs.py (ops: Conv, PRelu, Add, Flatten, Gemm, BatchNormalization).
// Tensors are kept NHWC; weights are converted once at load time. Input: 112x112 RGB face aligned to the ArcFace template.
(function (global) {
  async function loadMBF(tf, base) {
    const g = await (await fetch(base + 'graph.json')).json();
    const buf = new Float32Array(await (await fetch(base + 'weights.bin')).arrayBuffer());
    const raw = (k) => { const e = g.init[k]; return tf.tensor(buf.subarray(e.offset, e.offset + e.n), e.shape); };
    const W = {};
    for (const n of g.nodes) {
      if (n.op === 'Conv') {
        const w = raw(n.in[1]); const [O, I] = w.shape; const grp = n.attr.group || 1;
        if (grp === 1) W[n.name] = { w: tf.transpose(w, [2, 3, 1, 0]), dw: false };            // OIHW -> HWIO
        else {   // grouped conv as depthwise conv with channel multiplier, then a sum over each group's inputs
          const [, , kh, kw] = w.shape, mult = O / grp;
          W[n.name] = { w: tf.transpose(w.reshape([grp, mult, I, kh, kw]), [3, 4, 0, 2, 1]).reshape([kh, kw, grp * I, mult]), dw: true, grp, I, mult };
        }
        W[n.name].b = n.in[2] ? raw(n.in[2]) : null; w.dispose();
      } else if (n.op === 'PRelu') { const a = raw(n.in[1]); W[n.name] = { a: a.reshape([a.size]) }; a.dispose(); }
      else if (n.op === 'Gemm') { const w = raw(n.in[1]); W[n.name] = { w: n.attr.transB ? tf.transpose(w) : w.clone(), b: raw(n.in[2]) }; w.dispose(); }
      else if (n.op === 'BatchNormalization') {
        const [s, b, m, v] = n.in.slice(1).map(raw); const eps = n.attr.epsilon ?? 1e-5;
        const k = tf.div(s, tf.sqrt(tf.add(v, eps))); W[n.name] = { k, c: tf.sub(b, tf.mul(m, k)) }; [s, b, m, v].forEach(t => t.dispose());
      }
    }
    function forward(x /* [N,112,112,3] float32 in [0,255] RGB */) {
      return tf.tidy(() => {
        const T = { [g.inputs[0]]: tf.div(tf.sub(x, 127.5), 127.5) };
        for (const n of g.nodes) {
          const a = T[n.in[0]], p = W[n.name]; let y;
          if (n.op === 'Conv') {
            const [pt, pl, pb, pr] = n.attr.pads || [0, 0, 0, 0]; const s = n.attr.strides || [1, 1];
            const xp = (pt || pl || pb || pr) ? tf.pad(a, [[0, 0], [pt, pb], [pl, pr], [0, 0]]) : a;
            if (!p.dw) y = tf.conv2d(xp, p.w, s, 'valid');
            else {
              y = tf.depthwiseConv2d(xp, p.w, s, 'valid');
              if (p.I > 1) { const [N, H, Wd] = y.shape; y = tf.sum(y.reshape([N, H, Wd, p.grp, p.I, p.mult]), 4).reshape([N, H, Wd, p.grp * p.mult]); }
            }
            if (p.b) y = tf.add(y, p.b);
          } else if (n.op === 'PRelu') y = tf.prelu(a, p.a);
          else if (n.op === 'Add') y = tf.add(a, T[n.in[1]]);
          else if (n.op === 'Flatten') y = tf.transpose(a, [0, 3, 1, 2]).reshape([a.shape[0], -1]);   // ONNX flattens NCHW
          else if (n.op === 'Gemm') y = tf.add(tf.matMul(a, p.w), p.b);
          else if (n.op === 'BatchNormalization') y = tf.add(tf.mul(a, p.k), p.c);
          else throw new Error('unsupported op ' + n.op);
          T[n.out[0]] = y;
        }
        const out = T[g.outputs[0]]; return tf.div(out, tf.norm(out, 2, 1, true));   // L2-normalised 512-D
      });
    }
    return { forward, graph: g };
  }
  global.loadMBF = loadMBF;
})(typeof window !== 'undefined' ? window : globalThis);
