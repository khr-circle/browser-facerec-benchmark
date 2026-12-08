// Selected pipeline (Tiny 416 -> tiny landmarks -> 5-point similarity alignment -> MobileFaceNet) on LFW pair images,
// face nearest the image centre, full 512-D descriptor. variant: 'wasm' (float32) or 'f16' (WebGL, half-float textures).
const { chromium } = require('playwright'); const fs = require('fs');
const [variant, start, end, outFile] = [process.argv[2], +process.argv[3], +process.argv[4], process.argv[5]];
const imgs = JSON.parse(fs.readFileSync('/home/claude/phone2/lfw_pairs_imgs.json')).slice(start, end);
const BOX = {}; if (variant === 'f16b') { for (const l of fs.readFileSync(process.argv[6], 'utf8').trim().split('\n')) { const r = JSON.parse(l); BOX[r.img] = r.box || null; } }
(async () => {
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage(); page.on('pageerror', e => console.error('pageerror:', e.message));
  await page.goto('http://127.0.0.1:8766/index_local.html'); await page.waitForTimeout(500);
  const meta = await page.evaluate(async (variant) => {
    const tf = faceapi.tf;
    for (const [n, f] of Object.entries(FILES)) for (const x of f) await fetchBuf(x);
    if (variant === 'f16' || variant === 'f16b') { tf.env().set('WEBGL_FORCE_F16_TEXTURES', true); tf.env().set('WEBGL_RENDER_FLOAT32_ENABLED', false); glFlags = {}; window.__mbf = await useWebGL({}); }
    else { await prepWasm(); await tf.setBackend('wasm'); await tf.ready(); disposeModels(); window.__mbf = await loadModels(); }
    return { backend: tf.getBackend(), f16: tf.env().getBool('WEBGL_FORCE_F16_TEXTURES') };
  }, variant);
  const fd = fs.openSync(outFile, 'w'); const t0 = Date.now();
  for (let i = 0; i < imgs.length; i++) {
    const r = await page.evaluate(async ([p, box]) => {
      const tf = faceapi.tf; const N = nets(); const mbf = window.__mbf;
      const blob = await (await fetch('lfw/' + p.replace('LFW_archive/lfw-deepfunneled/lfw-deepfunneled/', ''))).blob(); const bmp = await decodeBlob(blob);
      const x = tf.tidy(() => tf.browser.fromPixels(bmp).toFloat().expandDims(0));
      try {
        if (box !== undefined) {
          if (!box) return { n: 0 };
          const B = new faceapi.Box({ x: box[0], y: box[1], width: box[2], height: box[3] });
          const crops = await faceapi.extractFaceTensors(x, [B]); let lm;
          try { lm = (await N.faceLandmark68TinyNet.detectLandmarks(crops[0])).shiftBy(B.x, B.y); } finally { crops.forEach(c => c.dispose()); }
          const tv = inverseSimilarity(five(lm.positions), ARCFACE);
          const e = tf.tidy(() => mbf.forward(tf.image.transform(x, tf.tensor2d([tv]), 'bilinear', 'constant', 0, [112, 112])));
          const v = Array.from(await e.data()).map(z => +z.toFixed(6)); e.dispose(); return { n: 1, desc: v };
        }
        const dets = await N.tinyFaceDetector.locateFaces(x, new faceapi.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: 0.5 }));
        if (!dets.length) return { n: 0 };
        const W = x.shape[2], H = x.shape[1];
        const d = dets.slice().sort((a, b) => Math.hypot(a.box.x + a.box.width / 2 - W / 2, a.box.y + a.box.height / 2 - H / 2) - Math.hypot(b.box.x + b.box.width / 2 - W / 2, b.box.y + b.box.height / 2 - H / 2))[0];
        const crops = await faceapi.extractFaceTensors(x, [d]); let lm;
        try { lm = (await N.faceLandmark68TinyNet.detectLandmarks(crops[0])).shiftBy(d.box.x, d.box.y); } finally { crops.forEach(c => c.dispose()); }
        const tv = inverseSimilarity(five(lm.positions), ARCFACE);
        const e = tf.tidy(() => mbf.forward(tf.image.transform(x, tf.tensor2d([tv]), 'bilinear', 'constant', 0, [112, 112])));
        const v = Array.from(await e.data()).map(z => +z.toFixed(6)); e.dispose();
        return { n: dets.length, box: [d.box.x, d.box.y, d.box.width, d.box.height].map(z => +z.toFixed(3)), desc: v };
      } finally { x.dispose(); }
    }, [imgs[i], variant === 'f16b' ? BOX[imgs[i]] : undefined]);
    fs.writeSync(fd, JSON.stringify({ img: imgs[i], ...r }) + '\n');
  }
  fs.closeSync(fd); console.log(variant, JSON.stringify(meta), imgs.length, 'images', ((Date.now() - t0) / imgs.length).toFixed(0), 'ms/img'); await browser.close();
})();
