// usage: node run_headless.js <list.txt> <out.jsonl> <backend webgl|cpu|wasm>  (resumes: skips images already in out)
const { chromium } = require('playwright'); const fs = require('fs');
(async () => {
  const [list, out, backend] = process.argv.slice(2);
  const done = new Set(fs.existsSync(out) ? fs.readFileSync(out, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l).img) : []);
  const items = fs.readFileSync(list, 'utf8').split('\n').filter(Boolean).filter(x => !done.has(x));
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage(); page.on('console', m => { if (m.type() === 'error') console.error('page:', m.text()); });
  await page.goto('http://127.0.0.1:8765/sweep_harness.html'); const info = await page.evaluate(b => window.init(b), backend);
  console.log(JSON.stringify({ info, remaining: items.length }));
  if (!fs.existsSync(out + '.meta.json')) fs.writeFileSync(out + '.meta.json', JSON.stringify({ ...info, started: new Date().toISOString() }));
  const t0 = Date.now(); let k = 0;
  for (const it of items) { const r = await page.evaluate(p => window.runSweep(p), it); fs.appendFileSync(out, JSON.stringify(r) + '\n'); k++;
    if (k % 50 === 0) console.log(`${k}/${items.length} ${((Date.now() - t0) / k / 1000).toFixed(2)} s/img`); }
  console.log('DONE', k, ((Date.now() - t0) / Math.max(k, 1) / 1000).toFixed(2), 's/img'); await browser.close();
})();
