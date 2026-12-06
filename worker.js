// Inference worker. The page runs two of these: one for the cutout model and one for click-select,
// so on a multi-core device the two models download, start and run at the same time.
let ort = null, backend = 'wasm', initP = null;
const sessions = {}, sessionP = {};
let samEmb = null, samSize = null;

const post = (msg, transfer) => self.postMessage(msg, transfer || []);
const now = () => performance.now();

// ---------- storage: models are kept on this device after the first download ----------
let cacheP = null;
function openCache() {
  if (!cacheP) cacheP = (async () => { try { return await caches.open('cutout-models-v2'); } catch (e) { return null; } })();
  return cacheP;
}
async function cacheGet(key, length) {
  const c = await openCache(); if (!c) return null;
  try { const hit = await c.match(key); if (!hit) return null; const b = new Uint8Array(await hit.arrayBuffer()); return b.length === length ? b : null; }
  catch (e) { return null; }
}
async function cachePut(key, bytes) {
  const c = await openCache(); if (!c) return;
  try { await c.put(key, new Response(bytes, { headers: { 'content-type': 'application/octet-stream' } })); } catch (e) { /* storage full or blocked */ }
}

// ---------- download with progress ----------
async function fetchAll(spec, tag) {
  const total = spec.bytes, out = [];
  let got = 0, last = 0;
  for (const url of spec.files) {
    const res = await fetch(url);
    if (!res.ok) throw new Error('Could not download ' + url.split('/').pop() + ' (HTTP ' + res.status + ')');
    const reader = res.body.getReader(), chunks = [];
    let n = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); n += value.byteLength; got += value.byteLength;
      const t = now();
      if (t - last > 120) { last = t; post({ type: 'progress', tag, got: Math.min(got, total), total }); }
    }
    const buf = new Uint8Array(n);
    let o = 0; for (const c of chunks) { buf.set(c, o); o += c.byteLength; }
    out.push(buf);
  }
  post({ type: 'progress', tag, got: total, total });
  return out;
}

// Models ship as lossless greyscale PNGs (one byte per pixel, row filter 0): inflate and drop the filter bytes.
async function unpackPng(buf, length) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength), idat = [];
  let p = 8, w = 0;
  while (p + 8 <= buf.length) {
    const len = dv.getUint32(p), t = String.fromCharCode(buf[p + 4], buf[p + 5], buf[p + 6], buf[p + 7]);
    if (t === 'IHDR') w = dv.getUint32(p + 8);
    else if (t === 'IDAT') idat.push(buf.subarray(p + 8, p + 8 + len));
    else if (t === 'IEND') break;
    p += 12 + len;
  }
  const rows = new Uint8Array(await new Response(new Blob(idat).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
  const out = new Uint8Array(length);
  for (let r = 0, o = 0; o < length; r++) {
    const n = Math.min(w, length - o), s = r * (w + 1) + 1;
    out.set(rows.subarray(s, s + n), o); o += n;
  }
  return out;
}

const T = {};
async function loadModel(spec, tag) {
  const key = spec.key;
  const t0 = now();
  const hit = await cacheGet(key, spec.total);
  if (hit) { T[tag + 'Cache'] = now() - t0; return hit; }
  const parts = await fetchAll(spec, tag);
  T[tag + 'Download'] = now() - t0;
  const t1 = now();
  post({ type: 'stage', tag, text: 'Unpacking ' + (spec.label || 'AI engine') });
  const model = new Uint8Array(spec.total);
  let o = 0;
  for (let i = 0; i < parts.length; i++) { const b = await unpackPng(parts[i], spec.lengths[i]); parts[i] = null; model.set(b, o); o += b.length; }
  T[tag + 'Unpack'] = now() - t1;
  cachePut(key, model);
  return model;
}

async function init(args) { await startRuntime(args); return { result: { t: { ...T } } }; }
function startRuntime({ backend: b, runtime }) {
  if (initP) return initP;
  initP = (async () => {
    backend = b;
    ort = b === 'webgpu' ? await import('./ort/ort.webgpu.bundle.min.js') : await import('./ort/ort.wasm.bundle.min.js');
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = 'error';
    if (b === 'webgpu') { try { ort.env.webgpu.powerPreference = 'high-performance'; } catch (e) { /* older runtime */ } }
    const t0 = now();
    ort.env.wasm.wasmBinary = await loadModel(runtime, 'runtime');
    T.runtime = now() - t0;
  })();
  initP.catch(() => { initP = null; });
  return initP;
}

async function session(name, spec, ep) {
  if (sessions[name]) return sessions[name];
  if (!sessionP[name]) {
    sessionP[name] = (async () => {
      const bytes = await loadModel(spec, name);
      post({ type: 'stage', tag: name, text: 'Starting ' + spec.label });
      const t0 = now();
      let s, used = ep;
      try {
        s = await ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: 'all' });
      } catch (err) {
        if (ep === 'wasm') throw err;
        post({ type: 'fallback', tag: name, message: String((err && err.message) || err) });
        s = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
        used = 'wasm';
      }
      T[name + 'Session'] = now() - t0;
      s.__ep = used;
      sessions[name] = s;
      return s;
    })();
    sessionP[name].catch(() => { delete sessionP[name]; });
  }
  return sessionP[name];
}

// ---------- cutout ----------
function prep(rgba, kind) {
  const n = 1024 * 1024, x = new Float32Array(3 * n);
  if (kind === 'imagenet') {
    const m0 = 0.485 * 255, m1 = 0.456 * 255, m2 = 0.406 * 255, s0 = 1 / (0.229 * 255), s1 = 1 / (0.224 * 255), s2 = 1 / (0.225 * 255);
    for (let i = 0, j = 0; i < n; i++, j += 4) { x[i] = (rgba[j] - m0) * s0; x[n + i] = (rgba[j + 1] - m1) * s1; x[2 * n + i] = (rgba[j + 2] - m2) * s2; }
  } else {
    for (let i = 0, j = 0; i < n; i++, j += 4) { x[i] = rgba[j] / 255 - 0.5; x[n + i] = rgba[j + 1] / 255 - 0.5; x[2 * n + i] = rgba[j + 2] / 255 - 0.5; }
  }
  return x;
}
async function cpuFallback(spec, err) {
  post({ type: 'fallback', tag: spec.name, message: String((err && err.message) || err) });
  try { await sessions[spec.name]?.release?.(); } catch (e) { /* already gone */ }
  delete sessions[spec.name]; delete sessionP[spec.name];
  return session(spec.name, spec, 'wasm');
}
async function runOnce(s, x) {
  const out = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, 1024, 1024]) });
  const o = out[s.outputNames[0]], data = new Float32Array(await o.getData());
  o.dispose?.();
  return data;
}
const badOutput = (d) => { for (let i = 0; i < d.length; i += 997) if (!Number.isFinite(d[i])) return true; return false; };
const epFor = (spec) => (backend === 'webgpu' && !spec.cpuOnly ? 'webgpu' : 'wasm');
async function warm({ spec }) {
  let s = await session(spec.name, spec, epFor(spec));
  // On a GPU the first run compiles its shaders; do it now so the real photo runs at full speed.
  if (s.__ep === 'webgpu' && !s.__warm) {
    post({ type: 'stage', tag: spec.name, text: 'Preparing your GPU' });
    const t0 = now();
    try { const d = await runOnce(s, new Float32Array(3 * 1024 * 1024)); if (badOutput(d)) throw new Error('GPU returned invalid numbers'); s.__warm = true; }
    catch (err) { s = await cpuFallback(spec, err); }
    T[spec.name + 'Warm'] = now() - t0;
  }
  return { result: { ep: s.__ep, t: { ...T } } };
}
async function matte({ rgba, spec }) {
  let s = await session(spec.name, spec, epFor(spec));
  const x = prep(rgba, spec.prep);
  post({ type: 'stage', tag: spec.name, text: s.__ep === 'webgpu' ? 'Finding the subject on your GPU' : 'Finding the subject' });
  const t0 = now();
  let src;
  try { src = await runOnce(s, x); if (s.__ep === 'webgpu' && badOutput(src)) throw new Error('GPU returned invalid numbers'); }
  catch (err) {
    if (s.__ep !== 'webgpu') throw err;
    s = await cpuFallback(spec, err);
    post({ type: 'stage', tag: spec.name, text: 'Finding the subject' });
    src = await runOnce(s, x);
  }
  const prob = src;
  if (spec.logits) for (let i = 0; i < prob.length; i++) prob[i] = 1 / (1 + Math.exp(-prob[i]));
  s.__warm = true;
  T[spec.name + 'Run'] = now() - t0;
  return { result: { prob, ep: s.__ep, t: { ...T } }, transfer: [prob.buffer] };
}

// ---------- click-select (MobileSAM) ----------
async function samWarm({ enc, dec }) {
  await session('samEnc', enc, backend === 'webgpu' ? 'webgpu' : 'wasm');
  await session('samDec', dec, 'wasm');
  return { result: { t: { ...T } } };
}
async function samEncode({ rgba, w, h, enc, dec }) {
  const s = await session('samEnc', enc, backend === 'webgpu' ? 'webgpu' : 'wasm');
  await session('samDec', dec, 'wasm');
  const x = new Float32Array(w * h * 3);
  for (let i = 0, j = 0, k = 0; i < w * h; i++, j += 4, k += 3) { x[k] = rgba[j]; x[k + 1] = rgba[j + 1]; x[k + 2] = rgba[j + 2]; }
  post({ type: 'stage', tag: 'samEnc', text: 'Preparing click-select' });
  const t0 = now();
  const out = await s.run({ input_image: new ort.Tensor('float32', x, [h, w, 3]) });
  const e = out.image_embeddings;
  samEmb = new ort.Tensor('float32', new Float32Array(await e.getData()), [1, 256, 64, 64]);
  e.dispose?.();
  samSize = [h, w];
  T.samEncode = now() - t0;
  return { result: { t: { ...T } } };
}
async function samDecode({ points, labels }) {
  if (!samEmb) throw new Error('Click-select is not ready yet');
  const s = sessions.samDec, k = points.length + 1;
  const pts = new Float32Array(k * 2), lab = new Float32Array(k);
  points.forEach((p, i) => { pts[2 * i] = p[0]; pts[2 * i + 1] = p[1]; lab[i] = labels[i]; });
  lab[k - 1] = -1;
  const out = await s.run({
    image_embeddings: samEmb,
    point_coords: new ort.Tensor('float32', pts, [1, k, 2]),
    point_labels: new ort.Tensor('float32', lab, [1, k]),
    mask_input: new ort.Tensor('float32', new Float32Array(256 * 256), [1, 1, 256, 256]),
    has_mask_input: new ort.Tensor('float32', new Float32Array(1), [1]),
    orig_im_size: new ort.Tensor('float32', new Float32Array(samSize), [2])
  });
  const masks = new Float32Array(out.low_res_masks.data);
  const iou = Array.from(out.iou_predictions.data);
  return { result: { masks, iou }, transfer: [masks.buffer] };
}

// Which of these files are already stored on this device (no download needed)?
async function probe({ keys }) {
  const c = await openCache(), have = [];
  if (c) for (const k of keys) { try { if (await c.match(k)) have.push(k); } catch (e) { /* ignore */ } }
  return { result: have };
}

const handlers = { init, warm, matte, probe, samWarm, samEncode, samDecode, clearSam: async () => { samEmb = null; return { result: true }; } };

// One job at a time per worker: the runtime must not run two models of this worker at once.
let chain = Promise.resolve();
self.onmessage = (ev) => {
  const { id, cmd, args } = ev.data;
  chain = chain.then(async () => {
    try {
      const { result, transfer } = await handlers[cmd](args || {});
      post({ type: 'done', id, result }, transfer);
    } catch (err) {
      post({ type: 'error', id, message: String((err && err.message) || err) });
    }
  });
};
