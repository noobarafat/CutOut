# Cutout: AI background remover that runs in your browser

Cutout removes photo backgrounds on your own device. Nothing is uploaded, the
result is a full-resolution transparent PNG, and every pixel you keep is
byte-for-byte identical to the original.

Open `index.html` from any static web host (GitHub Pages works) and drop in a photo.

## Features

- **Automatic cutout** as soon as a photo opens.
  - **Best**: BiRefNet, the most accurate open model that fits in a browser; it keeps fine hair strands.
  - **Fast**: RMBG-1.4.
- **GPU when available.** Uses WebGPU and falls back to the CPU (WebAssembly) by itself if the GPU is missing or fails.
- **Click-select** (MobileSAM). Point at a part the AI missed to preview it, then click to add it back or remove it. Selection size can be Best, Small, Medium or Large.
- **Brushes.** Keep, Erase, and Refine hair, which snaps the cutout to the strands under the brush with a colour guided filter at full resolution.
- **Snap edges to the photo.** AI masks are fitted to the full-resolution image, not just upscaled.
- **Checking tools.** Overlay view (removed areas turn red), black/white/green/red backgrounds to spot halos, zoom to 1:1, and undo/redo.
- **Lossless export.**
  - Full-resolution PNG written by the page's own encoder, so nothing is premultiplied or re-compressed.
  - The source ICC colour profile is embedded.
  - Fully transparent pixels are zeroed; every other pixel keeps its exact original RGB.
  - A mask PNG can be exported too.
- **Fast repeat use.**
  - Models are stored on the device (Cache Storage) after the first download.
  - The engine starts warming when you click "Choose photo" or drag a file over the page.
  - On a GPU, a warm-up run compiles the shaders before your photo arrives.
  - The cutout model and click-select run in two workers side by side.

## Speed

Measured on a slow 2-core test machine with no GPU (Chrome, single-threaded WebAssembly):

| Step | Time |
|---|---|
| Photo opened → cutout done, Fast (8 MP photo) | 13–17 s |
| AI step, Best (BiRefNet) on CPU | ~35 s |
| Edge fitting, 8 MP | 0.5 s |
| Loading models on a return visit | 0.2 s |

On a GPU, published measurements for BiRefNet-lite at 1024 px range from about
0.7 s (RTX 4090) to a few seconds, so expect roughly 1–5 s per photo.

## Run it locally

The page needs to be served over http(s), not opened as a file, because it uses
module workers and `fetch`:

```bash
python3 -m http.server 8000
# open http://localhost:8000
```

`localhost` counts as a secure context, so WebGPU works there too.

## Deploy on GitHub Pages

Settings → Pages → Build and deployment → Deploy from a branch → `main` / `(root)`.
The site is about 190 MB, within GitHub Pages limits. Exports use a normal
browser download. Inside a Claude artifact, the page uses Claude's downloads
capability instead.

## How the files fit together

```
index.html          the whole app: UI, canvas editor, edge fitting, PNG encoder
worker.js           inference worker (two instances: cutout and click-select)
ort/                ONNX Runtime Web 1.31.1 JavaScript bundles (CPU and WebGPU)
models/*.png        models and WebAssembly runtimes, packed losslessly as PNG images
tools/pack_fp16.py  store weights as float16, compute in float32 (half the download)
tools/pngpack.py    pack a binary file into PNGs and print its manifest entry
```

### Why are the models PNG files?

Some static hosts (including the Claude artifact host this was first built on)
only serve web file types. Each model is stored as a greyscale PNG with one byte
per pixel. The worker inflates it and strips the row filter bytes to get the
exact original file back. The packing doesn't change the model at all. The
WebAssembly runtimes also compress about 4× this way.

## Rebuilding the models

```bash
pip install onnx numpy

# Best: BiRefNet_lite, browser-ready export (deformable conv as GridSample, static 1024 px)
#   https://huggingface.co/CoderViking/birefnet-lite-onnx  -> birefnet-lite-1024.onnx
python tools/pack_fp16.py birefnet-lite-1024.onnx /tmp/birefnet.onnx
python tools/pngpack.py /tmp/birefnet.onnx . birefnet

# Fast: RMBG-1.4   https://huggingface.co/briaai/RMBG-1.4  -> onnx/model.onnx
python tools/pack_fp16.py model.onnx /tmp/rmbg.onnx
python tools/pngpack.py /tmp/rmbg.onnx . rmbg

# Click-select: MobileSAM encoder + SAM decoder   https://huggingface.co/Heliosoph/sam-onnx
python tools/pack_fp16.py mobile_sam_image_encoder.onnx /tmp/enc.onnx
python tools/pngpack.py /tmp/enc.onnx . msam-enc
python tools/pack_fp16.py sam_mask_decoder_multi.onnx /tmp/dec.onnx
python tools/pngpack.py /tmp/dec.onnx . msam-dec

# Runtimes, from the onnxruntime-web@1.31.1 npm package (dist/)
python tools/pngpack.py ort-wasm-simd-threaded.wasm . rt-cpu
python tools/pngpack.py ort-wasm-simd-threaded.asyncify.wasm . rt-gpu
```

Paste each printed entry into `PACKS` near the top of the script in `index.html`
under its key: `birefnet`, `rmbg`, `samEnc`, `samDec`, `rtWasm`, `rtGpu`. Then
bump the `?v2` cache key in `spec()` so returning visitors download the new
files.

Notes from testing:

- The stock `onnx-community/BiRefNet_lite-ONNX` export needs more than 6 GB of
  memory and crashes in browsers. Use the GridSample export above.
- An 8-bit (int8) RMBG-1.4 was 30% faster on CPU but left a visible haze on flat
  backgrounds, so the full-precision model is used.

## Licences and credits

| Part | Licence |
|---|---|
| BiRefNet (Zheng Peng et al.), export by CoderViking | MIT |
| RMBG-1.4 by BRIA AI | bria-rmbg-1.4: **free for non-commercial use only**. License it from BRIA, or remove the Fast option, before commercial use |
| MobileSAM (Chaoning Zhang et al.) and Segment Anything decoder (Meta) | Apache 2.0 |
| ONNX Runtime Web (Microsoft) | MIT, see `ort/LICENSE-onnxruntime.txt` |

The app's own code (`index.html`, `worker.js`, `tools/`) has no licence file yet,
which means all rights are reserved by default. Add one (for example MIT) if you
want others to reuse it.

## Known limits

- Without WebGPU the app runs on one CPU core. Using more cores needs
  cross-origin isolation headers, which GitHub Pages can't set.
- Semi-transparent edge pixels keep a little of the old background colour. There
  is no colour decontamination yet.
- 16-bit images are reduced to 8-bit by the browser. HEIC works only where the
  browser can decode it.
