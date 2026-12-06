"""Pack any binary file (an ONNX model, a .wasm runtime) into lossless greyscale PNGs.

Some static hosts only serve web file types, so the app ships its models as PNG
images: one byte per pixel, 8192 pixels per row, row filter 0, deflate level 9.
worker.js reverses this exactly (inflate, drop each row's filter byte, trim).
Files larger than about 31 MB are split into several PNGs (GitHub and many
hosts limit single files).

Usage: python tools/pngpack.py <input file> <output dir> <name>
Prints the JSON entry to paste into PACKS in index.html, e.g.
  python tools/pngpack.py birefnet_fp16w.onnx . birefnet
"""
import json
import os
import struct
import sys
import zlib


def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)


def pack(src, outdir, prefix, part_raw=31_000_000, width=8192):
    data = open(src, 'rb').read()
    parts = []
    os.makedirs(os.path.join(outdir, 'models'), exist_ok=True)
    for i, off in enumerate(range(0, len(data), part_raw)):
        piece = data[off:off + part_raw]
        n = len(piece)
        h = -(-n // width)
        padded = piece + b'\0' * (h * width - n)
        rows = b''.join(b'\0' + padded[r * width:(r + 1) * width] for r in range(h))
        z = zlib.compress(rows, 9)
        png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, h, 8, 0, 0, 0, 0))
        for k in range(0, len(z), 8 << 20):
            png += chunk(b'IDAT', z[k:k + (8 << 20)])
        png += chunk(b'IEND', b'')
        name = f'models/{prefix}.{i}.png'
        with open(os.path.join(outdir, name), 'wb') as f:
            f.write(png)
        parts.append((name, len(png), n))
    return {'files': [p[0] for p in parts], 'lengths': [p[2] for p in parts],
            'bytes': sum(p[1] for p in parts), 'total': len(data)}


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    print(json.dumps({sys.argv[3]: pack(sys.argv[1], sys.argv[2], sys.argv[3])}))
