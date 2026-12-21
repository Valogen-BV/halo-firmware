#!/usr/bin/env python3
# Copyright (c) 2026 Valogen BV
# SPDX-License-Identifier: Apache-2.0
"""Packs a llama2.c checkpoint and tokenizer into a tinylm weight blob.

  tinylm_pack.py --model stories260K.bin --tokenizer tok512.bin --out weights.bin
  tinylm_pack.py --synthetic --out weights.bin   # random weights, same shape

Only the Python standard library is used, since the firmware build runs it.
"""
import argparse
import random
import struct


def read_checkpoint(path):
    data = open(path, "rb").read()
    dim, hidden, layers, heads, kv_heads, vocab, seq = struct.unpack_from("<7i", data, 0)
    if vocab < 0:
        raise SystemExit("checkpoints with a separate output layer are not supported")
    shape = dict(dim=dim, hidden=hidden, layers=layers, heads=heads,
                 kv_heads=kv_heads, vocab=vocab, seq=seq)
    at = 28

    def take(count):
        nonlocal at
        values = struct.unpack_from(f"<{count}f", data, at)
        at += 4 * count
        return values

    return shape, take


def random_checkpoint(seed):
    shape = dict(dim=64, hidden=172, layers=5, heads=8, kv_heads=4, vocab=512, seq=512)
    rng = random.Random(seed)
    return shape, lambda count: [rng.gauss(0.0, 0.2) for _ in range(count)]


def read_tokenizer(path, vocab):
    data = open(path, "rb").read()
    at, tokens = 4, []
    for _ in range(vocab):
        score, size = struct.unpack_from("<fi", data, at)
        at += 8
        tokens.append((score, data[at:at + size]))
        at += size
    return tokens


def random_tokenizer(vocab, seed):
    rng = random.Random(seed)
    tokens = [(0.0, b"<unk>"), (0.0, b"\n<s>\n"), (0.0, b"\n</s>\n")]
    tokens += [(0.0, b"<0x%02X>" % b) for b in range(256)]
    seen = {t for _, t in tokens}
    for text in [b" "] + [bytes([c]) for c in range(33, 127)]:
        seen.add(text)
        tokens.append((-float(len(tokens)), text))
    while len(tokens) < vocab:
        text = bytes(rng.choice(b"abcdefghijklmnopqrstuvwxyz ") for _ in range(rng.randint(2, 6)))
        if text not in seen:
            seen.add(text)
            tokens.append((-float(len(tokens)), text))
    return tokens


def pack_matrix(values, rows, cols, group, bits):
    top = 127 if bits == 8 else 7
    out = bytearray()
    for r in range(rows):
        row = values[r * cols:(r + 1) * cols]
        scales, quantised = [], []
        for g in range(0, cols, group):
            part = row[g:g + group]
            scale = max(abs(v) for v in part) / top
            # round the scale first, so the values make up for its error
            scale = struct.unpack("<e", struct.pack("<e", scale))[0]
            scales.append(scale)
            quantised += [max(-top, min(top, round(v / scale))) if scale else 0 for v in part]
        line = struct.pack(f"<{len(scales)}e", *scales)
        if bits == 8:
            line += struct.pack(f"<{cols}b", *quantised)
        else:
            quantised += [0] * (cols & 1)
            line += bytes((quantised[i] & 15) | (quantised[i + 1] & 15) << 4
                          for i in range(0, len(quantised), 2))
        out += line + b"\0" * (len(line) & 1)
    return bytes(out)


def pack(shape, take, tokens, group, bits, emb_bits, synthetic):
    dim, hidden, layers = shape["dim"], shape["hidden"], shape["layers"]
    kv_dim = dim // shape["heads"] * shape["kv_heads"]
    # the order of the llama2.c checkpoint: each kind of weight for all layers
    emb = take(shape["vocab"] * dim)
    rms_att = take(layers * dim)
    kinds = {}
    for name, rows, cols in (("wq", dim, dim), ("wk", kv_dim, dim), ("wv", kv_dim, dim), ("wo", dim, dim)):
        kinds[name] = (rows, cols, [take(rows * cols) for _ in range(layers)])
    rms_ffn = take(layers * dim)
    for name, rows, cols in (("w1", hidden, dim), ("w2", dim, hidden), ("w3", hidden, dim)):
        kinds[name] = (rows, cols, [take(rows * cols) for _ in range(layers)])
    rms_final = take(dim)

    text = b"".join(t for _, t in tokens)
    offsets = [0]
    for _, t in tokens:
        offsets.append(offsets[-1] + len(t))

    body = struct.pack(f"<{len(tokens)}f", *(s for s, _ in tokens))
    for norm in (rms_att, rms_ffn, rms_final):
        body += struct.pack(f"<{len(norm)}f", *norm)
    body += struct.pack(f"<{len(offsets)}H", *offsets) + text + b"\0" * (len(text) & 1)
    body += pack_matrix(emb, shape["vocab"], dim, group, emb_bits)
    for layer in range(layers):
        for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
            rows, cols, per_layer = kinds[name]
            body += pack_matrix(per_layer[layer], rows, cols, group, bits)
    body += b"\0" * (-len(body) % 4)

    header = struct.pack("<4s8HBBHI", b"TLM1", dim, hidden, layers, shape["heads"],
                         shape["kv_heads"], shape["vocab"], shape["seq"], group,
                         bits, emb_bits, int(synthetic), len(text))
    return header + struct.pack("<I", len(header) + 4 + len(body)) + body


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model")
    p.add_argument("--tokenizer")
    p.add_argument("--synthetic", action="store_true", help="random weights and tokens, to measure sizes")
    p.add_argument("--bits", type=int, choices=(4, 8), default=4)
    p.add_argument("--emb-bits", type=int, choices=(4, 8), default=8)
    p.add_argument("--group", type=int, default=32)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.synthetic:
        shape, take = random_checkpoint(a.seed)
        tokens = random_tokenizer(shape["vocab"], a.seed)
    elif a.model and a.tokenizer:
        shape, take = read_checkpoint(a.model)
        tokens = read_tokenizer(a.tokenizer, shape["vocab"])
    else:
        p.error("give --model and --tokenizer, or --synthetic")
    blob = pack(shape, take, tokens, a.group, a.bits, a.emb_bits, a.synthetic)
    open(a.out, "wb").write(blob)
    print(f"tinylm: {'SYNTHETIC ' if a.synthetic else ''}{len(blob)} bytes, {a.bits}-bit weights, {a.emb_bits}-bit embedding")


if __name__ == "__main__":
    main()
