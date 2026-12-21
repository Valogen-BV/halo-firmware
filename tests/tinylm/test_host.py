#!/usr/bin/env python3
# Copyright (c) 2026 Valogen BV
# SPDX-License-Identifier: Apache-2.0
"""Compares tinylm.c with a plain floating point model in Python, on a host computer.

  test_host.py                                 # random weights
  test_host.py stories260K.bin tok512.bin      # the real model
"""
import cmath
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.join(HERE, "../../modules/halo")
sys.path.insert(0, os.path.join(MODULE, "scripts"))
import tinylm_pack as tp  # noqa: E402

TOKENS = [1, 300, 45, 7, 511, 260, 99, 402]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def reference(shape, take, tokens):
    d, h, n_layers, heads = shape["dim"], shape["hidden"], shape["layers"], shape["heads"]
    hd = d // heads
    kvd, share = hd * shape["kv_heads"], heads // shape["kv_heads"]

    def mats(rows, cols):
        out = []
        for _ in range(n_layers):
            flat = take(rows * cols)
            out.append([flat[r * cols:(r + 1) * cols] for r in range(rows)])
        return out

    flat = take(shape["vocab"] * d)
    emb = [flat[r * d:(r + 1) * d] for r in range(shape["vocab"])]
    att_norm = [take(d) for _ in range(n_layers)]
    wq, wk, wv, wo = mats(d, d), mats(kvd, d), mats(kvd, d), mats(d, d)
    ffn_norm = [take(d) for _ in range(n_layers)]
    w1, w2, w3 = mats(h, d), mats(d, h), mats(h, d)
    last_norm = take(d)

    def mul(m, x):
        return [dot(row, x) for row in m]

    def norm(x, w):
        r = math.sqrt(dot(x, x) / len(x) + 1e-5)
        return [a * b / r for a, b in zip(x, w)]

    def turn(head, pos):  # rotary embedding with complex numbers
        out = []
        for i in range(0, hd, 2):
            z = complex(head[i], head[i + 1]) * cmath.exp(1j * pos / 10000 ** (i / hd))
            out += [z.real, z.imag]
        return out

    def split(v):
        return [v[i:i + hd] for i in range(0, len(v), hd)]

    cache = [([], []) for _ in range(n_layers)]
    result = []
    for pos, token in enumerate(tokens):
        x = list(emb[token])
        for layer in range(n_layers):
            a = norm(x, att_norm[layer])
            q = [turn(v, pos) for v in split(mul(wq[layer], a))]
            keys, values = cache[layer]
            keys.append([turn(v, pos) for v in split(mul(wk[layer], a))])
            values.append(split(mul(wv[layer], a)))
            joined = []
            for i in range(heads):
                scores = [dot(q[i], k[i // share]) / math.sqrt(hd) for k in keys]
                top = max(scores)
                e = [math.exp(s - top) for s in scores]
                joined += [sum(w * v[i // share][c] for w, v in zip(e, values)) / sum(e) for c in range(hd)]
            x = [p + r for p, r in zip(x, mul(wo[layer], joined))]
            a = norm(x, ffn_norm[layer])
            gate = [u / (1 + math.exp(-u)) * w for u, w in zip(mul(w1[layer], a), mul(w3[layer], a))]
            x = [p + r for p, r in zip(x, mul(w2[layer], gate))]
        result.append(mul(emb, norm(x, last_norm)))
    return result


def correlation(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    a, b = [x - ma for x in a], [x - mb for x in b]
    return dot(a, b) / math.sqrt(dot(a, a) * dot(b, b))


def main():
    files = sys.argv[1:3]
    source = (lambda: tp.read_checkpoint(files[0])) if files else (lambda: tp.random_checkpoint(1))
    want = reference(*source(), TOKENS)
    shape = source()[0]
    vocab = tp.read_tokenizer(files[1], shape["vocab"]) if files else tp.random_tokenizer(shape["vocab"], 1)
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "host")
        subprocess.check_call(["cc", "-O2", "-Wall", "-Wextra", "-fsanitize=address,undefined",
                               "-I", os.path.join(MODULE, "include"),
                               os.path.join(MODULE, "src/tinylm.c"), os.path.join(HERE, "host_logits.c"),
                               "-lm", "-o", exe])
        for bits, emb_bits, least in ((8, 8, 0.995), (4, 8, 0.8), (4, 4, 0.7)):
            blob = os.path.join(tmp, "w.bin")
            with open(blob, "wb") as f:
                f.write(tp.pack(*source(), vocab, 32, bits, emb_bits, not files))
            out = subprocess.check_output([exe, blob, "logits", *map(str, TOKENS)], text=True)
            got = [[float(v) for v in line.split()] for line in out.splitlines()]
            c = [correlation(a, b) for a, b in zip(want, got)]
            same = sum(a.index(max(a)) == b.index(max(b)) for a, b in zip(want, got))
            good = min(c) >= least
            ok = ok and good
            print(f"{bits}-bit, embedding {emb_bits}-bit, {os.path.getsize(blob)} bytes: "
                  f"lowest correlation {min(c):.4f}, same top token {same}/{len(c)} {'ok' if good else 'FAIL'}")
            subprocess.check_output([exe, blob, "Once upon a time"])
        # the packed tokenizer must split and rejoin text without loss
        for text in ("Once upon a time", "Zoë says hi!\n", ""):
            out = subprocess.run([exe, blob, text], capture_output=True, check=True).stdout
            good = out.startswith(text.encode())
            ok = ok and good
            print(f"round trip {text!r}: {'ok' if good else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
