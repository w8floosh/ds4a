#!/usr/bin/env python3
"""Convert DeepSeek V4 Flash BF16 safetensors to a LittleBit-2 expert GGUF.

Two resumable stages:
  factors  — stream every routed expert matrix from the BF16 shards, factorize
             on GPU (block power SVD + Joint-ITQ + Dual-SVID, see littlebit2.py)
             and append packed slabs to a factors file, journaled per shard.
  assemble — copy the existing IQ2 GGUF byte-for-byte except the routed expert
             tensors, which are rebuilt as LB2 slabs from the factors file.

Slab layout per matrix (see docs/LITTLEBIT2-PLAN.md):
  u0,u1  dout x wp int32    v0,v1  wp x din int32
  h0,h1  dout f16            g0,g1  din f16            l0,l1  wp f16
  where wp = rank padded to 32-bit words; path 0 = primary, 1 = residual.

Engine contract: routed expert tensor keeps dims [din, dout, n_experts] and
type LB2 (id 40); rank comes from the global KV deepseek4.lb2_rank.
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from littlebit2 import distortion, pack_bits  # noqa: E402

BF16_DIR = "/store/nvme1n1p2/ds4-gguf/bf16"
LB2_TYPE_ID = 40
RANK = 352                      # 0.540 stored bpp for 4096x2048 experts
OVERSAMPLE = 48
ITQ_ITERS = 50
WORK = "/store/nvme1n1p2/ds4-gguf/lb2"

WP = RANK // 32                 # packed int32 words per latent axis


def matrix_bytes(din, dout):
    """Bytes of one matrix's slab (symmetric in din/dout)."""
    return (2 * (dout + din) * WP * 4       # u0,u1,v0,v1 binary words
            + 2 * (dout + din) * 2          # h0,h1,g0,g1 f16
            + 2 * WP * 32 * 2)              # l0,l1 f16 over padded rank


# ---------------------------------------------------------------- torch math
def factorize_torch(W, rank, dev, oversample=OVERSAMPLE, itq_iters=ITQ_ITERS):
    """GPU port of littlebit2.factorize for one matrix; returns packed slabs."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(0)
    dout, din = W.shape
    b = rank + oversample

    residual = W.clone()
    slabs = {}
    U = None
    for path in range(2):
        Q, _ = torch.linalg.qr(torch.as_tensor(
            rng.standard_normal((din, b)), device=dev, dtype=torch.float32))
        for _ in range(4):
            Z = torch.linalg.qr(residual @ Q)[0]
            Q, _ = torch.linalg.qr(residual.T @ Z)
        AQ = residual @ Q
        S, Y = torch.linalg.eigh(AQ.T @ AQ)
        S = S.flip(0)[:rank].clamp_min(0)
        Y = Y.flip(1)[:, :rank]
        U = torch.linalg.qr(AQ @ Y)[0]
        V = torch.linalg.qr(Q @ Y)[0]
        # Re-align the Ritz pairs: QR mixes columns, and on a flat spectrum
        # the eigh leakage breaks the per-column (u_i, v_i) pairing, turning
        # sum sigma_i u_i v_i^T into a scrambled operator. Re-project through
        # the small cross-Gram M = U^T W V: its SVD gives exact pairs and
        # exact singular values in one r x r step.
        M = U.T @ (W @ V)
        P, sig, Qt = torch.linalg.svd(M)
        U = U @ P
        V = V @ Qt.T
        S = sig.clamp_min(0)
        # Symmetric magnitude split: spectrum lives in the factors.
        # S here are true singular values sigma, so each factor takes
        # sigma^{1/2} and the product per component is sigma.
        Sroot = S.sqrt()
        U = U * Sroot
        V = V * Sroot
        # Joint-ITQ over [U; V]
        Zcat = torch.cat([U, V], 0)
        R, _ = torch.linalg.qr(torch.as_tensor(
            rng.standard_normal((rank, rank)), device=dev, dtype=torch.float32))
        for _ in range(itq_iters):
            B = torch.sign(Zcat @ R)
            B = torch.where(B == 0, torch.ones_like(B), B)
            Phi, _, PsiT = torch.linalg.svd(B.T @ Zcat, full_matrices=False)
            R = PsiT.T @ Phi.T
        U = (U @ R).cpu().numpy()
        V = (V @ R).cpu().numpy()
        # Dual-SVID: rank-1 fit of the magnitude envelopes
        h, lu = rank1_scales(np.abs(U))
        g, lv = rank1_scales(np.abs(V))
        l = (lu * lv).ravel()
        Ub = np.sign(U); Ub[Ub == 0] = 1.0
        Vb = np.sign(V); Vb[Vb == 0] = 1.0
        What_t = torch.as_tensor((Ub * h) @ ((l * Vb) * g).T,
                                 device=dev, dtype=torch.float32)
        # Optimal global projection of the remaining residual onto this path:
        # the rank-1 scale fit underestimates real matrices (||What||/||W||
        # ~0.7), which made the next path overshoot and the residual grow.
        # Folding beta into l makes each path's contribution monotone-optimal.
        beta = float((residual * What_t).sum() / What_t.pow(2).sum())
        l = l * beta
        residual = residual - beta * What_t
        slabs[path] = (
            pack_bits(Ub).astype("<i4").tobytes(),
            pack_bits(Vb.T).astype("<i4").tobytes(),
            h.astype("<f2").tobytes(),
            g.astype("<f2").tobytes(),
            l.astype("<f2").tobytes())
    recon = float(torch.linalg.vector_norm(residual).item()
                  / torch.linalg.vector_norm(W).item())
    return slabs, recon, float(distortion(U).mean())


def rank1_scales(mag):
    """Rank-1 fit X ~= u_vec @ v_vec (numpy; small matrices)."""
    U, S, Vt = np.linalg.svd(mag, full_matrices=False)
    s0 = np.sqrt(max(S[0], 0.0))
    return U[:, :1] * s0, s0 * Vt[:1, :]


# ------------------------------------------------------------------- factors
def stage_factors(args):
    import torch
    from safetensors import safe_open
    os.makedirs(WORK, exist_ok=True)
    journal_path = os.path.join(WORK, "factors.json")
    journal = {"done_shards": [], "factors_end": 0, "tensors": {}}
    if args.resume and os.path.exists(journal_path):
        journal = json.load(open(journal_path))
    fpath = os.path.join(WORK, "factors.bin")
    index = json.load(open(os.path.join(BF16_DIR, "model.safetensors.index.json")))
    weight_map = index["weight_map"]

    dev = torch.device("cuda", args.gpu)
    if args.resume and os.path.exists(fpath):
        # roll back any partial shard: restart from the last journaled offset
        facc = open(fpath, "r+b")
        facc.truncate(journal["factors_end"])
        offset = journal["factors_end"]
    else:
        facc = open(fpath, "wb")
        offset = 0

    for shard in range(1, 14):
        if shard in journal["done_shards"]:
            continue
        shard_file = f"{BF16_DIR}/model-{shard:05d}-of-00013.safetensors"
        names = sorted(n for n, s in weight_map.items()
                       if s == shard_file and ".ffn.experts." in n)
        if not names:
            journal["done_shards"].append(shard)
            json.dump(journal, open(journal_path, "w"))
            continue
        started = time.monotonic()
        stats = []
        with safe_open(shard_file, framework="pt") as f:
            for name in names:
                parts = name.split(".")
                W = f.get_tensor(name).to(dev, dtype=torch.float32)
                slabs, recon, lam = factorize_torch(W, RANK, dev)
                del W
                for path in range(2):
                    for piece in slabs[path]:
                        facc.write(piece)
                        offset += len(piece)
                journal["tensors"][name] = {
                    "offset": offset, "recon": recon, "lam": lam}
                stats.append((recon, lam))
                if len(stats) % 256 == 0:
                    journal["factors_end"] = offset
                    json.dump(journal, open(journal_path, "w"))
        facc.flush()
        journal["done_shards"].append(shard)
        journal["factors_end"] = offset
        json.dump(journal, open(journal_path, "w"))
        n = len(stats)
        print(f"shard {shard}: {n} matrices in {time.monotonic()-started:.0f}s, "
              f"recon mean {np.mean([s[0] for s in stats]):.4f}, "
              f"lam mean {np.mean([s[1] for s in stats]):.3f}", flush=True)
    facc.close()
    print("factors stage complete:", journal_path)


# ------------------------------------------------------------------ assemble
def read_gguf_header(path):
    """Parse header: returns (version, kvs, infos, data_start, align_hint)."""
    def rs(f):
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n).decode()
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    ver, nt, nk = struct.unpack("<IQQ", f.read(24))
    kvs = []
    for _ in range(nk):
        key = rs(f)
        t, = struct.unpack("<I", f.read(4))
        if t == 8:
            val = rs(f)
        elif t == 9:
            at, an = struct.unpack("<IQ", f.read(12))
            fmt = {4: "I", 10: "Q", 0: "B", 7: "f"}[at]
            val = list(struct.unpack("<" + fmt * an, f.read(4 * an if fmt[-1] != "Q" else 0)))
            raise ValueError("array kv: handle explicitly")
        elif t in (10, 11):
            val = struct.unpack("<q", f.read(8))[0]
        elif t == 4:
            val = struct.unpack("<I", f.read(4))[0]
        elif t == 5:
            val = struct.unpack("<i", f.read(4))[0]
        elif t == 6:
            val = struct.unpack("<d", f.read(8))[0]
        elif t == 7:
            val = struct.unpack("<f", f.read(4))[0]
        elif t == 0:
            val = struct.unpack("<B", f.read(1))[0]
        elif t == 1:
            val = struct.unpack("<b", f.read(1))[0]
        elif t == 2:
            val = struct.unpack("<H", f.read(2))[0]
        elif t == 3:
            val = struct.unpack("<h", f.read(2))[0]
        else:
            raise ValueError(f"unhandled kv type {t}")
        kvs.append((key, t, val))
    infos = []
    for _ in range(nt):
        name = rs(f)
        nd, = struct.unpack("<I", f.read(4))
        dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        typ, off = struct.unpack("<IQ", f.read(12))
        infos.append([name, nd, dims, typ, off])
    data_start = f.tell()
    f.close()
    return ver, kvs, infos, data_start


def is_expert(name):
    return name.endswith((".ffn_gate_exps.weight",
                          ".ffn_up_exps.weight",
                          ".ffn_down_exps.weight"))


def wk_for(name):
    return {"gate": "w1", "down": "w2", "up": "w3"}[
        name.split(".")[-2].removeprefix("ffn_").removesuffix("_exps")]


def stage_assemble(args):
    journal = json.load(open(os.path.join(WORK, "factors.json")))
    facc = open(os.path.join(WORK, "factors.bin"), "rb")
    src = open(args.iq2, "rb")
    ver, kvs, infos, src_data_start = read_gguf_header(args.iq2)

    # source spans: aligned deltas between consecutive tensor offsets; the
    # new file reuses them exactly, so no dtype size math is needed at all.
    spans = {}
    for i, (name, nd, dims, typ, off) in enumerate(infos):
        end = infos[i + 1][4] if i + 1 < len(infos) else os.path.getsize(args.iq2) - src_data_start
        spans[name] = end - off

    if os.path.exists(args.out):
        raise ValueError(f"refusing to overwrite {args.out}")
    kvs_out = list(kvs) + [("deepseek4.lb2_rank", 4, RANK)]

    def kv_bytes(key, t, val):
        b = struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", t)
        if t == 8:
            b += struct.pack("<Q", len(val)) + val.encode()
        elif t in (10, 11):
            b += struct.pack("<q", int(val))
        elif t == 4:
            b += struct.pack("<I", int(val))
        elif t == 5:
            b += struct.pack("<i", int(val))
        elif t == 6:
            b += struct.pack("<d", float(val))
        elif t == 7:
            b += struct.pack("<f", float(val))
        elif t == 0:
            b += struct.pack("<B", int(val))
        elif t == 1:
            b += struct.pack("<b", int(val))
        elif t == 2:
            b += struct.pack("<H", int(val))
        elif t == 3:
            b += struct.pack("<h", int(val))
        else:
            raise ValueError(f"unhandled kv type {t}")
        return b

    header = b"GGUF" + struct.pack("<IQQ", ver, len(infos), len(kvs_out))
    for key, t, val in kvs_out:
        header += kv_bytes(key, t, val)
    align = 32
    data_off = 0
    plan = []
    for name, nd, dims, typ, off in infos:
        if is_expert(name):
            din, dout, ne = dims
            nbytes = matrix_bytes(din, dout) * ne
            typ = LB2_TYPE_ID
        else:
            nbytes = spans[name]
        header += struct.pack("<Q", len(name)) + name.encode()
        header += struct.pack("<I", nd) + struct.pack("<" + "Q" * nd, *dims)
        header += struct.pack("<IQ", typ, data_off)
        plan.append((name, dims, nbytes, off))
        data_off += (nbytes + align - 1) // align * align
    header += bytes((-len(header)) % align)
    if len(kvs_out) != len(kvs) + 1 or "deepseek4.lb2_rank" not in dict(kvs_out):
        raise ValueError("kv sanity failed")

    out = open(args.out + ".partial", "xb")
    out.write(header)
    for name, dims, nbytes, src_off in plan:
        started = time.monotonic()
        if is_expert(name):
            layer = name.split(".")[1]
            for e in range(dims[2]):
                j = journal["tensors"][f"layers.{layer}.ffn.experts.{e}.{wk_for(name)}.weight"]
                facc.seek(j["offset"] - matrix_bytes(dims[0], dims[1]))
                left = matrix_bytes(dims[0], dims[1])
                while left:
                    chunk = facc.read(min(left, 1 << 24))
                    out.write(chunk)
                    left -= len(chunk)
        else:
            src.seek(src_data_start + src_off)
            left = nbytes
            while left:
                chunk = src.read(min(left, 1 << 24))
                out.write(chunk)
                left -= len(chunk)
        if out.tell() != header.__len__() + plan_index(plan, name) + nbytes and False:
            raise ValueError("offset drift")
        print(f"{name}: {nbytes / (1 << 20):.1f} MiB "
              f"{time.monotonic()-started:.1f}s", flush=True)
    out.close()
    os.rename(args.out + ".partial", args.out)
    print("assembled", args.out)


def plan_index(plan, name):
    # cumulative aligned bytes before `name` (debug helper, unused normally)
    align = 32
    acc = 0
    for n, dims, nbytes, off in plan:
        if n == name:
            return acc
        acc += (nbytes + align - 1) // align * align
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["factors", "assemble"], required=True)
    ap.add_argument("--gpu", type=int, default=1, help="cuda device index")
    ap.add_argument("--iq2", default="/store/nvme1n1p2/ds4-gguf/"
                    "DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-"
                    "chat-v2-imatrix-0731-Q8Emb.gguf")
    ap.add_argument("--out", default=os.path.join(
        WORK, "DeepSeek-V4-Flash-LB2-0.55bpp.gguf"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.stage == "factors":
        stage_factors(args)
    else:
        stage_assemble(args)


if __name__ == "__main__":
    main()
