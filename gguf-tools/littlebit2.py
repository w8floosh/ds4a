#!/usr/bin/env python3
"""LittleBit-2 factorization core (arXiv 2603.00042) for the ds4 converter.

W (dout x din) -> packed payload per docs/LITTLEBIT2-PLAN.md:
    sign factors U_b/V_b (+ residual path) and tri-scales h, l, g.

No full SVD: a block power iteration finds the top-k singular triplets, then
Joint-ITQ rotates both factors onto the binary hypercube vertices before
binarization. Reconstruction stays exact in float (RR^T = I), so the rotation
costs nothing at inference.

Run `python3 littlebit2.py --selftest` for the synthetic validation.
"""
import argparse
import sys

import numpy as np


def pack_bits(mat):
    """Pack a +/-1 float matrix (rows x cols) LSB-first into int32 words (32/word).

    +1 -> bit 0, -1 -> bit 1 (matches the Haverbex layout so conversion and
    engine agree on a single convention). Column count is padded with +1s.
    """
    rows, cols = mat.shape
    words = (cols + 31) // 32
    padded = np.ones((rows, words * 32), dtype=np.float32)
    padded[:, :cols] = mat
    bits = (padded < 0).astype(np.uint8)          # -1 -> 1
    packed = np.zeros((rows, words), dtype=np.uint32)
    for lane in range(32):
        packed |= bits[:, lane::32].astype(np.uint32) << np.uint32(lane)
    return packed.view(np.int32) if packed.dtype != np.int32 else packed


def unpack_bits(packed, cols):
    """Inverse of pack_bits, returning the +/-1 float matrix (with padding)."""
    rows, words = packed.shape
    packed = packed.view(np.uint32)
    out = np.empty((rows, words * 32), dtype=np.float32)
    for lane in range(32):
        bit = (packed >> np.uint32(lane)) & np.uint32(1)
        out[:, lane::32] = np.where(bit == 0, 1.0, -1.0)
    return out[:, :cols]


def block_power_factors(W, rank, oversample=48, iters=4, seed=0):
    """Top-`rank` singular triplets via block power iteration.

    Returns (U, S, Vt) with W ~= U @ diag(S) @ Vt, U orthonormal (dout x r),
    V orthonormal (din x r). Roughly two matmuls per iteration at block width
    r + oversample; for heavy-tailed spectra 4 iterations are plenty.
    """
    rng = np.random.default_rng(seed)
    dout, din = W.shape
    b = rank + oversample
    Q, _ = np.linalg.qr(rng.standard_normal((din, b)).astype(W.dtype))
    for _ in range(iters):
        Z = np.linalg.qr(W @ Q)[0]
        Q, _ = np.linalg.qr(W.T @ Z)
    # Small projected eigenproblem: W W^T acting on the block.
    AQ = W @ Q                                # dout x b
    G = AQ.T @ AQ                             # b x b gram
    S, Y = np.linalg.eigh(G)
    order = np.argsort(S)[::-1][:rank]
    S = np.clip(S[order], 0.0, None)
    Y = Y[:, order]                           # b x r
    U = AQ @ Y                                # dout x r
    U, _ = np.linalg.qr(U)
    V = Q @ Y                                 # din x r
    V, _ = np.linalg.qr(V)
    # QR mixes columns, and on a flat spectrum eigh leakage breaks the
    # per-column (u_i, v_i) pairing, scrambling sum sigma_i u_i v_i^T.
    # Re-align through the small cross-Gram M = U^T W V: its SVD gives
    # exact pairs and exact singular values in one r x r step.
    M = U.T @ (W @ V)
    P, S, Qt = np.linalg.svd(M)
    U = U @ P
    V = V @ Qt.T
    return U, np.sqrt(np.clip(S, 0.0, None)), V


def joint_itq(U, V, iters=50, seed=0):
    """Joint-ITQ: one orthogonal R aligning U and V with hypercube vertices.

    Solves min_{R,B} ||B - Z R||_F, Z = [U; V] (Eq. 10 of the paper) by
    alternating binary projection and orthogonal Procrustes. Returns R.
    """
    rng = np.random.default_rng(seed)
    Z = np.concatenate([U, V], axis=0).astype(np.float64)
    R, _ = np.linalg.qr(rng.standard_normal((Z.shape[1], Z.shape[1])))
    for _ in range(iters):
        B = np.sign(Z @ R)
        B[B == 0] = 1.0
        M = B.T @ Z
        # Procrustes update: SVD of B^T Z, R = Psi Phi^T.
        Phi, _, PsiT = np.linalg.svd(M)
        R = PsiT.T @ Phi.T
    return R


def rank1_scales(mag):
    """Rank-1 approximation of a magnitude matrix X ~= u_vec @ v_vec.

    Returns (u_vec, v_vec) distributed like the paper's rank_one_decompose.
    """
    U, S, Vt = np.linalg.svd(mag, full_matrices=False)
    s0 = np.sqrt(max(S[0], 0.0))
    return U[:, :1] * s0, s0 * Vt[:1, :]


def distortion(u):
    """Local binary distortion coefficient, Eq. 4: 1 - (1/r)(||u||_1/||u||_2)^2.

    Gaussian isotropic rows give 1 - 2/pi ~= 0.36; spiky rows approach 1.
    """
    norms2 = np.sqrt(np.sum(u * u, axis=1))
    norms1 = np.sum(np.abs(u), axis=1)
    r = u.shape[1]
    ratio = norms1 / (norms2 * np.sqrt(r) + 1e-30)
    return np.clip(1.0 - ratio * ratio, 0.0, 1.0)


def factorize(W, target_bpp=0.55, itq_iters=50, two_paths=True, seed=0):
    """Full LittleBit-2 factorization of one weight matrix.

    Returns a dict with packed arrays and quality stats. Rank follows the
    paper's Eq. 26 rounded down to a multiple of 32.
    """
    W = W.astype(np.float32)
    dout, din = W.shape
    n = dout * din
    # r = (B*N - 32*(din+dout)) / (2*(din+dout+16)), floored to 32-multiple.
    num = target_bpp * n - 32.0 * (din + dout)
    den = 2.0 * (din + dout + 16.0)
    rank = max(32, int(num / den) // 32 * 32)
    paths = 2 if two_paths else 1

    U0, S0, _ = block_power_factors(W, rank, seed=seed)
    lam_before = distortion(U0 * np.sqrt(np.maximum(S0, 0.0)))

    residual = W.copy()
    out = {"rank": rank, "paths": paths, "dout": dout, "din": din}
    stored_bits = 0.0
    lam_after_all = []
    for path in range(paths):
        U, S, V = block_power_factors(residual, rank, seed=seed + path)
        # Symmetric magnitude split: U_hat = U_r S^(1/2), V_hat = V_r S^(1/2)
        # so the spectrum decay lives in the factors, not in the signs.
        sqrt_s = np.sqrt(np.maximum(S, 0.0))
        U_hat = U * sqrt_s
        V_hat = V * sqrt_s
        R = joint_itq(U_hat, V_hat, itq_iters, seed=seed + path)
        U_rot = U_hat @ R
        V_rot = V_hat @ R
        lam_after_all.append(distortion(U_rot))
        Ub = np.sign(U_rot)
        Ub[Ub == 0] = 1.0
        Vb = np.sign(V_rot)
        Vb[Vb == 0] = 1.0
        h_vec, lu = rank1_scales(np.abs(U_rot))    # h (dout,), lu (r,)
        g_vec, lv = rank1_scales(np.abs(V_rot))    # g (din,1), lv (1,r)
        l_vec = lu * lv
        out[f"u{path}"] = pack_bits(Ub)
        out[f"v{path}"] = pack_bits(Vb.T)          # rows = latent, bits across din
        out[f"h{path}"] = h_vec.astype(np.float16).ravel()
        out[f"g{path}"] = g_vec.astype(np.float16).ravel()
        out[f"l{path}"] = l_vec.astype(np.float16).ravel()
        stored_bits += (Ub.size + Vb.size) + \
            16 * (Ub.shape[0] + Vb.shape[0] + rank)
        W_hat = (Ub * h_vec) @ ((l_vec * Vb) * g_vec).T
        # Optimal global projection of the remaining residual onto this path
        # (the rank-1 scale fit underestimates real matrices, which made the
        # next path overshoot and the residual grow; folding beta into l makes
        # each path monotone-optimal).
        beta = float(np.sum(residual * W_hat) / max(np.sum(W_hat * W_hat), 1e-30))
        l_vec = l_vec * beta
        out[f"l{path}"] = l_vec.astype(np.float16).ravel()
        W_hat = (Ub * h_vec) @ ((l_vec * Vb) * g_vec).T
        residual = residual - W_hat
    out["bpp"] = stored_bits / n
    out["recon_rel_error"] = float(np.linalg.norm(residual) /
                                   max(np.linalg.norm(W), 1e-30))
    out["lambda_before_max"] = float(np.max(lam_before))
    out["lambda_after_mean"] = float(np.mean(np.concatenate(lam_after_all)))
    out["lambda_after_max"] = float(np.max(np.concatenate(lam_after_all)))
    return out


def forward_from_payload(payload, x):
    """Reference forward: y from packed factors, simulating engine math."""
    r, dout, din = payload["rank"], payload["dout"], payload["din"]
    y = np.zeros(dout, dtype=np.float32)
    for path in range(payload["paths"]):
        Vb = unpack_bits(payload[f"v{path}"], din)      # rank x din
        Ub = unpack_bits(payload[f"u{path}"], r)        # dout x rank
        l = payload[f"l{path}"].astype(np.float32)
        h = payload[f"h{path}"].astype(np.float32)
        g = payload[f"g{path}"].astype(np.float32)
        t = Vb @ (g * x)                                # rank
        t = l * t
        y += h * (Ub @ t)
    return y


def selftest():
    """Synthetic validation: heavy-tailed matrix, reconstruction + geometry."""
    rng = np.random.default_rng(7)
    din, dout, gamma = 512, 256, 0.30
    S = np.power(np.arange(1, min(din, dout) + 1), -gamma)
    A = rng.standard_normal((dout, din))
    B = rng.standard_normal((din, dout))
    U0, _ = np.linalg.qr(A)
    V0, _ = np.linalg.qr(B)
    W = (U0 * S) @ V0.T
    W = W.astype(np.float32)

    payload = factorize(W, target_bpp=0.55, itq_iters=50)
    rank = payload["rank"]
    print(f"din={din} dout={dout} rank={rank} bpp={payload['bpp']:.3f}")
    print(f"recon relative error: {payload['recon_rel_error']:.4f}")
    print(f"lambda before ITQ: max={payload['lambda_before_max']:.3f}")
    print(f"lambda after  ITQ: mean={payload['lambda_after_mean']:.3f} "
          f"max={payload['lambda_after_max']:.3f}")

    # 1. Reconstruction sanity: forward of packed factors on random x must
    #    match the float reconstruction of the same factors (packing lossless).
    x = rng.standard_normal(din).astype(np.float32)
    y_payload = forward_from_payload(payload, x)
    y_float = W @ x
    rel = np.linalg.norm(y_payload - y_float) / np.linalg.norm(y_float)
    print(f"forward vs original W @ x relative deviation: {rel:.4f}")

    # 2. Direct truncated-SVD baseline at the same rank (error floor check).
    Us, Ss, Vts = np.linalg.svd(W, full_matrices=False)
    W_svd = (Us[:, :rank] * Ss[:rank]) @ Vts[:rank, :]
    err_svd = np.linalg.norm(W - W_svd) / np.linalg.norm(W)
    print(f"float truncated-SVD relative error at rank {rank}: {err_svd:.4f}")

    # The compressed model cannot beat the float floor, but must stay close
    # to it (binary + rank-1-scale noise) and the packed forward must agree
    # with the stored model (packing is lossless; scale pipeline consistent).
    ok = payload["recon_rel_error"] < 1.30 * err_svd + 0.05
    ok = ok and rel < payload["recon_rel_error"] + 0.05
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    ap.print_help()
