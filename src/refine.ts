// Edge-aware mask refinement (guided filter, He et al. 2010). The segmentation
// model works at 256x256, so its edges are soft and approximate; the guided
// filter snaps them to real edges in the photo (hair, ears, shoulders).

/** Mean over a (2r+1)^2 window, clipped at the borders. Separable running sums. */
export function boxMean(src: Float32Array, w: number, h: number, r: number): Float32Array {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    for (let x = 0; x <= Math.min(r, w - 1); x++) sum += src[row + x];
    for (let x = 0; x < w; x++) {
      const lo = Math.max(0, x - r), hi = Math.min(w - 1, x + r);
      tmp[row + x] = sum / (hi - lo + 1);
      if (x + r + 1 < w) sum += src[row + x + r + 1];
      if (x - r >= 0) sum -= src[row + x - r];
    }
  }
  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let y = 0; y <= Math.min(r, h - 1); y++) sum += tmp[y * w + x];
    for (let y = 0; y < h; y++) {
      const lo = Math.max(0, y - r), hi = Math.min(h - 1, y + r);
      out[y * w + x] = sum / (hi - lo + 1);
      if (y + r + 1 < h) sum += tmp[(y + r + 1) * w + x];
      if (y - r >= 0) sum -= tmp[(y - r) * w + x];
    }
  }
  return out;
}

/**
 * Color guided filter. `rgb` is the guide image (0..1, interleaved RGB),
 * `p` the input mask. Returns the refined mask clamped to [0, 1].
 */
export function guidedFilter(
  rgb: Float32Array,
  p: Float32Array,
  w: number,
  h: number,
  r: number,
  eps: number,
): Float32Array {
  const n = w * h;
  const I = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  for (let i = 0; i < n; i++) {
    I[0][i] = rgb[i * 3];
    I[1][i] = rgb[i * 3 + 1];
    I[2][i] = rgb[i * 3 + 2];
  }
  const mul = (a: Float32Array, b: Float32Array) => {
    const o = new Float32Array(n);
    for (let i = 0; i < n; i++) o[i] = a[i] * b[i];
    return o;
  };
  const box = (a: Float32Array) => boxMean(a, w, h, r);

  const mI = I.map(box);
  const mP = box(p);
  const mIp = I.map((c) => box(mul(c, p)));
  const vRR = box(mul(I[0], I[0])), vRG = box(mul(I[0], I[1])), vRB = box(mul(I[0], I[2]));
  const vGG = box(mul(I[1], I[1])), vGB = box(mul(I[1], I[2])), vBB = box(mul(I[2], I[2]));

  const a0 = new Float32Array(n), a1 = new Float32Array(n), a2 = new Float32Array(n), b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const mr = mI[0][i], mg = mI[1][i], mb = mI[2][i], mp = mP[i];
    // Covariance of I in the window (+ eps on the diagonal) and cov(I, p).
    const rr = vRR[i] - mr * mr + eps, rg = vRG[i] - mr * mg, rb = vRB[i] - mr * mb;
    const gg = vGG[i] - mg * mg + eps, gb = vGB[i] - mg * mb, bb = vBB[i] - mb * mb + eps;
    const cr = mIp[0][i] - mr * mp, cg = mIp[1][i] - mg * mp, cb = mIp[2][i] - mb * mp;
    // Inverse of the symmetric 3x3 matrix.
    const i00 = gg * bb - gb * gb, i01 = rb * gb - rg * bb, i02 = rg * gb - rb * gg;
    const i11 = rr * bb - rb * rb, i12 = rb * rg - rr * gb, i22 = rr * gg - rg * rg;
    const det = rr * i00 + rg * i01 + rb * i02;
    const inv = det !== 0 ? 1 / det : 0;
    const x0 = (i00 * cr + i01 * cg + i02 * cb) * inv;
    const x1 = (i01 * cr + i11 * cg + i12 * cb) * inv;
    const x2 = (i02 * cr + i12 * cg + i22 * cb) * inv;
    a0[i] = x0; a1[i] = x1; a2[i] = x2;
    b[i] = mp - x0 * mr - x1 * mg - x2 * mb;
  }
  const ma0 = box(a0), ma1 = box(a1), ma2 = box(a2), mb = box(b);
  const q = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = ma0[i] * I[0][i] + ma1[i] * I[1][i] + ma2[i] * I[2][i] + mb[i];
    q[i] = v < 0 ? 0 : v > 1 ? 1 : v;
  }
  return q;
}

/** Bilinear sample of a w x h float grid at continuous coordinates (pixel centers at +0.5). */
export function sampleBilinear(data: Float32Array, w: number, h: number, x: number, y: number): number {
  const fx = Math.min(w - 1, Math.max(0, x - 0.5));
  const fy = Math.min(h - 1, Math.max(0, y - 0.5));
  const x0 = Math.floor(fx), y0 = Math.floor(fy);
  const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
  const tx = fx - x0, ty = fy - y0;
  const top = data[y0 * w + x0] * (1 - tx) + data[y0 * w + x1] * tx;
  const bot = data[y1 * w + x0] * (1 - tx) + data[y1 * w + x1] * tx;
  return top * (1 - ty) + bot * ty;
}
