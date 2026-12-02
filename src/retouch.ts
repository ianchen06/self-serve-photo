// Optional touch-ups: level the shoulders, and smooth out small skin blemishes.
// Both work on the source picture, so the regular crop/render pipeline is unchanged.
import type { FaceInfo, Pt } from './face';
import type { HeadGeometry } from './fit';
import { boxMean } from './refine';
import { createCanvas, ctx2d } from './render';
import type { PersonMask } from './vision';

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** Face-aligned frame: u to the subject's side, v downward along the face axis. */
function faceFrame(head: HeadGeometry) {
  const c = Math.cos(head.angle), s = Math.sin(head.angle);
  const o = head.center;
  return {
    c, s, o,
    right: { x: c, y: s },
    down: { x: -s, y: c },
    v: (p: Pt) => -(p.x - o.x) * s + (p.y - o.y) * c,
    at: (u: number, v: number): Pt => ({ x: o.x + u * c - v * s, y: o.y + u * s + v * c }),
  };
}

// ------------------------------------------------------------------ shoulders

export interface ShoulderTilt {
  /** Radians. Positive: the shoulder on the image's right sits lower. */
  angle: number;
  /** Where the shoulders start (v in the face frame), used to end the blend. */
  vTop: number;
}

export function detectShoulderTilt(mask: PersonMask, head: HeadGeometry, imgW: number, imgH: number): ShoulderTilt | null {
  const f = faceFrame(head);
  const face = head.face;
  const fw = Math.hypot(face.faceRight.x - face.faceLeft.x, face.faceRight.y - face.faceLeft.y);
  const vChin = f.v(head.chin);
  const span = head.headHeight;
  const sx = mask.width / imgW, sy = mask.height / imgH;
  const sample = (p: Pt) => {
    const mx = Math.floor(p.x * sx), my = Math.floor(p.y * sy);
    if (mx < 0 || my < 0 || mx >= mask.width || my >= mask.height) return -1;
    return mask.data[my * mask.width + mx];
  };

  const v0 = vChin + 0.05 * span;
  const vMax = vChin + 1.4 * span;
  const step = Math.max(0.5, span / 600);
  // First person pixel going down from just under the chin, or null if unclear.
  const top = (u: number): number | null => {
    for (let v = v0; v <= vMax; v += step) {
      const m = sample(f.at(u, v));
      if (m < 0) return null;
      if (m >= 0.5) return v === v0 ? null : v; // hair or chin already there: ambiguous
    }
    return null;
  };

  // Compare the two sides at matching distances from the face's center line,
  // so the natural slope from neck to shoulder cancels out.
  const tilts: number[] = [];
  const tops: number[] = [];
  for (let k = 0.6; k <= 1.36; k += 0.05) {
    const u = k * fw;
    const l = top(-u), r = top(u);
    if (l === null || r === null) continue;
    tilts.push(Math.atan2(r - l, 2 * u));
    tops.push(Math.min(l, r));
  }
  if (tilts.length < 4) return null;
  tilts.sort((a, b) => a - b);
  tops.sort((a, b) => a - b);
  const median = (a: number[]) => a[Math.floor(a.length / 2)];
  const limit = (12 * Math.PI) / 180;
  return { angle: Math.max(-limit, Math.min(limit, median(tilts))), vTop: median(tops) };
}

function sampleRGBA(src: Uint8ClampedArray, w: number, h: number, x: number, y: number, out: Uint8ClampedArray, o: number) {
  const fx = Math.min(w - 1, Math.max(0, x - 0.5));
  const fy = Math.min(h - 1, Math.max(0, y - 0.5));
  const x0 = Math.floor(fx), y0 = Math.floor(fy);
  const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
  const tx = fx - x0, ty = fy - y0;
  const i00 = (y0 * w + x0) * 4, i10 = (y0 * w + x1) * 4, i01 = (y1 * w + x0) * 4, i11 = (y1 * w + x1) * 4;
  for (let ch = 0; ch < 4; ch++) {
    const top = src[i00 + ch] * (1 - tx) + src[i10 + ch] * tx;
    const bot = src[i01 + ch] * (1 - tx) + src[i11 + ch] * tx;
    out[o + ch] = top * (1 - ty) + bot * ty;
  }
}

function sampleMask(m: PersonMask, x: number, y: number, kx: number, ky: number): number {
  const fx = Math.min(m.width - 1, Math.max(0, x * kx - 0.5));
  const fy = Math.min(m.height - 1, Math.max(0, y * ky - 0.5));
  const x0 = Math.floor(fx), y0 = Math.floor(fy);
  const x1 = Math.min(m.width - 1, x0 + 1), y1 = Math.min(m.height - 1, y0 + 1);
  const tx = fx - x0, ty = fy - y0;
  const d = m.data, w = m.width;
  return (d[y0 * w + x0] * (1 - tx) + d[y0 * w + x1] * tx) * (1 - ty) + (d[y1 * w + x0] * (1 - tx) + d[y1 * w + x1] * tx) * ty;
}

/**
 * Levels the shoulders by gently shearing everything below the chin. The
 * head is untouched; the shift fades in between the chin and the shoulders.
 */
export function levelShoulders(
  image: HTMLCanvasElement,
  mask: PersonMask | null,
  head: HeadGeometry,
  tilt: ShoulderTilt,
): { image: HTMLCanvasElement; mask: PersonMask | null } {
  const W = image.width, H = image.height;
  const f = faceFrame(head);
  const slope = Math.tan(tilt.angle);
  const vChin = f.v(head.chin);
  const vA = vChin + 0.06 * head.headHeight;
  const vB = Math.max(vA + 0.12 * head.headHeight, tilt.vTop);

  const srcData = ctx2d(image).getImageData(0, 0, W, H);
  const src = srcData.data;
  const outImg = new ImageData(new Uint8ClampedArray(src), W, H);
  const dst = outImg.data;
  const maskOut = mask ? new Float32Array(mask.data) : null;
  const kx = mask ? mask.width / W : 1, ky = mask ? mask.height / H : 1;

  for (let y = 0; y < H; y++) {
    const py = y + 0.5 - f.o.y;
    for (let x = 0; x < W; x++) {
      const px = x + 0.5 - f.o.x;
      const v = -px * f.s + py * f.c;
      if (v <= vA) continue;
      const u = px * f.c + py * f.s;
      const d = slope * u * smoothstep(vA, vB, v);
      if (Math.abs(d) < 0.01) continue;
      // Sample from further along the face's "down" axis.
      const sx = x + 0.5 + d * f.down.x;
      const sy = y + 0.5 + d * f.down.y;
      sampleRGBA(src, W, H, sx, sy, dst, (y * W + x) * 4);
      if (mask && maskOut && mask.width === W && mask.height === H) {
        maskOut[y * W + x] = sampleMask(mask, sx, sy, 1, 1);
      }
    }
  }

  let outMask: PersonMask | null = null;
  if (mask && maskOut) {
    if (mask.width === W && mask.height === H) {
      outMask = { data: maskOut, width: W, height: H };
    } else {
      // Mask at another resolution: warp it at its own size.
      const mw = mask.width, mh = mask.height;
      const data = new Float32Array(mask.data);
      for (let my = 0; my < mh; my++) {
        for (let mx = 0; mx < mw; mx++) {
          const x = ((mx + 0.5) / mw) * W, y = ((my + 0.5) / mh) * H;
          const px = x - f.o.x, py = y - f.o.y;
          const v = -px * f.s + py * f.c;
          if (v <= vA) continue;
          const d = slope * (px * f.c + py * f.s) * smoothstep(vA, vB, v);
          data[my * mw + mx] = sampleMask(mask, x + d * f.down.x, y + d * f.down.y, kx, ky);
        }
      }
      outMask = { data, width: mw, height: mh };
    }
  }

  const out = createCanvas(W, H);
  ctx2d(out).putImageData(outImg, 0, 0);
  return { image: out, mask: outMask };
}

// ------------------------------------------------------------------ blemishes

// MediaPipe face mesh outlines.
const FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const EYE_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const EYE_B = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];
const BROW_A = [46, 53, 52, 65, 55, 107, 66, 105, 63, 70];
const BROW_B = [276, 283, 282, 295, 285, 336, 296, 334, 293, 300];
const LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
const NOSTRILS = [64, 294, 98, 327, 2];

/**
 * Facial skin as a 0..1 mask on a w x h grid, where grid = (image - (ox, oy)) * k:
 * the face outline (extended up to the hairline, since the mesh stops
 * mid-forehead) minus eyes, brows, lips and nostrils. Hair or beard inside
 * the outline is not removed here; callers drop very dark pixels themselves.
 */
export function drawSkinMask(face: FaceInfo, w: number, h: number, k: number, ox: number, oy: number): Float32Array {
  const pts = face.points;
  const fw = Math.hypot(face.faceRight.x - face.faceLeft.x, face.faceRight.y - face.faceLeft.y);
  const mc = createCanvas(w, h);
  const mctx = ctx2d(mc);
  mctx.fillStyle = '#000';
  mctx.fillRect(0, 0, w, h);
  mctx.setTransform(k, 0, 0, k, -ox * k, -oy * k);
  mctx.lineJoin = 'round';
  const path = (idx: readonly number[]) => {
    mctx.beginPath();
    idx.forEach((i, n) => (n ? mctx.lineTo(pts[i].x, pts[i].y) : mctx.moveTo(pts[i].x, pts[i].y)));
    mctx.closePath();
  };
  const up = { x: Math.sin(face.roll), y: -Math.cos(face.roll) };
  const vEye = (p: Pt) => -(p.x - face.eyeMid.x) * up.x - (p.y - face.eyeMid.y) * up.y;
  const lift = 0.2 * fw;
  const outline = FACE_OVAL.map((i) => {
    const p = pts[i];
    const t = smoothstep(0, -0.35 * fw, vEye(p)); // 0 at eye level, 1 near the top
    return { x: p.x + up.x * lift * t, y: p.y + up.y * lift * t };
  });
  mctx.beginPath();
  outline.forEach((p, i) => (i ? mctx.lineTo(p.x, p.y) : mctx.moveTo(p.x, p.y)));
  mctx.closePath();
  mctx.fillStyle = '#fff';
  mctx.strokeStyle = '#fff';
  mctx.lineWidth = 0.04 * fw; // grow a little so the jawline and cheek edges are included
  mctx.fill();
  mctx.stroke();

  mctx.strokeStyle = '#000';
  mctx.fillStyle = '#000';
  const parts: Array<[readonly number[], number]> = [[EYE_A, 0.06], [EYE_B, 0.06], [BROW_A, 0.05], [BROW_B, 0.05], [LIPS, 0.03]];
  for (const [idx, grow] of parts) {
    mctx.lineWidth = grow * fw;
    path(idx);
    mctx.fill();
    mctx.stroke();
  }
  for (const i of NOSTRILS) {
    mctx.beginPath();
    mctx.arc(pts[i].x, pts[i].y, 0.06 * fw, 0, Math.PI * 2);
    mctx.fill();
  }
  const px = mctx.getImageData(0, 0, w, h).data;
  const out = new Float32Array(w * h);
  for (let i = 0; i < out.length; i++) out[i] = px[i * 4] / 255;
  return out;
}

/**
 * Finds small red or dark spots on the skin (acne, spots) and fills them in
 * from the surrounding skin, keeping the fine skin texture. Eyes, brows,
 * lips, nostrils, hair and very dark marks (moles) are left alone, and
 * line-shaped features (wrinkles, smile lines) are not treated as spots.
 */
export function smoothBlemishes(image: HTMLCanvasElement, face: FaceInfo): HTMLCanvasElement {
  const W = image.width, H = image.height;
  const fw = Math.hypot(face.faceRight.x - face.faceLeft.x, face.faceRight.y - face.faceLeft.y);
  const pad = 0.3 * fw; // room for the forehead extension
  const rx = Math.max(0, Math.floor(face.box.x - pad));
  const ry = Math.max(0, Math.floor(face.box.y - pad));
  const rw = Math.min(W, Math.ceil(face.box.x + face.box.w + pad)) - rx;
  const rh = Math.min(H, Math.ceil(face.box.y + face.box.h + pad)) - ry;

  const out = createCanvas(W, H);
  const octx = ctx2d(out);
  octx.drawImage(image, 0, 0);
  if (rw < 16 || rh < 16) return out;

  const S = drawSkinMask(face, rw, rh, 1, rx, ry);

  const n = rw * rh;
  const region = octx.getImageData(rx, ry, rw, rh);
  const px = region.data;
  const R = new Float32Array(n), G = new Float32Array(n), B = new Float32Array(n);
  const L = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    R[i] = px[i * 4]; G[i] = px[i * 4 + 1]; B[i] = px[i * 4 + 2];
    L[i] = 0.299 * R[i] + 0.587 * G[i] + 0.114 * B[i];
  }

  // Typical skin brightness; much darker pixels are hair or moles: keep them.
  const skinL: number[] = [];
  for (let i = 0; i < n; i += 3) if (S[i] > 0.5) skinL.push(L[i]);
  if (skinL.length < 50) return out;
  skinL.sort((a, b) => a - b);
  const medL = skinL[Math.floor(skinL.length / 2)];
  const dark = new Float32Array(n);
  for (let i = 0; i < n; i++) dark[i] = L[i] < 0.62 * medL ? 1 : 0;
  const darkNear = boxMean(dark, rw, rh, Math.max(1, Math.round(0.012 * fw)));
  const softS = boxMean(S, rw, rh, Math.max(1, Math.round(0.01 * fw)));
  for (let i = 0; i < n; i++) S[i] = softS[i] * (1 - Math.min(1, darkNear[i] * 3));

  // --- spot detection on one "badness" channel: darker and/or redder than surrounding skin
  const tauL = 0.07 * medL;
  const tauQ = 9;
  const C = new Float32Array(n);
  for (let i = 0; i < n; i++) C[i] = L[i] / tauL - (R[i] - 0.5 * (G[i] + B[i])) / tauQ;

  const rs = Math.max(1, Math.round(0.005 * fw)); // spot core
  const rm = Math.max(2, Math.round(0.018 * fw)); // spot size
  const rr = 2 * rm; // surrounding ring
  const Cs = boxMean(C, rw, rh, rs);
  const Cm = boxMean(C, rw, rh, rm);
  const Cr = boxMean(C, rw, rh, rr);
  const Am = (2 * rm + 1) ** 2, Ar = (2 * rr + 1) ** 2;

  // Blob vs line: Hessian of the smoothed channel. A spot curves up in every
  // direction; a wrinkle only across it.
  const h = Math.max(1, Math.round(rm * 0.7));
  const Cg = boxMean(boxMean(C, rw, rh, Math.max(1, Math.round(rm / 2))), rw, rh, Math.max(1, Math.round(rm / 2)));
  const idx = (x: number, y: number) => Math.min(rh - 1, Math.max(0, y)) * rw + Math.min(rw - 1, Math.max(0, x));

  const A0 = new Float32Array(n);
  for (let y = 0; y < rh; y++) {
    for (let x = 0; x < rw; x++) {
      const i = y * rw + x;
      if (S[i] < 0.05) continue;
      const ring = (Cr[i] * Ar - Cm[i] * Am) / (Ar - Am);
      const score = ring - Cs[i];
      if (score < 1) continue;
      const c0 = Cg[i];
      const cxx = Cg[idx(x + h, y)] - 2 * c0 + Cg[idx(x - h, y)];
      const cyy = Cg[idx(x, y + h)] - 2 * c0 + Cg[idx(x, y - h)];
      const cxy = (Cg[idx(x + h, y + h)] - Cg[idx(x + h, y - h)] - Cg[idx(x - h, y + h)] + Cg[idx(x - h, y - h)]) / 4;
      const tr = cxx + cyy;
      const disc = Math.sqrt(((cxx - cyy) * (cxx - cyy)) / 4 + cxy * cxy);
      const l1 = tr / 2 + disc, l2 = tr / 2 - disc;
      const blob = l1 > 0 ? smoothstep(0.15, 0.4, l2 / l1) : 0;
      A0[i] = S[i] * smoothstep(1, 1.8, score) * blob;
    }
  }

  // Grow each spot a little so its soft edge is covered too.
  const grow = boxMean(A0, rw, rh, Math.max(1, Math.ceil(rm / 2)));
  const A = new Float32Array(n);
  let any = false;
  for (let i = 0; i < n; i++) {
    A[i] = Math.min(1, grow[i] * 2.5) * Math.min(1, S[i] * 1.5);
    if (A[i] > 0.01) any = true;
  }
  if (!any) return out;

  // --- fill: average of nearby clean skin + the original fine texture
  const Wt = new Float32Array(n);
  for (let i = 0; i < n; i++) Wt[i] = S[i] * (1 - A[i]);
  const mW = boxMean(Wt, rw, rh, rr);
  for (const [ch, src] of [[0, R], [1, G], [2, B]] as const) {
    const weighted = new Float32Array(n);
    for (let i = 0; i < n; i++) weighted[i] = src[i] * Wt[i];
    const fill = boxMean(weighted, rw, rh, rr);
    const fine = boxMean(src, rw, rh, rs);
    for (let i = 0; i < n; i++) {
      const a = A[i];
      if (a <= 0.01 || mW[i] < 0.02) continue;
      const base = fill[i] / mW[i];
      const texture = src[i] - fine[i];
      px[i * 4 + ch] = src[i] * (1 - a) + (base + 0.7 * texture) * a;
    }
  }
  octx.putImageData(region, rx, ry);
  return out;
}
