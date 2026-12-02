// "Studio lighting": the look of soft, even, frontal light with neutral color.
//
// The light falling on the face is estimated from facial skin only (its color
// is roughly uniform, so brightness changes there are mostly lighting, not a
// dark shirt or hair). From that estimate a smooth gain field is built that
//   1. evens out large gradients (one side, or the top, brighter),
//   2. lifts mid-sized shadows (under the eyes, beside the nose, under the chin),
//   3. raises exposure a little if the face is clearly underexposed,
// and it's applied to the full-resolution photo in linear light together with
// a white-balance correction measured on the wall behind the person. Fine
// detail is untouched because the gain field is smooth.
import type { FaceInfo } from './face';
import { boxMean, sampleBilinear } from './refine';
import { createCanvas, ctx2d } from './render';
import { drawSkinMask } from './retouch';
import type { PersonMask } from './vision';

const TO_LINEAR = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  TO_LINEAR[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
const ENC_STEPS = 4096;
const TO_SRGB = new Uint8ClampedArray(ENC_STEPS + 1);
for (let i = 0; i <= ENC_STEPS; i++) {
  const v = i / ENC_STEPS;
  TO_SRGB[i] = Math.round(255 * (v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055));
}
const encode = (v: number) => TO_SRGB[Math.round(Math.min(1, Math.max(0, v)) * ENC_STEPS)];
const srgbToLinear = (v255: number) => {
  const c = v255 / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
};

/** Roughly Gaussian blur: three box passes. */
function gauss(src: Float32Array, w: number, h: number, sigma: number): Float32Array {
  const r = Math.max(1, Math.round(sigma - 0.5));
  return boxMean(boxMean(boxMean(src, w, h, r), w, h, r), w, h, r);
}

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** Keeps lifted highlights from clipping: linear above 0.8, then a soft shoulder. */
const softClip = (v: number) => (v <= 0.8 ? v : 0.8 + 0.2 * Math.tanh((v - 0.8) / 0.2));

export function studioLight(
  image: HTMLCanvasElement,
  mask: PersonMask | null,
  face: FaceInfo,
  strength: number,
): HTMLCanvasElement {
  const W = image.width, H = image.height;
  const fw = Math.hypot(face.faceRight.x - face.faceLeft.x, face.faceRight.y - face.faceLeft.y);
  const s = Math.min(1, Math.max(0, strength));

  // Lighting is low-frequency: estimate it on a small copy (~96 px face width).
  const k = Math.min(1, 96 / Math.max(1, fw));
  const w = Math.max(8, Math.round(W * k));
  const h = Math.max(8, Math.round(H * k));
  const small = createCanvas(w, h);
  const sctx = ctx2d(small);
  sctx.imageSmoothingQuality = 'high';
  sctx.drawImage(image, 0, 0, w, h);
  const sp = sctx.getImageData(0, 0, w, h).data;
  const n = w * h;
  const Lin = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    Lin[i] = 0.2126 * TO_LINEAR[sp[i * 4]] + 0.7152 * TO_LINEAR[sp[i * 4 + 1]] + 0.0722 * TO_LINEAR[sp[i * 4 + 2]];
  }

  // Facial skin, minus anything far darker than typical skin (hair, beard).
  const skin = drawSkinMask(face, w, h, k, 0, 0);
  const skinVals: number[] = [];
  for (let i = 0; i < n; i++) if (skin[i] > 0.5) skinVals.push(Lin[i]);
  if (skinVals.length < 20) return image;
  skinVals.sort((a, b) => a - b);
  const median = skinVals[Math.floor(skinVals.length * 0.5)];
  for (let i = 0; i < n; i++) if (Lin[i] < 0.3 * median) skin[i] = 0;
  // 1. Direction of the main light: fit log-brightness of the skin to a plane
  //    (brightness rising toward the light). Removing most of that slope evens
  //    out side and top lighting; the face's natural roundness is kept.
  const unit = fw * k;
  const fcx = ((face.faceLeft.x + face.faceRight.x) / 2) * k;
  const fcy = ((face.eyeMid.y + face.chin.y) / 2) * k;
  let s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0, t0 = 0, t1 = 0, t2 = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (skin[i] < 0.5 || Lin[i] <= 1e-4) continue;
      const u = (x + 0.5 - fcx) / unit, v = (y + 0.5 - fcy) / unit, z = Math.log(Lin[i]);
      s00 += 1; s01 += u; s02 += v; s11 += u * u; s12 += u * v; s22 += v * v;
      t0 += z; t1 += u * z; t2 += v * z;
    }
  }
  // Solve the 3x3 normal equations (Cramer's rule).
  const det3 = (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h2: number, i2: number) =>
    a * (e * i2 - f * h2) - b * (d * i2 - f * g) + c * (d * h2 - e * g);
  const D = det3(s00, s01, s02, s01, s11, s12, s02, s12, s22);
  let slopeU = 0, slopeV = 0;
  if (Math.abs(D) > 1e-9) {
    slopeU = det3(s00, t0, s02, s01, t1, s12, s02, t2, s22) / D;
    slopeV = det3(s00, s01, t0, s01, s11, t1, s02, s12, t2) / D;
  }
  // Keep a little of the top-down falloff: soft studio light comes from slightly above.
  const planeGain = (x: number, y: number) => {
    const u = Math.max(-1.2, Math.min(1.2, (x + 0.5 - fcx) / unit));
    const v = Math.max(-1.2, Math.min(1.2, (y + 0.5 - fcy) / unit));
    return Math.exp(-(slopeU * u + 0.6 * slopeV * v) * 0.9 * s);
  };

  // 2. Local shadows (under the eyes, beside the nose, under the chin): where
  //    the light on the skin is lower than in the wider neighborhood, lift it.
  const LS = new Float32Array(n);
  const plane = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      plane[i] = planeGain(x, y);
      LS[i] = Lin[i] * plane[i] * skin[i];
    }
  }
  const sigWide = 0.3 * fw * k, sigLocal = 0.1 * fw * k;
  const wWide = gauss(skin, w, h, sigWide), iWide = gauss(LS, w, h, sigWide);
  const wLocal = gauss(skin, w, h, sigLocal), iLocal = gauss(LS, w, h, sigLocal);

  // 3. Exposure: lift only a clearly underexposed face (median below ~sRGB 110),
  //    at most 1.5x, so darker skin tones aren't lightened.
  const target = srgbToLinear(110);
  const expo = 1 + (Math.min(1.5, Math.max(1, target / Math.max(1e-4, median))) - 1) * s;

  const gain = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let lift = 1;
    if (wLocal[i] > 0.05 && wWide[i] > 0.05) {
      const wide = iWide[i] / wWide[i], local = iLocal[i] / wLocal[i];
      lift = Math.pow(Math.min(1.7, Math.max(1, wide / Math.max(1e-4, local))), 0.7 * s);
      lift = 1 + (lift - 1) * smoothstep(0.05, 0.3, wLocal[i]);
    }
    gain[i] = Math.min(2.4, Math.max(0.5, expo * plane[i] * lift));
  }

  const wb = whiteBalance(sp, w, h, k, mask, W, H, face, fw, s);

  // Apply at full resolution in linear light.
  const out = createCanvas(W, H);
  const octx = ctx2d(out);
  octx.drawImage(image, 0, 0);
  const img = octx.getImageData(0, 0, W, H);
  const d = img.data;
  // Shaping light only falls on the person; the wall just gets exposure and color.
  const mw = mask?.width ?? 0, mh = mask?.height ?? 0;
  for (let y = 0; y < H; y++) {
    const gy = (y + 0.5) * k;
    const mrow = mask ? Math.min(mh - 1, Math.floor((y * mh) / H)) * mw : 0;
    for (let x = 0; x < W; x++) {
      let g = sampleBilinear(gain, w, h, (x + 0.5) * k, gy);
      if (mask) g = expo + (g - expo) * mask.data[mrow + Math.min(mw - 1, Math.floor((x * mw) / W))];
      const i = (y * W + x) * 4;
      d[i] = encode(softClip(TO_LINEAR[d[i]] * wb[0] * g));
      d[i + 1] = encode(softClip(TO_LINEAR[d[i + 1]] * wb[1] * g));
      d[i + 2] = encode(softClip(TO_LINEAR[d[i + 2]] * wb[2] * g));
    }
  }
  octx.putImageData(img, 0, 0);
  return out;
}

/**
 * Per-channel gains that neutralize the light's color cast, measured on the
 * background around the head (walls are usually white or gray). Skipped when
 * the background is clearly colored, since then the color is the wall's own.
 */
function whiteBalance(
  sp: Uint8ClampedArray,
  w: number,
  h: number,
  k: number,
  mask: PersonMask | null,
  W: number,
  H: number,
  face: FaceInfo,
  fw: number,
  s: number,
): [number, number, number] {
  if (!mask) return [1, 1, 1];
  const cx = (face.faceLeft.x + face.faceRight.x) / 2;
  const x0 = Math.max(0, Math.floor((cx - 1.6 * fw) * k)), x1 = Math.min(w, Math.ceil((cx + 1.6 * fw) * k));
  const y0 = Math.max(0, Math.floor((face.box.y - 0.8 * fw) * k)), y1 = Math.min(h, Math.ceil((face.chin.y + 0.4 * fw) * k));
  const samples: Array<[number, number, number, number]> = [];
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const mx = Math.min(mask.width - 1, Math.floor(((x + 0.5) / k / W) * mask.width));
      const my = Math.min(mask.height - 1, Math.floor(((y + 0.5) / k / H) * mask.height));
      if (mask.data[my * mask.width + mx] > 0.05) continue;
      const i = (y * w + x) * 4;
      const r = TO_LINEAR[sp[i]], g = TO_LINEAR[sp[i + 1]], b = TO_LINEAR[sp[i + 2]];
      samples.push([r, g, b, 0.2126 * r + 0.7152 * g + 0.0722 * b]);
    }
  }
  if (samples.length < 30) return [1, 1, 1];
  // The brighter half: lit wall, not shadows or dark objects.
  samples.sort((a, b) => b[3] - a[3]);
  const top = samples.slice(0, Math.ceil(samples.length / 2));
  let r = 0, g = 0, b = 0;
  for (const p of top) { r += p[0]; g += p[1]; b += p[2]; }
  r /= top.length; g /= top.length; b /= top.length;
  if (Math.min(r, g, b) <= 1e-4 || Math.max(r, g, b) / Math.min(r, g, b) > 1.7) return [1, 1, 1];

  const m = (r + g + b) / 3;
  let gains = [m / r, m / g, m / b].map((v) => Math.min(1.25, Math.max(0.8, v)));
  // Keep overall brightness the same.
  const lum = 0.2126 * r * gains[0] + 0.7152 * g * gains[1] + 0.0722 * b * gains[2];
  const norm = (0.2126 * r + 0.7152 * g + 0.0722 * b) / lum;
  gains = gains.map((v) => 1 + (v * norm - 1) * 0.85 * s);
  return [gains[0], gains[1], gains[2]];
}
