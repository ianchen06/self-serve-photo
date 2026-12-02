// Automatic compliance checks shown on the review screen.
import type { HeadGeometry, Measurements, Transform } from './fit';
import { invert } from './fit';
import type { FaceInfo } from './face';
import { createCanvas, ctx2d, type Adjustments } from './render';
import { EYE_MAX_IN, EYE_MIN_IN, HEAD_MAX_IN, HEAD_MIN_IN, PHOTO_PX } from './spec';
import type { PersonMask } from './vision';

export type Status = 'pass' | 'warn' | 'fail';

export interface Check {
  id: string;
  label: string;
  status: Status;
  detail: string;
}

export interface LightStats {
  /** Mean face luminance, 0..255. */
  mean: number;
  /** Brighter half / darker half of the face. */
  sideRatio: number;
}

export interface BackgroundStats {
  mean: number;
  std: number;
  samples: number;
}

const lum = (r: number, g: number, b: number) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

/** Small downscaled copy of the source used for cheap pixel statistics. */
export function statsImage(image: HTMLCanvasElement, maxSide = 512): { data: ImageData; k: number } {
  const k = Math.min(1, maxSide / Math.max(image.width, image.height));
  const c = createCanvas(image.width * k, image.height * k);
  const ctx = ctx2d(c);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(image, 0, 0, c.width, c.height);
  return { data: ctx.getImageData(0, 0, c.width, c.height), k };
}

export function analyzeLighting(img: { data: ImageData; k: number }, face: FaceInfo): LightStats {
  const { data, k } = img;
  // Lower face (eyes to chin), inner part of the face width, split into halves.
  const x0 = face.faceLeft.x + (face.faceRight.x - face.faceLeft.x) * 0.15;
  const x1 = face.faceRight.x - (face.faceRight.x - face.faceLeft.x) * 0.15;
  const xm = (x0 + x1) / 2;
  const y0 = face.eyeMid.y;
  const y1 = face.eyeMid.y + (face.chin.y - face.eyeMid.y) * 0.8;
  let sumL = 0, nL = 0, sumR = 0, nR = 0;
  for (let y = Math.max(0, Math.floor(y0 * k)); y < Math.min(data.height, Math.ceil(y1 * k)); y++) {
    for (let x = Math.max(0, Math.floor(x0 * k)); x < Math.min(data.width, Math.ceil(x1 * k)); x++) {
      const i = (y * data.width + x) * 4;
      const l = lum(data.data[i], data.data[i + 1], data.data[i + 2]);
      if (x / k < xm) { sumL += l; nL++; } else { sumR += l; nR++; }
    }
  }
  const mL = nL ? sumL / nL : 0;
  const mR = nR ? sumR / nR : 0;
  return {
    mean: nL + nR ? (sumL + sumR) / (nL + nR) : 0,
    sideRatio: Math.max(mL, mR) / Math.max(1, Math.min(mL, mR)),
  };
}

/** Luminance statistics of the background that would appear in the photo. */
export function analyzeBackground(
  img: { data: ImageData; k: number },
  mask: PersonMask | null,
  t: Transform,
  imgW: number,
  imgH: number,
): BackgroundStats | null {
  if (!mask) return null;
  const { data, k } = img;
  let sum = 0, sum2 = 0, n = 0;
  const grid = 48;
  for (let gy = 0; gy < grid; gy++) {
    for (let gx = 0; gx < grid; gx++) {
      const p = invert(t, { x: ((gx + 0.5) / grid) * PHOTO_PX, y: ((gy + 0.5) / grid) * PHOTO_PX });
      if (p.x < 0 || p.y < 0 || p.x >= imgW || p.y >= imgH) continue;
      const mx = Math.floor((p.x / imgW) * mask.width);
      const my = Math.floor((p.y / imgH) * mask.height);
      if (mask.data[my * mask.width + mx] > 0.15) continue;
      const i = (Math.floor(p.y * k) * data.width + Math.floor(p.x * k)) * 4;
      const l = lum(data.data[i], data.data[i + 1], data.data[i + 2]);
      sum += l; sum2 += l * l; n++;
    }
  }
  if (n < 20) return null;
  const mean = sum / n;
  return { mean, std: Math.sqrt(Math.max(0, sum2 / n - mean * mean)), samples: n };
}

const fmt = (v: number) => `${v.toFixed(2)}″`;

export interface CheckInput {
  head: HeadGeometry;
  m: Measurements;
  adj: Adjustments;
  faces: number;
  light: LightStats;
  background: BackgroundStats | null;
  hasMask: boolean;
  /** Output pixels per original pixel (above 1 means the photo is being enlarged). */
  upscale: number;
}

export function runChecks({ head, m, adj, faces, light, background, hasMask, upscale }: CheckInput): Check[] {
  const face = head.face;
  const checks: Check[] = [];
  const eps = 0.01;

  const headOk = m.headIn >= HEAD_MIN_IN - eps && m.headIn <= HEAD_MAX_IN + eps;
  checks.push({
    id: 'head',
    label: 'Head size',
    status: headOk ? 'pass' : 'fail',
    detail: headOk
      ? `${fmt(m.headIn)} chin to top of head (needs 1″–1⅜″)`
      : `${fmt(m.headIn)} — needs 1″–1⅜″. ${m.headIn < HEAD_MIN_IN ? 'Zoom in' : 'Zoom out'} or tap Auto-fit.`,
  });

  const eyeOk = m.eyeFromBottomIn >= EYE_MIN_IN - eps && m.eyeFromBottomIn <= EYE_MAX_IN + eps;
  checks.push({
    id: 'eyes-pos',
    label: 'Eye position',
    status: eyeOk ? 'pass' : 'fail',
    detail: eyeOk
      ? `Eyes ${fmt(m.eyeFromBottomIn)} from the bottom (needs 1⅛″–1⅜″)`
      : `Eyes ${fmt(m.eyeFromBottomIn)} from the bottom — needs 1⅛″–1⅜″. Drag the photo ${m.eyeFromBottomIn < EYE_MIN_IN ? 'up' : 'down'}.`,
  });

  if (head.crownClipped || m.crownFromTopIn < 0) {
    checks.push({
      id: 'frame',
      label: 'Whole head visible',
      status: 'fail',
      detail: 'The top of your head is cut off. Step back a little and retake.',
    });
  } else if (m.uncovered.length > 0) {
    const sides = m.uncovered.join(', ');
    checks.push({
      id: 'frame',
      label: 'Framing',
      status: adj.whiteBackground && !m.uncovered.includes('bottom') ? 'pass' : 'warn',
      detail: adj.whiteBackground && !m.uncovered.includes('bottom')
        ? `Picture didn't reach the ${sides} edge; filled with white.`
        : `Picture doesn't reach the ${sides} edge. Step back a little for more room around your head.`,
    });
  }

  const tilt = Math.abs(m.tiltDeg);
  checks.push({
    id: 'level',
    label: 'Head straight',
    status: tilt <= 2 ? 'pass' : tilt <= 5 ? 'warn' : 'fail',
    detail: tilt <= 2 ? 'Eyes are level' : `Tilted ${tilt.toFixed(1)}°. Use Rotate or tap Auto-fit.`,
  });

  const facing = face.yawDeg <= 8 && face.pitchDeg <= 12;
  const facingWarn = face.yawDeg <= 15 && face.pitchDeg <= 20;
  checks.push({
    id: 'facing',
    label: 'Facing the camera',
    status: facing ? 'pass' : facingWarn ? 'warn' : 'fail',
    detail: facing
      ? 'Looking straight at the camera'
      : face.yawDeg > 8
        ? 'Head is turned. Face the camera directly and retake.'
        : 'Head is tipped up or down. Hold the phone at eye level and retake.',
  });

  checks.push({
    id: 'eyes-open',
    label: 'Eyes open',
    status: face.blink < 0.45 ? 'pass' : face.blink < 0.65 ? 'warn' : 'fail',
    detail: face.blink < 0.45 ? 'Both eyes open' : 'Eyes look closed or squinting. Retake with eyes open.',
  });

  checks.push({
    id: 'expression',
    label: 'Expression',
    status: face.jawOpen < 0.2 ? 'pass' : face.jawOpen < 0.35 ? 'warn' : 'fail',
    detail: face.jawOpen < 0.2 ? 'Neutral or natural smile' : 'Mouth looks open. Use a neutral face or a closed-mouth smile.',
  });

  if (upscale > 1.6) {
    checks.push({
      id: 'resolution',
      label: 'Sharpness',
      status: upscale > 2.5 ? 'fail' : 'warn',
      detail: 'Your face is small in the original picture, so the print may look soft. Move closer or use a higher-resolution photo.',
    });
  }

  if (faces > 1) {
    checks.push({ id: 'faces', label: 'Only you', status: 'warn', detail: 'Another face was detected. Nobody else should be in the photo.' });
  }

  // Lighting, accounting for the brightness slider.
  const gamma = Math.pow(2, -adj.brightness);
  const mean = 255 * Math.pow(light.mean / 255, gamma);
  let lightStatus: Status = 'pass';
  let lightDetail = 'Face is evenly lit';
  if (mean < 70) { lightStatus = 'warn'; lightDetail = 'Face looks dark. Turn on Studio lighting, raise Brightness, or retake facing a window.'; }
  else if (mean > 225) { lightStatus = 'warn'; lightDetail = 'Face looks washed out. Lower Brightness or avoid direct light.'; }
  else if (light.sideRatio > 1.4) { lightStatus = 'warn'; lightDetail = 'One side of your face is in shadow. Turn on Studio lighting, or face the light and retake.'; }
  checks.push({ id: 'light', label: 'Lighting', status: lightStatus, detail: lightDetail });

  if (adj.whiteBackground) {
    checks.push(hasMask
      ? { id: 'bg', label: 'Background', status: 'pass', detail: 'Replaced with plain white' }
      : { id: 'bg', label: 'Background', status: 'warn', detail: "Couldn't separate you from the background. Use a plain white wall." });
  } else if (background) {
    const plain = background.mean >= 195 && background.std <= 22;
    const ok = background.mean >= 165 && background.std <= 35;
    checks.push({
      id: 'bg',
      label: 'Background',
      status: plain ? 'pass' : ok ? 'warn' : 'fail',
      detail: plain
        ? 'Plain, light background'
        : 'Background must be plain white or off-white. Turn on “White background”.',
    });
  }

  return checks;
}
