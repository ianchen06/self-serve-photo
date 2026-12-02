// Geometry: where the head is, and how to place it inside the 2x2 frame.
import type { FaceInfo, Pt } from './face';
import type { PersonMask } from './vision';
import {
  EYE_MAX_IN,
  EYE_MIN_IN,
  EYE_TARGET_IN,
  HEAD_MIN_IN,
  HEAD_TARGET_IN,
  MIN_TOP_MARGIN_IN,
  PHOTO_PX,
  inToPx,
} from './spec';

/**
 * Maps a source-image point p to the output photo:
 *   out = (ox, oy) + scale * R(-angle) * (p - (ax, ay))
 * i.e. the source anchor A lands on output point O, the image is scaled by
 * `scale` and rotated by -angle (so a tilted eye line becomes level).
 */
export interface Transform {
  ax: number;
  ay: number;
  ox: number;
  oy: number;
  scale: number;
  angle: number;
}

export function apply(t: Transform, p: Pt): Pt {
  const c = Math.cos(t.angle), s = Math.sin(t.angle);
  const dx = p.x - t.ax, dy = p.y - t.ay;
  return { x: t.ox + t.scale * (c * dx + s * dy), y: t.oy + t.scale * (-s * dx + c * dy) };
}

export function invert(t: Transform, o: Pt): Pt {
  const c = Math.cos(t.angle), s = Math.sin(t.angle);
  const dx = (o.x - t.ox) / t.scale, dy = (o.y - t.oy) / t.scale;
  return { x: t.ax + c * dx - s * dy, y: t.ay + s * dx + c * dy };
}

/** Canvas 2D matrix for `t`, optionally scaled for a different output size. */
export function canvasMatrix(t: Transform, outScale = 1): DOMMatrix2DInit {
  const c = Math.cos(t.angle), s = Math.sin(t.angle);
  const k = t.scale * outScale;
  return {
    a: k * c,
    b: -k * s,
    c: k * s,
    d: k * c,
    e: outScale * t.ox - k * (c * t.ax + s * t.ay),
    f: outScale * t.oy - k * (-s * t.ax + c * t.ay),
  };
}

/** Head measurements in the source image, in a frame aligned with the eye line. */
export interface HeadGeometry {
  face: FaceInfo;
  /** Angle of the eye line. */
  angle: number;
  /** Point on the eye line, horizontally centered on the face. */
  center: Pt;
  /** Top of head (hair) and bottom of chin, in source pixels. */
  crown: Pt;
  chin: Pt;
  /** Chin-to-crown distance in source pixels. */
  headHeight: number;
  /** How the top of the head was found. */
  crownSource: 'mask' | 'estimate';
  /** True when the top of the head runs past the top of the image. */
  crownClipped: boolean;
}

/** Typical full-head height relative to the chin-to-forehead-landmark span. */
const CROWN_RATIO_DEFAULT = 1.3;
const CROWN_RATIO_MIN = 1.12;
const CROWN_RATIO_MAX = 1.8;

export function measureHead(face: FaceInfo, mask: PersonMask | null, imgW: number, imgH: number): HeadGeometry {
  const angle = face.roll;
  const right = { x: Math.cos(angle), y: Math.sin(angle) };
  const down = { x: -Math.sin(angle), y: Math.cos(angle) };
  const o = face.eyeMid;
  const u = (p: Pt) => (p.x - o.x) * right.x + (p.y - o.y) * right.y;
  const v = (p: Pt) => (p.x - o.x) * down.x + (p.y - o.y) * down.y;
  const at = (uu: number, vv: number): Pt => ({
    x: o.x + uu * right.x + vv * down.x,
    y: o.y + uu * right.y + vv * down.y,
  });

  const uLeft = u(face.faceLeft);
  const uRight = u(face.faceRight);
  const uc = (uLeft + uRight) / 2;
  const faceW = Math.abs(uRight - uLeft);
  const vChin = v(face.chin);
  const vForehead = v(face.forehead);
  const span = vChin - vForehead; // chin to forehead landmark

  let vCrown = vChin - span * CROWN_RATIO_DEFAULT;
  let crownSource: HeadGeometry['crownSource'] = 'estimate';
  let crownClipped = false;

  if (mask) {
    const sx = mask.width / imgW;
    const sy = mask.height / imgH;
    const sample = (p: Pt): number => {
      const mx = Math.round(p.x * sx), my = Math.round(p.y * sy);
      if (mx < 0 || my < 0 || mx >= mask.width || my >= mask.height) return -1;
      return mask.data[my * mask.width + mx];
    };

    const vLimit = vChin - span * CROWN_RATIO_MAX;
    const step = Math.max(1, span / 200);
    const gap = span * 0.06;
    const tops: number[] = [];
    const columns = 11;
    for (let i = 0; i < columns; i++) {
      const uu = uc + (i / (columns - 1) - 0.5) * faceW * 0.5;
      let top = vForehead;
      let lastHit = vForehead;
      for (let vv = vForehead; vv >= vLimit; vv -= step) {
        const m = sample(at(uu, vv));
        if (m < 0) { crownClipped = true; top = vv; break; }
        if (m >= 0.5) { lastHit = vv; top = vv; }
        else if (lastHit - vv > gap) break;
      }
      tops.push(top);
    }
    tops.sort((a, b) => a - b);
    // Near the highest point, but robust to a stray column.
    const candidate = tops[Math.floor(tops.length * 0.2)];
    const ratio = (vChin - candidate) / span;
    if (ratio >= CROWN_RATIO_MIN && ratio <= CROWN_RATIO_MAX) {
      vCrown = candidate;
      crownSource = 'mask';
    } else if (ratio > CROWN_RATIO_MAX) {
      vCrown = vChin - span * CROWN_RATIO_MAX;
      crownSource = 'mask';
    }
  } else if (at(uc, vCrown).y < 0) {
    crownClipped = true;
  }

  const crown = at(uc, vCrown);
  const chin = at(uc, vChin);
  return {
    face,
    angle,
    center: at(uc, 0),
    crown,
    chin,
    headHeight: vChin - vCrown,
    crownSource,
    crownClipped,
  };
}

/** Best-fit placement: level eyes, head ~1.19" tall, eyes ~1.25" from the bottom. */
export function autoFit(head: HeadGeometry): Transform {
  const targetHead = inToPx(HEAD_TARGET_IN);
  let scale = targetHead / head.headHeight;
  const eyeYTarget = PHOTO_PX - inToPx(EYE_TARGET_IN);
  const eyeYMax = PHOTO_PX - inToPx(EYE_MIN_IN) - 2;
  const topMargin = inToPx(MIN_TOP_MARGIN_IN);

  const t: Transform = {
    ax: head.center.x,
    ay: head.center.y,
    ox: PHOTO_PX / 2,
    oy: eyeYTarget,
    scale,
    angle: head.angle,
  };

  // Unusually tall hair: push the face down (staying inside the allowed eye
  // band), and only if that is not enough, shrink the head toward the minimum.
  for (let i = 0; i < 40; i++) {
    t.scale = scale;
    t.oy = eyeYTarget;
    const crownY = apply(t, head.crown).y;
    if (crownY >= topMargin) break;
    t.oy = Math.min(eyeYMax, eyeYTarget + (topMargin - crownY));
    if (apply(t, head.crown).y >= topMargin) break;
    if (scale * head.headHeight <= inToPx(HEAD_MIN_IN) + 6) break;
    scale *= 0.98;
  }
  return t;
}

export interface Measurements {
  headIn: number;
  eyeFromBottomIn: number;
  crownFromTopIn: number;
  /** Remaining tilt of the eye line, degrees. */
  tiltDeg: number;
  /** Edges of the photo that fall outside the original picture. */
  uncovered: Array<'top' | 'bottom' | 'left' | 'right'>;
  crownOut: Pt;
  chinOut: Pt;
  eyeOut: Pt;
}

export function measure(head: HeadGeometry, t: Transform, imgW: number, imgH: number): Measurements {
  const crownOut = apply(t, head.crown);
  const chinOut = apply(t, head.chin);
  const eyeOut = apply(t, head.face.eyeMid);
  const eyeL = apply(t, head.face.eyeL);
  const eyeR = apply(t, head.face.eyeR);

  const uncovered = new Set<Measurements['uncovered'][number]>();
  const tol = 1;
  const edges: Array<[Pt, Measurements['uncovered'][number]]> = [];
  const n = 8;
  for (let i = 0; i <= n; i++) {
    const k = (i / n) * PHOTO_PX;
    edges.push([{ x: k, y: 0 }, 'top'], [{ x: k, y: PHOTO_PX }, 'bottom']);
    edges.push([{ x: 0, y: k }, 'left'], [{ x: PHOTO_PX, y: k }, 'right']);
  }
  for (const [p, edge] of edges) {
    const s = invert(t, p);
    if (s.x < -tol || s.y < -tol || s.x > imgW + tol || s.y > imgH + tol) uncovered.add(edge);
  }

  return {
    headIn: Math.hypot(chinOut.x - crownOut.x, chinOut.y - crownOut.y) / inToPx(1),
    eyeFromBottomIn: (PHOTO_PX - eyeOut.y) / inToPx(1),
    crownFromTopIn: crownOut.y / inToPx(1),
    tiltDeg: (Math.atan2(eyeR.y - eyeL.y, eyeR.x - eyeL.x) * 180) / Math.PI,
    uncovered: [...uncovered],
    crownOut,
    chinOut,
    eyeOut,
  };
}

export const EYE_BAND_PX = {
  top: PHOTO_PX - inToPx(EYE_MAX_IN),
  bottom: PHOTO_PX - inToPx(EYE_MIN_IN),
};
