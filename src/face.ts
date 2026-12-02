// Turns raw MediaPipe face landmarks into the measurements a passport photo needs.
import type { FaceLandmarkerResult } from '@mediapipe/tasks-vision';

export interface Pt {
  x: number;
  y: number;
}

// Face mesh landmark indices (MediaPipe 478-point topology).
const LM = {
  chin: 152,
  forehead: 10, // top of the face mesh, roughly the hairline
  faceLeft: 234,
  faceRight: 454,
  noseTip: 1,
  irisA: 468,
  irisB: 473,
  eyeAOuter: 33,
  eyeAInner: 133,
  eyeBInner: 362,
  eyeBOuter: 263,
  mouthTop: 13,
  mouthBottom: 14,
} as const;

export interface FaceInfo {
  /** All landmarks in image pixels. */
  points: Pt[];
  /** Eye centers; `eyeL` is the one further left in the image. */
  eyeL: Pt;
  eyeR: Pt;
  eyeMid: Pt;
  chin: Pt;
  forehead: Pt;
  faceLeft: Pt;
  faceRight: Pt;
  noseTip: Pt;
  /** Rotation of the face in radians (0 = upright): eye line and face axis combined. */
  roll: number;
  /** Absolute head turn / nod in degrees (from the 3D pose). */
  yawDeg: number;
  pitchDeg: number;
  /** 0..1 blend shape scores. */
  blink: number;
  jawOpen: number;
  /** Bounding box of the face mesh in pixels. */
  box: { x: number; y: number; w: number; h: number };
}

const avg = (a: Pt, b: Pt): Pt => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });

/** Landmarks down the middle of the face, forehead to chin (mouth left out: smiles are often lopsided). */
const MIDLINE = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 2, 164, 18, 200, 199, 175, 152];

/**
 * How far the face is rotated, in radians. Eyes alone can mislead (one eye
 * often sits a little higher), so this averages the eye line with the
 * forehead-to-chin axis, the way people judge whether a head looks straight.
 */
function faceRoll(points: Pt[], eyeL: Pt, eyeR: Pt): number {
  let ex = eyeR.x - eyeL.x;
  let ey = eyeR.y - eyeL.y;
  for (const [a, b] of [[LM.eyeAOuter, LM.eyeBOuter], [LM.eyeAInner, LM.eyeBInner]]) {
    let pa = points[a], pb = points[b];
    if (pa.x > pb.x) [pa, pb] = [pb, pa];
    ex += pb.x - pa.x;
    ey += pb.y - pa.y;
  }
  const eyeAngle = Math.atan2(ey, ex);

  // Principal direction of the midline points, oriented forehead -> chin.
  const mids = MIDLINE.map((i) => points[i]);
  const mx = mids.reduce((s, p) => s + p.x, 0) / mids.length;
  const my = mids.reduce((s, p) => s + p.y, 0) / mids.length;
  let sxx = 0, sxy = 0, syy = 0;
  for (const p of mids) {
    sxx += (p.x - mx) ** 2;
    sxy += (p.x - mx) * (p.y - my);
    syy += (p.y - my) ** 2;
  }
  const theta = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  let dx = Math.cos(theta), dy = Math.sin(theta);
  const down = { x: points[LM.chin].x - points[LM.forehead].x, y: points[LM.chin].y - points[LM.forehead].y };
  if (dx * down.x + dy * down.y < 0) { dx = -dx; dy = -dy; }
  // A face rotated by phi has its "down" axis at (-sin phi, cos phi).
  const midAngle = Math.atan2(-dx, dy);

  // If the two disagree a lot (head strongly turned), trust the eyes.
  let diff = midAngle - eyeAngle;
  diff = Math.atan2(Math.sin(diff), Math.cos(diff));
  if (Math.abs(diff) > (10 * Math.PI) / 180) return eyeAngle;
  return eyeAngle + diff / 2;
}

function blendScore(result: FaceLandmarkerResult, index: number, name: string): number {
  const cats = result.faceBlendshapes?.[index]?.categories ?? [];
  return cats.find((c) => c.categoryName === name)?.score ?? 0;
}

function poseAngles(result: FaceLandmarkerResult, index: number): { yaw: number; pitch: number } {
  const m = result.facialTransformationMatrixes?.[index]?.data;
  if (!m || m.length < 16) return { yaw: 0, pitch: 0 };
  // Small-angle decomposition of the rotation part. Using the antisymmetric
  // parts with abs() makes this independent of row/column-major storage.
  const r = (row: number, col: number) => m[col * 4 + row];
  const clamp = (v: number) => Math.max(-1, Math.min(1, v));
  const deg = (v: number) => Math.abs((Math.asin(clamp(v)) * 180) / Math.PI);
  return {
    yaw: deg((r(0, 2) - r(2, 0)) / 2),
    pitch: deg((r(2, 1) - r(1, 2)) / 2),
  };
}

export function faceCount(result: FaceLandmarkerResult | null): number {
  return result?.faceLandmarks?.length ?? 0;
}

/** Picks the largest face and converts it to pixel measurements. */
export function extractFace(
  result: FaceLandmarkerResult | null,
  width: number,
  height: number,
): FaceInfo | null {
  const faces = result?.faceLandmarks ?? [];
  if (!result || faces.length === 0) return null;

  let index = 0;
  let bestArea = -1;
  faces.forEach((lms, i) => {
    let minX = 1, minY = 1, maxX = 0, maxY = 0;
    for (const p of lms) {
      minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
    }
    const area = (maxX - minX) * (maxY - minY);
    if (area > bestArea) { bestArea = area; index = i; }
  });

  const points = faces[index].map((p) => ({ x: p.x * width, y: p.y * height }));
  const at = (i: number) => points[i];

  let eyeA: Pt;
  let eyeB: Pt;
  if (points.length > LM.irisB) {
    eyeA = at(LM.irisA);
    eyeB = at(LM.irisB);
  } else {
    eyeA = avg(at(LM.eyeAOuter), at(LM.eyeAInner));
    eyeB = avg(at(LM.eyeBInner), at(LM.eyeBOuter));
  }
  const [eyeL, eyeR] = eyeA.x <= eyeB.x ? [eyeA, eyeB] : [eyeB, eyeA];

  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of points) {
    minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
  }

  const { yaw, pitch } = poseAngles(result, index);
  return {
    points,
    eyeL,
    eyeR,
    eyeMid: avg(eyeL, eyeR),
    chin: at(LM.chin),
    forehead: at(LM.forehead),
    faceLeft: at(LM.faceLeft),
    faceRight: at(LM.faceRight),
    noseTip: at(LM.noseTip),
    roll: points.length > LM.irisB ? faceRoll(points, eyeL, eyeR) : Math.atan2(eyeR.y - eyeL.y, eyeR.x - eyeL.x),
    yawDeg: yaw,
    pitchDeg: pitch,
    blink: Math.max(blendScore(result, index, 'eyeBlinkLeft'), blendScore(result, index, 'eyeBlinkRight')),
    jawOpen: blendScore(result, index, 'jawOpen'),
    box: { x: minX, y: minY, w: maxX - minX, h: maxY - minY },
  };
}
