// Thin wrapper around MediaPipe Tasks: face landmarks + person segmentation.
// Everything runs locally in the browser (WebAssembly / WebGL).
import {
  FaceLandmarker,
  FilesetResolver,
  ImageSegmenter,
  type FaceLandmarkerResult,
} from '@mediapipe/tasks-vision';
import { guidedFilter, sampleBilinear } from './refine';

type WasmFileset = Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>;

const ASSET_BASE = new URL(`${import.meta.env.BASE_URL}mediapipe/`, document.baseURI).href;
const WASM_PATH = `${ASSET_BASE}wasm`;
const FACE_MODEL = `${ASSET_BASE}models/face_landmarker.task`;
const SEGMENT_MODEL = `${ASSET_BASE}models/selfie_segmenter.tflite`;
// Larger model with separate hair / skin / clothes classes. Much better edges,
// especially against dark or busy backgrounds; used for the head-and-shoulders pass.
const DETAIL_MODEL = `${ASSET_BASE}models/selfie_multiclass_256x256.tflite`;

type Mode = 'IMAGE' | 'VIDEO';

let fileset: Promise<WasmFileset> | null = null;
let landmarker: Promise<FaceLandmarker> | null = null;
let landmarkerMode: Mode = 'VIDEO';
let segmenter: Promise<ImageSegmenter> | null = null;
let detailSegmenter: Promise<ImageSegmenter | null> | null = null;
let lastVideoTs = 0;

function getFileset(): Promise<WasmFileset> {
  fileset ??= FilesetResolver.forVisionTasks(WASM_PATH);
  return fileset;
}

async function createLandmarker(): Promise<FaceLandmarker> {
  const fs = await getFileset();
  const options = (delegate: 'GPU' | 'CPU') => ({
    baseOptions: { modelAssetPath: FACE_MODEL, delegate },
    runningMode: landmarkerMode,
    numFaces: 2,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  });
  try {
    return await FaceLandmarker.createFromOptions(fs, options('GPU'));
  } catch (err) {
    console.warn('GPU face landmarker unavailable, falling back to CPU', err);
    return FaceLandmarker.createFromOptions(fs, options('CPU'));
  }
}

async function createSegmenter(model = SEGMENT_MODEL): Promise<ImageSegmenter> {
  const fs = await getFileset();
  // CPU keeps the masks as plain Float32Arrays, which is what we need for a still image.
  return ImageSegmenter.createFromOptions(fs, {
    baseOptions: { modelAssetPath: model, delegate: 'CPU' },
    runningMode: 'IMAGE',
    outputConfidenceMasks: true,
    outputCategoryMask: false,
  });
}

function getDetailSegmenter(): Promise<ImageSegmenter | null> {
  detailSegmenter ??= createSegmenter(DETAIL_MODEL).catch((err) => {
    console.warn('Detailed segmentation model unavailable; using the basic one', err);
    return null;
  });
  return detailSegmenter;
}

export function preloadModels(): Promise<unknown> {
  landmarker ??= createLandmarker();
  segmenter ??= createSegmenter();
  const ready = Promise.all([landmarker, segmenter]);
  // The detailed model is big: fetch it in the background once the essentials are in.
  void ready.then(() => getDetailSegmenter());
  return ready;
}

async function getLandmarker(mode: Mode): Promise<FaceLandmarker> {
  landmarker ??= createLandmarker();
  const lm = await landmarker;
  if (landmarkerMode !== mode) {
    landmarkerMode = mode;
    await lm.setOptions({ runningMode: mode });
  }
  return lm;
}

/** Face landmarks for a live video frame. Returns null if the frame was skipped. */
export async function detectVideoFrame(video: HTMLVideoElement): Promise<FaceLandmarkerResult | null> {
  const lm = await getLandmarker('VIDEO');
  if (landmarkerMode !== 'VIDEO' || video.readyState < 2) return null;
  const ts = Math.max(performance.now(), lastVideoTs + 1);
  lastVideoTs = ts;
  return lm.detectForVideo(video, ts);
}

/** Face landmarks for a still image. */
export async function detectImage(image: HTMLCanvasElement): Promise<FaceLandmarkerResult> {
  const lm = await getLandmarker('IMAGE');
  return lm.detect(image);
}

export interface PersonMask {
  /** Person confidence in [0, 1], row-major. */
  data: Float32Array;
  width: number;
  height: number;
  /** Hair confidence over part of the image (from the detailed model), if known. */
  hair?: { data: Float32Array; width: number; height: number; rect: Rect };
}

/** Person and hair confidence from the multiclass model (classes: background, hair, body skin, face skin, clothes, other). */
async function segmentDetailed(
  image: HTMLCanvasElement,
  probe: { x: number; y: number },
): Promise<{ person: PersonMask; hair: Float32Array } | null> {
  const seg = await getDetailSegmenter();
  if (!seg) return null;
  const result = seg.segment(image);
  try {
    const masks = result.confidenceMasks ?? [];
    if (masks.length < 2) return null;
    const bg = masks[0].getAsFloat32Array();
    const { width, height } = masks[0];
    const person = new Float32Array(bg.length);
    for (let i = 0; i < bg.length; i++) person[i] = 1 - bg[i];
    const px = Math.min(width - 1, Math.max(0, Math.round((probe.x / image.width) * width)));
    const py = Math.min(height - 1, Math.max(0, Math.round((probe.y / image.height) * height)));
    if (person[py * width + px] < 0.5) return null;
    return { person: { data: person, width, height }, hair: masks[1].getAsFloat32Array().slice() };
  } finally {
    result.close();
  }
}

/**
 * Segments the person from the background. The model may return one mask
 * (person) or two (background, person); `probe` (a point on the face, in
 * image pixels) picks whichever mask is confident the face is foreground.
 */
export async function segmentPerson(
  image: HTMLCanvasElement,
  probe: { x: number; y: number },
): Promise<PersonMask | null> {
  segmenter ??= createSegmenter();
  const seg = await segmenter;
  const result = seg.segment(image);
  try {
    const masks = result.confidenceMasks ?? [];
    let best: PersonMask | null = null;
    let bestScore = -1;
    for (const mask of masks) {
      const data = mask.getAsFloat32Array().slice();
      const { width, height } = mask;
      const px = Math.min(width - 1, Math.max(0, Math.round((probe.x / image.width) * width)));
      const py = Math.min(height - 1, Math.max(0, Math.round((probe.y / image.height) * height)));
      const score = data[py * width + px];
      if (score > bestScore) {
        bestScore = score;
        best = { data, width, height };
      }
    }
    return bestScore > 0.5 ? best : null;
  } finally {
    result.close();
  }
}

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/**
 * The segmentation model only sees a 256x256 version of its input, so the
 * head gets few pixels in a full-length shot. Segment the whole image once
 * (for anything far from the face), then again on just the head-and-shoulders
 * `focus` area for sharp edges around hair and ears, and blend the two.
 */
export async function segmentPortrait(
  image: HTMLCanvasElement,
  focus: Rect,
  probe: { x: number; y: number },
): Promise<PersonMask | null> {
  const W = image.width, H = image.height;
  const full = await segmentPerson(image, probe);

  const x0 = Math.max(0, Math.floor(focus.x));
  const y0 = Math.max(0, Math.floor(focus.y));
  const x1 = Math.min(W, Math.ceil(focus.x + focus.w));
  const y1 = Math.min(H, Math.ceil(focus.y + focus.h));
  const cw = x1 - x0, ch = y1 - y0;
  // Close-up: the head-and-shoulders area is most of the picture, so the
  // detailed pass runs on the whole picture instead of a crop.
  const closeUp = cw < 64 || ch < 64 || cw * ch > W * H * 0.8;
  if (closeUp) {
    const detailed = await segmentDetailed(image, probe);
    const base = detailed?.person ?? full;
    if (!base) return null;
    const refined = refineMask(image, base);
    const data = new Float32Array(W * H);
    const kx = refined.width / W, ky = refined.height / H;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        data[y * W + x] = sampleBilinear(refined.data, refined.width, refined.height, (x + 0.5) * kx, (y + 0.5) * ky);
      }
    }
    const hair = detailed
      ? { data: detailed.hair, width: detailed.person.width, height: detailed.person.height, rect: { x: 0, y: 0, w: W, h: H } }
      : undefined;
    return { data, width: W, height: H, hair };
  }

  const crop = document.createElement('canvas');
  crop.width = cw;
  crop.height = ch;
  crop.getContext('2d')?.drawImage(image, x0, y0, cw, ch, 0, 0, cw, ch);
  const cropProbe = { x: probe.x - x0, y: probe.y - y0 };
  const detailed = await segmentDetailed(crop, cropProbe);
  const coarse = detailed?.person ?? (await segmentPerson(crop, cropProbe));
  if (!coarse) return full;
  const detail = refineMask(crop, coarse);

  const out = new Float32Array(W * H);
  if (full) {
    for (let y = 0; y < H; y++) {
      const my = Math.min(full.height - 1, Math.floor((y * full.height) / H));
      for (let x = 0; x < W; x++) {
        out[y * W + x] = full.data[my * full.width + Math.min(full.width - 1, Math.floor((x * full.width) / W))];
      }
    }
  }

  // Feather the seam on sides of the crop that are inside the image.
  const feather = Math.max(4, Math.min(cw, ch) * 0.05);
  const fl = x0 > 0 ? feather : 0, fr = x1 < W ? feather : 0;
  const ft = y0 > 0 ? feather : 0, fb = y1 < H ? feather : 0;
  const ramp = (d: number, f: number) => (f === 0 ? 1 : Math.min(1, d / f));
  const kx = detail.width / cw, ky = detail.height / ch;
  for (let y = 0; y < ch; y++) {
    const dy = Math.min(ramp(y, ft), ramp(ch - 1 - y, fb));
    for (let x = 0; x < cw; x++) {
      const wgt = Math.min(dy, ramp(x, fl), ramp(cw - 1 - x, fr));
      const d = sampleBilinear(detail.data, detail.width, detail.height, (x + 0.5) * kx, (y + 0.5) * ky);
      const i = (y + y0) * W + (x + x0);
      out[i] = full ? out[i] * (1 - wgt) + d * wgt : d * wgt;
    }
  }
  const hair = detailed
    ? { data: detailed.hair, width: detailed.person.width, height: detailed.person.height, rect: { x: x0, y: y0, w: cw, h: ch } }
    : undefined;
  return { data: out, width: W, height: H, hair };
}

/** Snaps a coarse mask to the photo's edges, working at up to ~900 px. */
function refineMask(image: HTMLCanvasElement, mask: PersonMask): PersonMask {
  const k = Math.min(1, 900 / Math.max(image.width, image.height));
  const w = Math.max(1, Math.round(image.width * k));
  const h = Math.max(1, Math.round(image.height * k));
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  if (!ctx) return mask;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(image, 0, 0, w, h);
  const px = ctx.getImageData(0, 0, w, h).data;
  const rgb = new Float32Array(w * h * 3);
  const p = new Float32Array(w * h);
  const sx = mask.width / w, sy = mask.height / h;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      rgb[i * 3] = px[i * 4] / 255;
      rgb[i * 3 + 1] = px[i * 4 + 1] / 255;
      rgb[i * 3 + 2] = px[i * 4 + 2] / 255;
      p[i] = sampleBilinear(mask.data, mask.width, mask.height, (x + 0.5) * sx, (y + 0.5) * sy);
    }
  }
  const r = Math.max(2, Math.round(Math.max(w, h) / 120));
  return { data: guidedFilter(rgb, p, w, h, r, 4e-4), width: w, height: h };
}
