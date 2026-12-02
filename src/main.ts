import './style.css';
import {
  CameraError,
  drawGuide,
  faceBrightness,
  grabFrame,
  liveFeedback,
  startCamera,
  stopCamera,
  type Facing,
  type LiveFeedback,
  type LiveLevel,
} from './camera';
import {
  analyzeBackground,
  analyzeLighting,
  runChecks,
  statsImage,
  type Check,
  type LightStats,
} from './checks';
import { extractFace, faceCount } from './face';
import { EYE_BAND_PX, autoFit, measure, measureHead, type HeadGeometry, type Transform } from './fit';
import { maskToCanvas, renderPhoto, toCanvas, type Adjustments, type PhotoSource } from './render';
import { detectShoulderTilt, levelShoulders, smoothBlemishes, type ShoulderTilt } from './retouch';
import { studioLight } from './lighting';
import { decontaminate, refineMatte } from './matte';
import { canShareFiles, canvasToJpeg, downloadImage, renderSheet, shareImage, type SheetLayout } from './sheet';
import { HEAD_MAX_IN, HEAD_MIN_IN, PHOTO_PX, inToPx } from './spec';
import { detectImage, detectVideoFrame, preloadModels, segmentPortrait, type PersonMask } from './vision';

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing #${id}`);
  return el as T;
};

type ScreenId = 'start' | 'camera' | 'busy' | 'edit' | 'result';

function show(id: ScreenId): void {
  document.querySelectorAll<HTMLElement>('.screen').forEach((el) => {
    el.classList.toggle('active', el.id === `screen-${id}`);
  });
  document.body.dataset.screen = id;
  window.scrollTo(0, 0);
}

const nextFrame = () => new Promise<void>((r) => requestAnimationFrame(() => setTimeout(r, 0)));
const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

// ---------------------------------------------------------------- models

let modelsPromise: Promise<unknown> | null = null;
let modelsLoaded = false;
const modelStatus = $('model-status');

function ensureModels(): Promise<unknown> {
  if (!modelsPromise) {
    modelsPromise = preloadModels().then(
      (v) => {
        modelsLoaded = true;
        modelStatus.textContent = '✓ Face detection ready';
        return v;
      },
      (err) => {
        modelsPromise = null;
        modelStatus.textContent = 'Face detection could not load. Check your connection and reload.';
        throw err;
      },
    );
  }
  return modelsPromise;
}

// ---------------------------------------------------------------- start

const startError = $('start-error');
const fileInput = $<HTMLInputElement>('file');

function showStartError(message: string | null): void {
  startError.hidden = !message;
  startError.textContent = message ?? '';
}

$('btn-camera').addEventListener('click', () => void openCamera());
$('btn-upload').addEventListener('click', () => fileInput.click());

// ---------------------------------------------------------------- camera

const video = $<HTMLVideoElement>('video');
const guideCanvas = $<HTMLCanvasElement>('guide');
const feedbackEl = $('feedback');
const countdownEl = $('countdown');
const flashEl = $('flash');
const timerBtn = $('cam-timer');
const scratch = $<HTMLCanvasElement>('scratch');

let stream: MediaStream | null = null;
let facing: Facing = 'user';
let live = false;
let detecting = false;
let lastDetect = 0;
let level: LiveLevel = 'none';
let pending: { message: string; count: number } = { message: '', count: 0 };
let lastBrightness: number | null = null;
let lastBrightnessAt = 0;
let countingDown = false;

const TIMERS = [0, 3, 10];
let timerSec = 3;

function renderTimer(): void {
  timerBtn.textContent = timerSec ? `${timerSec}s` : 'Off';
  timerBtn.setAttribute('aria-label', timerSec ? `Self-timer ${timerSec} seconds` : 'Self-timer off');
  timerBtn.classList.toggle('on', timerSec > 0);
}
renderTimer();

timerBtn.addEventListener('click', () => {
  timerSec = TIMERS[(TIMERS.indexOf(timerSec) + 1) % TIMERS.length];
  renderTimer();
});

async function openCamera(): Promise<void> {
  showStartError(null);
  show('camera');
  feedbackEl.textContent = 'Starting camera…';
  level = 'none';
  try {
    stream = await startCamera(video, facing);
  } catch (err) {
    closeCamera();
    show('start');
    showStartError(err instanceof CameraError ? err.message : `Could not start the camera: ${String(err)}`);
    return;
  }
  video.classList.toggle('mirrored', facing === 'user');
  feedbackEl.textContent = modelsLoaded ? 'Fit your face inside the oval' : 'Loading face guide…';
  live = true;
  requestAnimationFrame(liveLoop);
  ensureModels().catch(() => {
    feedbackEl.textContent = 'Face guide unavailable — you can still take the photo';
  });
}

function closeCamera(): void {
  live = false;
  countingDown = false;
  countdownEl.hidden = true;
  stopCamera(stream);
  stream = null;
  video.srcObject = null;
}

function setFeedback(fb: LiveFeedback): void {
  // Require the same message twice in a row so it doesn't flicker.
  if (fb.message === feedbackEl.textContent) {
    pending = { message: '', count: 0 };
    level = fb.level;
    return;
  }
  if (pending.message === fb.message) pending.count++;
  else pending = { message: fb.message, count: 1 };
  if (pending.count >= 2) {
    feedbackEl.textContent = fb.message;
    level = fb.level;
    feedbackEl.dataset.level = fb.level;
    pending = { message: '', count: 0 };
  }
}

function liveLoop(now: number): void {
  if (!live) return;
  drawGuide(guideCanvas, video, level, facing === 'user');
  if (modelsLoaded && !detecting && now - lastDetect > 90 && video.videoWidth) {
    detecting = true;
    lastDetect = now;
    detectVideoFrame(video)
      .then((res) => {
        if (!res || !live) return;
        if (now - lastBrightnessAt > 400) {
          lastBrightness = faceBrightness(video, res, scratch);
          lastBrightnessAt = now;
        }
        setFeedback(liveFeedback(res, video.videoWidth, video.videoHeight, lastBrightness));
      })
      .catch((err) => console.warn('live detection failed', err))
      .finally(() => {
        detecting = false;
      });
  }
  requestAnimationFrame(liveLoop);
}

async function onShutter(): Promise<void> {
  if (!stream || !video.videoWidth) return;
  if (countingDown) {
    countingDown = false;
    countdownEl.hidden = true;
    return;
  }
  if (timerSec > 0) {
    countingDown = true;
    for (let s = timerSec; s > 0; s--) {
      countdownEl.textContent = String(s);
      countdownEl.hidden = false;
      await sleep(1000);
      if (!countingDown) return;
    }
    countingDown = false;
    countdownEl.hidden = true;
  }
  flashEl.classList.remove('go');
  void flashEl.offsetWidth;
  flashEl.classList.add('go');
  navigator.vibrate?.(30);
  // Wait for detection to finish so the landmarker isn't busy.
  while (detecting) await sleep(10);
  const frame = grabFrame(video);
  closeCamera();
  await processImage(frame);
}

$('shutter').addEventListener('click', () => void onShutter());
$('cam-close').addEventListener('click', () => {
  closeCamera();
  show('start');
});
$('cam-flip').addEventListener('click', async () => {
  facing = facing === 'user' ? 'environment' : 'user';
  closeCamera();
  await openCamera();
});
$('cam-upload').addEventListener('click', () => fileInput.click());

document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && stream) void video.play().catch(() => undefined);
});

// ---------------------------------------------------------------- upload

async function loadFile(file: File): Promise<HTMLCanvasElement> {
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
    const c = toCanvas(bmp, bmp.width, bmp.height);
    bmp.close();
    return c;
  } catch {
    const url = URL.createObjectURL(file);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      return toCanvas(img, img.naturalWidth, img.naturalHeight);
    } finally {
      URL.revokeObjectURL(url);
    }
  }
}

fileInput.addEventListener('change', async () => {
  const file = fileInput.files?.[0];
  fileInput.value = '';
  if (!file) return;
  closeCamera();
  setBusy('Loading photo…');
  try {
    await processImage(await loadFile(file));
  } catch (err) {
    console.error(err);
    setBusy("That file couldn't be opened as a photo. Try a JPG or PNG.", true);
  }
});

// ---------------------------------------------------------------- processing

const busyText = $('busy-text');
const busyActions = $('busy-actions');
const busySpinner = $('busy-spinner');

function setBusy(text: string, error = false): void {
  busyText.textContent = text;
  busyText.classList.toggle('error', error);
  busyActions.hidden = !error;
  busySpinner.hidden = error;
  show('busy');
}

$('busy-retake').addEventListener('click', () => void openCamera());
$('busy-upload').addEventListener('click', () => fileInput.click());

interface Leveled {
  image: HTMLCanvasElement;
  mask: PersonMask | null;
  maskCanvas: HTMLCanvasElement | null;
}

interface Session {
  /** The picture as taken, and its person mask. */
  base: Leveled;
  /** What gets rendered: `base` with any touch-ups applied. */
  src: PhotoSource;
  mask: PersonMask | null;
  touch: { lighting: boolean; lightStrength: number; shoulders: boolean; blemishes: boolean };
  shoulderTilt: ShoulderTilt | null;
  /** Last result of each touch-up stage, keyed by the settings that produced it. */
  cache: Partial<Record<'clean' | 'lit' | 'level' | 'cut', { key: string; value: Leveled }>>;
  head: HeadGeometry;
  auto: Transform;
  t: Transform;
  adj: Adjustments;
  faces: number;
  light: LightStats;
  stats: { data: ImageData; k: number };
  photo: HTMLCanvasElement | null;
}

let session: Session | null = null;

async function processImage(raw: HTMLCanvasElement): Promise<void> {
  setBusy(modelsLoaded ? 'Finding your face…' : 'Loading face detection…');
  try {
    await ensureModels();
  } catch (err) {
    console.error(err);
    setBusy('Face detection could not load. Check your internet connection and try again.', true);
    return;
  }
  try {
    busyText.textContent = 'Finding your face…';
    await nextFrame();
    const image = Math.max(raw.width, raw.height) > 2400 ? toCanvas(raw, raw.width, raw.height, 2400) : raw;
    const result = await detectImage(image);
    const face = extractFace(result, image.width, image.height);
    if (!face) {
      setBusy("We couldn't find a face. Make sure your whole face is in the picture, well lit, and facing the camera.", true);
      return;
    }
    busyText.textContent = 'Cleaning up the background…';
    await nextFrame();
    // Head-and-shoulders area (with room to zoom out) for the detailed mask pass.
    const span = Math.hypot(face.chin.x - face.forehead.x, face.chin.y - face.forehead.y);
    const headH = span * 1.3;
    const side = headH * 2.6;
    const cx = (face.faceLeft.x + face.faceRight.x) / 2;
    const cy = face.chin.y - headH / 2 + headH * 0.2;
    const rough = await segmentPortrait(image, { x: cx - side / 2, y: cy - side / 2, w: side, h: side }, face.eyeMid);
    // Clean edges for the white background, then measure the head on the final matte.
    const mask = rough ? refineMatte(image, rough, measureHead(face, rough, image.width, image.height)) : null;
    const head = measureHead(face, mask, image.width, image.height);
    const auto = autoFit(head);
    const stats = statsImage(image);
    const maskCanvas = mask ? maskToCanvas(mask) : null;
    session = {
      base: { image, mask, maskCanvas },
      src: { image, mask: maskCanvas },
      mask,
      touch: { lighting: false, lightStrength: 0.7, shoulders: false, blemishes: false },
      shoulderTilt: mask ? detectShoulderTilt(mask, head, image.width, image.height) : null,
      cache: {},
      head,
      auto,
      t: { ...auto },
      adj: { whiteBackground: !!mask, brightness: 0 },
      faces: faceCount(result),
      light: analyzeLighting(stats, face),
      stats,
      photo: null,
    };
    applyTouchups(session);
    openEditor();
  } catch (err) {
    console.error(err);
    setBusy(`Something went wrong while processing the photo. ${String((err as Error)?.message ?? err)}`, true);
  }
}

// ---------------------------------------------------------------- editor

const preview = $<HTMLCanvasElement>('preview');
const guides = $<HTMLCanvasElement>('guides');
const zoomInput = $<HTMLInputElement>('zoom');
const rotateInput = $<HTMLInputElement>('rotate');
const brightnessInput = $<HTMLInputElement>('brightness');
const whiteBgInput = $<HTMLInputElement>('whitebg');
const showGuidesInput = $<HTMLInputElement>('showguides');
const checksEl = $('checks');
const levelShouldersInput = $<HTMLInputElement>('level-shoulders');
const blemishesInput = $<HTMLInputElement>('blemishes');
const shouldersLabel = $('shoulders-label');
const studioLightInput = $<HTMLInputElement>('studio-light');
const lightStrengthInput = $<HTMLInputElement>('light-strength');
const lightStrengthRow = $('light-strength-row');
const legendEl = $('legend');
let renderQueued = 0;

const ZOOM_MIN = 0.6;
const ZOOM_MAX = 1.6;

function stage(s: Session, name: 'clean' | 'lit' | 'level' | 'cut', key: string, compute: () => Leveled): Leveled {
  const hit = s.cache[name];
  if (hit && hit.key === key) return hit.value;
  const value = compute();
  s.cache[name] = { key, value };
  return value;
}

/** Rebuilds the picture being rendered: the original plus the enabled touch-ups, in order. */
function applyTouchups(s: Session): void {
  let cur: Leveled = s.base;
  let key = 'base';
  if (s.touch.blemishes) {
    key += '+clean';
    cur = stage(s, 'clean', key, () => ({ ...s.base, image: smoothBlemishes(s.base.image, s.head.face) }));
  }
  if (s.touch.lighting) {
    const prev = cur;
    key += `+light${s.touch.lightStrength}`;
    cur = stage(s, 'lit', key, () => ({ ...prev, image: studioLight(prev.image, prev.mask, s.head.face, s.touch.lightStrength) }));
  }
  if (s.touch.shoulders && s.shoulderTilt) {
    const prev = cur;
    const tilt = s.shoulderTilt;
    key += '+level';
    cur = stage(s, 'level', key, () => {
      const lv = levelShoulders(prev.image, prev.mask, s.head, tilt);
      return { ...lv, maskCanvas: lv.mask ? maskToCanvas(lv.mask) : null };
    });
  }
  s.mask = cur.mask;
  // Edge colors cleaned for the white background, from the final picture and matte.
  const final = cur;
  const cutout = final.mask
    ? stage(s, 'cut', key, () => ({ ...final, image: decontaminate(final.image, final.mask!, s.head) })).image
    : null;
  s.src = { image: cur.image, mask: cur.maskCanvas, cutout };
  // Photo checks look at the picture as it will be printed.
  s.stats = statsImage(cur.image);
  s.light = analyzeLighting(s.stats, s.head.face);
}

function syncTouchups(): void {
  if (!session) return;
  const { touch, shoulderTilt } = session;
  const tiltDeg = shoulderTilt ? Math.abs((shoulderTilt.angle * 180) / Math.PI) : 0;
  const usable = !!shoulderTilt && tiltDeg >= 0.5;
  levelShouldersInput.disabled = !usable;
  levelShouldersInput.checked = usable && touch.shoulders;
  const note = document.createElement('span');
  note.className = 'muted';
  note.textContent = !shoulderTilt ? ' (shoulders not found)' : usable ? ` (tilted ${tiltDeg.toFixed(1)}°)` : ' (already level)';
  shouldersLabel.replaceChildren('Level shoulders', note);
  blemishesInput.checked = touch.blemishes;
  studioLightInput.checked = touch.lighting;
  lightStrengthInput.value = String(touch.lightStrength);
  lightStrengthRow.hidden = !touch.lighting;
}

function syncControls(): void {
  if (!session) return;
  syncTouchups();
  const { t, auto, adj } = session;
  zoomInput.value = String(t.scale / auto.scale);
  rotateInput.value = String(((auto.angle - t.angle) * 180) / Math.PI);
  brightnessInput.value = String(adj.brightness);
  whiteBgInput.checked = adj.whiteBackground;
  whiteBgInput.disabled = !session.src.mask;
}

function openEditor(): void {
  syncControls();
  show('edit');
  scheduleRender();
}

function scheduleRender(): void {
  if (renderQueued) return;
  renderQueued = requestAnimationFrame(() => {
    renderQueued = 0;
    renderEditor();
  });
}

function renderEditor(): void {
  if (!session) return;
  const s = session;
  const cssSize = preview.clientWidth || 300;
  const size = Math.round(cssSize * Math.min(2, window.devicePixelRatio || 1));
  renderPhoto(s.src, s.t, s.adj, size, preview);

  const m = measure(s.head, s.t, s.src.image.width, s.src.image.height);
  drawGuides(size, m.chinOut.y, m.crownOut.y, m.chinOut.x);

  const background = s.adj.whiteBackground
    ? null
    : analyzeBackground(s.stats, s.mask, s.t, s.src.image.width, s.src.image.height);
  renderChecks(
    runChecks({
      head: s.head,
      m,
      adj: s.adj,
      faces: s.faces,
      light: s.light,
      background,
      hasMask: !!s.src.mask,
      upscale: s.t.scale,
    }),
  );
}

function drawGuides(size: number, chinY: number, crownY: number, centerX: number): void {
  guides.width = size;
  guides.height = size;
  const ctx = guides.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, size, size);
  const visible = showGuidesInput.checked;
  legendEl.style.visibility = visible ? 'visible' : 'hidden';
  if (!visible) return;
  const k = size / PHOTO_PX;
  const lw = Math.max(1, size / 300);

  const band = (y0: number, y1: number, fill: string, stroke: string) => {
    ctx.fillStyle = fill;
    ctx.fillRect(0, y0 * k, size, (y1 - y0) * k);
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lw;
    ctx.setLineDash([6 * lw, 4 * lw]);
    ctx.beginPath();
    ctx.moveTo(0, y0 * k);
    ctx.lineTo(size, y0 * k);
    ctx.moveTo(0, y1 * k);
    ctx.lineTo(size, y1 * k);
    ctx.stroke();
    ctx.setLineDash([]);
  };

  // Where the top of the head must be for the current chin position.
  band(chinY - inToPx(HEAD_MAX_IN), chinY - inToPx(HEAD_MIN_IN), 'rgba(59,130,246,0.16)', 'rgba(59,130,246,0.9)');
  // Where the eyes must be.
  band(EYE_BAND_PX.top, EYE_BAND_PX.bottom, 'rgba(16,185,129,0.16)', 'rgba(16,185,129,0.95)');

  // Detected top of head and chin.
  const half = inToPx(0.45) * k;
  ctx.lineWidth = 2.5 * lw;
  ctx.strokeStyle = '#f59e0b';
  ctx.beginPath();
  for (const y of [crownY, chinY]) {
    ctx.moveTo(centerX * k - half, y * k);
    ctx.lineTo(centerX * k + half, y * k);
  }
  ctx.stroke();

  // Center line.
  ctx.strokeStyle = 'rgba(255,255,255,0.6)';
  ctx.lineWidth = lw;
  ctx.setLineDash([3 * lw, 5 * lw]);
  ctx.beginPath();
  ctx.moveTo(size / 2, 0);
  ctx.lineTo(size / 2, size);
  ctx.stroke();
  ctx.setLineDash([]);
}

const ICON: Record<Check['status'], string> = { pass: '✓', warn: '!', fail: '✕' };

function renderChecks(checks: Check[]): void {
  checksEl.replaceChildren(
    ...checks.map((c) => {
      const li = document.createElement('li');
      li.className = `check ${c.status}`;
      const icon = document.createElement('span');
      icon.className = 'check-icon';
      icon.textContent = ICON[c.status];
      icon.setAttribute('aria-label', c.status === 'pass' ? 'OK' : c.status === 'warn' ? 'Warning' : 'Problem');
      const body = document.createElement('div');
      const title = document.createElement('b');
      title.textContent = c.label;
      const detail = document.createElement('span');
      detail.textContent = c.detail;
      body.append(title, detail);
      li.append(icon, body);
      return li;
    }),
  );
  const failing = checks.some((c) => c.status === 'fail');
  $('to-print').classList.toggle('attention', failing);
}

zoomInput.addEventListener('input', () => {
  if (!session) return;
  session.t.scale = session.auto.scale * Number(zoomInput.value);
  scheduleRender();
});
rotateInput.addEventListener('input', () => {
  if (!session) return;
  session.t.angle = session.auto.angle - (Number(rotateInput.value) * Math.PI) / 180;
  scheduleRender();
});
brightnessInput.addEventListener('input', () => {
  if (!session) return;
  session.adj.brightness = Number(brightnessInput.value);
  scheduleRender();
});
whiteBgInput.addEventListener('change', () => {
  if (!session) return;
  session.adj.whiteBackground = whiteBgInput.checked;
  scheduleRender();
});
showGuidesInput.addEventListener('change', scheduleRender);
let touchupTimer = 0;
function scheduleTouchups(delay: number): void {
  clearTimeout(touchupTimer);
  // A short delay lets the switch animate (or the slider settle) before the image processing.
  touchupTimer = window.setTimeout(() => {
    if (!session) return;
    applyTouchups(session);
    scheduleRender();
  }, delay);
}
for (const [input, key] of [
  [studioLightInput, 'lighting'],
  [levelShouldersInput, 'shoulders'],
  [blemishesInput, 'blemishes'],
] as const) {
  input.addEventListener('change', () => {
    if (!session) return;
    session.touch[key] = input.checked;
    if (key === 'lighting') lightStrengthRow.hidden = !input.checked;
    scheduleTouchups(30);
  });
}
lightStrengthInput.addEventListener('input', () => {
  if (!session) return;
  session.touch.lightStrength = Number(lightStrengthInput.value);
  scheduleTouchups(150);
});
$('autofit').addEventListener('click', () => {
  if (!session) return;
  session.t = { ...session.auto };
  syncControls();
  scheduleRender();
});
window.addEventListener('resize', () => {
  if (document.body.dataset.screen === 'edit') scheduleRender();
});

// Drag to move, pinch / wheel to zoom.
const pointers = new Map<number, { x: number; y: number }>();
let pinch: { dist: number; scale: number } | null = null;

const pinchDistance = () => {
  const [a, b] = [...pointers.values()];
  return Math.hypot(a.x - b.x, a.y - b.y);
};

function setZoom(scale: number): void {
  if (!session) return;
  const auto = session.auto.scale;
  session.t.scale = Math.min(auto * ZOOM_MAX, Math.max(auto * ZOOM_MIN, scale));
  zoomInput.value = String(session.t.scale / auto);
  scheduleRender();
}

guides.addEventListener('pointerdown', (e) => {
  guides.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size === 2 && session) pinch = { dist: pinchDistance(), scale: session.t.scale };
});
guides.addEventListener('pointermove', (e) => {
  const prev = pointers.get(e.pointerId);
  if (!prev || !session) return;
  const cur = { x: e.clientX, y: e.clientY };
  pointers.set(e.pointerId, cur);
  if (pointers.size === 1) {
    const k = PHOTO_PX / guides.clientWidth;
    session.t.ox += (cur.x - prev.x) * k;
    session.t.oy += (cur.y - prev.y) * k;
    scheduleRender();
  } else if (pointers.size === 2 && pinch) {
    setZoom((pinch.scale * pinchDistance()) / pinch.dist);
  }
});
const endPointer = (e: PointerEvent) => {
  pointers.delete(e.pointerId);
  if (pointers.size < 2) pinch = null;
};
guides.addEventListener('pointerup', endPointer);
guides.addEventListener('pointercancel', endPointer);
guides.addEventListener(
  'wheel',
  (e) => {
    if (!session) return;
    e.preventDefault();
    setZoom(session.t.scale * Math.exp(-e.deltaY * 0.0015));
  },
  { passive: false },
);

$('edit-back').addEventListener('click', () => void openCamera());
$('edit-retake').addEventListener('click', () => void openCamera());
$('to-print').addEventListener('click', () => void openResult());

// ---------------------------------------------------------------- result

const sheetImg = $<HTMLImageElement>('sheet-img');
const shareBtn = $<HTMLButtonElement>('share-sheet');
const downloadSheetBtn = $<HTMLButtonElement>('download-sheet');
const layoutNote = $('layout-note');
let sheetBlob: Blob | null = null;
let digitalBlob: Blob | null = null;
let sheetUrl: string | null = null;

const canShare = canShareFiles();
shareBtn.hidden = !canShare;
if (canShare) downloadSheetBtn.classList.replace('primary', 'secondary');

function currentLayout(): SheetLayout {
  const el = document.querySelector<HTMLInputElement>('input[name="layout"]:checked');
  return el?.value === 'six' ? 'six' : 'two';
}

async function updateSheet(): Promise<void> {
  if (!session?.photo) return;
  const layout = currentLayout();
  layoutNote.textContent =
    layout === 'two'
      ? 'Recommended. The margins keep the photos safe if the printer trims the edges.'
      : 'Fills the whole sheet. Only use this if your print service prints edge to edge without cropping.';
  sheetBlob = await canvasToJpeg(renderSheet(session.photo, layout));
  if (sheetUrl) URL.revokeObjectURL(sheetUrl);
  sheetUrl = URL.createObjectURL(sheetBlob);
  sheetImg.src = sheetUrl;
}

async function openResult(): Promise<void> {
  if (!session) return;
  session.photo = renderPhoto(session.src, session.t, session.adj, PHOTO_PX);
  digitalBlob = await canvasToJpeg(session.photo);
  await updateSheet();
  show('result');
}

document.querySelectorAll<HTMLInputElement>('input[name="layout"]').forEach((el) =>
  el.addEventListener('change', () => void updateSheet()),
);

const sheetName = () => `passport-photo-4x6-${currentLayout() === 'two' ? '2up' : '6up'}.jpg`;

shareBtn.addEventListener('click', async () => {
  if (!sheetBlob) return;
  const ok = await shareImage(sheetBlob, sheetName());
  if (!ok) downloadImage(sheetBlob, sheetName());
});
downloadSheetBtn.addEventListener('click', () => {
  if (sheetBlob) downloadImage(sheetBlob, sheetName());
});
$('download-digital').addEventListener('click', () => {
  if (digitalBlob) downloadImage(digitalBlob, 'passport-photo-600x600.jpg');
});
$('result-back').addEventListener('click', () => {
  show('edit');
  scheduleRender();
});
$('start-over').addEventListener('click', () => {
  session = null;
  show('start');
});

// ---------------------------------------------------------------- boot

show('start');
// Start downloading the models in the background so they're ready by the time the photo is taken.
setTimeout(() => {
  ensureModels().catch((err) => console.error('Model loading failed', err));
}, 300);
