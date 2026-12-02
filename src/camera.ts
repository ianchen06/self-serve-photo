// Camera access and the live framing guide.
import type { FaceLandmarkerResult } from '@mediapipe/tasks-vision';
import { extractFace, faceCount } from './face';

export type Facing = 'user' | 'environment';

export class CameraError extends Error {}

export async function startCamera(video: HTMLVideoElement, facing: Facing): Promise<MediaStream> {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    throw new CameraError('The camera only works over HTTPS. Open this page with an https:// address, or upload a photo instead.');
  }
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: facing },
        width: { ideal: 1920 },
        height: { ideal: 1440 },
      },
    });
  } catch (err) {
    const name = (err as DOMException)?.name;
    if (name === 'NotAllowedError' || name === 'SecurityError') {
      throw new CameraError('Camera permission was blocked. Allow camera access for this site in your browser settings, or upload a photo instead.');
    }
    if (name === 'NotFoundError' || name === 'OverconstrainedError') {
      throw new CameraError('No camera was found on this device. You can upload a photo instead.');
    }
    if (name === 'NotReadableError') {
      throw new CameraError('The camera is being used by another app. Close it and try again.');
    }
    throw new CameraError(`Could not start the camera (${name || String(err)}).`);
  }
  video.srcObject = stream;
  video.muted = true;
  video.playsInline = true;
  await video.play().catch(() => undefined);
  if (video.readyState < 2) {
    await new Promise<void>((resolve) => video.addEventListener('loadeddata', () => resolve(), { once: true }));
  }
  return stream;
}

export function stopCamera(stream: MediaStream | null): void {
  stream?.getTracks().forEach((t) => t.stop());
}

/** Grabs the current frame at full camera resolution (never mirrored). */
export function grabFrame(video: HTMLVideoElement): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = video.videoWidth;
  c.height = video.videoHeight;
  const ctx = c.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D is not available');
  ctx.drawImage(video, 0, 0, c.width, c.height);
  return c;
}

export interface Oval {
  cx: number;
  cy: number;
  rx: number;
  ry: number;
}

/** Target head outline in camera-frame pixels. Leaves room for the 2x2 crop. */
export function guideOval(vw: number, vh: number): Oval {
  // ~30% of the frame height is about arm's length with a phone's front camera:
  // far enough to limit close-up distortion, close enough for plenty of pixels.
  // The width cap keeps room for the square crop on narrow (9:16) frames.
  const headH = Math.min(0.3 * vh, 0.5 * vw);
  return { cx: vw / 2, cy: vh * 0.4, rx: headH * 0.37, ry: headH / 2 };
}

export type LiveLevel = 'none' | 'adjust' | 'good';

export interface LiveFeedback {
  level: LiveLevel;
  message: string;
}

export function liveFeedback(
  result: FaceLandmarkerResult | null,
  vw: number,
  vh: number,
  brightness: number | null,
): LiveFeedback {
  const n = faceCount(result);
  if (n === 0) return { level: 'none', message: 'Fit your face inside the oval' };
  if (n > 1) return { level: 'adjust', message: 'Only one person should be in the photo' };
  const face = extractFace(result, vw, vh);
  if (!face) return { level: 'none', message: 'Fit your face inside the oval' };

  const oval = guideOval(vw, vh);
  const span = Math.hypot(face.chin.x - face.forehead.x, face.chin.y - face.forehead.y);
  const headH = span * 1.3;
  const ratio = headH / (oval.ry * 2);
  // Center of the head (estimated crown to chin).
  const cx = (face.faceLeft.x + face.faceRight.x) / 2;
  const cy = face.chin.y - headH / 2;

  if (ratio < 0.72) return { level: 'adjust', message: 'Move a little closer' };
  if (ratio > 1.2) return { level: 'adjust', message: 'Move back a little' };
  if (Math.abs(cx - oval.cx) > oval.rx * 0.35 || Math.abs(cy - oval.cy) > oval.ry * 0.3) {
    return { level: 'adjust', message: 'Center your face in the oval' };
  }
  if (Math.abs((face.roll * 180) / Math.PI) > 4) return { level: 'adjust', message: 'Keep your head level' };
  if (face.yawDeg > 9) return { level: 'adjust', message: 'Turn to face the camera' };
  if (face.pitchDeg > 13) return { level: 'adjust', message: 'Hold the phone at eye level' };
  if (face.blink > 0.55) return { level: 'adjust', message: 'Keep both eyes open' };
  if (face.jawOpen > 0.3) return { level: 'adjust', message: 'Close your mouth (a small smile is OK)' };
  if (brightness !== null && brightness < 70) return { level: 'adjust', message: 'Too dark — face a window or a light' };
  return { level: 'good', message: 'Looks good — hold still' };
}

/** Average face brightness from a tiny downscaled frame. */
export function faceBrightness(
  video: HTMLVideoElement,
  result: FaceLandmarkerResult | null,
  scratch: HTMLCanvasElement,
): number | null {
  const face = extractFace(result, video.videoWidth, video.videoHeight);
  if (!face) return null;
  const size = 24;
  scratch.width = size;
  scratch.height = size;
  const ctx = scratch.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  const x = face.faceLeft.x + (face.faceRight.x - face.faceLeft.x) * 0.2;
  const w = (face.faceRight.x - face.faceLeft.x) * 0.6;
  const y = face.eyeMid.y;
  const h = (face.chin.y - face.eyeMid.y) * 0.7;
  if (w <= 1 || h <= 1) return null;
  ctx.drawImage(video, x, y, w, h, 0, 0, size, size);
  const d = ctx.getImageData(0, 0, size, size).data;
  let sum = 0;
  for (let i = 0; i < d.length; i += 4) sum += 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
  return sum / (size * size);
}

/** Draws the dimmed surround and oval, mapped onto an object-fit: cover video. */
export function drawGuide(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  level: LiveLevel,
  mirrored: boolean,
): void {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh) return;

  const k = Math.max(w / vw, h / vh);
  const offX = (w - vw * k) / 2;
  const offY = (h - vh * k) / 2;
  const oval = guideOval(vw, vh);
  let cx = offX + oval.cx * k;
  if (mirrored) cx = w - cx;
  const cy = offY + oval.cy * k;
  const rx = oval.rx * k;
  const ry = oval.ry * k;

  ctx.fillStyle = 'rgba(0, 0, 0, 0.5)';
  ctx.fillRect(0, 0, w, h);
  ctx.globalCompositeOperation = 'destination-out';
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.globalCompositeOperation = 'source-over';

  ctx.lineWidth = 4;
  ctx.strokeStyle = level === 'good' ? '#34d399' : level === 'adjust' ? '#fbbf24' : 'rgba(255,255,255,0.9)';
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.stroke();

  // Shoulder line hint.
  ctx.lineWidth = 2;
  ctx.strokeStyle = 'rgba(255,255,255,0.35)';
  ctx.setLineDash([8, 8]);
  ctx.beginPath();
  ctx.moveTo(cx - rx * 2.1, cy + ry * 1.55);
  ctx.quadraticCurveTo(cx - rx * 1.4, cy + ry * 1.05, cx - rx * 0.55, cy + ry * 1.12);
  ctx.moveTo(cx + rx * 2.1, cy + ry * 1.55);
  ctx.quadraticCurveTo(cx + rx * 1.4, cy + ry * 1.05, cx + rx * 0.55, cy + ry * 1.12);
  ctx.stroke();
  ctx.setLineDash([]);
}
