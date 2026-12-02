// Draws the final 2x2 photo: crop/rotate/scale, optional white background, exposure.
import { canvasMatrix, type Transform } from './fit';
import { PHOTO_PX } from './spec';
import type { PersonMask } from './vision';

export interface PhotoSource {
  /** The captured picture. */
  image: HTMLCanvasElement;
  /** Person mask as an alpha-only canvas (same aspect as `image`), if available. */
  mask: HTMLCanvasElement | null;
  /** `image` with the old wall color removed from soft edges; used on a white background. */
  cutout?: HTMLCanvasElement | null;
}

export interface Adjustments {
  whiteBackground: boolean;
  /** -1 (darker) .. 1 (brighter); 0 = unchanged. */
  brightness: number;
}

export function createCanvas(w: number, h: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(w));
  c.height = Math.max(1, Math.round(h));
  return c;
}

export function ctx2d(c: HTMLCanvasElement): CanvasRenderingContext2D {
  const ctx = c.getContext('2d', { willReadFrequently: false });
  if (!ctx) throw new Error('Canvas 2D is not available');
  return ctx;
}

/** Copies an image into a canvas, downscaling so the long side is at most `maxSide`. */
export function toCanvas(src: CanvasImageSource, w: number, h: number, maxSide = 2400): HTMLCanvasElement {
  let cur: CanvasImageSource = src;
  let cw = w, ch = h;
  const target = Math.min(1, maxSide / Math.max(w, h));
  const finalW = Math.round(w * target);
  // Halve repeatedly for better quality on large downsamples.
  while (cw / 2 >= finalW) {
    const half = createCanvas(cw / 2, ch / 2);
    const hctx = ctx2d(half);
    hctx.imageSmoothingQuality = 'high';
    hctx.drawImage(cur, 0, 0, half.width, half.height);
    cur = half; cw = half.width; ch = half.height;
  }
  const out = createCanvas(finalW, h * target);
  const octx = ctx2d(out);
  octx.imageSmoothingQuality = 'high';
  octx.drawImage(cur, 0, 0, out.width, out.height);
  return out;
}

/** Converts a person matte (0..1 opacity) into an alpha-only canvas. */
export function maskToCanvas(mask: PersonMask): HTMLCanvasElement {
  const c = createCanvas(mask.width, mask.height);
  const ctx = ctx2d(c);
  const img = ctx.createImageData(mask.width, mask.height);
  for (let i = 0; i < mask.data.length; i++) {
    img.data[i * 4 + 3] = Math.round(Math.min(1, Math.max(0, mask.data[i])) * 255);
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

let layerCanvas: HTMLCanvasElement | null = null;

export function renderPhoto(
  src: PhotoSource,
  t: Transform,
  adj: Adjustments,
  size = PHOTO_PX,
  out: HTMLCanvasElement = createCanvas(size, size),
): HTMLCanvasElement {
  out.width = size;
  out.height = size;
  const k = size / PHOTO_PX;

  if (!layerCanvas) layerCanvas = createCanvas(size, size);
  const layer = layerCanvas;
  layer.width = size;
  layer.height = size;
  const lctx = ctx2d(layer);
  lctx.setTransform(1, 0, 0, 1, 0, 0);
  lctx.clearRect(0, 0, size, size);
  lctx.imageSmoothingEnabled = true;
  lctx.imageSmoothingQuality = 'high';
  lctx.setTransform(canvasMatrix(t, k));
  const cut = adj.whiteBackground && src.mask;
  lctx.drawImage(cut ? (src.cutout ?? src.image) : src.image, 0, 0);

  if (cut && src.mask) {
    lctx.globalCompositeOperation = 'destination-in';
    lctx.drawImage(src.mask, 0, 0, src.image.width, src.image.height);
    lctx.globalCompositeOperation = 'source-over';
  }
  lctx.setTransform(1, 0, 0, 1, 0, 0);

  if (adj.brightness !== 0) {
    const gamma = Math.pow(2, -adj.brightness);
    const lut = new Uint8ClampedArray(256);
    for (let i = 0; i < 256; i++) lut[i] = Math.round(255 * Math.pow(i / 255, gamma));
    const img = lctx.getImageData(0, 0, size, size);
    const d = img.data;
    for (let i = 0; i < d.length; i += 4) {
      d[i] = lut[d[i]];
      d[i + 1] = lut[d[i + 1]];
      d[i + 2] = lut[d[i + 2]];
    }
    lctx.putImageData(img, 0, 0);
  }

  const octx = ctx2d(out);
  octx.setTransform(1, 0, 0, 1, 0, 0);
  octx.fillStyle = '#ffffff';
  octx.fillRect(0, 0, size, size);
  octx.drawImage(layer, 0, 0);
  return out;
}
