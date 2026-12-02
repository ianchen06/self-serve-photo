// 4x6 inch print sheet (what you order at CVS) and file export helpers.
import { createCanvas, ctx2d } from './render';
import { DPI, PHOTO_PX, SHEET_H_PX, SHEET_W_PX, inToPx } from './spec';

export type SheetLayout = 'two' | 'six';

function cropMarks(ctx: CanvasRenderingContext2D, x: number, y: number, size: number): void {
  const off = inToPx(0.04);
  const len = inToPx(0.18);
  ctx.strokeStyle = '#555';
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (const cx of [x, x + size]) {
    for (const cy of [y, y + size]) {
      const sx = cx === x ? -1 : 1;
      const sy = cy === y ? -1 : 1;
      // Horizontal tick in line with the top/bottom edge.
      ctx.moveTo(cx + sx * off, cy);
      ctx.lineTo(cx + sx * (off + len), cy);
      // Vertical tick in line with the left/right edge.
      ctx.moveTo(cx, cy + sy * off);
      ctx.lineTo(cx, cy + sy * (off + len));
    }
  }
  ctx.stroke();
}

function ruler(ctx: CanvasRenderingContext2D, x: number, y: number): void {
  const one = inToPx(1);
  const tick = inToPx(0.06);
  ctx.strokeStyle = '#444';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x + one, y);
  ctx.moveTo(x, y - tick);
  ctx.lineTo(x, y + tick);
  ctx.moveTo(x + one, y - tick);
  ctx.lineTo(x + one, y + tick);
  ctx.stroke();
  ctx.fillStyle = '#444';
  ctx.font = `${Math.round(inToPx(0.085))}px system-ui, -apple-system, Helvetica, Arial, sans-serif`;
  ctx.textBaseline = 'middle';
  ctx.fillText('= 1 inch. Measure to check the print size.', x + one + inToPx(0.1), y);
}

export function renderSheet(photo: HTMLCanvasElement, layout: SheetLayout): HTMLCanvasElement {
  const sheet = createCanvas(SHEET_W_PX, SHEET_H_PX);
  const ctx = ctx2d(sheet);
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, SHEET_W_PX, SHEET_H_PX);
  ctx.imageSmoothingQuality = 'high';

  if (layout === 'six') {
    // 3 x 2 grid of 2" squares fills the 6" x 4" sheet exactly.
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 3; c++) {
        ctx.drawImage(photo, c * PHOTO_PX, r * PHOTO_PX, PHOTO_PX, PHOTO_PX);
      }
    }
    ctx.strokeStyle = 'rgba(0,0,0,0.25)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const x of [PHOTO_PX, PHOTO_PX * 2]) {
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, SHEET_H_PX);
    }
    ctx.moveTo(0, PHOTO_PX + 0.5);
    ctx.lineTo(SHEET_W_PX, PHOTO_PX + 0.5);
    ctx.stroke();
    return sheet;
  }

  // Two photos with generous margins: safe even if the printer trims the edges.
  const gap = inToPx(0.5);
  const x0 = (SHEET_W_PX - (PHOTO_PX * 2 + gap)) / 2;
  const y0 = (SHEET_H_PX - PHOTO_PX) / 2;
  for (const x of [x0, x0 + PHOTO_PX + gap]) {
    ctx.drawImage(photo, x, y0, PHOTO_PX, PHOTO_PX);
    // Hairline border so a white background is still easy to cut.
    ctx.strokeStyle = 'rgba(0,0,0,0.18)';
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y0 + 0.5, PHOTO_PX - 1, PHOTO_PX - 1);
    cropMarks(ctx, x, y0, PHOTO_PX);
  }

  ctx.fillStyle = '#444';
  ctx.font = `600 ${Math.round(inToPx(0.11))}px system-ui, -apple-system, Helvetica, Arial, sans-serif`;
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';
  ctx.fillText('U.S. passport photos · 2 × 2 in', SHEET_W_PX / 2, y0 / 2);
  ctx.textAlign = 'left';
  ruler(ctx, x0, SHEET_H_PX - y0 / 2);
  return sheet;
}

/** Rewrites the JFIF header so the JPEG reports `dpi` dots per inch. */
async function setJpegDpi(blob: Blob, dpi: number): Promise<Blob> {
  const buf = new Uint8Array(await blob.arrayBuffer());
  const isJfif =
    buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff && buf[3] === 0xe0 &&
    buf[6] === 0x4a && buf[7] === 0x46 && buf[8] === 0x49 && buf[9] === 0x46 && buf[10] === 0x00;
  if (!isJfif) return blob;
  buf[13] = 1; // units: dots per inch
  buf[14] = (dpi >> 8) & 0xff;
  buf[15] = dpi & 0xff;
  buf[16] = (dpi >> 8) & 0xff;
  buf[17] = dpi & 0xff;
  return new Blob([buf], { type: 'image/jpeg' });
}

export async function canvasToJpeg(canvas: HTMLCanvasElement, quality = 0.95): Promise<Blob> {
  const blob = await new Promise<Blob>((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not encode image'))), 'image/jpeg', quality),
  );
  return setJpegDpi(blob, DPI);
}

export function canShareFiles(): boolean {
  try {
    const probe = new File([new Uint8Array(1)], 'probe.jpg', { type: 'image/jpeg' });
    return typeof navigator.canShare === 'function' && navigator.canShare({ files: [probe] });
  } catch {
    return false;
  }
}

/** Opens the share sheet (so the image can go to Photos or the CVS app). */
export async function shareImage(blob: Blob, filename: string): Promise<boolean> {
  const file = new File([blob], filename, { type: 'image/jpeg' });
  try {
    await navigator.share({ files: [file] });
    return true;
  } catch (err) {
    if ((err as DOMException)?.name === 'AbortError') return true;
    return false;
  }
}

export function downloadImage(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
