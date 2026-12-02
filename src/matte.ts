// Edge matting for the white background.
//
// The segmentation model gives a good overall outline but a rough edge:
// stray specks, small bites out of the clothing, chunky hair edges, and
// semi-transparent edge pixels that still carry the old wall color (a gray
// halo once the background turns white). This module fixes that in three steps:
//
//   1. Shape cleanup: keep only the person (drop specks), fill small holes in
//      the body, and smooth the clothing outline below the chin (clothes have
//      smooth edges; hair keeps its natural shape).
//   2. Color matting: in a thin band around the outline, compare each pixel
//      with the local person color and the local wall color to get a true
//      partial transparency (wisps of hair, soft edges).
//   3. Decontamination (separate step, done on the final picture): remove the
//      wall color from semi-transparent edge pixels, so edges blend cleanly
//      into white.
import type { Pt } from './face';
import type { HeadGeometry } from './fit';
import { boxMean, sampleBilinear } from './refine';
import { createCanvas, ctx2d } from './render';
import { drawSkinMask } from './retouch';
import type { PersonMask } from './vision';

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

interface Region {
  /** Full-resolution rectangle. */
  x: number;
  y: number;
  w: number;
  h: number;
  /** Working resolution and scale (working px per full-res px). */
  ww: number;
  wh: number;
  k: number;
}

/** Head-and-shoulders area (with room to zoom out), processed at up to ~950 px. */
function matteRegion(head: HeadGeometry, W: number, H: number, maxSide = 950): Region {
  const hh = head.headHeight;
  const cx = head.center.x;
  const cy = (head.crown.y + head.chin.y) / 2 + 0.35 * hh;
  const side = 3.2 * hh;
  const x = Math.max(0, Math.floor(cx - side / 2));
  const y = Math.max(0, Math.floor(cy - side / 2));
  const w = Math.min(W, Math.ceil(cx + side / 2)) - x;
  const h = Math.min(H, Math.ceil(cy + side / 2)) - y;
  const k = Math.min(1, maxSide / Math.max(w, h));
  return { x, y, w, h, ww: Math.max(1, Math.round(w * k)), wh: Math.max(1, Math.round(h * k)), k };
}

function regionPixels(image: HTMLCanvasElement, r: Region): Float32Array {
  const c = createCanvas(r.ww, r.wh);
  const ctx = ctx2d(c);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(image, r.x, r.y, r.w, r.h, 0, 0, r.ww, r.wh);
  const px = ctx.getImageData(0, 0, r.ww, r.wh).data;
  const out = new Float32Array(r.ww * r.wh * 3);
  for (let i = 0; i < r.ww * r.wh; i++) {
    out[i * 3] = px[i * 4];
    out[i * 3 + 1] = px[i * 4 + 1];
    out[i * 3 + 2] = px[i * 4 + 2];
  }
  return out;
}

function regionMask(mask: PersonMask, W: number, H: number, r: Region): Float32Array {
  const out = new Float32Array(r.ww * r.wh);
  const sx = mask.width / W, sy = mask.height / H;
  for (let y = 0; y < r.wh; y++) {
    for (let x = 0; x < r.ww; x++) {
      const fx = r.x + (x + 0.5) / r.k, fy = r.y + (y + 0.5) / r.k;
      out[y * r.ww + x] = sampleBilinear(mask.data, mask.width, mask.height, fx * sx, fy * sy);
    }
  }
  return out;
}

/** Two box passes: a cheap, smooth-enough blur. */
function blur2(src: Float32Array, w: number, h: number, r: number): Float32Array {
  return boxMean(boxMean(src, w, h, r), w, h, r);
}

/** Labels 4-connected regions where `on(i)` is true. Returns labels (0 = off) and sizes. */
function components(w: number, h: number, on: (i: number) => boolean): { labels: Int32Array; sizes: number[]; touchesEdge: boolean[] } {
  const labels = new Int32Array(w * h);
  const sizes = [0];
  const touchesEdge = [false];
  const stack = new Int32Array(w * h);
  let next = 1;
  for (let start = 0; start < w * h; start++) {
    if (labels[start] || !on(start)) continue;
    let top = 0, size = 0, edge = false;
    stack[top++] = start;
    labels[start] = next;
    while (top) {
      const i = stack[--top];
      size++;
      const x = i % w, y = (i / w) | 0;
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1) edge = true;
      if (x > 0 && !labels[i - 1] && on(i - 1)) { labels[i - 1] = next; stack[top++] = i - 1; }
      if (x < w - 1 && !labels[i + 1] && on(i + 1)) { labels[i + 1] = next; stack[top++] = i + 1; }
      if (y > 0 && !labels[i - w] && on(i - w)) { labels[i - w] = next; stack[top++] = i - w; }
      if (y < h - 1 && !labels[i + w] && on(i + w)) { labels[i + w] = next; stack[top++] = i + w; }
    }
    sizes.push(size);
    touchesEdge.push(edge);
    next++;
  }
  return { labels, sizes, touchesEdge };
}

/** Normalized convolution: average color of the pixels selected by `weight`, nearby. */
function localColor(rgb: Float32Array, weight: Float32Array, w: number, h: number, r: number) {
  const n = w * h;
  const wsum = blur2(weight, w, h, r);
  const ch = [0, 1, 2].map((c) => {
    const v = new Float32Array(n);
    for (let i = 0; i < n; i++) v[i] = rgb[i * 3 + c] * weight[i];
    return blur2(v, w, h, r);
  });
  const sq = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const l = 0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2];
    sq[i] = l * l * weight[i];
  }
  const sqm = blur2(sq, w, h, r);
  const out = new Float32Array(n * 3);
  const texture = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const ws = wsum[i];
    if (ws < 1e-3) { out[i * 3] = out[i * 3 + 1] = out[i * 3 + 2] = -1; texture[i] = 255; continue; }
    out[i * 3] = ch[0][i] / ws;
    out[i * 3 + 1] = ch[1][i] / ws;
    out[i * 3 + 2] = ch[2][i] / ws;
    const l = 0.299 * out[i * 3] + 0.587 * out[i * 3 + 1] + 0.114 * out[i * 3 + 2];
    texture[i] = Math.sqrt(Math.max(0, sqm[i] / ws - l * l));
  }
  return { color: out, coverage: wsum, texture };
}

/** 1 on a plain wall, falling to 0 on a busy background (where color matting can't be trusted). */
const plainness = (texture: number) => 1 - smoothstep(9, 22, texture);

/**
 * Refines the person mask: cleaned-up shape plus true partial transparency at
 * the edges. Returns a full-resolution mask.
 */
export function refineMatte(image: HTMLCanvasElement, mask: PersonMask, head: HeadGeometry): PersonMask {
  const W = image.width, H = image.height;
  const r = matteRegion(head, W, H);
  const { ww: w, wh: h, k } = r;
  const n = w * h;
  if (w < 32 || h < 32) return mask;
  const rgb = regionPixels(image, r);
  const prior = regionMask(mask, W, H, r);
  const hh = head.headHeight * k; // head height in working pixels

  // Face frame, to tell hair/face (above the chin) from body (below).
  const ca = Math.cos(head.angle), sa = Math.sin(head.angle);
  const vOf = (x: number, y: number) => {
    const fx = r.x + (x + 0.5) / k - head.center.x, fy = r.y + (y + 0.5) / k - head.center.y;
    return (-fx * sa + fy * ca) * k;
  };
  const toWork = (p: Pt) => ({ x: (p.x - r.x) * k, y: (p.y - r.y) * k });
  const vChin = (-(head.chin.x - head.center.x) * sa + (head.chin.y - head.center.y) * ca) * k;
  const body = new Float32Array(n); // 0 = head, 1 = body
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) body[y * w + x] = smoothstep(vChin + 0.02 * hh, vChin + 0.18 * hh, vOf(x, y));
  }

  // --- 1. shape cleanup on the binary mask
  let M = new Float32Array(n);
  for (let i = 0; i < n; i++) M[i] = prior[i] >= 0.5 ? 1 : 0;

  // Keep the person: the component under the face, plus any big pieces.
  const fg = components(w, h, (i) => M[i] > 0);
  const c0 = toWork(head.center);
  let main = fg.labels[Math.min(h - 1, Math.max(0, Math.round(c0.y))) * w + Math.min(w - 1, Math.max(0, Math.round(c0.x)))];
  if (!main) main = fg.sizes.indexOf(Math.max(...fg.sizes.slice(1)));
  const keep = fg.sizes.map((s, l) => l === main || s >= 0.2 * fg.sizes[main]);
  for (let i = 0; i < n; i++) if (M[i] && !keep[fg.labels[i]]) M[i] = 0;

  // Fill enclosed holes in the body (gaps in hair are real, so only below the face).
  const holes = components(w, h, (i) => M[i] === 0);
  const personArea = fg.sizes[main] || 1;
  const holeBody = new Float64Array(holes.sizes.length);
  for (let i = 0; i < n; i++) if (holes.labels[i]) holeBody[holes.labels[i]] += body[i];
  for (let i = 0; i < n; i++) {
    const l = holes.labels[i];
    if (l && !holes.touchesEdge[l] && holes.sizes[l] < 0.03 * personArea && holeBody[l] / holes.sizes[l] > 0.5) M[i] = 1;
  }

  // Smooth the clothing outline: removes bites and bumps smaller than ~2% of the head.
  const smoothR = Math.max(1, Math.round(0.02 * hh));
  const Ms = blur2(M, w, h, smoothR);
  const cleaned = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = M[i] * (1 - body[i]) + Ms[i] * body[i];
    cleaned[i] = v >= 0.5 ? 1 : 0;
  }
  M = cleaned;

  // --- 2. edges. Clothing (below the chin) gets a clean anti-aliased edge from
  // the smoothed shape. Hair and face edges get color matting in a thin band.
  const crisp = boxMean(M, w, h, 1);
  const dHair = Math.max(2, Math.round(0.03 * hh));
  const near = boxMean(M, w, h, dHair);
  const fgSure = new Float32Array(n), bgSure = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (near[i] >= 0.999) fgSure[i] = 1;
    else if (near[i] <= 0.001) bgSure[i] = 1;
  }
  // The person's color next to an edge can be skin or hair (or clothes), so
  // keep both and use whichever explains each edge pixel better.
  const skin = drawSkinMask(head.face, w, h, k, r.x, r.y);
  const fgSkin = new Float32Array(n), fgOther = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (!fgSure[i]) continue;
    if (skin[i] > 0.5) fgSkin[i] = 1;
    else if (skin[i] < 0.1) fgOther[i] = 1;
  }
  const rc = Math.max(3, Math.round(2 * dHair));
  const Fs = localColor(rgb, fgSkin, w, h, rc).color;
  const Fo = localColor(rgb, fgOther, w, h, rc).color;
  const bgInfo = localColor(rgb, bgSure, w, h, rc);
  const B = bgInfo.color;

  // Where the detailed model says there's hair (if it ran), only those edges
  // get color matting; elsewhere edges stay solid.
  let hairNear: Float32Array | null = null;
  if (mask.hair) {
    const hm = mask.hair;
    const hr = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const fx = r.x + (x + 0.5) / k - hm.rect.x, fy = r.y + (y + 0.5) / k - hm.rect.y;
        if (fx < 0 || fy < 0 || fx >= hm.rect.w || fy >= hm.rect.h) continue;
        hr[y * w + x] = sampleBilinear(hm.data, hm.width, hm.height, (fx / hm.rect.w) * hm.width, (fy / hm.rect.h) * hm.height);
      }
    }
    hairNear = boxMean(hr, w, h, Math.max(2, Math.round(0.04 * hh)));
  }

  // Edge-band pixels near the soft model mask: those are the ones to refine.
  const priorNear = boxMean(prior, w, h, dHair);
  // Color matting needs enough pixels across the hair to be reliable.
  const detail = smoothstep(150, 300, hh);
  const alpha = new Float32Array(n);
  const used = new Float32Array(n); // how much color matting changed each pixel
  for (let i = 0; i < n; i++) {
    // The model's soft mask fades out more gradually than the real edge (and
    // a wide fade blends in whatever is beside the head, like its shadow on
    // the wall): tighten it, but not so far that soft parts like ears clip.
    // Over a busy or dark background a soft fade just smears it in (a gray
    // smudge on white), so the edge is made crisper there.
    const busy = 1 - plainness(bgInfo.texture[i]);
    const lo = 0.3 + 0.15 * busy, hi = 0.7 - 0.15 * busy;
    const shape = smoothstep(lo, hi, prior[i]) * (1 - body[i]) + crisp[i] * body[i];
    if (body[i] >= 0.999 || fgSure[i] || bgSure[i] || B[i * 3] < 0) {
      alpha[i] = body[i] >= 0.999 ? crisp[i] : fgSure[i] ? 1 : bgSure[i] ? 0 : shape;
      continue;
    }
    // Best two-color fit: I ~ a*F + (1-a)*B.
    let bestErr = Infinity, bestA = 0, bestConf = 0, bestIsSkin = false;
    for (const F of [Fs, Fo]) {
      if (F[i * 3] < 0) continue;
      const dr = F[i * 3] - B[i * 3], dg = F[i * 3 + 1] - B[i * 3 + 1], db = F[i * 3 + 2] - B[i * 3 + 2];
      const d2 = dr * dr + dg * dg + db * db;
      if (d2 < 1) continue;
      const ir = rgb[i * 3] - B[i * 3], ig = rgb[i * 3 + 1] - B[i * 3 + 1], ib = rgb[i * 3 + 2] - B[i * 3 + 2];
      const a = Math.min(1, Math.max(0, (ir * dr + ig * dg + ib * db) / d2));
      const er = ir - a * dr, eg = ig - a * dg, eb = ib - a * db;
      const err = er * er + eg * eg + eb * eb;
      if (err < bestErr) { bestErr = err; bestA = a; bestConf = smoothstep(25, 70, Math.sqrt(d2)); bestIsSkin = F === Fs; }
    }
    // Color matting is for hair. Skin edges (cheeks, ears, neck) are solid:
    // leave them to the outline, or light skin next to a bright wall fades.
    if (bestIsSkin) bestConf = 0;
    // Only clearly hair-colored pixels count as strands; faint matches are
    // wall texture or noise and would show as a gray haze.
    const colorA = smoothstep(0.2, 0.85, bestA);
    // Only trust color where the fit is good, and stay near the model's outline.
    const fit = bestErr < Infinity ? 1 - smoothstep(400, 2500, bestErr) : 0;
    const hairy = hairNear ? smoothstep(0.05, 0.25, hairNear[i]) : 1;
    const conf = bestConf * fit * smoothstep(0.02, 0.2, priorNear[i]) * plainness(bgInfo.texture[i]) * detail * hairy;
    used[i] = conf * (1 - body[i]);
    let a = shape + (colorA - shape) * conf;
    a = Math.min(shape + 0.4, Math.max(shape - 0.2, a));
    alpha[i] = a * (1 - body[i]) + crisp[i] * body[i];
  }
  // Light smoothing of the color-matted pixels to remove pixel noise.
  const alphaS = boxMean(alpha, w, h, 1);
  for (let i = 0; i < n; i++) if (used[i] > 0) alpha[i] += (alphaS[i] - alpha[i]) * used[i];
  // Specks far from the person are gone from M; make sure the matte agrees.
  const reach = boxMean(M, w, h, dHair * 2);
  for (let i = 0; i < n; i++) if (reach[i] <= 0) alpha[i] = 0;

  // --- 3. back to full resolution, keeping the original mask outside the region.
  const out = new Float32Array(W * H);
  const same = mask.width === W && mask.height === H;
  const sx = mask.width / W, sy = mask.height / H;
  const coarseAt = (x: number, y: number) =>
    smoothstep(0.3, 0.8, same ? mask.data[y * W + x] : sampleBilinear(mask.data, mask.width, mask.height, (x + 0.5) * sx, (y + 0.5) * sy));
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) out[y * W + x] = coarseAt(x, y);
  const feather = Math.max(4, 0.03 * Math.min(r.w, r.h));
  const fl = r.x > 0 ? feather : 0, fr = r.x + r.w < W ? feather : 0;
  const ft = r.y > 0 ? feather : 0, fb = r.y + r.h < H ? feather : 0;
  const ramp = (d: number, f: number) => (f === 0 ? 1 : Math.min(1, Math.max(0, d / f)));
  for (let ly = 0; ly < r.h; ly++) {
    const wy = Math.min(ramp(ly, ft), ramp(r.h - 1 - ly, fb));
    for (let lx = 0; lx < r.w; lx++) {
      const wgt = Math.min(wy, ramp(lx, fl), ramp(r.w - 1 - lx, fr));
      const a = sampleBilinear(alpha, w, h, (lx + 0.5) * k, (ly + 0.5) * k);
      const i = (ly + r.y) * W + lx + r.x;
      out[i] = a * wgt + out[i] * (1 - wgt);
    }
  }
  return { data: out, width: W, height: H, hair: mask.hair };
}

/**
 * Removes the old wall color from semi-transparent edge pixels, given the
 * final mask: solves I = a*F + (1-a)*B for the person color F, using the
 * local wall color B. Only used when the background is replaced.
 */
export function decontaminate(image: HTMLCanvasElement, alphaMask: PersonMask, head: HeadGeometry): HTMLCanvasElement {
  const W = image.width, H = image.height;
  const r = matteRegion(head, W, H, 700);
  const out = createCanvas(W, H);
  const octx = ctx2d(out);
  octx.drawImage(image, 0, 0);
  if (r.ww < 16 || r.wh < 16) return out;
  const { ww: w, wh: h, k } = r;
  const n = w * h;
  const rgb = regionPixels(image, r);
  const a = regionMask(alphaMask, W, H, r);
  const bgW = new Float32Array(n), fgW = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (a[i] < 0.03) bgW[i] = 1;
    else if (a[i] > 0.97) fgW[i] = 1;
  }
  const rc = Math.max(3, Math.round(0.06 * head.headHeight * k));
  const bgInfo = localColor(rgb, bgW, w, h, rc);
  const B = bgInfo.color;
  const F = localColor(rgb, fgW, w, h, rc).color;
  const plain = new Float32Array(n);
  for (let i = 0; i < n; i++) plain[i] = plainness(bgInfo.texture[i]);

  const img = octx.getImageData(r.x, r.y, r.w, r.h);
  const d = img.data;
  const sx = alphaMask.width / W, sy = alphaMask.height / H;
  const Bc = [0, 1, 2].map((c) => { const v = new Float32Array(n); for (let i = 0; i < n; i++) v[i] = B[i * 3 + c]; return v; });
  const Fc = [0, 1, 2].map((c) => { const v = new Float32Array(n); for (let i = 0; i < n; i++) v[i] = F[i * 3 + c]; return v; });
  for (let y = 0; y < r.h; y++) {
    for (let x = 0; x < r.w; x++) {
      const al = sampleBilinear(alphaMask.data, alphaMask.width, alphaMask.height, (r.x + x + 0.5) * sx, (r.y + y + 0.5) * sy);
      if (al <= 0.01 || al >= 0.99) continue;
      const wx = (x + 0.5) * k, wy = (y + 0.5) * k;
      const b0 = sampleBilinear(Bc[0], w, h, wx, wy);
      if (b0 < 0) continue; // no wall nearby to compare against
      const f0 = sampleBilinear(Fc[0], w, h, wx, wy);
      // On a busy background the local wall color is a poor guess: change less.
      const amount = sampleBilinear(plain, w, h, wx, wy);
      if (amount <= 0.01) continue;
      // Dividing by a tiny alpha amplifies noise: cap it, and for the faintest
      // pixels lean on the nearby person color.
      const div = Math.max(al, 0.25);
      const keepOwn = smoothstep(0.02, 0.12, al);
      const i = (y * r.w + x) * 4;
      for (let c = 0; c < 3; c++) {
        const bc = c === 0 ? b0 : sampleBilinear(Bc[c], w, h, wx, wy);
        const fc = c === 0 ? f0 : sampleBilinear(Fc[c], w, h, wx, wy);
        let solved = Math.min(255, Math.max(0, bc + (d[i + c] - bc) / div));
        if (fc >= 0) solved = fc + (solved - fc) * keepOwn;
        d[i + c] = d[i + c] + (solved - d[i + c]) * amount;
      }
    }
  }
  octx.putImageData(img, r.x, r.y);
  return out;
}
