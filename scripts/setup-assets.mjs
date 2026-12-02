// Copies the MediaPipe WebAssembly runtime out of node_modules and downloads
// the two ML models into public/mediapipe so the app can serve everything
// itself. Photos are processed entirely on the device; these files are the
// only things the browser downloads.
import { copyFile, mkdir, readdir, stat, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const outDir = join(root, 'public', 'mediapipe');
const wasmSrc = join(root, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');

const MODELS = {
  'face_landmarker.task':
    'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
  'selfie_segmenter.tflite':
    'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite',
  'selfie_multiclass_256x256.tflite':
    'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite',
};

async function exists(path) {
  try {
    return (await stat(path)).size > 0;
  } catch {
    return false;
  }
}

await mkdir(join(outDir, 'wasm'), { recursive: true });
await mkdir(join(outDir, 'models'), { recursive: true });

for (const file of await readdir(wasmSrc)) {
  await copyFile(join(wasmSrc, file), join(outDir, 'wasm', file));
}

for (const [name, url] of Object.entries(MODELS)) {
  const dest = join(outDir, 'models', name);
  if (await exists(dest)) continue;
  process.stdout.write(`Downloading ${name}... `);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to download ${url}: ${res.status}`);
  await writeFile(dest, Buffer.from(await res.arrayBuffer()));
  console.log('done');
}

console.log('MediaPipe assets ready in public/mediapipe');
