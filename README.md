# Passport Photo (self-serve)

A mobile web app that takes a photo with your phone's front camera, turns it
into a compliant **U.S. passport photo (2 × 2 in)**, and lays it out on a
**4 × 6 in print** you can order at CVS (or Walgreens, Walmart, Costco…) for
the price of a regular photo print.

Everything runs in the browser. The photo never leaves the device.

## How it works

1. **Camera with live guide**: front camera (switchable), an oval to line your
   head up with, and live tips ("Move closer", "Keep your head level",
   "Hold the phone at eye level"…). Includes a 3 s / 10 s self-timer so you can
   prop the phone up. You can also upload an existing photo.
2. **Auto-fit**: [MediaPipe](https://ai.google.dev/edge/mediapipe) face
   landmarks find your eyes and chin, and person segmentation finds the top of
   your hair. The photo is then straightened, using both the eye line and the
   forehead-to-chin axis so the whole face reads as upright, and scaled to
   State Department specs:
   - head (chin to top of hair) **1″–1⅜″**, targeting the middle of the range
   - eyes **1⅛″–1⅜″** from the bottom edge
3. **White background**: optional background replacement. A light
   segmentation model covers the whole picture. The head-and-shoulders area
   then goes through MediaPipe's larger *multiclass* model, which traces edges
   far better against dark or busy backgrounds and labels hair separately.
   A guided filter then snaps the mask to the real edges. Edge matting then:
   - removes stray specks, fills small holes in the body, and smooths the
     clothing outline;
   - works out true partial transparency for hair edges by comparing each edge
     pixel with the local hair or skin color and the local wall color, so fine
     strands survive;
   - removes the old wall color from semi-transparent edge pixels, so there's
     no gray halo against the white.

   On busy backgrounds, or when the face is small in the frame, the color
   steps hold back automatically.
4. **Photo check**: head size, eye position, tilt, facing the camera, eyes
   open, expression, lighting, background, framing and resolution, each with a
   pass, warning or fail. Drag, pinch, zoom, rotate and brightness controls
   with on-photo guide bands let you fix anything by hand.
5. **Touch-ups (optional, off by default)**:
   - *Studio lighting* gives the look of soft, even, frontal light. It
     measures the light from facial skin only, so a dark shirt or hair isn't
     mistaken for shadow. It then removes most of the side-to-side or
     top-down falloff, lifts local shadows (under the eyes, beside the nose,
     under the chin) and fixes an indoor color cast using the wall behind
     you. It also brightens an underexposed face, at most 1.5×, so darker
     skin tones aren't lightened. Adjustable strength.
   - *Level shoulders* compares the shoulder outline on both sides and gently
     shears everything below the chin until they're level. The head isn't
     touched.
   - *Smooth blemishes* finds small red or dark spots on the skin and fills
     them in from the surrounding skin while keeping the fine texture. Eyes,
     brows, lips, nostrils, hair, moles and line-shaped features such as
     wrinkles are left alone.

   State Department rules don't allow edits that change your appearance, so
   keep these light.
6. **4 × 6 print sheet**: 1800 × 1200 px JPEG at 300 DPI with either two
   photos plus cut marks and a 1-inch ruler for checking the print scale
   (recommended), or six photos edge to edge. There's also a **600 × 600 digital photo** for
   online passport renewal.

### Printing at CVS

Save the 4×6 image → CVS app / cvs.com/photo → **Prints → 4×6** → upload →
keep the whole image if it offers to crop (it's already exactly 3:2) →
same-day pickup → measure the 1-inch ruler, then cut along the marks.

## Development

```bash
npm install
npm run dev       # http://localhost:5173
npm run build     # production build in dist/
npm run preview   # serve the build
```

`npm run dev` and `npm run build` first run `scripts/setup-assets.mjs`, which
copies the MediaPipe WebAssembly runtime out of `node_modules` and downloads
the three models (`face_landmarker.task`, `selfie_segmenter.tflite`,
`selfie_multiclass_256x256.tflite`) into
`public/mediapipe/` (git-ignored). The app serves these itself, so there are
no third-party requests at runtime.

Browsers only allow camera access on **HTTPS** (or `localhost`). To try the
camera on a phone, deploy the app (below) or open the dev server through an
HTTPS tunnel. Upload works over plain HTTP.

## Deploying

The build is a static site (`dist/`), so it can go on any static host.

- **GitHub Pages**: `.github/workflows/deploy.yml` builds and deploys on every
  push to `main`. Enable it once under *Settings → Pages → Source: GitHub
  Actions*. The site will be at `https://<user>.github.io/self-serve-photo/`.
- **Netlify / Vercel / Cloudflare Pages**: build command `npm run build`,
  output directory `dist`.

## Project layout

| File | Purpose |
| --- | --- |
| `src/spec.ts` | Passport and print dimensions |
| `src/vision.ts` | MediaPipe loading, face landmarks, two-pass segmentation |
| `src/refine.ts` | Guided filter for mask edges |
| `src/matte.ts` | Edge matting: shape cleanup, hair transparency, color decontamination |
| `src/retouch.ts` | Shoulder leveling and blemish smoothing |
| `src/lighting.ts` | Studio lighting (fill light, white balance, exposure) |
| `src/face.ts` | Landmarks → eyes, chin, roll/yaw/pitch, blink, mouth |
| `src/fit.ts` | Top-of-head detection, auto-fit transform, measurements |
| `src/render.ts` | Renders the 2×2 photo (crop, rotate, background, brightness) |
| `src/checks.ts` | Compliance checks |
| `src/camera.ts` | Camera, live guidance, oval overlay |
| `src/sheet.ts` | 4×6 layouts, 300-DPI JPEG export, share/download |
| `src/main.ts` | UI flow |

## Disclaimer

The checks follow the U.S. Department of State photo requirements, but the
passport agency makes the final call. For best results use a plain light
wall, soft even light from the front, no glasses, and a neutral expression.
