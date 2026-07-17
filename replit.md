# PixelHumanizr Pro

A powerful pixel art humanizer that strips AI signatures from AI-generated pixel sprites, making them look convincingly hand-made.

## Run & Operate

- `pnpm --filter @workspace/pixelhumanizr run dev` — run the React frontend (port assigned by artifact)
- `pnpm --filter @workspace/api-server run dev` — run the Express proxy API server
- `cd services/image-processor && /home/runner/workspace/.pythonlibs/bin/python3 app.py` — run the Flask image processor (port 6800)
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API hooks and Zod schemas from the OpenAPI spec

## Stack

- pnpm workspaces, Node.js 24, TypeScript 5.9
- **Frontend**: React + Vite, Tailwind CSS v4, `@workspace/pixelhumanizr`
- **API proxy**: Express 5, `@workspace/api-server` at `/api`
- **Image processing**: Python Flask at `localhost:6800` (internal), proxied via Express
- **Image libraries**: Pillow, NumPy, OpenCV (headless), scikit-image, piexif
- **API codegen**: Orval (from OpenAPI spec in `lib/api-spec/openapi.yaml`)

## Where things live

- `artifacts/pixelhumanizr/src/` — React frontend (single-page app at `/`)
- `artifacts/api-server/src/routes/flask-proxy.ts` — Express proxy to Flask
- `services/image-processor/app.py` — Flask app (gallery CRUD + image serving)
- `services/image-processor/humanizer.py` — Core 6-step humanization pipeline
- `services/image-processor/data/` — Gallery JSON + stored images (git-ignored)
- `lib/api-spec/openapi.yaml` — API contract (source of truth)

## Architecture decisions

- Flask runs on port 6800 (internal only); Express at `/api` proxies to it. This keeps Python image libs isolated and avoids bundling them with Node.
- Gallery is stored as a flat JSON file + PNG files in `services/image-processor/data/`. No database needed for this use case.
- Python is installed in `.pythonlibs/` — always use the full path `/home/runner/workspace/.pythonlibs/bin/python3` for the Flask workflow.
- The `lib/api-zod` tsconfig includes `"dom"` lib so Orval-generated `File`/`Blob` types compile correctly.
- Multipart form uploads bypass the generated React Query hook and use native `fetch(FormData)` directly on the frontend; the typed response shape still matches the generated `GalleryItem` type.

## Product

- Upload pixel art via drag & drop
- Choose intensity (Gentle / Medium / Strong) and toggle algorithm flags
- Pipeline: metadata stripping → pattern breaking → edge jitter → color humanization → texture wear → hand dithering → multi-encode
- Before/After side-by-side viewer with draggable divider, zoom, and pixel grid overlay
- HTML5 Canvas pixel editor (pencil, eraser, eyedropper) with undo/redo
- Gallery of previous humanized sprites with delete + download

## User preferences

_Populate as you build — explicit user instructions worth remembering across sessions._

## Gotchas

- Always use `/home/runner/workspace/.pythonlibs/bin/python3` in the Flask workflow (system Python won't find pip packages)
- After adding Python packages, update `services/image-processor/requirements.txt` too
- `pnpm --filter @workspace/api-spec run codegen` must be run after any OpenAPI spec change
- The Express body parsers (json/urlencoded) don't touch multipart — raw stream stays intact for the Flask proxy
