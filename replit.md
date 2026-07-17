# PixelHumanizr Pro

A pixel art humanizer that strips AI signatures from generated pixel art, making it look convincingly hand-crafted. Applies jitter, imperfections, shading variation, symmetry breaking, and dithering.

## Architecture

| Layer | Tech | Port |
|-------|------|------|
| Frontend | React + Vite + Tailwind (retro terminal theme) | `$PORT` (22446 dev) |
| API Server | Express + TypeScript | `$PORT` (8080 dev) |
| Image Processor | Flask + Pillow + OpenCV + scikit-image | 6800 (internal only) |

- **`artifacts/pixelhumanizr/`** — React frontend (drag-drop upload, before/after viewer, intensity + algorithm controls)
- **`artifacts/api-server/`** — Express proxy; routes `/api/humanize`, `/api/gallery`, `/api/images/*` to the Flask service
- **`services/image-processor/`** — Flask service with the core humanization pipeline (`humanizer.py`)
- **`lib/`** — Shared API types (OpenAPI spec, generated Zod validators, React query hooks)

## How to Run

Three workflows must all be running:

1. **Flask Image Processor** — `cd services/image-processor && FLASK_PORT=6800 python3 app.py`
2. **API Server** — `pnpm --filter @workspace/api-server run dev`
3. **PixelHumanizr Pro (web)** — `pnpm --filter @workspace/pixelhumanizr run dev`

Install dependencies once:
```bash
pnpm install
pip install -r services/image-processor/requirements.txt
```

## User Preferences

_None recorded yet._
