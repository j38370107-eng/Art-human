/**
 * Proxy route: forwards image-processing requests to the Flask service
 * running on FLASK_PORT (default 6800) at localhost.
 *
 * Flask handles: /humanize, /gallery, /gallery/:id, /images/:filename
 * This router is mounted at /api in app.ts, so the paths here are
 * relative (no /api prefix) — which matches what Flask expects.
 */
import { Router } from "express";
import type { Request, Response } from "express";
import { logger } from "../lib/logger";

const FLASK_PORT = process.env.FLASK_PORT || "6800";
const FLASK_BASE = `http://localhost:${FLASK_PORT}`;

const router = Router();

async function proxyToFlask(req: Request, res: Response): Promise<void> {
  const targetPath = req.path;
  const query = req.url.includes("?") ? "?" + req.url.split("?").slice(1).join("?") : "";
  const url = `${FLASK_BASE}${targetPath}${query}`;

  // Collect raw body bytes (important for multipart/form-data uploads)
  const chunks: Buffer[] = [];
  await new Promise<void>((resolve, reject) => {
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", resolve);
    req.on("error", reject);
  });

  const rawBody = chunks.length > 0 ? Buffer.concat(chunks) : null;

  const forwardHeaders: Record<string, string> = {};
  if (req.headers["content-type"]) {
    forwardHeaders["content-type"] = req.headers["content-type"] as string;
  }

  try {
    const response = await fetch(url, {
      method: req.method,
      headers: forwardHeaders,
      body: rawBody && rawBody.length > 0 ? rawBody : undefined,
      // @ts-ignore — Node.js 18+ requires duplex for streaming request bodies
      duplex: "half",
    });

    res.status(response.status);

    const contentType = response.headers.get("content-type");
    if (contentType) res.setHeader("content-type", contentType);

    const data = await response.arrayBuffer();
    res.send(Buffer.from(data));
  } catch (err) {
    logger.error({ err, url }, "Flask proxy error");
    if (!res.headersSent) {
      res.status(502).json({ error: "Image processing service unavailable. Please wait a moment and try again." });
    }
  }
}

// Image processing
router.post("/humanize", proxyToFlask);

// Gallery
router.get("/gallery", proxyToFlask);
router.delete("/gallery/:id", proxyToFlask);

// Static image serving
router.get("/images/:filename", proxyToFlask);

export default router;
