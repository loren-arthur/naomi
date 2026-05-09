import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { promises as fs } from "node:fs";
import * as path from "node:path";
import * as os from "node:os";
import type { Plugin, ViteDevServer } from "vite";
import type { IncomingMessage, ServerResponse } from "node:http";
import yaml from "js-yaml";

// ----------------------------------------------------------------------
// Frontend-only review mode.
//
// Resolves `~/naomi/memories/` (override with NAOMI_WORKSPACE) and
// serves it under /api/memories. The /healthz, /events, /input
// daemon endpoints are stubbed so the SPA renders without a running
// naomi backend.
//
// In real prod, naomi-web-bridge replaces all of this.
// ----------------------------------------------------------------------

function resolveWorkspace(): string {
  const ws = process.env.NAOMI_WORKSPACE;
  if (ws) return ws;
  return path.join(os.homedir(), "naomi");
}

function send(
  res: ServerResponse,
  status: number,
  body: unknown,
  contentType = "application/json",
): void {
  const payload = typeof body === "string" ? body : JSON.stringify(body);
  res.statusCode = status;
  res.setHeader("content-type", contentType);
  res.end(payload);
}

function splitFrontmatter(text: string): { fm: unknown; body: string } {
  const stripped = text.replace(/^﻿/, "");
  if (!stripped.startsWith("---")) return { fm: null, body: text };
  const after = stripped.slice(3).replace(/^\n/, "");
  const close = after.indexOf("\n---");
  if (close < 0) return { fm: null, body: text };
  const fmText = after.slice(0, close);
  const rest = after.slice(close + 4).replace(/^\n/, "");
  let fm: unknown = null;
  try {
    fm = yaml.load(fmText) ?? null;
  } catch {
    fm = null;
  }
  return { fm, body: rest };
}

function safeJoin(root: string, name: string): string | null {
  if (!name || name.startsWith("/") || name.includes("..")) return null;
  if (/[\\]/.test(name)) return null;
  return path.join(root, name);
}

async function listMarkdown(root: string): Promise<
  {
    name: string;
    title: string | null;
    description: string | null;
    type: string | null;
    size: number;
    mtime: number | null;
  }[]
> {
  const out: {
    name: string;
    title: string | null;
    description: string | null;
    type: string | null;
    size: number;
    mtime: number | null;
  }[] = [];
  async function walk(dir: string, prefix: string) {
    let entries;
    try {
      entries = await fs.readdir(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const ent of entries) {
      const abs = path.join(dir, ent.name);
      const rel = prefix ? `${prefix}/${ent.name}` : ent.name;
      if (ent.isDirectory()) {
        await walk(abs, rel);
      } else if (ent.isFile() && ent.name.endsWith(".md")) {
        const stat = await fs.stat(abs).catch(() => null);
        const text = await fs.readFile(abs, "utf8").catch(() => "");
        const { fm } = splitFrontmatter(text);
        const f = (fm ?? {}) as Record<string, unknown>;
        out.push({
          name: rel,
          title: typeof f.name === "string" ? f.name : null,
          description: typeof f.description === "string" ? f.description : null,
          type: typeof f.type === "string" ? f.type : null,
          size: stat?.size ?? 0,
          mtime: stat ? Math.floor(stat.mtimeMs / 1000) : null,
        });
      }
    }
  }
  await walk(root, "");
  out.sort((a, b) => a.name.localeCompare(b.name));
  return out;
}

function memoriesPlugin(workspace: string): Plugin {
  const root = path.join(workspace, "memories");
  console.log(`[naomi-web] serving memories from ${root}`);
  return {
    name: "naomi-memories-dev",
    configureServer(server: ViteDevServer) {
      server.middlewares.use(async (req: IncomingMessage, res, next) => {
        const url = req.url ?? "";

        if (url === "/healthz" || url.startsWith("/healthz?")) {
          // The SPA pings this for the online/offline pill. Returning
          // 503 keeps the UI honest about the daemon being absent in
          // review mode.
          return send(res, 503, "stub: no daemon");
        }

        if (url.startsWith("/events")) {
          // Open a do-nothing SSE stream so EventSource doesn't churn
          // through retries.
          res.statusCode = 200;
          res.setHeader("content-type", "text/event-stream");
          res.setHeader("cache-control", "no-cache");
          res.write(": review-mode stub\n\n");
          // keep the socket alive; close on client disconnect.
          req.on("close", () => res.end());
          return;
        }

        if (url === "/input" && req.method === "POST") {
          return send(res, 503, { error: "stub: no daemon" });
        }

        if (url === "/api/memories" || url === "/api/memories/") {
          try {
            const rows = await listMarkdown(root);
            return send(res, 200, rows);
          } catch (e) {
            return send(res, 500, { error: String(e) });
          }
        }

        if (url.startsWith("/api/memories/")) {
          const raw = url.slice("/api/memories/".length).split("?")[0];
          const name = decodeURIComponent(raw);
          const abs = safeJoin(root, name);
          if (!abs) return send(res, 400, { error: "invalid path" });
          try {
            const text = await fs.readFile(abs, "utf8");
            const { fm, body } = splitFrontmatter(text);
            return send(res, 200, { name, body, frontmatter: fm });
          } catch (e: unknown) {
            const err = e as NodeJS.ErrnoException;
            if (err.code === "ENOENT") {
              return send(res, 404, { error: "not found" });
            }
            return send(res, 500, { error: String(e) });
          }
        }

        next();
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), memoriesPlugin(resolveWorkspace())],
  server: {
    host: "0.0.0.0",
    port: 5169,
    strictPort: true,
  },
});
