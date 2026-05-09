// Thin wrappers over the bridge HTTP surface.
//
// Trace events on /events are tagged `{ type, data }` (adjacent-tagged
// serde enum on the daemon side). We only surface the variants the UI
// renders; the rest pass through as `{ type, data }` and are ignored.

export interface MemoryEntry {
  name: string;
  title: string | null;
  description: string | null;
  type: string | null;
  size: number;
  mtime: number | null;
}

export interface MemoryDoc {
  name: string;
  body: string;
  frontmatter: Record<string, unknown> | null;
}

export async function listMemories(): Promise<MemoryEntry[]> {
  const r = await fetch("/api/memories");
  if (!r.ok) throw new Error(`list memories: ${r.status}`);
  return r.json();
}

export async function readMemory(name: string): Promise<MemoryDoc> {
  const r = await fetch(`/api/memories/${encodeURI(name)}`);
  if (!r.ok) throw new Error(`read memory ${name}: ${r.status}`);
  return r.json();
}

export async function submitInput(text: string): Promise<void> {
  const r = await fetch("/input", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!r.ok) throw new Error(`submit input: ${r.status}`);
}

export async function healthz(): Promise<boolean> {
  try {
    const r = await fetch("/healthz");
    return r.ok;
  } catch {
    return false;
  }
}

export interface TraceEvent {
  event_id: string;
  cycle_id?: string;
  timestamp_wall?: string;
  type: string;
  data?: Record<string, unknown>;
  [k: string]: unknown;
}

export function streamEvents(
  onEvent: (e: TraceEvent) => void,
  opts: { backfill?: number } = {},
): () => void {
  const params = new URLSearchParams({ follow: "true" });
  if (opts.backfill && opts.backfill > 0) {
    params.set("backfill", String(opts.backfill));
  }
  const url = `/events?${params.toString()}`;
  const es = new EventSource(url);
  es.onmessage = (msg) => {
    if (!msg.data) return;
    try {
      const ev = JSON.parse(msg.data) as TraceEvent;
      onEvent(ev);
    } catch (err) {
      console.warn("event parse error", err, msg.data);
    }
  };
  es.onerror = (err) => {
    // EventSource auto-reconnects; informational only.
    console.debug("events: stream error", err);
  };
  return () => es.close();
}

// --- text helpers ----------------------------------------------------

const TOOL_CALL_RE = /<tool_call>[\s\S]*?<\/tool_call>/g;
const THINK_PAIR_RE = /<think>[\s\S]*?<\/think>/g;
const THINK_ORPHAN_CLOSE_RE = /^[\s\S]*?<\/think>/;
const THINK_ORPHAN_OPEN_RE = /<think>[\s\S]*$/;

/**
 * Strip `<think>` and `<tool_call>` blocks from a planner emission to
 * recover what naomi said *to the user*. Mirrors the Rust+Python
 * extractors in the daemon and the Textual client.
 */
export function extractUserFacingText(raw: string): string {
  let out = raw.replace(TOOL_CALL_RE, "");
  out = out.replace(THINK_PAIR_RE, "");
  if (out.includes("</think>")) {
    out = out.replace(THINK_ORPHAN_CLOSE_RE, "");
  }
  if (out.includes("<think>")) {
    out = out.replace(THINK_ORPHAN_OPEN_RE, "");
  }
  return out.trim();
}
