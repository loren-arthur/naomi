// Tiny pub/sub store digesting trace events into UI-shaped state.
//
// Avoids pulling in zustand/redux for one screen's worth of state. Use
// `useTraceStore(selector)` from React; the hook re-renders only when
// the selected slice changes (referential equality).

import { useSyncExternalStore } from "react";
import type { TraceEvent } from "./api";
import { extractUserFacingText } from "./api";

export interface ChatLine {
  id: string;
  who: "user" | "naomi";
  text: string;
  ts: string | undefined;
  pending?: boolean;
  failed?: boolean;
}

export interface NeuromodState {
  arousal: number;
  mode: string;
  context_pressure: number;
}

export interface PlanStep {
  tool?: string;
  reason?: string;
  [k: string]: unknown;
}

export interface PlanState {
  goal: string;
  steps: PlanStep[];
}

export interface TraceState {
  chat: ChatLine[];
  neuromod: NeuromodState | null;
  plan: PlanState | null;
  thinking: { source: string; text: string; ts: string | undefined }[];
  seen: Set<string>;
  ingest: (ev: TraceEvent) => void;
  addOptimisticUserChat: (text: string) => string;
  markChatFailed: (id: string) => void;
}

const CHAT_CAP = 500;
const THINKING_CAP = 200;
const SEEN_CAP = 4096;

let state: TraceState = {
  chat: [],
  neuromod: null,
  plan: null,
  thinking: [],
  seen: new Set(),
  ingest: () => {},
  addOptimisticUserChat: () => "",
  markChatFailed: () => {},
};

const listeners = new Set<() => void>();

function emit() {
  for (const l of listeners) l();
}

function setState(updater: (s: TraceState) => TraceState) {
  state = updater(state);
  emit();
}

function trim<T>(arr: T[], cap: number): T[] {
  if (arr.length <= cap) return arr;
  return arr.slice(arr.length - cap);
}

function rememberSeen(id: string) {
  if (state.seen.has(id)) return false;
  const seen = new Set(state.seen);
  seen.add(id);
  if (seen.size > SEEN_CAP) {
    // Drop arbitrary entries when we hit the cap. Set iteration order
    // is insertion order in modern JS, so this drops the oldest.
    const it = seen.values();
    const drop = SEEN_CAP / 4;
    for (let i = 0; i < drop; i++) {
      const v = it.next();
      if (v.done) break;
      seen.delete(v.value);
    }
  }
  state = { ...state, seen };
  return true;
}

const ingest = (ev: TraceEvent) => {
  if (!ev || typeof ev !== "object") return;
  const id = ev.event_id as string | undefined;
  if (id && !rememberSeen(id)) return;
  const data = (ev.data ?? {}) as Record<string, unknown>;
  const ts = ev.timestamp_wall as string | undefined;

  switch (ev.type) {
    case "Observation": {
      const channel = data.channel as string | undefined;
      const raw = (data.raw ?? {}) as Record<string, unknown>;
      if (channel === "chat") {
        const text = typeof raw.text === "string" ? raw.text : "";
        if (!text) break;
        // If we have a pending optimistic line matching this text,
        // confirm it instead of duplicating.
        const idx = state.chat.findIndex(
          (l) => l.who === "user" && l.pending && l.text === text,
        );
        if (idx >= 0) {
          const next = state.chat.slice();
          next[idx] = { ...next[idx], pending: false, failed: false, ts };
          setState((s) => ({ ...s, chat: next }));
          break;
        }
        setState((s) => ({
          ...s,
          chat: trim(
            [...s.chat, { id: id ?? cryptoRandom(), who: "user", text, ts }],
            CHAT_CAP,
          ),
        }));
      }
      break;
    }
    case "PlannerProposal": {
      const text = (data.reasoning_text as string) || "";
      if (text) {
        setState((s) => ({
          ...s,
          thinking: trim(
            [...s.thinking, { source: "planner", text, ts }],
            THINKING_CAP,
          ),
        }));
        const speech = extractUserFacingText(text);
        if (speech) {
          setState((s) => ({
            ...s,
            chat: trim(
              [...s.chat, { id: id ?? cryptoRandom(), who: "naomi", text: speech, ts }],
              CHAT_CAP,
            ),
          }));
        }
      }
      break;
    }
    case "Reflection": {
      const text = (data.reasoning_text as string) || "";
      if (text) {
        setState((s) => ({
          ...s,
          thinking: trim(
            [...s.thinking, { source: "reflection", text, ts }],
            THINKING_CAP,
          ),
        }));
      }
      break;
    }
    case "NeuromodSnapshot": {
      setState((s) => ({
        ...s,
        neuromod: {
          arousal: Number(data.arousal ?? 0),
          mode: String(data.mode ?? "wake"),
          context_pressure: Number(data.context_pressure ?? 0),
        },
      }));
      break;
    }
    case "PlanCommit": {
      const plan = (data.plan ?? {}) as Record<string, unknown>;
      const steps = (plan.steps as PlanStep[] | undefined) ?? [];
      setState((s) => ({
        ...s,
        plan: { goal: (plan.goal as string) || "", steps },
      }));
      break;
    }
    default:
      break;
  }
};

const addOptimisticUserChat = (text: string): string => {
  const id = cryptoRandom();
  setState((s) => ({
    ...s,
    chat: trim(
      [
        ...s.chat,
        {
          id,
          who: "user",
          text,
          ts: new Date().toISOString(),
          pending: true,
        },
      ],
      CHAT_CAP,
    ),
  }));
  return id;
};

const markChatFailed = (lineId: string) => {
  setState((s) => ({
    ...s,
    chat: s.chat.map((l) =>
      l.id === lineId ? { ...l, pending: false, failed: true } : l,
    ),
  }));
};

state = { ...state, ingest, addOptimisticUserChat, markChatFailed };

function cryptoRandom(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return Math.random().toString(36).slice(2);
}

export function useTraceStore<T>(selector: (s: TraceState) => T): T {
  return useSyncExternalStore(
    (notify) => {
      listeners.add(notify);
      return () => listeners.delete(notify);
    },
    () => selector(state),
    () => selector(state),
  );
}
