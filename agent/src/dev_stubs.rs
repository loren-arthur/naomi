//! In-process stubs for the three inference traits.
//!
//! These let the wake loop run with no model servers — useful for end-to-end
//! integration of the orchestrator before the real Qwen3 / bge-m3 / RWKV-7
//! backends are wired in. The stubs are deliberately deterministic and
//! side-effect-free apart from a debug-only event log on the amygdala stub.

use std::collections::HashMap;
use std::sync::Mutex;

use async_trait::async_trait;

use naomi_inference::{
    AmygdalaTrunk, ChatCompletionRequest, ChatCompletionResponse, EmbedRequest, EmbedResponse,
    Embedder, InferenceError, NaomiId, Planner, ReadoutKind, ReadoutResponse, RenderedEvent,
    SessionId, Usage,
};
use naomi_trace::AmygdalaSignal;

/// Planner that responds to a chat turn by echoing it back via
/// `user_message`, and otherwise emits a single `<wait/>` step. Output is
/// shaped to parse cleanly with `crate::parser::parse`.
pub struct StubPlanner;

impl StubPlanner {
    pub fn new() -> Self {
        Self
    }

    /// Pull the most recent `user: ...` line from the rendered conversation
    /// section the cycle hands to the planner.
    fn latest_user_turn(req: &ChatCompletionRequest) -> Option<String> {
        let user_block = req.messages.iter().find(|m| {
            matches!(m.role, naomi_inference::ChatRole::User)
        })?;
        let mut last: Option<String> = None;
        let mut in_conversation = false;
        for line in user_block.content.lines() {
            if line.trim_start().starts_with("## conversation") {
                in_conversation = true;
                continue;
            }
            if in_conversation && line.starts_with("## ") {
                in_conversation = false;
                continue;
            }
            if in_conversation {
                if let Some(rest) = line.strip_prefix("user: ") {
                    last = Some(rest.to_string());
                }
            }
        }
        last
    }
}

impl Default for StubPlanner {
    fn default() -> Self {
        Self::new()
    }
}

impl StubPlanner {
    /// Recognize a nap-summary system prompt so the stub can emit prose
    /// instead of the plan format. The discriminator: a nap-summary
    /// system prompt is JUST the nap_summary template — it does not
    /// include the cycle's "## tools" / "## neuromodulators" sections.
    /// (Earlier heuristic matched on "nap" + "summar" anywhere in
    /// system, which false-positived because the take_nap tool
    /// description in the regular system prompt also contains both.)
    fn looks_like_nap_summary(req: &ChatCompletionRequest) -> bool {
        let sys = &req.system;
        sys.to_lowercase().contains("taking a nap") && !sys.contains("## tools")
    }
}

#[async_trait]
impl Planner for StubPlanner {
    async fn propose(
        &self,
        req: ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, InferenceError> {
        if Self::looks_like_nap_summary(&req) {
            // Echo a tiny canned summary that the test can recognize. We
            // don't try to actually summarize the WM — the contract is
            // just "non-empty plausible prose."
            return Ok(ChatCompletionResponse {
                text: "(stub) Open thread: prior conversation pending; no commitments lost."
                    .to_string(),
                structured: None,
                usage: Usage::default(),
            });
        }
        let text = match Self::latest_user_turn(&req) {
            Some(turn) => {
                // Escape any embedded `</user_message>` so the parser doesn't
                // see an early close. The parser is content-verbatim so any
                // accidental `<` in the user's text is fine; only the literal
                // close tag would confuse it.
                let safe = turn.replace("</user_message>", "<\\/user_message>");
                format!(
                    "I should acknowledge what the user said.\n\n\
                     <plan goal=\"reply to the user's chat\">\n\
                     <step reason=\"echo the user's message back so they know I'm here\">\n\
                     <user_message>(stub) I heard: {safe}</user_message>\n\
                     </step>\n\
                     </plan>"
                )
            }
            None => {
                "Nothing pressing — stay idle.\n\n\
                 <plan goal=\"idle this tick\">\n\
                 <step reason=\"no work pending\">\n\
                 <wait></wait>\n\
                 </step>\n\
                 </plan>"
                    .to_string()
            }
        };
        Ok(ChatCompletionResponse {
            text,
            structured: None,
            usage: Usage::default(),
        })
    }

    // upload_adapter / list_adapters: keep the trait's default (returns
    // Transport("not supported by this backend")). Stub-mode never trains.
}

/// Embedder that returns zero-vectors at a fixed dim. Cosine retrieval
/// against an empty index will return nothing, which is fine — this stub
/// only exists so the cycle's embed-then-retrieve fanout has a body.
pub struct StubEmbedder {
    dim: u32,
}

impl StubEmbedder {
    pub fn new(dim: u32) -> Self {
        Self { dim }
    }

    pub fn dim(&self) -> u32 {
        self.dim
    }
}

impl Default for StubEmbedder {
    fn default() -> Self {
        Self::new(1024)
    }
}

#[async_trait]
impl Embedder for StubEmbedder {
    async fn embed(&self, req: EmbedRequest) -> Result<EmbedResponse, InferenceError> {
        let vectors = req
            .texts
            .iter()
            .map(|_| vec![0.0_f32; self.dim as usize])
            .collect();
        Ok(EmbedResponse {
            vectors,
            dim: self.dim,
        })
    }
}

/// Amygdala stub. Mints session ids; logs consumed events into an in-memory
/// map for debugging; returns a flat zero readout so the soft interrupt
/// never trips during stub-mode runs.
pub struct StubAmygdala {
    sessions: Mutex<HashMap<(NaomiId, SessionId), Vec<RenderedEvent>>>,
}

impl StubAmygdala {
    pub fn new() -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
        }
    }
}

impl Default for StubAmygdala {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl AmygdalaTrunk for StubAmygdala {
    async fn open_session(&self, naomi_id: NaomiId) -> Result<SessionId, InferenceError> {
        let sid = SessionId::new();
        self.sessions
            .lock()
            .expect("stub amygdala mutex")
            .insert((naomi_id, sid), Vec::new());
        Ok(sid)
    }

    async fn restore_session(
        &self,
        naomi_id: NaomiId,
        _blob: Vec<u8>,
    ) -> Result<SessionId, InferenceError> {
        let sid = SessionId::new();
        self.sessions
            .lock()
            .expect("stub amygdala mutex")
            .insert((naomi_id, sid), Vec::new());
        Ok(sid)
    }

    async fn consume(
        &self,
        naomi_id: NaomiId,
        session: SessionId,
        events: Vec<RenderedEvent>,
    ) -> Result<(), InferenceError> {
        let mut guard = self.sessions.lock().expect("stub amygdala mutex");
        guard.entry((naomi_id, session)).or_default().extend(events);
        Ok(())
    }

    async fn readout(
        &self,
        _naomi_id: NaomiId,
        _session: SessionId,
        _kind: ReadoutKind,
    ) -> Result<ReadoutResponse, InferenceError> {
        Ok(ReadoutResponse {
            signal: AmygdalaSignal {
                valence: 0.0,
                arousal: 0.0,
                novelty: 0.0,
                interrupt_strength: 0.0,
            },
            rnd_loss: 0.0,
            state_hash: "stub".into(),
        })
    }

    async fn checkpoint(
        &self,
        _naomi_id: NaomiId,
        _session: SessionId,
    ) -> Result<Vec<u8>, InferenceError> {
        Ok(b"stub-blob".to_vec())
    }

    async fn close_session(
        &self,
        naomi_id: NaomiId,
        session: SessionId,
    ) -> Result<(), InferenceError> {
        self.sessions
            .lock()
            .expect("stub amygdala mutex")
            .remove(&(naomi_id, session));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::ToolRegistry;
    use crate::executor::UserMessageTool;
    use crate::lifecycle::LifecycleHandle;
    use crate::lifecycle_tools::WaitTool;
    use crate::parser::parse;
    use naomi_inference::{ChatMessage, ChatRole, SamplingConfig};
    use std::sync::Arc;

    fn registry() -> ToolRegistry {
        let mut r = ToolRegistry::new();
        r.register(Arc::new(UserMessageTool::new()));
        r.register(Arc::new(WaitTool));
        let _ = LifecycleHandle::new();
        r
    }

    #[tokio::test]
    async fn planner_chat_turn_round_trips_through_parser() {
        let planner = StubPlanner::new();
        let req = ChatCompletionRequest {
            naomi_id: NaomiId::new(),
            adapter_id: None,
            system: String::new(),
            messages: vec![ChatMessage {
                role: ChatRole::User,
                content: "## conversation\nuser: hello there\n".into(),
            }],
            response_schema: None,
            sampling: SamplingConfig::default(),
        };
        let resp = planner.propose(req).await.unwrap();
        let parsed = parse(&resp.text, &registry()).expect("parse");
        assert_eq!(parsed.plan.steps.len(), 1);
        assert_eq!(parsed.plan.steps[0].action.tool_name, "user_message");
        let text = parsed.plan.steps[0]
            .action
            .args
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap();
        assert!(text.contains("hello there"), "got: {text}");
    }

    #[tokio::test]
    async fn planner_nap_summary_returns_prose() {
        let planner = StubPlanner::new();
        let req = ChatCompletionRequest {
            naomi_id: NaomiId::new(),
            adapter_id: None,
            system: "You are Naomi, taking a nap. Summarize your working memory.".into(),
            messages: vec![ChatMessage {
                role: ChatRole::User,
                content: "## conversation\nuser: hi\n".into(),
            }],
            response_schema: None,
            sampling: SamplingConfig::default(),
        };
        let resp = planner.propose(req).await.unwrap();
        assert!(!resp.text.trim().is_empty());
        // Should be prose, not the plan tag soup.
        assert!(!resp.text.contains("<plan"));
        assert!(!resp.text.contains("</plan>"));
    }

    #[tokio::test]
    async fn planner_idle_emits_wait() {
        let planner = StubPlanner::new();
        let req = ChatCompletionRequest {
            naomi_id: NaomiId::new(),
            adapter_id: None,
            system: String::new(),
            messages: vec![ChatMessage {
                role: ChatRole::User,
                content: "## current observation\nchannel: clock\n".into(),
            }],
            response_schema: None,
            sampling: SamplingConfig::default(),
        };
        let resp = planner.propose(req).await.unwrap();
        let parsed = parse(&resp.text, &registry()).expect("parse");
        assert_eq!(parsed.plan.steps[0].action.tool_name, "wait");
    }

    #[tokio::test]
    async fn embedder_returns_zero_vectors_at_dim() {
        let e = StubEmbedder::new(8);
        let resp = e
            .embed(EmbedRequest {
                naomi_id: NaomiId::new(),
                texts: vec!["a".into(), "b".into()],
            })
            .await
            .unwrap();
        assert_eq!(resp.dim, 8);
        assert_eq!(resp.vectors.len(), 2);
        assert_eq!(resp.vectors[0], vec![0.0; 8]);
    }

    #[tokio::test]
    async fn amygdala_session_lifecycle() {
        let a = StubAmygdala::new();
        let nid = NaomiId::new();
        let sid = a.open_session(nid).await.unwrap();
        a.consume(
            nid,
            sid,
            vec![RenderedEvent {
                kind: "obs".into(),
                text: "hi".into(),
            }],
        )
        .await
        .unwrap();
        let r = a.readout(nid, sid, ReadoutKind::Input).await.unwrap();
        assert_eq!(r.signal.interrupt_strength, 0.0);
        assert_eq!(r.state_hash, "stub");
        a.close_session(nid, sid).await.unwrap();
    }
}
