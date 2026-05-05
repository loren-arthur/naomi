//! Prompt store.
//!
//! Every prompt that goes into a planner request lives in its own small
//! file so a future `edit_prompt` tool can target one prompt at a time
//! (e.g. just the neuromod guidance, or just one tool's description)
//! without exposing the full system prompt.
//!
//! Defaults are `include_str!`'d at compile time so a fresh install
//! works with no files on disk. At runtime, files in
//! `data_dir/prompts/<key>.txt` override the corresponding defaults
//! one-for-one. Unknown keys (i.e. files Naomi has invented) are kept
//! and accessible via `get`.

use std::collections::HashMap;
use std::path::Path;

const DEFAULT_PERSONALITY: &str = include_str!("../prompts/personality.txt");
const DEFAULT_SYSTEM_CORE: &str = include_str!("../prompts/system_core.txt");
const DEFAULT_NEUROMOD_GUIDANCE: &str = include_str!("../prompts/neuromod_guidance.txt");
const DEFAULT_TOOL_USER_MESSAGE: &str = include_str!("../prompts/tool_user_message.txt");
const DEFAULT_TOOL_WAIT: &str = include_str!("../prompts/tool_wait.txt");
const DEFAULT_TOOL_TAKE_NAP: &str = include_str!("../prompts/tool_take_nap.txt");
const DEFAULT_TOOL_START_SLEEP: &str = include_str!("../prompts/tool_start_sleep.txt");
const DEFAULT_NAP_SUMMARY: &str = include_str!("../prompts/nap_summary.txt");

/// Returns the compiled-in defaults as a key→content map. Keys mirror
/// the filenames under `agent/prompts/` minus the `.txt` extension.
pub fn defaults() -> HashMap<String, String> {
    let mut m = HashMap::new();
    m.insert("personality".into(), DEFAULT_PERSONALITY.into());
    m.insert("system_core".into(), DEFAULT_SYSTEM_CORE.into());
    m.insert("neuromod_guidance".into(), DEFAULT_NEUROMOD_GUIDANCE.into());
    m.insert("tool_user_message".into(), DEFAULT_TOOL_USER_MESSAGE.into());
    m.insert("tool_wait".into(), DEFAULT_TOOL_WAIT.into());
    m.insert("tool_take_nap".into(), DEFAULT_TOOL_TAKE_NAP.into());
    m.insert("tool_start_sleep".into(), DEFAULT_TOOL_START_SLEEP.into());
    m.insert("nap_summary".into(), DEFAULT_NAP_SUMMARY.into());
    m
}

#[derive(Clone, Debug)]
pub struct Prompts {
    entries: HashMap<String, String>,
}

impl Prompts {
    /// Compiled-in defaults only — no filesystem read. Useful in tests
    /// and as the starting point before applying overrides.
    pub fn new() -> Self {
        Self { entries: defaults() }
    }

    /// Load defaults, then overlay any `<key>.txt` files found in
    /// `dir`. Missing dir is not an error — defaults stand alone.
    pub fn load_or_default(dir: &Path) -> Self {
        let mut s = Self::new();
        if !dir.is_dir() {
            return s;
        }
        let read = match std::fs::read_dir(dir) {
            Ok(r) => r,
            Err(_) => return s,
        };
        for entry in read.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("txt") {
                continue;
            }
            let stem = match path.file_stem().and_then(|s| s.to_str()) {
                Some(s) => s.to_string(),
                None => continue,
            };
            if let Ok(text) = std::fs::read_to_string(&path) {
                s.entries.insert(stem, text);
            }
        }
        s
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries.get(key).map(|s| s.as_str())
    }

    /// Return the prompt under `key`, or `fallback` if no such key.
    /// Used by callers that want a non-empty result and have a sensible
    /// inline default for the rare "missing prompt" case.
    pub fn get_or<'a>(&'a self, key: &str, fallback: &'a str) -> &'a str {
        self.get(key).unwrap_or(fallback)
    }

    /// Replace or insert one entry. Self-edit goes through this.
    pub fn set(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.entries.insert(key.into(), value.into());
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(|s| s.as_str())
    }
}

impl Default for Prompts {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_include_required_keys() {
        let p = Prompts::new();
        assert!(p.get("personality").is_some());
        assert!(p.get("system_core").is_some());
        assert!(p.get("neuromod_guidance").is_some());
        assert!(p.get("tool_user_message").is_some());
        assert!(p.get("tool_wait").is_some());
        assert!(p.get("tool_take_nap").is_some());
        assert!(p.get("tool_start_sleep").is_some());
        assert!(p.get("nap_summary").is_some());
    }

    #[test]
    fn override_replaces_default() {
        let mut p = Prompts::new();
        p.set("tool_wait", "wait — replaced");
        assert_eq!(p.get("tool_wait"), Some("wait — replaced"));
    }
}
