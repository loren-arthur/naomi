//! Research sensors: `web_search` and `web_fetch`.
//!
//! `web_search` is a pure-read DuckDuckGo HTML scrape — no API key, no
//! corpus mutation. It returns a list of `{title, url, snippet}`.
//!
//! `web_fetch` pulls a URL into `corpus/inbox/`, converting HTML to
//! markdown and recording an `InboxEntry` so the planner can later read
//! it via `read_doc_chunk`. Non-HTML payloads (PDF, plain text) are
//! written through unchanged.
//!
//! Both tools are `External` — they touch the world. Filename derivation
//! is split into a free function so it can be unit-tested without going
//! near the network.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use cap_std::ambient_authority;
use cap_std::fs::Dir as CapDir;
use chrono::Utc;
use serde_json::{Value, json};
use sha1::{Digest, Sha1};
use tokio::sync::Mutex;

use naomi_corpus::{Corpus, InboxEntry, ReadStatus};

use crate::executor::{Tool, ToolError, ToolKind};

const USER_AGENT: &str = "naomi/0.1";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_REDIRECTS: usize = 5;
const DEFAULT_SEARCH_LIMIT: usize = 8;
const MAX_SEARCH_LIMIT: usize = 25;
const DDG_ENDPOINT: &str = "https://html.duckduckgo.com/html/";

// ------------------------- web_search ------------------------------------

pub struct WebSearchTool {
    http: reqwest::Client,
}

impl WebSearchTool {
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .timeout(REQUEST_TIMEOUT)
            .redirect(reqwest::redirect::Policy::limited(MAX_REDIRECTS))
            .build()
            .expect("reqwest client builds with default config");
        Self { http }
    }
}

impl Default for WebSearchTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for WebSearchTool {
    fn name(&self) -> &str {
        "web_search"
    }
    fn description(&self) -> &str {
        "Search the web (DuckDuckGo HTML endpoint) and return a list of \
         {title, url, snippet} results. Args: query (string, required), \
         limit (int, default 8, capped at 25). Pure read — does not write \
         anything to the corpus."
    }
    fn kind(&self) -> ToolKind {
        // Network search can take seconds; running it sync would block
        // the cycle. Async dispatch returns a JobId immediately and the
        // result lands as a tool_result observation on a later cycle —
        // that observation wakes the planner so it can react.
        ToolKind::Async
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string" },
                "limit": { "type": "integer", "minimum": 1 }
            },
            "required": ["query"],
            "additionalProperties": false
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let query = args
            .get("query")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "web_search".into(),
                message: "missing string field 'query'".into(),
            })?
            .trim()
            .to_string();
        if query.is_empty() {
            return Err(ToolError::InvalidArgs {
                tool: "web_search".into(),
                message: "query must be non-empty".into(),
            });
        }
        let limit = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_SEARCH_LIMIT)
            .min(MAX_SEARCH_LIMIT)
            .max(1);

        let resp = self
            .http
            .get(DDG_ENDPOINT)
            .query(&[("q", query.as_str())])
            .send()
            .await
            .map_err(|e| ToolError::Failed(format!("ddg request failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(ToolError::Failed(format!(
                "ddg returned status {}",
                resp.status()
            )));
        }
        let html = resp
            .text()
            .await
            .map_err(|e| ToolError::Failed(format!("ddg body decode failed: {e}")))?;
        let results = parse_ddg_results(&html, limit);
        Ok(json!({
            "query": query,
            "results": results,
        }))
    }
}

/// Scrape DuckDuckGo HTML results. The page uses `<a class="result__a"
/// href="...">title</a>` for the title link and `<a class="result__snippet">…`
/// for the snippet, repeated per result. We walk the string anchor-by-anchor
/// instead of pulling a full HTML parser — the structure is shallow and the
/// regex/parser deps aren't worth it.
fn parse_ddg_results(html: &str, limit: usize) -> Vec<Value> {
    let mut out = Vec::with_capacity(limit);
    let mut cursor = 0;
    while out.len() < limit {
        let Some(rel_a) = html[cursor..].find("class=\"result__a\"") else {
            break;
        };
        let class_pos = cursor + rel_a;
        let Some(tag_start) = html[..class_pos].rfind("<a") else {
            cursor = class_pos + 1;
            continue;
        };
        let Some(rel_close) = html[tag_start..].find('>') else {
            break;
        };
        let tag_end = tag_start + rel_close;
        let tag = &html[tag_start..tag_end];
        let href = extract_attr(tag, "href").unwrap_or_default();
        let url = clean_ddg_href(&href);
        let body_start = tag_end + 1;
        let Some(rel_a_close) = html[body_start..].find("</a>") else {
            break;
        };
        let title = strip_tags(&html[body_start..body_start + rel_a_close]);
        let after_title = body_start + rel_a_close + "</a>".len();

        let snippet = if let Some(rel_s) = html[after_title..].find("class=\"result__snippet\"") {
            let class2 = after_title + rel_s;
            if let Some(s_tag_start) = html[..class2].rfind("<a") {
                if let Some(rel_s_close) = html[s_tag_start..].find('>') {
                    let s_body = s_tag_start + rel_s_close + 1;
                    if let Some(rel_end) = html[s_body..].find("</a>") {
                        strip_tags(&html[s_body..s_body + rel_end])
                    } else {
                        String::new()
                    }
                } else {
                    String::new()
                }
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        if !url.is_empty() && !title.is_empty() {
            out.push(json!({
                "title": title,
                "url": url,
                "snippet": snippet,
            }));
        }
        cursor = after_title;
    }
    out
}

fn extract_attr(tag: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=\"");
    let i = tag.find(&needle)?;
    let start = i + needle.len();
    let rel_end = tag[start..].find('"')?;
    Some(tag[start..start + rel_end].to_string())
}

/// DuckDuckGo wraps result hrefs in a `/l/?uddg=<encoded>` redirector. Strip
/// the wrapper if present; otherwise return as-is.
fn clean_ddg_href(href: &str) -> String {
    let h = href.trim();
    let stripped = if let Some(rest) = h.strip_prefix("//") {
        format!("https://{rest}")
    } else {
        h.to_string()
    };
    if let Some(idx) = stripped.find("uddg=") {
        let rest = &stripped[idx + "uddg=".len()..];
        let end = rest.find('&').unwrap_or(rest.len());
        return percent_decode(&rest[..end]);
    }
    stripped
}

/// Minimal percent-decoder good enough for URL strings inside attributes.
/// Falls back to the raw byte on malformed sequences.
fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex_nib(bytes[i + 1]), hex_nib(bytes[i + 2])) {
                out.push(h * 16 + l);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nib(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    decode_entities(out.trim())
}

fn decode_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
}

// ------------------------- web_fetch -------------------------------------

pub struct WebFetchTool {
    http: reqwest::Client,
    corpus: Arc<Mutex<Corpus>>,
    /// Capability handle rooted at the inbox directory. All writes go
    /// through this — kernel refuses any path that escapes inbox.
    inbox_root: Arc<CapDir>,
    inbox_dir_display: PathBuf,
}

impl WebFetchTool {
    /// Open a cap-std capability rooted at `inbox_dir` and pair it with
    /// the corpus handle. The directory must exist (Corpus::open already
    /// ensures this).
    pub fn open(corpus: Arc<Mutex<Corpus>>, inbox_dir: PathBuf) -> std::io::Result<Self> {
        let http = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .timeout(REQUEST_TIMEOUT)
            .redirect(reqwest::redirect::Policy::limited(MAX_REDIRECTS))
            .build()
            .expect("reqwest client builds with default config");
        let inbox_root = CapDir::open_ambient_dir(&inbox_dir, ambient_authority())?;
        Ok(Self {
            http,
            corpus,
            inbox_root: Arc::new(inbox_root),
            inbox_dir_display: inbox_dir,
        })
    }
}

#[async_trait]
impl Tool for WebFetchTool {
    fn name(&self) -> &str {
        "web_fetch"
    }
    fn description(&self) -> &str {
        "Fetch a URL and save it to corpus/inbox/. HTML responses are \
         converted to markdown; other content types (PDF, text) are saved \
         as-is. Args: url (string, required), filename (string, optional — \
         defaults to a derived name; must be a single filename, no path \
         separators or '..'). Records an InboxEntry so the planner can \
         later read the file with read_doc_chunk."
    }
    fn kind(&self) -> ToolKind {
        // Same reasoning as web_search — network fetch can be slow.
        // Async result wakes the planner via tool_result observation.
        ToolKind::Async
    }
    fn args_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "url": { "type": "string" },
                "filename": { "type": "string" }
            },
            "required": ["url"],
            "additionalProperties": false
        })
    }
    async fn execute(&self, args: Value) -> Result<Value, ToolError> {
        let url = args
            .get("url")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::InvalidArgs {
                tool: "web_fetch".into(),
                message: "missing string field 'url'".into(),
            })?
            .trim()
            .to_string();
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return Err(ToolError::InvalidArgs {
                tool: "web_fetch".into(),
                message: "url must be http(s)://".into(),
            });
        }
        let user_filename = args.get("filename").and_then(|v| v.as_str());

        let resp = self
            .http
            .get(&url)
            .send()
            .await
            .map_err(|e| ToolError::Failed(format!("fetch failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(ToolError::Failed(format!(
                "fetch returned status {}",
                resp.status()
            )));
        }
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let lc_ct = content_type.to_ascii_lowercase();
        let is_html =
            lc_ct.contains("text/html") || lc_ct.contains("application/xhtml");

        let body_bytes = resp
            .bytes()
            .await
            .map_err(|e| ToolError::Failed(format!("body read failed: {e}")))?;

        let (write_bytes, derived_ext): (Vec<u8>, &'static str) = if is_html {
            let html = String::from_utf8_lossy(&body_bytes);
            let md = html2md::parse_html(&html);
            (md.into_bytes(), "md")
        } else {
            (body_bytes.to_vec(), ext_from_content_type(&content_type))
        };

        let filename = match user_filename {
            Some(name) => validate_filename(name).map_err(|e| ToolError::InvalidArgs {
                tool: "web_fetch".into(),
                message: e,
            })?,
            None => derive_filename(&url, derived_ext),
        };

        // Atomic write through cap-std. The Dir handle refuses any path
        // that tries to escape inbox — the validate_filename check above
        // is the friendly first-line error; cap-std is the kernel-level
        // backstop. Note: `validate_filename` already rejects path
        // separators, so this is always a single-component name.
        let tmp_name = format!("{filename}.tmp");
        self.inbox_root
            .write(&tmp_name, &write_bytes)
            .map_err(|e| ToolError::Failed(format!("write {tmp_name}: {e}")))?;
        self.inbox_root
            .rename(&tmp_name, &self.inbox_root, &filename)
            .map_err(|e| ToolError::Failed(format!("rename {tmp_name} -> {filename}: {e}")))?;

        let entry = InboxEntry {
            path: filename.clone(),
            source: Some(url.clone()),
            fetched: Some(Utc::now()),
            position: 0,
            status: ReadStatus::Active,
            last_read: None,
            notes_taken: 0,
            derived_memories: Vec::new(),
        };
        {
            let mut corpus = self.corpus.lock().await;
            corpus
                .upsert_inbox(&entry)
                .map_err(|e| ToolError::Failed(format!("upsert_inbox failed: {e}")))?;
        }

        Ok(json!({
            "url": url,
            "filename": filename,
            "bytes": write_bytes.len(),
            "content_type": content_type,
        }))
    }
}

/// Reject `..`, path separators, empty/dotfile names. The result is
/// suitable for joining into the inbox directory and is guaranteed to
/// resolve to a single child entry.
fn validate_filename(name: &str) -> Result<String, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("filename must be non-empty".into());
    }
    if trimmed.contains("..") {
        return Err("filename must not contain '..'".into());
    }
    if trimmed.contains('/') || trimmed.contains('\\') {
        return Err("filename must not contain path separators".into());
    }
    if trimmed.starts_with('.') {
        return Err("filename must not start with '.'".into());
    }
    Ok(trimmed.to_string())
}

/// Derive a safe inbox filename from the URL: last non-empty path segment,
/// extension swapped/added to match the rendered content (`md` for HTML,
/// `bin` if unknown). Falls back to `web-<sha1>.<ext>` when the URL has no
/// usable segment.
fn derive_filename(url: &str, ext: &str) -> String {
    let after_scheme = url.splitn(2, "://").nth(1).unwrap_or(url);
    // Drop the host: take everything from the first `/` onward. If there's
    // no `/`, the URL has no path at all.
    let path_with_query = after_scheme.splitn(2, '/').nth(1).unwrap_or("");
    let path_only = path_with_query
        .splitn(2, |c| c == '?' || c == '#')
        .next()
        .unwrap_or("");
    let last_seg = path_only
        .rsplit('/')
        .find(|s| !s.is_empty())
        .unwrap_or("");

    let candidate = sanitize_segment(last_seg);
    let base = if candidate.is_empty() {
        let mut h = Sha1::new();
        h.update(url.as_bytes());
        let digest = h.finalize();
        let hex: String = digest.iter().take(8).map(|b| format!("{b:02x}")).collect();
        format!("web-{hex}")
    } else {
        candidate
    };

    if ext == "md" {
        let stem = strip_ext(&base);
        format!("{stem}.md")
    } else if has_ext(&base) {
        base
    } else {
        format!("{base}.{ext}")
    }
}

fn sanitize_segment(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches(|c: char| c == '-' || c == '.')
        .to_string()
}

fn strip_ext(s: &str) -> String {
    if let Some(idx) = s.rfind('.') {
        if idx > 0 && idx >= s.len().saturating_sub(8) {
            return s[..idx].to_string();
        }
    }
    s.to_string()
}

fn has_ext(s: &str) -> bool {
    if let Some(idx) = s.rfind('.') {
        idx > 0 && idx >= s.len().saturating_sub(8) && idx < s.len() - 1
    } else {
        false
    }
}

fn ext_from_content_type(ct: &str) -> &'static str {
    let lc = ct.to_ascii_lowercase();
    if lc.contains("application/pdf") {
        "pdf"
    } else if lc.contains("text/plain") {
        "txt"
    } else if lc.contains("application/json") {
        "json"
    } else if lc.contains("text/markdown") {
        "md"
    } else {
        "bin"
    }
}

/// Resolve `child` lexically and verify it sits beneath `parent`. The file
/// need not yet exist, so we don't go through canonicalize.
fn ensure_within(parent: &Path, child: &Path) -> Result<(), String> {
    let parent_components: Vec<_> = parent.components().collect();
    let child_components: Vec<_> = child.components().collect();
    if child_components.len() <= parent_components.len() {
        return Err("filename does not resolve inside inbox_dir".into());
    }
    for (i, c) in parent_components.iter().enumerate() {
        if child_components[i] != *c {
            return Err("filename does not resolve inside inbox_dir".into());
        }
    }
    for c in &child_components[parent_components.len()..] {
        match c {
            std::path::Component::Normal(_) => {}
            _ => return Err("filename must be a normal path component".into()),
        }
    }
    Ok(())
}

// ------------------------- tests -----------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_filename_uses_last_segment_for_html() {
        let name = derive_filename("https://example.com/posts/hello-world", "md");
        assert_eq!(name, "hello-world.md");
    }

    #[test]
    fn derive_filename_rewrites_html_extension_to_md() {
        let name = derive_filename("https://example.com/page.html", "md");
        assert_eq!(name, "page.md");
    }

    #[test]
    fn derive_filename_preserves_pdf_extension() {
        let name = derive_filename("https://arxiv.org/pdf/2403.12345.pdf", "pdf");
        assert_eq!(name, "2403.12345.pdf");
    }

    #[test]
    fn derive_filename_falls_back_to_sha1_when_no_segment() {
        let name = derive_filename("https://example.com/", "md");
        assert!(name.starts_with("web-"));
        assert!(name.ends_with(".md"));
    }

    #[test]
    fn derive_filename_strips_query_and_fragment() {
        let name = derive_filename("https://example.com/foo?bar=baz#anchor", "md");
        assert_eq!(name, "foo.md");
    }

    #[test]
    fn derive_filename_sanitizes_unsafe_chars() {
        let name = derive_filename("https://example.com/weird name with spaces", "md");
        assert_eq!(name, "weird-name-with-spaces.md");
    }

    #[test]
    fn validate_filename_rejects_dotdot() {
        assert!(validate_filename("../foo").is_err());
        assert!(validate_filename("foo/../bar").is_err());
    }

    #[test]
    fn validate_filename_rejects_absolute_path() {
        assert!(validate_filename("/abs/path").is_err());
    }

    #[test]
    fn validate_filename_rejects_path_separators() {
        assert!(validate_filename("foo/bar.md").is_err());
        assert!(validate_filename("foo\\bar.md").is_err());
    }

    #[test]
    fn validate_filename_rejects_empty_and_dotfiles() {
        assert!(validate_filename("").is_err());
        assert!(validate_filename("   ").is_err());
        assert!(validate_filename(".hidden").is_err());
    }

    #[test]
    fn validate_filename_accepts_plain_name() {
        assert_eq!(validate_filename("notes.md").unwrap(), "notes.md");
        assert_eq!(validate_filename("paper-2024.pdf").unwrap(), "paper-2024.pdf");
    }

    #[test]
    fn ensure_within_rejects_escape() {
        let parent = Path::new("/inbox");
        let child = Path::new("/etc/passwd");
        assert!(ensure_within(parent, child).is_err());
    }

    #[test]
    fn ensure_within_accepts_child() {
        let parent = Path::new("/inbox");
        let child = Path::new("/inbox/file.md");
        assert!(ensure_within(parent, child).is_ok());
    }

    #[test]
    fn ext_from_content_type_recognizes_pdf() {
        assert_eq!(ext_from_content_type("application/pdf"), "pdf");
        assert_eq!(
            ext_from_content_type("application/pdf; charset=utf-8"),
            "pdf"
        );
    }

    #[test]
    fn parse_ddg_results_extracts_links() {
        let html = r#"
            <div class="result">
                <a class="result__a" href="https://example.com/a">Title A</a>
                <a class="result__snippet" href="https://example.com/a">Snippet A text</a>
            </div>
            <div class="result">
                <a class="result__a" href="https://example.com/b">Title B</a>
                <a class="result__snippet" href="https://example.com/b">Snippet B text</a>
            </div>
        "#;
        let results = parse_ddg_results(html, 10);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0]["title"], "Title A");
        assert_eq!(results[0]["url"], "https://example.com/a");
        assert_eq!(results[0]["snippet"], "Snippet A text");
        assert_eq!(results[1]["title"], "Title B");
    }

    #[test]
    fn parse_ddg_results_unwraps_uddg_redirector() {
        let html = r#"
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Ffoo&amp;rut=abc">Title</a>
            <a class="result__snippet" href="x">Snip</a>
        "#;
        let results = parse_ddg_results(html, 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["url"], "https://example.com/foo");
    }

    #[test]
    fn parse_ddg_results_respects_limit() {
        let mut html = String::new();
        for i in 0..5 {
            html.push_str(&format!(
                "<a class=\"result__a\" href=\"https://example.com/{i}\">T{i}</a>\
                 <a class=\"result__snippet\" href=\"x\">S{i}</a>"
            ));
        }
        let results = parse_ddg_results(&html, 3);
        assert_eq!(results.len(), 3);
    }

    #[tokio::test]
    async fn web_search_rejects_empty_query() {
        let tool = WebSearchTool::new();
        let err = tool.execute(json!({ "query": "   " })).await.unwrap_err();
        assert!(matches!(err, ToolError::InvalidArgs { .. }));
    }
}
