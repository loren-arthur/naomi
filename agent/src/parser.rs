//! Parser for the planner's output format.
//!
//! See the format we agreed on: free-form thinking prefix, then a
//! `<plan goal="...">` block containing `<step reason="...">` blocks,
//! each containing exactly one tool tag whose name is the tool and whose
//! content + attributes become the action args.
//!
//! Hand-rolled because the format is small and constrained — quick-xml
//! would be overkill. Tag attributes use `key="value"` (double quotes
//! only); tag content is everything between the open and matching close
//! tag verbatim, with no entity decoding.

use std::collections::HashMap;

use serde_json::{Map, Value};
use thiserror::Error;

use crate::executor::{ToolRegistry, parse_tool_call};
use naomi_trace::{Action, Plan, PlanId, Step};

#[derive(Debug, Error)]
pub enum ParseError {
    #[error("missing <plan> block")]
    MissingPlan,
    #[error("missing required attribute '{attr}' on <{tag}>")]
    MissingAttr { tag: &'static str, attr: &'static str },
    #[error("malformed tag near offset {offset}")]
    MalformedTag { offset: usize },
    #[error("unclosed <{tag}>")]
    Unclosed { tag: String },
    #[error("step contained no tool tag")]
    EmptyStep,
    #[error("step contained more than one tool tag")]
    MultipleToolsInStep,
    #[error("unknown tool: {0}")]
    UnknownTool(String),
    #[error("tool rejected args: {0}")]
    ToolArgs(String),
}

#[derive(Debug)]
pub struct ParsedPlan {
    pub thinking: String,
    pub plan: Plan,
}

pub fn parse(raw: &str, tools: &ToolRegistry) -> Result<ParsedPlan, ParseError> {
    let plan_open = raw.find("<plan").ok_or(ParseError::MissingPlan)?;
    let thinking = raw[..plan_open].trim_end().to_string();

    let body_after_open = &raw[plan_open..];
    let (plan_attrs, plan_body) = read_block(body_after_open, "plan", plan_open)?;
    let goal = plan_attrs
        .get("goal")
        .cloned()
        .ok_or(ParseError::MissingAttr {
            tag: "plan",
            attr: "goal",
        })?;

    let steps = parse_steps(&plan_body, tools)?;

    Ok(ParsedPlan {
        thinking,
        plan: Plan {
            plan_id: PlanId::new(),
            goal,
            steps,
            parent: None,
        },
    })
}

fn parse_steps(body: &str, tools: &ToolRegistry) -> Result<Vec<Step>, ParseError> {
    let mut steps = Vec::new();
    let mut cursor = 0;
    while let Some(rel) = body[cursor..].find("<step") {
        let abs = cursor + rel;
        let after = &body[abs..];
        let (step_attrs, step_body) = read_block(after, "step", abs)?;
        let reason = step_attrs
            .get("reason")
            .cloned()
            .ok_or(ParseError::MissingAttr {
                tag: "step",
                attr: "reason",
            })?;

        let action = parse_step_action(&step_body, tools)?;
        steps.push(Step { action, reason });

        let close_pos = after
            .find("</step>")
            .map(|p| abs + p + "</step>".len())
            .unwrap_or(body.len());
        cursor = close_pos;
    }
    Ok(steps)
}

fn parse_step_action(step_body: &str, tools: &ToolRegistry) -> Result<Action, ParseError> {
    let trimmed = step_body.trim();
    if trimmed.is_empty() {
        return Err(ParseError::EmptyStep);
    }
    let first = trimmed
        .find('<')
        .ok_or(ParseError::EmptyStep)?;
    let after = &trimmed[first..];
    let tag_name = read_tag_name(after).ok_or(ParseError::MalformedTag { offset: first })?;
    let (attrs, content) = read_block(after, &tag_name, first)?;

    // Reject a second tool tag at top level — exactly one action per step.
    let close = format!("</{}>", tag_name);
    if let Some(close_pos) = after.find(&close) {
        let rest = &after[close_pos + close.len()..];
        if rest.contains('<') && rest.find('<').map(|p| !rest[p..].trim().is_empty()) == Some(true)
        {
            return Err(ParseError::MultipleToolsInStep);
        }
    }

    let tool = tools
        .get(&tag_name)
        .ok_or(ParseError::UnknownTool(tag_name.clone()))?;
    let args = parse_tool_call(tool.as_ref(), attrs, content)
        .map_err(|e| ParseError::ToolArgs(e.to_string()))?;

    Ok(Action {
        tool_name: tag_name,
        args,
    })
}

/// Read a `<name attrs...>...</name>` block starting at `s[0]`. Also
/// accepts the self-closing form `<name attrs.../>` with empty body.
/// `outer_offset` is only used for error messages.
fn read_block(
    s: &str,
    expected: &str,
    outer_offset: usize,
) -> Result<(HashMap<String, String>, String), ParseError> {
    if !s.starts_with('<') {
        return Err(ParseError::MalformedTag {
            offset: outer_offset,
        });
    }
    let open_end = s
        .find('>')
        .ok_or(ParseError::MalformedTag {
            offset: outer_offset,
        })?;
    let open_inner_full = &s[1..open_end];
    // Self-closing form: `<name ... />`. The trailing `/` is part of the
    // open-tag bytes, before `>`. Strip it before attribute parsing.
    let (self_closing, open_inner) = match open_inner_full.strip_suffix('/') {
        Some(rest) => (true, rest.trim_end()),
        None => (false, open_inner_full),
    };
    let mut parts = open_inner.splitn(2, char::is_whitespace);
    let name = parts.next().unwrap_or("");
    if name != expected {
        return Err(ParseError::MalformedTag {
            offset: outer_offset,
        });
    }
    let attrs = parts.next().map(parse_attrs).unwrap_or_default();

    if self_closing {
        return Ok((attrs, String::new()));
    }

    let close_tag = format!("</{}>", expected);
    let close_pos = s[open_end + 1..]
        .find(&close_tag)
        .ok_or_else(|| ParseError::Unclosed {
            tag: expected.to_string(),
        })?;
    let body = &s[open_end + 1..open_end + 1 + close_pos];
    Ok((attrs, body.to_string()))
}

fn read_tag_name(s: &str) -> Option<String> {
    let inner = s.strip_prefix('<')?;
    // Stop at whitespace, `>`, or `/` (the last for self-closing tags
    // like `<wait/>`).
    let end = inner
        .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
        .unwrap_or(inner.len());
    let name = &inner[..end];
    if name.is_empty() {
        None
    } else {
        Some(name.to_string())
    }
}

fn parse_attrs(s: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let key_start = i;
        while i < bytes.len() && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key = std::str::from_utf8(&bytes[key_start..i]).unwrap_or("").to_string();
        while i < bytes.len() && bytes[i] != b'=' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        i += 1; // consume '='
        if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let val_start = i;
            while i < bytes.len() && bytes[i] != b'"' {
                i += 1;
            }
            let val = std::str::from_utf8(&bytes[val_start..i]).unwrap_or("").to_string();
            if i < bytes.len() {
                i += 1; // consume closing quote
            }
            if !key.is_empty() {
                out.insert(key, val);
            }
        }
    }
    out
}

/// Helper used by `Tool::parse_call`'s default impl.
pub fn default_parse_call(attrs: HashMap<String, String>, body: String) -> Value {
    let mut map = Map::new();
    for (k, v) in attrs {
        map.insert(k, Value::String(v));
    }
    map.insert("body".to_string(), Value::String(body));
    Value::Object(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::{ToolRegistry, UserMessageTool};
    use std::sync::Arc;

    fn registry_with_user_message() -> ToolRegistry {
        let mut r = ToolRegistry::new();
        r.register(Arc::new(UserMessageTool::new()));
        r
    }

    #[test]
    fn parses_thinking_then_plan_then_step() {
        let raw = "I should answer the greeting.\n\n\
            <plan goal=\"answer the user's greeting\">\n\
            <step reason=\"respond directly\">\n\
            <user_message>hi back</user_message>\n\
            </step>\n\
            </plan>";
        let tools = registry_with_user_message();
        let parsed = parse(raw, &tools).expect("parse");
        assert_eq!(parsed.thinking, "I should answer the greeting.");
        assert_eq!(parsed.plan.goal, "answer the user's greeting");
        assert_eq!(parsed.plan.steps.len(), 1);
        assert_eq!(parsed.plan.steps[0].reason, "respond directly");
        assert_eq!(parsed.plan.steps[0].action.tool_name, "user_message");
        assert_eq!(
            parsed.plan.steps[0].action.args.get("text").unwrap(),
            "hi back"
        );
    }

    #[test]
    fn rejects_missing_goal() {
        let raw = "<plan><step reason=\"x\"><user_message>y</user_message></step></plan>";
        let tools = registry_with_user_message();
        let err = parse(raw, &tools).unwrap_err();
        assert!(matches!(err, ParseError::MissingAttr { attr: "goal", .. }));
    }

    #[test]
    fn rejects_unknown_tool() {
        let raw = "<plan goal=\"g\"><step reason=\"r\"><bash>ls</bash></step></plan>";
        let tools = registry_with_user_message();
        let err = parse(raw, &tools).unwrap_err();
        assert!(matches!(err, ParseError::UnknownTool(_)));
    }

    #[test]
    fn accepts_self_closing_tool_tag() {
        // Real LLMs naturally emit `<wait/>` for empty-body tools — XML
        // self-closing form. Parser must accept both `<wait></wait>` and
        // `<wait/>` (and `<wait />` with a space before the slash).
        use crate::lifecycle_tools::WaitTool;
        let mut r = ToolRegistry::new();
        r.register(Arc::new(WaitTool));

        let raw_tight = "<plan goal=\"g\"><step reason=\"idle\"><wait/></step></plan>";
        let parsed = parse(raw_tight, &r).expect("self-closing tight parses");
        assert_eq!(parsed.plan.steps[0].action.tool_name, "wait");

        let raw_spaced = "<plan goal=\"g\"><step reason=\"idle\"><wait /></step></plan>";
        let parsed = parse(raw_spaced, &r).expect("self-closing spaced parses");
        assert_eq!(parsed.plan.steps[0].action.tool_name, "wait");
    }
}
