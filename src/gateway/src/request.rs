//! OpenAI chat request -> worker Request, checked the way vLLM's /v1/chat/completions
//! checks it (v0.30, the reference server for these models): the same 400s for
//! out-of-range values, fields vLLM does not know ignored but logged, and every vLLM
//! feature this gateway does not implement refused with a 400 instead of accepted and
//! silently ignored. Template, context-length and grammar checks are the worker's
//! (Check RPC).

use std::sync::OnceLock;

use serde::Deserialize;
use serde_json::{json, Map, Value};
use tracing::{info, warn};

use crate::pb;

pub struct BadRequest {
    pub msg: String,
    pub param: Option<&'static str>,
}

fn bad<T>(msg: impl Into<String>, param: &'static str) -> Result<T, BadRequest> {
    Err(BadRequest { msg: msg.into(), param: Some(param) })
}

#[derive(Deserialize)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<InMessage>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    // numbers may come as strings, as pydantic (vLLM) accepts them
    #[serde(default, deserialize_with = "lax_i64")]
    pub max_tokens: Option<i64>,
    #[serde(default, deserialize_with = "lax_i64")]
    pub max_completion_tokens: Option<i64>,
    #[serde(default, deserialize_with = "lax_f64")]
    pub temperature: Option<f64>,
    #[serde(default, deserialize_with = "lax_f64")]
    pub top_p: Option<f64>,
    #[serde(default, deserialize_with = "lax_i64")]
    pub top_k: Option<i64>,
    #[serde(default, deserialize_with = "lax_f64")]
    pub min_p: Option<f64>,
    #[serde(default, deserialize_with = "lax_f64")]
    pub presence_penalty: Option<f64>,
    #[serde(default, deserialize_with = "lax_f64")]
    pub frequency_penalty: Option<f64>,
    #[serde(default, deserialize_with = "lax_f64")]
    pub repetition_penalty: Option<f64>,
    // OpenAI allows `stop` as a single string or an array of strings.
    #[serde(default, deserialize_with = "string_or_vec")]
    pub stop: Vec<String>,
    #[serde(default, deserialize_with = "lax_i64")]
    pub seed: Option<i64>,
    #[serde(default, deserialize_with = "lax_i64")]
    pub n: Option<i64>,
    pub logprobs: Option<bool>,
    #[serde(default, deserialize_with = "lax_i64")]
    pub top_logprobs: Option<i64>,
    // vLLM's int = top-k per prompt position beside the token's own log p (0 = the own
    // one only); here only true/false/0/1, none of them with a top-k (validate)
    #[serde(default)]
    pub prompt_logprobs: Option<Value>,
    pub logit_bias: Option<Map<String, Value>>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub response_format: Option<Value>,
    pub reasoning_effort: Option<String>,
    pub chat_template_kwargs: Option<Map<String, Value>>,
    pub include_reasoning: Option<bool>,
    #[serde(default, deserialize_with = "lax_i64")]
    pub thinking_token_budget: Option<i64>,
    // vLLM extras implemented in the worker
    pub request_id: Option<String>,
    #[serde(default, deserialize_with = "lax_i64")]
    pub min_tokens: Option<i64>,
    #[serde(default)]
    pub stop_token_ids: Option<Vec<i64>>,
    #[serde(default)]
    pub ignore_eos: bool,
    #[serde(default)]
    pub bad_words: Option<Vec<String>>,
    #[serde(default)]
    pub allowed_token_ids: Option<Vec<i64>>,
    #[serde(default)]
    pub include_stop_str_in_output: bool,
    pub add_generation_prompt: Option<bool>,
    #[serde(default)]
    pub continue_final_message: bool,
    // Extensions of this gateway (not vLLM): `enable_thinking` = chat_template_kwargs'
    // one, `thinking_budget` = thinking_token_budget with 0 meaning unlimited.
    pub enable_thinking: Option<bool>,
    pub thinking_budget: Option<u32>,
    // Extension: true / absent = normal; false or "off" = no prompt-cache lookup (a cold
    // prefill: every prompt position scored by prompt_logprobs), the entry still stored;
    // "read" = lookup as normal, nothing stored (validate)
    #[serde(default)]
    pub prompt_cache: Option<Value>,
}

impl ChatRequest {
    /// `prompt_logprobs` on: true, or vLLM's int 0 / 1 (0 = each prompt token's own log p,
    /// 1 = + the top-1, which we do not add); null / false = off. Other values are
    /// refused by `validate`.
    pub fn prompt_logprobs_on(&self) -> bool {
        match &self.prompt_logprobs {
            Some(Value::Bool(b)) => *b,
            Some(Value::Number(_)) => true,
            _ => false,
        }
    }

    /// `Params.prompt_cache`: "" (true / absent), "off" (false / "off") or "read";
    /// `None` = not one of those (`validate` refuses it).
    pub fn prompt_cache_mode(&self) -> Option<&'static str> {
        match &self.prompt_cache {
            None | Some(Value::Null | Value::Bool(true)) => Some(""),
            Some(Value::Bool(false)) => Some("off"),
            Some(Value::String(s)) if s == "off" => Some("off"),
            Some(Value::String(s)) if s == "read" => Some("read"),
            _ => None,
        }
    }

    /// `logprobs: true`.
    pub fn logprobs_on(&self) -> bool {
        self.logprobs == Some(true)
    }
}

#[derive(Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
    #[serde(default)]
    pub continuous_usage_stats: bool,
}

#[derive(Deserialize)]
pub struct InMessage {
    pub role: String,
    // string OR array of OpenAI content parts. May be null for assistant tool-call turns.
    #[serde(default)]
    pub content: Value,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Value>,
    // Earlier reasoning of an assistant turn; vLLM reads `reasoning`, and renames the
    // older `reasoning_content` to it.
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

fn lax_f64<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
    match Option::<Value>::deserialize(d)? {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => Ok(n.as_f64()),
        Some(Value::String(s)) => s.trim().parse().map(Some)
            .map_err(|_| serde::de::Error::custom(format!("not a number: {s:?}"))),
        Some(v) => Err(serde::de::Error::custom(format!("not a number: {v}"))),
    }
}

fn lax_i64<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<i64>, D::Error> {
    match lax_f64(d)? {
        None => Ok(None),
        Some(f) if f.fract() == 0.0 && f.abs() < 9.2e18 => Ok(Some(f as i64)),
        Some(f) => Err(serde::de::Error::custom(format!("not an integer: {f}"))),
    }
}

fn string_or_vec<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum V { One(String), Many(Vec<String>) }
    Ok(match Option::<V>::deserialize(d)? {
        Some(V::One(s)) => vec![s],
        Some(V::Many(v)) => v,
        None => vec![],
    })
}

/// Fields of vLLM's ChatCompletionRequest this gateway honours (or, like `user`,
/// that have no effect in vLLM either), plus its own extensions.
const HANDLED: &[&str] = &[
    "messages", "model", "stream", "stream_options", "max_tokens", "max_completion_tokens",
    "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
    "repetition_penalty", "stop", "seed", "n", "logprobs", "top_logprobs", "logit_bias",
    "tools", "tool_choice", "parallel_tool_calls", "response_format", "reasoning_effort",
    "chat_template_kwargs", "include_reasoning", "thinking_token_budget", "user", "priority",
    "session_id", "enable_thinking", "thinking_budget", "request_id", "min_tokens",
    "stop_token_ids", "ignore_eos", "bad_words", "allowed_token_ids",
    "include_stop_str_in_output", "add_generation_prompt", "continue_final_message",
    "prompt_logprobs", "prompt_cache",
    // no effect here: skip_special_tokens / spaces_between_special_tokens (vLLM's qwen3
    // parser forces skip_special_tokens off itself), cache_salt (the prompt cache never
    // changes an answer and is not shared between tenants)
    "skip_special_tokens", "spaces_between_special_tokens", "cache_salt",
];

/// vLLM request fields not implemented here, with vLLM's default: anything else -> 400.
fn unsupported_default(name: &str) -> Option<Value> {
    Some(match name {
        "use_beam_search" | "echo" | "add_special_tokens" | "return_token_offsets"
        | "return_assistant_tokens_mask" => json!(false),
        "watermarking" => json!(true),
        "length_penalty" | "stream_interval" => json!(1),
        "routed_experts_prompt_start" => json!(0),
        "truncate_prompt_tokens" | "truncation_side" | "logprob_token_ids"
        | "documents" | "chat_template" | "media_io_kwargs"
        | "mm_processor_kwargs" | "structured_outputs"
        | "return_tokens_as_token_ids" | "return_token_ids" | "return_prompt_text"
        | "kv_transfer_params" | "ec_transfer_params" | "vllm_xargs"
        | "repetition_detection" => Value::Null,
        _ => return None,
    })
}

fn is_default(v: &Value, d: &Value) -> bool {
    match (v, d) {
        (Value::Null, _) => true,
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::Array(a), Value::Array(b)) => a.is_empty() && b.is_empty(),
        _ => v == d,
    }
}

/// Top-level keys: legacy function calling and unimplemented vLLM features -> 400;
/// keys vLLM itself does not know are ignored (as vLLM does), with a warning.
pub fn check_fields(body: &Map<String, Value>) -> Result<(), BadRequest> {
    let mut ignored = vec![];
    for (k, v) in body {
        if HANDLED.contains(&k.as_str()) {
            continue;
        }
        if k == "functions" || k == "function_call" {
            return bad(format!("`{k}` (legacy function calling) is not supported; use `tools` \
                                and `tool_choice`"), "functions");
        }
        match unsupported_default(k) {
            Some(d) if is_default(v, &d) => {}
            Some(_) => return bad(format!("`{k}` is not supported by this server"), "request"),
            None => ignored.push(k.as_str()),
        }
    }
    if !ignored.is_empty() {
        warn!(fields = ?ignored, "request fields ignored (unknown to vLLM's chat request too)");
    }
    Ok(())
}

/// POST /tokenize: the keys of vLLM's tokenize request that its chat request does not
/// have, taken off the body (the rest is checked as a chat request). The completion
/// form (`prompt`) and `return_token_strs` are not implemented -> 400.
pub fn tokenize_fields(body: &mut Map<String, Value>) -> Result<(), BadRequest> {
    if body.contains_key("prompt") {
        return bad("`prompt` (the completion form of /tokenize) is not supported by this \
                    server; send `messages`", "prompt");
    }
    match body.remove("return_token_strs") {
        None | Some(Value::Null | Value::Bool(false)) => Ok(()),
        Some(_) => bad("`return_token_strs` is not supported by this server", "return_token_strs"),
    }
}

/// List caps (vLLM has none; these bound the per-request setup the worker does before
/// generating — a stop string is matched on every chunk, a bad word is tokenized
/// twice, an allowed-ids list becomes a vocab mask). allowed_token_ids: 2^18 covers a
/// whole 248K vocab.
pub const MAX_STOP: usize = 64;
pub const MAX_STOP_TOKEN_IDS: usize = 1024;
pub const MAX_BAD_WORDS: usize = 1024;
pub const MAX_ALLOWED_TOKEN_IDS: usize = 1 << 18;
/// top_logprobs per generated token (OpenAI's cap; vLLM's default max_logprobs).
pub const MAX_TOP_LOGPROBS: i64 = 20;

fn cap<T>(name: &'static str, v: &[T], max: usize) -> Result<(), BadRequest> {
    if v.len() > max {
        return bad(format!("{name} must contain at most {max} items, got {}.", v.len()), name);
    }
    Ok(())
}

/// vLLM's SamplingParams._verify_args and request validators, same messages.
pub fn validate(r: &ChatRequest) -> Result<(), BadRequest> {
    match r.n {
        Some(n) if n < 1 => return bad(format!("n must be at least 1, got {n}."), "n"),
        Some(n) if n > 1 => return bad("n > 1 is not supported by this server", "n"),
        _ => {}
    }
    for (name, v) in [("presence_penalty", r.presence_penalty), ("frequency_penalty", r.frequency_penalty)] {
        if let Some(v) = v {
            if !(-2.0..=2.0).contains(&v) {
                return bad(format!("{name} must be in [-2, 2], got {v}."), "sampling");
            }
        }
    }
    if let Some(v) = r.repetition_penalty {
        if !v.is_finite() || v <= 0.0 {
            return bad(format!("repetition_penalty must be greater than zero, got {v}."),
                       "repetition_penalty");
        }
    }
    if let Some(t) = r.temperature {
        if !t.is_finite() || !(0.0..=2.0).contains(&t) {
            return bad(format!("temperature must be in [0, 2], got {t}."), "temperature");
        }
    }
    if let Some(p) = r.top_p {
        if !(p > 0.0 && p <= 1.0) {
            return bad(format!("top_p must be in (0, 1], got {p}."), "top_p");
        }
    }
    if let Some(k) = r.top_k {
        if k < -1 {
            return bad(format!("top_k must be 0 (disable), or at least 1, got {k}."), "top_k");
        }
    }
    if let Some(m) = r.min_p {
        if !(0.0..=1.0).contains(&m) {
            return bad(format!("min_p must be in [0, 1], got {m}."), "min_p");
        }
    }
    match &r.prompt_logprobs {
        None | Some(Value::Null | Value::Bool(_)) => {}
        Some(Value::Number(n)) if matches!(n.as_f64(), Some(x) if x == 0.0 || x == 1.0) => {}
        Some(_) => return bad("prompt_logprobs: only true/false/0/1 are supported (top-k over the \
                               prompt is not)", "prompt_logprobs"),
    }
    if r.prompt_cache_mode().is_none() {
        return bad("prompt_cache must be true, false, \"off\" or \"read\"", "prompt_cache");
    }
    if let Some(m) = r.max_completion_tokens.or(r.max_tokens) {
        // 0 = prefill only (teacher forcing): only with prompt_logprobs
        if m < 1 && !(m == 0 && r.prompt_logprobs_on()) {
            return bad(format!("max_tokens must be at least 1, got {m}."), "max_tokens");
        }
    }
    if r.stop.iter().any(String::is_empty) {
        return bad("stop cannot contain an empty string.", "stop");
    }
    if r.logit_bias.as_ref().is_some_and(|b| !b.is_empty()) {
        return bad("logit_bias is not supported by this server", "logit_bias");
    }
    if let Some(t) = r.top_logprobs {
        // OpenAI's range; vLLM's default max_logprobs is 20 too (its -1 = whole vocab: no)
        if !(0..=MAX_TOP_LOGPROBS).contains(&t) {
            return bad(format!("top_logprobs must be between 0 and {MAX_TOP_LOGPROBS}, got {t}."),
                       "top_logprobs");
        }
        if t != 0 && !r.logprobs_on() {
            return bad("when using `top_logprobs`, `logprobs` must be set to true.", "top_logprobs");
        }
    }
    if let Some(m) = r.min_tokens {
        if m < 0 {
            return bad(format!("min_tokens must be greater than or equal to 0, got {m}."), "min_tokens");
        }
        if let Some(x) = r.max_completion_tokens.or(r.max_tokens) {
            if m > x {
                return bad(format!("min_tokens must be less than or equal to max_tokens={x}, got {m}."),
                           "min_tokens");
            }
        }
    }
    cap("stop", &r.stop, MAX_STOP)?;
    cap("stop_token_ids", r.stop_token_ids.as_deref().unwrap_or_default(), MAX_STOP_TOKEN_IDS)?;
    cap("allowed_token_ids", r.allowed_token_ids.as_deref().unwrap_or_default(), MAX_ALLOWED_TOKEN_IDS)?;
    cap("bad_words", r.bad_words.as_deref().unwrap_or_default(), MAX_BAD_WORDS)?;
    // ids travel as uint32; whether one is in the vocab is the worker's call
    for (name, ids) in [("stop_token_ids", &r.stop_token_ids), ("allowed_token_ids", &r.allowed_token_ids)] {
        if let Some(t) = ids.iter().flatten().find(|&&t| u32::try_from(t).is_err()) {
            return bad(format!("{name} contains an invalid token id: {t}."), name);
        }
    }
    if r.allowed_token_ids.as_ref().is_some_and(Vec::is_empty) {
        return bad("allowed_token_ids is not allowed to be empty.", "allowed_token_ids");
    }
    if r.bad_words.iter().flatten().any(String::is_empty) {
        return bad("bad_words cannot contain an empty string.", "bad_words");
    }
    if r.continue_final_message && r.add_generation_prompt == Some(true) {
        return bad("Cannot set both `continue_final_message` and `add_generation_prompt` to True.",
                   "continue_final_message");
    }
    // vLLM: an empty stream_options object is falsy and passes without stream
    if let Some(o) = r.stream_options.as_ref().filter(|o| o.include_usage || o.continuous_usage_stats) {
        if !r.stream {
            return bad("Stream options can only be defined when `stream=True`.", "stream_options");
        }
        if o.continuous_usage_stats {
            return bad("stream_options.continuous_usage_stats is not supported by this server",
                       "stream_options");
        }
    }
    if let Some(e) = &r.reasoning_effort {
        if !["none", "minimal", "low", "medium", "high", "xhigh", "max"].contains(&e.as_str()) {
            return bad(format!("Invalid reasoning_effort: {e}"), "reasoning_effort");
        }
    }
    if let Some(b) = r.thinking_token_budget {
        if b < -1 {
            return bad(format!("thinking_token_budget must be -1 or >= 0, got {b}."),
                       "thinking_token_budget");
        }
    }
    response_format_json(r.response_format.as_ref())?;
    check_tools(r)
}

/// vLLM's check_tool_usage.
fn check_tools(r: &ChatRequest) -> Result<(), BadRequest> {
    if r.tools.as_ref().is_some_and(Vec::is_empty) {
        return bad("`tools` must not be an empty array. Either provide at least one tool or \
                    omit the field entirely.", "tools");
    }
    for t in r.tools.iter().flatten() {
        let name = t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str);
        // `type` defaults to "function" in vLLM's ChatCompletionToolsParam
        let kind = t.get("type").map_or(Some("function"), Value::as_str);
        if kind != Some("function") || name.is_none() {
            return bad("each tool must be {\"type\": \"function\", \"function\": {\"name\": ...}}",
                       "tools");
        }
    }
    let usage = "Correct usage: `{\"type\": \"function\", \"function\": {\"name\": \"my_function\"}}`";
    match &r.tool_choice {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(s)) if s == "none" => Ok(()),
        Some(_) if r.tools.is_none() => {
            bad("When using `tool_choice`, `tools` must be set.", "tool_choice")
        }
        Some(Value::String(s)) if s == "auto" || s == "required" => Ok(()),
        Some(Value::Object(o)) => {
            if o.get("type").and_then(Value::as_str) != Some("function") {
                return bad(format!("Invalid value for `tool_choice`: type must be \"function\". {usage}"),
                           "tool_choice.type");
            }
            let Some(f) = o.get("function").and_then(Value::as_object) else {
                return bad(format!("Invalid value for `function` in `tool_choice`! {usage}"),
                           "tool_choice.function");
            };
            let Some(name) = f.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()) else {
                return bad(format!("Expected field `name` in `function` in `tool_choice`! {usage}"),
                           "tool_choice.function.name");
            };
            let known = r.tools.iter().flatten().any(|t| {
                t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) == Some(name)
            });
            if known {
                Ok(())
            } else {
                bad("The tool specified in `tool_choice` does not match any of the specified `tools`",
                    "tool_choice")
            }
        }
        Some(v) => bad(format!("Invalid value for `tool_choice`: {v}! Only named tools, \"none\", \
                                \"auto\" or \"required\" are supported."), "tool_choice"),
    }
}

/// `response_format` as the JSON passed to the worker: empty for text (or absent).
/// Whether a schema compiles is the worker's call (Check).
fn response_format_json(rf: Option<&Value>) -> Result<String, BadRequest> {
    let rf = match rf {
        None | Some(Value::Null) => return Ok(String::new()),
        Some(v) => v,
    };
    match rf.get("type").and_then(Value::as_str) {
        Some("text") => Ok(String::new()),
        Some("json_object") => Ok(json!({"type": "json_object"}).to_string()),
        Some("json_schema") => match rf.get("json_schema") {
            None | Some(Value::Null) => bad("When response_format type is 'json_schema', the \
                                             'json_schema' field must be provided.", "response_format"),
            Some(js) if !js.get("name").is_some_and(Value::is_string) => {
                bad("response_format.json_schema.name is required", "response_format")
            }
            Some(js) => match js.get("schema") {
                Some(Value::Object(_)) => Ok(rf.to_string()),
                _ => bad("response_format.json_schema.schema must be a JSON Schema object",
                         "response_format"),
            },
        },
        Some(t) => bad(format!("unsupported response_format type '{t}' (supported: text, \
                                json_object, json_schema)"), "response_format"),
        None => bad("response_format must be an object with a string `type`", "response_format"),
    }
}

/// Content (string or parts) -> (text, image urls). Text parts are concatenated as the
/// chat template does; a part type this server cannot take is a 400, as in vLLM.
fn flatten_content(v: &Value) -> Result<(String, Vec<String>), BadRequest> {
    match v {
        Value::Null => Ok((String::new(), vec![])),
        Value::String(s) => Ok((s.clone(), vec![])),
        Value::Array(parts) => {
            let mut text = String::new();
            let mut images = vec![];
            for p in parts {
                match p.get("type").and_then(Value::as_str) {
                    Some("text" | "input_text" | "output_text") => {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            text.push_str(t);
                        }
                    }
                    Some("refusal") => {
                        if let Some(t) = p.get("refusal").and_then(Value::as_str) {
                            text.push_str(t);
                        }
                    }
                    Some(kind @ ("image_url" | "input_image")) => {
                        // {image_url: {url: ...}} or image_url: "..."
                        let url = match p.get(kind) {
                            Some(Value::String(s)) => Some(s.clone()),
                            Some(o) => o.get("url").and_then(Value::as_str).map(String::from),
                            None => None,
                        };
                        match url {
                            Some(u) => images.push(u),
                            None => return bad(format!("{kind} part without a url"), "messages"),
                        }
                    }
                    other => {
                        return bad(format!("Unsupported chat content part type: {:?}",
                                           other.unwrap_or("<none>")), "messages")
                    }
                }
            }
            Ok((text, images))
        }
        _ => bad("message content must be a string, an array of parts or null", "messages"),
    }
}

/// GATEWAY_THINKING=on|off forces the template's enable_thinking for every request
/// (unset: as the request says, else the template default — the Qwen3.5 template thinks).
fn forced_thinking() -> Option<bool> {
    static F: OnceLock<Option<bool>> = OnceLock::new();
    *F.get_or_init(|| match std::env::var("GATEWAY_THINKING").as_deref() {
        Ok("on") => Some(true),
        Ok("off") => Some(false),
        _ => None,
    })
}

/// Generation limit when the request sets neither max_tokens nor max_completion_tokens
/// (GATEWAY_DEFAULT_MAX_TOKENS; 0 / unset = the rest of the context, as vLLM).
fn default_max_tokens() -> u32 {
    static LIMIT: OnceLock<u32> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("GATEWAY_DEFAULT_MAX_TOKENS").ok().and_then(|s| s.parse().ok()).unwrap_or(0)
    })
}

/// GATEWAY_OPENAI_DEFAULTS=1: omitted sampling fields take the OpenAI / vLLM defaults
/// (temperature 1, top_p 1, top_k 0, min_p 0, penalties 0 / 1) instead of the worker's
/// env (greedy, presence penalty 1.5).
fn openai_defaults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("GATEWAY_OPENAI_DEFAULTS").map(|s| s == "1").unwrap_or(false))
}

/// The template kwargs vLLM would render with: the request's chat_template_kwargs,
/// `reasoning_effort` over them (also enable_thinking = effort != "none" unless
/// chat_template_kwargs set it), this gateway's top-level `enable_thinking` over both,
/// then GATEWAY_THINKING over all of them.
fn template_kwargs(r: &ChatRequest, id: &str) -> Map<String, Value> {
    template_kwargs_with(r, id, forced_thinking())
}

fn template_kwargs_with(r: &ChatRequest, id: &str, forced: Option<bool>) -> Map<String, Value> {
    let mut kw = r.chat_template_kwargs.clone().unwrap_or_default();
    // vLLM merges its own add_generation_prompt / continue_final_message over these
    // (merge_kwargs: the request fields win); they travel as Params fields here
    for k in ["add_generation_prompt", "continue_final_message"] {
        if kw.remove(k).is_some() {
            info!(id, key = k, "chat_template_kwargs entry overridden by the request field (as vLLM)");
        }
    }
    if let Some(e) = &r.reasoning_effort {
        kw.insert("reasoning_effort".into(), json!(e));
        if !kw.contains_key("enable_thinking") {
            kw.insert("enable_thinking".into(), json!(e != "none"));
        }
    }
    if let Some(t) = r.enable_thinking {
        kw.insert("enable_thinking".into(), json!(t));
    }
    if let Some(f) = forced {
        if let Some(asked) = kw.get("enable_thinking").and_then(Value::as_bool) {
            if asked != f {
                info!(id, asked, forced = f, "GATEWAY_THINKING overrides the request's enable_thinking");
            }
        }
        kw.insert("enable_thinking".into(), json!(f));
    }
    kw
}

pub fn to_pb(id: &str, r: &ChatRequest) -> Result<pb::Request, BadRequest> {
    let mut images = vec![];
    let mut messages = vec![];
    for m in &r.messages {
        let (text, imgs) = flatten_content(&m.content)?;
        images.extend(imgs);
        if let Some(calls) = &m.tool_calls {
            let ok = calls.as_array().is_some_and(|a| a.iter().all(|c| {
                c.get("function").is_some_and(Value::is_object)
                    && c.get("type").and_then(Value::as_str).unwrap_or("function") == "function"
            }));
            if !ok {
                return bad("chat completions only support assistant tool_calls of type \
                            'function'.", "tool_calls");
            }
        }
        messages.push(pb::Message {
            role: m.role.clone(),
            content: text,
            name: m.name.clone().unwrap_or_default(),
            tool_call_id: m.tool_call_id.clone().unwrap_or_default(),
            tool_calls_json: m.tool_calls.as_ref().filter(|v| !v.is_null())
                .map(|v| v.to_string()).unwrap_or_default(),
            reasoning: m.reasoning.clone().or_else(|| m.reasoning_content.clone()),
        });
    }
    let tools_json = r.tools.as_ref().map(|v| Value::from(v.clone()).to_string()).unwrap_or_default();
    let tool_choice = match &r.tool_choice {
        Some(Value::String(s)) => s.clone(),
        None | Some(Value::Null) => String::new(),
        Some(v) => v.to_string(),
    };
    let kwargs = template_kwargs(r, id);
    let budget = match (r.thinking_token_budget, r.thinking_budget) {
        (Some(b), _) if b >= 0 => Some(b.min(u32::MAX as i64) as u32),
        (Some(_), _) => None,                  // -1 = unlimited
        (None, Some(b)) if b > 0 => Some(b),
        _ => None,
    };
    let openai = openai_defaults();
    let d = |v: Option<f64>, def: f32| v.map(|x| x as f32).or(openai.then_some(def));
    Ok(pb::Request {
        id: id.to_string(),
        messages,
        images,
        params: Some(pb::Params {
            max_tokens: r.max_completion_tokens.or(r.max_tokens).map(|m| m.min(u32::MAX as i64) as u32),
            default_max_tokens: default_max_tokens(),
            thinking_budget: budget,
            seed: r.seed.filter(|&s| s != -1).map(|s| s as u64),
            stop: r.stop.clone(),
            tools_json,
            tool_choice,
            parallel_tool_calls: r.parallel_tool_calls,
            temperature: d(r.temperature, 1.0),
            top_p: d(r.top_p, 1.0),
            top_k: r.top_k.map(|k| k.clamp(0, u32::MAX as i64) as u32).or(openai.then_some(0)),
            min_p: d(r.min_p, 0.0),
            presence_penalty: d(r.presence_penalty, 0.0),
            frequency_penalty: d(r.frequency_penalty, 0.0),
            repetition_penalty: d(r.repetition_penalty, 1.0),
            response_format_json: response_format_json(r.response_format.as_ref())?,
            chat_template_kwargs_json: if kwargs.is_empty() { String::new() }
                                       else { Value::Object(kwargs).to_string() },
            min_tokens: r.min_tokens.unwrap_or(0).clamp(0, u32::MAX as i64) as u32,
            // in range (validate)
            stop_token_ids: r.stop_token_ids.iter().flatten().map(|&t| t as u32).collect(),
            ignore_eos: r.ignore_eos,
            bad_words: r.bad_words.clone().unwrap_or_default(),
            allowed_token_ids: r.allowed_token_ids.iter().flatten().map(|&t| t as u32).collect(),
            include_stop_str_in_output: r.include_stop_str_in_output,
            // continue_final_message implies no generation prompt
            add_generation_prompt: r.add_generation_prompt.or(r.continue_final_message.then_some(false)),
            continue_final_message: r.continue_final_message,
            logprobs: r.logprobs_on(),
            // in range (validate); without logprobs it is 0 there too
            top_logprobs: if r.logprobs_on() { r.top_logprobs.unwrap_or(0).clamp(0, MAX_TOP_LOGPROBS) as u32 }
                          else { 0 },
            prompt_logprobs: r.prompt_logprobs_on(),
            prompt_cache: r.prompt_cache_mode().unwrap_or_default().to_string(),   // checked (validate)
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rf(s: &str) -> Result<String, String> {
        let v: Value = serde_json::from_str(s).unwrap();
        response_format_json(Some(&v)).map_err(|e| e.msg)
    }

    #[test]
    fn response_format_types() {
        assert_eq!(response_format_json(None).ok(), Some(String::new()));
        assert_eq!(rf("null"), Ok(String::new()));
        assert_eq!(rf(r#"{"type": "text"}"#), Ok(String::new()));
        assert_eq!(rf(r#"{"type": "json_object"}"#), Ok(r#"{"type":"json_object"}"#.to_string()));
        // property order (z before a) survives the round trip
        let s = r#"{"type":"json_schema","json_schema":{"name":"x","strict":true,"schema":{"type":"object","properties":{"z":{},"a":{}}}}}"#;
        assert_eq!(rf(s), Ok(s.to_string()));
    }

    #[test]
    fn response_format_rejected() {
        for s in [
            r#"{"type": "xml"}"#,
            r#"{"type": "json_schema"}"#,
            r#"{"type": "json_schema", "json_schema": {"schema": "nope"}}"#,
            r#"{"json_schema": {"schema": {}}}"#,
            r#""json_object""#,
        ] {
            assert!(rf(s).is_err(), "{s}");
        }
    }

    fn req(extra: Value) -> Result<ChatRequest, String> {
        let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        check_fields(body.as_object().unwrap()).map_err(|e| e.msg)?;
        let r: ChatRequest = serde_json::from_value(body).map_err(|e| e.to_string())?;
        validate(&r).map_err(|e| e.msg)?;
        Ok(r)
    }

    #[test]
    fn vllm_validation() {
        for bad in [
            json!({"top_p": 0}), json!({"temperature": 2.5}), json!({"max_tokens": 0}),
            json!({"n": 2}), json!({"logit_bias": {"1": 5}}), json!({"top_logprobs": 2}),
            json!({"top_k": -2}), json!({"presence_penalty": 3}), json!({"repetition_penalty": 0}),
            json!({"stop": [""]}), json!({"functions": []}), json!({"echo": true}),
            json!({"stream_options": {"include_usage": true}}), json!({"tools": []}),
            json!({"response_format": {"type": "json_schema", "json_schema": {"schema": {}}}}),
            json!({"tools": [{"type": "function", "function": {"name": "f"}}],
                   "tool_choice": {"type": "x", "function": {"name": "f"}}}),
            json!({"temperature": "hot"}),
            json!({"tool_choice": "required"}), json!({"reasoning_effort": "ultra"}),
            json!({"tools": [{"type": "function", "function": {"name": "f"}}],
                   "tool_choice": {"type": "function", "function": {"name": "g"}}}),
        ] {
            assert!(req(bad.clone()).is_err(), "{bad}");
        }
        for good in [
            json!({"top_p": 1, "temperature": 0, "n": 1, "logprobs": false, "top_logprobs": 0}),
            json!({"ignore_eos": true, "skip_special_tokens": false, "something_else": 1}),
            json!({"temperature": "0.5", "max_tokens": "10", "stream_options": {}}),
            json!({"tools": [{"function": {"name": "f"}}], "min_tokens": 3, "bad_words": ["x"]}),
            json!({"tool_choice": "none"}), json!({"seed": -1}),
            json!({"tools": [{"type": "function", "function": {"name": "f"}}],
                   "tool_choice": {"type": "function", "function": {"name": "f"}}}),
            json!({"logprobs": true}), json!({"logprobs": true, "top_logprobs": 20}),
            json!({"prompt_logprobs": true, "max_tokens": 0, "prompt_cache": false}),
        ] {
            assert!(req(good.clone()).is_ok(), "{good}");
        }
    }

    fn err(extra: Value) -> (String, Option<&'static str>) {
        let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        check_fields(body.as_object().unwrap()).map_err(|e| e.msg).unwrap();
        let r: ChatRequest = serde_json::from_value(body).unwrap();
        let e = validate(&r).err().unwrap_or_else(|| panic!("{extra} passed"));
        (e.msg, e.param)
    }

    #[test]
    fn logprobs_validation() {
        // max_tokens 0 = prefill only, and only with prompt_logprobs (else vLLM's message)
        for good in [
            json!({"prompt_logprobs": true, "max_tokens": 0}),
            json!({"prompt_logprobs": 1, "max_completion_tokens": 0}),
            json!({"prompt_logprobs": 0, "max_tokens": 0}),
            json!({"prompt_logprobs": true}), json!({"prompt_logprobs": false}),
            json!({"prompt_logprobs": 0}), json!({"prompt_logprobs": null}),
            json!({"prompt_logprobs": true, "max_tokens": 0, "min_tokens": 0}),
            json!({"logprobs": true, "top_logprobs": 0}), json!({"logprobs": false}),
            json!({"logprobs": true, "top_logprobs": "5"}),
            json!({"prompt_cache": false}), json!({"prompt_cache": true}),
            json!({"prompt_cache": "off"}), json!({"prompt_cache": "read"}),
            json!({"prompt_cache": null}),
            json!({"prompt_logprobs": true, "stream": true}),
        ] {
            assert!(req(good.clone()).is_ok(), "{good}");
        }
        let at_least_1 = "max_tokens must be at least 1, got 0.".to_string();
        assert_eq!(err(json!({"max_tokens": 0})), (at_least_1.clone(), Some("max_tokens")));
        assert_eq!(err(json!({"max_tokens": 0, "prompt_logprobs": false})),
                   (at_least_1.clone(), Some("max_tokens")));
        assert_eq!(err(json!({"max_completion_tokens": 0, "prompt_logprobs": null})),
                   (at_least_1, Some("max_tokens")));
        assert_eq!(err(json!({"max_tokens": -1, "prompt_logprobs": true})).1, Some("max_tokens"));
        // min_tokens still bounded by max_tokens
        assert_eq!(err(json!({"max_tokens": 0, "prompt_logprobs": true, "min_tokens": 1})).1,
                   Some("min_tokens"));
        let only = "prompt_logprobs: only true/false/0/1 are supported (top-k over the prompt is not)"
            .to_string();
        for v in [json!(2), json!(5), json!(20), json!(-1), json!(0.5), json!("true"), json!([1])] {
            assert_eq!(err(json!({"prompt_logprobs": v})), (only.clone(), Some("prompt_logprobs")), "{v}");
        }
        let needs = "when using `top_logprobs`, `logprobs` must be set to true.".to_string();
        assert_eq!(err(json!({"top_logprobs": 3})), (needs.clone(), Some("top_logprobs")));
        assert_eq!(err(json!({"top_logprobs": 3, "logprobs": false})), (needs, Some("top_logprobs")));
        for t in [21, -1] {
            assert_eq!(err(json!({"logprobs": true, "top_logprobs": t})),
                       (format!("top_logprobs must be between 0 and 20, got {t}."), Some("top_logprobs")));
        }
        // still unsupported
        assert!(req(json!({"echo": true})).is_err());
        let pc = "prompt_cache must be true, false, \"off\" or \"read\"".to_string();
        for v in [json!("no"), json!("true"), json!(""), json!("READ"), json!(0), json!({})] {
            assert_eq!(err(json!({"prompt_cache": v})), (pc.clone(), Some("prompt_cache")), "{v}");
        }
    }

    #[test]
    fn logprobs_params() {
        let p = |extra: Value| to_pb("x", &req(extra).ok().unwrap()).ok().unwrap().params.unwrap();
        let off = p(json!({}));
        assert!(!off.logprobs && off.top_logprobs == 0 && !off.prompt_logprobs);
        assert_eq!(off.prompt_cache, "");
        assert_eq!(off.max_tokens, None);
        let on = p(json!({"logprobs": true, "top_logprobs": 5, "prompt_logprobs": 1,
                          "max_tokens": 0, "prompt_cache": false}));
        assert!(on.logprobs && on.prompt_logprobs);
        assert_eq!((on.top_logprobs, on.prompt_cache.as_str(), on.max_tokens), (5, "off", Some(0)));
        // vLLM's 0 = on (the token's own log p only)
        assert!(p(json!({"prompt_logprobs": 0, "max_tokens": 0})).prompt_logprobs);
        assert!(!p(json!({"prompt_logprobs": false})).prompt_logprobs);
        assert!(!p(json!({"prompt_logprobs": null})).prompt_logprobs);
        for (v, mode) in [(json!(true), ""), (json!(null), ""), (json!(false), "off"),
                          (json!("off"), "off"), (json!("read"), "read")] {
            assert_eq!(p(json!({"prompt_cache": v.clone()})).prompt_cache, mode, "{v}");
        }
        // top_logprobs 0 without logprobs is fine and sends nothing
        let z = p(json!({"top_logprobs": 0, "prompt_cache": true}));
        assert_eq!((z.logprobs, z.top_logprobs, z.prompt_cache.as_str()), (false, 0, ""));
    }

    #[test]
    fn thinking_kwargs() {
        let r = req(json!({"reasoning_effort": "none"})).ok().unwrap();
        assert_eq!(template_kwargs_with(&r, "x", None).get("enable_thinking"), Some(&json!(false)));
        let r = req(json!({"reasoning_effort": "high",
                           "chat_template_kwargs": {"enable_thinking": false}})).ok().unwrap();
        assert_eq!(template_kwargs_with(&r, "x", None).get("enable_thinking"), Some(&json!(false)));
        let r = req(json!({})).ok().unwrap();
        assert!(template_kwargs_with(&r, "x", None).is_empty());
    }

    fn thinking(extra: Value) -> Option<Value> {
        let r = req(extra).ok().unwrap();
        template_kwargs_with(&r, "x", None).get("enable_thinking").cloned()
    }

    #[test]
    fn thinking_precedence() {
        assert_eq!(thinking(json!({"chat_template_kwargs": {"enable_thinking": true}})), Some(json!(true)));
        // reasoning_effort derives enable_thinking only when chat_template_kwargs has none
        assert_eq!(thinking(json!({"reasoning_effort": "high"})), Some(json!(true)));
        assert_eq!(thinking(json!({"reasoning_effort": "none",
                                   "chat_template_kwargs": {"enable_thinking": true}})), Some(json!(true)));
        // the top-level field beats both (review finding #3)
        assert_eq!(thinking(json!({"reasoning_effort": "high", "enable_thinking": false})), Some(json!(false)));
        assert_eq!(thinking(json!({"reasoning_effort": "none", "enable_thinking": true})), Some(json!(true)));
        assert_eq!(thinking(json!({"chat_template_kwargs": {"enable_thinking": true},
                                   "enable_thinking": false})), Some(json!(false)));
        assert_eq!(thinking(json!({"chat_template_kwargs": {"enable_thinking": false},
                                   "reasoning_effort": "high", "enable_thinking": true})), Some(json!(true)));
        // reasoning_effort itself is passed to the template, over chat_template_kwargs' copy
        let r = req(json!({"reasoning_effort": "low",
                           "chat_template_kwargs": {"reasoning_effort": "high"}})).ok().unwrap();
        assert_eq!(template_kwargs_with(&r, "x", None).get("reasoning_effort"), Some(&json!("low")));
        // GATEWAY_THINKING beats everything
        let r = req(json!({"chat_template_kwargs": {"enable_thinking": true},
                           "reasoning_effort": "high", "enable_thinking": true})).ok().unwrap();
        assert_eq!(template_kwargs_with(&r, "x", Some(false)).get("enable_thinking"), Some(&json!(false)));
        let r = req(json!({"reasoning_effort": "none"})).ok().unwrap();
        assert_eq!(template_kwargs_with(&r, "x", Some(true)).get("enable_thinking"), Some(&json!(true)));
        let r = req(json!({})).ok().unwrap();
        assert_eq!(template_kwargs_with(&r, "x", Some(true)).get("enable_thinking"), Some(&json!(true)));
    }

    #[test]
    fn tokenize_only_fields() {
        let body = |v: Value| v.as_object().unwrap().clone();
        let mut b = body(json!({"messages": [], "return_token_strs": false, "tools": []}));
        assert!(tokenize_fields(&mut b).is_ok());
        assert!(!b.contains_key("return_token_strs") && b.contains_key("tools"));
        // what is left is a chat body: nothing in it is unknown to the chat checks
        assert!(check_fields(&b).is_ok());
        let mut b = body(json!({"messages": [], "return_token_strs": true}));
        assert_eq!(tokenize_fields(&mut b).err().unwrap().param, Some("return_token_strs"));
        let mut b = body(json!({"prompt": "hi"}));
        assert_eq!(tokenize_fields(&mut b).err().unwrap().param, Some("prompt"));
    }

    #[test]
    fn list_caps_and_token_ids() {
        let n = |k: usize| (0..k as i64).collect::<Vec<_>>();
        let w = |k: usize| (0..k).map(|i| format!("w{i}")).collect::<Vec<_>>();
        for good in [
            json!({"stop": w(MAX_STOP)}), json!({"stop": "x"}),
            json!({"stop_token_ids": n(MAX_STOP_TOKEN_IDS)}),
            json!({"allowed_token_ids": n(MAX_ALLOWED_TOKEN_IDS)}),
            json!({"bad_words": w(MAX_BAD_WORDS)}),
            json!({"stop_token_ids": [0, 248319, u32::MAX]}),
            json!({"allowed_token_ids": [u32::MAX]}),
        ] {
            assert!(req(good.clone()).is_ok(), "{}", &good.to_string()[..60.min(good.to_string().len())]);
        }
        for (bad, param) in [
            (json!({"stop": w(MAX_STOP + 1)}), "stop"),
            (json!({"stop_token_ids": n(MAX_STOP_TOKEN_IDS + 1)}), "stop_token_ids"),
            (json!({"allowed_token_ids": n(MAX_ALLOWED_TOKEN_IDS + 1)}), "allowed_token_ids"),
            (json!({"bad_words": w(MAX_BAD_WORDS + 1)}), "bad_words"),
            (json!({"stop_token_ids": [1, -1]}), "stop_token_ids"),
            (json!({"stop_token_ids": [u32::MAX as i64 + 1]}), "stop_token_ids"),
            (json!({"allowed_token_ids": [4294967296i64 + 5]}), "allowed_token_ids"),
            (json!({"allowed_token_ids": [-3]}), "allowed_token_ids"),
        ] {
            let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
            body.as_object_mut().unwrap().extend(bad.as_object().unwrap().clone());
            let r: ChatRequest = serde_json::from_value(body).unwrap();
            let e = validate(&r).err().unwrap_or_else(|| panic!("{param} passed"));
            assert_eq!(e.param, Some(param), "{}", e.msg);
        }
        // in-range ids reach the worker unchanged; oversized ints are clamped, not wrapped
        let r = req(json!({"stop_token_ids": [u32::MAX], "top_k": 4294967301i64,
                           "min_tokens": 4294967301i64})).ok().unwrap();
        let p = to_pb("x", &r).ok().unwrap().params.unwrap();
        assert_eq!(p.stop_token_ids, vec![u32::MAX]);
        assert_eq!(p.top_k, Some(u32::MAX));
        assert_eq!(p.min_tokens, u32::MAX);
    }
}
