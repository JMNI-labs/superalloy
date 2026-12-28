//! Retraction-free byte-level UTF-8 + `verbatim / content / reasoning / tool / TMLv0` streaming
//! parser with prompt-tail start detection, single-token delimiter gating, `partial_marker`
//! suffix buffering, bounded tool envelopes (1 MiB / 8 MiB), token stop sequences (up to 16 × 64
//! IDs), and string stops (up to 4 strings / 4 KiB).

use superalloy_ingot::proto::{FrontendContract, ReasoningParserKind, ToolParserKind};

use crate::error::ForgeError;
use crate::frontend::tokenizer::NativeTokenizer;

/// Maximum bytes for a single parsed tool-call envelope or TML header (1 MiB).
pub const MAX_TOOL_ENVELOPE_BYTES: usize = 1024 * 1024;
/// Maximum cumulative bytes across all tool-call envelopes in one response (8 MiB).
pub const MAX_TOTAL_TOOL_BYTES: usize = 8 * 1024 * 1024;
/// Maximum configured token stop sequences.
pub const MAX_TOKEN_STOP_SEQUENCES: usize = 16;
/// Maximum token IDs per token stop sequence.
pub const MAX_TOKEN_STOP_LEN: usize = 64;
/// Maximum configured string stop sequences.
pub const MAX_STRING_STOPS: usize = 4;
/// Maximum total bytes across all configured string stop sequences (4 KiB).
pub const MAX_STRING_STOPS_TOTAL_BYTES: usize = 4096;

// TMLv0 control-token markers.
const TML_MODEL: &str = "<|message_model|>";
const TML_USER: &str = "<|message_user|>";
const TML_SYSTEM: &str = "<|message_system|>";
const TML_TOOL: &str = "<|message_tool|>";
const TML_TEXT: &str = "<|content_text|>";
const TML_THINK: &str = "<|content_thinking|>";
const TML_JSON_CALL: &str = "<|content_invoke_tool_json|>";
const TML_TEXT_CALL: &str = "<|content_invoke_tool_text|>";
const TML_TOOL_ERROR: &str = "<|content_tool_error|>";
const TML_XML: &str = "<|content_xml|>";
const TML_IMAGE: &str = "<|content_image|>";
const TML_END: &str = "<|end_message|>";
const TML_TURN_END: &str = "<|content_model_end_sampling|>";
const TML_BEGIN: &str = "<|begin_of_text|>";

const TML_CONTROL_MARKERS: [&str; 14] = [
    TML_MODEL,
    TML_USER,
    TML_SYSTEM,
    TML_TOOL,
    TML_TEXT,
    TML_THINK,
    TML_JSON_CALL,
    TML_TEXT_CALL,
    TML_TOOL_ERROR,
    TML_XML,
    TML_IMAGE,
    TML_END,
    TML_TURN_END,
    TML_BEGIN,
];

// Recipient-header frame control markers (`ReasoningParserKind::RecipientHeaders`).
const RH_START: &str = "<|start|>";
const RH_MESSAGE: &str = "<|message|>";
const RH_EOM: &str = "<|eom|>";
const RH_EOT: &str = "<|eot|>";
const RH_END_OF_TEXT: &str = "<|end_of_text|>";

const ATEM_CALL_OPEN: &str = "<atem:call";
const ATEM_CALL_CLOSE: &str = "</atem:call>";
const ATEM_FUNC_CALLS_OPEN: &str = "<atem:function_calls";
const ATEM_FUNC_CALLS_CLOSE: &str = "</atem:function_calls>";
const ATEM_INVOKE_OPEN: &str = "<atem:invoke";
const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
const ATEM_PARAM_OPEN: &str = "<atem:parameter";
const ATEM_PARAM_CLOSE: &str = "</atem:parameter>";

/// Initial parser state detected from the rendered prompt tail and frontend contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputStart {
    #[default]
    Content,
    Reasoning,
    TmlFrame,
    TmlHeader,
    /// Non-model TML header (`<|message_user|>`, `<|message_system|>`, `<|message_tool|>`),
    /// starting with `model: false` (H7).
    TmlNonModelHeader,
    TmlContent,
    TmlReasoning,
    TmlTool,
    /// Recipient-header frame boundary awaiting `<|start|>`.
    RecipientFrame,
    /// Prompt ended inside an open `<|start|>assistant...` header awaiting `<|message|>`.
    RecipientHeader,
    /// Prompt opened `<|start|>assistant<|message|>` or `<|start|>assistant to=user<|message|>`.
    RecipientContent,
    /// Prompt opened `<|start|>assistant to=self<|message|>`.
    RecipientReasoning,
    /// Prompt opened `<|start|>assistant to=<tool><|message|>`.
    RecipientTool,
}

/// Resolved tool-call wire format supported by [`StreamingOutputParser`] (H7 + `#1205`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedToolFormat {
    XmlFunctionCall,
    ArgumentTags,
    JsonToolCall,
    CallBlock,
    Dsml,
    /// `<atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke>` (`kind == 7`).
    Atem,
    TmlJson,
    /// Bracketed `[TOOL_CALLS]` / `[CALL_ID]` / `[ARGS]` delimited JSON format (`kind == 9`).
    DelimitedArgsJson,
    /// Tagged `<|tool_call>call:NAME{...}<tool_call|>` brace format (`kind == 10`).
    TaggedCallBrace,
}

/// True when `contract` uses TMLv0 control-token framing (either `TmlJson` tools or
/// `ContentHeaders` reasoning, covering both legacy and updated TMLv0 cores).
pub fn is_tml_contract(contract: &FrontendContract) -> bool {
    let tool_tml = contract
        .tools
        .as_ref()
        .and_then(|t| ToolParserKind::try_from(t.kind).ok())
        == Some(ToolParserKind::TmlJson);
    let reason_tml = contract
        .reasoning
        .as_ref()
        .and_then(|r| ReasoningParserKind::try_from(r.kind).ok())
        == Some(ReasoningParserKind::ContentHeaders);
    tool_tml || reason_tml
}

/// True when `contract` uses `RecipientHeaders` (`ReasoningParserKind::RecipientHeaders == 5`)
/// framing (`<|start|>assistant [to=<recipient>]<|message|>...<|eom|>` / `<|eot|>`).
pub fn is_recipient_headers_contract(contract: &FrontendContract) -> bool {
    contract
        .reasoning
        .as_ref()
        .and_then(|r| ReasoningParserKind::try_from(r.kind).ok())
        == Some(ReasoningParserKind::RecipientHeaders)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedRecipientHeader {
    is_assistant: bool,
    recipient: Option<String>,
}

fn parse_recipient_header(header: &str, assume_assistant: bool) -> ParsedRecipientHeader {
    let trimmed = header.trim();
    if trimmed.is_empty() {
        return ParsedRecipientHeader {
            is_assistant: assume_assistant,
            recipient: None,
        };
    }
    let mut tokens = trimmed.split_whitespace();
    let Some(first) = tokens.next() else {
        return ParsedRecipientHeader {
            is_assistant: assume_assistant,
            recipient: None,
        };
    };

    let mut is_assistant = assume_assistant;
    let mut recipient: Option<String> = None;

    if let Some(rec) = first.strip_prefix("to=") {
        if !rec.is_empty() {
            recipient = Some(rec.to_string());
        }
        is_assistant = true;
    } else if first == "assistant" {
        is_assistant = true;
    } else if matches!(first, "user" | "system" | "developer" | "tool" | "ipython") {
        is_assistant = false;
    }

    for tok in tokens {
        if let Some(rec) = tok.strip_prefix("to=") {
            if !rec.is_empty() {
                recipient = Some(rec.to_string());
            }
        }
    }

    ParsedRecipientHeader {
        is_assistant,
        recipient,
    }
}

/// Detect the active tool recipient name if `rendered_text` ends inside a prompt-opened
/// `<|start|>assistant to=<recipient><|message|>` tool frame.
pub fn detect_recipient_start_name(
    contract: Option<&FrontendContract>,
    rendered_text: &str,
) -> Option<String> {
    let fc = contract?;
    if !is_recipient_headers_contract(fc) {
        return None;
    }
    let start_pos = rendered_text.rfind(RH_START)?;
    let after_start = &rendered_text[start_pos + RH_START.len()..];
    if after_start.contains(RH_EOM)
        || after_start.contains(RH_EOT)
        || after_start.contains(RH_END_OF_TEXT)
    {
        return None;
    }
    if let Some(r) = &fc.reasoning {
        if r.terminal_markers
            .iter()
            .any(|m| !m.is_empty() && after_start.contains(m.as_str()))
        {
            return None;
        }
    }
    let msg_pos = after_start.find(RH_MESSAGE)?;
    let parsed = parse_recipient_header(&after_start[..msg_pos], false);
    if !parsed.is_assistant {
        return None;
    }
    match parsed.recipient.as_deref() {
        None | Some("") | Some("user") | Some("self") => None,
        Some(other) => Some(other.to_string()),
    }
}

fn tml_start_for_marker(marker: &str) -> OutputStart {
    match marker {
        TML_MODEL => OutputStart::TmlHeader,
        TML_USER | TML_SYSTEM | TML_TOOL => OutputStart::TmlNonModelHeader,
        TML_THINK => OutputStart::TmlReasoning,
        TML_JSON_CALL => OutputStart::TmlTool,
        TML_TEXT | TML_TEXT_CALL | TML_TOOL_ERROR | TML_XML | TML_IMAGE => OutputStart::TmlContent,
        _ => OutputStart::TmlFrame,
    }
}

/// Detect the initial output parser state from the rendered chat prompt and its token IDs.
///
/// - For TMLv0 contracts (`ToolParserKind::TmlJson` or `ReasoningParserKind::ContentHeaders`),
///   scans `prompt_tokens` backward for the last TML control token (falling back to rendered
///   text markers when the tokenizer has no single-token TML control IDs).
/// - For tagged reasoning contracts (e.g., `<think>` / `</think>`), locates the last `assistant_marker`,
///   advances past any later `message_end_markers`, and returns [`OutputStart::Reasoning`] if
///   `reasoning.open` appears after it with no subsequent `reasoning.close`.
pub fn detect_output_start(
    contract: Option<&FrontendContract>,
    rendered_text: &str,
    prompt_tokens: &[u32],
    tokenizer: &NativeTokenizer,
) -> OutputStart {
    let Some(fc) = contract else {
        return OutputStart::Content;
    };

    if is_tml_contract(fc) {
        let mut controls: Vec<(u32, &'static str)> = Vec::new();
        for &marker in &TML_CONTROL_MARKERS {
            if let Some(id) = tokenizer.single_token_id(marker) {
                controls.push((id, marker));
            }
        }
        if !controls.is_empty() {
            for &tok in prompt_tokens.iter().rev() {
                if let Some(&(_, marker)) = controls.iter().find(|&&(id, _)| id == tok) {
                    return tml_start_for_marker(marker);
                }
            }
            return OutputStart::TmlFrame;
        }
        // Fallback for synthetic tokenizers where TML markers are multi-token.
        let last_marker = TML_CONTROL_MARKERS
            .iter()
            .filter_map(|&m| rendered_text.rfind(m).map(|pos| (pos, m)))
            .max_by_key(|&(pos, _)| pos)
            .map(|(_, m)| m);
        return last_marker.map_or(OutputStart::TmlFrame, tml_start_for_marker);
    }

    if is_recipient_headers_contract(fc) {
        let Some(start_pos) = rendered_text.rfind(RH_START) else {
            return OutputStart::RecipientFrame;
        };
        let after_start = &rendered_text[start_pos + RH_START.len()..];
        let mut frame_closed = after_start.contains(RH_EOM)
            || after_start.contains(RH_EOT)
            || after_start.contains(RH_END_OF_TEXT);
        if !frame_closed {
            if let Some(r) = &fc.reasoning {
                frame_closed = r
                    .terminal_markers
                    .iter()
                    .any(|m| !m.is_empty() && after_start.contains(m.as_str()));
            }
        }
        if frame_closed {
            return OutputStart::RecipientFrame;
        }
        let Some(msg_pos) = after_start.find(RH_MESSAGE) else {
            let parsed = parse_recipient_header(after_start, false);
            return if parsed.is_assistant {
                OutputStart::RecipientHeader
            } else {
                OutputStart::RecipientFrame
            };
        };
        let parsed = parse_recipient_header(&after_start[..msg_pos], false);
        if !parsed.is_assistant {
            return OutputStart::RecipientFrame;
        }
        return match parsed.recipient.as_deref() {
            None | Some("") | Some("user") => OutputStart::RecipientContent,
            Some("self") => OutputStart::RecipientReasoning,
            Some(_) => OutputStart::RecipientTool,
        };
    }

    if let Some(r) = &fc.reasoning {
        let kind = ReasoningParserKind::try_from(r.kind).unwrap_or(ReasoningParserKind::Unspecified);
        if kind != ReasoningParserKind::Unspecified {
            let open = if r.open.is_empty() {
                "<think>"
            } else {
                r.open.as_str()
            };
            let close = if r.close.is_empty() {
                "</think>"
            } else {
                r.close.as_str()
            };

            let body_start = if fc.assistant_marker.is_empty() {
                0
            } else if let Some(pos) = rendered_text.rfind(&fc.assistant_marker) {
                pos + fc.assistant_marker.len()
            } else {
                return OutputStart::Content;
            };

            let from = fc
                .message_end_markers
                .iter()
                .filter_map(|end| {
                    if end.is_empty() {
                        None
                    } else {
                        rendered_text[body_start..]
                            .rfind(end)
                            .map(|pos| body_start + pos + end.len())
                    }
                })
                .max()
                .unwrap_or(body_start);

            let tail = &rendered_text[from..];
            if let Some(open_pos) = tail.rfind(open) {
                let closed_after = tail
                    .rfind(close)
                    .is_some_and(|close_pos| close_pos > open_pos);
                if !closed_after {
                    return OutputStart::Reasoning;
                }
            }
        }
    }

    OutputStart::Content
}

/// Validated stop-sequence configuration attached to a request.
#[derive(Debug, Clone, Default)]
pub struct StopConfig {
    pub token_stops: Vec<Vec<u32>>,
    pub string_stops: Vec<String>,
}

impl StopConfig {
    pub fn new(token_stops: Vec<Vec<u32>>, string_stops: Vec<String>) -> Result<Self, ForgeError> {
        if token_stops.len() > MAX_TOKEN_STOP_SEQUENCES {
            return Err(ForgeError::InvalidRequest(format!(
                "too many token stop sequences ({} > {MAX_TOKEN_STOP_SEQUENCES})",
                token_stops.len()
            )));
        }
        for (i, seq) in token_stops.iter().enumerate() {
            if seq.is_empty() || seq.len() > MAX_TOKEN_STOP_LEN {
                return Err(ForgeError::InvalidRequest(format!(
                    "token stop sequence {i} length {} must be in 1..={MAX_TOKEN_STOP_LEN}",
                    seq.len()
                )));
            }
        }
        if string_stops.len() > MAX_STRING_STOPS {
            return Err(ForgeError::InvalidRequest(format!(
                "too many string stop sequences ({} > {MAX_STRING_STOPS})",
                string_stops.len()
            )));
        }
        let mut total_bytes = 0usize;
        for s in &string_stops {
            if s.is_empty() {
                return Err(ForgeError::InvalidRequest(
                    "empty string stop sequence is not allowed".to_string(),
                ));
            }
            total_bytes += s.len();
        }
        if total_bytes > MAX_STRING_STOPS_TOTAL_BYTES {
            return Err(ForgeError::InvalidRequest(format!(
                "string stop sequences total {total_bytes} bytes exceeds {MAX_STRING_STOPS_TOTAL_BYTES} B"
            )));
        }
        Ok(Self {
            token_stops,
            string_stops,
        })
    }

    pub fn has_stops(&self) -> bool {
        !self.token_stops.is_empty() || !self.string_stops.is_empty()
    }
}

/// Parsed tool call emitted when a complete tool envelope closes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Output delta emitted by [`StreamingOutputParser::push_token`] without retraction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParserDelta {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub matched_stop: bool,
    pub matched_stop_text: Option<String>,
}

impl ParserDelta {
    pub fn has_visible_output(&self) -> bool {
        !self.content.is_empty() || !self.reasoning.is_empty() || !self.tool_calls.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Verbatim,
    Content,
    Reasoning,
    Tool,
    Tml,
    RecipientHeaders,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RecipientChannel {
    Content,
    Reasoning,
    Tool,
    Skip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RecipientMode {
    Frame,
    Header { assume_assistant: bool },
    Body { channel: RecipientChannel },
    Closed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TmlBodyKind {
    Text,
    Thinking,
    Call,
    Visible,
}

fn tml_body_kind(marker: &str) -> Option<TmlBodyKind> {
    match marker {
        TML_TEXT => Some(TmlBodyKind::Text),
        TML_THINK => Some(TmlBodyKind::Thinking),
        TML_JSON_CALL => Some(TmlBodyKind::Call),
        TML_TEXT_CALL | TML_TOOL_ERROR | TML_XML | TML_IMAGE => Some(TmlBodyKind::Visible),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TmlMode {
    Frame,
    Skip,
    Unframed,
    Header { model: bool },
    Body { kind: TmlBodyKind, model: bool },
    Closed,
}

/// Retraction-free byte-level streaming parser.
#[derive(Debug, Clone)]
pub struct StreamingOutputParser {
    mode: ParserMode,
    reasoning_open: Option<String>,
    reasoning_close: Option<String>,
    reasoning_open_id: Option<u32>,
    reasoning_close_id: Option<u32>,
    reasoning_terminal_token_ids: Vec<u32>,
    reasoning_terminal_text_markers: Vec<String>,
    reasoning_wrapping_newlines: usize,
    trim_leading_newlines: usize,
    tool_format: Option<ResolvedToolFormat>,
    tool_open: Option<String>,
    tool_close: Option<String>,
    tool_block_open: Option<String>,
    tool_block_close: Option<String>,
    tool_key_open: Option<String>,
    tool_key_close: Option<String>,
    tool_value_open: Option<String>,
    tool_value_close: Option<String>,
    in_tool_block: bool,
    disable_tool_parsing: bool,
    // Thinking token budget (`#1264`)
    thinking_token_budget: Option<usize>,
    reasoning_tokens_emitted: usize,
    thinking_budget_exhausted: bool,
    /// Prefix bytes of `text_pending` that arrived during in-budget reasoning tokens and
    /// were only held back as potential marker/stop prefixes before budget was exceeded.
    reasoning_in_budget_pending: usize,
    // TMLv0 state
    tml_mode: TmlMode,
    tml_control_tokens: Vec<(u32, &'static str)>,
    tml_header_buf: String,
    tml_header_name: Option<String>,
    // RecipientHeaders state
    rh_mode: RecipientMode,
    rh_control_tokens: Vec<(u32, String)>,
    rh_text_markers: Vec<String>,
    rh_terminal_markers: Vec<String>,
    rh_header_buf: String,
    active_recipient: Option<String>,
    rh_inline_atem: bool,
    atem_in_call_wrapper: bool,
    /// Optional registered tool names for exact > `#1291` doubled > `#1313` bare-recipient suffix resolution.
    registered_tool_names: Vec<String>,
    // Shared buffering & stop config
    stops: StopConfig,
    /// Trailing incomplete UTF-8 byte sequence (0..=3 bytes) awaiting completion.
    utf8_pending: Vec<u8>,
    /// Valid UTF-8 text buffered for marker / stop matching (`partial_marker` holdback).
    text_pending: String,
    /// Recent token ring for token-ID stop sequence matching.
    recent_tokens: Vec<u32>,
    /// Current in-progress tool envelope buffer.
    tool_buf: String,
    total_tool_bytes: usize,
    tool_call_count: usize,
    stopped: bool,
}

impl StreamingOutputParser {
    /// Construct a streaming parser configured from the core's [`FrontendContract`],
    /// initial [`OutputStart`] detected from the prompt tail, and optional [`NativeTokenizer`]
    /// for single-token delimiter gating.
    pub fn from_contract(
        contract: Option<&FrontendContract>,
        verbatim: bool,
        stops: StopConfig,
        initial_start: OutputStart,
        tokenizer: Option<&NativeTokenizer>,
    ) -> Self {
        let mut reasoning_open = None;
        let mut reasoning_close = None;
        let mut reasoning_open_id = None;
        let mut reasoning_close_id = None;
        let mut reasoning_terminal_token_ids = Vec::new();
        let mut reasoning_terminal_text_markers = Vec::new();
        let mut reasoning_wrapping_newlines = 0usize;
        let mut tool_format = None;
        let mut tool_open = None;
        let mut tool_close = None;
        let mut tool_block_open = None;
        let mut tool_block_close = None;
        let mut tool_key_open = None;
        let mut tool_key_close = None;
        let mut tool_value_open = None;
        let mut tool_value_close = None;
        let mut tml_control_tokens = Vec::new();

        let is_tml_start = matches!(
            initial_start,
            OutputStart::TmlFrame
                | OutputStart::TmlHeader
                | OutputStart::TmlNonModelHeader
                | OutputStart::TmlContent
                | OutputStart::TmlReasoning
                | OutputStart::TmlTool
        );
        let use_tml = !verbatim
            && (is_tml_start || contract.is_some_and(is_tml_contract));

        if use_tml {
            if let Some(tok) = tokenizer {
                for &marker in &TML_CONTROL_MARKERS {
                    if let Some(id) = tok.single_token_id(marker) {
                        tml_control_tokens.push((id, marker));
                    }
                }
            }
            let tml_mode = match initial_start {
                OutputStart::TmlFrame | OutputStart::RecipientFrame => TmlMode::Frame,
                OutputStart::TmlHeader | OutputStart::RecipientHeader => {
                    TmlMode::Header { model: true }
                }
                OutputStart::TmlNonModelHeader => TmlMode::Header { model: false },
                OutputStart::TmlContent | OutputStart::Content | OutputStart::RecipientContent => {
                    TmlMode::Body {
                        kind: TmlBodyKind::Text,
                        model: true,
                    }
                }
                OutputStart::TmlReasoning
                | OutputStart::Reasoning
                | OutputStart::RecipientReasoning => TmlMode::Body {
                    kind: TmlBodyKind::Thinking,
                    model: true,
                },
                OutputStart::TmlTool | OutputStart::RecipientTool => TmlMode::Body {
                    kind: TmlBodyKind::Call,
                    model: true,
                },
            };
            return Self {
                mode: ParserMode::Tml,
                reasoning_open: None,
                reasoning_close: None,
                reasoning_open_id: None,
                reasoning_close_id: None,
                reasoning_terminal_token_ids: Vec::new(),
                reasoning_terminal_text_markers: Vec::new(),
                reasoning_wrapping_newlines: 0,
                trim_leading_newlines: 0,
                tool_format: Some(ResolvedToolFormat::TmlJson),
                tool_open: None,
                tool_close: None,
                tool_block_open: None,
                tool_block_close: None,
                tool_key_open: None,
                tool_key_close: None,
                tool_value_open: None,
                tool_value_close: None,
                in_tool_block: false,
                disable_tool_parsing: false,
                thinking_token_budget: None,
                reasoning_tokens_emitted: 0,
                thinking_budget_exhausted: false,
                reasoning_in_budget_pending: 0,
                tml_mode,
                tml_control_tokens,
                tml_header_buf: String::new(),
                tml_header_name: None,
                rh_mode: RecipientMode::Frame,
                rh_control_tokens: Vec::new(),
                rh_text_markers: Vec::new(),
                rh_terminal_markers: Vec::new(),
                rh_header_buf: String::new(),
                active_recipient: None,
                rh_inline_atem: false,
                atem_in_call_wrapper: false,
                registered_tool_names: Vec::new(),
                stops,
                utf8_pending: Vec::with_capacity(4),
                text_pending: String::new(),
                recent_tokens: Vec::new(),
                tool_buf: String::new(),
                total_tool_bytes: 0,
                tool_call_count: 0,
                stopped: false,
            };
        }

        let is_rh_start = matches!(
            initial_start,
            OutputStart::RecipientFrame
                | OutputStart::RecipientHeader
                | OutputStart::RecipientContent
                | OutputStart::RecipientReasoning
                | OutputStart::RecipientTool
        );
        let use_rh = !verbatim && (is_rh_start || contract.is_some_and(is_recipient_headers_contract));

        if use_rh {
            let mut rh_terminal_markers =
                vec![RH_EOT.to_string(), RH_END_OF_TEXT.to_string()];
            if let Some(r) = contract.and_then(|fc| fc.reasoning.as_ref()) {
                reasoning_wrapping_newlines = r.wrapping_newlines as usize;
                for tm in &r.terminal_markers {
                    if !tm.is_empty()
                        && tm != RH_EOM
                        && tm != RH_START
                        && tm != RH_MESSAGE
                        && !rh_terminal_markers.iter().any(|x| x == tm)
                    {
                        rh_terminal_markers.push(tm.clone());
                    }
                }
            }
            let mut all_markers = vec![
                RH_START.to_string(),
                RH_MESSAGE.to_string(),
                RH_EOM.to_string(),
            ];
            for tm in &rh_terminal_markers {
                if !all_markers.iter().any(|x| x == tm) {
                    all_markers.push(tm.clone());
                }
            }
            let mut rh_control_tokens = Vec::new();
            let mut rh_text_markers = Vec::new();
            for m in all_markers {
                if let Some(id) = tokenizer.and_then(|tok| tok.single_token_id(&m)) {
                    rh_control_tokens.push((id, m));
                } else {
                    rh_text_markers.push(m);
                }
            }
            let rh_tool_format = contract
                .and_then(|fc| fc.tools.as_ref())
                .and_then(|t| ToolParserKind::try_from(t.kind).ok())
                .map(|kind| match kind {
                    ToolParserKind::Atem => ResolvedToolFormat::Atem,
                    ToolParserKind::Dsml => ResolvedToolFormat::Dsml,
                    ToolParserKind::XmlFunctionCall => ResolvedToolFormat::XmlFunctionCall,
                    ToolParserKind::ArgumentTags => ResolvedToolFormat::ArgumentTags,
                    ToolParserKind::CallBlock => ResolvedToolFormat::CallBlock,
                    ToolParserKind::DelimitedArgsJson => ResolvedToolFormat::DelimitedArgsJson,
                    ToolParserKind::TaggedCallBrace => ResolvedToolFormat::TaggedCallBrace,
                    _ => ResolvedToolFormat::Atem,
                })
                .or(Some(ResolvedToolFormat::Atem));
            let rh_mode = match initial_start {
                OutputStart::RecipientFrame => RecipientMode::Frame,
                OutputStart::RecipientHeader => RecipientMode::Header {
                    assume_assistant: true,
                },
                OutputStart::RecipientReasoning | OutputStart::Reasoning => RecipientMode::Body {
                    channel: RecipientChannel::Reasoning,
                },
                OutputStart::RecipientTool => RecipientMode::Body {
                    channel: RecipientChannel::Tool,
                },
                _ => RecipientMode::Body {
                    channel: RecipientChannel::Content,
                },
            };
            let trim_leading = if matches!(rh_mode, RecipientMode::Body { .. }) {
                reasoning_wrapping_newlines
            } else {
                0
            };
            return Self {
                mode: ParserMode::RecipientHeaders,
                reasoning_open: None,
                reasoning_close: None,
                reasoning_open_id: None,
                reasoning_close_id: None,
                reasoning_terminal_token_ids: Vec::new(),
                reasoning_terminal_text_markers: Vec::new(),
                reasoning_wrapping_newlines,
                trim_leading_newlines: trim_leading,
                tool_format: rh_tool_format,
                tool_open: None,
                tool_close: None,
                tool_block_open: None,
                tool_block_close: None,
                tool_key_open: None,
                tool_key_close: None,
                tool_value_open: None,
                tool_value_close: None,
                in_tool_block: false,
                disable_tool_parsing: false,
                thinking_token_budget: None,
                reasoning_tokens_emitted: 0,
                thinking_budget_exhausted: false,
                reasoning_in_budget_pending: 0,
                tml_mode: TmlMode::Frame,
                tml_control_tokens: Vec::new(),
                tml_header_buf: String::new(),
                tml_header_name: None,
                rh_mode,
                rh_control_tokens,
                rh_text_markers,
                rh_terminal_markers,
                rh_header_buf: String::new(),
                active_recipient: None,
                rh_inline_atem: false,
                atem_in_call_wrapper: false,
                registered_tool_names: Vec::new(),
                stops,
                utf8_pending: Vec::with_capacity(4),
                text_pending: String::new(),
                recent_tokens: Vec::new(),
                tool_buf: String::new(),
                total_tool_bytes: 0,
                tool_call_count: 0,
                stopped: false,
            };
        }

        if !verbatim {
            if let Some(fc) = contract {
                if let Some(r) = &fc.reasoning {
                    let kind = ReasoningParserKind::try_from(r.kind)
                        .unwrap_or(ReasoningParserKind::Unspecified);
                    if kind != ReasoningParserKind::Unspecified {
                        let open = if r.open.is_empty() {
                            "<think>".to_string()
                        } else {
                            r.open.clone()
                        };
                        let close = if r.close.is_empty() {
                            "</think>".to_string()
                        } else {
                            r.close.clone()
                        };
                        if let Some(tok) = tokenizer {
                            reasoning_open_id = tok.single_token_id(&open);
                            reasoning_close_id = tok.single_token_id(&close);
                        }
                        for tm in &r.terminal_markers {
                            if tm.is_empty() {
                                continue;
                            }
                            if let Some(id) = tokenizer.and_then(|tok| tok.single_token_id(tm)) {
                                if !reasoning_terminal_token_ids.contains(&id) {
                                    reasoning_terminal_token_ids.push(id);
                                }
                            } else if !reasoning_terminal_text_markers.iter().any(|x| x == tm) {
                                reasoning_terminal_text_markers.push(tm.clone());
                            }
                        }
                        reasoning_wrapping_newlines = r.wrapping_newlines as usize;
                        reasoning_open = Some(open);
                        reasoning_close = Some(close);
                    }
                }
                if let Some(t) = &fc.tools {
                    let resolved = match ToolParserKind::try_from(t.kind).ok() {
                        Some(ToolParserKind::XmlFunctionCall) => {
                            Some(ResolvedToolFormat::XmlFunctionCall)
                        }
                        Some(ToolParserKind::ArgumentTags) => {
                            Some(ResolvedToolFormat::ArgumentTags)
                        }
                        Some(ToolParserKind::Dsml) => Some(ResolvedToolFormat::Dsml),
                        Some(ToolParserKind::Atem) => Some(ResolvedToolFormat::Atem),
                        Some(ToolParserKind::CallBlock) => Some(ResolvedToolFormat::CallBlock),
                        Some(ToolParserKind::TmlJson) => Some(ResolvedToolFormat::TmlJson),
                        Some(ToolParserKind::DelimitedArgsJson) => {
                            Some(ResolvedToolFormat::DelimitedArgsJson)
                        }
                        Some(ToolParserKind::TaggedCallBrace) => {
                            Some(ResolvedToolFormat::TaggedCallBrace)
                        }
                        Some(ToolParserKind::Xtml | ToolParserKind::MinimaxXml) => {
                            Some(ResolvedToolFormat::JsonToolCall)
                        }
                        Some(ToolParserKind::Unspecified) | None => None,
                    };
                    if let Some(fmt) = resolved {
                        tool_format = Some(fmt);
                        let (open, close): (&str, Option<&str>) = match fmt {
                            ResolvedToolFormat::CallBlock => ("<call>", Some("</call>")),
                            // H7: match `<dsml:invoke ...>` with attributes!
                            ResolvedToolFormat::Dsml => ("<dsml:invoke", Some("</dsml:invoke>")),
                            ResolvedToolFormat::Atem => (ATEM_INVOKE_OPEN, Some(ATEM_INVOKE_CLOSE)),
                            ResolvedToolFormat::DelimitedArgsJson => ("[TOOL_CALLS]", None),
                            ResolvedToolFormat::TaggedCallBrace => {
                                ("<|tool_call>", Some("<tool_call|>"))
                            }
                            _ => ("<tool_call>", Some("</tool_call>")),
                        };
                        tool_open = Some(if !t.call_open.is_empty() {
                            t.call_open.clone()
                        } else {
                            open.to_string()
                        });
                        tool_close = if !t.call_close.is_empty() {
                            Some(t.call_close.clone())
                        } else {
                            close.map(str::to_string)
                        };
                        if !t.block_open.is_empty() && !t.block_close.is_empty() {
                            tool_block_open = Some(t.block_open.clone());
                            tool_block_close = Some(t.block_close.clone());
                        }
                        if !t.key_open.is_empty() && !t.key_close.is_empty() {
                            tool_key_open = Some(t.key_open.clone());
                            tool_key_close = Some(t.key_close.clone());
                        }
                        if !t.value_open.is_empty() && !t.value_close.is_empty() {
                            tool_value_open = Some(t.value_open.clone());
                            tool_value_close = Some(t.value_close.clone());
                        }
                    }
                }
            }
        }

        let (mode, trim_leading_newlines) = if verbatim {
            (ParserMode::Verbatim, 0)
        } else if initial_start == OutputStart::Reasoning && reasoning_close.is_some() {
            (ParserMode::Reasoning, reasoning_wrapping_newlines)
        } else {
            (ParserMode::Content, 0)
        };

        Self {
            mode,
            reasoning_open,
            reasoning_close,
            reasoning_open_id,
            reasoning_close_id,
            reasoning_terminal_token_ids,
            reasoning_terminal_text_markers,
            reasoning_wrapping_newlines,
            trim_leading_newlines,
            tool_format,
            tool_open,
            tool_close,
            tool_block_open,
            tool_block_close,
            tool_key_open,
            tool_key_close,
            tool_value_open,
            tool_value_close,
            in_tool_block: false,
            disable_tool_parsing: false,
            thinking_token_budget: None,
            reasoning_tokens_emitted: 0,
            thinking_budget_exhausted: false,
            reasoning_in_budget_pending: 0,
            tml_mode: TmlMode::Frame,
            tml_control_tokens,
            tml_header_buf: String::new(),
            tml_header_name: None,
            rh_mode: RecipientMode::Frame,
            rh_control_tokens: Vec::new(),
            rh_text_markers: Vec::new(),
            rh_terminal_markers: Vec::new(),
            rh_header_buf: String::new(),
            active_recipient: None,
            rh_inline_atem: false,
            atem_in_call_wrapper: false,
            registered_tool_names: Vec::new(),
            stops,
            utf8_pending: Vec::with_capacity(4),
            text_pending: String::new(),
            recent_tokens: Vec::new(),
            tool_buf: String::new(),
            total_tool_bytes: 0,
            tool_call_count: 0,
            stopped: false,
        }
    }

    /// Configure an explicit reasoning token cap (`#1264`), enforced even when the template
    /// begins in `OutputStart::Content` and the model emits `<think>`/`[THINK]` dynamically.
    pub fn with_thinking_token_budget(mut self, budget: Option<usize>) -> Self {
        self.thinking_token_budget = budget;
        if budget == Some(0) {
            self.thinking_budget_exhausted = true;
        }
        self
    }

    /// Suppress all tool-call tag parsing (e.g. when `tool_choice == "none"`),
    /// emitting any tool markup verbatim as regular content.
    pub fn with_tool_parsing_disabled(mut self, disabled: bool) -> Self {
        self.disable_tool_parsing = disabled;
        if disabled {
            self.tool_format = None;
            self.tool_open = None;
            self.tool_close = None;
            self.tool_block_open = None;
            self.tool_block_close = None;
            self.tool_key_open = None;
            self.tool_key_close = None;
            self.tool_value_open = None;
            self.tool_value_close = None;
            self.in_tool_block = false;
        }
        self
    }

    /// Provide registered tool names from the active request schema so wire-format
    /// tool-name normalizers (exact match > doubled bare-tool `#1291` > bare-recipient
    /// method suffix `#1313`) resolve accurately.
    pub fn with_registered_tool_names(mut self, names: Vec<String>) -> Self {
        self.registered_tool_names = names;
        self
    }

    /// Resolve an already-normalized emitted tool name against the declared tool names
    /// without guessing on ambiguous namespaced matches (`#1384`).
    fn resolve_emitted_tool_name(&self, emitted: &str) -> String {
        if self.registered_tool_names.is_empty() {
            return emitted.to_string();
        }
        resolve_registered_tool_name(emitted, &self.registered_tool_names)
            .unwrap_or_else(|| emitted.to_string())
    }

    fn resolve_tool_calls(&self, calls: &mut [ParsedToolCall]) {
        for call in calls {
            call.name = self.resolve_emitted_tool_name(&call.name);
        }
    }

    /// Seed the initial `active_recipient` when the prompt itself opened a
    /// `RecipientHeaders` tool frame (`<|start|>assistant to=<recipient><|message|>`).
    pub fn with_active_recipient(mut self, recipient: Option<String>) -> Self {
        self.active_recipient = recipient;
        self
    }

    /// Override the resolved tool format directly (useful for delimited / tagged brace format tests).
    pub fn with_tool_format(mut self, fmt: ResolvedToolFormat) -> Self {
        self.tool_format = Some(fmt);
        let (open, close): (&str, Option<&str>) = match fmt {
            ResolvedToolFormat::CallBlock => ("<call>", Some("</call>")),
            ResolvedToolFormat::Dsml => ("<dsml:invoke", Some("</dsml:invoke>")),
            ResolvedToolFormat::Atem => (ATEM_INVOKE_OPEN, Some(ATEM_INVOKE_CLOSE)),
            ResolvedToolFormat::DelimitedArgsJson => ("[TOOL_CALLS]", None),
            ResolvedToolFormat::TaggedCallBrace => ("<|tool_call>", Some("<tool_call|>")),
            _ => ("<tool_call>", Some("</tool_call>")),
        };
        self.tool_open = Some(open.to_string());
        self.tool_close = close.map(str::to_string);
        self
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn in_reasoning_mode(&self) -> bool {
        self.mode == ParserMode::Reasoning
            || matches!(
                self.tml_mode,
                TmlMode::Body {
                    kind: TmlBodyKind::Thinking,
                    model: true
                }
            )
            || (self.mode == ParserMode::RecipientHeaders
                && matches!(
                    self.rh_mode,
                    RecipientMode::Body {
                        channel: RecipientChannel::Reasoning
                    }
                ))
    }

    pub fn reasoning_tokens_emitted(&self) -> usize {
        self.reasoning_tokens_emitted
    }

    pub fn thinking_budget_exhausted(&self) -> bool {
        self.thinking_budget_exhausted
    }

    fn note_reasoning_token(&mut self) {
        if let Some(budget) = self.thinking_token_budget {
            if self.reasoning_tokens_emitted >= budget {
                self.thinking_budget_exhausted = true;
            } else {
                self.reasoning_tokens_emitted += 1;
                if self.reasoning_tokens_emitted >= budget {
                    self.thinking_budget_exhausted = true;
                }
            }
        } else {
            self.reasoning_tokens_emitted += 1;
        }
    }

    fn charge_active_reasoning_token(&mut self) {
        if let Some(budget) = self.thinking_token_budget {
            if self.reasoning_tokens_emitted >= budget {
                if budget > 0 && self.reasoning_tokens_emitted == budget {
                    self.reasoning_in_budget_pending = self.text_pending.len();
                }
                self.thinking_budget_exhausted = true;
                self.reasoning_tokens_emitted = self.reasoning_tokens_emitted.saturating_add(1);
            } else {
                self.note_reasoning_token();
            }
        } else {
            self.note_reasoning_token();
        }
    }

    fn post_check_dynamic_reasoning_entry(
        &mut self,
        was_thinking: bool,
        was_already_exhausted: bool,
        delta: &mut ParserDelta,
    ) {
        if was_thinking {
            return;
        }
        let entered_with_text = !delta.reasoning.is_empty()
            || (self.in_reasoning_mode() && !self.text_pending.is_empty());
        if !entered_with_text {
            return;
        }
        if was_already_exhausted {
            self.thinking_budget_exhausted = true;
            self.reasoning_tokens_emitted = self.reasoning_tokens_emitted.saturating_add(1);
            delta.reasoning.clear();
        } else {
            self.note_reasoning_token();
            if self.thinking_token_budget == Some(0) {
                delta.reasoning.clear();
            }
        }
    }

    fn push_reasoning_text(&mut self, delta: &mut ParserDelta, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(budget) = self.thinking_token_budget {
            if budget == 0 {
                self.reasoning_in_budget_pending = 0;
                return;
            }
            if self.thinking_budget_exhausted && self.reasoning_tokens_emitted > budget {
                if self.reasoning_in_budget_pending > 0 {
                    let mut allow = self.reasoning_in_budget_pending.min(text.len());
                    while allow > 0 && !text.is_char_boundary(allow) {
                        allow -= 1;
                    }
                    if allow > 0 {
                        delta.reasoning.push_str(&text[..allow]);
                    }
                    self.reasoning_in_budget_pending =
                        self.reasoning_in_budget_pending.saturating_sub(text.len());
                }
                return;
            }
        }
        self.reasoning_in_budget_pending =
            self.reasoning_in_budget_pending.saturating_sub(text.len());
        delta.reasoning.push_str(text);
    }

    /// Push one generated token (`token_id`, raw `token_bytes`) into the byte-level state machine.
    pub fn push_token(&mut self, token_id: u32, token_bytes: &[u8]) -> Result<ParserDelta, ForgeError> {
        let mut delta = ParserDelta::default();
        if self.stopped {
            return Ok(delta);
        }

        // 1. Check token-ID stop sequences before emitting bytes.
        if !self.stops.token_stops.is_empty() {
            self.recent_tokens.push(token_id);
            let max_stop = self
                .stops
                .token_stops
                .iter()
                .map(Vec::len)
                .max()
                .unwrap_or(0);
            if self.recent_tokens.len() > max_stop {
                let drop_n = self.recent_tokens.len() - max_stop;
                self.recent_tokens.drain(..drop_n);
            }
            for seq in &self.stops.token_stops {
                if self.recent_tokens.ends_with(seq) {
                    // H7: flush held-back UTF-8 & text_pending before stopping on token_stops!
                    self.flush_utf8_lossy_into_pending();
                    if self.mode == ParserMode::Tml {
                        self.drain_tml_pending(&mut delta, true)?;
                    } else if self.mode == ParserMode::RecipientHeaders {
                        self.drain_rh_pending(&mut delta, true)?;
                        self.flush_atem_tool_buf(&mut delta);
                    } else {
                        self.drain_pending(&mut delta, true)?;
                    }
                    self.stopped = true;
                    delta.matched_stop = true;
                    return Ok(delta);
                }
            }
        }

        // 2. TMLv0 streaming state machine.
        if self.mode == ParserMode::Tml {
            let was_thinking = matches!(
                self.tml_mode,
                TmlMode::Body {
                    kind: TmlBodyKind::Thinking,
                    model: true
                }
            );
            let was_already_exhausted = self
                .thinking_token_budget
                .is_some_and(|b| self.reasoning_tokens_emitted >= b);
            let is_tml_ctrl = self
                .tml_control_tokens
                .iter()
                .any(|&(id, _)| id == token_id);
            if was_thinking && !is_tml_ctrl {
                self.charge_active_reasoning_token();
            }
            let mut delta = self.push_token_tml(token_id, token_bytes, delta)?;
            self.post_check_dynamic_reasoning_entry(was_thinking, was_already_exhausted, &mut delta);
            return Ok(delta);
        }

        // 2b. RecipientHeaders (`<|start|>assistant [to=<recipient>]<|message|>...<|eom|>`) state machine.
        if self.mode == ParserMode::RecipientHeaders {
            let was_thinking = matches!(
                self.rh_mode,
                RecipientMode::Body {
                    channel: RecipientChannel::Reasoning
                }
            );
            let was_already_exhausted = self
                .thinking_token_budget
                .is_some_and(|b| self.reasoning_tokens_emitted >= b);
            let is_rh_ctrl = self
                .rh_control_tokens
                .iter()
                .any(|(id, _)| *id == token_id);
            if was_thinking && !is_rh_ctrl {
                self.charge_active_reasoning_token();
            }
            let mut delta = self.push_token_rh(token_id, token_bytes, delta)?;
            self.post_check_dynamic_reasoning_entry(was_thinking, was_already_exhausted, &mut delta);
            return Ok(delta);
        }

        // 3. Single-token reasoning delimiter gating (so subword spellings of `</think>` or
        //    `<think>` inside code/prose never falsely toggle reasoning mode).
        if self.mode == ParserMode::Content && self.reasoning_open_id == Some(token_id) {
            self.flush_utf8_lossy_into_pending();
            self.drain_pending(&mut delta, true)?;
            if !self.stopped {
                self.mode = ParserMode::Reasoning;
                self.trim_leading_newlines = self.reasoning_wrapping_newlines;
                self.reasoning_in_budget_pending = 0;
            }
            return Ok(delta);
        }
        if self.mode == ParserMode::Reasoning && self.reasoning_close_id == Some(token_id) {
            self.flush_utf8_lossy_into_pending();
            if self.reasoning_wrapping_newlines > 0 && self.text_pending.ends_with('\n') {
                self.text_pending.pop();
            }
            self.drain_pending(&mut delta, true)?;
            self.reasoning_in_budget_pending = 0;
            if !self.stopped {
                self.mode = ParserMode::Content;
                self.trim_leading_newlines = self.reasoning_wrapping_newlines;
            }
            return Ok(delta);
        }
        if self.mode == ParserMode::Reasoning
            && self.reasoning_terminal_token_ids.contains(&token_id)
        {
            self.flush_utf8_lossy_into_pending();
            if self.reasoning_wrapping_newlines > 0 && self.text_pending.ends_with('\n') {
                self.text_pending.pop();
            }
            self.drain_pending(&mut delta, true)?;
            self.reasoning_in_budget_pending = 0;
            if self.stopped {
                return Ok(delta);
            }
            self.mode = ParserMode::Content;
            self.trim_leading_newlines = 0;
            // Fall through WITHOUT consuming `token_bytes` so `ParserMode::Content` re-processes
            // the terminal marker (e.g., `[TOOL_CALLS]`) and transitions cleanly to `ParserMode::Tool`.
        }

        let was_in_reasoning = self.mode == ParserMode::Reasoning;
        let was_already_exhausted = self
            .thinking_token_budget
            .is_some_and(|b| self.reasoning_tokens_emitted >= b);
        if was_in_reasoning {
            self.charge_active_reasoning_token();
        }

        // 4. Retraction-free incremental UTF-8 decode: buffer incomplete trailing multi-byte
        //    sequences across token boundaries without emitting U+FFFD!
        self.utf8_pending.extend_from_slice(token_bytes);
        let decoded = drain_valid_utf8_prefix(&mut self.utf8_pending);
        if decoded.is_empty() {
            return Ok(delta);
        }
        self.text_pending.push_str(&decoded);

        // 5. Process state transitions, markers, and string stops.
        self.drain_pending(&mut delta, false)?;
        // `#1264`: if a token opened reasoning dynamically from Content and carried reasoning text
        // in the same token, charge its reasoning token budget too!
        self.post_check_dynamic_reasoning_entry(was_in_reasoning, was_already_exhausted, &mut delta);
        Ok(delta)
    }

    /// Flush any remaining held-back `partial_marker` suffix at end-of-stream (`EOS` / `Length`).
    pub fn finish(&mut self) -> Result<ParserDelta, ForgeError> {
        let mut delta = ParserDelta::default();
        self.flush_utf8_lossy_into_pending();
        if self.mode == ParserMode::Tml {
            self.drain_tml_pending(&mut delta, true)?;
            if let TmlMode::Body {
                kind: TmlBodyKind::Call,
                model: true,
            } = self.tml_mode
            {
                if !self.tool_buf.is_empty() {
                    self.finalize_tml_tool_call(&mut delta);
                }
            }
            self.tml_header_buf.clear();
            self.reasoning_in_budget_pending = 0;
            self.tml_mode = TmlMode::Closed;
            return Ok(delta);
        }
        if self.mode == ParserMode::RecipientHeaders {
            self.drain_rh_pending(&mut delta, true)?;
            if matches!(
                self.rh_mode,
                RecipientMode::Body {
                    channel: RecipientChannel::Tool
                }
            ) || self.rh_inline_atem
            {
                self.flush_atem_tool_buf(&mut delta);
            }
            self.rh_header_buf.clear();
            self.active_recipient = None;
            self.rh_inline_atem = false;
            self.atem_in_call_wrapper = false;
            self.reasoning_in_budget_pending = 0;
            self.rh_mode = RecipientMode::Closed;
            return Ok(delta);
        }
        self.drain_pending(&mut delta, true)?;
        self.reasoning_in_budget_pending = 0;
        Ok(delta)
    }

    fn is_rh_terminal_marker(&self, marker: &str) -> bool {
        self.rh_terminal_markers.iter().any(|m| m == marker)
    }

    fn push_token_rh(
        &mut self,
        token_id: u32,
        token_bytes: &[u8],
        mut delta: ParserDelta,
    ) -> Result<ParserDelta, ForgeError> {
        if self.rh_mode == RecipientMode::Closed {
            self.stopped = true;
            return Ok(delta);
        }

        if let Some(marker) = self
            .rh_control_tokens
            .iter()
            .find(|(id, _)| *id == token_id)
            .map(|(_, m)| m.clone())
        {
            self.flush_utf8_lossy_into_pending();
            self.drain_rh_pending(&mut delta, true)?;
            if self.stopped {
                return Ok(delta);
            }
            self.apply_rh_marker(&marker, &mut delta)?;
            return Ok(delta);
        }

        self.utf8_pending.extend_from_slice(token_bytes);
        let decoded = drain_valid_utf8_prefix(&mut self.utf8_pending);
        if decoded.is_empty() {
            return Ok(delta);
        }
        self.text_pending.push_str(&decoded);
        self.drain_rh_pending(&mut delta, false)?;
        Ok(delta)
    }

    fn apply_rh_marker(
        &mut self,
        marker: &str,
        delta: &mut ParserDelta,
    ) -> Result<(), ForgeError> {
        if self.rh_mode == RecipientMode::Closed {
            self.stopped = true;
            return Ok(());
        }

        // Internal frame boundary (`<|eom|>`): NEVER terminal EOS! Checked BEFORE
        // `is_rh_terminal_marker` for defense-in-depth even if a contract mislists it.
        if marker == RH_EOM {
            if matches!(
                self.rh_mode,
                RecipientMode::Body {
                    channel: RecipientChannel::Tool
                }
            ) || self.rh_inline_atem
            {
                self.flush_atem_tool_buf(delta);
            }
            self.rh_header_buf.clear();
            self.active_recipient = None;
            self.rh_inline_atem = false;
            self.atem_in_call_wrapper = false;
            self.reasoning_in_budget_pending = 0;
            self.rh_mode = RecipientMode::Frame;
            return Ok(());
        }

        // Terminal end-of-turn markers (`<|eot|>`, `<|end_of_text|>`, or configured terminals).
        if self.is_rh_terminal_marker(marker) {
            if matches!(
                self.rh_mode,
                RecipientMode::Body {
                    channel: RecipientChannel::Tool
                }
            ) || self.rh_inline_atem
            {
                self.flush_atem_tool_buf(delta);
            }
            self.rh_header_buf.clear();
            self.active_recipient = None;
            self.rh_inline_atem = false;
            self.atem_in_call_wrapper = false;
            self.reasoning_in_budget_pending = 0;
            self.rh_mode = RecipientMode::Closed;
            self.stopped = true;
            delta.matched_stop = true;
            return Ok(());
        }

        if marker == RH_START {
            if matches!(
                self.rh_mode,
                RecipientMode::Body {
                    channel: RecipientChannel::Tool
                }
            ) || self.rh_inline_atem
            {
                self.flush_atem_tool_buf(delta);
            }
            self.rh_header_buf.clear();
            self.active_recipient = None;
            self.rh_inline_atem = false;
            self.atem_in_call_wrapper = false;
            self.reasoning_in_budget_pending = 0;
            self.rh_mode = RecipientMode::Header {
                assume_assistant: false,
            };
            return Ok(());
        }

        if marker == RH_MESSAGE {
            match self.rh_mode {
                RecipientMode::Header { assume_assistant } => {
                    let raw_hdr = std::mem::take(&mut self.rh_header_buf);
                    let parsed = parse_recipient_header(&raw_hdr, assume_assistant);
                    self.rh_inline_atem = false;
                    if !parsed.is_assistant {
                        self.active_recipient = None;
                        self.rh_mode = RecipientMode::Body {
                            channel: RecipientChannel::Skip,
                        };
                    } else {
                        match parsed.recipient.as_deref() {
                            None | Some("") | Some("user") => {
                                self.active_recipient = None;
                                self.trim_leading_newlines = self.reasoning_wrapping_newlines;
                                self.rh_mode = RecipientMode::Body {
                                    channel: RecipientChannel::Content,
                                };
                            }
                            Some("self") => {
                                self.active_recipient = None;
                                self.trim_leading_newlines = self.reasoning_wrapping_newlines;
                                self.rh_mode = RecipientMode::Body {
                                    channel: RecipientChannel::Reasoning,
                                };
                            }
                            Some(rec) => {
                                self.active_recipient = Some(rec.to_string());
                                self.tool_buf.clear();
                                self.rh_mode = RecipientMode::Body {
                                    channel: RecipientChannel::Tool,
                                };
                            }
                        }
                    }
                }
                RecipientMode::Frame => {
                    self.active_recipient = None;
                    self.trim_leading_newlines = self.reasoning_wrapping_newlines;
                    self.rh_mode = RecipientMode::Body {
                        channel: RecipientChannel::Content,
                    };
                }
                RecipientMode::Body { .. } | RecipientMode::Closed => {}
            }
            return Ok(());
        }

        Ok(())
    }

    /// Emit a slice of decoded text according to the current `RecipientMode`.
    /// Never mutates `self.text_pending`: if exiting inline ATEM leaves trailing text in the
    /// same slice, returns `Ok(Some(remainder))` for the caller (`drain_rh_pending`) to re-queue
    /// before consuming any subsequent control marker.
    fn emit_rh_text_for_mode(
        &mut self,
        text: &str,
        delta: &mut ParserDelta,
    ) -> Result<Option<String>, ForgeError> {
        if text.is_empty() {
            return Ok(None);
        }
        match self.rh_mode {
            RecipientMode::Closed => {}
            RecipientMode::Frame => {
                // Ignore inter-frame whitespace (e.g. `\n` between `<|eom|>` and `<|start|>`).
                let trimmed = text.trim_start();
                if !trimmed.is_empty() {
                    self.rh_mode = RecipientMode::Body {
                        channel: RecipientChannel::Content,
                    };
                    delta.content.push_str(trimmed);
                }
            }
            RecipientMode::Header { .. } => {
                if self.rh_header_buf.len() + text.len() > MAX_TOOL_ENVELOPE_BYTES {
                    return Err(ForgeError::Frontend(format!(
                        "recipient header exceeds 1 MiB limit ({MAX_TOOL_ENVELOPE_BYTES} B)"
                    )));
                }
                self.rh_header_buf.push_str(text);
            }
            RecipientMode::Body { channel } => match channel {
                RecipientChannel::Skip => {}
                RecipientChannel::Reasoning => {
                    let s = self.consume_leading_newlines_slice(text);
                    self.push_reasoning_text(delta, s);
                }
                RecipientChannel::Content => {
                    let s = self.consume_leading_newlines_slice(text);
                    if self.rh_inline_atem {
                        self.append_tool_bytes(s)?;
                        if self.atem_in_call_wrapper {
                            if let Some((close_pos, close_len)) = find_atem_wrapper_close(&self.tool_buf) {
                                let after_close = close_pos + close_len;
                                let remainder = self.tool_buf[after_close..].to_string();
                                self.tool_buf.truncate(after_close);
                                self.flush_atem_tool_buf(delta);
                                self.rh_inline_atem = false;
                                self.atem_in_call_wrapper = false;
                                if !remainder.is_empty() {
                                    return Ok(Some(remainder));
                                }
                            } else {
                                self.drain_atem_tool_buf(delta);
                            }
                        } else if let Some((_, end, _, _)) = extract_next_atem_invoke(&self.tool_buf) {
                            let remainder = self.tool_buf[end..].to_string();
                            self.tool_buf.truncate(end);
                            self.drain_atem_tool_buf(delta);
                            self.tool_buf.clear();
                            self.rh_inline_atem = false;
                            if !remainder.is_empty() {
                                return Ok(Some(remainder));
                            }
                        }
                    } else {
                        delta.content.push_str(s);
                    }
                }
                RecipientChannel::Tool => {
                    if self.disable_tool_parsing {
                        delta.content.push_str(text);
                    } else {
                        self.append_tool_bytes(text)?;
                        self.drain_atem_tool_buf(delta);
                    }
                }
            },
        }
        Ok(None)
    }

    fn consume_leading_newlines_slice<'a>(&mut self, mut text: &'a str) -> &'a str {
        while self.trim_leading_newlines > 0 && !text.is_empty() {
            if let Some(rest) = text.strip_prefix('\n') {
                text = rest;
                self.trim_leading_newlines -= 1;
                self.reasoning_in_budget_pending =
                    self.reasoning_in_budget_pending.saturating_sub(1);
            } else {
                self.trim_leading_newlines = 0;
            }
        }
        text
    }

    fn drain_rh_pending(
        &mut self,
        delta: &mut ParserDelta,
        eof: bool,
    ) -> Result<(), ForgeError> {
        loop {
            if self.text_pending.is_empty() || self.rh_mode == RecipientMode::Closed {
                if self.rh_mode == RecipientMode::Closed {
                    self.text_pending.clear();
                    self.reasoning_in_budget_pending = 0;
                }
                break;
            }

            let in_tool = !self.disable_tool_parsing
                && (matches!(
                    self.rh_mode,
                    RecipientMode::Body {
                        channel: RecipientChannel::Tool
                    }
                ) || self.rh_inline_atem);

            // Active text markers depend on current RecipientMode.
            let earliest_ctrl: Option<(usize, String)> = self
                .rh_text_markers
                .iter()
                .filter(|m| match self.rh_mode {
                    RecipientMode::Body { .. } => m.as_str() != RH_MESSAGE,
                    RecipientMode::Header { .. } | RecipientMode::Frame => true,
                    RecipientMode::Closed => false,
                })
                .filter_map(|m| self.text_pending.find(m.as_str()).map(|p| (p, m.clone())))
                .min_by_key(|(p, _)| *p);

            // Check inline `<atem:invoke` / `<atem:call` when inside Content body.
            let inline_atem_pos = if !self.disable_tool_parsing
                && self.tool_format == Some(ResolvedToolFormat::Atem)
                && matches!(
                    self.rh_mode,
                    RecipientMode::Body {
                        channel: RecipientChannel::Content
                    }
                )
                && !self.rh_inline_atem
            {
                find_atem_open_in_str(&self.text_pending)
            } else {
                None
            };

            // Check string stops when NOT inside a Tool body (consistent with H7).
            if !in_tool {
                if let Some((stop_pos, stop_len, stop_str)) = self.find_earliest_string_stop() {
                    let ctrl_earlier = earliest_ctrl
                        .as_ref()
                        .is_some_and(|(cp, _)| *cp <= stop_pos);
                    let atem_earlier = inline_atem_pos.is_some_and(|ap| ap <= stop_pos);
                    if !ctrl_earlier && !atem_earlier {
                        let before = self.text_pending[..stop_pos].to_string();
                        self.text_pending.drain(..stop_pos + stop_len);
                        let _ = self.emit_rh_text_for_mode(&before, delta)?;
                        self.reasoning_in_budget_pending = 0;
                        self.stopped = true;
                        delta.matched_stop = true;
                        delta.matched_stop_text = Some(stop_str);
                        return Ok(());
                    }
                }
            }

            // If inline ATEM starts strictly before any control marker in Content body, enter inline ATEM mode.
            if let Some(atem_pos) = inline_atem_pos {
                let ctrl_earlier = earliest_ctrl
                    .as_ref()
                    .is_some_and(|(cp, _)| *cp <= atem_pos);
                if !ctrl_earlier {
                    if atem_pos > 0 {
                        let before: String = self.text_pending.drain(..atem_pos).collect();
                        let _ = self.emit_rh_text_for_mode(&before, delta)?;
                    }
                    self.tool_buf.clear();
                    self.rh_inline_atem = true;
                    self.atem_in_call_wrapper = starts_with_atem_wrapper_open(&self.text_pending);
                    continue;
                }
            }

            if let Some((pos, marker)) = earliest_ctrl {
                if pos > 0 {
                    let before: String = self.text_pending.drain(..pos).collect();
                    if let Some(remainder) = self.emit_rh_text_for_mode(&before, delta)? {
                        // Exiting inline ATEM left trailing text before `marker` (still at byte 0
                        // of `self.text_pending`). Re-queue `remainder` ahead of `marker` so
                        // string stops, subsequent inline ATEM tags, and `marker` itself are
                        // processed cleanly on valid UTF-8 boundaries.
                        self.text_pending.insert_str(0, &remainder);
                        continue;
                    }
                }
                self.text_pending.drain(..marker.len());
                self.reasoning_in_budget_pending =
                    self.reasoning_in_budget_pending.saturating_sub(marker.len());
                self.apply_rh_marker(&marker, delta)?;
                if self.stopped {
                    return Ok(());
                }
                continue;
            }

            let hold = if eof {
                0
            } else {
                let mut h = if in_tool {
                    0
                } else {
                    self.longest_stop_prefix_suffix()
                };
                for m in &self.rh_text_markers {
                    let active = match self.rh_mode {
                        RecipientMode::Body { .. } => m.as_str() != RH_MESSAGE,
                        RecipientMode::Header { .. } | RecipientMode::Frame => true,
                        RecipientMode::Closed => false,
                    };
                    if active {
                        h = h.max(longest_partial_marker_suffix(&self.text_pending, m));
                    }
                }
                if !self.disable_tool_parsing
                    && self.tool_format == Some(ResolvedToolFormat::Atem)
                    && matches!(
                        self.rh_mode,
                        RecipientMode::Body {
                            channel: RecipientChannel::Content
                        }
                    )
                    && !self.rh_inline_atem
                {
                    h = h.max(longest_atem_open_holdback(&self.text_pending));
                }
                h
            };
            let emit_len = self.text_pending.len().saturating_sub(hold);
            if emit_len == 0 {
                break;
            }
            let chunk: String = self.text_pending.drain(..emit_len).collect();
            if let Some(remainder) = self.emit_rh_text_for_mode(&chunk, delta)? {
                self.text_pending.insert_str(0, &remainder);
                continue;
            }
            break;
        }
        Ok(())
    }

    fn drain_atem_tool_buf(&mut self, delta: &mut ParserDelta) {
        while let Some((start, end, raw_name, arguments)) = extract_next_atem_invoke(&self.tool_buf) {
            if start > 0 {
                let prefix = strip_atem_call_wrappers(&self.tool_buf[..start]);
                let trimmed = prefix.trim();
                if !trimmed.is_empty() && !matches!(
                    self.rh_mode,
                    RecipientMode::Body {
                        channel: RecipientChannel::Tool
                    }
                ) {
                    delta.content.push_str(trimmed);
                }
            }
            let normalized_name = normalize_atem_tool_name(
                &raw_name,
                self.active_recipient.as_deref(),
                &self.registered_tool_names,
            );
            let name = self.resolve_emitted_tool_name(&normalized_name);
            let index = self.tool_call_count;
            self.tool_call_count += 1;
            delta.tool_calls.push(ParsedToolCall {
                index,
                id: format!("call_{index}"),
                name,
                arguments,
            });
            self.tool_buf.drain(..end);
        }
    }

    fn flush_atem_tool_buf(&mut self, delta: &mut ParserDelta) {
        if self.tool_buf.is_empty() {
            return;
        }
        if self.disable_tool_parsing {
            let raw = std::mem::take(&mut self.tool_buf);
            delta.content.push_str(&raw);
            return;
        }
        self.drain_atem_tool_buf(delta);
        if self.tool_buf.is_empty() {
            return;
        }
        let rem = std::mem::take(&mut self.tool_buf);
        let stripped = strip_atem_call_wrappers(&rem);
        if !stripped.trim().is_empty() {
            delta.content.push_str(stripped.trim());
        }
    }

    fn flush_utf8_lossy_into_pending(&mut self) {
        if !self.utf8_pending.is_empty() {
            let rem = String::from_utf8_lossy(&self.utf8_pending).into_owned();
            self.utf8_pending.clear();
            self.text_pending.push_str(&rem);
        }
    }

    fn push_token_tml(
        &mut self,
        token_id: u32,
        token_bytes: &[u8],
        mut delta: ParserDelta,
    ) -> Result<ParserDelta, ForgeError> {
        if self.tml_mode == TmlMode::Closed {
            self.stopped = true;
            return Ok(delta);
        }

        // Token-ID gated control markers when single-token IDs are known from tokenizer.
        if let Some(&(_, marker)) = self
            .tml_control_tokens
            .iter()
            .find(|&&(id, _)| id == token_id)
        {
            self.flush_utf8_lossy_into_pending();
            self.drain_tml_pending(&mut delta, true)?;
            if self.stopped {
                return Ok(delta);
            }
            self.apply_tml_marker(marker, &mut delta)?;
            return Ok(delta);
        }

        self.utf8_pending.extend_from_slice(token_bytes);
        let decoded = drain_valid_utf8_prefix(&mut self.utf8_pending);
        if decoded.is_empty() {
            return Ok(delta);
        }
        self.text_pending.push_str(&decoded);
        self.drain_tml_pending(&mut delta, false)?;
        Ok(delta)
    }

    fn apply_tml_marker(
        &mut self,
        marker: &'static str,
        delta: &mut ParserDelta,
    ) -> Result<(), ForgeError> {
        match self.tml_mode {
            TmlMode::Closed => {
                self.stopped = true;
            }
            TmlMode::Frame | TmlMode::Skip | TmlMode::Unframed => {
                self.tml_header_name = None;
                self.tml_header_buf.clear();
                self.tml_mode = match marker {
                    TML_MODEL => TmlMode::Header { model: true },
                    TML_USER | TML_SYSTEM | TML_TOOL => TmlMode::Header { model: false },
                    TML_TURN_END => {
                        self.stopped = true;
                        delta.matched_stop = true;
                        TmlMode::Closed
                    }
                    TML_END => {
                        if self.tml_mode == TmlMode::Unframed {
                            TmlMode::Frame
                        } else {
                            self.tml_mode
                        }
                    }
                    other => match tml_body_kind(other) {
                        Some(kind) => {
                            if kind == TmlBodyKind::Call {
                                self.tool_buf.clear();
                            }
                            TmlMode::Body { kind, model: true }
                        }
                        None => TmlMode::Skip,
                    },
                };
            }
            TmlMode::Header { model } => {
                let header_name = std::mem::take(&mut self.tml_header_buf);
                self.tml_mode = match marker {
                    TML_MODEL => TmlMode::Header { model: true },
                    TML_USER | TML_SYSTEM | TML_TOOL => TmlMode::Header { model: false },
                    TML_END => {
                        self.tml_header_name = None;
                        TmlMode::Frame
                    }
                    TML_TURN_END => {
                        self.tml_header_name = None;
                        self.stopped = true;
                        delta.matched_stop = true;
                        TmlMode::Closed
                    }
                    other => match tml_body_kind(other) {
                        Some(kind) => {
                            let trimmed = header_name.trim().to_string();
                            self.tml_header_name = (!trimmed.is_empty()).then_some(trimmed);
                            if kind == TmlBodyKind::Call {
                                self.tool_buf.clear();
                            }
                            TmlMode::Body { kind, model }
                        }
                        None => TmlMode::Header { model },
                    },
                };
            }
            TmlMode::Body { kind, model } => {
                if marker == TML_END || marker == TML_TURN_END {
                    if kind == TmlBodyKind::Call && model {
                        self.finalize_tml_tool_call(delta);
                    }
                    self.tml_header_name = None;
                    self.reasoning_in_budget_pending = 0;
                    if marker == TML_TURN_END {
                        self.tml_mode = TmlMode::Closed;
                        self.stopped = true;
                        delta.matched_stop = true;
                    } else {
                        self.tml_mode = TmlMode::Frame;
                    }
                } else {
                    // Per TMLv0 spec, any control token other than frame/turn end inside a body
                    // is literal text belonging to the body.
                    self.emit_tml_body_text(kind, model, marker, delta)?;
                }
            }
        }
        Ok(())
    }

    fn emit_tml_body_text(
        &mut self,
        kind: TmlBodyKind,
        model: bool,
        text: &str,
        delta: &mut ParserDelta,
    ) -> Result<(), ForgeError> {
        if text.is_empty() || !model {
            return Ok(());
        }
        match kind {
            TmlBodyKind::Thinking => self.push_reasoning_text(delta, text),
            TmlBodyKind::Text | TmlBodyKind::Visible => delta.content.push_str(text),
            TmlBodyKind::Call => self.append_tool_bytes(text)?,
        }
        Ok(())
    }

    fn emit_tml_text_for_mode(
        &mut self,
        text: &str,
        delta: &mut ParserDelta,
    ) -> Result<(), ForgeError> {
        if text.is_empty() {
            return Ok(());
        }
        match self.tml_mode {
            TmlMode::Closed | TmlMode::Skip => {}
            TmlMode::Frame => {
                self.tml_mode = TmlMode::Unframed;
                delta.content.push_str(text);
            }
            TmlMode::Unframed => {
                delta.content.push_str(text);
            }
            TmlMode::Header { .. } => {
                if self.tml_header_buf.len() + text.len() > MAX_TOOL_ENVELOPE_BYTES {
                    return Err(ForgeError::Frontend(format!(
                        "TML header exceeds 1 MiB limit ({MAX_TOOL_ENVELOPE_BYTES} B)"
                    )));
                }
                self.tml_header_buf.push_str(text);
            }
            TmlMode::Body { kind, model } => {
                self.emit_tml_body_text(kind, model, text, delta)?;
            }
        }
        Ok(())
    }

    fn drain_tml_pending(
        &mut self,
        delta: &mut ParserDelta,
        eof: bool,
    ) -> Result<(), ForgeError> {
        let text_fallback = self.tml_control_tokens.is_empty();
        loop {
            if self.text_pending.is_empty() || self.tml_mode == TmlMode::Closed {
                if self.tml_mode == TmlMode::Closed {
                    self.text_pending.clear();
                    self.reasoning_in_budget_pending = 0;
                }
                break;
            }

            // Check string stop sequences first.
            if let Some((pos, stop_len, stop_str)) = self.find_earliest_string_stop() {
                let before = self.text_pending[..pos].to_string();
                self.text_pending.drain(..pos + stop_len);
                self.emit_tml_text_for_mode(&before, delta)?;
                self.reasoning_in_budget_pending = 0;
                self.stopped = true;
                delta.matched_stop = true;
                delta.matched_stop_text = Some(stop_str);
                return Ok(());
            }

            if text_fallback {
                let active_markers: &[&'static str] = match self.tml_mode {
                    TmlMode::Body { .. } => &[TML_END, TML_TURN_END],
                    _ => &TML_CONTROL_MARKERS,
                };
                let earliest = active_markers
                    .iter()
                    .filter_map(|&m| self.text_pending.find(m).map(|p| (p, m)))
                    .min_by_key(|&(p, _)| p);
                if let Some((pos, marker)) = earliest {
                    if pos > 0 {
                        let before: String = self.text_pending.drain(..pos).collect();
                        self.emit_tml_text_for_mode(&before, delta)?;
                    }
                    self.text_pending.drain(..marker.len());
                    self.reasoning_in_budget_pending =
                        self.reasoning_in_budget_pending.saturating_sub(marker.len());
                    self.apply_tml_marker(marker, delta)?;
                    if self.stopped {
                        return Ok(());
                    }
                    continue;
                }
                let hold = if eof {
                    0
                } else {
                    let mut h = self.longest_stop_prefix_suffix();
                    for &m in active_markers {
                        h = h.max(longest_partial_marker_suffix(&self.text_pending, m));
                    }
                    h
                };
                let emit_len = self.text_pending.len().saturating_sub(hold);
                if emit_len == 0 {
                    break;
                }
                let chunk: String = self.text_pending.drain(..emit_len).collect();
                self.emit_tml_text_for_mode(&chunk, delta)?;
                break;
            }

            // Token-ID gated mode: only hold back partial string stops.
            let hold = if eof {
                0
            } else {
                self.longest_stop_prefix_suffix()
            };
            let emit_len = self.text_pending.len().saturating_sub(hold);
            if emit_len == 0 {
                break;
            }
            let chunk: String = self.text_pending.drain(..emit_len).collect();
            self.emit_tml_text_for_mode(&chunk, delta)?;
            break;
        }
        Ok(())
    }

    fn finalize_tml_tool_call(&mut self, delta: &mut ParserDelta) {
        let raw = std::mem::take(&mut self.tool_buf);
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.disable_tool_parsing {
            delta.content.push_str(&raw);
            return;
        }
        if let Ok(serde_json::Value::Object(obj)) = serde_json::from_str::<serde_json::Value>(trimmed)
        {
            let name_opt = obj.get("name").and_then(|v| v.as_str());
            let args_opt = obj.get("args").or_else(|| obj.get("arguments"));
            if let (Some(name), Some(args_val)) = (name_opt, args_opt) {
                let header_matches = self
                    .tml_header_name
                    .as_deref()
                    .is_none_or(|h| h == name);
                if header_matches {
                    let args_str = match args_val {
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    let index = self.tool_call_count;
                    self.tool_call_count += 1;
                    delta.tool_calls.push(ParsedToolCall {
                        index,
                        id: format!("call_{index}"),
                        name: self.resolve_emitted_tool_name(name),
                        arguments: args_str,
                    });
                    return;
                }
            }
        }
        // Per TMLv0 spec: malformed/mismatched invocations remain visible as content.
        delta.content.push_str(&raw);
    }

    fn trim_pending_leading_newlines(&mut self) {
        while self.trim_leading_newlines > 0 && !self.text_pending.is_empty() {
            if self.text_pending.starts_with('\n') {
                self.text_pending.remove(0);
                self.trim_leading_newlines -= 1;
                self.reasoning_in_budget_pending =
                    self.reasoning_in_budget_pending.saturating_sub(1);
            } else {
                self.trim_leading_newlines = 0;
            }
        }
    }

    fn drain_pending(&mut self, delta: &mut ParserDelta, eof: bool) -> Result<(), ForgeError> {
        loop {
            if self.text_pending.is_empty() {
                break;
            }

            match self.mode {
                ParserMode::Verbatim => {
                    if let Some((pos, stop_len, stop_str)) = self.find_earliest_string_stop() {
                        let before = self.text_pending[..pos].to_string();
                        self.text_pending.drain(..pos + stop_len);
                        delta.content.push_str(&before);
                        self.stopped = true;
                        delta.matched_stop = true;
                        delta.matched_stop_text = Some(stop_str);
                        return Ok(());
                    }
                    let hold = if eof { 0 } else { self.longest_stop_prefix_suffix() };
                    let emit_len = self.text_pending.len().saturating_sub(hold);
                    if emit_len == 0 {
                        break;
                    }
                    let chunk: String = self.text_pending.drain(..emit_len).collect();
                    delta.content.push_str(&chunk);
                    break;
                }
                ParserMode::Content => {
                    self.trim_pending_leading_newlines();
                    if self.text_pending.is_empty() {
                        break;
                    }
                    // H7: compare earliest byte offset across mode markers, wrapper block tags, AND string stops!
                    #[derive(Clone, Copy)]
                    enum ContentMarkerKind {
                        ReasoningOpen,
                        ToolOpen,
                        ToolBlockOpen,
                        ToolBlockClose,
                    }
                    let mut earliest_marker: Option<(usize, usize, ContentMarkerKind)> = None;
                    let mut consider_marker = |pos: usize, len: usize, kind: ContentMarkerKind| {
                        let replace = match earliest_marker {
                            None => true,
                            Some((ep, el, _)) => pos < ep || (pos == ep && len > el),
                        };
                        if replace {
                            earliest_marker = Some((pos, len, kind));
                        }
                    };
                    if self.reasoning_open_id.is_none() {
                        if let Some(m) = self.reasoning_open.as_deref() {
                            if let Some(p) = self.text_pending.find(m) {
                                consider_marker(p, m.len(), ContentMarkerKind::ReasoningOpen);
                            }
                        }
                    }
                    if let Some((p, l)) = self.find_tool_open_in_pending() {
                        consider_marker(p, l, ContentMarkerKind::ToolOpen);
                    }
                    if let Some(m) = self.tool_block_open.as_deref() {
                        if let Some(p) = self.text_pending.find(m) {
                            consider_marker(p, m.len(), ContentMarkerKind::ToolBlockOpen);
                        }
                    }
                    if let Some(m) = self.tool_block_close.as_deref() {
                        if let Some(p) = self.text_pending.find(m) {
                            consider_marker(p, m.len(), ContentMarkerKind::ToolBlockClose);
                        }
                    }
                    let earliest_stop = self.find_earliest_string_stop();

                    if let Some((stop_pos, stop_len, stop_str)) = earliest_stop {
                        let marker_is_earlier = earliest_marker
                            .map(|(mpos, _, _)| mpos <= stop_pos)
                            .unwrap_or(false);
                        if !marker_is_earlier {
                            let before = self.text_pending[..stop_pos].to_string();
                            self.text_pending.drain(..stop_pos + stop_len);
                            delta.content.push_str(&before);
                            self.stopped = true;
                            delta.matched_stop = true;
                            delta.matched_stop_text = Some(stop_str);
                            return Ok(());
                        }
                    }

                    if let Some((pos, mlen, mkind)) = earliest_marker {
                        if pos > 0 {
                            let before: String = self.text_pending.drain(..pos).collect();
                            let suppress_wrapper_ws = self.in_tool_block
                                && matches!(
                                    mkind,
                                    ContentMarkerKind::ToolOpen | ContentMarkerKind::ToolBlockClose
                                )
                                && before.trim().is_empty();
                            if !suppress_wrapper_ws {
                                delta.content.push_str(&before);
                            }
                        }
                        match mkind {
                            ContentMarkerKind::ToolBlockOpen => {
                                self.text_pending.drain(..mlen);
                                self.in_tool_block = true;
                                continue;
                            }
                            ContentMarkerKind::ToolBlockClose => {
                                self.text_pending.drain(..mlen);
                                self.in_tool_block = false;
                                continue;
                            }
                            ContentMarkerKind::ToolOpen
                                if self.tool_format == Some(ResolvedToolFormat::Atem) =>
                            {
                                // Keep `<atem:invoke` / `<atem:call` / `<atem:function_calls`
                                // tag prefix in `tool_buf` so the ATEM extractor handles both
                                // single `<atem:invoke>` and wrapper forms.
                                self.tool_buf.clear();
                                self.atem_in_call_wrapper =
                                    starts_with_atem_wrapper_open(&self.text_pending);
                                self.mode = ParserMode::Tool;
                                continue;
                            }
                            ContentMarkerKind::ReasoningOpen => {
                                self.text_pending.drain(..mlen);
                                self.trim_leading_newlines = self.reasoning_wrapping_newlines;
                                self.mode = ParserMode::Reasoning;
                                continue;
                            }
                            ContentMarkerKind::ToolOpen => {
                                self.text_pending.drain(..mlen);
                                self.tool_buf.clear();
                                self.mode = ParserMode::Tool;
                                continue;
                            }
                        }
                    }

                    // Hold back any suffix that is a partial prefix of a marker or string stop.
                    let hold = if eof {
                        0
                    } else {
                        let mut h = self.longest_stop_prefix_suffix();
                        if self.reasoning_open_id.is_none() {
                            if let Some(m) = &self.reasoning_open {
                                h = h.max(longest_partial_marker_suffix(&self.text_pending, m));
                            }
                        }
                        if self.tool_format == Some(ResolvedToolFormat::Atem) {
                            h = h.max(longest_atem_open_holdback(&self.text_pending));
                        } else if let Some(m) = &self.tool_open {
                            h = h.max(longest_partial_marker_suffix(&self.text_pending, m));
                            if self.tool_format == Some(ResolvedToolFormat::Dsml)
                                && self.text_pending.ends_with(m.as_str())
                            {
                                h = h.max(m.len());
                            }
                        }
                        if let Some(m) = &self.tool_block_open {
                            h = h.max(longest_partial_marker_suffix(&self.text_pending, m));
                        }
                        if let Some(m) = &self.tool_block_close {
                            h = h.max(longest_partial_marker_suffix(&self.text_pending, m));
                        }
                        h
                    };
                    let emit_len = self.text_pending.len().saturating_sub(hold);
                    if emit_len == 0 {
                        break;
                    }
                    // Inside an outer tool block wrapper (e.g. `<tool_calls:...>`), hold back
                    // pure inter-tag whitespace until either the next tag or non-whitespace arrives.
                    if !eof && self.in_tool_block && self.text_pending[..emit_len].trim().is_empty()
                    {
                        break;
                    }
                    let chunk: String = self.text_pending.drain(..emit_len).collect();
                    if !(eof && self.in_tool_block && chunk.trim().is_empty()) {
                        delta.content.push_str(&chunk);
                    }
                    break;
                }
                ParserMode::Reasoning => {
                    self.trim_pending_leading_newlines();
                    if self.text_pending.is_empty() {
                        break;
                    }
                    let term_pos = self
                        .reasoning_terminal_text_markers
                        .iter()
                        .filter_map(|m| self.text_pending.find(m.as_str()))
                        .min();
                    if self.reasoning_close_id.is_some() {
                        // Single-token close gated: check string stops and any text terminal markers.
                        let stop_opt = self.find_earliest_string_stop();
                        if let Some((stop_pos, stop_len, stop_str)) = stop_opt {
                            let term_is_earlier = term_pos.is_some_and(|tp| tp <= stop_pos);
                            if !term_is_earlier {
                                let before = self.text_pending[..stop_pos].to_string();
                                self.text_pending.drain(..stop_pos + stop_len);
                                self.push_reasoning_text(delta, &before);
                                self.reasoning_in_budget_pending = 0;
                                self.stopped = true;
                                delta.matched_stop = true;
                                delta.matched_stop_text = Some(stop_str);
                                return Ok(());
                            }
                        }
                        if let Some(pos) = term_pos {
                            if pos > 0 {
                                let mut before: String = self.text_pending.drain(..pos).collect();
                                if self.reasoning_wrapping_newlines > 0 && before.ends_with('\n') {
                                    before.pop();
                                }
                                self.push_reasoning_text(delta, &before);
                            }
                            self.reasoning_in_budget_pending = 0;
                            self.mode = ParserMode::Content;
                            self.trim_leading_newlines = 0;
                            continue;
                        }
                        let hold = if eof {
                            0
                        } else {
                            let wrap_hold = usize::from(
                                self.reasoning_wrapping_newlines > 0
                                    && self.text_pending.ends_with('\n'),
                            );
                            let mut h = self.longest_stop_prefix_suffix().max(wrap_hold);
                            for tm in &self.reasoning_terminal_text_markers {
                                h = h.max(longest_partial_marker_suffix(&self.text_pending, tm));
                                if self.reasoning_wrapping_newlines > 0 {
                                    let nl_tm = format!("\n{tm}");
                                    h = h.max(longest_partial_marker_suffix(
                                        &self.text_pending,
                                        &nl_tm,
                                    ));
                                }
                            }
                            h
                        };
                        let emit_len = self.text_pending.len().saturating_sub(hold);
                        if emit_len == 0 {
                            break;
                        }
                        let chunk: String = self.text_pending.drain(..emit_len).collect();
                        self.push_reasoning_text(delta, &chunk);
                        break;
                    }
                    if let Some(close) = self.reasoning_close.clone() {
                        let close_pos = self.text_pending.find(&close);
                        let earliest_exit = match (close_pos, term_pos) {
                            (Some(cp), Some(tp)) => Some(cp.min(tp)),
                            (Some(cp), None) => Some(cp),
                            (None, Some(tp)) => Some(tp),
                            (None, None) => None,
                        };
                        let stop_opt = self.find_earliest_string_stop();
                        // H7: compare earliest byte offset between reasoning close/terminal and string stops!
                        if let Some((stop_pos, stop_len, stop_str)) = stop_opt {
                            let exit_is_earlier = earliest_exit.is_some_and(|ep| ep <= stop_pos);
                            if !exit_is_earlier {
                                let before = self.text_pending[..stop_pos].to_string();
                                self.text_pending.drain(..stop_pos + stop_len);
                                self.push_reasoning_text(delta, &before);
                                self.reasoning_in_budget_pending = 0;
                                self.stopped = true;
                                delta.matched_stop = true;
                                delta.matched_stop_text = Some(stop_str);
                                return Ok(());
                            }
                        }
                        if let Some(tp) = term_pos {
                            let close_before_or_at_term = close_pos.is_some_and(|cp| cp <= tp);
                            if !close_before_or_at_term {
                                if tp > 0 {
                                    let mut before: String =
                                        self.text_pending.drain(..tp).collect();
                                    if self.reasoning_wrapping_newlines > 0 && before.ends_with('\n')
                                    {
                                        before.pop();
                                    }
                                    self.push_reasoning_text(delta, &before);
                                }
                                // Do NOT consume the terminal marker; re-process it in `ParserMode::Content`.
                                self.reasoning_in_budget_pending = 0;
                                self.mode = ParserMode::Content;
                                self.trim_leading_newlines = 0;
                                continue;
                            }
                        }
                        if let Some(pos) = close_pos {
                            if pos > 0 {
                                let mut before: String = self.text_pending.drain(..pos).collect();
                                if self.reasoning_wrapping_newlines > 0 && before.ends_with('\n') {
                                    before.pop();
                                }
                                self.push_reasoning_text(delta, &before);
                            }
                            self.text_pending.drain(..close.len());
                            self.reasoning_in_budget_pending = 0;
                            self.mode = ParserMode::Content;
                            self.trim_leading_newlines = self.reasoning_wrapping_newlines;
                            continue;
                        }
                        let hold = if eof {
                            0
                        } else {
                            let mut h = self
                                .longest_stop_prefix_suffix()
                                .max(longest_partial_marker_suffix(&self.text_pending, &close));
                            if self.reasoning_wrapping_newlines > 0 {
                                let nl_close = format!("\n{close}");
                                h = h.max(longest_partial_marker_suffix(
                                    &self.text_pending,
                                    &nl_close,
                                ));
                            }
                            for tm in &self.reasoning_terminal_text_markers {
                                h = h.max(longest_partial_marker_suffix(&self.text_pending, tm));
                                if self.reasoning_wrapping_newlines > 0 {
                                    let nl_tm = format!("\n{tm}");
                                    h = h.max(longest_partial_marker_suffix(
                                        &self.text_pending,
                                        &nl_tm,
                                    ));
                                }
                            }
                            h
                        };
                        let emit_len = self.text_pending.len().saturating_sub(hold);
                        if emit_len == 0 {
                            break;
                        }
                        let chunk: String = self.text_pending.drain(..emit_len).collect();
                        self.push_reasoning_text(delta, &chunk);
                        break;
                    } else {
                        self.mode = ParserMode::Content;
                    }
                }
                ParserMode::Tool => {
                    // H7: string stops are strictly suppressed inside `ParserMode::Tool`!
                    if self.tool_format == Some(ResolvedToolFormat::Atem) {
                        let chunk: String = std::mem::take(&mut self.text_pending);
                        self.append_tool_bytes(&chunk)?;
                        if self.atem_in_call_wrapper {
                            if let Some((close_pos, close_len)) = find_atem_wrapper_close(&self.tool_buf) {
                                let after_close = close_pos + close_len;
                                let remainder = self.tool_buf[after_close..].to_string();
                                self.tool_buf.truncate(after_close);
                                self.flush_atem_tool_buf(delta);
                                self.atem_in_call_wrapper = false;
                                self.text_pending = remainder;
                                self.mode = ParserMode::Content;
                                continue;
                            }
                            self.drain_atem_tool_buf(delta);
                        } else if let Some((_, end, _, _)) = extract_next_atem_invoke(&self.tool_buf) {
                            let remainder = self.tool_buf[end..].to_string();
                            self.tool_buf.truncate(end);
                            self.drain_atem_tool_buf(delta);
                            self.tool_buf.clear();
                            self.text_pending = remainder;
                            self.mode = ParserMode::Content;
                            continue;
                        }
                        if eof && !self.tool_buf.is_empty() {
                            self.flush_atem_tool_buf(delta);
                            self.atem_in_call_wrapper = false;
                            self.mode = ParserMode::Content;
                        }
                        break;
                    }
                    if self.tool_format == Some(ResolvedToolFormat::DelimitedArgsJson) {
                        let chunk: String = std::mem::take(&mut self.text_pending);
                        self.append_tool_bytes(&chunk)?;
                        if let Some((mut calls, remainder)) = try_extract_delimited_args_json(&self.tool_buf, &mut self.tool_call_count) {
                            self.resolve_tool_calls(&mut calls);
                            delta.tool_calls.extend(calls);
                            self.tool_buf.clear();
                            self.text_pending = remainder;
                            self.mode = ParserMode::Content;
                            continue;
                        }
                        if eof && !self.tool_buf.is_empty() {
                            if let Some((mut calls, remainder)) = try_extract_delimited_args_json(&self.tool_buf, &mut self.tool_call_count) {
                                self.resolve_tool_calls(&mut calls);
                                delta.tool_calls.extend(calls);
                                if !remainder.is_empty() {
                                    delta.content.push_str(&remainder);
                                }
                            } else {
                                delta.content.push_str(&self.tool_buf);
                            }
                            self.tool_buf.clear();
                            self.mode = ParserMode::Content;
                        }
                        break;
                    }
                    if let Some(close) = self.tool_close.clone() {
                        if let Some(pos) = self.text_pending.find(&close) {
                            let body: String = self.text_pending.drain(..pos).collect();
                            self.text_pending.drain(..close.len());
                            self.append_tool_bytes(&body)?;
                            let parsed = self.finalize_tool_envelope();
                            delta.tool_calls.push(parsed);
                            self.mode = ParserMode::Content;
                            continue;
                        }
                        let hold = if eof {
                            0
                        } else {
                            longest_partial_marker_suffix(&self.text_pending, &close)
                        };
                        let take_len = self.text_pending.len().saturating_sub(hold);
                        if take_len > 0 {
                            let chunk: String = self.text_pending.drain(..take_len).collect();
                            self.append_tool_bytes(&chunk)?;
                        }
                        if eof && !self.tool_buf.is_empty() {
                            // Unclosed tool envelope at EOF: emit verbatim as content without losing data.
                            delta.content.push_str(&self.tool_buf);
                            self.tool_buf.clear();
                            self.mode = ParserMode::Content;
                        }
                        break;
                    } else {
                        self.mode = ParserMode::Content;
                    }
                }
                ParserMode::Tml => {
                    self.drain_tml_pending(delta, eof)?;
                    break;
                }
                ParserMode::RecipientHeaders => {
                    self.drain_rh_pending(delta, eof)?;
                    break;
                }
            }
        }
        Ok(())
    }

    fn find_tool_open_in_pending(&self) -> Option<(usize, usize)> {
        if self.tool_format == Some(ResolvedToolFormat::Atem) {
            return find_atem_open_in_str(&self.text_pending).map(|p| (p, 0));
        }
        let open = self.tool_open.as_deref()?;
        if self.tool_format == Some(ResolvedToolFormat::Dsml) {
            let mut search_from = 0usize;
            while let Some(rel) = self.text_pending[search_from..].find(open) {
                let pos = search_from + rel;
                let after = pos + open.len();
                if let Some(next_ch) = self.text_pending[after..].chars().next() {
                    if next_ch == '>' || next_ch.is_ascii_whitespace() {
                        return Some((pos, open.len()));
                    }
                    search_from = after;
                } else {
                    // Wait for the next char after `<dsml:invoke` to confirm tag boundary.
                    return None;
                }
            }
            None
        } else {
            self.text_pending.find(open).map(|p| (p, open.len()))
        }
    }

    fn append_tool_bytes(&mut self, s: &str) -> Result<(), ForgeError> {
        if self.tool_buf.len() + s.len() > MAX_TOOL_ENVELOPE_BYTES {
            return Err(ForgeError::Frontend(format!(
                "tool call envelope exceeds 1 MiB limit ({MAX_TOOL_ENVELOPE_BYTES} B)"
            )));
        }
        if self.total_tool_bytes + s.len() > MAX_TOTAL_TOOL_BYTES {
            return Err(ForgeError::Frontend(format!(
                "total tool call payload exceeds 8 MiB limit ({MAX_TOTAL_TOOL_BYTES} B)"
            )));
        }
        self.tool_buf.push_str(s);
        self.total_tool_bytes += s.len();
        Ok(())
    }

    fn finalize_tool_envelope(&mut self) -> ParsedToolCall {
        let raw = self.tool_buf.trim().to_string();
        self.tool_buf.clear();
        let index = self.tool_call_count;
        self.tool_call_count += 1;

        let parse_json = |s: &str| -> Option<(String, String)> {
            let v = serde_json::from_str::<serde_json::Value>(s).ok()?;
            let n = v
                .get("name")
                .and_then(|x| x.as_str())
                .unwrap_or("function")
                .to_string();
            let args = match v.get("arguments").or_else(|| v.get("args")) {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_string(),
            };
            Some((n, args))
        };

        let key_open = self.tool_key_open.as_deref().unwrap_or("<arg_key>");
        let key_close = self.tool_key_close.as_deref().unwrap_or("</arg_key>");
        let val_open = self.tool_value_open.as_deref().unwrap_or("<arg_value>");
        let val_close = self.tool_value_close.as_deref().unwrap_or("</arg_value>");

        let (name, arguments) = match self.tool_format {
            Some(ResolvedToolFormat::Dsml) => parse_dsml_invoke(&raw)
                .or_else(|| parse_json(&raw))
                .unwrap_or_else(|| ("function".to_string(), raw)),
            Some(ResolvedToolFormat::TaggedCallBrace) => parse_tagged_call_brace(&raw)
                .or_else(|| parse_json(&raw))
                .unwrap_or_else(|| ("function".to_string(), raw)),
            Some(ResolvedToolFormat::XmlFunctionCall) => parse_xml_function_call(&raw)
                .or_else(|| parse_json(&raw))
                .unwrap_or_else(|| ("function".to_string(), raw)),
            Some(ResolvedToolFormat::ArgumentTags) => {
                parse_argument_tags(&raw, key_open, key_close, val_open, val_close)
                    .or_else(|| parse_json(&raw))
                    .unwrap_or_else(|| ("function".to_string(), raw))
            }
            _ => parse_json(&raw)
                .or_else(|| parse_xml_function_call(&raw))
                .or_else(|| parse_argument_tags(&raw, key_open, key_close, val_open, val_close))
                .unwrap_or_else(|| ("function".to_string(), raw)),
        };

        ParsedToolCall {
            index,
            id: format!("call_{index}"),
            name: self.resolve_emitted_tool_name(&name),
            arguments,
        }
    }

    fn find_earliest_string_stop(&self) -> Option<(usize, usize, String)> {
        let mut best: Option<(usize, usize, String)> = None;
        for stop in &self.stops.string_stops {
            if let Some(pos) = self.text_pending.find(stop.as_str()) {
                if best.as_ref().map(|b| pos < b.0).unwrap_or(true) {
                    best = Some((pos, stop.len(), stop.clone()));
                }
            }
        }
        best
    }

    fn longest_stop_prefix_suffix(&self) -> usize {
        let mut max_h = 0usize;
        for stop in &self.stops.string_stops {
            max_h = max_h.max(longest_partial_marker_suffix(&self.text_pending, stop));
        }
        max_h
    }
}

/// Find the byte index of the closing `>` of an XML opening tag starting at `s` (respecting quotes).
fn find_xml_tag_end(s: &str) -> Option<usize> {
    let mut quote: Option<u8> = None;
    for (i, b) in s.bytes().enumerate() {
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(i);
        }
    }
    None
}

fn find_xml_tag_open(haystack: &str, tag: &str) -> Option<usize> {
    let mut search_from = 0usize;
    while let Some(rel) = haystack[search_from..].find(tag) {
        let pos = search_from + rel;
        let after = pos + tag.len();
        if let Some(next_ch) = haystack[after..].chars().next() {
            if next_ch == '>' || next_ch == '/' || next_ch.is_ascii_whitespace() {
                return Some(pos);
            }
            search_from = after;
        } else {
            return None;
        }
    }
    None
}

fn starts_with_atem_wrapper_open(s: &str) -> bool {
    s.starts_with(ATEM_CALL_OPEN) || s.starts_with(ATEM_FUNC_CALLS_OPEN)
}

fn min_pair(a: Option<(usize, usize)>, b: Option<(usize, usize)>) -> Option<(usize, usize)> {
    match (a, b) {
        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn find_atem_wrapper_open(s: &str) -> Option<(usize, usize)> {
    min_pair(
        find_xml_tag_open(s, ATEM_CALL_OPEN).map(|p| (p, ATEM_CALL_OPEN.len())),
        find_xml_tag_open(s, ATEM_FUNC_CALLS_OPEN).map(|p| (p, ATEM_FUNC_CALLS_OPEN.len())),
    )
}

fn find_atem_wrapper_close(s: &str) -> Option<(usize, usize)> {
    min_pair(
        s.find(ATEM_CALL_CLOSE).map(|p| (p, ATEM_CALL_CLOSE.len())),
        s.find(ATEM_FUNC_CALLS_CLOSE).map(|p| (p, ATEM_FUNC_CALLS_CLOSE.len())),
    )
}

fn find_atem_open_in_str(s: &str) -> Option<usize> {
    let w = find_atem_wrapper_open(s).map(|(p, _)| p);
    let inv = find_xml_tag_open(s, ATEM_INVOKE_OPEN);
    match (w, inv) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn longest_atem_open_holdback(s: &str) -> usize {
    let mut h = longest_partial_marker_suffix(s, ATEM_INVOKE_OPEN)
        .max(longest_partial_marker_suffix(s, ATEM_CALL_OPEN))
        .max(longest_partial_marker_suffix(s, ATEM_FUNC_CALLS_OPEN));
    if s.ends_with(ATEM_INVOKE_OPEN) {
        h = h.max(ATEM_INVOKE_OPEN.len());
    }
    if s.ends_with(ATEM_CALL_OPEN) {
        h = h.max(ATEM_CALL_OPEN.len());
    }
    if s.ends_with(ATEM_FUNC_CALLS_OPEN) {
        h = h.max(ATEM_FUNC_CALLS_OPEN.len());
    }
    h
}

fn strip_atem_call_wrappers(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut cursor = s;
    while !cursor.is_empty() {
        let open_pos = find_atem_wrapper_open(cursor);
        let close_pos = find_atem_wrapper_close(cursor);
        match (open_pos, close_pos) {
            (Some((op, olen)), close) if close.is_none_or(|(cp, _)| op <= cp) => {
                out.push_str(&cursor[..op]);
                let after = &cursor[op + olen..];
                if let Some(gt) = find_xml_tag_end(after) {
                    cursor = &after[gt + 1..];
                } else {
                    out.push_str(&cursor[op..]);
                    break;
                }
            }
            (_, Some((cp, clen))) => {
                out.push_str(&cursor[..cp]);
                cursor = &cursor[cp + clen..];
            }
            _ => {
                out.push_str(cursor);
                break;
            }
        }
    }
    out
}

/// Normalize an ATEM tool invocation name with strict precedence:
/// 1. Exact match against `registered_tools` (when non-empty).
/// 2. Upstream PR `#1291`: doubled bare-tool names (`bash.bash` -> `bash`, `search.search` -> `search`)
///    when the bare name matches a registered tool or active recipient (or when no registered tools list is provided).
/// 3. Upstream PR `#1313`: bare-recipient method suffix (`to=bash` + `bash.exec` -> `bash`)
///    when the frame header explicitly bound a bare tool recipient (no `.` in `recipient`) and
///    `emitted` is `<recipient>.<single_segment>`, resolved to `<recipient>` only when:
///    - `<recipient>` is registered (or no registered tools list is provided and `recipient != "functions"`),
///    - no registered tool shares the `<recipient>.` namespace (e.g. `bash.run`), and
///    - `<single_segment>` is not itself another distinct registered tool (e.g. `grep`).
pub fn normalize_atem_tool_name(
    emitted: &str,
    active_recipient: Option<&str>,
    registered_tools: &[String],
) -> String {
    let emitted = emitted.trim();
    if emitted.is_empty() {
        return "function".to_string();
    }
    let has_registered = !registered_tools.is_empty();
    let is_registered = |candidate: &str| registered_tools.iter().any(|t| t == candidate);

    // 1. Exact match always wins when registered tools are known.
    if has_registered && is_registered(emitted) {
        return emitted.to_string();
    }

    // 2. Upstream PR `#1291`: doubled bare-tool name (`X.X` -> `X`).
    if let Some((lhs, rhs)) = emitted.split_once('.') {
        if !lhs.is_empty() && lhs == rhs && !lhs.contains('.') && !rhs.contains('.') {
            let matches_recipient = active_recipient == Some(lhs);
            if (!has_registered) || is_registered(lhs) || matches_recipient {
                return lhs.to_string();
            }
        }
    }

    // 3. Upstream PR `#1313`: bare-recipient method suffix (`to=bash` + `bash.exec` -> `bash`).
    if let Some(recipient) = active_recipient {
        let recipient = recipient.trim();
        if !recipient.is_empty() && !recipient.contains('.') {
            if let Some(suffix) = emitted
                .strip_prefix(recipient)
                .and_then(|rest| rest.strip_prefix('.'))
            {
                if !suffix.is_empty() && !suffix.contains('.') {
                    if has_registered {
                        let recipient_ns = format!("{recipient}.");
                        let has_namespaced_sibling = registered_tools
                            .iter()
                            .any(|t| t.starts_with(&recipient_ns));
                        if is_registered(recipient)
                            && !has_namespaced_sibling
                            && !is_registered(suffix)
                        {
                            return recipient.to_string();
                        }
                    } else if recipient != "functions" {
                        return recipient.to_string();
                    }
                }
            }
        }
    }

    emitted.to_string()
}

/// Resolve an emitted tool-call name against the declared registered tool names (`#1384`).
///
/// Resolution order:
/// 1. An exact registered match always wins (including a bare declared name).
/// 2. A bare emitted name (no `.` and no `:` separator) resolves to a registered tool whose
///    suffix after the last `.` equals the emitted name (e.g. `functions.search` / `tools.search`
///    for `search`).
/// 3. Exactly one suffix match is required; zero or ambiguous (`>= 2`) matches return `None`.
pub fn resolve_registered_tool_name(emitted: &str, registered_tools: &[String]) -> Option<String> {
    let emitted = emitted.trim();
    if emitted.is_empty() || registered_tools.is_empty() {
        return None;
    }
    if let Some(exact) = registered_tools.iter().find(|tool| tool.as_str() == emitted) {
        return Some(exact.clone());
    }
    if emitted.contains('.') || emitted.contains(':') {
        return None;
    }
    let mut found: Option<&String> = None;
    for tool in registered_tools {
        let suffix = tool.rsplit_once('.').map(|(_, s)| s).unwrap_or(tool.as_str());
        if suffix == emitted {
            if found.is_some() {
                return None;
            }
            found = Some(tool);
        }
    }
    found.cloned()
}

/// Extract the next complete `<atem:invoke ...>...</atem:invoke>` (or self-closing
/// `<atem:invoke .../>`) invocation from `buf`.
/// Complete invocations lacking a `name` attribute are skipped so malformed tags never stall
/// `tool_buf` ahead of subsequent valid invocations.
/// Returns `(start_byte, end_byte, raw_name, arguments_json)`.
fn extract_next_atem_invoke(buf: &str) -> Option<(usize, usize, String, String)> {
    let mut search_from = 0usize;
    while let Some(rel_start) = find_xml_tag_open(&buf[search_from..], ATEM_INVOKE_OPEN) {
        let start = search_from + rel_start;
        let after_open = &buf[start + ATEM_INVOKE_OPEN.len()..];
        let gt = find_xml_tag_end(after_open)?;
        let header_raw = &after_open[..gt];
        let self_closing = header_raw.trim_end().ends_with('/');
        let header_attrs = header_raw.trim_end().trim_end_matches('/');
        let body_start = start + ATEM_INVOKE_OPEN.len() + gt + 1;

        if self_closing {
            if let Some(name) = extract_xml_attr(header_attrs, "name") {
                return Some((start, body_start, name, "{}".to_string()));
            }
            search_from = body_start;
            continue;
        }

        let body_rest = &buf[body_start..];
        let close_rel = body_rest.find(ATEM_INVOKE_CLOSE)?;
        let body = &body_rest[..close_rel];
        let end = body_start + close_rel + ATEM_INVOKE_CLOSE.len();

        let Some(name) = extract_xml_attr(header_attrs, "name") else {
            search_from = end;
            continue;
        };

        let mut args = serde_json::Map::new();
        let mut cursor = body;
        while let Some(p_start) = find_xml_tag_open(cursor, ATEM_PARAM_OPEN) {
            let after_p = &cursor[p_start + ATEM_PARAM_OPEN.len()..];
            let Some(p_gt) = find_xml_tag_end(after_p) else {
                break;
            };
            let p_hdr_raw = &after_p[..p_gt];
            let p_self_closing = p_hdr_raw.trim_end().ends_with('/');
            let p_attrs = p_hdr_raw.trim_end().trim_end_matches('/');
            if p_self_closing {
                if let Some(key) = extract_xml_attr(p_attrs, "name") {
                    args.insert(key, serde_json::Value::String(String::new()));
                }
                cursor = &after_p[p_gt + 1..];
                continue;
            }
            let val_rest = &after_p[p_gt + 1..];
            let Some(v_end) = val_rest.find(ATEM_PARAM_CLOSE) else {
                break;
            };
            let val_str = &val_rest[..v_end];
            if let Some(key) = extract_xml_attr(p_attrs, "name") {
                let force_str = extract_xml_attr(p_attrs, "string")
                    .map(|v| v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
                let json_val = if force_str {
                    serde_json::Value::String(val_str.to_string())
                } else {
                    serde_json::from_str::<serde_json::Value>(val_str.trim())
                        .unwrap_or_else(|_| serde_json::Value::String(val_str.to_string()))
                };
                args.insert(key, json_val);
            }
            cursor = &val_rest[v_end + ATEM_PARAM_CLOSE.len()..];
        }

        return Some((start, end, name, serde_json::Value::Object(args).to_string()));
    }
    None
}

/// Parse DSML invoke payload:
/// ` name="get_weather"><dsml:parameter name="city" string="true">Paris</dsml:parameter>`
fn parse_dsml_invoke(raw: &str) -> Option<(String, String)> {
    let gt = raw.find('>')?;
    let header_attrs = &raw[..gt];
    let name = extract_xml_attr(header_attrs, "name")?;
    let mut cursor = &raw[gt + 1..];
    let mut args = serde_json::Map::new();
    while let Some(p_start) = cursor.find("<dsml:parameter") {
        let after_tag = &cursor[p_start + "<dsml:parameter".len()..];
        let Some(tag_end) = after_tag.find('>') else {
            break;
        };
        let attrs = &after_tag[..tag_end];
        let val_rest = &after_tag[tag_end + 1..];
        let Some(v_end) = val_rest.find("</dsml:parameter>") else {
            break;
        };
        let val_str = &val_rest[..v_end];
        if let Some(key) = extract_xml_attr(attrs, "name") {
            let force_str = extract_xml_attr(attrs, "string")
                .map(|v| v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            let json_val = if force_str {
                serde_json::Value::String(val_str.to_string())
            } else {
                serde_json::from_str::<serde_json::Value>(val_str.trim())
                    .unwrap_or_else(|_| serde_json::Value::String(val_str.to_string()))
            };
            args.insert(key, json_val);
        }
        cursor = &val_rest[v_end + "</dsml:parameter>".len()..];
    }
    Some((name, serde_json::Value::Object(args).to_string()))
}

fn extract_xml_attr(attrs: &str, key: &str) -> Option<String> {
    for (quote, pat) in [('"', format!("{key}=\"")), ('\'', format!("{key}='"))] {
        let mut search_from = 0usize;
        while let Some(rel) = attrs[search_from..].find(&pat) {
            let idx = search_from + rel;
            if idx == 0 || attrs.as_bytes()[idx - 1].is_ascii_whitespace() {
                let rest = &attrs[idx + pat.len()..];
                if let Some(end) = rest.find(quote) {
                    return Some(rest[..end].to_string());
                }
                break;
            }
            search_from = idx + pat.len();
        }
    }
    None
}

/// Find the byte end offset (exclusive) of a balanced JSON object `{...}` or array `[...]`.
fn find_balanced_json_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let first = *bytes.first()?;
    let (open, close) = match first {
        b'{' => (b'{', b'}'),
        b'[' => (b'[', b']'),
        _ => return None,
    };
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            c if c == open => depth += 1,
            c if c == close => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse bracketed `DELIMITED_ARGS_JSON` after `[TOOL_CALLS]`:
/// - `NAME[CALL_ID]ID[ARGS]{...}`
/// - `NAME[ARGS]{...}`
/// - `[{"name": "...", "arguments": {...}}]`
fn try_extract_delimited_args_json(
    buf: &str,
    tool_call_count: &mut usize,
) -> Option<(Vec<ParsedToolCall>, String)> {
    let trimmed_start = buf.trim_start();
    // JSON array form: `[TOOL_CALLS][{"name":...}]`
    if trimmed_start.starts_with('[') && !trimmed_start.starts_with("[ARGS]") && !trimmed_start.starts_with("[CALL_ID]") {
        let end = find_balanced_json_end(trimmed_start)?;
        let json_slice = &trimmed_start[..end];
        let rem = trimmed_start[end..].to_string();
        let val = serde_json::from_str::<serde_json::Value>(json_slice).ok()?;
        let arr = val.as_array()?;
        let mut calls = Vec::with_capacity(arr.len());
        for item in arr {
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("function")
                .to_string();
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{}", *tool_call_count));
            let args = match item.get("arguments").or_else(|| item.get("args")) {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_string(),
            };
            let idx = *tool_call_count;
            *tool_call_count += 1;
            calls.push(ParsedToolCall {
                index: idx,
                id,
                name,
                arguments: args,
            });
        }
        return Some((calls, rem));
    }

    // Delimited form: `NAME([CALL_ID]ID)?[ARGS]{...}`
    let args_marker = "[ARGS]";
    let args_idx = trimmed_start.find(args_marker)?;
    let header = &trimmed_start[..args_idx];
    let after_args = trimmed_start[args_idx + args_marker.len()..].trim_start();
    let json_end = find_balanced_json_end(after_args)?;
    let json_slice = &after_args[..json_end];
    let rem = after_args[json_end..].to_string();

    let (name, custom_id) = if let Some(cid_idx) = header.find("[CALL_ID]") {
        let n = header[..cid_idx].trim();
        let id = header[cid_idx + "[CALL_ID]".len()..].trim();
        (n.to_string(), (!id.is_empty()).then(|| id.to_string()))
    } else {
        (header.trim().to_string(), None)
    };
    let idx = *tool_call_count;
    *tool_call_count += 1;
    let call = ParsedToolCall {
        index: idx,
        id: custom_id.unwrap_or_else(|| format!("call_{idx}")),
        name: if name.is_empty() {
            "function".to_string()
        } else {
            name
        },
        arguments: json_slice.to_string(),
    };
    Some((vec![call], rem))
}

/// Parse tagged-call brace payload inside `<|tool_call>...<tool_call|>`:
/// `call:NAME{...}` supporting both standard JSON and `<|"|>` string delimiters +
/// unquoted object keys (`call:get_weather{city:<|"|>Paris<|"|>,days:3}`).
fn parse_tagged_call_brace(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    let rest = trimmed.strip_prefix("call:")?;
    let brace = rest.find('{')?;
    let name = rest[..brace].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let body = rest[brace..].trim();
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(body) {
        return Some((name, v.to_string()));
    }
    // Convert `<|"|>` string delimiters and unquoted keys into valid UTF-8 JSON.
    let normalized = normalize_delimited_call_args(body);
    let args = serde_json::from_str::<serde_json::Value>(&normalized)
        .map(|v| v.to_string())
        .unwrap_or(normalized);
    Some((name, args))
}

fn normalize_delimited_call_args(raw: &str) -> String {
    const DELIM: &str = "<|\"|>";
    let mut out = String::with_capacity(raw.len() + 16);
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut in_delim_str = false;
    let mut in_json_str = false;
    let mut escaped = false;
    let mut expect_key = false;

    while i < bytes.len() {
        if in_delim_str {
            if raw[i..].starts_with(DELIM) {
                out.push('"');
                in_delim_str = false;
                i += DELIM.len();
                continue;
            }
            let ch = raw[i..].chars().next().expect("valid UTF-8 char boundary");
            match ch {
                '"' => {
                    out.push_str("\\\"");
                    i += 1;
                }
                '\\' => {
                    let next_ch = raw[i + 1..].chars().next();
                    if let Some(esc @ ('"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' | 'u')) =
                        next_ch
                    {
                        out.push('\\');
                        out.push(esc);
                        i += 1 + esc.len_utf8();
                    } else {
                        out.push_str("\\\\");
                        i += 1;
                    }
                }
                '\n' => {
                    out.push_str("\\n");
                    i += 1;
                }
                '\r' => {
                    out.push_str("\\r");
                    i += 1;
                }
                '\t' => {
                    out.push_str("\\t");
                    i += 1;
                }
                _ => {
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
            continue;
        }

        if in_json_str {
            let ch = raw[i..].chars().next().expect("valid UTF-8 char boundary");
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_json_str = false;
            }
            i += ch.len_utf8();
            continue;
        }

        if raw[i..].starts_with(DELIM) {
            in_delim_str = true;
            expect_key = false;
            out.push('"');
            i += DELIM.len();
            continue;
        }

        let b = bytes[i];
        if b == b'"' {
            in_json_str = true;
            expect_key = false;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b'{' || b == b',' {
            expect_key = true;
            out.push(b as char);
            i += 1;
            continue;
        }
        if b == b':' {
            expect_key = false;
            out.push(':');
            i += 1;
            continue;
        }
        if expect_key && (b.is_ascii_alphabetic() || b == b'_') {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
            {
                i += 1;
            }
            let ident = &raw[start..i];
            let mut look = i;
            while look < bytes.len() && bytes[look].is_ascii_whitespace() {
                look += 1;
            }
            if look < bytes.len() && bytes[look] == b':' {
                out.push('"');
                out.push_str(ident);
                out.push('"');
                expect_key = false;
            } else {
                out.push_str(ident);
            }
            continue;
        }
        let ch = raw[i..].chars().next().expect("valid UTF-8 char boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Parse argument-tag tool payload format with declarative key/value tag delimiters:
/// `NAME\n{key_open}K{key_close}\n{val_open}V{val_close}...` (or bare `NAME` for zero-arg calls).
fn parse_argument_tags(
    raw: &str,
    key_open: &str,
    key_close: &str,
    val_open: &str,
    val_close: &str,
) -> Option<(String, String)> {
    let trimmed = raw.trim();
    let Some(first_key) = trimmed.find(key_open) else {
        if !trimmed.is_empty()
            && !trimmed.starts_with('{')
            && !trimmed.starts_with('<')
            && !trimmed.chars().any(char::is_whitespace)
        {
            return Some((trimmed.to_string(), "{}".to_string()));
        }
        return None;
    };
    let name = trimmed[..first_key].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut args = serde_json::Map::new();
    let mut cursor = &trimmed[first_key..];
    while let Some(k_start) = cursor.find(key_open) {
        let after_k = &cursor[k_start + key_open.len()..];
        let Some(k_end) = after_k.find(key_close) else {
            break;
        };
        let key = after_k[..k_end].trim().to_string();
        let after_k_close = &after_k[k_end + key_close.len()..];
        let Some(v_start) = after_k_close.find(val_open) else {
            break;
        };
        let after_v = &after_k_close[v_start + val_open.len()..];
        let Some(v_end) = after_v.find(val_close) else {
            break;
        };
        let val_str = after_v[..v_end].trim();
        let json_val = serde_json::from_str::<serde_json::Value>(val_str)
            .unwrap_or_else(|_| serde_json::Value::String(val_str.to_string()));
        if !key.is_empty() {
            args.insert(key, json_val);
        }
        cursor = &after_v[v_end + val_close.len()..];
    }
    Some((name, serde_json::Value::Object(args).to_string()))
}

/// Parse XML function-call tool payload format:
/// `<function=NAME><parameter=K>V</parameter>...</function>`.
fn parse_xml_function_call(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    let rest = trimmed.strip_prefix("<function=")?;
    let name_end = rest.find('>')?;
    let name = rest[..name_end].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let after_open = &rest[name_end + 1..];
    let body = after_open
        .trim_end()
        .strip_suffix("</function>")
        .unwrap_or(after_open);
    let mut args = serde_json::Map::new();
    let mut cursor = body;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_p = &cursor[p_start + "<parameter=".len()..];
        let Some(k_end) = after_p.find('>') else {
            break;
        };
        let key = after_p[..k_end].trim().to_string();
        let val_rest = &after_p[k_end + 1..];
        let Some(v_end) = val_rest.find("</parameter>") else {
            break;
        };
        let mut val_str = &val_rest[..v_end];
        if let Some(stripped) = val_str.strip_prefix('\n') {
            val_str = stripped;
        }
        if let Some(stripped) = val_str.strip_suffix('\n') {
            val_str = stripped;
        }
        let json_val = serde_json::from_str::<serde_json::Value>(val_str.trim())
            .unwrap_or_else(|_| serde_json::Value::String(val_str.to_string()));
        if !key.is_empty() {
            args.insert(key, json_val);
        }
        cursor = &val_rest[v_end + "</parameter>".len()..];
    }
    Some((name, serde_json::Value::Object(args).to_string()))
}

/// Drain the longest valid UTF-8 prefix from `buf`, keeping only an incomplete trailing
/// multi-byte sequence (1..=3 bytes) in `buf`.
fn drain_valid_utf8_prefix(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    let mut cursor = 0usize;
    while cursor < buf.len() {
        match std::str::from_utf8(&buf[cursor..]) {
            Ok(valid) => {
                out.push_str(valid);
                cursor = buf.len();
                break;
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                if valid_up_to > 0 {
                    // SAFETY: `from_utf8` verified `[cursor..cursor+valid_up_to]` is valid UTF-8.
                    let s = unsafe {
                        std::str::from_utf8_unchecked(&buf[cursor..cursor + valid_up_to])
                    };
                    out.push_str(s);
                    cursor += valid_up_to;
                }
                if let Some(error_len) = err.error_len() {
                    // Truly invalid byte sequence (not an incomplete suffix): skip cleanly with U+FFFD.
                    out.push('\u{FFFD}');
                    cursor += error_len;
                } else {
                    // Incomplete multi-byte UTF-8 sequence at tail -> keep in `buf` for next token!
                    break;
                }
            }
        }
    }
    if cursor > 0 {
        buf.drain(..cursor);
    }
    out
}

/// Length (in bytes) of the longest non-empty proper suffix of `text` that is a prefix of `marker`.
fn longest_partial_marker_suffix(text: &str, marker: &str) -> usize {
    if text.is_empty() || marker.len() <= 1 {
        return 0;
    }
    let max_k = text.len().min(marker.len() - 1);
    for k in (1..=max_k).rev() {
        let start = text.len() - k;
        if text.is_char_boundary(start) && marker.starts_with(&text[start..]) {
            return k;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use superalloy_ingot::proto::{ReasoningParser, ToolParser};

    fn tagged_xml_contract(wrapping_newlines: u32) -> FrontendContract {
        FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::XmlFunctionCall as i32,
                wrapping_newlines: 1,
                tag_separator: "\n".to_string(),
                ..ToolParser::default()
            }),
            reasoning: Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags as i32,
                open: "<think>".to_string(),
                close: "</think>".to_string(),
                wrapping_newlines,
                terminal_markers: vec![],
            }),
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: "<|im_start|>assistant\n".to_string(),
            message_end_markers: vec!["<|im_end|>".to_string()],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        }
    }

    fn tml_contract() -> FrontendContract {
        FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::TmlJson as i32,
                wrapping_newlines: 1,
                tag_separator: "\n".to_string(),
                ..ToolParser::default()
            }),
            // Intentionally set legacy ThinkTags here to verify TmlJson alone activates TMLv0!
            reasoning: Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags as i32,
                open: "<think>".to_string(),
                close: "</think>".to_string(),
                wrapping_newlines: 0,
                terminal_markers: vec![],
            }),
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: "assistant".to_string(),
            message_end_markers: vec!["<|im_end|>".to_string()],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        }
    }

    #[test]
    fn prompt_opened_think_routes_reasoning_and_consumes_close_without_leak() {
        let fc = tagged_xml_contract(1);
        let tok = NativeTokenizer::from_byte_table(
            400,
            &[(300, b"<think>"), (301, b"</think>")],
            vec![302],
        );

        let prompt_thinking = "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n";
        let toks = tok.encode(prompt_thinking);
        let start = detect_output_start(Some(&fc), prompt_thinking, &toks, &tok);
        assert_eq!(start, OutputStart::Reasoning);

        // Disabled thinking prompt ends with closed `<think>\n\n</think>\n\n` -> Content.
        let prompt_no_think =
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let toks_no = tok.encode(prompt_no_think);
        assert_eq!(
            detect_output_start(Some(&fc), prompt_no_think, &toks_no, &tok),
            OutputStart::Content
        );

        // Single-token gating: literal `</think>` spelled as byte subwords inside reasoning
        // must NOT prematurely close reasoning; only token 301 closes reasoning!
        let mut parser = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            start,
            Some(&tok),
        );
        let mut reasoning = String::new();
        let mut content = String::new();

        for &b in b"Note: avoid literal </think> tag.\n" {
            let d = parser.push_token(u32::from(b), &[b]).unwrap();
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
        }
        // Emit real close token 301 (`</think>`).
        let d_close = parser.push_token(301, b"</think>").unwrap();
        reasoning.push_str(&d_close.reasoning);
        content.push_str(&d_close.content);

        for &b in b"\nThe answer is 4." {
            let d = parser.push_token(u32::from(b), &[b]).unwrap();
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
        }
        let d_end = parser.finish().unwrap();
        reasoning.push_str(&d_end.reasoning);
        content.push_str(&d_end.content);

        assert_eq!(reasoning, "Note: avoid literal </think> tag.");
        assert_eq!(content, "The answer is 4.");
        assert!(!content.contains("</think>"));
    }

    #[test]
    fn tmlv0_parses_thinking_content_tool_and_stops_on_end_sampling() {
        let fc = tml_contract();
        let entries: Vec<(u32, &[u8])> = TML_CONTROL_MARKERS
            .iter()
            .enumerate()
            .map(|(i, m)| (300 + i as u32, m.as_bytes()))
            .collect();
        let tok = NativeTokenizer::from_byte_table(400, &entries, vec![312]);
        let id = |m: &str| tok.single_token_id(m).expect("single token");

        // Prompt ends with `<|message_model|>` -> TmlHeader.
        let prompt_toks = vec![id(TML_USER), id(TML_TEXT), b'h' as u32, id(TML_END), id(TML_MODEL)];
        let start = detect_output_start(Some(&fc), "", &prompt_toks, &tok);
        assert_eq!(start, OutputStart::TmlHeader);

        let mut parser = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            start,
            Some(&tok),
        );
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tools = Vec::new();
        let mut matched_stop = false;

        let mut push_piece = |piece: &str, is_ctrl: bool| {
            if is_ctrl {
                let tid = id(piece);
                let d = parser.push_token(tid, piece.as_bytes()).unwrap();
                reasoning.push_str(&d.reasoning);
                content.push_str(&d.content);
                tools.extend(d.tool_calls);
                matched_stop |= d.matched_stop;
            } else {
                for &b in piece.as_bytes() {
                    let d = parser.push_token(u32::from(b), &[b]).unwrap();
                    reasoning.push_str(&d.reasoning);
                    content.push_str(&d.content);
                    tools.extend(d.tool_calls);
                    matched_stop |= d.matched_stop;
                }
            }
        };

        // Frame 1: thinking
        push_piece(TML_THINK, true);
        push_piece("Step 1: compute.", false);
        push_piece(TML_END, true);
        // Frame 2: JSON tool call
        push_piece(TML_MODEL, true);
        push_piece("lookup", false);
        push_piece(TML_JSON_CALL, true);
        push_piece(r#"{"name":"lookup","args":{"q":"rust"}}"#, false);
        push_piece(TML_END, true);
        // Frame 3: visible text
        push_piece(TML_MODEL, true);
        push_piece(TML_TEXT, true);
        push_piece("Final answer.", false);
        push_piece(TML_END, true);
        // Turn end
        push_piece(TML_TURN_END, true);

        assert!(matched_stop);
        assert!(parser.is_stopped());
        assert_eq!(reasoning, "Step 1: compute.");
        assert_eq!(content, "Final answer.");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "lookup");
        assert_eq!(tools[0].arguments, r#"{"q":"rust"}"#);
    }

    #[test]
    fn xml_function_call_parses_typed_parameters() {
        let fc = tagged_xml_contract(0);
        let mut parser = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        );
        let stream = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let mut tools = Vec::new();
        for &b in stream.as_bytes() {
            let d = parser.push_token(u32::from(b), &[b]).unwrap();
            tools.extend(d.tool_calls);
        }
        let tail = parser.finish().unwrap();
        tools.extend(tail.tool_calls);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        let parsed: serde_json::Value = serde_json::from_str(&tools[0].arguments).unwrap();
        assert_eq!(parsed["city"], "Paris");
        assert_eq!(parsed["days"], 3);
    }

    #[test]
    fn dsml_delimited_args_tagged_call_brace_and_argument_tags_parsers() {
        let make_tool_fc = |kind: ToolParserKind| FrontendContract {
            tools: Some(ToolParser {
                kind: kind as i32,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                ..ToolParser::default()
            }),
            reasoning: None,
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: String::new(),
            message_end_markers: vec![],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        };

        // 1. DSML with attributes & typed parameters
        let dsml_fc = make_tool_fc(ToolParserKind::Dsml);
        let mut p = StreamingOutputParser::from_contract(
            Some(&dsml_fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        );
        let dsml_stream = r#"Checking:<dsml:invoke name="get_weather"><dsml:parameter name="city" string="true">Paris</dsml:parameter><dsml:parameter name="days" string="false">3</dsml:parameter></dsml:invoke>"#;
        let mut tools = Vec::new();
        let mut content = String::new();
        for &b in dsml_stream.as_bytes() {
            let d = p.push_token(u32::from(b), &[b]).unwrap();
            content.push_str(&d.content);
            tools.extend(d.tool_calls);
        }
        let tail = p.finish().unwrap();
        content.push_str(&tail.content);
        tools.extend(tail.tool_calls);
        assert_eq!(content, "Checking:");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        let args: serde_json::Value = serde_json::from_str(&tools[0].arguments).unwrap();
        assert_eq!(args["city"], "Paris");
        assert_eq!(args["days"], 3);

        // 2. DelimitedArgsJson (`[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}`) via ToolParserKind enum
        let delim_fc = make_tool_fc(ToolParserKind::DelimitedArgsJson);
        let mut pm = StreamingOutputParser::from_contract(
            Some(&delim_fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        );
        let m_stream = r#"[TOOL_CALLS]lookup[CALL_ID]abc123[ARGS]{"q":"metal 4"}done"#;
        let mut m_tools = Vec::new();
        let mut m_content = String::new();
        for &b in m_stream.as_bytes() {
            let d = pm.push_token(u32::from(b), &[b]).unwrap();
            m_content.push_str(&d.content);
            m_tools.extend(d.tool_calls);
        }
        let tail = pm.finish().unwrap();
        m_content.push_str(&tail.content);
        m_tools.extend(tail.tool_calls);
        assert_eq!(m_tools.len(), 1);
        assert_eq!(m_tools[0].name, "lookup");
        assert_eq!(m_tools[0].id, "abc123");
        assert_eq!(m_tools[0].arguments, r#"{"q":"metal 4"}"#);
        assert_eq!(m_content, "done");

        // 3. TaggedCallBrace (`<|tool_call>call:NAME{...}<tool_call|>`) with UTF-8 + embedded quotes
        let brace_fc = make_tool_fc(ToolParserKind::TaggedCallBrace);
        let mut pg = StreamingOutputParser::from_contract(
            Some(&brace_fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        );
        let g_stream = r#"<|tool_call>call:translate{cafe:<|"|>Café<|"|>,city:<|"|>東京<|"|>,quote:<|"|>He said "hi"<|"|>,days:5}<tool_call|>"#;
        let mut g_tools = Vec::new();
        for &b in g_stream.as_bytes() {
            let d = pg.push_token(u32::from(b), &[b]).unwrap();
            g_tools.extend(d.tool_calls);
        }
        g_tools.extend(pg.finish().unwrap().tool_calls);
        assert_eq!(g_tools.len(), 1);
        assert_eq!(g_tools[0].name, "translate");
        let g_args: serde_json::Value = serde_json::from_str(&g_tools[0].arguments).unwrap();
        assert_eq!(g_args["cafe"], "Café");
        assert_eq!(g_args["city"], "東京");
        assert_eq!(g_args["quote"], r#"He said "hi""#);
        assert_eq!(g_args["days"], 5);

        // 4. ArgumentTags (`<tool_call>NAME\n<arg_key>...</arg_key><arg_value>...</arg_value></tool_call>`)
        let arg_tags_fc = make_tool_fc(ToolParserKind::ArgumentTags);
        let mut pa = StreamingOutputParser::from_contract(
            Some(&arg_tags_fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        );
        let a_stream = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Kyoto</arg_value>\n<arg_key>days</arg_key>\n<arg_value>2</arg_value>\n</tool_call>";
        let mut a_tools = Vec::new();
        for &b in a_stream.as_bytes() {
            let d = pa.push_token(u32::from(b), &[b]).unwrap();
            a_tools.extend(d.tool_calls);
        }
        a_tools.extend(pa.finish().unwrap().tool_calls);
        assert_eq!(a_tools.len(), 1);
        assert_eq!(a_tools[0].name, "get_weather");
        let a_args: serde_json::Value = serde_json::from_str(&a_tools[0].arguments).unwrap();
        assert_eq!(a_args["city"], "Kyoto");
        assert_eq!(a_args["days"], 2);
    }

    #[test]
    fn disable_tool_parsing_suppresses_tagged_and_tml_tool_calls() {
        let fc = tagged_xml_contract(0);
        let mut p = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        )
        .with_tool_parsing_disabled(true);
        let raw = r#"<tool_call>{"name":"echo","arguments":{"x":1}}</tool_call>"#;
        let d = p.push_token(1, raw.as_bytes()).unwrap();
        let tail = p.finish().unwrap();
        assert!(d.tool_calls.is_empty() && tail.tool_calls.is_empty());
        assert_eq!(format!("{}{}", d.content, tail.content), raw);

        // TMLv0 with tool parsing disabled emits invocation payload as content.
        let tml_fc = tml_contract();
        let mut pt = StreamingOutputParser::from_contract(
            Some(&tml_fc),
            false,
            StopConfig::default(),
            OutputStart::TmlTool,
            None,
        )
        .with_tool_parsing_disabled(true);
        let body = r#"{"name":"lookup","args":{"q":"rust"}}"#;
        let d1 = pt.push_token(1, body.as_bytes()).unwrap();
        let d2 = pt.finish().unwrap();
        assert!(d1.tool_calls.is_empty() && d2.tool_calls.is_empty());
        assert_eq!(format!("{}{}", d1.content, d2.content), body);
    }

    #[test]
    fn drain_pending_orders_markers_before_later_stops_suppresses_tool_stops_and_flushes_token_stops() {
        let fc = tagged_xml_contract(0);
        // 1. `thought</think>answerSTOP` pushed in one token: `</think>` MUST win before `STOP`!
        let stops = StopConfig::new(vec![vec![999]], vec!["STOP".to_string()]).unwrap();
        let mut p = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            stops.clone(),
            OutputStart::Reasoning,
            None,
        );
        let d = p.push_token(1, b"thought</think>answerSTOPtail").unwrap();
        assert_eq!(d.reasoning, "thought");
        assert_eq!(d.content, "answer");
        assert!(d.matched_stop);

        // 2. String stop inside `ParserMode::Tool` is suppressed so tool call completes cleanly!
        let mut p_tool = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            stops.clone(),
            OutputStart::Content,
            None,
        );
        let d = p_tool
            .push_token(1, br#"<tool_call>{"name":"echo","arguments":{"s":"STOP"}}</tool_call>ok"#)
            .unwrap();
        assert!(!d.matched_stop);
        assert_eq!(d.tool_calls.len(), 1);
        assert_eq!(d.content, "ok");

        // 3. Token stop flushes held-back partial-marker `text_pending` ("hi <") before stopping!
        let mut p_tok = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            stops,
            OutputStart::Content,
            None,
        );
        let d1 = p_tok.push_token(1, b"hi <").unwrap();
        assert_eq!(d1.content, "hi "); // `<` held back as partial `<tool_call>`
        let d2 = p_tok.push_token(999, b"EOS").unwrap();
        assert!(d2.matched_stop);
        assert_eq!(d2.content, "<", "held-back text_pending must flush before token stop");

        // 4. TML_USER starts with `model: false` (non-model header does not emit visible text).
        assert_eq!(tml_start_for_marker(TML_USER), OutputStart::TmlNonModelHeader);
        assert_eq!(tml_start_for_marker(TML_SYSTEM), OutputStart::TmlNonModelHeader);
        assert_eq!(tml_start_for_marker(TML_TOOL), OutputStart::TmlNonModelHeader);
        assert_eq!(tml_start_for_marker(TML_MODEL), OutputStart::TmlHeader);
    }

    #[test]
    fn thinking_token_budget_enforced_from_content_start_with_dynamic_think_open() {
        let fc = tagged_xml_contract(0);
        // Starts in OutputStart::Content (NOT Reasoning!), model emits `<think>` itself, budget = 3 tokens.
        let mut p = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        )
        .with_thinking_token_budget(Some(3));

        let mut reasoning = String::new();
        let mut content = String::new();
        let pieces: &[&[u8]] = &[
            b"<think>",
            b"t1 ",
            b"t2 ",
            b"t3 ",
            b"t4_over_budget ",
            b"t5_over_budget",
            b"</think>",
            b"Final answer.",
        ];
        for (i, piece) in pieces.iter().enumerate() {
            let d = p.push_token(i as u32 + 10, piece).unwrap();
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
        }
        let tail = p.finish().unwrap();
        reasoning.push_str(&tail.reasoning);
        content.push_str(&tail.content);

        assert!(p.thinking_budget_exhausted());
        assert_eq!(reasoning, "t1 t2 t3 ");
        assert_eq!(content, "Final answer.");
    }

    fn recipient_headers_atem_contract() -> FrontendContract {
        FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::Atem as i32,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                ..ToolParser::default()
            }),
            reasoning: Some(ReasoningParser {
                kind: ReasoningParserKind::RecipientHeaders as i32,
                open: String::new(),
                close: String::new(),
                wrapping_newlines: 0,
                terminal_markers: vec![],
            }),
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: "<|start|>assistant".to_string(),
            message_end_markers: vec!["<|eom|>".to_string(), "<|eot|>".to_string()],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        }
    }

    /// Helper: feed raw UTF-8 bytes in varying 1..=3-byte chunks (splitting UTF-8 sequences and XML tags!).
    fn push_chunked_1_to_3(
        parser: &mut StreamingOutputParser,
        stream: &str,
    ) -> (String, String, Vec<ParsedToolCall>, bool) {
        let bytes = stream.as_bytes();
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tools = Vec::new();
        let mut matched_stop = false;
        let mut idx = 0usize;
        let mut step = 0usize;
        while idx < bytes.len() {
            let chunk_len = (step % 3) + 1;
            let end = (idx + chunk_len).min(bytes.len());
            let d = parser
                .push_token(1000 + step as u32, &bytes[idx..end])
                .unwrap();
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
            tools.extend(d.tool_calls);
            matched_stop |= d.matched_stop;
            idx = end;
            step += 1;
        }
        let tail = parser.finish().unwrap();
        reasoning.push_str(&tail.reasoning);
        content.push_str(&tail.content);
        tools.extend(tail.tool_calls);
        matched_stop |= tail.matched_stop;
        (reasoning, content, tools, matched_stop)
    }

    #[test]
    fn recipient_headers_prompt_opened_self_to_bash_pr1313_to_user_eot_chunked() {
        let fc = recipient_headers_atem_contract();
        let tok = NativeTokenizer::from_byte_table(400, &[], vec![399]);

        // Prompt ends inside `<|start|>assistant to=self<|message|>` -> RecipientReasoning.
        let prompt = "<|start|>user<|message|>List files<|eot|><|start|>assistant to=self<|message|>";
        let start = detect_output_start(Some(&fc), prompt, &[], &tok);
        assert_eq!(start, OutputStart::RecipientReasoning);

        // Prompt ending in `<|start|>assistant<|message|>` or `to=user` -> RecipientContent.
        assert_eq!(
            detect_output_start(Some(&fc), "<|start|>assistant<|message|>", &[], &tok),
            OutputStart::RecipientContent
        );
        assert_eq!(
            detect_output_start(Some(&fc), "<|start|>assistant to=user<|message|>", &[], &tok),
            OutputStart::RecipientContent
        );
        assert_eq!(
            detect_output_start(Some(&fc), "<|start|>assistant", &[], &tok),
            OutputStart::RecipientHeader
        );
        let prompt_tool = "<|start|>assistant to=bash<|message|>";
        assert_eq!(
            detect_output_start(Some(&fc), prompt_tool, &[], &tok),
            OutputStart::RecipientTool
        );
        assert_eq!(
            detect_recipient_start_name(Some(&fc), prompt_tool).as_deref(),
            Some("bash")
        );

        let mut parser = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            start,
            None,
        )
        .with_registered_tool_names(vec!["bash".to_string(), "search".to_string()]);

        // Multi-frame stream: prompt-opened `to=self` reasoning -> `<|eom|>` (non-terminal!) ->
        // `to=bash` with `<atem:invoke name="bash.exec">` (`#1313`) -> `<|eom|>` ->
        // `to=user` final answer -> `<|eot|>` (terminal!).
        let stream = concat!(
            "Need to inspect workspace café 東京.",
            "<|eom|>",
            "<|start|>assistant to=bash<|message|>",
            "<atem:call>\n",
            "  <atem:invoke name=\"bash.exec\">\n",
            "    <atem:parameter name=\"cmd\">ls -la /tmp</atem:parameter>\n",
            "    <atem:parameter name=\"timeout\">30</atem:parameter>\n",
            "    <atem:parameter name=\"code\" string=\"true\">42</atem:parameter>\n",
            "    <atem:parameter name=\"dry_run\">false</atem:parameter>\n",
            "  </atem:invoke>\n",
            "</atem:call>",
            "<|eom|>\n",
            "<|start|>assistant to=user<|message|>",
            "Listed files in 日本語 🚀.",
            "<|eot|>TRAILING_IGNORED"
        );

        let (reasoning, content, tools, matched_stop) = push_chunked_1_to_3(&mut parser, stream);

        assert!(matched_stop);
        assert!(parser.is_stopped());
        assert_eq!(reasoning, "Need to inspect workspace café 東京.");
        assert_eq!(content, "Listed files in 日本語 🚀.");
        assert!(!content.contains("TRAILING_IGNORED"));
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "bash", "PR #1313 must resolve bash.exec -> bash");
        let args: serde_json::Value = serde_json::from_str(&tools[0].arguments).unwrap();
        assert_eq!(args["cmd"], "ls -la /tmp");
        assert_eq!(args["timeout"], 30);
        assert_eq!(args["code"], "42");
        assert!(args["code"].is_string(), "string=\"true\" must keep numeric literal as JSON string");
        assert_eq!(args["dry_run"], false);
    }

    #[test]
    fn atem_pr1291_doubled_bare_tool_and_pr1313_precedence_rules() {
        // Exact match beats #1291 and #1313.
        assert_eq!(
            normalize_atem_tool_name(
                "bash.exec",
                Some("bash"),
                &["bash".to_string(), "bash.exec".to_string()]
            ),
            "bash.exec"
        );
        assert_eq!(
            normalize_atem_tool_name(
                "search.search",
                Some("search"),
                &["search.search".to_string()]
            ),
            "search.search"
        );

        // PR #1291: doubled bare-tool name (`search.search` -> `search`, `bash.bash` -> `bash`).
        assert_eq!(
            normalize_atem_tool_name("search.search", Some("functions"), &["search".to_string()]),
            "search"
        );
        assert_eq!(
            normalize_atem_tool_name("bash.bash", Some("bash"), &["other".to_string()]),
            "bash"
        );
        // Unregistered doubled name with unrelated recipient stays untouched when registered list is non-empty.
        assert_eq!(
            normalize_atem_tool_name("foo.foo", Some("functions"), &["search".to_string()]),
            "foo.foo"
        );

        // PR #1313: bare-recipient single-segment suffix (`to=bash` + `bash.exec` -> `bash`).
        assert_eq!(
            normalize_atem_tool_name("bash.exec", Some("bash"), &["bash".to_string()]),
            "bash"
        );
        assert_eq!(
            normalize_atem_tool_name(
                "bash.exec",
                Some("bash"),
                &["bash".to_string(), "grep".to_string()]
            ),
            "bash"
        );
        // PR #1313 negative guard 1: do NOT collapse if ANY registered tool shares `<recipient>.` namespace.
        assert_eq!(
            normalize_atem_tool_name(
                "bash.exec",
                Some("bash"),
                &["bash".to_string(), "bash.run".to_string()]
            ),
            "bash.exec"
        );
        // PR #1313 negative guard 2: do NOT collapse if `<suffix>` is itself another distinct registered tool.
        assert_eq!(
            normalize_atem_tool_name(
                "bash.grep",
                Some("bash"),
                &["bash".to_string(), "grep".to_string()]
            ),
            "bash.grep"
        );
        // PR #1291 doubled bare tool (`bash.bash` -> `bash`) still normalizes when other tools exist.
        assert_eq!(
            normalize_atem_tool_name(
                "bash.bash",
                Some("bash"),
                &["bash".to_string(), "grep".to_string()]
            ),
            "bash"
        );
        // Empty registered tools fallback still normalizes bare recipient `bash.exec` -> `bash`,
        // but does NOT rewrite `functions.get_weather` -> `functions` or multi-segment `bash.a.b`!
        assert_eq!(normalize_atem_tool_name("bash.exec", Some("bash"), &[]), "bash");
        assert_eq!(
            normalize_atem_tool_name("functions.get_weather", Some("functions"), &[]),
            "functions.get_weather"
        );
        assert_eq!(
            normalize_atem_tool_name("bash.a.b", Some("bash"), &["bash".to_string()]),
            "bash.a.b"
        );
        // Non-bare recipient (contains `.`) is not rewritten by #1313.
        assert_eq!(
            normalize_atem_tool_name("ns.tool.run", Some("ns.tool"), &[]),
            "ns.tool.run"
        );

        // End-to-end streaming test with multiple invocations + #1291 doubled `search.search` + self-closing tag.
        let fc = recipient_headers_atem_contract();
        let mut parser = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::RecipientFrame,
            None,
        )
        .with_registered_tool_names(vec!["search".to_string(), "ping".to_string()]);

        let stream = concat!(
            "<|start|>assistant to=functions<|message|>",
            "<atem:invoke name=\"search.search\">",
            "<atem:parameter name=\"q\">superalloy metal 4</atem:parameter>",
            "<atem:parameter name=\"limit\">5</atem:parameter>",
            "<atem:parameter name=\"tags\">[\"gpu\",\"nax\"]</atem:parameter>",
            "<atem:parameter name=\"id\" string=\"true\">007</atem:parameter>",
            "</atem:invoke>",
            "<atem:invoke name=\"ping\"/>",
            "<|eom|>",
            "<|start|>assistant<|message|>All done.<|end_of_text|>"
        );

        let (reasoning, content, tools, matched_stop) = push_chunked_1_to_3(&mut parser, stream);
        assert!(matched_stop);
        assert!(reasoning.is_empty());
        assert_eq!(content, "All done.");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "search");
        let args0: serde_json::Value = serde_json::from_str(&tools[0].arguments).unwrap();
        assert_eq!(args0["q"], "superalloy metal 4");
        assert_eq!(args0["limit"], 5);
        assert_eq!(args0["tags"], serde_json::json!(["gpu", "nax"]));
        assert_eq!(args0["id"], "007");
        assert_eq!(tools[1].name, "ping");
        assert_eq!(tools[1].arguments, "{}");
    }

    #[test]
    fn recipient_headers_single_token_gating_and_disable_tool_parsing() {
        let fc = recipient_headers_atem_contract();
        let tok = NativeTokenizer::from_byte_table(
            400,
            &[
                (310, RH_START.as_bytes()),
                (311, RH_MESSAGE.as_bytes()),
                (312, RH_EOM.as_bytes()),
                (313, RH_EOT.as_bytes()),
                (314, RH_END_OF_TEXT.as_bytes()),
            ],
            vec![313, 314],
        );

        // 1. Single-token control gating: literal `<|eom|>` spelled as byte subwords inside
        //    reasoning must NOT close the frame; only real token 312 closes the frame!
        let mut p = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::RecipientReasoning,
            Some(&tok),
        );
        let mut reasoning = String::new();
        let mut content = String::new();
        for &b in b"Literal <|eom|> stays in reasoning." {
            let d = p.push_token(u32::from(b), &[b]).unwrap();
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
        }
        assert!(p.in_reasoning_mode());
        let _ = p.push_token(312, RH_EOM.as_bytes()).unwrap();
        assert!(!p.in_reasoning_mode());
        assert!(!p.is_stopped(), "<|eom|> must NOT stop generation");
        let _ = p.push_token(310, RH_START.as_bytes()).unwrap();
        for &b in b"assistant to=user" {
            let _ = p.push_token(u32::from(b), &[b]).unwrap();
        }
        let _ = p.push_token(311, RH_MESSAGE.as_bytes()).unwrap();
        for &b in b"Visible answer" {
            let d = p.push_token(u32::from(b), &[b]).unwrap();
            content.push_str(&d.content);
        }
        let d_eot = p.push_token(313, RH_EOT.as_bytes()).unwrap();
        assert!(d_eot.matched_stop);
        assert!(p.is_stopped());
        assert_eq!(reasoning, "Literal <|eom|> stays in reasoning.");
        assert_eq!(content, "Visible answer");

        // 2. `disable_tool_parsing = true` suppresses ATEM parsing in RecipientHeaders & standalone ATEM.
        let mut p_disabled = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::RecipientFrame,
            None,
        )
        .with_tool_parsing_disabled(true);
        let raw_tool_body = "<atem:invoke name=\"bash.exec\"><atem:parameter name=\"cmd\">pwd</atem:parameter></atem:invoke>";
        let stream = format!("<|start|>assistant to=bash<|message|>{raw_tool_body}<|eom|><|eot|>");
        let (_, disabled_content, disabled_tools, disabled_stop) =
            push_chunked_1_to_3(&mut p_disabled, &stream);
        assert!(disabled_stop);
        assert!(disabled_tools.is_empty());
        assert_eq!(disabled_content, raw_tool_body);

        // 3. Standalone ToolParserKind::Atem (without RecipientHeaders) works with `<atem:call>` & `disable_tool_parsing`.
        let standalone_fc = FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::Atem as i32,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                ..ToolParser::default()
            }),
            reasoning: None,
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: String::new(),
            message_end_markers: vec![],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        };
        let mut p_standalone = StreamingOutputParser::from_contract(
            Some(&standalone_fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        )
        .with_registered_tool_names(vec!["search".to_string()]);
        let standalone_stream = "Checking: <atem:call><atem:invoke name=\"search.search\"><atem:parameter name=\"q\">hi</atem:parameter></atem:invoke></atem:call> done.";
        let (_, sc, st, _) = push_chunked_1_to_3(&mut p_standalone, standalone_stream);
        assert_eq!(sc, "Checking:  done.");
        assert_eq!(st.len(), 1);
        assert_eq!(st[0].name, "search");
        assert_eq!(st[0].arguments, r#"{"q":"hi"}"#);

        // 4. `<atem:function_calls>...</atem:function_calls>` wrapper must NEVER leak
        //    `</atem:function_calls>` into content (both RecipientHeaders frames and inline).
        let fc_rh = recipient_headers_atem_contract();
        let mut p_fc = StreamingOutputParser::from_contract(
            Some(&fc_rh),
            false,
            StopConfig::default(),
            OutputStart::RecipientFrame,
            None,
        )
        .with_registered_tool_names(vec!["get_weather".to_string()]);
        let fc_stream = concat!(
            "<|start|>assistant to=self<|message|>Check weather.<|eom|>",
            "<|start|>assistant to=commentary<|message|>I'll check Tokyo.<|eom|>",
            "<|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Tokyo</atem:parameter></atem:invoke></atem:function_calls>",
            "<|eom|><|eot|>"
        );
        let (fcr, fcc, fct, fc_stop) = push_chunked_1_to_3(&mut p_fc, fc_stream);
        assert!(fc_stop);
        assert_eq!(fcr, "Check weather.");
        assert_eq!(fcc, "I'll check Tokyo.");
        assert_eq!(fct.len(), 1);
        assert_eq!(fct[0].name, "get_weather");
        assert_eq!(fct[0].arguments, r#"{"city":"Tokyo"}"#);

        // Also test inline `<atem:function_calls>` inside `to=user` content body.
        let mut p_fc_inline = StreamingOutputParser::from_contract(
            Some(&fc_rh),
            false,
            StopConfig::default(),
            OutputStart::RecipientFrame,
            None,
        )
        .with_registered_tool_names(vec!["get_weather".to_string()]);
        let fc_inline = concat!(
            "<|start|>assistant<|message|>Checking Tokyo.",
            "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Tokyo</atem:parameter></atem:invoke></atem:function_calls>",
            "<|eot|>"
        );
        let (_, fic, fit, fi_stop) = push_chunked_1_to_3(&mut p_fc_inline, fc_inline);
        assert!(fi_stop);
        assert_eq!(fic, "Checking Tokyo.");
        assert_eq!(fit.len(), 1);
        assert_eq!(fit[0].name, "get_weather");
        assert_eq!(fit[0].arguments, r#"{"city":"Tokyo"}"#);
    }

    #[test]
    fn standalone_atem_function_calls_wrapper_parses_cleanly() {
        // Non-RecipientHeaders `ToolParserKind::Atem` path with `<atem:function_calls>` wrapper.
        let standalone_fc = FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::Atem as i32,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                ..ToolParser::default()
            }),
            reasoning: None,
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: String::new(),
            message_end_markers: vec![],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        };
        let mut parser = StreamingOutputParser::from_contract(
            Some(&standalone_fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        )
        .with_registered_tool_names(vec!["get_weather".to_string(), "search".to_string()]);
        let stream = concat!(
            "Checking: ",
            "<atem:function_calls>",
            "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Tokyo</atem:parameter></atem:invoke>",
            "<atem:invoke name=\"search.search\"><atem:parameter name=\"q\">forecast</atem:parameter></atem:invoke>",
            "</atem:function_calls>",
            " done."
        );
        let (reasoning, content, tools, stopped) = push_chunked_1_to_3(&mut parser, stream);
        assert!(!stopped);
        assert!(reasoning.is_empty());
        assert_eq!(content, "Checking:  done.");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "get_weather");
        assert_eq!(tools[0].arguments, r#"{"city":"Tokyo"}"#);
        assert_eq!(tools[1].name, "search");
        assert_eq!(tools[1].arguments, r#"{"q":"forecast"}"#);
    }

    #[test]
    fn recipient_headers_eom_never_terminates_even_if_listed_in_terminal_markers() {
        let mut fc = recipient_headers_atem_contract();
        fc.reasoning.as_mut().unwrap().terminal_markers =
            vec!["<|eom|>".to_string(), "<|eot|>".to_string()];

        // 1. Text-fallback mode: `<|eom|>` MUST transition to Frame without stopping; `<|eot|>` stops.
        let mut p = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::RecipientFrame,
            None,
        );
        let d1 = p
            .push_token(1, b"<|start|>assistant to=self<|message|>thinking<|eom|>")
            .unwrap();
        assert!(!d1.matched_stop, "<|eom|> must never set matched_stop");
        assert!(!p.is_stopped(), "<|eom|> must never stop generation");
        assert_eq!(d1.reasoning, "thinking");

        let d2 = p
            .push_token(2, b"<|start|>assistant<|message|>final answer<|eot|>IGNORED")
            .unwrap();
        assert!(d2.matched_stop, "<|eot|> must terminate generation");
        assert!(p.is_stopped());
        assert_eq!(d2.content, "final answer");

        // 2. Single-token control gating mode: same guarantee.
        let tok = NativeTokenizer::from_byte_table(
            400,
            &[
                (310, RH_START.as_bytes()),
                (311, RH_MESSAGE.as_bytes()),
                (312, RH_EOM.as_bytes()),
                (313, RH_EOT.as_bytes()),
            ],
            vec![313],
        );
        let mut p_tok = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::RecipientReasoning,
            Some(&tok),
        );
        let d_t = p_tok.push_token(40, b"step").unwrap();
        assert_eq!(d_t.reasoning, "step");
        let d_eom = p_tok.push_token(312, RH_EOM.as_bytes()).unwrap();
        assert!(!d_eom.matched_stop);
        assert!(!p_tok.is_stopped());
        let _ = p_tok.push_token(310, RH_START.as_bytes()).unwrap();
        let _ = p_tok.push_token(41, b"assistant").unwrap();
        let _ = p_tok.push_token(311, RH_MESSAGE.as_bytes()).unwrap();
        let d_ans = p_tok.push_token(42, b"done").unwrap();
        assert_eq!(d_ans.content, "done");
        let d_eot = p_tok.push_token(313, RH_EOT.as_bytes()).unwrap();
        assert!(d_eot.matched_stop);
        assert!(p_tok.is_stopped());
    }

    #[test]
    fn recipient_headers_inline_atem_utf8_single_chunk_no_panic() {
        let fc = recipient_headers_atem_contract();
        let mut parser = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::RecipientFrame,
            None,
        );

        let chunk = "<|start|>assistant<|message|><atem:invoke name=\"ping\"/> 日本語<|eom|><|start|>assistant<|message|>ok<|eot|>";
        let delta = parser.push_token(1, chunk.as_bytes()).unwrap();
        let tail = parser.finish().unwrap();

        let content = format!("{}{}", delta.content, tail.content);
        let mut tools = delta.tool_calls;
        tools.extend(tail.tool_calls);

        assert!(delta.matched_stop);
        assert!(parser.is_stopped());
        assert_eq!(content, " 日本語ok");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "ping");
        assert_eq!(tools[0].arguments, "{}");

        // Also verify `<atem:call>...</atem:call>` followed by multi-byte UTF-8 and a second inline
        // `<atem:invoke>` before `<|eom|>` in a single chunk.
        let mut parser2 = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::RecipientFrame,
            None,
        );
        let chunk2 = "<|start|>assistant<|message|><atem:call><atem:invoke name=\"a\"/></atem:call> 東京 <atem:invoke name=\"b\"/> 漢字<|eom|><|start|>assistant<|message|>fin<|eot|>";
        let d2 = parser2.push_token(1, chunk2.as_bytes()).unwrap();
        assert!(d2.matched_stop);
        assert_eq!(d2.content, " 東京  漢字fin");
        assert_eq!(d2.tool_calls.len(), 2);
        assert_eq!(d2.tool_calls[0].name, "a");
        assert_eq!(d2.tool_calls[1].name, "b");
    }

    #[test]
    fn extract_xml_attr_requires_attribute_boundary() {
        assert_eq!(extract_xml_attr("filename=\"a.txt\"", "name"), None);
        assert_eq!(extract_xml_attr("filename='a.txt'", "name"), None);
        assert_eq!(
            extract_xml_attr("filename=\"a.txt\" name=\"real\"", "name"),
            Some("real".to_string())
        );
        assert_eq!(
            extract_xml_attr("name=\"at_start\"", "name"),
            Some("at_start".to_string())
        );
        assert_eq!(extract_xml_attr("is_string=\"true\"", "string"), None);
        assert_eq!(extract_xml_attr("is_string='true'", "string"), None);
        assert_eq!(
            extract_xml_attr("is_string=\"true\" string=\"false\"", "string"),
            Some("false".to_string())
        );
        assert_eq!(
            extract_xml_attr(" name=\"count\" is_string=\"true\"", "string"),
            None
        );

        // End-to-end ATEM parameter check: `is_string="true"` must NOT coerce numeric 42 to string.
        let buf = "<atem:invoke filename=\"wrong\" name=\"calc\"><atem:parameter name=\"n\" is_string=\"true\">42</atem:parameter><atem:parameter name=\"s\" is_string=\"false\" string=\"true\">42</atem:parameter></atem:invoke>";
        let (_, _, name, args_json) = extract_next_atem_invoke(buf).unwrap();
        assert_eq!(name, "calc");
        let args: serde_json::Value = serde_json::from_str(&args_json).unwrap();
        assert_eq!(args["n"], 42);
        assert!(args["n"].is_number());
        assert_eq!(args["s"], "42");
        assert!(args["s"].is_string());
    }

    #[test]
    fn extract_next_atem_invoke_skips_nameless_invokes_without_stalling() {
        // Direct extractor tests: self-closing and paired invokes missing `name` are skipped.
        let buf = concat!(
            "<atem:invoke filename=\"a.txt\"/>",
            "<atem:invoke foo=\"bar\"><atem:parameter name=\"x\">1</atem:parameter></atem:invoke>",
            "<atem:invoke name=\"ping\"/>",
            "<atem:invoke name=\"search\"><atem:parameter name=\"q\">ok</atem:parameter></atem:invoke>"
        );
        let (s1, e1, n1, a1) = extract_next_atem_invoke(buf).unwrap();
        assert_eq!(n1, "ping");
        assert_eq!(a1, "{}");
        assert!(s1 > 0);
        let (_, _, n2, a2) = extract_next_atem_invoke(&buf[e1..]).unwrap();
        assert_eq!(n2, "search");
        assert_eq!(a2, r#"{"q":"ok"}"#);

        // End-to-end streaming test inside RecipientHeaders Tool channel.
        let fc = recipient_headers_atem_contract();
        let mut parser = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::RecipientFrame,
            None,
        );
        let stream = format!(
            "<|start|>assistant to=functions<|message|>{buf}<|eom|><|start|>assistant<|message|>done<|eot|>"
        );
        let (_, content, tools, matched_stop) = push_chunked_1_to_3(&mut parser, &stream);
        assert!(matched_stop);
        assert_eq!(content, "done");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "ping");
        assert_eq!(tools[0].arguments, "{}");
        assert_eq!(tools[1].name, "search");
        assert_eq!(tools[1].arguments, r#"{"q":"ok"}"#);
    }

    #[test]
    fn recipient_headers_thinking_token_budget_dynamic_entry_and_boundary_flush() {
        let fc = recipient_headers_atem_contract();

        // 1. Dynamic entry into `to=self` in a single token charges budget, and held-back
        //    in-budget text (`<`) is flushed when an over-budget reasoning token arrives.
        let mut p = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::RecipientFrame,
            None,
        )
        .with_thinking_token_budget(Some(2));

        let d1 = p
            .push_token(1, b"<|start|>assistant to=self<|message|>t1 ")
            .unwrap();
        assert_eq!(d1.reasoning, "t1 ");
        assert_eq!(p.reasoning_tokens_emitted(), 1);
        assert!(!p.thinking_budget_exhausted());

        let d2 = p.push_token(2, b"t2<").unwrap();
        assert_eq!(d2.reasoning, "t2");
        assert_eq!(p.reasoning_tokens_emitted(), 2);
        assert!(p.thinking_budget_exhausted());

        let d3 = p.push_token(3, b" over_budget").unwrap();
        assert_eq!(
            d3.reasoning, "<",
            "held-back in-budget '<' must flush while newly arrived over-budget text is suppressed"
        );

        let d4 = p
            .push_token(4, b" still_over<|eom|><|start|>assistant<|message|>Final.<|eot|>")
            .unwrap();
        assert_eq!(d4.reasoning, "");
        assert_eq!(d4.content, "Final.");
        assert!(d4.matched_stop);

        // 2. Held-back partial marker across the budget boundary that completes `<|eom|>`
        //    must match as `<|eom|>` without leaking `<|` into reasoning!
        let mut p2 = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::RecipientFrame,
            None,
        )
        .with_thinking_token_budget(Some(2));
        let mut r2 = String::new();
        let mut c2 = String::new();
        for (i, tok) in [
            b"<|start|>assistant to=self<|message|>a ".as_slice(),
            b"b<|".as_slice(),
            b"eom|><|start|>assistant<|message|>Answer<|eot|>".as_slice(),
        ]
        .iter()
        .enumerate()
        {
            let d = p2.push_token(i as u32 + 10, tok).unwrap();
            r2.push_str(&d.reasoning);
            c2.push_str(&d.content);
        }
        assert_eq!(r2, "a b");
        assert_eq!(c2, "Answer");
        assert!(p2.is_stopped());

        // 3. Budget = 0 suppresses reasoning even on single-token dynamic entry.
        let mut p3 = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::RecipientFrame,
            None,
        )
        .with_thinking_token_budget(Some(0));
        let d_zero = p3
            .push_token(
                1,
                b"<|start|>assistant to=self<|message|>secret<|eom|><|start|>assistant<|message|>Visible<|eot|>",
            )
            .unwrap();
        assert_eq!(d_zero.reasoning, "");
        assert_eq!(d_zero.content, "Visible");
        assert!(p3.thinking_budget_exhausted());

        // 4. Subsequent `to=self` block after budget exhaustion never leaks reasoning text.
        let mut p4 = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::RecipientFrame,
            None,
        )
        .with_thinking_token_budget(Some(1));
        let d4a = p4
            .push_token(1, b"<|start|>assistant to=self<|message|>one<|eom|>")
            .unwrap();
        assert_eq!(d4a.reasoning, "one");
        assert_eq!(p4.reasoning_tokens_emitted(), 1);
        let d4b = p4
            .push_token(
                2,
                b"<|start|>assistant to=self<|message|>leaked<|eom|><|start|>assistant<|message|>ok<|eot|>",
            )
            .unwrap();
        assert_eq!(d4b.reasoning, "");
        assert_eq!(d4b.content, "ok");
    }

    #[test]
    fn delimited_args_json_with_bracketed_think_tags_streaming_and_non_streaming() {
        // Generic tokenizer with single-token `[THINK]` (34), `[/THINK]` (35),
        // `[TOOL_CALLS]` (9), `[ARGS]` (32), `[CALL_ID]` (33), `[/INST]` (4).
        let tok = NativeTokenizer::from_byte_table(
            260,
            &[
                (4, b"[/INST]"),
                (9, b"[TOOL_CALLS]"),
                (32, b"[ARGS]"),
                (33, b"[CALL_ID]"),
                (34, b"[THINK]"),
                (35, b"[/THINK]"),
            ],
            vec![2],
        );

        let fc = FrontendContract {
            reasoning: Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags as i32,
                open: "[THINK]".to_string(),
                close: "[/THINK]".to_string(),
                wrapping_newlines: 0,
                terminal_markers: vec!["[TOOL_CALLS]".to_string()],
            }),
            tools: Some(ToolParser {
                kind: ToolParserKind::DelimitedArgsJson as i32,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                ..ToolParser::default()
            }),
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: "[/INST]".to_string(),
            message_end_markers: vec!["</s>".to_string(), "[/TOOL_RESULTS]".to_string()],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        };

        // 1. Suppressed-thinking prefill `[/INST][THINK][/THINK]` starts in Content, NOT Reasoning.
        let suppressed_prompt = "<s>[INST]hi[/INST][THINK][/THINK]";
        let suppressed_toks = tok.encode(suppressed_prompt);
        assert_eq!(
            detect_output_start(Some(&fc), suppressed_prompt, &suppressed_toks, &tok),
            OutputStart::Content
        );

        // Model emitting `[THINK][/THINK]Direct answer` yields empty reasoning and clean content.
        let mut p_sup = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            Some(&tok),
        );
        let mut sup_r = String::new();
        let mut sup_c = String::new();
        for (id, bytes) in [
            (34u32, b"[THINK]".as_slice()),
            (35u32, b"[/THINK]".as_slice()),
            (100u32, b"Direct ".as_slice()),
            (101u32, b"answer".as_slice()),
        ] {
            let d = p_sup.push_token(id, bytes).unwrap();
            sup_r.push_str(&d.reasoning);
            sup_c.push_str(&d.content);
        }
        let tail = p_sup.finish().unwrap();
        sup_r.push_str(&tail.reasoning);
        sup_c.push_str(&tail.content);
        assert_eq!(sup_r, "");
        assert_eq!(sup_c, "Direct answer");

        // 2. Streaming token-by-token: `[THINK]...[/THINK]` + prose + multiple `[TOOL_CALLS]`
        //    (one without `[CALL_ID]` and one with explicit `[CALL_ID]`).
        let stream_tokens: &[(u32, &[u8])] = &[
            (34, b"[THINK]"),
            (200, b"First check weather "),
            (201, b"and clock."),
            (35, b"[/THINK]"),
            (202, b"Calling "),
            (203, b"tools:"),
            (9, b"[TOOL_CALLS]"),
            (204, b"get_weather"),
            (32, b"[ARGS]"),
            (205, br#"{"city":"#),
            (206, br#""Paris","meta":{"unit":"c"}}"#),
            (9, b"[TOOL_CALLS]"),
            (207, b"get_time"),
            (33, b"[CALL_ID]"),
            (208, b"cid_42"),
            (32, b"[ARGS]"),
            (209, br#"{"tz":"UTC"}"#),
        ];
        let mut p_stream = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            Some(&tok),
        );
        let mut st_r = String::new();
        let mut st_c = String::new();
        let mut st_tools = Vec::new();
        for &(id, bytes) in stream_tokens {
            let d = p_stream.push_token(id, bytes).unwrap();
            st_r.push_str(&d.reasoning);
            st_c.push_str(&d.content);
            st_tools.extend(d.tool_calls);
        }
        let st_tail = p_stream.finish().unwrap();
        st_r.push_str(&st_tail.reasoning);
        st_c.push_str(&st_tail.content);
        st_tools.extend(st_tail.tool_calls);

        assert_eq!(st_r, "First check weather and clock.");
        assert_eq!(st_c, "Calling tools:");
        assert_eq!(st_tools.len(), 2);
        assert_eq!(st_tools[0].index, 0);
        assert_eq!(st_tools[0].id, "call_0");
        assert_eq!(st_tools[0].name, "get_weather");
        assert_eq!(st_tools[0].arguments, r#"{"city":"Paris","meta":{"unit":"c"}}"#);
        assert_eq!(st_tools[1].index, 1);
        assert_eq!(st_tools[1].id, "cid_42");
        assert_eq!(st_tools[1].name, "get_time");
        assert_eq!(st_tools[1].arguments, r#"{"tz":"UTC"}"#);

        // 3. Non-streaming (single bulk payload without single-token gating) produces identical parse.
        let bulk = concat!(
            "[THINK]Plan two lookups.[/THINK]",
            "Running:",
            r#"[TOOL_CALLS]search[ARGS]{"q":"alpha"}"#,
            r#"[TOOL_CALLS]fetch[CALL_ID]req99[ARGS]{"id":7}"#,
        );
        let mut p_bulk = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        );
        let d_bulk = p_bulk.push_token(1, bulk.as_bytes()).unwrap();
        let d_end = p_bulk.finish().unwrap();
        let bulk_r = format!("{}{}", d_bulk.reasoning, d_end.reasoning);
        let bulk_c = format!("{}{}", d_bulk.content, d_end.content);
        let mut bulk_tools = d_bulk.tool_calls;
        bulk_tools.extend(d_end.tool_calls);

        assert_eq!(bulk_r, "Plan two lookups.");
        assert_eq!(bulk_c, "Running:");
        assert_eq!(bulk_tools.len(), 2);
        assert_eq!(bulk_tools[0].name, "search");
        assert_eq!(bulk_tools[0].id, "call_0");
        assert_eq!(bulk_tools[0].arguments, r#"{"q":"alpha"}"#);
        assert_eq!(bulk_tools[1].name, "fetch");
        assert_eq!(bulk_tools[1].id, "req99");
        assert_eq!(bulk_tools[1].arguments, r#"{"id":7}"#);

        // 4. Unclosed `[THINK]` terminated by `terminal_markers` (`[TOOL_CALLS]`):
        //    `[THINK]plan[TOOL_CALLS]fn[ARGS]{"x":1}` must emit reasoning `"plan"` AND
        //    tool call `fn({"x":1})` cleanly in BOTH streaming (token-ID gated) and non-streaming modes!
        let mut p_unclosed_stream = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            Some(&tok),
        );
        let mut us_r = String::new();
        let mut us_c = String::new();
        let mut us_tools = Vec::new();
        for &(id, bytes) in &[
            (34u32, b"[THINK]".as_slice()),
            (210u32, b"pl".as_slice()),
            (211u32, b"an".as_slice()),
            (9u32, b"[TOOL_CALLS]".as_slice()),
            (212u32, b"fn".as_slice()),
            (32u32, b"[ARGS]".as_slice()),
            (213u32, br#"{"x":1}"#.as_slice()),
        ] {
            let d = p_unclosed_stream.push_token(id, bytes).unwrap();
            us_r.push_str(&d.reasoning);
            us_c.push_str(&d.content);
            us_tools.extend(d.tool_calls);
        }
        let us_end = p_unclosed_stream.finish().unwrap();
        us_r.push_str(&us_end.reasoning);
        us_c.push_str(&us_end.content);
        us_tools.extend(us_end.tool_calls);
        assert_eq!(us_r, "plan");
        assert_eq!(us_c, "");
        assert_eq!(us_tools.len(), 1);
        assert_eq!(us_tools[0].name, "fn");
        assert_eq!(us_tools[0].arguments, r#"{"x":1}"#);

        // Non-streaming (single bulk payload) AND split across `[TOOL` + `_CALLS]` boundary!
        for chunks in [
            vec![r#"[THINK]plan[TOOL_CALLS]fn[ARGS]{"x":1}"#],
            vec!["[THINK]plan[TOOL", r#"_CALLS]fn[ARGS]{"x":1}"#],
        ] {
            let mut p_unclosed_text = StreamingOutputParser::from_contract(
                Some(&fc),
                false,
                StopConfig::default(),
                OutputStart::Content,
                None,
            );
            let mut ut_r = String::new();
            let mut ut_c = String::new();
            let mut ut_tools = Vec::new();
            for chunk in chunks {
                let d = p_unclosed_text.push_token(1, chunk.as_bytes()).unwrap();
                ut_r.push_str(&d.reasoning);
                ut_c.push_str(&d.content);
                ut_tools.extend(d.tool_calls);
            }
            let ut_end = p_unclosed_text.finish().unwrap();
            ut_r.push_str(&ut_end.reasoning);
            ut_c.push_str(&ut_end.content);
            ut_tools.extend(ut_end.tool_calls);
            assert_eq!(ut_r, "plan");
            assert_eq!(ut_c, "");
            assert_eq!(ut_tools.len(), 1);
            assert_eq!(ut_tools[0].name, "fn");
            assert_eq!(ut_tools[0].arguments, r#"{"x":1}"#);
        }
    }

    #[test]
    fn declarative_custom_argument_tags_with_block_wrapper_and_custom_think_tags_streaming() {
        let fc = FrontendContract {
            reasoning: Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags as i32,
                open: "<think:opensource>".to_string(),
                close: "</think:opensource>".to_string(),
                wrapping_newlines: 0,
                terminal_markers: vec![],
            }),
            tools: Some(ToolParser {
                kind: ToolParserKind::ArgumentTags as i32,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                call_open: "<tool_call:opensource>".to_string(),
                call_close: "</tool_call:opensource>".to_string(),
                block_open: "<tool_calls:opensource>".to_string(),
                block_close: "</tool_calls:opensource>".to_string(),
                key_open: "<arg_key:opensource>".to_string(),
                key_close: "</arg_key:opensource>".to_string(),
                value_open: "<arg_value:opensource>".to_string(),
                value_close: "</arg_value:opensource>".to_string(),
            }),
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: "<|assistant|>".to_string(),
            message_end_markers: vec!["<|end|>".to_string()],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        };

        // 1. Prompt-tail detection recognizes custom `<think:opensource>`.
        let tok = NativeTokenizer::from_byte_table(
            320,
            &[
                (300, b"<think:opensource>"),
                (301, b"</think:opensource>"),
            ],
            vec![302],
        );
        let opened_prompt = "<|assistant|><think:opensource>";
        let opened_toks = tok.encode(opened_prompt);
        assert_eq!(
            detect_output_start(Some(&fc), opened_prompt, &opened_toks, &tok),
            OutputStart::Reasoning
        );
        let closed_prompt = "<|assistant|><think:opensource></think:opensource>";
        let closed_toks = tok.encode(closed_prompt);
        assert_eq!(
            detect_output_start(Some(&fc), closed_prompt, &closed_toks, &tok),
            OutputStart::Content
        );

        // 2. End-to-end streaming (both byte-by-byte AND split across `<tool_call` / `s:opensource>`
        //    partial-marker boundaries) cleanly parses `<think:opensource>`, strips outer
        //    `<tool_calls:opensource>...</tool_calls:opensource>`, and extracts multi-call + zero-arg tools!
        let stream = concat!(
            "<think:opensource>Checking forecast and clock.</think:opensource>",
            "Calling tools:\n",
            "<tool_calls:opensource>\n",
            "<tool_call:opensource>get_weather\n",
            "<arg_key:opensource>city</arg_key:opensource>\n",
            "<arg_value:opensource>Tokyo</arg_value:opensource>\n",
            "<arg_key:opensource>days</arg_key:opensource>\n",
            "<arg_value:opensource>3</arg_value:opensource>\n",
            "</tool_call:opensource>\n",
            "<tool_call:opensource>get_time</tool_call:opensource>\n",
            "</tool_calls:opensource>",
            "Done."
        );

        // Byte-by-byte streaming (exercises partial-marker holdback at every single byte!).
        let mut p_bytes = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        );
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tools = Vec::new();
        for &b in stream.as_bytes() {
            let d = p_bytes.push_token(u32::from(b), &[b]).unwrap();
            reasoning.push_str(&d.reasoning);
            content.push_str(&d.content);
            tools.extend(d.tool_calls);
        }
        let tail = p_bytes.finish().unwrap();
        reasoning.push_str(&tail.reasoning);
        content.push_str(&tail.content);
        tools.extend(tail.tool_calls);

        assert_eq!(reasoning, "Checking forecast and clock.");
        assert_eq!(content, "Calling tools:\nDone.");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "get_weather");
        let args0: serde_json::Value = serde_json::from_str(&tools[0].arguments).unwrap();
        assert_eq!(args0["city"], "Tokyo");
        assert_eq!(args0["days"], 3);
        assert_eq!(tools[1].name, "get_time");
        assert_eq!(tools[1].arguments, "{}");

        // Single-token think delimiters + chunked tool wrapper boundaries.
        let mut p_tok = StreamingOutputParser::from_contract(
            Some(&fc),
            false,
            StopConfig::default(),
            OutputStart::Reasoning,
            Some(&tok),
        );
        let mut r2 = String::new();
        let mut c2 = String::new();
        let mut t2 = Vec::new();
        let chunks: &[(u32, &[u8])] = &[
            (10, b"Plan."),
            (301, b"</think:opensource>"),
            (11, b"<tool_call"),
            (12, b"s:opensource><tool_call"),
            (13, b":opensource>lookup<arg_key:open"),
            (14, b"source>q</arg_key:opensource><arg_value:open"),
            (15, b"source>alpha</arg_value:opensource></tool_call:opensource>"),
            (16, b"</tool_calls"),
            (17, b":opensource>"),
        ];
        for &(id, bytes) in chunks {
            let d = p_tok.push_token(id, bytes).unwrap();
            r2.push_str(&d.reasoning);
            c2.push_str(&d.content);
            t2.extend(d.tool_calls);
        }
        let tail2 = p_tok.finish().unwrap();
        r2.push_str(&tail2.reasoning);
        c2.push_str(&tail2.content);
        t2.extend(tail2.tool_calls);

        assert_eq!(r2, "Plan.");
        assert_eq!(c2, "");
        assert_eq!(t2.len(), 1);
        assert_eq!(t2[0].name, "lookup");
        let args_t2: serde_json::Value = serde_json::from_str(&t2[0].arguments).unwrap();
        assert_eq!(args_t2["q"], "alpha");
    }

    #[test]
    fn resolve_registered_tool_name_exact_unique_and_ambiguous() {
        // Exact bare match wins over any namespaced suffix candidates.
        let tools = vec![
            "search".to_string(),
            "functions.search".to_string(),
            "tools.search".to_string(),
        ];
        assert_eq!(
            resolve_registered_tool_name("search", &tools),
            Some("search".to_string())
        );
        assert_eq!(
            resolve_registered_tool_name("functions.search", &tools),
            Some("functions.search".to_string())
        );

        // Unique namespaced suffix resolves from a bare emitted name.
        let unique_tools = vec![
            "functions.get_weather".to_string(),
            "tools.search".to_string(),
        ];
        assert_eq!(
            resolve_registered_tool_name("get_weather", &unique_tools),
            Some("functions.get_weather".to_string())
        );
        assert_eq!(
            resolve_registered_tool_name("search", &unique_tools),
            Some("tools.search".to_string())
        );

        // Ambiguous suffixes and unknown names are never guessed.
        let ambiguous = vec!["a.tool".to_string(), "b.tool".to_string()];
        assert_eq!(resolve_registered_tool_name("tool", &ambiguous), None);
        assert_eq!(resolve_registered_tool_name("unknown", &unique_tools), None);

        // Non-bare emitted names only resolve by exact match.
        assert_eq!(
            resolve_registered_tool_name("ns.tool", &["a.ns.tool".to_string()]),
            None
        );
        assert_eq!(
            resolve_registered_tool_name("ns:tool", &["x.ns:tool".to_string()]),
            None
        );
        assert_eq!(resolve_registered_tool_name("search", &[]), None);
    }

    #[test]
    fn streaming_dsml_bare_tool_resolves_to_unique_namespaced_registered_tool() {
        let dsml_fc = FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::Dsml as i32,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                ..ToolParser::default()
            }),
            reasoning: None,
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: String::new(),
            message_end_markers: vec![],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        };
        let stream = r#"<dsml:invoke name="search"><dsml:parameter name="q" string="true">metal</dsml:parameter></dsml:invoke>"#;

        let mut parser = StreamingOutputParser::from_contract(
            Some(&dsml_fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        )
        .with_registered_tool_names(vec![
            "functions.search".to_string(),
            "tools.get_time".to_string(),
        ]);
        let (_, content, tools, _) = push_chunked_1_to_3(&mut parser, stream);
        assert_eq!(content, "");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "functions.search");
        let args: serde_json::Value = serde_json::from_str(&tools[0].arguments).unwrap();
        assert_eq!(args["q"], "metal");

        // Exact bare match still wins over namespaced suffix candidates.
        let mut exact_parser = StreamingOutputParser::from_contract(
            Some(&dsml_fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        )
        .with_registered_tool_names(vec![
            "search".to_string(),
            "functions.search".to_string(),
        ]);
        let (_, _, exact_tools, _) = push_chunked_1_to_3(&mut exact_parser, stream);
        assert_eq!(exact_tools.len(), 1);
        assert_eq!(exact_tools[0].name, "search");

        // Ambiguous suffix matches keep the emitted bare name without guessing.
        let mut ambiguous_parser = StreamingOutputParser::from_contract(
            Some(&dsml_fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        )
        .with_registered_tool_names(vec!["a.search".to_string(), "b.search".to_string()]);
        let (_, _, ambiguous_tools, _) = push_chunked_1_to_3(&mut ambiguous_parser, stream);
        assert_eq!(ambiguous_tools.len(), 1);
        assert_eq!(ambiguous_tools[0].name, "search");
    }

    #[test]
    fn streaming_atem_bare_tool_resolution_preserves_1291_1313_precedence() {
        let atem_fc = FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::Atem as i32,
                wrapping_newlines: 0,
                tag_separator: String::new(),
                ..ToolParser::default()
            }),
            reasoning: None,
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: String::new(),
            message_end_markers: vec![],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        };

        // Bare emitted `search` resolves to the uniquely declared namespaced tool.
        let mut parser = StreamingOutputParser::from_contract(
            Some(&atem_fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        )
        .with_registered_tool_names(vec!["functions.search".to_string()]);
        let stream = r#"<atem:invoke name="search"><atem:parameter name="q">metal</atem:parameter></atem:invoke>"#;
        let (_, _, tools, _) = push_chunked_1_to_3(&mut parser, stream);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "functions.search");
        assert_eq!(tools[0].arguments, r#"{"q":"metal"}"#);

        // `#1291` doubled bare name and `#1313` recipient suffix still normalize first.
        let mut precedence = StreamingOutputParser::from_contract(
            Some(&atem_fc),
            false,
            StopConfig::default(),
            OutputStart::Content,
            None,
        )
        .with_registered_tool_names(vec!["search".to_string(), "bash".to_string()])
        .with_active_recipient(Some("bash".to_string()));
        let stream2 = concat!(
            r#"<atem:invoke name="search.search"><atem:parameter name="q">metal</atem:parameter></atem:invoke>"#,
            r#"<atem:invoke name="bash.exec"><atem:parameter name="cmd">pwd</atem:parameter></atem:invoke>"#
        );
        let (_, _, tools2, _) = push_chunked_1_to_3(&mut precedence, stream2);
        assert_eq!(tools2.len(), 2);
        assert_eq!(tools2[0].name, "search");
        assert_eq!(tools2[1].name, "bash");
    }
}
