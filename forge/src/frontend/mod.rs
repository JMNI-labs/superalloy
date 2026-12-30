pub mod grammar;
pub mod parser;
pub mod template;
pub mod tokenizer;
pub mod vision;

pub use grammar::{
    compile_dsml_tool_choice_grammar, lower_pydantic_decimal_pattern,
    validate_value_against_schema, CompiledGrammar, DsmlToolChoiceMode,
};
pub use parser::{
    detect_output_start, detect_recipient_start_name, is_recipient_headers_contract,
    is_tml_contract, normalize_atem_tool_name, resolve_registered_tool_name, OutputStart,
    ParsedToolCall, ParserDelta, ResolvedToolFormat, StopConfig, StreamingOutputParser,
    MAX_STRING_STOPS, MAX_STRING_STOPS_TOTAL_BYTES, MAX_TOKEN_STOP_LEN, MAX_TOKEN_STOP_SEQUENCES,
    MAX_TOOL_ENVELOPE_BYTES, MAX_TOTAL_TOOL_BYTES,
};
pub use template::{
    format_utc_strftime, ChatMessage, ChatPrefixCache, ChatTemplate, ImageTokenSpan, MessageCut,
    RenderedPrompt, CHAT_PREFIX_CACHE_MAX_BYTES, CHAT_PREFIX_CACHE_MAX_ENTRIES,
};
pub use tokenizer::{read_verified_asset, NativeTokenizer};
pub use vision::{
    apply_exif_orientation, decode_base64_bounded, decode_bmp, decode_image_bytes, decode_jpeg,
    decode_png, decode_webp, expand_vision_placeholder_tokens,
    expand_vision_placeholder_tokens_with_cuts, pack_image_data_uris, pack_raw_images,
    parse_image_data_uri, parse_jpeg_exif_orientation, resize_rgb_bilinear, PackedVisionInput,
    RgbImage, DEFAULT_PATCH_SIZE, MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS, MAX_RAW_IMAGE_BYTES,
};
