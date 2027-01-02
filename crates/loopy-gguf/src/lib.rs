pub mod chat_template;
pub mod error;
pub mod exl3;
pub mod gguf;
pub mod iq_grids;
pub mod pack;
pub mod quant;
pub mod safetensors;
#[cfg(any(test, feature = "test-utils"))]
pub mod synthetic;
pub mod tokenizer;
mod unicode_tables;

pub use chat_template::{
    ChatFormatOptions, ChatMessage, ChatRole, ChatToolCall, ChatToolDef, INKLING2_DEFAULT_REASONING_EFFORT, INKLING2_MAX_REASONING_EFFORT, OpenAiChatFormatOptions, ReasoningEffort, RichChatMessage, format_gemma4_chat, format_gemma4_openai_chat, format_glimmer_chat, format_glimmer_chat_with, format_glimmer_message, glimmer_reasoning_strength, split_glimmer_response, utc_date_today, GLIMMER_DEFAULT_REASONING_STRENGTH, format_inkling2_chat, format_inkling2_chat_with_effort, format_qwen4_chat, format_qwen4_chat_with_options, format_qwen4_openai_chat, inkling2_effort_from_name, split_inkling2_response, strip_inkling2_thinking, strip_qwen4_thinking, strip_thinking,
};
pub use error::{GgufError, Result};
pub use exl3::{
    decode_exl3_tile_f16, decode_exl3_wire_to_f16, dequantize_exl3_matrix_f32,
    dequantize_row_had128_iq2_xxs, exl3_matvec_f32, exl3_mul1_decode_f16, exl3_mul1_decode_f32,
    exl3_mul1_lut_f16, fwht128_block_inplace, fwht128_inplace, had128_iq2_xxs_row_bytes,
    pack_exl3_from_native_trellis, pack_exl3_from_native_trellis_into, pack_exl3_from_ora_humming,
    pack_exl3_from_ora_humming_into, pack_exl3_tile_from_states,
    unpack_exl3_wire_to_native_trellis, unrotate_ora_humming_tile, Exl3Checkpoint,
    Exl3CheckpointFormat, Exl3EmbedDesc, Exl3MatrixDesc, Exl3MuseConfig, Exl3NormDesc, Exl3Rate,
    EXL3_CHUNK_K, EXL3_HADAMARD_BLOCK, EXL3_INV_SQRT_128_F32, EXL3_MUL1_BYTESUM_BIAS,
    EXL3_MUL1_K_BIAS_F16_BITS, EXL3_MUL1_K_INV_F16_BITS, EXL3_MUL1_MULT, EXL3_ROWS,
    EXL3_SLIM_MANIFEST, EXL3_TILE,
};
pub use gguf::{GgufArray, GgufFile, GgufValue, TensorInfo, GGUF_DEFAULT_ALIGNMENT};
pub use pack::{
    convert_q4q_ilv4_to_pair_groups, dflash2_preset_target_type, dflash2_requant_map,
    dflash2_requant_map_for_entries, f32_slice_is_lossless_bf16, inkling2_moe_body_block_bytes, inkling2_moe_down_iq4nl_layout,
    inkling2_moe_down_nvfp4_layout, inkling2_moe_gate_up_layout, pack_inkling2_bf16_mat,
    pack_inkling2_moe_down_iq4nl_expert, pack_inkling2_moe_down_nvfp4_expert,
    pack_inkling2_moe_gate_up_expert, pack_q4q_ilv4_groups, pack_q4q_ilv4_pair_groups,
    pack_qwen4_hc_down_stream, pack_qwen4_hc_up_col_major,
    pack_qwen4_moe_down_expert, pack_qwen4_moe_gate_up_expert, qwen4_moe_body_block_bytes,
    qwen4_moe_down_packed_layout_params, qwen4_moe_gu_packed_layout_params,
    q4q_ilv4_words, qwen4_packed_moe_supported, unpack_q4q_ilv4_pair_row, unpack_q4q_ilv4_row,
    DFlash2CompactPreset, LoopyPack, PackUpgradeReport, PackedEntry, PackedLayout,
    LOOPY_PACK_MAGIC, LOOPY_PACK_PAGE_ALIGN, LOOPY_PACK_TENSOR_ALIGN, LOOPY_PACK_VERSION,
};
pub use safetensors::{
    DFlash2Config, DFlash2InnerConfig, SafetensorsFile, SafetensorsTensorInfo, ShardedSafetensors,
};
pub use quant::{
    dequantize_row, dequantize_row_bf16, dequantize_row_f16, dequantize_row_f32,
    dequantize_row_f8_e4m3, dequantize_row_iq2_s, dequantize_row_iq2_xs, dequantize_row_iq2_xxs,
    dequantize_row_iq3_s, dequantize_row_iq3_xxs, dequantize_row_iq4_nl, dequantize_row_iq4_xs,
    dequantize_row_mxfp4, dequantize_row_nvfp4,
    dequantize_row_q2_k, dequantize_row_q3_k, dequantize_row_q4_0, dequantize_row_q4_1,
    dequantize_row_q4_k, dequantize_row_q5_0, dequantize_row_q5_k, dequantize_row_q6_k,
    dequantize_row_q8_0, dequantize_tensor_to_f32, dot_row_f32, e8m0_to_fp32_half,
    f8_e4m3_to_fp32, fp32_to_ue4m3, get_scale_min_k4, quantize_row, quantize_row_bf16,
    quantize_row_f16, quantize_row_f8_e4m3, quantize_row_iq1_s, quantize_row_iq2_xxs,
    quantize_row_iq4_nl, quantize_row_mxfp4, quantize_row_nvfp4, quantize_row_q3_k,
    quantize_row_q4_0, quantize_row_q4_1, quantize_row_q4_k, q4_k_block_codes, q4_k_g256_block,
    q4_k_is_g256, quantize_row_q4_k_g256, quantize_row_q5_0, quantize_row_q6_k,
    quantize_row_q8_0, ue4m3_to_fp32_half, GgmlType, Q4kG256Block,
    KVALUES_MXFP4, NVFP4_BLOCK, NVFP4_BLOCK_BYTES, NVFP4_SUB_BLOCK,
};
pub use iq_grids::KVALUES_IQ4NL;
#[cfg(any(test, feature = "test-utils"))]
pub use synthetic::{
    build_mini_dspark_gguf, build_mini_gemma4_assistant_gguf, build_mini_gemma4_moe_gguf,
    build_mini_dflash2_gguf, build_mini_glimmer_gguf, build_mini_inkling2_gguf,
    build_mini_qwen4_gguf, build_mini_qwen4_gguf_metal, GgufBuilder,
    MiniDFlash2Spec, MiniDSparkSpec, MiniGemma4AssistantSpec, MiniGemma4MoeSpec, MiniGlimmerSpec,
    MiniInkling2Spec, MiniQwen4Spec, MINI_GLIMMER_BOS, MINI_GLIMMER_EOM, MINI_GLIMMER_EOS,
    MINI_GLIMMER_EOT, MINI_GLIMMER_PAD, MINI_GLIMMER_START,
};
pub use tokenizer::{
    gpt2_byte_to_char, gpt2_bytes_to_unicode, gpt2_char_to_byte, gpt2_unicode_to_bytes,
    TokenStreamDecoder, Tokenizer, TokenizerKind,
};

#[cfg(test)]
mod tests;
