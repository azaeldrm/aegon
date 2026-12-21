//! Chat prompt templates for supported model families (Gemma 4, Qwen, MiniCPM5, Granite 4.2, LFM2.5, LFM3).

use std::path::Path;

use crate::config::ModelArch;
use crate::tokenizer::{AegonTokenizer, PreTokenizer};
use crate::weights::WeightSource;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    Gemma4,
    Qwen,
    MiniCpm5,
    Granite,
    Lfm2,
    Lfm3,
}

impl ChatTemplate {
    /// Detect the chat template from model architecture and tokenizer metadata.
    pub fn detect(arch: ModelArch, tok: &AegonTokenizer) -> Self {
        match arch {
            ModelArch::Gemma4 => Self::Gemma4,
            ModelArch::Qwen35 | ModelArch::Qwen4Moe => Self::Qwen,
            ModelArch::GqaDense => {
                let has_special = |s: &str| tok.special_tokens.iter().any(|(t, _)| t == s);
                if has_special("<|startoftext|>") {
                    if has_special("<function=") || has_special("<|vision_start|>") {
                        Self::Lfm3
                    } else {
                        Self::Lfm2
                    }
                } else if has_special("[AVAILABLE_TOOLS]")
                    || has_special("[INST]")
                    || tok.pre_tokenizer == PreTokenizer::ByteLevelGpt2
                {
                    Self::Granite
                } else if has_special("<|im_sep|>")
                    || has_special("<|thought_begin|>")
                    || tok.pre_tokenizer == PreTokenizer::ByteLevelCl100kNum3
                {
                    Self::MiniCpm5
                } else if has_special("<|im_start|>") {
                    Self::Qwen
                } else {
                    Self::MiniCpm5
                }
            }
        }
    }

    /// Detect the chat template from an opened [`WeightSource`].
    pub fn from_weights(weights: &WeightSource) -> Result<Self, String> {
        let arch = weights.arch();
        match arch {
            ModelArch::Gemma4 => Ok(Self::Gemma4),
            ModelArch::Qwen35 | ModelArch::Qwen4Moe => Ok(Self::Qwen),
            ModelArch::GqaDense => {
                let tok = weights.load_tokenizer()?;
                Ok(Self::detect(arch, &tok))
            }
        }
    }

    /// Detect the chat template directly from a `.aegon` or `.gguf` file path.
    pub fn from_path(path: &Path) -> Result<Self, String> {
        let ws = WeightSource::open(path)?;
        Self::from_weights(&ws)
    }

    /// Format a single-user-turn prompt ready for generation (`think = false` is default).
    pub fn format_user_turn(self, user: &str, think: bool) -> String {
        match self {
            Self::Gemma4 => {
                if think {
                    format!("<|turn>system\n<|think|><turn|>\n<|turn>user\n{user}<turn|>\n<|turn>model\n")
                } else {
                    format!("<|turn>user\n{user}<turn|>\n<|turn>model\n")
                }
            }
            Self::Qwen => {
                if think {
                    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n")
                } else {
                    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n")
                }
            }
            Self::MiniCpm5 => {
                if think {
                    format!("<s><|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n")
                } else {
                    format!("<s><|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
                }
            }
            Self::Granite => {
                if think {
                    format!("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n")
                } else {
                    format!("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>")
                }
            }
            Self::Lfm2 => {
                let _ = think;
                format!("<|startoftext|><|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
            }
            Self::Lfm3 => {
                if think {
                    format!("<|startoftext|><|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>")
                } else {
                    format!("<|startoftext|><|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>")
                }
            }
        }
    }

    /// Format a follow-up user turn appended to an active session after the assistant stopped at EOS.
    pub fn format_followup_turn(self, user: &str, think: bool) -> String {
        match self {
            Self::Gemma4 => format!("<turn|>\n<|turn>user\n{user}<turn|>\n<|turn>model\n"),
            Self::Qwen => {
                if think {
                    format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n")
                } else {
                    format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n")
                }
            }
            Self::MiniCpm5 => {
                if think {
                    format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n")
                } else {
                    format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
                }
            }
            Self::Granite => {
                if think {
                    format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n")
                } else {
                    format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>")
                }
            }
            Self::Lfm2 => {
                let _ = think;
                format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
            }
            Self::Lfm3 => {
                if think {
                    format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>")
                } else {
                    format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>")
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_and_qwen_defaults_match_legacy_prompts() {
        assert_eq!(
            ChatTemplate::Gemma4.format_user_turn("Hi", false),
            "<|turn>user\nHi<turn|>\n<|turn>model\n"
        );
        assert_eq!(
            ChatTemplate::Gemma4.format_followup_turn("Next", false),
            "<turn|>\n<|turn>user\nNext<turn|>\n<|turn>model\n"
        );
        assert_eq!(
            ChatTemplate::Qwen.format_user_turn("Hi", false),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        );
        assert_eq!(
            ChatTemplate::Qwen.format_followup_turn("Next", false),
            "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        );
    }

    #[test]
    fn minicpm5_and_granite_match_official_jinja_templates() {
        // MiniCPM5 thinking off / on (matches apply_chat_template byte-for-byte)
        assert_eq!(
            ChatTemplate::MiniCpm5.format_user_turn("Hello", false),
            "<s><|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(
            ChatTemplate::MiniCpm5.format_user_turn("Hello", true),
            "<s><|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        let mc_t1 = ChatTemplate::MiniCpm5.format_user_turn("Hello", false);
        let mc_t2 = ChatTemplate::MiniCpm5.format_followup_turn("Follow up", false);
        assert_eq!(
            format!("{mc_t1}Hi there!{mc_t2}"),
            "<s><|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHi there!<|im_end|>\n<|im_start|>user\nFollow up<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );

        // Granite 4.2 thinking off / on (matches apply_chat_template byte-for-byte)
        assert_eq!(
            ChatTemplate::Granite.format_user_turn("Hello", false),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(
            ChatTemplate::Granite.format_user_turn("Hello", true),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        let gr_t1 = ChatTemplate::Granite.format_user_turn("Hello", false);
        let gr_t2 = ChatTemplate::Granite.format_followup_turn("Follow up", false);
        assert_eq!(
            format!("{gr_t1}Hi there!{gr_t2}"),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>Hi there!<|im_end|>\n<|im_start|>user\nFollow up<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
    }

    #[test]
    fn detect_minicpm5_vs_granite_from_special_tokens() {
        let mk_tok = |specials: Vec<(&str, u32)>| AegonTokenizer {
            vocab: Vec::new(),
            token_to_id: std::collections::HashMap::new(),
            merges: std::collections::HashMap::new(),
            special_tokens: specials.into_iter().map(|(s, id)| (s.to_string(), id)).collect(),
            byte_tokens: [0; 256],
            bos_id: 0,
            eos_id: 1,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: PreTokenizer::LegacyQwenGpt2,
        };
        let mc = mk_tok(vec![("<|im_start|>", 130072), ("<|im_sep|>", 4)]);
        let gr = mk_tok(vec![("<|im_start|>", 100256), ("[AVAILABLE_TOOLS]", 100278)]);
        let lfm2 = mk_tok(vec![("<|startoftext|>", 124894), ("<|im_start|>", 124899), ("<|tool_list_start|>", 124903)]);
        let lfm3 = mk_tok(vec![("<|startoftext|>", 124894), ("<|im_start|>", 124899), ("<function=", 124999)]);
        assert_eq!(ChatTemplate::detect(ModelArch::GqaDense, &mc), ChatTemplate::MiniCpm5);
        assert_eq!(ChatTemplate::detect(ModelArch::GqaDense, &gr), ChatTemplate::Granite);
        assert_eq!(ChatTemplate::detect(ModelArch::GqaDense, &lfm2), ChatTemplate::Lfm2);
        assert_eq!(ChatTemplate::detect(ModelArch::GqaDense, &lfm3), ChatTemplate::Lfm3);
        assert_eq!(ChatTemplate::detect(ModelArch::Gemma4, &mc), ChatTemplate::Gemma4);
        assert_eq!(ChatTemplate::detect(ModelArch::Qwen35, &mc), ChatTemplate::Qwen);
        assert_eq!(ChatTemplate::detect(ModelArch::Qwen4Moe, &mc), ChatTemplate::Qwen);

        assert_eq!(
            ChatTemplate::Lfm3.format_user_turn("What is 17 * 23? Answer with just the number.", false),
            "<|startoftext|><|im_start|>user\nWhat is 17 * 23? Answer with just the number.<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(
            ChatTemplate::Lfm3.format_user_turn("What is 17 * 23?", true),
            "<|startoftext|><|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        assert_eq!(
            ChatTemplate::Lfm3.format_followup_turn("Next", false),
            "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(
            ChatTemplate::Lfm3.format_followup_turn("Next", true),
            "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        assert_eq!(
            ChatTemplate::Lfm2.format_user_turn("What is 17 * 23? Answer with just the number.", false),
            "<|startoftext|><|im_start|>user\nWhat is 17 * 23? Answer with just the number.<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            ChatTemplate::Lfm2.format_user_turn("What is 17 * 23?", true),
            "<|startoftext|><|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            ChatTemplate::Lfm2.format_followup_turn("Next", false),
            "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n"
        );
    }
}
