use std::path::Path;

use crate::config::ModelArch;
use crate::tokenizer::{AegonTokenizer, PreTokenizer};
use crate::weights::WeightSource;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    Gemma4,
    Qwen,
    MiniCpm5,
    Granite,
    Lfm2,
    Lfm3,
    Dory2,
}

impl ChatTemplate {
    pub fn detect(arch: ModelArch, tok: &AegonTokenizer) -> Self {
        match arch {
            ModelArch::Gemma4 => Self::Gemma4,
            ModelArch::Qwen35 | ModelArch::Qwen4Moe => Self::Qwen,
            ModelArch::Dory2 => Self::Dory2,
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

    pub fn from_weights(weights: &WeightSource) -> Result<Self, String> {
        let arch = weights.arch();
        match arch {
            ModelArch::Gemma4 => Ok(Self::Gemma4),
            ModelArch::Qwen35 | ModelArch::Qwen4Moe => Ok(Self::Qwen),
            ModelArch::Dory2 => Ok(Self::Dory2),
            ModelArch::GqaDense => {
                let tok = weights.load_tokenizer()?;
                Ok(Self::detect(arch, &tok))
            }
        }
    }

    pub fn from_path(path: &Path) -> Result<Self, String> {
        let ws = WeightSource::open(path)?;
        Self::from_weights(&ws)
    }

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
            Self::Dory2 => {
                if think {
                    format!("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n")
                } else {
                    format!("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>")
                }
            }
        }
    }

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
            Self::Dory2 => {
                if think {
                    format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n")
                } else {
                    format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think></think>")
                }
            }
        }
    }

    pub fn stop_tokens(self) -> &'static [&'static str] {
        match self {
            Self::Gemma4 => &["<turn|>", "<eos>"],
            Self::Dory2 => &["<|im_end|>", "</s>"],
            Self::Qwen | Self::MiniCpm5 | Self::Granite | Self::Lfm2 | Self::Lfm3 => {
                &["<|im_end|>"]
            }
        }
    }

    pub fn format_messages(self, messages: &[ChatMessage], think: bool) -> String {
        if self == Self::Gemma4 {
            let mut out = String::new();
            for msg in messages {
                let role_tag = match msg.role {
                    ChatRole::System => "system",
                    ChatRole::User => "user",
                    ChatRole::Assistant => "model",
                };
                out.push_str("<|turn>");
                out.push_str(role_tag);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<turn|>\n");
            }
            out.push_str("<|turn>model\n");
            return out;
        }
        if self == Self::Dory2 {
            let (sys, loop_msgs) = match messages.first() {
                Some(m) if m.role == ChatRole::System => (m.content.as_str(), &messages[1..]),
                _ => ("", messages),
            };
            let last_user_idx = loop_msgs
                .iter()
                .enumerate()
                .rev()
                .find(|(_, m)| m.role == ChatRole::User)
                .map(|(i, _)| i);
            let mut out = String::new();
            out.push_str("<|im_start|>system\n");
            out.push_str(sys);
            out.push_str("<|im_end|>\n");
            for (idx, msg) in loop_msgs.iter().enumerate() {
                match msg.role {
                    ChatRole::System => {
                        out.push_str("<|im_start|>system\n");
                        out.push_str(&msg.content);
                        out.push_str("<|im_end|>\n");
                    }
                    ChatRole::User => {
                        out.push_str("<|im_start|>user\n");
                        out.push_str(&msg.content);
                        out.push_str("<|im_end|>\n");
                    }
                    ChatRole::Assistant => {
                        let content = if !msg.content.contains("<think>")
                            && !msg.content.contains("</think>")
                        {
                            format!("<think></think>{}", msg.content)
                        } else {
                            msg.content.clone()
                        };
                        let rendered = if last_user_idx.is_some_and(|lu| idx < lu) {
                            let stripped = if content.contains("<think>")
                                && content.contains("</think>")
                            {
                                let after = content
                                    .rsplit_once("</think>")
                                    .map(|(_, a)| a)
                                    .unwrap_or("");
                                format!("<think></think>{after}")
                            } else {
                                content
                            };
                            stripped.trim().to_string()
                        } else {
                            content.trim().to_string()
                        };
                        out.push_str("<|im_start|>assistant\n");
                        out.push_str(&rendered);
                        out.push_str("<|im_end|>\n");
                    }
                }
            }
            out.push_str("<|im_start|>assistant\n");
            out.push_str(if think { "<think>\n" } else { "<think></think>" });
            return out;
        }

        let mut out = String::new();
        for msg in messages {
            let role_tag = match msg.role {
                ChatRole::System => "system",
                ChatRole::User => "user",
                ChatRole::Assistant => "assistant",
            };
            out.push_str("<|im_start|>");
            out.push_str(role_tag);
            out.push('\n');
            out.push_str(&msg.content);
            out.push_str("<|im_end|>\n");
        }
        out.push_str("<|im_start|>assistant\n");
        match self {
            Self::Qwen => {
                if !think {
                    out.push_str("<think>\n\n</think>\n");
                } else {
                    out.push_str("<think>\n");
                }
            }
            Self::MiniCpm5 => {
                out.push_str(if think { "<think>\n" } else { "<think>\n\n</think>\n\n" });
            }
            Self::Granite => {
                out.push_str(if think { "<think>\n" } else { "<think></think>" });
            }
            Self::Lfm2 => {}
            Self::Lfm3 => {
                out.push_str(if think { "<think>" } else { "<think></think>" });
            }
            Self::Gemma4 | Self::Dory2 => unreachable!(),
        }
        out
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

    #[test]
    fn dory2_detection_formatting_history_and_stops_match_jinja() {
        let mk_tok = |specials: Vec<(&str, u32)>| AegonTokenizer {
            vocab: Vec::new(),
            token_to_id: std::collections::HashMap::new(),
            merges: std::collections::HashMap::new(),
            special_tokens: specials.into_iter().map(|(s, id)| (s.to_string(), id)).collect(),
            byte_tokens: [0; 256],
            bos_id: 1,
            eos_id: 11,
            is_gpt2_byte_bpe: true,
            add_bos_default: false,
            pre_tokenizer: PreTokenizer::ByteLevelDory2,
        };
        let dory_tok = mk_tok(vec![
            ("<|im_start|>", 10),
            ("<|im_end|>", 11),
            ("[INST]", 3),
            ("[AVAILABLE_TOOLS]", 5),
        ]);
        assert_eq!(ChatTemplate::detect(ModelArch::Dory2, &dory_tok), ChatTemplate::Dory2);
        assert_eq!(ChatTemplate::Dory2.stop_tokens(), &["<|im_end|>", "</s>"]);

        assert_eq!(
            ChatTemplate::Dory2.format_user_turn("Hello", false),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(
            ChatTemplate::Dory2.format_user_turn("Hello", true),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        assert_eq!(
            ChatTemplate::Dory2.format_followup_turn("Next", false),
            "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(
            ChatTemplate::Dory2.format_followup_turn("Next", true),
            "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );

        let sys_single = vec![
            ChatMessage { role: ChatRole::System, content: "Be brief.".into() },
            ChatMessage { role: ChatRole::User, content: "Hello".into() },
        ];
        assert_eq!(
            ChatTemplate::Dory2.format_messages(&sys_single, false),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(
            ChatTemplate::Dory2.format_messages(&sys_single, true),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );

        let multi_plain = vec![
            ChatMessage { role: ChatRole::User, content: "Hi".into() },
            ChatMessage { role: ChatRole::Assistant, content: "Hello!".into() },
            ChatMessage { role: ChatRole::User, content: "How are you?".into() },
        ];
        assert_eq!(
            ChatTemplate::Dory2.format_messages(&multi_plain, false),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n<|im_start|>user\nHow are you?<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );

        let multi_think = vec![
            ChatMessage { role: ChatRole::System, content: "Math.".into() },
            ChatMessage { role: ChatRole::User, content: "2+2?".into() },
            ChatMessage { role: ChatRole::Assistant, content: "<think>\n2 plus 2 is 4.\n</think>\n4".into() },
            ChatMessage { role: ChatRole::User, content: "And +1?".into() },
        ];
        assert_eq!(
            ChatTemplate::Dory2.format_messages(&multi_think, true),
            "<|im_start|>system\nMath.<|im_end|>\n<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think></think>\n4<|im_end|>\n<|im_start|>user\nAnd +1?<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }
}
