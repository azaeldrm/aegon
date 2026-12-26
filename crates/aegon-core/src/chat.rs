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
    Qwen4,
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
            ModelArch::Qwen35 => Self::Qwen,
            ModelArch::Qwen4Moe if tok.special_tokens.iter().any(|(t, _)| t == "<|im_sep|>") => Self::MiniCpm5,
            ModelArch::Qwen4Moe => Self::Qwen4,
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
            ModelArch::Qwen35 => Ok(Self::Qwen),
            ModelArch::Dory2 => Ok(Self::Dory2),
            ModelArch::GqaDense | ModelArch::Qwen4Moe => {
                let tok = weights.load_tokenizer()?;
                Ok(Self::detect(arch, &tok))
            }
        }
    }

    pub fn from_path(path: &Path) -> Result<Self, String> {
        let ws = WeightSource::open(path)?;
        Self::from_weights(&ws)
    }

    fn thinking_suffix(self, think: bool) -> &'static str {
        match (self, think) {
            (Self::Qwen | Self::MiniCpm5, false) => "<think>\n\n</think>\n\n",
            (Self::Qwen | Self::MiniCpm5 | Self::Granite | Self::Dory2, true) => "<think>\n",
            (Self::Qwen4 | Self::Lfm3 | Self::Granite | Self::Dory2, false) => "<think></think>",
            (Self::Qwen4 | Self::Lfm3, true) => "<think>",
            (Self::Gemma4 | Self::Lfm2, _) => "",
        }
    }

    pub fn format_user_turn(self, user: &str, think: bool) -> String {
        let message = ChatMessage { role: ChatRole::User, content: user.to_string() };
        let bos = match self {
            Self::MiniCpm5 => "<s>",
            Self::Lfm2 => "<|startoftext|>",
            _ => "",
        };
        format!("{bos}{}", self.format_messages(&[message], think))
    }

    pub fn format_followup_turn(self, user: &str, think: bool) -> String {
        match self {
            Self::Gemma4 => format!("<turn|>\n<|turn>user\n{}<turn|>\n<|turn>model\n", trim(user)),
            _ => {
                let user = if self == Self::Qwen { trim(user) } else { user };
                let suffix = self.thinking_suffix(think);
                format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{suffix}")
            }
        }
    }

    pub fn stop_tokens(self) -> &'static [&'static str] {
        match self {
            Self::Gemma4 => &["<turn|>", "<eos>"],
            Self::Dory2 => &["<|im_end|>", "</s>"],
            Self::Qwen | Self::Qwen4 | Self::MiniCpm5 | Self::Granite | Self::Lfm2 | Self::Lfm3 => {
                &["<|im_end|>"]
            }
        }
    }

    pub fn format_messages(self, messages: &[ChatMessage], think: bool) -> String {
        self.format_messages_with(messages, think, true)
    }

    pub fn format_messages_with(
        self,
        messages: &[ChatMessage],
        think: bool,
        add_generation_prompt: bool,
    ) -> String {
        let (system, body) = match messages.split_first() {
            Some((first, rest)) if first.role == ChatRole::System => (Some(first.content.as_str()), rest),
            _ => (None, messages),
        };
        if self == Self::Gemma4 {
            return format_gemma4(system, body, think, add_generation_prompt);
        }

        let mut out = String::new();
        match self {
            Self::Granite | Self::Dory2 => push_turn(&mut out, "system", system.unwrap_or("")),
            Self::Qwen4 => {
                let effort = if think { "high" } else { "off" };
                push_turn(&mut out, "system", &format!("Reasoning effort is set to {effort}."));
                if let Some(text) = system {
                    push_turn(&mut out, "system", text);
                }
            }
            Self::Lfm3 => {
                out.push_str("<|startoftext|>");
                if let Some(text) = system.filter(|t| !t.is_empty()) {
                    push_turn(&mut out, "system", text);
                }
            }
            _ => {
                if let Some(text) = system {
                    push_turn(&mut out, "system", self.input_text(text));
                }
            }
        }
        let last_user = body.iter().rposition(|m| m.role == ChatRole::User && !self.is_tool_response(&m.content));
        for (idx, msg) in body.iter().enumerate() {
            match msg.role {
                ChatRole::System => push_turn(&mut out, "system", self.input_text(&msg.content)),
                ChatRole::User => push_turn(&mut out, "user", self.input_text(&msg.content)),
                ChatRole::Assistant => {
                    let is_history = last_user.is_some_and(|last| idx < last);
                    push_turn(&mut out, "assistant", &self.assistant_text(&msg.content, is_history));
                }
            }
        }
        if add_generation_prompt {
            out.push_str("<|im_start|>assistant\n");
            out.push_str(self.thinking_suffix(think));
        }
        out
    }

    fn input_text(self, text: &str) -> &str {
        if self == Self::Qwen { trim(text) } else { text }
    }

    fn is_tool_response(self, text: &str) -> bool {
        let text = trim(text);
        self == Self::Qwen && text.starts_with("<tool_response>") && text.ends_with("</tool_response>")
    }

    fn assistant_text(self, raw: &str, is_history: bool) -> String {
        if self == Self::Lfm2 {
            return raw.to_string();
        }
        let repaired = if raw.contains("</think>") && !raw.contains("<think>") {
            format!("<think>{raw}")
        } else {
            raw.to_string()
        };
        let text = repaired.as_str();
        let closed = text.contains("</think>");
        let tagged = closed || text.contains("<think>");
        match self {
            Self::Qwen => {
                let (reasoning, answer) = split_reasoning(trim(text));
                if is_history {
                    answer.to_string()
                } else {
                    format!("<think>\n{}\n</think>\n\n{answer}", trim(reasoning))
                }
            }
            Self::Qwen4 => {
                let (reasoning, answer) = split_reasoning(text);
                format!("<think>{}</think>{}", trim(reasoning), trim(answer))
            }
            Self::MiniCpm5 => {
                let (reasoning, answer) = split_reasoning(text);
                if !reasoning.is_empty() {
                    let reasoning = reasoning.trim_matches('\n');
                    format!("<think>\n{reasoning}\n</think>\n\n{}", answer.trim_start_matches('\n'))
                } else if !answer.contains("<think>") {
                    format!("<think>\n\n</think>\n\n{}", answer.trim_start_matches('\n'))
                } else {
                    answer.to_string()
                }
            }
            Self::Lfm3 if is_history && closed => format!("<think></think>{}", trim(after_reasoning(text))),
            Self::Lfm3 if is_history || !closed => format!("<think></think>{text}"),
            Self::Lfm3 => text.to_string(),
            _ => {
                if !tagged {
                    trim(&format!("<think></think>{text}")).to_string()
                } else if is_history && closed {
                    trim(&format!("<think></think>{}", after_reasoning(text))).to_string()
                } else {
                    trim(text).to_string()
                }
            }
        }
    }
}

fn format_gemma4(system: Option<&str>, body: &[ChatMessage], think: bool, add_generation_prompt: bool) -> String {
    let mut out = String::new();
    if think || system.is_some() {
        out.push_str("<|turn>system\n");
        if think {
            out.push_str("<|think|>\n");
        }
        out.push_str(trim(system.unwrap_or("")));
        out.push_str("<turn|>\n");
    }
    for (idx, msg) in body.iter().enumerate() {
        let is_model = msg.role == ChatRole::Assistant;
        let joins = |other: Option<&ChatMessage>| is_model && other.is_some_and(|m| m.role == ChatRole::Assistant);
        if !joins(idx.checked_sub(1).and_then(|i| body.get(i))) {
            out.push_str(match msg.role {
                ChatRole::System => "<|turn>system\n",
                ChatRole::User => "<|turn>user\n",
                ChatRole::Assistant => "<|turn>model\n",
            });
        }
        if is_model {
            let visible: String =
                msg.content.split("<channel|>").filter_map(|part| part.split("<|channel>").next()).collect();
            out.push_str(trim(&visible));
        } else {
            out.push_str(trim(&msg.content));
        }
        if !joins(body.get(idx + 1)) {
            out.push_str("<turn|>\n");
        }
    }
    if add_generation_prompt {
        out.push_str("<|turn>model\n");
    }
    out
}

fn push_turn(out: &mut String, role: &str, text: &str) {
    for part in ["<|im_start|>", role, "\n", text, "<|im_end|>\n"] {
        out.push_str(part);
    }
}

fn trim(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

fn after_reasoning(text: &str) -> &str {
    text.rsplit_once("</think>").map_or(text, |(_, after)| after)
}

fn split_reasoning(text: &str) -> (&str, &str) {
    let Some((before, _)) = text.split_once("</think>") else {
        return ("", text);
    };
    let before = before.trim_end_matches('\n');
    let reasoning = before.rsplit_once("<think>").map_or(before, |(_, after)| after);
    (reasoning.trim_start_matches('\n'), after_reasoning(text).trim_start_matches('\n'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::{JsonValue, parse_json};

    fn vectors(file: &str) -> Vec<JsonValue> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../android/aegon-sdk/aegon-android/src/test/resources")
            .join(file);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        parse_json(&bytes).unwrap().as_arr().unwrap().to_vec()
    }

    fn text<'a>(case: &'a JsonValue, key: &str) -> &'a str {
        case.get(key).and_then(JsonValue::as_str).unwrap()
    }

    fn flag(case: &JsonValue, key: &str) -> bool {
        case.get(key).and_then(JsonValue::as_bool).unwrap()
    }

    fn family(name: &str) -> Option<ChatTemplate> {
        Some(match name {
            "gemma4" => ChatTemplate::Gemma4,
            "qwen35" => ChatTemplate::Qwen,
            "qwen4" => ChatTemplate::Qwen4,
            "lfm3" => ChatTemplate::Lfm3,
            "minicpm5" => ChatTemplate::MiniCpm5,
            "granite4" => ChatTemplate::Granite,
            "dory2" => ChatTemplate::Dory2,
            "chatml" => return None,
            other => panic!("unknown template {other}"),
        })
    }

    #[test]
    fn conversations_match_official_template_vectors() {
        let mut checked = 0;
        for case in vectors("chat_template_vectors.json") {
            let Some(template) = family(text(&case, "template")) else { continue };
            let messages: Vec<ChatMessage> = case.get("messages").and_then(JsonValue::as_arr).unwrap().iter()
                .map(|m| ChatMessage {
                    role: match text(m, "role") {
                        "system" => ChatRole::System,
                        "user" => ChatRole::User,
                        _ => ChatRole::Assistant,
                    },
                    content: text(m, "content").to_string(),
                })
                .collect();
            let got = template.format_messages_with(
                &messages,
                flag(&case, "enableThinking"),
                flag(&case, "addGenerationPrompt"),
            );
            assert_eq!(got, text(&case, "expected"), "{}", text(&case, "name"));
            checked += 1;
        }
        assert!(checked >= 300, "only {checked} vectors");
    }

    #[test]
    fn followup_turns_match_shared_vectors() {
        let cases = vectors("chat_followup_vectors.json");
        assert!(!cases.is_empty());
        for case in cases {
            let Some(template) = family(text(&case, "template")) else { continue };
            let got = template.format_followup_turn(text(&case, "userMessage"), flag(&case, "enableThinking"));
            assert_eq!(got, text(&case, "expected"), "{}", text(&case, "name"));
        }
    }

    #[test]
    fn gemma4_and_qwen_prompts_match_official_templates() {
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
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(
            ChatTemplate::Qwen.format_followup_turn("Next", false),
            "<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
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
        assert_eq!(ChatTemplate::detect(ModelArch::Qwen4Moe, &mc), ChatTemplate::MiniCpm5);
        assert_eq!(ChatTemplate::detect(ModelArch::Qwen4Moe, &gr), ChatTemplate::Qwen4);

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
