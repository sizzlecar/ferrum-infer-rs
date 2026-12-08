//! Qwen4's rank-file BPE. Message data and protocol scaffolding are encoded
//! separately, exactly as in the model's native chat encoder.
use crate::{Result, SpecialTokens, TokenId, Tokenizer, TokenizerInfo, TokenizerType};
use base64::{engine::general_purpose::STANDARD, Engine};
use ferrum_types::FerrumError;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use tiktoken_rs::CoreBPE;

const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);
const RESERVED: usize = 276;

#[derive(Deserialize)]
struct TokenConfig {
    tokenizer_class: String,
    added_tokens_decoder: BTreeMap<usize, Added>,
    eos_token: String,
    pad_token: String,
}

#[derive(Deserialize)]
struct Added {
    content: String,
}

pub struct Qwen4Tokenizer {
    bpe: CoreBPE,
    base_count: usize,
    // Raw byte fragments support constrained decoding and split UTF-8 scalars.
    vocabulary: Vec<Vec<u8>>,
    specials: HashMap<String, TokenId>,
    config: SpecialTokens,
}

impl Qwen4Tokenizer {
    pub fn from_bytes(ranks: &[u8], config: &[u8], generation: Option<&[u8]>) -> Result<Self> {
        let cfg: TokenConfig = serde_json::from_slice(config).map_err(|err| {
            FerrumError::tokenizer(format!("invalid Qwen4 tokenizer config: {err}"))
        })?;
        if cfg.tokenizer_class != "Qwen4Tokenizer" {
            return Err(FerrumError::tokenizer("expected Qwen4Tokenizer protocol"));
        }
        let source = std::str::from_utf8(ranks)
            .map_err(|err| FerrumError::tokenizer(format!("invalid tiktoken ranks: {err}")))?;
        let mut vocabulary = vec![Vec::new(); source.lines().count()];
        let base_count = vocabulary.len();
        for line in source.lines() {
            let (encoded, rank) = line
                .split_once(' ')
                .ok_or_else(|| FerrumError::tokenizer("invalid tiktoken rank entry"))?;
            let slot = rank
                .parse::<usize>()
                .ok()
                .and_then(|i| vocabulary.get_mut(i))
                .ok_or_else(|| FerrumError::tokenizer("invalid tiktoken rank index"))?;
            if !slot.is_empty() || encoded.is_empty() {
                return Err(FerrumError::tokenizer("empty or duplicate tiktoken rank"));
            }
            *slot = STANDARD
                .decode(encoded)
                .map_err(|err| FerrumError::tokenizer(format!("invalid rank encoding: {err}")))?;
        }
        let ranks: HashMap<_, _> = vocabulary
            .iter()
            .enumerate()
            .map(|(i, bytes)| (bytes.clone(), i as u32))
            .collect();
        if ranks.len() != base_count || !(0..=255u8).all(|b| ranks.contains_key([b].as_slice())) {
            return Err(FerrumError::tokenizer(
                "invalid byte coverage or duplicate entry in tiktoken ranks",
            ));
        }
        let vocab_size = base_count
            .checked_add(RESERVED)
            .filter(|size| u32::try_from(*size).is_ok())
            .ok_or_else(|| FerrumError::tokenizer("Qwen4 vocabulary size overflow"))?;
        if cfg
            .added_tokens_decoder
            .keys()
            .any(|id| !(base_count..vocab_size).contains(id))
        {
            return Err(FerrumError::tokenizer(
                "Qwen4 control ID outside reserved range",
            ));
        }
        let mut specials = HashMap::new();
        for id in base_count..vocab_size {
            let name = cfg
                .added_tokens_decoder
                .get(&id)
                .map(|added| added.content.clone())
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            if name.is_empty()
                || specials
                    .insert(name.clone(), TokenId::new(id as u32))
                    .is_some()
            {
                return Err(FerrumError::tokenizer(
                    "invalid or duplicate Qwen4 control token",
                ));
            }
            vocabulary.push(name.into_bytes());
        }
        let lookup = |name: &str| {
            specials.get(name).copied().ok_or_else(|| {
                FerrumError::tokenizer(format!("missing Qwen4 special token {name}"))
            })
        };
        for name in [
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
        ] {
            lookup(name)?;
        }
        let mut config = SpecialTokens {
            eos_token: Some(lookup(&cfg.eos_token)?),
            pad_token: Some(lookup(&cfg.pad_token)?),
            ..Default::default()
        };
        if let Some(bytes) = generation {
            let value: serde_json::Value = serde_json::from_slice(bytes).map_err(|err| {
                FerrumError::tokenizer(format!("invalid generation config: {err}"))
            })?;
            let checked_id = |v: &serde_json::Value| {
                v.as_u64()
                    .filter(|id| *id < vocab_size as u64)
                    .map(|id| TokenId::new(id as u32))
                    .ok_or_else(|| FerrumError::tokenizer("invalid Qwen4 generation token ID"))
            };
            if let Some(bos) = value.get("bos_token_id").filter(|v| !v.is_null()) {
                config.bos_token = Some(checked_id(bos)?);
            }
            if let Some(eos) = value.get("eos_token_id").filter(|v| !v.is_null()) {
                let ids = eos
                    .as_array()
                    .map_or_else(|| std::slice::from_ref(eos), Vec::as_slice)
                    .iter()
                    .map(checked_id)
                    .collect::<Result<Vec<_>>>()?;
                if let Some((first, rest)) = ids.split_first() {
                    config.eos_token = Some(*first);
                    config.extra_eos_tokens = rest.to_vec();
                }
            }
        }
        let bpe = CoreBPE::new(
            ranks.into_iter().collect(),
            specials
                .iter()
                .map(|(s, id)| (s.clone(), id.get()))
                .collect(),
            PATTERN,
        )
        .map_err(|err| FerrumError::tokenizer(format!("invalid Qwen4 BPE: {err}")))?;
        Ok(Self {
            bpe,
            base_count,
            vocabulary,
            specials,
            config,
        })
    }

    fn surface(&self, id: TokenId, skip: bool) -> Result<&[u8]> {
        let bytes = self.vocabulary.get(id.get() as usize).ok_or_else(|| {
            FerrumError::tokenizer(format!("unknown Qwen4 token ID {}", id.get()))
        })?;
        if skip
            && self.is_special_token(id)
            && !matches!(
                bytes.as_slice(),
                b"<think>" | b"</think>" | b"<tool_call>" | b"</tool_call>"
            )
        {
            return Ok(&[]);
        }
        Ok(bytes)
    }
}

impl Tokenizer for Qwen4Tokenizer {
    fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<TokenId>> {
        let ids = if allow_special {
            self.bpe.encode_with_special_tokens(text)
        } else {
            self.bpe.encode_ordinary(text)
        };
        Ok(ids.into_iter().map(TokenId::new).collect())
    }
    fn decode(&self, tokens: &[TokenId], skip_special: bool) -> Result<String> {
        let mut bytes = Vec::new();
        for id in tokens {
            bytes.extend_from_slice(self.surface(*id, skip_special)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
    fn decode_incremental(&self, prev: &[TokenId], next: TokenId) -> Result<String> {
        // Only the last three bytes can belong to a pending UTF-8 scalar.
        let mut suffix = Vec::new();
        for id in prev.iter().rev() {
            let bytes = self.surface(*id, true)?;
            suffix.extend(bytes.iter().rev().take(3 - suffix.len()).copied());
            if suffix.len() == 3 {
                break;
            }
        }
        suffix.reverse();
        let pending = suffix
            .utf8_chunks()
            .last()
            .filter(|chunk| !chunk.invalid().is_empty())
            .map(|chunk| chunk.invalid())
            .filter(|tail| std::str::from_utf8(tail).is_err_and(|e| e.error_len().is_none()))
            .unwrap_or_default();
        let mut bytes = pending.to_vec();
        bytes.extend_from_slice(self.surface(next, true)?);
        let mut text = String::new();
        for chunk in bytes.utf8_chunks() {
            text.push_str(chunk.valid());
            if std::str::from_utf8(chunk.invalid()).is_err_and(|e| e.error_len().is_some()) {
                text.push(char::REPLACEMENT_CHARACTER);
            }
        }
        Ok(text)
    }
    fn vocab_size(&self) -> usize {
        self.vocabulary.len()
    }
    fn special_tokens(&self) -> &SpecialTokens {
        &self.config
    }
    fn is_special_token(&self, id: TokenId) -> bool {
        (self.base_count..self.vocab_size()).contains(&(id.get() as usize))
    }
    fn token_id(&self, text: &str) -> Option<TokenId> {
        if let Some(id) = self.specials.get(text) {
            return Some(*id);
        }
        match self.bpe.encode_ordinary(text).as_slice() {
            [id] => Some(TokenId::new(*id)),
            _ => None,
        }
    }
    fn token_text(&self, id: TokenId) -> Option<&str> {
        std::str::from_utf8(self.vocabulary.get(id.get() as usize)?).ok()
    }
    fn token_bytes(&self, id: TokenId) -> Option<Vec<u8>> {
        self.vocabulary.get(id.get() as usize).cloned()
    }
    fn info(&self) -> TokenizerInfo {
        TokenizerInfo {
            tokenizer_type: TokenizerType::Tiktoken,
            vocab_size: self.vocab_size(),
            special_tokens: self.config.clone(),
            supports_incremental: true,
            supports_chat_template: false,
            max_token_length: None,
            model_name: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_types::PromptTokenSegment;

    fn tokenizer() -> Qwen4Tokenizer {
        let mut ranks = String::new();
        for byte in 0..=255u8 {
            use std::fmt::Write;
            writeln!(ranks, "{} {byte}", STANDARD.encode([byte])).unwrap();
        }
        let names = [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
        ];
        let added: BTreeMap<_, _> = names
            .iter()
            .enumerate()
            .map(|(i, s)| (256 + i, serde_json::json!({"content":s})))
            .collect();
        let cfg = serde_json::json!({"tokenizer_class":"Qwen4Tokenizer", "eos_token":"<|im_end|>", "pad_token":"<|endoftext|>", "added_tokens_decoder":added});
        Qwen4Tokenizer::from_bytes(ranks.as_bytes(), &serde_json::to_vec(&cfg).unwrap(), None)
            .unwrap()
    }

    #[test]
    fn literal_markers_and_split_utf8_preserve_text() {
        let tok = tokenizer();
        let raw = "<think>用户🙂</think><think>";
        let split = raw.rfind("<think>").unwrap();
        let ids = tok
            .encode_prompt_segments(
                raw,
                &[
                    PromptTokenSegment {
                        end: split,
                        allow_special: false,
                    },
                    PromptTokenSegment {
                        end: raw.len(),
                        allow_special: true,
                    },
                ],
            )
            .unwrap();
        assert!(ids[..ids.len() - 1].iter().all(|id| id.get() < 256));
        assert_eq!(ids.last().copied(), tok.token_id("<think>"));
        assert_eq!(tok.decode(&ids, false).unwrap(), raw);
        let incremental: String = ids
            .iter()
            .enumerate()
            .map(|(i, t)| tok.decode_incremental(&ids[..i], *t).unwrap())
            .collect();
        assert_eq!(incremental, raw);
    }

    // Full upstream vocabulary is a model artifact. Run explicitly against a
    // downloaded snapshot; the expected IDs are Qwen's README-tokenizer vector.
    #[test]
    #[ignore = "requires the Qwen4 model's tiktoken.model and tokenizer_config.json"]
    fn published_native_chat_vector() {
        let root = std::path::PathBuf::from(
            std::env::var_os("FERRUM_TEST_QWEN4_TOKENIZER")
                .expect("set FERRUM_TEST_QWEN4_TOKENIZER to a snapshot directory"),
        );
        let tok = Qwen4Tokenizer::from_bytes(
            &std::fs::read(root.join("tiktoken.model")).unwrap(),
            &std::fs::read(root.join("tokenizer_config.json")).unwrap(),
            None,
        )
        .unwrap();
        let pieces = [
            ("<|im_start|>system\n", true),
            ("Reasoning effort is set to high.", false),
            ("<|im_end|>\n", true),
            ("<|im_start|>user\n", true),
            (
                "Write a Python function to merge two sorted linked lists. <think>",
                false,
            ),
            ("<|im_end|>\n", true),
            ("<|im_start|>assistant\n", true),
            ("<think>", true),
        ];
        let mut text = String::new();
        let segments: Vec<_> = pieces
            .iter()
            .map(|(part, special)| {
                text.push_str(part);
                PromptTokenSegment {
                    end: text.len(),
                    allow_special: *special,
                }
            })
            .collect();
        let ids = tok.encode_prompt_segments(&text, &segments).unwrap();
        let ids: Vec<_> = ids.into_iter().map(TokenId::get).collect();
        assert_eq!(
            ids,
            [
                248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045,
                846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361,
                26003, 29, 248046, 198, 248045, 74455, 198, 248068
            ]
        );
    }
}
