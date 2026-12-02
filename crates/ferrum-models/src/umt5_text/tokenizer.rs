use anyhow::{ensure, Context, Result};
use sentencepiece_rs::{ModelType, SentencePieceProcessor};

const PAD: u32 = 0;
const EOS: u32 = 1;
const MIN_TOKENS: usize = 512;

pub struct Umt5Tokenizer {
    processor: SentencePieceProcessor,
}

/// Encoder IDs and bidirectional key padding mask for one sequence. EOS is
/// part of the attended prefix; positions after EOS are masked.
#[derive(Debug, PartialEq, Eq, serde::Serialize)]
pub struct Umt5TextInput {
    pub token_ids: Vec<u32>,
    pub attention_mask: Vec<u8>,
}

impl Umt5Tokenizer {
    /// Read the original SentencePiece ModelProto including its compiled
    /// Unicode normalizer, user-defined pieces and byte fallback settings.
    pub fn from_model(bytes: &[u8]) -> Result<Self> {
        let processor = SentencePieceProcessor::from_serialized_model(bytes)
            .context("invalid UMT5 SentencePiece model")?;
        ensure!(
            processor.model().model_type() == ModelType::Unigram
                && processor.eos_id() == Some(EOS as usize)
                && processor.pad_id() == Some(PAD as usize),
            "UMT5 expects a Unigram SentencePiece model with EOS 1 and PAD 0"
        );
        ensure!(
            processor.model().vocab_size() as u64 <= super::XXL.vocabulary,
            "UMT5 SentencePiece IDs exceed the embedding table"
        );
        Ok(Self { processor })
    }

    /// Encode literal text with the checkpoint's tokenizer. UMT5 has no BOS
    /// and uses a minimum sequence length. Long inputs retain every token.
    pub fn encode_text(&self, text: &str) -> Result<Umt5TextInput> {
        let pieces = self.processor.encode_to_ids(text)?;
        let attended = pieces.len() + 1;
        let length = attended.max(MIN_TOKENS);
        let mut token_ids = Vec::with_capacity(length);
        token_ids.extend(pieces.into_iter().map(|token| token as u32));
        token_ids.push(EOS);
        token_ids.resize(length, PAD);
        let mut attention_mask = vec![0; length];
        attention_mask[..attended].fill(1);
        Ok(Umt5TextInput {
            token_ids,
            attention_mask,
        })
    }
}
