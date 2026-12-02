//! Print the full input of the UMT5 encoder for a literal, unweighted prompt.
use std::path::Path;

use anyhow::{ensure, Context, Result};
use ferrum_models::umt5_text::Umt5XxlCheckpoint;
use ferrum_quantization::SafetensorsArchive;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let file = args.next().context("expected UMT5 safetensors path")?;
    let prompt = args.next().context("expected literal prompt")?;
    ensure!(args.next().is_none(), "expected one path and one prompt");
    let file = Path::new(&file);
    let archive = SafetensorsArchive::open_single_file(
        file.parent().context("missing parent directory")?,
        file.file_name()
            .and_then(|name| name.to_str())
            .context("invalid filename")?,
    )?;
    let checkpoint = Umt5XxlCheckpoint::from_archive(archive)?;
    let input = checkpoint.tokenizer().encode_text(&prompt)?;
    serde_json::to_writer(std::io::stdout().lock(), &input)?;
    Ok(())
}
