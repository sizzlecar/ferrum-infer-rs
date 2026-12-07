use clap::{ArgMatches, Args, Command, FromArgMatches};
use ferrum_types::{FerrumError, PromptMedia, PromptMediaKind};
use std::{io::Read, path::PathBuf};

#[derive(Args)]
struct MediaFlags {
    /// Input image for the first chat turn or media generation. Repeat to add images.
    /// Vision chat accepts PNG, JPEG and WebP. Image editing accepts 8-bit RGB/RGBA PNG.
    #[arg(long, value_name = "FILE")]
    image: Vec<PathBuf>,
    /// MP4 video input for the first chat turn. Repeat or interleave with --image in prompt order.
    #[arg(long, value_name = "FILE")]
    video: Vec<PathBuf>,
}

#[derive(Debug, Default)]
pub(super) struct MediaFiles(Vec<(PromptMediaKind, PathBuf)>);

impl Args for MediaFiles {
    fn augment_args(command: Command) -> Command {
        MediaFlags::augment_args(command)
    }
    fn augment_args_for_update(command: Command) -> Command {
        MediaFlags::augment_args_for_update(command)
    }
}

impl FromArgMatches for MediaFiles {
    fn from_arg_matches(matches: &ArgMatches) -> Result<Self, clap::Error> {
        let mut ordered = Vec::new();
        for (id, kind) in [
            ("image", PromptMediaKind::Image),
            ("video", PromptMediaKind::Video),
        ] {
            if let Some(paths) = matches.get_many::<PathBuf>(id) {
                ordered.extend(
                    matches
                        .indices_of(id)
                        .into_iter()
                        .flatten()
                        .zip(paths)
                        .map(|(index, path)| (index, kind, path.clone())),
                );
            }
        }
        ordered.sort_unstable_by_key(|entry| entry.0);
        Ok(Self(
            ordered
                .into_iter()
                .map(|(_, kind, path)| (kind, path))
                .collect(),
        ))
    }
    fn update_from_arg_matches(&mut self, matches: &ArgMatches) -> Result<(), clap::Error> {
        if matches.contains_id("image") || matches.contains_id("video") {
            *self = Self::from_arg_matches(matches)?;
        }
        Ok(())
    }
}

impl MediaFiles {
    pub(super) fn image_paths(self) -> anyhow::Result<Vec<PathBuf>> {
        self.0
            .into_iter()
            .map(|(kind, path)| {
                anyhow::ensure!(
                    kind == PromptMediaKind::Image,
                    "--video is an input to a vision chat model"
                );
                Ok(path)
            })
            .collect()
    }

    pub(super) fn read_chat_inputs(self) -> ferrum_types::Result<Vec<PromptMedia>> {
        let limit = ferrum_server::chat_media::input_byte_limit();
        self.0
            .into_iter()
            .map(|(kind, path)| {
                let read_error = |e: std::io::Error| {
                    FerrumError::invalid_request(format!("{}: {e}", path.display()))
                };
                let file = std::fs::File::open(&path).map_err(read_error)?;
                let mut bytes = Vec::new();
                file.take(limit as u64 + 1)
                    .read_to_end(&mut bytes)
                    .map_err(read_error)?;
                ferrum_server::chat_media::media_from_bytes(kind, bytes)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct ChatFlags {
        #[command(flatten)]
        media: MediaFiles,
    }

    #[test]
    fn interleaved_chat_files_keep_their_kind_and_command_line_order() {
        let args = ChatFlags::try_parse_from([
            "ferrum", "--video", "a.mp4", "--image", "b.png", "--video", "c.mp4",
        ])
        .unwrap();
        assert_eq!(
            args.media.0,
            vec![
                (PromptMediaKind::Video, "a.mp4".into()),
                (PromptMediaKind::Image, "b.png".into()),
                (PromptMediaKind::Video, "c.mp4".into()),
            ]
        );
        assert!(args.media.image_paths().is_err());
    }
}
