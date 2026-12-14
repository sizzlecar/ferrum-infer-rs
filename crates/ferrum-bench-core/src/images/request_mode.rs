use super::{invalid, ImageBenchError};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Maximum ordered references per edit in dataset v4. Servers may support fewer.
pub const MAX_REFERENCE_IMAGES_PER_REQUEST: usize = 10;

/// Generate is the unchanged v1 default. Since v3, samples can override it.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ImageRequestMode {
    #[default]
    Generate,
    Edit {
        image: ImageReference,
    },
    /// Every position in the list is an input, including repeated images.
    EditMany {
        images: Vec<ImageReference>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageReference {
    /// CLI paths are relative to the dataset file; library callers resolve
    /// paths relative to their own process directory. This is not an identity.
    pub path: PathBuf,
    /// Optional predeclared encoded-file identity. The runner always computes
    /// and reports the actual SHA-256, even when this check is omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoded_sha256: Option<String>,
}

impl ImageRequestMode {
    pub fn is_generate(&self) -> bool {
        matches!(self, Self::Generate)
    }

    pub fn references(&self) -> &[ImageReference] {
        match self {
            Self::Generate => &[],
            Self::Edit { image } => std::slice::from_ref(image),
            Self::EditMany { images } => images,
        }
    }

    pub fn references_mut(&mut self) -> &mut [ImageReference] {
        match self {
            Self::Generate => &mut [],
            Self::Edit { image } => std::slice::from_mut(image),
            Self::EditMany { images } => images,
        }
    }

    pub fn validate(&self) -> Result<(), ImageBenchError> {
        if let Self::EditMany { images } = self {
            if !(2..=MAX_REFERENCE_IMAGES_PER_REQUEST).contains(&images.len()) {
                return Err(invalid("edit_many requires 2..=10 ordered images"));
            }
        }
        for image in self.references() {
            if image.path.as_os_str().is_empty() {
                return Err(invalid("edit reference image path must be nonempty"));
            }
            if image.encoded_sha256.as_ref().is_some_and(|digest| {
                digest.len() != 64
                    || !digest
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            }) {
                return Err(invalid("reference SHA-256 must be 64 lowercase hex digits"));
            }
        }
        Ok(())
    }

    pub(super) fn validate_for_version(&self, version: u32) -> Result<(), ImageBenchError> {
        if version < 4 && matches!(self, Self::EditMany { .. }) {
            return Err(invalid("edit_many requires dataset version 4"));
        }
        self.validate()
    }
}
