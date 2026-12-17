use super::*;

/// The generation metadata hash is separate from the physical ingress owner. Equal
/// PNG bytes in a different allocation cannot inherit an admitted phase's
/// backing assumptions or replace the image between visual and causal work.
#[derive(Clone)]
pub(super) struct IngressIdentity {
    fingerprint: [u8; 32],
    images: Vec<ManagedHostBytes>,
}
impl IngressIdentity {
    pub fn new(input: ImageRequestRef<'_>) -> Self {
        Self {
            fingerprint: generation_fingerprint(input),
            images: match input {
                ImageRequestRef::Generate(_) => Vec::new(),
                ImageRequestRef::Edit(request) => request.images().cloned().collect(),
            },
        }
    }
    pub fn matches(&self, input: ImageRequestRef<'_>) -> bool {
        self.fingerprint == generation_fingerprint(input)
            && match input {
                ImageRequestRef::Generate(_) => self.images.is_empty(),
                ImageRequestRef::Edit(request) => {
                    self.images.len() == request.image_count()
                        && self
                            .images
                            .iter()
                            .zip(request.images())
                            .all(|(a, b)| a.same_region(b))
                }
            }
    }
}

fn generation_fingerprint(input: ImageRequestRef<'_>) -> [u8; 32] {
    let generation = match input {
        ImageRequestRef::Generate(request) => request,
        ImageRequestRef::Edit(request) => &request.generation,
    };
    // same_region proves immutable PNG identity without hashing megabytes of
    // encoded image again on every causal token-wave advancement.
    initialize::request_identity(ImageRequestRef::Generate(generation))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_generation::ImageEditRequest;

    #[test]
    fn expansion_ingress_requires_original_region_not_equal_bytes_or_another_slice() {
        let host = HostMemoryAccount::new(
            HostMemoryLimits::new(
                64,
                HostMemoryClassLimits {
                    input_preprocess_bytes: 64,
                    output_bytes: 0,
                    transfer_staging_bytes: 0,
                    weight_backing_bytes: 0,
                },
            )
            .unwrap(),
        );
        let backing = host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, 32)
            .unwrap()
            .freeze();
        let original = ImageEditRequest {
            references: Vec::new(),
            generation: ImageGenerationRequest {
                prompt: "make the sky blue".into(),
                width: 512,
                height: 768,
                seed: 2,
                n: 1,
            },
            image: backing.slice(4..8).unwrap(),
        };
        let identity = IngressIdentity::new(ImageRequestRef::Edit(&original));
        assert!(identity.matches(ImageRequestRef::Edit(&original.clone())));
        let mut multiple = original.clone();
        multiple.references.push(backing.slice(8..12).unwrap());
        let multiple_identity = IngressIdentity::new(ImageRequestRef::Edit(&multiple));
        assert!(multiple_identity.matches(ImageRequestRef::Edit(&multiple.clone())));
        assert!(!identity.matches(ImageRequestRef::Edit(&multiple)));
        assert!(!multiple_identity.matches(ImageRequestRef::Edit(&original)));
        let mut changed_reference = multiple.clone();
        changed_reference.references[0] = backing.slice(12..16).unwrap();
        assert!(!multiple_identity.matches(ImageRequestRef::Edit(&changed_reference)));
        assert_eq!(
            initialize::request_identity(ImageRequestRef::Edit(&multiple)),
            initialize::request_identity(ImageRequestRef::Edit(&changed_reference))
        );
        drop((multiple_identity, multiple, changed_reference));
        for image in [
            backing.slice(8..12).unwrap(),
            host.allocate_zeroed(HostMemoryClass::InputPreprocess, 4)
                .unwrap()
                .freeze(),
        ] {
            let replaced = ImageEditRequest {
                image,
                ..original.clone()
            };
            assert_eq!(
                initialize::request_identity(ImageRequestRef::Edit(&replaced)),
                initialize::request_identity(ImageRequestRef::Edit(&original))
            );
            assert!(!identity.matches(ImageRequestRef::Edit(&replaced)));
        }
        let mut changed = original.clone();
        changed.generation.seed += 1;
        assert!(!identity.matches(ImageRequestRef::Edit(&changed)));
        assert!(!identity.matches(ImageRequestRef::Generate(&original.generation)));
        drop((changed, original, backing));
        assert_eq!(host.usage().unwrap().allocated_bytes(), 32);
        drop(identity);
        assert_eq!(host.usage().unwrap().allocated_bytes(), 0);
    }
}
