//! Inspect native object identities and verify MSVC archive membership.

use super::*;

pub(crate) fn native_object_identity_file(path: &Path) -> Result<NativeOperatorObjectIdentity> {
    let bytes = fs::read(path).map_err(|source| NativeOperatorBuilderError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    native_object_identity_bytes(&bytes, &path.display().to_string())
}

pub(super) fn native_object_identity_for_host(
    path: &Path,
    abi: Option<&NativeOperatorHostAbi>,
) -> Result<NativeOperatorObjectIdentity> {
    if let Some(abi) = abi.filter(|abi| platform::is_msvc(Some(abi))) {
        let bytes = fs::read(path).map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        return ferrum_native_ops::inspect_msvc_object(&bytes, &abi.target)
            .map(|inspection| inspection.identity)
            .map_err(NativeOperatorBuilderError::Invalid);
    }
    native_object_identity_file(path)
}

pub(super) fn validate_msvc_archive_against_commands(
    path: &Path,
    commands: &[NativeOperatorSourceBuildCommand],
    abi: Option<&NativeOperatorHostAbi>,
) -> Result<()> {
    let Some(abi) = abi.filter(|abi| platform::is_msvc(Some(abi))) else {
        return Ok(());
    };
    let bytes = fs::read(path).map_err(|source| NativeOperatorBuilderError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let archive = ferrum_native_ops::inspect_msvc_archive(&bytes, &abi.target)
        .map_err(NativeOperatorBuilderError::Invalid)?;
    let members = archive
        .members
        .iter()
        .map(|member| (member.name.as_str(), member))
        .collect::<BTreeMap<_, _>>();
    let object_commands = commands
        .iter()
        .filter(|command| command.translation_unit.is_some())
        .collect::<Vec<_>>();
    if members.len() != object_commands.len() || members.len() != archive.members.len() {
        return Err(NativeOperatorBuilderError::Invalid(
            "MSVC archive members differ from compiled object inventory".to_string(),
        ));
    }
    for command in object_commands {
        let name = command
            .object_file
            .as_deref()
            .map(platform::basename)
            .ok_or_else(|| {
                NativeOperatorBuilderError::Invalid("MSVC command has no object path".to_string())
            })?;
        if members.get(name).is_none_or(|member| {
            command.object_sha256.as_deref() != Some(member.sha256.as_str())
                || command.object_size_bytes != Some(member.bytes.len() as u64)
                || command.object_identity.as_ref() != Some(&member.object.identity)
        }) {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "MSVC archive member differs from its compiled or cached object: {name}"
            )));
        }
    }
    Ok(())
}

pub(super) fn native_object_size(path: &Path) -> Result<u64> {
    let size_bytes = fs::metadata(path)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    if size_bytes == 0 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "native object is empty: {}",
            path.display()
        )));
    }
    Ok(size_bytes)
}

pub(crate) fn native_object_identity_bytes(
    bytes: &[u8],
    context: &str,
) -> Result<NativeOperatorObjectIdentity> {
    if bytes.len() >= 20 && bytes.starts_with(b"\x7fELF") {
        let class_bits = match bytes[4] {
            1 => 32,
            2 => 64,
            value => {
                return Err(NativeOperatorBuilderError::Invalid(format!(
                    "unsupported ELF class in {context}: {value}"
                )))
            }
        };
        let endianness = match bytes[5] {
            1 => NativeOperatorObjectEndianness::Little,
            2 => NativeOperatorObjectEndianness::Big,
            value => {
                return Err(NativeOperatorBuilderError::Invalid(format!(
                    "unsupported ELF endianness in {context}: {value}"
                )))
            }
        };
        let machine = u32::from(read_u16(&bytes[18..20], endianness));
        let identity = NativeOperatorObjectIdentity {
            format: NativeOperatorObjectFormat::Elf,
            class_bits,
            endianness,
            machine,
        };
        validate_native_object_identity(&identity, context)?;
        return Ok(identity);
    }

    if bytes.len() >= 8 {
        let (class_bits, endianness) = match &bytes[..4] {
            [0xce, 0xfa, 0xed, 0xfe] => (32, NativeOperatorObjectEndianness::Little),
            [0xfe, 0xed, 0xfa, 0xce] => (32, NativeOperatorObjectEndianness::Big),
            [0xcf, 0xfa, 0xed, 0xfe] => (64, NativeOperatorObjectEndianness::Little),
            [0xfe, 0xed, 0xfa, 0xcf] => (64, NativeOperatorObjectEndianness::Big),
            _ => (0, NativeOperatorObjectEndianness::Little),
        };
        if class_bits != 0 {
            let machine = read_u32(&bytes[4..8], endianness);
            let identity = NativeOperatorObjectIdentity {
                format: NativeOperatorObjectFormat::MachO,
                class_bits,
                endianness,
                machine,
            };
            validate_native_object_identity(&identity, context)?;
            return Ok(identity);
        }
    }

    if bytes.len() >= 20 {
        let machine = u16::from_le_bytes([bytes[0], bytes[1]]);
        if matches!(machine, 0x014c | 0x01c0 | 0x01c4 | 0x8664 | 0xaa64) {
            let identity = NativeOperatorObjectIdentity {
                format: NativeOperatorObjectFormat::Coff,
                class_bits: if matches!(machine, 0x8664 | 0xaa64) {
                    64
                } else {
                    32
                },
                endianness: NativeOperatorObjectEndianness::Little,
                machine: u32::from(machine),
            };
            validate_native_object_identity(&identity, context)?;
            return Ok(identity);
        }
    }

    Err(NativeOperatorBuilderError::Invalid(format!(
        "native object has no supported ELF, Mach-O, or COFF header: {context}"
    )))
}

pub(crate) fn validate_native_object_identity(
    identity: &NativeOperatorObjectIdentity,
    context: &str,
) -> Result<()> {
    if !matches!(identity.class_bits, 32 | 64) || identity.machine == 0 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "native object identity is incomplete for {context}: {identity:?}"
        )));
    }
    if identity.format == NativeOperatorObjectFormat::Coff
        && identity.endianness != NativeOperatorObjectEndianness::Little
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "COFF object must be little-endian for {context}"
        )));
    }
    Ok(())
}

fn read_u16(bytes: &[u8], endianness: NativeOperatorObjectEndianness) -> u16 {
    let bytes = [bytes[0], bytes[1]];
    match endianness {
        NativeOperatorObjectEndianness::Little => u16::from_le_bytes(bytes),
        NativeOperatorObjectEndianness::Big => u16::from_be_bytes(bytes),
    }
}

fn read_u32(bytes: &[u8], endianness: NativeOperatorObjectEndianness) -> u32 {
    let bytes = [bytes[0], bytes[1], bytes[2], bytes[3]];
    match endianness {
        NativeOperatorObjectEndianness::Little => u32::from_le_bytes(bytes),
        NativeOperatorObjectEndianness::Big => u32::from_be_bytes(bytes),
    }
}
