//! Parse Make depfiles, serialize portable paths and bound file I/O for dependency evidence.

use super::*;

pub(super) fn serialize_portable_depfile(target: &str, dependencies: &[String]) -> Result<Vec<u8>> {
    validate_normalized_absolute_path(target, "portable depfile target")?;
    if dependencies.is_empty() || dependencies.len() > MAX_DEPFILE_DEPENDENCIES {
        return Err(NativeOperatorBuilderError::Invalid(
            "portable depfile dependency count is invalid".to_string(),
        ));
    }
    let mut result = escape_make_word(target)?;
    result.push(':');
    for dependency in dependencies {
        if Path::new(dependency).is_absolute() || platform::windows_path(dependency) {
            validate_normalized_absolute_path(dependency, "portable depfile dependency")?;
        } else {
            validate_relative_path(dependency)?;
        }
        result.push(' ');
        result.push_str(&escape_make_word(dependency)?);
    }
    result.push('\n');
    if result.len() > MAX_DEPFILE_BYTES {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "portable depfile exceeds {MAX_DEPFILE_BYTES} bytes"
        )));
    }
    let (parsed_target, parsed_dependencies) =
        parse_portable_make_depfile(&result, Path::new("<portable-depfile>"))?;
    if parsed_target != target || parsed_dependencies != dependencies {
        return Err(NativeOperatorBuilderError::Invalid(
            "portable depfile serialization did not round-trip".to_string(),
        ));
    }
    Ok(result.into_bytes())
}

pub(super) fn escape_make_word(value: &str) -> Result<String> {
    if value.is_empty()
        || value.len() > MAX_DEPFILE_WORD_BYTES
        || value
            .chars()
            .any(|character| matches!(character, '\0' | '\n' | '\r'))
    {
        return Err(NativeOperatorBuilderError::Invalid(
            "make depfile word must be non-empty and single-line".to_string(),
        ));
    }
    let mut result = String::with_capacity(value.len());
    for character in value.chars() {
        if matches!(character, '\\' | ' ' | '\t' | ':' | '#' | '$') {
            result.push('\\');
        }
        result.push(character);
    }
    Ok(result)
}

pub(super) fn normalize_absolute_posix_path_lexically(value: &str, label: &str) -> Result<String> {
    if platform::windows_path(value) {
        return platform::normalize_windows_path(value);
    }
    if !value.starts_with('/')
        || value.contains('\\')
        || value
            .chars()
            .any(|character| matches!(character, '\0' | '\n' | '\r'))
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{label} must be an absolute POSIX path: {value}"
        )));
    }
    let mut components = Vec::new();
    for component in value.split('/') {
        match component {
            "" | "." => {}
            ".." => {
                if components.pop().is_none() {
                    return Err(NativeOperatorBuilderError::Invalid(format!(
                        "{label} escapes the filesystem root: {value}"
                    )));
                }
            }
            _ => components.push(component),
        }
    }
    if components.is_empty() {
        Ok("/".to_string())
    } else {
        Ok(format!("/{}", components.join("/")))
    }
}

pub(super) fn validate_normalized_absolute_path(value: &str, label: &str) -> Result<()> {
    if platform::windows_path(value) {
        platform::normalize_windows_path(value)?;
        if value
            .split(['/', '\\'])
            .any(|part| matches!(part, "." | ".."))
        {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "{label} is not normalized: {value}"
            )));
        }
        return Ok(());
    }
    if value == "/" {
        return Ok(());
    }
    if !value.starts_with('/')
        || value.contains('\\')
        || value.ends_with('/')
        || value[1..]
            .split('/')
            .any(|component| component.is_empty() || component == "." || component == "..")
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{label} must be a normalized absolute POSIX path: {value}"
        )));
    }
    Ok(())
}

pub(super) fn normalize_portable_relative_path(path: &Path) -> Result<String> {
    let raw = path.to_str().ok_or_else(|| {
        NativeOperatorBuilderError::Invalid(format!(
            "depfile path is not valid UTF-8: {}",
            path.display()
        ))
    })?;
    if raw.contains('\\')
        || raw
            .chars()
            .any(|character| matches!(character, '\0' | '\n' | '\r'))
    {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "depfile path is not a relative POSIX path: {}",
            path.display()
        )));
    }
    let mut components = Vec::new();
    for component in path.components() {
        match component {
            std::path::Component::Normal(value) => {
                components.push(value.to_str().ok_or_else(|| {
                    NativeOperatorBuilderError::Invalid(format!(
                        "depfile path is not valid UTF-8: {}",
                        path.display()
                    ))
                })?)
            }
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if components.pop().is_none() {
                    return Err(NativeOperatorBuilderError::Invalid(format!(
                        "depfile path escapes its working directory: {}",
                        path.display()
                    )));
                }
            }
            _ => {
                return Err(NativeOperatorBuilderError::Invalid(format!(
                    "depfile path is not normalized beneath its working directory: {}",
                    path.display()
                )))
            }
        }
    }
    let normalized = components.join("/");
    validate_relative_path(&normalized)?;
    Ok(normalized)
}

pub(super) fn read_bounded_regular_file(
    path: &Path,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    options.custom_flags(libc::O_NOFOLLOW);
    let file = options
        .open(path)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let metadata = file
        .metadata()
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    if !metadata.is_file() || metadata.len() > max_bytes as u64 {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{label} is not a regular file or exceeds {max_bytes} bytes: {}",
            path.display()
        )));
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(max_bytes as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    if bytes.len() > max_bytes {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "{label} grew beyond {max_bytes} bytes while reading: {}",
            path.display()
        )));
    }
    Ok(bytes)
}

pub(super) fn atomic_write_bytes(destination: &Path, bytes: &[u8]) -> Result<()> {
    let parent = destination.parent().ok_or_else(|| {
        NativeOperatorBuilderError::Invalid(format!(
            "atomic write destination has no parent: {}",
            destination.display()
        ))
    })?;
    fs::create_dir_all(parent).map_err(|source| NativeOperatorBuilderError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    let mut temporary =
        NamedTempFile::new_in(parent).map_err(|source| NativeOperatorBuilderError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    temporary
        .write_all(bytes)
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: temporary.path().to_path_buf(),
            source,
        })?;
    temporary
        .as_file_mut()
        .flush()
        .and_then(|()| temporary.as_file().sync_all())
        .map_err(|source| NativeOperatorBuilderError::Io {
            path: temporary.path().to_path_buf(),
            source,
        })?;
    temporary
        .persist(destination)
        .map_err(|error| NativeOperatorBuilderError::Io {
            path: destination.to_path_buf(),
            source: error.error,
        })?;
    Ok(())
}

pub(super) fn parse_make_depfile(raw: &str, path: &Path) -> Result<(String, Vec<String>)> {
    if depfile::is_windows_rule(raw) {
        return depfile::parse_windows_rule(raw, path);
    }
    if raw.len() > MAX_DEPFILE_BYTES || raw.trim().is_empty() || raw.as_bytes().contains(&0) {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "depfile is too large, empty, or contains NUL: {}",
            path.display()
        )));
    }
    let normalized = raw.replace("\\\r\n", "").replace("\\\n", "");
    let normalized = normalized.trim_end_matches(&['\r', '\n'][..]);
    if normalized.contains('\n') || normalized.contains('\r') {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "depfile contains more than one make rule: {}",
            path.display()
        )));
    }
    let mut escaped = false;
    let mut delimiter = None;
    for (index, character) in normalized.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match character {
            '\\' => escaped = true,
            ':' => {
                delimiter = Some(index);
                break;
            }
            '\n' | '\r' => {
                return Err(NativeOperatorBuilderError::Invalid(format!(
                    "depfile contains multiple or unterminated rules: {}",
                    path.display()
                )))
            }
            _ => {}
        }
    }
    let delimiter = delimiter.ok_or_else(|| {
        NativeOperatorBuilderError::Invalid(format!(
            "depfile has no make target delimiter: {}",
            path.display()
        ))
    })?;
    let targets = parse_make_words(&normalized[..delimiter], path, 1)?;
    let dependencies =
        parse_make_words(&normalized[delimiter + 1..], path, MAX_DEPFILE_DEPENDENCIES)?;
    if targets.len() != 1 || dependencies.is_empty() {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "depfile target/dependency count or word size is invalid: {}",
            path.display()
        )));
    }
    Ok((targets[0].clone(), dependencies))
}

pub(super) fn parse_portable_make_depfile(raw: &str, path: &Path) -> Result<(String, Vec<String>)> {
    if depfile::is_windows_rule(raw) {
        depfile::parse_windows_portable_rule(raw, path)
    } else {
        parse_make_depfile(raw, path)
    }
}

fn parse_make_words(value: &str, path: &Path, max_words: usize) -> Result<Vec<String>> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut escaped = false;
    for character in value.chars() {
        if escaped {
            word.push(character);
            if word.len() > MAX_DEPFILE_WORD_BYTES {
                return Err(NativeOperatorBuilderError::Invalid(format!(
                    "depfile word exceeds {MAX_DEPFILE_WORD_BYTES} bytes: {}",
                    path.display()
                )));
            }
            escaped = false;
            continue;
        }
        match character {
            '\\' => escaped = true,
            '\n' | '\r' => unreachable!("newlines rejected before make-word parsing"),
            character if character.is_whitespace() => {
                if !word.is_empty() {
                    if words.len() >= max_words {
                        return Err(NativeOperatorBuilderError::Invalid(format!(
                            "depfile exceeds its word-count limit: {}",
                            path.display()
                        )));
                    }
                    words.push(std::mem::take(&mut word));
                }
            }
            _ => {
                word.push(character);
                if word.len() > MAX_DEPFILE_WORD_BYTES {
                    return Err(NativeOperatorBuilderError::Invalid(format!(
                        "depfile word exceeds {MAX_DEPFILE_WORD_BYTES} bytes: {}",
                        path.display()
                    )));
                }
            }
        }
    }
    if escaped {
        return Err(NativeOperatorBuilderError::Invalid(format!(
            "depfile ends with an incomplete escape: {}",
            path.display()
        )));
    }
    if !word.is_empty() {
        if words.len() >= max_words {
            return Err(NativeOperatorBuilderError::Invalid(format!(
                "depfile exceeds its word-count limit: {}",
                path.display()
            )));
        }
        words.push(word);
    }
    Ok(words)
}
