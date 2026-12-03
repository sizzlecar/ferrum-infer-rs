use super::S3StorageError;
use axum::body::Bytes;
use futures::stream;
use std::io::{self, Read};

fn require_eof(r: &mut impl Read) -> io::Result<()> {
    let mut byte = [0u8; 1];
    loop {
        match r.read(&mut byte) {
            Ok(0) => return Ok(()),
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "object exceeds its declared length",
                ))
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

/// A blocking artifact reader is moved to the blocking pool for each bounded
/// chunk. Dropping the HTTP body stops further reads and releases the owner.
pub(super) async fn body<R: Read + Send + 'static>(
    mut reader: R,
    length: u64,
) -> Result<reqwest::Body, S3StorageError> {
    if length == 0 {
        tokio::task::spawn_blocking(move || require_eof(&mut reader))
            .await
            .map_err(|_| S3StorageError::Transport)?
            .map_err(|_| S3StorageError::Transport)?;
        return Ok(Vec::new().into());
    }
    let chunks = stream::try_unfold((reader, length), |(mut reader, left)| async move {
        if left == 0 {
            return Ok::<_, io::Error>(None);
        }
        let count = left.min(64 * 1024) as usize;
        tokio::task::spawn_blocking(move || {
            let mut data = vec![0; count];
            reader.read_exact(&mut data)?;
            let next = left - count as u64;
            if next == 0 {
                require_eof(&mut reader)?;
            }
            Ok(Some((Bytes::from(data), (reader, next))))
        })
        .await
        .map_err(io::Error::other)?
    });
    Ok(reqwest::Body::wrap_stream(chunks))
}
