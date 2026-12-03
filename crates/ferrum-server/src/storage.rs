//! Publish media to S3-compatible storage and issue public or time-limited download URLs.
use axum::body::Bytes;
use http::{header, Method};
use reqsign_aws_v4::{Credential, RequestSigner, StaticCredentialProvider};
use reqsign_core::{Context, Signer};
use reqwest::{Client, Url};
use serde::{Deserialize, Serialize};
use std::{error::Error as _, fmt, io, io::Read, sync::Arc, time::Duration};
use thiserror::Error;

mod reader;
#[cfg(test)]
mod tests;

const MAX_PUT_BYTES: u64 = 5 * 1024 * 1024 * 1024;
const MAX_PRESIGN_SECONDS: u64 = 7 * 24 * 60 * 60;

#[derive(Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct S3StorageConfig {
    /// HTTP(S) endpoint, optionally with a reverse-proxy path. An empty endpoint uses regional AWS S3.
    pub endpoint: String,
    pub region: String,
    pub bucket: String,
    pub prefix: String,
    #[serde(skip_serializing)]
    pub access_key_id: String,
    #[serde(skip_serializing)]
    pub secret_access_key: String,
    #[serde(skip_serializing)]
    pub session_token: Option<String>,
    pub presign_ttl_seconds: u64,
    /// Maximum time for a single HTTP request, including an upload of its body.
    pub request_timeout_seconds: u64,
    pub delivery: S3Delivery,
}
/// Public base URLs address a bucket's root, including any reverse-proxy prefix.
#[derive(Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum S3Delivery {
    #[default]
    Presigned,
    Public {
        base_url: String,
    },
}

impl Default for S3StorageConfig {
    fn default() -> Self {
        Self {
            endpoint: String::new(),
            region: "us-east-1".into(),
            bucket: String::new(),
            prefix: String::new(),
            access_key_id: String::new(),
            secret_access_key: String::new(),
            session_token: None,
            presign_ttl_seconds: 3600,
            request_timeout_seconds: 300,
            delivery: S3Delivery::default(),
        }
    }
}
impl fmt::Debug for S3StorageConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Even before validation an endpoint might contain userinfo or a query.
        f.debug_struct("S3StorageConfig")
            .field("presign_ttl_seconds", &self.presign_ttl_seconds)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Error)]
pub enum S3StorageError {
    #[error("invalid S3 configuration: {0}")]
    Configuration(&'static str),
    #[error("invalid relative S3 object key")]
    InvalidKey,
    #[error("invalid object content type")]
    InvalidContentType,
    #[error("object exceeds the S3 single-PUT limit")]
    TooLarge,
    #[error("could not sign the S3 request")]
    Signing,
    #[error("S3 request timed out")]
    Timeout,
    #[error("S3 connection could not be established")]
    Connect,
    #[error("S3 HTTP transport failed")]
    Transport,
    #[error("could not open the local object for upload")]
    SourceOpen,
    #[error("local upload source read failed ({0:?})")]
    SourceRead(io::ErrorKind),
    #[error("local upload reader worker stopped")]
    SourceWorker,
    #[error("S3 rejected the request (HTTP {0})")]
    Response(u16),
}

impl S3StorageError {
    fn from_request(error: reqwest::Error) -> Self {
        // Request errors and their sources may contain signed URLs. Retain only the
        // failure category and our own local I/O kind in logs and API responses.
        let mut source = error.source();
        while let Some(cause) = source {
            if let Some(local) = cause.downcast_ref::<Self>() {
                match local {
                    Self::SourceRead(kind) => return Self::SourceRead(*kind),
                    Self::SourceWorker => return Self::SourceWorker,
                    _ => {}
                }
            }
            source = cause.source();
        }
        if error.is_timeout() {
            Self::Timeout
        } else if error.is_connect() {
            Self::Connect
        } else {
            Self::Transport
        }
    }

    fn retryable(&self) -> bool {
        matches!(
            self,
            Self::Timeout
                | Self::Connect
                | Self::Transport
                | Self::Response(408 | 429 | 500 | 502 | 503 | 504)
        )
    }
}

#[derive(Clone, Serialize)]
pub struct StoredObject {
    /// The same relative key accepted by presign_get.
    pub key: String,
    /// Public media URL or a bearer URL valid until the configured expiry.
    pub url: String,
}
impl fmt::Debug for StoredObject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoredObject").finish_non_exhaustive()
    }
}

#[derive(Clone)]
pub struct S3ObjectStore {
    client: Client,
    signer: Arc<Signer<Credential>>,
    endpoint: Url,
    public_base: Option<Url>,
    bucket: String,
    prefix: String,
    ttl: Duration,
}
impl fmt::Debug for S3ObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3ObjectStore")
            .field("ttl", &self.ttl)
            .finish_non_exhaustive()
    }
}
fn safe_path(path: &str) -> bool {
    path.split('/').all(|part| {
        !part.is_empty()
            && part != "."
            && part != ".."
            && !part.contains('\\')
            && !part.chars().any(char::is_control)
    })
}

fn parse_base(url: &str) -> Result<Url, S3StorageError> {
    let error = S3StorageError::Configuration(
        "S3 URLs require an HTTP(S) origin without credentials, query or fragment",
    );
    let Ok(url) = Url::parse(url) else {
        return Err(error);
    };
    if !matches!(url.scheme(), "http" | "https")
        || url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(error);
    }
    Ok(url)
}

impl S3ObjectStore {
    pub fn new(config: &S3StorageConfig) -> Result<Self, S3StorageError> {
        use S3StorageError::Configuration;
        let region = &config.region;
        if region.is_empty()
            || !region
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-')
        {
            return Err(Configuration(
                "region must be a nonempty signing-region name",
            ));
        }
        let bucket = &config.bucket;
        if !(3..=63).contains(&bucket.len())
            || !bucket
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'.' | b'-'))
            || !bucket.as_bytes()[0].is_ascii_alphanumeric()
            || !bucket.as_bytes()[bucket.len() - 1].is_ascii_alphanumeric()
            || bucket.contains("..")
        {
            return Err(Configuration("bucket must be a valid S3 bucket name"));
        }
        let prefix = config.prefix.strip_suffix('/').unwrap_or(&config.prefix);
        if (!prefix.is_empty() && !safe_path(prefix))
            || config.prefix.starts_with('/')
            || prefix.len() > 1022
        {
            return Err(Configuration("prefix must be a relative object path"));
        }
        if !(1..=MAX_PRESIGN_SECONDS).contains(&config.presign_ttl_seconds) {
            return Err(Configuration(
                "GET link expiry must be between one second and seven days",
            ));
        }
        let endpoint = if config.endpoint.is_empty() {
            let suffix = if region.starts_with("cn-") {
                "amazonaws.com.cn"
            } else {
                "amazonaws.com"
            };
            parse_base(&format!("https://s3.{region}.{suffix}"))?
        } else {
            parse_base(&config.endpoint)?
        };
        let public_base = match &config.delivery {
            S3Delivery::Presigned => None,
            S3Delivery::Public { base_url } => Some(parse_base(base_url)?),
        };
        if config.access_key_id.trim().is_empty()
            || config.secret_access_key.trim().is_empty()
            || config.session_token.as_deref().is_some_and(str::is_empty)
        {
            return Err(Configuration("an access key ID and secret key are required; an optional session token must be nonempty"));
        }
        let mut provider =
            StaticCredentialProvider::new(&config.access_key_id, &config.secret_access_key);
        if let Some(token) = &config.session_token {
            provider = provider.with_session_token(token);
        }
        let signer = Signer::new(
            Context::new(),
            provider,
            RequestSigner::new("s3", region).with_standard_session_token(),
        );
        if config.request_timeout_seconds == 0 {
            return Err(Configuration("S3 request timeout must be positive"));
        }
        let client = Client::builder()
            .timeout(Duration::from_secs(config.request_timeout_seconds))
            .redirect(reqwest::redirect::Policy::none())
            .referer(false)
            .build()
            .map_err(|_| Configuration("could not construct the S3 HTTP transport"))?;
        Ok(Self {
            client,
            signer: Arc::new(signer),
            endpoint,
            public_base,
            bucket: bucket.clone(),
            prefix: prefix.to_owned(),
            ttl: Duration::from_secs(config.presign_ttl_seconds),
        })
    }
    pub fn endpoint(&self) -> &Url {
        &self.endpoint
    }
    pub fn endpoint_origin(&self) -> String {
        self.endpoint.origin().ascii_serialization()
    }

    pub fn public_base(&self) -> Option<&Url> {
        self.public_base.as_ref()
    }

    pub fn public_origin(&self) -> Option<String> {
        self.public_base
            .as_ref()
            .map(|url| url.origin().ascii_serialization())
    }

    fn key_url(&self, base: &Url, bucket: Option<&str>, key: &str) -> Result<Url, S3StorageError> {
        if !safe_path(key)
            || key.len() + self.prefix.len() + usize::from(!self.prefix.is_empty()) > 1024
        {
            return Err(S3StorageError::InvalidKey);
        }
        let mut url = base.clone();
        {
            let mut path = url
                .path_segments_mut()
                .map_err(|_| S3StorageError::InvalidKey)?;
            path.pop_if_empty();
            if let Some(bucket) = bucket {
                path.push(bucket);
            }
            if !self.prefix.is_empty() {
                path.extend(self.prefix.split('/'));
            }
            path.extend(key.split('/'));
        }
        Ok(url)
    }
    fn object_url(&self, key: &str) -> Result<Url, S3StorageError> {
        self.key_url(&self.endpoint, Some(&self.bucket), key)
    }

    /// Identifies the PUT destination across restarts and signing-key rotation.
    pub(crate) fn object_identity(&self, key: &str) -> Result<String, S3StorageError> {
        use sha2::{Digest, Sha256};
        let url = self.object_url(key)?;
        Ok(format!("{:x}", Sha256::digest(url.as_str().as_bytes())))
    }

    pub async fn download_url(&self, key: &str) -> Result<String, S3StorageError> {
        match &self.public_base {
            Some(base) => Ok(self.key_url(base, None, key)?.into()),
            None => self.presign_get(key).await,
        }
    }

    pub async fn presign_get(&self, key: &str) -> Result<String, S3StorageError> {
        let url = self.object_url(key)?;
        let req = http::Request::get(url.as_str())
            .body(())
            .map_err(|_| S3StorageError::InvalidKey)?;
        let (mut parts, _) = req.into_parts();
        self.signer
            .sign(&mut parts, Some(self.ttl))
            .await
            .map_err(|_| S3StorageError::Signing)?;
        Ok(parts.uri.to_string())
    }
    async fn put(
        &self,
        key: &str,
        content_type: &str,
        length: u64,
        body: reqwest::Body,
    ) -> Result<(), S3StorageError> {
        if length > MAX_PUT_BYTES {
            return Err(S3StorageError::TooLarge);
        }
        let url = self.object_url(key)?;
        let media = header::HeaderValue::from_str(content_type)
            .map_err(|_| S3StorageError::InvalidContentType)?;
        if content_type.parse::<mime::Mime>().is_err() {
            return Err(S3StorageError::InvalidContentType);
        }
        let req = http::Request::builder()
            .method(Method::PUT)
            .uri(url.as_str())
            .header(header::CONTENT_TYPE, media)
            .header(header::CONTENT_LENGTH, length)
            .body(())
            .map_err(|_| S3StorageError::Signing)?;
        self.send(req, Some(body)).await
    }

    async fn send(
        &self,
        req: http::Request<()>,
        body: Option<reqwest::Body>,
    ) -> Result<(), S3StorageError> {
        let (mut parts, _) = req.into_parts();
        self.signer
            .sign(&mut parts, None)
            .await
            .map_err(|_| S3StorageError::Signing)?;
        let mut request = self
            .client
            .request(parts.method, parts.uri.to_string())
            .headers(parts.headers);
        if let Some(body) = body {
            request = request.body(body);
        }
        let response = request.send().await.map_err(S3StorageError::from_request)?;
        if !response.status().is_success() {
            return Err(S3StorageError::Response(response.status().as_u16()));
        }
        Ok(())
    }
    /// Delete the same relative key passed to either upload method.
    pub async fn delete(&self, key: &str) -> Result<(), S3StorageError> {
        let url = self.object_url(key)?;
        let request = http::Request::delete(url.as_str())
            .body(())
            .map_err(|_| S3StorageError::InvalidKey)?;
        self.send(request, None).await
    }

    /// Upload an existing body while preserving its managed allocation.
    pub async fn put_bytes(
        &self,
        key: &str,
        content_type: &str,
        body: Bytes,
    ) -> Result<(), S3StorageError> {
        self.put(key, content_type, body.len() as u64, body.into())
            .await
    }
    /// Stream an exact-length artifact from a blocking reader in bounded chunks.
    pub async fn put_reader(
        &self,
        key: &str,
        content_type: &str,
        length: u64,
        source: impl Read + Send + 'static,
    ) -> Result<(), S3StorageError> {
        if length > MAX_PUT_BYTES {
            return Err(S3StorageError::TooLarge);
        }
        let body = reader::body(source, length).await?;
        self.put(key, content_type, length, body).await
    }
    /// Replay a retained artifact from byte zero on transient failures. Each
    /// attempt signs a fresh PUT to the same key, including ambiguous timeouts.
    pub(crate) async fn put_reopenable<R, F, E>(
        &self,
        key: &str,
        content_type: &str,
        length: u64,
        open: F,
    ) -> Result<(), S3StorageError>
    where
        R: Read + Send + 'static,
        F: Fn() -> Result<R, E> + Send + Sync + 'static,
        E: Send + 'static,
    {
        if length > MAX_PUT_BYTES {
            return Err(S3StorageError::TooLarge);
        }
        let open = Arc::new(open);
        let mut delays = [Duration::from_millis(250), Duration::from_secs(1)].into_iter();
        loop {
            let open = Arc::clone(&open);
            let reader = tokio::task::spawn_blocking(move || open())
                .await
                .map_err(|_| S3StorageError::SourceWorker)?
                .map_err(|_| S3StorageError::SourceOpen)?;
            match self.put_reader(key, content_type, length, reader).await {
                Err(error) if error.retryable() => {
                    let Some(delay) = delays.next() else {
                        return Err(error);
                    };
                    tracing::warn!(%error, ?delay, "retrying video object upload");
                    tokio::time::sleep(delay).await;
                }
                result => return result,
            }
        }
    }
    async fn stored_object(&self, key: &str) -> Result<StoredObject, S3StorageError> {
        Ok(StoredObject {
            key: key.to_owned(),
            url: self.download_url(key).await?,
        })
    }
    pub async fn upload_bytes(
        &self,
        key: &str,
        content_type: &str,
        body: Bytes,
    ) -> Result<StoredObject, S3StorageError> {
        self.put_bytes(key, content_type, body).await?;
        self.stored_object(key).await
    }
    pub async fn upload_reader(
        &self,
        key: &str,
        content_type: &str,
        length: u64,
        source: impl Read + Send + 'static,
    ) -> Result<StoredObject, S3StorageError> {
        self.put_reader(key, content_type, length, source).await?;
        self.stored_object(key).await
    }
}
