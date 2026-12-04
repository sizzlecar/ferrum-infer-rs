//! Bounded remote media ingress. Each hop connects directly to the IPs verified
//! for its URL while retaining the original HTTP Host and TLS server name.
use super::ServerError;
use ferrum_runtime::{HostMemoryAccount, HostMemoryClass, ManagedHostBuffer, ManagedHostBytes};
use reqwest::{header, StatusCode, Url};
use std::{
    error::Error as _,
    io,
    net::{IpAddr, SocketAddr},
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};
use tokio::time::{timeout, timeout_at, Instant};

mod headers;
use headers::HeaderRetry;

pub(super) const MAX_URL_BYTES: usize = 8192;
const MAX_REDIRECTS: usize = 4;

/// Wire payload bytes across all references in one video submission. The host
/// memory account separately admits backing allocations and temporary copies.
pub(super) struct PayloadBudget(AtomicUsize);

impl PayloadBudget {
    pub(super) fn new(bytes: usize) -> Self {
        Self(AtomicUsize::new(bytes))
    }

    pub(super) fn claim(&self, bytes: usize) -> bool {
        self.0
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                left.checked_sub(bytes)
            })
            .is_ok()
    }
}

struct PayloadReservation<'a> {
    budget: &'a PayloadBudget,
    bytes: usize,
}

impl PayloadReservation<'_> {
    fn grow_to(&mut self, bytes: usize, trace: &DownloadTrace) -> Result<(), ServerError> {
        if bytes > self.bytes {
            if !self.budget.claim(bytes - self.bytes) {
                return Err(trace.rejected(
                    "request_payload_size",
                    "remote media size exceeds configured request limit",
                ));
            }
            self.bytes = bytes;
        }
        Ok(())
    }
}

impl Drop for PayloadReservation<'_> {
    fn drop(&mut self) {
        self.budget.0.fetch_add(self.bytes, Ordering::Relaxed);
    }
}

// All failure fields are closed classifications. reqwest and resolver errors can
// contain an entire signed URL or a user-supplied host; never format either.
#[derive(Debug, Default)]
struct FailureDetails {
    io_kind: Option<io::ErrorKind>,
    is_connect: Option<bool>,
    is_timeout: Option<bool>,
    http_status: Option<u16>,
    os_error: Option<i32>,
    incomplete: bool,
    parse: bool,
}
impl FailureDetails {
    fn transport(error: &reqwest::Error) -> Self {
        let mut source = error.source();
        let mut details = Self {
            is_connect: Some(error.is_connect()),
            is_timeout: Some(error.is_timeout()),
            ..Self::default()
        };
        while let Some(cause) = source {
            if let Some(io) = cause.downcast_ref::<io::Error>() {
                details.io_kind = Some(io.kind());
                if let Some(code) = io.raw_os_error() {
                    details.os_error = Some(code);
                }
            }
            if let Some(http) = cause.downcast_ref::<hyper::Error>() {
                details.incomplete |= http.is_incomplete_message();
                details.parse |= http.is_parse();
            }
            source = cause.source();
        }
        details
    }
}

struct DownloadTrace {
    enabled: bool,
    hop: usize,
    phase: &'static str,
    attempt: u8,
    started: Instant,
}
impl DownloadTrace {
    fn current() -> Self {
        Self {
            enabled: tracing::Span::current()
                .metadata()
                .is_some_and(|m| m.target() == "ferrum_video_jobs"),
            hop: 0,
            attempt: 1,
            started: Instant::now(),
            phase: "url_policy",
        }
    }
    fn failure(&self, reason: &'static str, details: FailureDetails) {
        self.attempt_result(reason, &details, false, None);
    }
    fn attempt_result(
        &self,
        reason: &'static str,
        details: &FailureDetails,
        will_retry: bool,
        delay: Option<Duration>,
    ) {
        if self.enabled {
            let event = if will_retry {
                "reference_http_retry"
            } else {
                "reference_http_failed"
            };
            tracing::info!(target: "ferrum_video_jobs", event,
                hop = self.hop, attempt = self.attempt, phase = self.phase, reason, will_retry,
                delay_ms = delay.map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
                elapsed_ms = self.started.elapsed().as_millis() as u64, http_status = details.http_status,
                os_error = details.os_error, http_incomplete = details.incomplete, http_parse = details.parse,
                is_connect = details.is_connect, is_timeout = details.is_timeout,
                io_kind = details.io_kind.map(tracing::field::debug), "remote media GET attempt ended");
        }
    }
    fn timeout(&self, reason: &'static str) -> ServerError {
        self.failure(reason, FailureDetails::default());
        timed_out()
    }
    fn rejected(&self, reason: &'static str, message: &'static str) -> ServerError {
        self.failure(reason, FailureDetails::default());
        invalid(message)
    }
}

#[derive(Clone, Debug, Default)]
pub struct MediaUrlPolicy {
    trusted: Vec<Url>,
}

impl MediaUrlPolicy {
    pub(crate) fn for_storage(storage: &crate::storage::S3ObjectStore) -> anyhow::Result<Self> {
        let policy = Self::default().with_trusted_endpoint(storage.endpoint())?;
        match storage.public_base() {
            Some(base) => policy.with_trusted_endpoint(base),
            None => Ok(policy),
        }
    }

    /// Permits private addresses only for the configured endpoint's origin and
    /// optional path prefix. Presigned request queries are never logged.
    pub fn with_trusted_endpoint(mut self, endpoint: &Url) -> anyhow::Result<Self> {
        anyhow::ensure!(
            valid_url(endpoint) && endpoint.query().is_none() && unambiguous_path(endpoint.path()),
            "invalid trusted media endpoint"
        );
        if !self.trusted.contains(endpoint) {
            self.trusted.push(endpoint.clone());
        }
        Ok(self)
    }
    fn trusts(&self, url: &Url) -> bool {
        self.trusted.iter().any(|e| {
            if e.origin() != url.origin() {
                return false;
            }
            let prefix = e.path().trim_end_matches('/');
            prefix.is_empty()
                || (unambiguous_path(url.path())
                    && (url.path() == prefix
                        || url
                            .path()
                            .strip_prefix(prefix)
                            .is_some_and(|tail| tail.starts_with('/'))))
        })
    }

    pub(super) async fn download(
        &self,
        url: Url,
        host: &HostMemoryAccount,
        maximum: usize,
        deadline: Instant,
        idle: Duration,
    ) -> Result<ManagedHostBytes, ServerError> {
        self.download_with_budget(
            url,
            host,
            maximum,
            &PayloadBudget::new(maximum),
            deadline,
            idle,
        )
        .await
    }

    pub(super) async fn download_with_budget(
        &self,
        url: Url,
        host: &HostMemoryAccount,
        maximum: usize,
        budget: &PayloadBudget,
        deadline: Instant,
        idle: Duration,
    ) -> Result<ManagedHostBytes, ServerError> {
        let mut trace = DownloadTrace::current();
        timeout_at(
            deadline,
            self.download_hops(url, host, maximum, budget, idle, deadline, &mut trace),
        )
        .await
        .map_err(|_| trace.timeout("total_deadline"))?
    }

    async fn download_hops(
        &self,
        mut url: Url,
        host: &HostMemoryAccount,
        maximum: usize,
        budget: &PayloadBudget,
        idle: Duration,
        deadline: Instant,
        trace: &mut DownloadTrace,
    ) -> Result<ManagedHostBytes, ServerError> {
        let mut retry = HeaderRetry::new(deadline);
        for hop in 0..=MAX_REDIRECTS {
            trace.hop = hop;
            let response = retry.get(self, &url, idle, trace, headers::lookup).await?;
            match response.status() {
                StatusCode::MOVED_PERMANENTLY
                | StatusCode::FOUND
                | StatusCode::SEE_OTHER
                | StatusCode::TEMPORARY_REDIRECT
                | StatusCode::PERMANENT_REDIRECT => {
                    if hop == MAX_REDIRECTS {
                        return Err(trace.rejected("redirect_limit", "too many media redirects"));
                    }
                    let location = response
                        .headers()
                        .get(header::LOCATION)
                        .and_then(|h| h.to_str().ok())
                        .filter(|s| s.len() <= MAX_URL_BYTES)
                        .ok_or_else(|| {
                            trace.rejected("invalid_redirect", "invalid media redirect")
                        })?;
                    let next = url.join(location).map_err(|_| {
                        trace.rejected("invalid_redirect", "invalid media redirect")
                    })?;
                    if url.scheme() == "https" && next.scheme() == "http" {
                        return Err(trace.rejected("insecure_redirect", "insecure media redirect"));
                    }
                    url = next;
                }
                StatusCode::OK => {
                    trace.phase = "body";
                    let media = read_payload(response, host, maximum, budget, idle, trace).await?;
                    if trace.enabled {
                        tracing::info!(target: "ferrum_video_jobs", event = "reference_http_completed",
                            hop, attempt = trace.attempt, bytes = media.bytes().len(),
                            elapsed_ms = trace.started.elapsed().as_millis() as u64, "remote media received");
                    }
                    return Ok(media);
                }
                status => {
                    trace.failure(
                        "http_status",
                        FailureDetails {
                            http_status: Some(status.as_u16()),
                            ..Default::default()
                        },
                    );
                    return Err(invalid(
                        "remote media server returned an unsuccessful status",
                    ));
                }
            }
        }
        unreachable!("redirect budget exhausts in the redirect arm")
    }
}

async fn read_payload(
    mut response: reqwest::Response,
    host: &HostMemoryAccount,
    maximum: usize,
    budget: &PayloadBudget,
    idle: Duration,
    trace: &DownloadTrace,
) -> Result<ManagedHostBytes, ServerError> {
    let declared = response.content_length();
    if declared.is_some_and(|n| n == 0 || n > maximum as u64) {
        return Err(trace.rejected(
            "declared_size",
            "remote media size exceeds configured bounds",
        ));
    }
    if response
        .headers()
        .get(header::CONTENT_ENCODING)
        .is_some_and(|v| !v.as_bytes().eq_ignore_ascii_case(b"identity"))
    {
        return Err(trace.rejected(
            "content_encoding",
            "unsupported remote media content encoding",
        ));
    }
    let mut reservation = PayloadReservation { budget, bytes: 0 };
    if let Some(size) = declared {
        reservation.grow_to(size as usize, trace)?;
    }
    let mut buffer: Option<ManagedHostBuffer> = None;
    let mut used = 0usize;
    let mut next_byte = Instant::now() + idle;
    loop {
        let next = timeout_at(next_byte, response.chunk())
            .await
            .map_err(|_| trace.timeout("idle_timeout"))?
            .map_err(|error| {
                trace.failure("transport", FailureDetails::transport(&error));
                invalid("failed to receive remote media")
            })?;
        let Some(bytes) = next else { break };
        if bytes.is_empty() {
            continue;
        }
        let end = used
            .checked_add(bytes.len())
            .filter(|&n| n <= maximum)
            .ok_or_else(|| {
                trace.rejected("payload_size", "remote media exceeds configured limit")
            })?;
        reservation.grow_to(end, trace)?;
        if buffer.as_ref().is_none_or(|b| b.len() < end) {
            let size = declared
                .map_or_else(
                    || buffer.as_ref().map_or(4096, |b| b.len().saturating_mul(2)),
                    |n| n as usize,
                )
                .max(end)
                .min(maximum);
            let mut next = host
                .allocate_zeroed(HostMemoryClass::InputPreprocess, size)
                .map_err(|e| ServerError::CapacityExceeded(e.to_string()))?;
            if let Some(old) = &buffer {
                next.as_mut()[..used].copy_from_slice(&old.as_ref()[..used]);
            }
            buffer = Some(next);
        }
        buffer.as_mut().expect("backing covers end").as_mut()[used..end].copy_from_slice(&bytes);
        used = end;
        next_byte = Instant::now() + idle;
    }
    let backing = buffer.ok_or_else(|| trace.rejected("empty_body", "empty remote media"))?;
    let bytes = if backing.len() == used {
        backing.freeze()
    } else {
        let mut exact = host
            .allocate_zeroed(HostMemoryClass::InputPreprocess, used)
            .map_err(|e| ServerError::CapacityExceeded(e.to_string()))?;
        exact.as_mut().copy_from_slice(&backing.as_ref()[..used]);
        exact.freeze()
    };
    // Keep the returned bytes charged for the lifetime of this submission.
    // Cancellation, transport failures and rejected payloads release the reservation.
    reservation.bytes -= used;
    Ok(bytes)
}

// A fresh client handles exactly one hop. Even if a connector normalizes the
// hostname differently, its resolver has no second path to system DNS.
struct VerifiedAddresses(Vec<SocketAddr>);
impl reqwest::dns::Resolve for VerifiedAddresses {
    fn resolve(&self, _: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let addresses = self.0.clone();
        Box::pin(async move { Ok(Box::new(addresses.into_iter()) as reqwest::dns::Addrs) })
    }
}

fn unambiguous_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    !["%2e", "%2f", "%5c", "%25"]
        .iter()
        .any(|s| lower.contains(s))
}
fn valid_url(u: &Url) -> bool {
    u.as_str().len() <= MAX_URL_BYTES
        && matches!(u.scheme(), "https" | "http")
        && u.host_str().is_some()
        && u.port_or_known_default().is_some_and(|p| p != 0)
        && u.username().is_empty()
        && u.password().is_none()
        && u.fragment().is_none()
}
pub(super) fn parse_http(value: &str) -> Result<Url, ServerError> {
    if value.len() > MAX_URL_BYTES {
        return Err(
            DownloadTrace::current().rejected("url_length", "remote media URL exceeds limit")
        );
    }
    Url::parse(value).ok().filter(valid_url).ok_or_else(|| {
        DownloadTrace::current().rejected("invalid_url", "invalid remote HTTP(S) media URL")
    })
}
// Ordinary globally routed unicast only. Exclude IANA special-use, tunnel,
// documentation, multicast and reserved ranges before opening a connection.
fn public_unicast(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let [a, b, c, _] = v.octets();
            !matches!(
                (a, b, c),
                (0 | 10 | 127 | 224..=255, _, _)
                    | (100, 64..=127, _)
                    | (169, 254, _)
                    | (172, 16..=31, _)
                    | (192, 168, _)
                    | (192, 0, 0 | 2)
                    | (192, 88, 99)
                    | (198, 18 | 19, _)
                    | (198, 51, 100)
                    | (203, 0, 113)
            )
        }
        IpAddr::V6(v) => {
            let [a, b, ..] = v.segments();
            a & 0xe000 == 0x2000
                && !(a == 0x2001 && (b < 0x0200 || b == 0x0db8))
                && a != 0x2002
                && !(a == 0x3fff && b < 0x1000)
        }
    }
}
fn invalid(s: &str) -> ServerError {
    ServerError::invalid_request(s, None)
}
fn timed_out() -> ServerError {
    ServerError::RequestTimeout("remote media download exceeded its time limit".into())
}

#[cfg(test)]
pub(super) mod tests;
