//! A redirect chain shares one optional retry and the caller's absolute deadline.
//! Nothing below this boundary reads response body bytes.
use super::*;
use std::time::SystemTime;
use tokio::time::sleep_until;

const BACKOFF: Duration = Duration::from_millis(150);

pub(super) struct HeaderRetry {
    deadline: Instant,
    available: bool,
}

impl HeaderRetry {
    pub(super) fn new(deadline: Instant) -> Self {
        Self {
            deadline,
            available: true,
        }
    }

    pub(super) async fn get(
        &mut self,
        policy: &MediaUrlPolicy,
        url: &Url,
        idle: Duration,
        trace: &mut DownloadTrace,
        resolve: impl AsyncFn(&str, u16) -> io::Result<Vec<SocketAddr>>,
    ) -> Result<reqwest::Response, ServerError> {
        trace.attempt = 1;
        loop {
            trace.started = Instant::now();
            if trace.started >= self.deadline {
                return Err(trace.timeout("total_deadline"));
            }
            let result = timeout(idle, connect(policy, url, trace, &resolve)).await;
            let failure = match result {
                Ok(Ok(response)) => {
                    trace.phase = "response_headers";
                    let status = response.status();
                    if trace.enabled {
                        tracing::info!(target: "ferrum_video_jobs", event = "reference_http_headers",
                            hop = trace.hop, attempt = trace.attempt, http_status = status.as_u16(),
                            elapsed_ms = trace.started.elapsed().as_millis() as u64,
                            "remote media response headers received");
                    }
                    if !matches!(status.as_u16(), 408 | 429 | 502 | 503 | 504) {
                        return Ok(response);
                    }
                    let delay = response
                        .headers()
                        .get(header::RETRY_AFTER)
                        .and_then(|value| value.to_str().ok())
                        .and_then(|value| retry_after(value, SystemTime::now()));
                    HeaderFailure {
                        reason: "http_status",
                        details: FailureDetails {
                            http_status: Some(status.as_u16()),
                            ..Default::default()
                        },
                        error: invalid("remote media server returned an unsuccessful status"),
                        retry_delay: Some(delay.unwrap_or(BACKOFF).max(BACKOFF)),
                    }
                }
                Ok(Err(failure)) => failure,
                Err(_) => HeaderFailure {
                    reason: "idle_timeout",
                    details: FailureDetails {
                        is_timeout: Some(true),
                        ..Default::default()
                    },
                    error: timed_out(),
                    retry_delay: Some(BACKOFF),
                },
            };
            let retry_at = failure
                .retry_delay
                .and_then(|delay| Instant::now().checked_add(delay))
                .filter(|at| self.available && *at < self.deadline);
            trace.attempt_result(
                failure.reason,
                &failure.details,
                retry_at.is_some(),
                failure.retry_delay,
            );
            let Some(retry_at) = retry_at else {
                return Err(failure.error);
            };
            self.available = false;
            trace.phase = "retry_backoff";
            sleep_until(retry_at).await;
            trace.attempt += 1;
        }
    }
}

fn retry_after(value: &str, now: SystemTime) -> Option<Duration> {
    let value = value.trim();
    if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) {
        // An overflowing number is a long delay, never permission to retry early.
        return Some(Duration::from_secs(value.parse().unwrap_or(u64::MAX)));
    }
    httpdate::parse_http_date(value)
        .ok()
        .map(|time| time.duration_since(now).unwrap_or_default())
}

struct HeaderFailure {
    reason: &'static str,
    details: FailureDetails,
    error: ServerError,
    retry_delay: Option<Duration>,
}

impl HeaderFailure {
    fn permanent(reason: &'static str, error: ServerError) -> Self {
        Self {
            reason,
            details: Default::default(),
            error,
            retry_delay: None,
        }
    }
}

pub(super) async fn lookup(host: &str, port: u16) -> io::Result<Vec<SocketAddr>> {
    Ok(tokio::net::lookup_host((host, port)).await?.collect())
}

async fn connect(
    policy: &MediaUrlPolicy,
    url: &Url,
    trace: &mut DownloadTrace,
    resolve: &impl AsyncFn(&str, u16) -> io::Result<Vec<SocketAddr>>,
) -> Result<reqwest::Response, HeaderFailure> {
    trace.phase = "url_policy";
    if !valid_url(url) {
        return Err(HeaderFailure::permanent(
            "invalid_url",
            invalid("invalid remote HTTP(S) media URL"),
        ));
    }
    let host = url
        .host_str()
        .expect("validated host")
        .trim_start_matches('[')
        .trim_end_matches(']');
    let port = url
        .port_or_known_default()
        .expect("validated HTTP(S) scheme");
    let addresses = if let Ok(ip) = host.parse::<IpAddr>() {
        vec![SocketAddr::new(ip, port)]
    } else {
        trace.phase = "dns";
        resolve(host, port).await.map_err(|error| HeaderFailure {
            reason: "resolution_failed",
            details: FailureDetails {
                io_kind: Some(error.kind()),
                os_error: error.raw_os_error(),
                ..Default::default()
            },
            error: invalid("could not resolve media host"),
            retry_delay: Some(BACKOFF),
        })?
    };
    if addresses.is_empty() {
        return Err(HeaderFailure::permanent(
            "no_addresses",
            invalid("remote media destination is not permitted"),
        ));
    }
    trace.phase = "address_policy";
    if !policy.trusts(url) && addresses.iter().any(|a| !public_unicast(a.ip())) {
        return Err(HeaderFailure::permanent(
            "destination_denied",
            invalid("remote media destination is not permitted"),
        ));
    }
    trace.phase = "http_client";
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .no_gzip()
        .no_brotli()
        .no_deflate()
        .no_zstd()
        .dns_resolver(std::sync::Arc::new(VerifiedAddresses(addresses)))
        .build()
        .map_err(|_| {
            HeaderFailure::permanent(
                "client_initialization",
                ServerError::InternalError("could not initialize media HTTP client".into()),
            )
        })?;
    trace.phase = "send_and_wait_for_headers";
    client
        .get(url.clone())
        .header(header::ACCEPT_ENCODING, "identity")
        .send()
        .await
        .map_err(|error| {
            let details = FailureDetails::transport(&error);
            let transient = !details.parse
                && (details.incomplete
                    || error.is_timeout()
                    || matches!(
                        details.io_kind,
                        Some(
                            io::ErrorKind::BrokenPipe
                                | io::ErrorKind::ConnectionReset
                                | io::ErrorKind::ConnectionAborted
                                | io::ErrorKind::UnexpectedEof
                                | io::ErrorKind::TimedOut
                        )
                    ));
            HeaderFailure {
                reason: "transport",
                details,
                error: invalid("could not retrieve remote media"),
                retry_delay: transient.then_some(BACKOFF),
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retry_after_accepts_delta_and_http_dates_and_saturates_overflow() {
        let time = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        let delay = Duration::from_secs(45);
        assert_eq!(retry_after("45", time), Some(delay));
        assert_eq!(
            retry_after(&httpdate::fmt_http_date(time + delay), time),
            Some(delay)
        );
        assert_eq!(
            retry_after(&httpdate::fmt_http_date(time - delay), time),
            Some(Duration::ZERO)
        );
        assert_eq!(
            retry_after("18446744073709551616", time),
            Some(Duration::from_secs(u64::MAX))
        );
        assert_eq!(retry_after("invalid", time), None);
    }
}
