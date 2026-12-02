//! Statistics persistence - aggregates and writes performance metrics to stats.jsonl
//!
//! The buffer between flushes is bounded. A busy proxy with a 60s flush
//! interval can easily produce hundreds of thousands of requests in one window;
//! keeping every one of them in a `Vec` per model would grow without limit and
//! eventually kill the process. Instead each buffer key holds at most
//! `max_entries_per_key` full records, after which it switches to a compact
//! accumulator: counts stay exact, and duration quantiles are estimated from a
//! fixed-size uniform random sample (reservoir sampling, algorithm R) rather
//! than from every value.
//!
//! Losing per-request detail is the right trade here — nobody can act on the
//! 900,000th individual latency, but a p99 that stays correct to within a
//! fraction of a percent is exactly what the aggregate is for.

use chrono::{DateTime, Utc};
use serde::Serialize;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::fs::OpenOptions;
use tokio::io::{AsyncWriteExt, BufWriter};
use tokio::sync::Mutex;
use tokio::time::{Duration, Instant};

use crate::config::StatisticsConfig;
use crate::types::ProxyError;

/// Separator used in the aggregation buffer key.
/// Uses the ASCII unit separator so it never collides with characters
/// found in model names or upstream URLs (which contain ':' and '/').
const KEY_SEPARATOR: char = '\u{1f}';

/// Upper bound on the reservoir, regardless of `max_entries_per_key`. Beyond a
/// few thousand samples the quantile estimate stops improving measurably, so a
/// larger reservoir would only cost memory.
const MAX_RESERVOIR: usize = 10_000;

/// In-memory request metrics for aggregation buffering
#[derive(Debug, Clone)]
pub struct RequestMetrics {
    pub model: String,
    pub provider: String,
    /// Upstream label (base_url / url) - distinguishes weighted upstreams
    /// serving the same model
    pub upstream: String,
    /// The request ID this request was served under, matching the
    /// `x-request-id` response header and the `request_id` field in every
    /// log line the request produced. Flushed as `last_request_id` on the
    /// aggregate row; individual requests within one flush window are not
    /// distinguishable in the aggregate, so the most recent one is what is
    /// recorded.
    pub request_id: Option<String>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub duration_ms: u64,
    pub ttft_ms: Option<u64>,
    pub tpot_ms: Option<f64>,
    pub status: String,
    /// Upstream HTTP status when the request saw one: 200 on a served
    /// request, the failure code on an upstream attempt that was rejected
    /// before streaming, `None` for transport-level failures and paths that
    /// never saw a status. This is what feeds the upstream 4xx/5xx breakdown.
    pub http_status: Option<u16>,
    /// 1-based index of the upstream attempt this metric describes. The
    /// serving paths do not know their own attempt number (failover is
    /// transparent to them), so a served request records `1`; the failover
    /// layer records every failed attempt it makes, with its real index. A
    /// key's retry count is the sum of `attempt - 1` over its metrics.
    pub attempt: u32,
}

/// Aggregated statistics written to stats.jsonl
#[derive(Debug, Clone, Serialize)]
pub struct AggregatedStats {
    pub period_start: DateTime<Utc>,
    pub period_end: DateTime<Utc>,
    pub model: String,
    pub provider: String,
    pub upstream: String,
    pub request_count: u64,
    pub success_count: u64,
    pub error_count: u64,
    pub avg_duration_ms: f64,
    pub p50_duration_ms: f64,
    pub p95_duration_ms: f64,
    pub p99_duration_ms: u64,
    pub avg_ttft_ms: Option<f64>,
    pub avg_tpot_ms: Option<f64>,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    /// True when this row's quantiles came from a sample rather than from every
    /// request, because the buffer for this key exceeded its limit. Counts and
    /// token totals are still exact.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub quantiles_sampled: bool,
    /// Request ID of the most recent request in this row, so a stats line can
    /// be joined with the log lines and upstream records of that request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_request_id: Option<String>,
    /// Requests in this row whose recorded upstream status was 4xx.
    pub client_error_count: u64,
    /// Requests in this row whose recorded upstream status was 5xx.
    pub server_error_count: u64,
    /// Failed upstream attempts that preceded the final one, summed over this
    /// row's requests — the retry/failover count for this key.
    pub retry_count: u64,
}

/// Occupancy of the aggregation buffer, for tests and future metrics export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct BufferStats {
    /// Distinct `model + provider + upstream` keys held.
    pub keys: usize,
    /// Total buffered records still held in full (not counting sampled keys).
    pub entries: usize,
    /// Keys that have exceeded the limit and now only accumulate.
    pub degraded_keys: usize,
}

/// Exact running totals. Kept alongside the detail vector so that dropping the
/// details loses nothing but the sample used for quantiles.
#[derive(Debug, Clone)]
struct Accumulator {
    request_count: u64,
    success_count: u64,
    error_count: u64,
    total_duration: u64,
    ttft_sum: u64,
    ttft_count: u64,
    tpot_sum: f64,
    tpot_count: u64,
    total_prompt: u64,
    total_completion: u64,
    /// Request ID of the most recent request seen for this key.
    last_request_id: Option<String>,
    /// Requests whose recorded upstream status fell in 4xx / 5xx.
    client_errors: u64,
    server_errors: u64,
    /// Sum of `attempt - 1` over the requests seen: how many times a failover
    /// retried this key's upstream before the request settled elsewhere.
    retry_count: u64,
    durations: Reservoir,
}

impl Accumulator {
    fn new(reservoir_capacity: usize) -> Self {
        Self {
            request_count: 0,
            success_count: 0,
            error_count: 0,
            total_duration: 0,
            ttft_sum: 0,
            ttft_count: 0,
            tpot_sum: 0.0,
            tpot_count: 0,
            total_prompt: 0,
            total_completion: 0,
            last_request_id: None,
            client_errors: 0,
            server_errors: 0,
            retry_count: 0,
            durations: Reservoir::new(reservoir_capacity),
        }
    }

    fn add(&mut self, metric: &RequestMetrics) {
        self.request_count += 1;
        self.last_request_id = metric.request_id.clone();
        self.retry_count += u64::from(metric.attempt.saturating_sub(1));
        match metric.http_status {
            Some(code) if (400..500).contains(&code) => self.client_errors += 1,
            Some(code) if (500..600).contains(&code) => self.server_errors += 1,
            _ => {}
        }
        match metric.status.as_str() {
            "success" => self.success_count += 1,
            "error" => self.error_count += 1,
            _ => {}
        }
        self.total_duration += metric.duration_ms;
        if let Some(ttft) = metric.ttft_ms {
            self.ttft_sum += ttft;
            self.ttft_count += 1;
        }
        if let Some(tpot) = metric.tpot_ms {
            self.tpot_sum += tpot;
            self.tpot_count += 1;
        }
        self.total_prompt += metric.prompt_tokens;
        self.total_completion += metric.completion_tokens;
        self.durations.offer(metric.duration_ms);
    }

    /// Fold another accumulator's exact totals into this one. Used by tests
    /// to combine two runs of requests; production code keeps the totals and
    /// the buffer separate, each fed by `add`.
    #[cfg(test)]
    fn merge(&mut self, other: &Accumulator) {
        self.request_count += other.request_count;
        self.success_count += other.success_count;
        self.error_count += other.error_count;
        self.total_duration += other.total_duration;
        self.ttft_sum += other.ttft_sum;
        self.ttft_count += other.ttft_count;
        self.tpot_sum += other.tpot_sum;
        self.tpot_count += other.tpot_count;
        self.total_prompt += other.total_prompt;
        self.total_completion += other.total_completion;
        self.client_errors += other.client_errors;
        self.server_errors += other.server_errors;
        self.retry_count += other.retry_count;
        if other.last_request_id.is_some() {
            self.last_request_id = other.last_request_id.clone();
        }
        if other.durations.samples.len() > self.durations.samples.len() {
            self.durations = other.durations.clone();
        }
    }

    /// Turn the totals into a row. `exact_durations` supplies precisely sorted
    /// values when the caller kept every record; `None` means the reservoir's
    /// sample is all that is available.
    fn finish(
        self,
        period_start: DateTime<Utc>,
        period_end: DateTime<Utc>,
        model: String,
        provider: String,
        upstream: String,
        exact_durations: Option<Vec<u64>>,
    ) -> AggregatedStats {
        let count = self.request_count.max(1);

        let (p50, p95, p99, sampled) = match exact_durations {
            Some(mut durations) if !durations.is_empty() => {
                durations.sort_unstable();
                let (p50, p95, p99) = percentiles(&durations);
                (p50, p95, p99, false)
            }
            _ => {
                let (p50, p95, p99) = self.durations.percentiles();
                (p50, p95, p99, true)
            }
        };

        AggregatedStats {
            period_start,
            period_end,
            model,
            provider,
            upstream,
            request_count: self.request_count,
            success_count: self.success_count,
            error_count: self.error_count,
            avg_duration_ms: self.total_duration as f64 / count as f64,
            p50_duration_ms: p50,
            p95_duration_ms: p95,
            p99_duration_ms: p99,
            avg_ttft_ms: (self.ttft_count > 0)
                .then(|| self.ttft_sum as f64 / self.ttft_count as f64),
            avg_tpot_ms: (self.tpot_count > 0).then(|| self.tpot_sum / self.tpot_count as f64),
            total_prompt_tokens: self.total_prompt,
            total_completion_tokens: self.total_completion,
            client_error_count: self.client_errors,
            server_error_count: self.server_errors,
            retry_count: self.retry_count,
            quantiles_sampled: sampled,
            last_request_id: self.last_request_id,
        }
    }
}

/// Nearest-rank percentiles over a sorted slice, matching the previous
/// `(len * q) as usize` indexing so existing consumers see the same numbers.
fn percentiles(sorted: &[u64]) -> (f64, f64, u64) {
    let len = sorted.len();
    let last = len.saturating_sub(1);
    let at = |q: f64| -> u64 {
        let idx = ((len as f64 * q) as usize).min(last);
        sorted.get(idx).copied().unwrap_or(0)
    };
    (at(0.50) as f64, at(0.95) as f64, at(0.99))
}

/// Fixed-size uniform random sample of values, using reservoir sampling
/// (algorithm R). Every offered value has the same probability of being
/// retained, so percentiles computed from the sample are unbiased estimates of
/// the true ones, at constant memory.
#[derive(Debug, Clone)]
struct Reservoir {
    capacity: usize,
    samples: Vec<u64>,
    seen: u64,
}

impl Reservoir {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            samples: Vec::new(),
            seen: 0,
        }
    }

    fn offer(&mut self, value: u64) {
        self.seen += 1;
        if self.samples.len() < self.capacity {
            self.samples.push(value);
            return;
        }
        if self.capacity == 0 {
            return;
        }
        // Replace a random existing sample with probability capacity / seen.
        let idx = rand::Rng::gen_range(&mut rand::thread_rng(), 0..self.seen);
        if (idx as usize) < self.capacity {
            self.samples[idx as usize] = value;
        }
    }

    fn percentiles(&self) -> (f64, f64, u64) {
        if self.samples.is_empty() {
            return (0.0, 0.0, 0);
        }
        let mut sorted = self.samples.clone();
        sorted.sort_unstable();
        percentiles(&sorted)
    }
}

/// One buffered key. Starts holding every record so quantiles are exact, and
/// degrades to accumulator-only once the record count passes the limit.
#[derive(Debug)]
enum BufferEntry {
    Details {
        metrics: Vec<RequestMetrics>,
        acc: Accumulator,
    },
    Sampled(Accumulator),
}

impl BufferEntry {
    fn new(reservoir_capacity: usize) -> Self {
        BufferEntry::Details {
            metrics: Vec::new(),
            acc: Accumulator::new(reservoir_capacity),
        }
    }

    /// Add a metric, degrading to sampled mode if this key is at its limit.
    /// Returns true when the entry degraded on this call (so the caller can log
    /// it once rather than on every subsequent request).
    fn push(&mut self, metric: RequestMetrics, max_entries: usize) -> bool {
        self.acc_mut().add(&metric);
        match self {
            BufferEntry::Details { metrics, acc } => {
                if metrics.len() < max_entries {
                    metrics.push(metric);
                    false
                } else {
                    // Fold the accumulator into the sampled variant and let the
                    // detail vector drop: the counts survive, quantiles switch
                    // to the reservoir that has been accumulating all along.
                    let acc = std::mem::replace(acc, Accumulator::new(0));
                    *self = BufferEntry::Sampled(acc);
                    true
                }
            }
            BufferEntry::Sampled(_) => false,
        }
    }

    fn acc_mut(&mut self) -> &mut Accumulator {
        match self {
            BufferEntry::Details { acc, .. } => acc,
            BufferEntry::Sampled(acc) => acc,
        }
    }

    fn record_count(&self) -> usize {
        match self {
            BufferEntry::Details { metrics, .. } => metrics.len(),
            BufferEntry::Sampled(_) => 0,
        }
    }

    fn is_degraded(&self) -> bool {
        matches!(self, BufferEntry::Sampled(_))
    }

    fn finish(
        self,
        period_start: DateTime<Utc>,
        period_end: DateTime<Utc>,
        model: String,
        provider: String,
        upstream: String,
    ) -> AggregatedStats {
        match self {
            BufferEntry::Details { metrics, acc } => {
                let durations = metrics.iter().map(|m| m.duration_ms).collect();
                acc.finish(
                    period_start,
                    period_end,
                    model,
                    provider,
                    upstream,
                    Some(durations),
                )
            }
            BufferEntry::Sampled(acc) => {
                acc.finish(period_start, period_end, model, provider, upstream, None)
            }
        }
    }
}

/// Statistics writer with in-memory buffering and periodic aggregation
#[derive(Clone)]
pub struct StatsWriter {
    buffer: Arc<Mutex<HashMap<String, BufferEntry>>>,
    /// Running totals since process start, on top of the per-flush buffer. The
    /// buffer is drained on every flush, so a dashboard reading it between
    /// flushes would show an idle proxy as empty; the totals give `/stats`
    /// and `/v1/admin/stats` their since-restart view without changing the
    /// stats.jsonl content.
    totals: Arc<Mutex<HashMap<String, Accumulator>>>,
    flush_interval: Duration,
    last_flush: Arc<Mutex<Instant>>,
    stats_file: Option<String>,
    enabled: bool,
    /// Maximum full records per key before quantiles switch to sampling.
    max_entries_per_key: usize,
    /// Size of the uniform sample used for quantiles once degraded. Bounded
    /// independently of `max_entries_per_key` so raising the detail limit does
    /// not also grow the sample.
    reservoir_capacity: usize,
}

impl StatsWriter {
    pub async fn new(config: &StatisticsConfig) -> Result<Self, ProxyError> {
        let max_entries_per_key = config.effective_max_buffer_entries() as usize;
        let reservoir_capacity = max_entries_per_key.min(MAX_RESERVOIR);

        if !config.enabled {
            return Ok(Self {
                buffer: Arc::new(Mutex::new(HashMap::new())),
                totals: Arc::new(Mutex::new(HashMap::new())),
                flush_interval: Duration::from_secs(60),
                last_flush: Arc::new(Mutex::new(Instant::now())),
                stats_file: None,
                enabled: false,
                max_entries_per_key,
                reservoir_capacity,
            });
        }

        let stats_file = config.stats_file.as_ref().ok_or_else(|| {
            ProxyError::ConfigError("Statistics enabled but stats_file not provided".to_string())
        })?;

        let interval_secs = config.aggregation_interval_secs.unwrap_or(60);

        Ok(Self {
            buffer: Arc::new(Mutex::new(HashMap::new())),
            totals: Arc::new(Mutex::new(HashMap::new())),
            flush_interval: Duration::from_secs(interval_secs),
            last_flush: Arc::new(Mutex::new(Instant::now())),
            stats_file: Some(stats_file.clone()),
            enabled: true,
            max_entries_per_key,
            reservoir_capacity,
        })
    }

    /// Current buffer occupancy.
    pub async fn buffer_stats(&self) -> BufferStats {
        let buf = self.buffer.lock().await;
        let mut stats = BufferStats {
            keys: buf.len(),
            ..Default::default()
        };
        for entry in buf.values() {
            stats.entries += entry.record_count();
            if entry.is_degraded() {
                stats.degraded_keys += 1;
            }
        }
        stats
    }

    /// Aggregated view of everything recorded since process start. The
    /// source of `/v1/admin/stats` (and the dashboard); it does not change
    /// what stats.jsonl holds. The per-flush buffer is deliberately not read
    /// here: every write updates the totals too, so merging the buffer in
    /// would count those requests twice.
    pub async fn snapshot(&self) -> Vec<AggregatedStats> {
        if !self.enabled {
            return Vec::new();
        }

        let totals = self.totals.lock().await;
        let mut keys: Vec<String> = totals.keys().cloned().collect();
        keys.sort();

        let now = Utc::now();
        let mut out = Vec::with_capacity(keys.len());
        for key in keys {
            let parts: Vec<&str> = key.split(KEY_SEPARATOR).collect();
            let model = parts.first().copied().unwrap_or("").to_string();
            let provider = parts.get(1).copied().unwrap_or("").to_string();
            let upstream = parts.get(2).copied().unwrap_or("").to_string();
            let acc = &totals[&key];

            let (p50, p95, p99) = acc.durations.percentiles();
            out.push(AggregatedStats {
                period_start: now,
                period_end: now,
                model,
                provider,
                upstream,
                request_count: acc.request_count,
                success_count: acc.success_count,
                error_count: acc.error_count,
                avg_duration_ms: acc.total_duration as f64 / acc.request_count.max(1) as f64,
                p50_duration_ms: p50,
                p95_duration_ms: p95,
                p99_duration_ms: p99,
                avg_ttft_ms: (acc.ttft_count > 0)
                    .then(|| acc.ttft_sum as f64 / acc.ttft_count as f64),
                avg_tpot_ms: (acc.tpot_count > 0).then(|| acc.tpot_sum / acc.tpot_count as f64),
                total_prompt_tokens: acc.total_prompt,
                total_completion_tokens: acc.total_completion,
                client_error_count: acc.client_errors,
                server_error_count: acc.server_errors,
                retry_count: acc.retry_count,
                // The totals span many flushes; the reservoir view is the
                // honest description of where the percentile numbers came
                // from.
                quantiles_sampled: true,
                last_request_id: acc.last_request_id.clone(),
            });
        }
        out
    }

    pub fn start_aggregation_task(&self) {
        if !self.enabled {
            return;
        }

        let buffer = self.buffer.clone();
        let flush_interval = self.flush_interval;
        let last_flush = self.last_flush.clone();
        let stats_file = self.stats_file.clone();

        tokio::spawn(async move {
            let mut interval = tokio::time::interval(flush_interval);

            loop {
                interval.tick().await;

                let mut buf = buffer.lock().await;
                if buf.is_empty() {
                    continue;
                }

                let now = Utc::now();
                let period_end = now;
                let period_start = now - chrono::Duration::seconds(flush_interval.as_secs() as i64);

                let mut aggregated: Vec<AggregatedStats> = Vec::with_capacity(buf.len());

                for (key, entry) in buf.drain() {
                    let parts: Vec<&str> = key.split(KEY_SEPARATOR).collect();
                    let model = parts.first().copied().unwrap_or("").to_string();
                    let provider = parts.get(1).copied().unwrap_or("").to_string();
                    let upstream = parts.get(2).copied().unwrap_or("").to_string();

                    aggregated.push(entry.finish(
                        period_start,
                        period_end,
                        model,
                        provider,
                        upstream,
                    ));
                }
                drop(buf);

                if let Some(ref path) = stats_file {
                    let file = OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(path)
                        .await;
                    if let Ok(file) = file {
                        let mut buf_writer = BufWriter::new(file);
                        for agg in &aggregated {
                            if let Ok(json) = serde_json::to_string(agg) {
                                let _ = buf_writer.write_all((json + "\n").as_bytes()).await;
                            }
                        }
                        let _ = buf_writer.flush().await;
                    } else if let Err(e) = file {
                        tracing::warn!(path = %path, error = %e, "Failed to open stats file");
                    }
                }

                *last_flush.lock().await = Instant::now();
            }
        });
    }

    pub async fn write_metric(&self, metric: RequestMetrics) -> Result<(), ProxyError> {
        if !self.enabled {
            return Ok(());
        }

        let key = format!(
            "{}{}{}{}{}",
            metric.model, KEY_SEPARATOR, metric.provider, KEY_SEPARATOR, metric.upstream
        );
        let labels = (
            metric.model.clone(),
            metric.provider.clone(),
            metric.upstream.clone(),
        );

        // Since-start totals live outside the flush cycle: the buffer is
        // drained on every flush, so the dashboard must not depend on when
        // the last flush happened to run.
        {
            let mut totals = self.totals.lock().await;
            totals
                .entry(key.clone())
                .or_insert_with(|| Accumulator::new(self.reservoir_capacity))
                .add(&metric);
        }

        let mut buffer = self.buffer.lock().await;
        let entry = buffer
            .entry(key)
            .or_insert_with(|| BufferEntry::new(self.reservoir_capacity));
        let degraded_now = entry.push(metric, self.max_entries_per_key);
        drop(buffer);

        if degraded_now {
            // Warn once per key, not once per request: this fires at the moment
            // the limit is crossed, which is when the operator can still act.
            tracing::warn!(
                model = %labels.0,
                provider = %labels.1,
                upstream = %labels.2,
                limit = self.max_entries_per_key,
                "Statistics buffer for this key reached its limit; duration \
                 quantiles will be estimated from a uniform sample until the \
                 next flush. Counts and token totals remain exact."
            );
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_stream() -> StatisticsConfig {
        StatisticsConfig {
            enabled: true,
            stats_file: Some("/tmp/lumina-unused-stats-test.jsonl".to_string()),
            aggregation_interval_secs: Some(60),
            max_buffer_entries_per_key: Some(100),
        }
    }

    fn metric(duration: u64) -> RequestMetrics {
        RequestMetrics {
            model: "m".to_string(),
            provider: "p".to_string(),
            upstream: "u".to_string(),
            request_id: Some("req-test".to_string()),
            prompt_tokens: 1,
            completion_tokens: 2,
            duration_ms: duration,
            ttft_ms: Some(5),
            tpot_ms: Some(1.5),
            status: "success".to_string(),
            http_status: Some(200),
            attempt: 1,
        }
    }

    #[test]
    fn percentiles_match_previous_indexing() {
        let values: Vec<u64> = (1..=100).collect();
        let (p50, p95, p99) = percentiles(&values);
        // (100 * 0.50) as usize = 50 -> sorted[50] = 51
        assert_eq!(p50, 51.0);
        assert_eq!(p95, 96.0);
        assert_eq!(p99, 100);
    }

    #[test]
    fn percentile_of_empty_is_zero() {
        assert_eq!(percentiles(&[]), (0.0, 0.0, 0));
    }

    #[tokio::test]
    async fn buffer_never_exceeds_the_limit() {
        let writer = StatsWriter::new(&config_stream()).await.unwrap();

        // Write far more than the limit.
        for i in 0..1_000 {
            writer.write_metric(metric(i)).await.unwrap();
        }

        let stats = writer.buffer_stats().await;
        assert_eq!(stats.keys, 1);
        assert!(
            stats.entries <= 100,
            "buffer must stay bounded, held {} entries",
            stats.entries
        );
        assert_eq!(stats.degraded_keys, 1, "the key should be degraded");
    }

    #[tokio::test]
    async fn degradation_keeps_exact_counts() {
        let writer = StatsWriter::new(&config_stream()).await.unwrap();
        for i in 0..1_000 {
            writer.write_metric(metric(i)).await.unwrap();
        }

        // Drain through the same path the flush task uses.
        let mut buf = writer.buffer.lock().await;
        let entry = buf.drain().map(|(_, e)| e).next().unwrap();
        let agg = entry.finish(
            Utc::now(),
            Utc::now(),
            "m".to_string(),
            "p".to_string(),
            "u".to_string(),
        );

        assert_eq!(agg.request_count, 1_000, "count must be exact");
        assert_eq!(agg.success_count, 1_000);
        assert_eq!(agg.total_prompt_tokens, 1_000);
        assert_eq!(agg.total_completion_tokens, 2_000);
        assert_eq!(agg.avg_duration_ms, 499.5);
        assert!(agg.quantiles_sampled, "quantiles came from a sample");
        assert_eq!(agg.last_request_id.as_deref(), Some("req-test"));
    }

    #[test]
    fn reservoir_keeps_every_value_when_under_capacity() {
        let mut r = Reservoir::new(10);
        for i in 0..10 {
            r.offer(i);
        }
        assert_eq!(r.samples.len(), 10);
        let (p50, _, _) = r.percentiles();
        assert_eq!(p50, 5.0);
    }

    #[test]
    fn reservoir_is_bounded_and_samples_spread() {
        let mut r = Reservoir::new(100);
        for i in 0..100_000 {
            r.offer(i);
        }
        assert_eq!(r.samples.len(), 100);
        assert_eq!(r.seen, 100_000);

        // A uniform sample of 0..100000 should have a median somewhere in the
        // middle fifth; anything wildly off means the sampling is biased.
        let (p50, _, _) = r.percentiles();
        assert!(
            (30_000.0..70_000.0).contains(&p50),
            "reservoir median {p50} looks biased"
        );
    }

    #[test]
    fn reservoir_percentiles_near_true_ones() {
        // Feed a known distribution and check the estimate is close.
        let mut r = Reservoir::new(5_000);
        for i in 0..100_000u64 {
            r.offer(i);
        }
        let (p50, p95, _) = r.percentiles();
        assert!((p50 - 50_000.0).abs() < 3_000.0, "p50 {p50} too far off");
        assert!((p95 - 95_000.0).abs() < 3_000.0, "p95 {p95} too far off");
    }

    #[tokio::test]
    async fn separate_keys_are_limited_independently() {
        let writer = StatsWriter::new(&config_stream()).await.unwrap();
        for i in 0..150 {
            writer.write_metric(metric(i)).await.unwrap();
            let mut other = metric(i);
            other.model = "other".to_string();
            writer.write_metric(other).await.unwrap();
        }

        let stats = writer.buffer_stats().await;
        assert_eq!(stats.keys, 2);
        assert!(
            stats.entries <= 200,
            "each key is limited separately, held {} entries",
            stats.entries
        );
        assert_eq!(stats.degraded_keys, 2);
    }

    #[tokio::test]
    async fn disabled_writer_stores_nothing() {
        let mut config = config_stream();
        config.enabled = false;
        let writer = StatsWriter::new(&config).await.unwrap();

        for i in 0..100 {
            writer.write_metric(metric(i)).await.unwrap();
        }
        assert_eq!(writer.buffer_stats().await.keys, 0);
    }

    #[tokio::test]
    async fn snapshot_survives_flushes_and_counts_failures() {
        let writer = StatsWriter::new(&config_stream()).await.unwrap();

        // Two success attempts and one 503 retry attempt with attempt=2.
        writer.write_metric(metric(10)).await.unwrap();
        writer.write_metric(metric(20)).await.unwrap();
        let mut retried = metric(30);
        retried.status = "error".to_string();
        retried.http_status = Some(503);
        retried.attempt = 2;
        writer.write_metric(retried).await.unwrap();

        let snap = writer.snapshot().await;
        assert_eq!(snap.len(), 1);
        let row = &snap[0];
        assert_eq!(row.request_count, 3);
        assert_eq!(row.error_count, 1);
        assert_eq!(row.server_error_count, 1);
        assert_eq!(row.client_error_count, 0);
        assert_eq!(row.retry_count, 1);

        // Draining the buffer (what the flush task does) must not empty the
        // snapshot: the totals outlive the per-flush buffer.
        let drained: Vec<BufferEntry> =
            writer.buffer.lock().await.drain().map(|(_, e)| e).collect();
        assert_eq!(drained.len(), 1);
        let snap = writer.snapshot().await;
        assert_eq!(snap.len(), 1);
        assert_eq!(snap[0].request_count, 3, "totals must survive a flush");
        assert_eq!(snap[0].retry_count, 1);
    }

    #[test]
    fn merge_adds_totals_and_keeps_larger_reservoir() {
        let mut a = Accumulator::new(10);
        a.add(&metric(1));
        let mut b = Accumulator::new(10);
        b.add(&metric(2));
        b.add(&metric(3));
        a.merge(&b);
        assert_eq!(a.request_count, 3);
        assert_eq!(a.total_duration, 6);
        assert_eq!(a.durations.samples.len(), 2, "the larger sample survives");
    }
}
