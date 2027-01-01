//! Optional, process-local OTel provider. No global subscriber or wire changes.
//! Sample after the operation finishes so unsampled calls never build SDK spans.
use opentelemetry::{
    trace::{Span, SpanKind, TraceContextExt, Tracer, TracerProvider},
    Context, KeyValue,
};
use opentelemetry_otlp::{SpanExporter, WithExportConfig};
use opentelemetry_sdk::{
    trace::{BatchConfigBuilder, BatchSpanProcessor, SdkTracer, SdkTracerProvider},
    Resource,
};
use std::{
    cell::Cell,
    hash::{BuildHasher, RandomState},
    sync::OnceLock,
    time::{Duration, Instant, SystemTime},
};

struct Runtime {
    provider: SdkTracerProvider,
    tracer: SdkTracer,
    slow: Duration,
    slow_every: u64,
    every: u64,
}

static RUNTIME: OnceLock<Option<Runtime>> = OnceLock::new();

fn setting(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

pub fn init(service: &'static str, instance: String) {
    RUNTIME.get_or_init(|| {
        let endpoint = std::env::var("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT").ok()?;
        if endpoint.trim().is_empty() {
            return None;
        }
        // Build the blocking HTTP client outside a caller's Tokio runtime.
        let result = std::thread::Builder::new()
            .name("pm-otel-init".into())
            .spawn(move || {
                let exporter = SpanExporter::builder()
                    .with_http()
                    .with_endpoint(endpoint)
                    .with_timeout(Duration::from_secs(2))
                    .build()
                    .map_err(|e| e.to_string())?;
                let config = BatchConfigBuilder::default()
                    .with_max_queue_size(16384)
                    .with_max_export_batch_size(512)
                    .with_scheduled_delay(Duration::from_millis(100))
                    .build();
                let processor = BatchSpanProcessor::builder(exporter)
                    .with_batch_config(config)
                    .build();
                let resource = Resource::builder()
                    .with_service_name(service)
                    .with_attribute(KeyValue::new("service.instance.id", instance))
                    .build();
                let provider = SdkTracerProvider::builder()
                    .with_resource(resource)
                    .with_span_processor(processor)
                    .build();
                Ok::<_, String>(Runtime {
                    tracer: provider.tracer("mflashkv.pm"),
                    provider,
                    slow: Duration::from_micros(setting("PM_OTEL_SLOW_US", 5000)),
                    slow_every: setting("PM_OTEL_SLOW_EVERY", 16),
                    every: setting("PM_OTEL_SAMPLE_EVERY", 2048),
                })
            });
        match result
            .map_err(|e| e.to_string())
            .and_then(|h| {
                h.join()
                    .map_err(|_| "SDK initialization panicked".to_owned())
            })
            .and_then(|r| r)
        {
            Ok(rt) => Some(rt),
            Err(e) => {
                eprintln!("[pm_otel] tracing disabled: {e}");
                None
            }
        }
    });
}

pub fn flush() {
    if let Some(Some(rt)) = RUNTIME.get() {
        if let Err(e) = rt.provider.force_flush() {
            eprintln!("[pm_otel] flush failed: {e}");
        }
    }
}

// Independent per-thread PRNG avoids synchronizing workers or sampling a
// particular shard of a regular fan-out every Nth call.
fn sample(every: u64) -> bool {
    if every <= 1 {
        return every == 1;
    }
    thread_local! {
        static STATE: Cell<u64> = Cell::new(
            RandomState::new().hash_one(std::thread::current().id()) | 1
        );
    }
    STATE.with(|s| {
        let mut x = s.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.set(x);
        x % every == 0
    })
}

#[derive(Clone, Copy)]
pub struct UdAttempt {
    pub shard: usize,
    pub send: Instant,
    pub delivered: Instant,
    pub received: Instant,
    pub retransmits: usize,
}

pub fn record(
    name: &'static str,
    shard: usize,
    count: usize,
    start: Instant,
    events: &[(&'static str, Instant)],
) {
    finish(name, Some(shard), count, start, events, None);
}

/// A child covers only the final successful UD attempt observed by the
/// fan-out task. Never add latencies of concurrently executing RPCs.
pub fn finish(
    name: &'static str,
    shard: Option<usize>,
    count: usize,
    start: Instant,
    events: &[(&'static str, Instant)],
    last: Option<UdAttempt>,
) {
    let Some(Some(rt)) = RUNTIME.get() else {
        return;
    };
    let end = Instant::now();
    let slow = end.duration_since(start) >= rt.slow;
    if !matches!(name, "pm.snapshot" | "pm.snapshot.queue")
        && !sample(if slow { rt.slow_every } else { rt.every })
    {
        return;
    }
    let now = SystemTime::now();
    let epoch = |t: Instant| now - end.saturating_duration_since(t);
    let kind = match name {
        "pm.client.batch" | "pm.append_rpc" | "pm.rc.wait" => SpanKind::Client,
        "pm.server.alloc" | "pm.rc.replica" => SpanKind::Server,
        _ => SpanKind::Internal,
    };
    let mut span = rt
        .tracer
        .span_builder(name)
        .with_kind(kind)
        .with_start_time(epoch(start))
        .start_with_context(&rt.tracer, &Context::new());
    if let Some(id) = shard {
        span.set_attribute(KeyValue::new("pm.shard", id as i64));
    }
    span.set_attribute(KeyValue::new("pm.slow", slow));
    span.set_attribute(KeyValue::new(
        if matches!(name, "pm.snapshot" | "pm.rc.replica" | "pm.rc.wait") {
            "pm.bytes"
        } else {
            "pm.items"
        },
        count as i64,
    ));
    for &(label, t) in events {
        span.add_event_with_timestamp(label, epoch(t), vec![]);
    }
    if let Some(ud) = last {
        let parent = Context::new().with_span(span);
        let mut child = rt
            .tracer
            .span_builder("pm.ud.last")
            .with_kind(SpanKind::Client)
            .with_start_time(epoch(ud.send))
            .start_with_context(&rt.tracer, &parent);
        child.set_attribute(KeyValue::new("pm.shard", ud.shard as i64));
        child.set_attribute(KeyValue::new("pm.retransmits", ud.retransmits as i64));
        child.add_event_with_timestamp("delivered", epoch(ud.delivered), vec![]);
        child.end_with_timestamp(epoch(ud.received));
        parent.span().end_with_timestamp(now);
    } else {
        span.end_with_timestamp(now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sampling_limits() {
        assert!(!sample(0));
        assert!(sample(1));
    }
}
