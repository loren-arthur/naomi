# Sensor

Per-stream ingestor. Turns raw external events into structured `Observation` records.

## Purpose

Heterogeneous input channels (chat, email, file events, calendar, prior tool results, etc.) need a uniform internal representation before any other component can process them. The sensor does that translation per channel and emits one `Observation` per discrete event.

## Inputs

- Raw stream events from a channel (bytes / text / JSON, channel-dependent).
- Channel metadata: source, auth context, arrival timestamp.
- Continuous streams (audio, screen capture) get chunked into discrete observations at the sensor.

## Outputs

```
Observation {
    channel: String,                   // "chat", "email", "fs", "executor_result", ...
    timestamp: u64,                    // monotonic ns
    raw: Bytes,                        // unmodified original
    structured: StructuredFeatures,    // channel-specific parsed form
    source_meta: SourceMeta,
}
```

## State

Stateless per cycle. May hold per-channel buffers / reassembly state if the underlying transport is streaming (e.g., partial JSON over a websocket).

## Behavior

1. Receive raw event from a channel adapter.
2. Optionally filter at the boundary (channel-specific rules, deduplication, rate limits) — content not emitted as an `Observation` does not enter Naomi's reality.
3. Parse / normalize into `StructuredFeatures`.
4. Emit `Observation` into the event bus; consumers (amygdala, hippocampus, working memory, trace) fan-out from there.

When multiple sensors produce observations concurrently, the orchestrator drains a simple priority queue. Channel priorities are sensor-level config and can be adjusted by a planner tool call (`set_sensor_priority`). The queue is plumbing, not a cognitive component.

## Interfaces (sketch)

```rust
trait Sensor {
    fn channel(&self) -> &str;
    fn ingest(&mut self, raw: RawEvent) -> Option<Observation>;
}
```

Each channel has its own `Sensor` impl. The orchestrator owns the set and pumps them.

## ExecutorResult as a sensor input

The prior cycle's external `ExecutorResult` re-enters the wake loop through the sensor pipeline (channel = `"executor_result"`), not through a side path. This unifies "fresh inputs" and "tool returns" into a single observation type.

## Open questions

- **`StructuredFeatures` schema.** Channel-specific blob (untyped JSON), or a typed enum with a variant per channel? Typed is safer; untyped is faster to add channels. Lean typed, with an `Other(Value)` escape hatch.
- **Where does feature extraction live.** In the sensor by default. If it gets expensive (audio embedding, image classification), split into a separate stage downstream.
- **Backpressure.** Streams can outpace the rest of the system. Drop at the sensor boundary (events not emitted are not photographic), queue with bounded capacity, or signal upstream. Per-sensor policy; default is bounded queue with drop-oldest on saturation, accompanied by a `SensorBackpressure` event so the planner can react.

## Future

- Multi-modal sensors (audio, image, video) with their own embedding stages.
- A reflexive sensor that observes naomi's own outputs and the user's reactions to them as first-class inputs.
- Sensor-level deduplication for noisy channels.
