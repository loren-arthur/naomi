# Hippocampus Archiver

Capacity recovery for the hippocampus. Moves consolidated old episodes out of the hot retrieval index into cold storage.

## Purpose

The *hot retrieval index* is capacity-limited — letting it grow unbounded slows retrieval. Old episodes that have been replayed and trained on are lower-leverage in the hot index; their content is still preserved at full fidelity, just moved to cold storage with only a summary kept hot.

**Important: archival never destroys content.** Naomi's hippocampus is photographic. The archiver moves episodes from the hot index to cold storage and adds a summary to the hot index in their place — but the original episode is preserved verbatim, retrievable by a deep recall that requests full payload. Summaries are *additive* optimizations for retrieval, not replacements for the source data.

Biology analog: the standard two-stage hippocampus → cortex consolidation (`docs/brain.md:91`). The archiver does TTL-driven hot/cold split with full-fidelity preservation. Schema integration (where episodes also contribute to the semantic store) is a layered enrichment, still without destroying the original.

## Inputs

- Hippocampus episode index.
- Per-episode metadata: `replay_priority`, `replay_count`, `last_replayed_at`, age.
- Configuration: hot-index size cap, TTL thresholds.

## Outputs

- Updated hippocampus state: episodes moved to cold storage, hot index trimmed.
- Per-archived-episode summary: a compressed representation kept in the hot index in lieu of the full episode.
- `ArchivalResult` event in the trace: counts of archived/kept/summarized.

## Algorithm

1. Score each episode: `keep_score = α·replay_priority + β·age_inverse + γ·replay_count`.
2. Sort. The top N (hot-index cap) stay with full-payload retrievable from the hot index.
3. For everything below the cap:
   - If above a "summarize" threshold → write a one-paragraph summary into the hot index alongside a cold-storage pointer. Original episode preserved verbatim in cold storage.
   - If below the floor → only a cold-storage pointer in the hot index (no summary). Original episode still preserved verbatim in cold storage.
4. Cold storage is just disk: same JSONL log as the trace, indexed by episode ID. Deep recall can fetch the full payload from cold storage at the cost of disk read latency.

**No episode is deleted by archival.** Forget-style content destruction is reserved for an explicit user-invoked forget tool.

## With schema integration

Episodes promoted out of the hot index also get fed to the schema extractor (which is reflection emitting schema seeds; those become semantic store entries, and the episode itself gets cold-stored once its content is captured semantically). This is the proper "episodic → semantic" consolidation path. Source episodes are still preserved verbatim in cold storage.

## State

- Hot index size (target cap).
- Summary cache for archived episodes.
- Cold-storage pointers (path + offset).

## Schema

```rust
struct ArchivedEpisode {
    cycle_id: Uuid,
    summary: Option<String>,           // None → only pointer
    cold_storage: TracePointer,
    archived_at: SleepCycleId,
    replay_priority_at_archival: f32,
}
```

## Open questions

- **Summary granularity.** One paragraph is a guess; tune based on retrieval quality.
- **Re-promotion.** If an archived episode becomes relevant again, can it be brought back into the hot index? Default: retrieve from cold; promote-with-re-embed is an option.
- **Retention horizon.** Forever, or a hard delete after N years? Keep forever; storage is cheap.
- **Privacy / right-to-forget.** User-initiated forget should walk both hot and cold storage. Build a `forget(query)` admin tool early.

## Future

- **Schema-driven archival:** an episode is archived only once its content has been captured in the semantic store (otherwise we lose information).
- **Importance recomputation:** as the system learns, an episode's `replay_priority` may need updating retroactively. Periodic rescoring pass.
- **Compression beyond summary:** distill clusters of similar episodes into a single representative one (with cluster metadata).
