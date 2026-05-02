# Semantic Store

Long-term generalized knowledge. The target of consolidation. Where "Loren prefers Rust" and "the deploy flow is build → test → push" live, distinct from specific episodes.

## Purpose

The hippocampus holds episodes (high-fidelity, capacity-limited). The semantic store holds claims (compressed, slow-changing, retrieval-cheap). Reflection emits `SchemaSeed`s; the semantic store is the persistence layer that ingests them.

Biology: neocortical long-term memory after consolidation (`docs/brain.md:91`). Hippocampus is fast and specific; semantic store is slow and general.

## Inputs

- `SchemaSeed` events from reflection.
- Periodic ingest pass at sleep time (after reflection, before deployment).

## Outputs

- New / updated `SemanticEntry` records.
- A read interface for the planner (and for hippocampus retrieval that wants to enrich episodes with relevant claims).

## Schema (sketch)

```rust
struct SemanticEntry {
    entry_id: Uuid,
    text: String,                          // the claim
    confidence: f32,                       // [0, 1]
    supporting_episodes: Vec<Uuid>,        // evidence
    contradicting_episodes: Vec<Uuid>,     // counterevidence
    last_reinforced: SleepCycleId,
    last_decayed: SleepCycleId,
    embedding: Vec<f32>,
    tags: Vec<String>,                     // optional categorical
}
```

## Ingest pipeline

1. **Dedup:** new `SchemaSeed`s embedded; nearest-neighbor search against existing entries. If similarity > threshold, treat as a reinforcement of the existing entry, not a new one.
2. **Reinforce or create:** existing entry → bump confidence and `last_reinforced`. New → insert with low initial confidence.
3. **Conflict detection:** if a new seed contradicts an existing entry (planner can be asked to judge), record it as a contradicting episode and re-evaluate confidence.
4. **Decay:** entries not reinforced in N sleep cycles get their confidence multiplied by < 1. Below a floor → archive (don't delete; just stop including in retrieval).

This integrates with [shy_pruner.md](shy_pruner.md): SHY runs the global decay; ingest does the local reinforcement.

## Retrieval

- Embedding nearest-neighbor against entry text.
- Boosted by confidence (entries below confidence floor excluded).
- Used by the planner during wake (for context enrichment) and during reflection (for comparison against new seeds).

## Open questions

- **Granularity of claims.** Atomic facts ("Loren uses Linux") vs procedural patterns ("when X, do Y") vs preferences ("prefers terse responses"). v2: support all three with a `kind` field.
- **Conflict resolution.** When seeds contradict, who decides? Probably the planner, asked at ingest. Confidence on both entries adjusted.
- **Read latency.** Nearest-neighbor over a growing corpus has to stay fast. Sqlite-vec or FAISS for v2 starting size; revisit at scale.
- **User-visible inspection.** Should the user be able to read what naomi believes about them? Probably yes — build a `semantic_dump` admin tool.
- **Hand-curated bootstrap.** Some claims should be there from day one ("Loren prefers Rust") rather than learned. v2 should accept manual seeds.

## Future

- **Hierarchy:** entries can refer to other entries; build a knowledge graph from claims.
- **Per-relationship store:** semantic entries about specific people get their own subspaces.
- **Semantic-store-driven retrieval at wake:** baseline hippocampus retrieval enriched by relevant claims.
- **Forgetting that respects preferences:** entries marked "important by user" decay slower or not at all.
