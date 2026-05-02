# Skill Library

Composite executable tools — Voyager-style growable, retrievable, versioned. Sleep curates the library; wake uses the skills.

## Purpose

Some procedures are reusable — the planner does them often, they always work the same way, and re-deriving them every time is wasteful. The skill library is where verified composite procedures live, callable as tools by the planner.

Inspiration: Voyager's growable skill library (`docs/brain.md:188`). The gap brain.md flagged: Voyager has no consolidation or pruning. naomi's sleep curator addresses that.

## Inputs

- `SkillSeed` events from reflection (candidate procedures the planner thinks would be reusable).
- The skill library itself (existing entries to dedupe against).
- Sandbox environment for verifying that a skill actually works.

## Outputs

- Updated skill library entries (new, deduped, pruned, retired).
- Tool registry update — new skills become available to the planner.
- `SkillCurationResult` event in the trace.

## Schema (sketch)

```rust
struct Skill {
    skill_id: Uuid,
    name: String,
    description: String,                   // planner-readable
    args_schema: JsonSchema,
    procedure: SkillProcedure,             // executable form
    derived_from: Vec<Uuid>,               // supporting episodes / SkillSeeds
    verification_history: Vec<VerificationResult>,
    use_count: u64,
    success_rate: f32,
    last_used: Option<Instant>,
    last_verified: SleepCycleId,
}

enum SkillProcedure {
    Code(String),                          // executable code (sandboxed)
    Composite(Vec<ToolCall>),              // a sequence of existing tool calls
    Prompt(String),                        // a prompt template the planner expands
}
```

## Curation pipeline

1. **Dedup new seeds** against existing skills (embedding similarity on description). If matched, increment `derived_from` evidence; do not create.
2. **Verify** new candidates in a sandbox: execute the procedure on a synthesized test input, check for success. Failures are dropped, with a logged reason.
3. **Promote** verified candidates to the live registry. New skills start with low confidence and aren't proposed by the planner until confidence builds.
4. **Re-verify** existing skills periodically (every N cycles or on failure during wake).
5. **Prune** skills with low success rate, no recent use, or that have been superseded by a better skill (this part lines up with [shy_pruner.md](shy_pruner.md)).

## Wake-time integration

- Skills appear in the planner's tool registry alongside primitive tools, with their descriptions.
- Skills are amygdala-gated like any other external tool (since they ultimately mutate the world).
- Successful skill uses bump `use_count` and `success_rate`.

## Open questions

- **Sandbox spec.** What does verification mean for skills that touch external services? Mock the service? Hit a staging env? v2 starting position: only auto-verify skills whose dependencies are mockable; everything else gets human approval.
- **Code skill safety.** Allowing the planner to define new code-skills means the planner is writing executable code. Sandbox tightly; require human approval for skills involving sensitive ops (network, fs writes outside scratch, credentials).
- **Skill versioning.** When a skill is improved (refined procedure), keep history? v2: yes, with explicit versions.
- **Skill composability.** Skills can call other skills. Loop detection required.

## Future

- **Voyager-style curriculum:** propose skill seeds based on the planner's current capability gaps.
- **Skill embeddings for retrieval:** the planner finds relevant skills by similarity, not just by name.
- **Skill statistics in the planner's prompt:** "this skill has worked 42/45 times" so the planner can choose more confidently.
- **Cross-naomi skill sharing** (if there's ever more than one): single-naomi assumption.
