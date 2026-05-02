# Local Stack

The runtime topology for a laptop-resident Naomi. Hardware: NVIDIA RTX 4090 mobile (16 GB VRAM), permanently plugged in, mounted on an external active cooling base. Sustained training thermals are not a constraint; VRAM is.

This doc captures concrete model, quantization, engine, and training-loop choices. Per [tunables.md](tunables.md), specific values are starting points — the topology is committed, the numbers are not.

## Topology

Wake serving and sleep training both run on the laptop, against the same model and quantization. One ancillary compute path exists for training patterns that exceed the local VRAM envelope.

```
Wake:    Qwen3-14B Q4_K_M (GGUF) + LoRA   ── llama.cpp ── local
         Amygdala SSM trunk (RWKV-7)      ── llama.cpp ── local
         Hippocampus embedder (bge-m3)    ── local
Sleep:   reflection (planner inference)
         direct labelers
         predictor-head training (amygdala arousal/valence, hippo re-ranker)
         amygdala trunk fine-tune (replay-mixed, shrink-perturb)
         planner LoRA training (Unsloth QLoRA, 4-bit)
         DPO with frozen Q4 reference
         hippocampus archival
         validate + deploy                 ── all local
Burst:   GRPO on planner                   ── rented H100 spot, on demand
Optional: reflection judge (Claude+cache)  ── API, reflection-only
```

The wake path has no cloud dependency. The sleep path has no cloud dependency unless GRPO is invoked.

## The planner

| | Choice |
|---|---|
| Base | Qwen3-14B (Apache 2.0) |
| Quantization | Q4_K_M (GGUF) |
| Engine | llama.cpp |
| Adapters | QLoRA, rank 16-64 |
| Decode rate | ~20-25 tok/s @ 8K context |
| Footprint | ~10-12 GB (base + KV + adapter) |

Q4_K_M is the floor for an agent emitting structured outputs. Below Q4 the tool-call schema reliability degrades; above Q4 the marginal quality is not worth the VRAM.

## The amygdala

| | Choice |
|---|---|
| Trunk | RWKV-7 ~0.19B (or Mamba2 ~130M as alternate) |
| Trunk quant | Q8 |
| Engine | llama.cpp / RWKV native runtime |
| Heads | RND (fixed target + online predictor), arousal MLP, valence MLP |
| Footprint | ~200-260 MB |

A streaming SSM trunk consumes the full state-affecting stream and maintains continuous hidden state. Heads emit four scalars (valence, arousal, novelty, interrupt_strength). RND novelty channel updates online during wake; arousal/valence heads train at sleep on reflector labels; trunk fine-tunes at sleep on replay-mixed batches. Independent of the hippocampus embedder. See [wake/amygdala.md](wake/amygdala.md).

## The hippocampus embedder

| | Choice |
|---|---|
| Model | bge-m3 or current successor |
| Quant | Q8 |
| Engine | sentence-transformers / native |
| Footprint | ~350 MB |

Encodes observations and episode summaries into single dense vectors for the retrieval index. Independent from the amygdala (different problem: the hippocampus needs single-vector encoding, the amygdala needs sequence modeling). Index storage is CPU RAM (hnswlib / FAISS), not VRAM.

## Bit-matched training and serving

LoRA adapters trained against an FP16 base and applied at runtime to a Q4 base lose quality — the rank-1 perturbations interact with the quantization grid. The local stack avoids this by **training in the same precision it serves**: QLoRA in 4-bit against a base that matches the GGUF Q4_K_M used for serving.

Two adapter-deployment workflows after training:

1. **Runtime LoRA load.** llama.cpp loads the adapter on top of the served Q4 base via `--lora`. Fast, reversible, no re-quantization.
2. **Merge and re-quantize.** Merge LoRA into FP16 base, re-quantize to Q4_K_M, hot-reload server. Cleaner across many adapter generations; adds minutes per cycle.

Daily cadence uses (1); periodic consolidation uses (2). See **Adapter chain and consolidation** below.

## Sleep loop on the laptop

| Phase | What runs | Cost |
|---|---|---|
| Reflection | Planner inference over batched trace + hindsight prompts; emits OutcomeLabels, SchemaSeeds, SkillSeeds, self-preferences | ~30-60 min per day's traces (mostly prefill) |
| Direct labelers | MSE, text-match, deterministic | minutes |
| Predictor-head training | Amygdala (and later forward model, value head, conflict monitor) | minutes per head |
| Planner LoRA training | Unsloth QLoRA SFT on traces | hours |
| DPO | Frozen Q4 reference + adapter training | hours |
| Hippocampus archival | TTL + summary writes | trivial |
| Validate | Planner held-out eval | tens of minutes |
| Deploy | LoRA hot-swap or merge+requantize | minutes |

Total nightly sleep envelope: 1-3 hours typical. Comfortably an overnight job.

## Predictor heads

The amygdala, forward model, value head, and conflict monitor are not LLMs. They are small classifiers/regressors trained on labeled trace data. Default substrate: a frozen sentence-embedding backbone (`bge-large` or current equivalent) plus an MLP head per predictor. Trains in minutes per sleep cycle; no per-head LLM fine-tune needed at this scale.

When trace volume crosses ~100K labeled items per head and the frozen backbone plateaus, the substrate graduates to a LoRA on a small base (Qwen3 0.6B-1.7B) with a regression/classification head. Same training infrastructure as the planner LoRA.

## Adapter chain and consolidation

LoRAs accumulate as a chain. Each sleep produces a new adapter trained on the previous merged base + previous adapter. The chain is consolidated periodically:

```
nightly:    base + LoRA_n trained → serve as base + LoRA_n
periodic:   merge(base + LoRA_1..n) → new base; reset adapter chain to fresh
```

The merge step is **consolidation**: it bakes accumulated procedural learning into the base and frees the adapter chain for further growth. Cadence is tunable; default ~quarterly or when adapter accumulation begins to dominate VRAM or quality plateaus on evals.

Mapping onto sleep design: nightly sleep does adapter training; periodic deep sleep does merge-and-rebase.

## Base swap as distillation

The base model has a capability ceiling no fine-tune can cross. When a materially smarter open-weights base ships, Naomi performs a base swap. The mechanism is **distillation, not preference replay**:

1. Current Naomi generates a teaching corpus from held-out traces and synthetic prompts: full responses, plans, reflections, tool sequences.
2. The new base does SFT on Naomi's outputs (teacher → student) — this captures procedural texture beyond what explicit preference pairs encode.
3. Accumulated DPO data is replayed on the SFT'd new base, sharpening preferences.
4. Validation runs both behavioral consistency tests against current Naomi and capability evals against held-out benchmarks. Deploy only on pass; otherwise rollback.

What persists across a base swap: hippocampus, trace, semantic store, skill library, identity, accumulated preference data, every memory of every conversation. What is rebuilt: the substrate.

Base swaps are infrequent (generational cadence — order of years, not months) and Naomi-led: she runs the distillation pipeline herself.

## What does not fit on the laptop

GRPO/PPO on a planner ≥7B exceeds the 16 GB envelope (multi-completion buffer + reference model + value head). When GRPO is invoked it runs as a scheduled cloud burst on a rented H100 (RunPod spot, Modal, or Lambda); the trained adapter is downloaded and merged or hot-loaded locally. Cost: ~$15-30 per run on H100 spot for a 7B-14B planner.

All other training fits on the laptop.

## Optional cloud augmentations

These are not load-bearing; the local stack runs without them.

- **Closed-model judge in reflection.** Claude (with prompt caching) can serve as a higher-quality preference labeler during the reflection phase. Reflection-only — never on the wake-time hot path. ~$30-100/mo at default trace volumes.
- **Hosted serving fallback.** Fireworks serverless LoRA on Qwen3-14B as a redundancy or burst path if the laptop is unavailable. Same base, same adapter format.

## Capacity envelope

| Workload | Footprint | Headroom |
|---|---|---|
| Wake inference (planner + KV + adapter + amygdala trunk + hippo embedder + activations) | ~12-14 GB | 2-4 GB |
| Sleep QLoRA SFT/DPO on 14B (Unsloth) | ~12-14 GB | 2-4 GB |
| Sleep amygdala trunk fine-tune + RND/heads training | <2 GB | comfortable |
| Predictor-head training | <2 GB | comfortable |

Resident wake-time budget breakdown:

| Component | VRAM |
|---|---|
| Planner Qwen3-14B Q4_K_M + KV + LoRA | ~10-12 GB |
| Amygdala SSM trunk (Q8) + RND + heads | ~200-260 MB |
| Hippocampus embedder (Q8) | ~350 MB |
| Working buffer / activations | ~0.5-1 GB |
| **Total** | **~12-14 GB** |

The envelope shifts when:

- **5090 desktop (32 GB, FP4 native)** replaces the laptop — unlocks GRPO at 14B locally and 30B-class dense fully on-GPU.
- **Base grows beyond 14B** — DPO and SFT remain feasible up to ~27B with aggressive Unsloth offload; GRPO does not.
- **MoE planner (Qwen3-30B-A3B / 35B-A3B)** is selected — inference fits with expert offload (~40-80 tok/s decode); QLoRA training on the 30B-A3B variant is borderline at 16 GB.

## Tunables surfaced here

| Parameter | Starting value | Effect |
|---|---|---|
| `PLANNER_BASE` | `Qwen3-14B` | The model identity itself; swap via distillation |
| `PLANNER_QUANT` | `Q4_K_M` | Quality / VRAM / structured-output reliability |
| `LORA_RANK` | 16-64 | Adapter capacity; higher = closer to full-FT, more VRAM |
| `LORA_DEPLOY_MODE` | `runtime` (daily) → `merge` (consolidation) | When to bake adapters into the base |
| `MERGE_CADENCE` | ~quarterly | How often to consolidate the adapter chain |
| `BASE_SWAP_TRIGGER` | manual | Significant capability gap to a new base |
| `GRPO_LOCATION` | cloud burst | Where GRPO actually runs |
| `AMYGDALA_TRUNK` | `RWKV-7-0.19B` | Streaming SSM trunk for the affective channel |
| `AMYGDALA_TRUNK_QUANT` | `Q8` | Quality / VRAM tradeoff |
| `RND_PREDICTOR_SIZE` | ~5-10M params | Online novelty predictor capacity |
| `HIPPO_EMBEDDER` | `bge-m3` | Single-vector encoder for retrieval |
| `HIPPO_EMBEDDER_QUANT` | `Q8` | Quality / VRAM tradeoff |

## References

- Wake topology: [wake/overview.md](wake/overview.md)
- Sleep topology: [sleep/overview.md](sleep/overview.md)
- Architectural tunables: [tunables.md](tunables.md)
- Neuroscience vocabulary: [brain.md](brain.md)
