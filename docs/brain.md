# brain.md

Working notes for naomi: a neuroscience reference to keep architecture decisions honest. Not a textbook. Cites real sources; flags uncertainty where it exists.

The goal is to map biological roles onto candidate components for naomi without pretending the analogy is tight. Where the brain does something we want to copy, name the region and the timescale. Where the analogy fails, say so.

---

## 1. Major brain regions and their functions

A survey of regions that matter for a multi-model agent. For each: rough location, what it does, the timescale it operates on, and what it talks to.

### Amygdala
Almond-shaped nuclei in the medial temporal lobe, sitting just anterior to the hippocampus. Primary function is rapid evaluation of biological salience — fear, threat, reward, novelty. Receives a "low road" thalamic shortcut that bypasses cortex and a slower "high road" via sensory cortex; outputs to brainstem (autonomic), hypothalamus (endocrine), and back to cortex [LeDoux 1996; Tamietto & de Gelder 2010]. Timescale: ~20 ms onset for the subcortical pathway, fast enough to interrupt ongoing cognition. Best characterized as a salience and biological-value detector rather than strictly "fear" [Pessoa 2010].

### Prefrontal cortex (dlPFC, vmPFC, OFC)
Anterior portion of the frontal lobe. Three functional subdivisions worth distinguishing.
- **dlPFC**: executive control, working memory, cognitive flexibility, planning. Holds task representations online for seconds to minutes [Miller & Cohen 2001].
- **vmPFC**: integrates value, especially subjective value of choices and outcomes; supports value-based decisions and emotion regulation [Hiser & Koenigs 2018].
- **OFC**: stimulus–outcome mapping, credit assignment for specific outcomes, model of task structure and current state [Wilson et al. 2014].

Heavy reciprocal connections with thalamus, hippocampus, striatum, and posterior association cortex. Timescale: seconds (working memory) to minutes (planning).

### Hippocampus
Curved structure in the medial temporal lobe. Episodic memory binding, spatial/relational map, rapid one-shot encoding. CA3 is autoassociative; CA1 supports pattern completion and comparison with neocortical input. Outputs reach neocortex via entorhinal cortex; reactivates during sharp-wave ripples (SWRs) [Buzsáki 2015]. Timescale: encoding within hundreds of ms; offline replay during quiet wake and SWS.

### Thalamus
Egg-shaped paired nuclei deep in the diencephalon. Relay and gating hub between sensory periphery and cortex; also hosts cortico-cortical relays via higher-order nuclei (pulvinar, MD). Sherman's distinction between "driver" inputs (carry information) and "modulator" inputs (gate it) is central — thalamus is not a passive relay but an attentional bottleneck whose response mode (burst vs. tonic) depends on cortical and brainstem modulators [Sherman & Guillery 2002]. Timescale: ms.

### Basal ganglia (striatum, GP, STN, SN)
Subcortical nuclei. The striatum (caudate + putamen + nucleus accumbens) is the input. Two principal pathways:
- **Direct (D1, "go")**: striatum → GPi/SNr → disinhibits thalamus → promotes selected action.
- **Indirect (D2, "no-go")**: striatum → GPe → STN → GPi/SNr → suppresses competing actions.

Action selection by selective disinhibition. Receives dopamine from SNc/VTA; the dopamine signal both drives learning (RPE) and modulates pathway balance [Mink 1996; Frank 2005]. Recent work complicates the strict opponent picture — both pathways co-activate during movement initiation [Cui et al. 2013] — but the "winner take all via thalamic disinhibition" framing is still load-bearing for action-selection models.

### Cerebellum
Below the occipital lobe at the back of the skull. Roughly half the brain's neurons. Builds and refines forward models: predicts the sensory consequences of motor commands, and computes prediction error against actual feedback to update the model. Increasingly thought to play a similar role for cognition (predicting cognitive consequences, not just motor) [Wolpert et al. 1998; Sokolov et al. 2017]. Timescale: tens of ms for prediction; trial-by-trial for adaptation.

### Brainstem (RAS, locus coeruleus, raphe nuclei)
At the base of the brain. Hosts the global state controllers.
- **Reticular activating system (RAS)**: arousal, sleep–wake.
- **Locus coeruleus (LC)**: noradrenergic; phasic bursts mark task-relevant events and tonic activity sets exploration vs. exploitation balance [Aston-Jones & Cohen 2005].
- **Raphe nuclei**: serotonergic; mood, patience, time horizon for reward.
- **VTA / SNc** (technically midbrain): dopaminergic; reward prediction error.
- **Basal forebrain cholinergic nuclei** (close cousin): attention gain, learning vs. consolidation mode [Hasselmo & McGaughy 2004].

These do not relay information so much as broadcast a global modulatory signal. Timescale: hundreds of ms (phasic) to hours (tonic state changes).

### Sensory cortices (V1, A1, S1)
Posterior cortex, organized topographically. Hierarchical feature extraction from thalamic input — orientation, motion, frequency, edges; build into objects, faces, phonemes higher up. Heavy lateral and recurrent connectivity. Timescale: 50–200 ms feedforward sweep, with later reentrant signals from higher areas.

### Motor cortex and premotor
Anterior to central sulcus. Primary motor (M1) sends descending output to spinal cord; premotor and supplementary motor sequence and prepare actions; movement is decoded from population codes. Receives planning signals from PFC and timing/refinement from cerebellum and basal ganglia.

### Anterior cingulate cortex (ACC)
Medial frontal, wrapping around the corpus callosum. Conflict and error monitoring: signals when multiple incompatible response tendencies are co-active, recruiting dlPFC for additional control [Botvinick et al. 2004]. Also tracks expected value of control and outcome-based learning signals. Timescale: hundreds of ms post-error (the error-related negativity).

### Default mode network (DMN)
A distributed network — medial prefrontal, posterior cingulate / precuneus, angular gyrus, parts of medial temporal — that is most active when the brain is *not* engaged in an external task. Self-referential thought, autobiographical memory, future simulation, mind-wandering [Raichle 2015; Buckner & DiNicola 2019]. Anticorrelated with the dorsal attention network. Timescale: emerges over seconds of disengagement; relevant offline during rest and sleep.

---

## 2. Inter-region coordination

The brain is not a stack of modules with clean APIs. Important system properties:

**Bottom-up sensory pathways.** Sensory transduction → thalamus → primary sensory cortex → association cortex → frontal/parietal targets. Each step is gated and modulated, not a pure feedforward pipe.

**Top-down PFC modulation.** dlPFC biases sensory and motor cortex via feedback projections, sustaining task-relevant representations against distraction. The bias is partly implemented by neuromodulators (dopamine on PFC stabilizes attractors; ACh sharpens sensory gain).

**Cortico-basal-ganglia-thalamic (CBGT) loops.** Multiple parallel loops (motor, oculomotor, dorsolateral prefrontal, orbitofrontal, limbic) where cortex projects to striatum, striatum gates thalamus, thalamus projects back to cortex [Alexander et al. 1986]. The loop topology is the same; the contents differ. Action selection, habit, value, and emotion each get their own loop.

**Hippocampus ↔ neocortex consolidation.** During SWS, hippocampal SWRs replay recent activity in compressed, time-reversed bursts; cortex receives this replay and slowly integrates the information into distributed cortical representations [Buzsáki 2015; Klinzing et al. 2019]. The hippocampus is the fast, capacity-limited buffer; neocortex is the slow, generalizing store.

**Neuromodulatory broadcast.** Four chemicals to know:
- **Dopamine (DA)**: reward prediction error and incentive salience; gates plasticity in striatum and PFC.
- **Norepinephrine (NE)**: gain / arousal / surprise; "reset" signal at large prediction errors.
- **Serotonin (5-HT)**: patience, average reward, time horizon; mood.
- **Acetylcholine (ACh)**: high during waking encoding (favors bottom-up sensory drive); low during SWS (favors recurrent replay and consolidation) [Hasselmo & McGaughy 2004].

These broadcast widely from small nuclei. Their effect is to change *how* downstream computation runs, not *what* it computes. This is the cheapest place for naomi to copy — global hyperparameters as a function of state.

---

## 3. Sleep and memory consolidation (deep-dive)

Two main reasons to care: capacity (the hippocampus is small and fills fast) and interference (online learning catastrophically forgets if you let it overwrite weights without protection).

### SWS replay and the standard consolidation model
During slow-wave sleep, hippocampal SWRs (110–200 Hz oscillatory packets) replay sequences of place-cell activity from the prior day, in compressed and sometimes reversed order, and the replays are time-locked to neocortical slow oscillations and thalamocortical spindles [Buzsáki 2015; Klinzing et al. 2019]. The standard two-stage model from Buzsáki (1989) and Marr (1971) before him: hippocampus rapidly encodes specific episodes online; offline replay drives integration into slow-changing neocortical representations, eventually making the memory hippocampus-independent.

Awake SWRs also exist and seem to *select* which experiences will be replayed during subsequent sleep — they tag memories for consolidation [Joo & Frank 2018]. Useful framing for naomi: not every event needs full consolidation. Tag interesting ones at write time, replay only the tagged ones at night.

### REM and emotional / schema processing
REM is dominated by cholinergic tone, low aminergic tone, and theta rhythm. It is where the brain does emotional reprocessing and schema integration: emotional memories are strengthened in their content while their affective intensity is attenuated ("sleep to forget, sleep to remember") [Walker 2009]. REM is also implicated in creative recombination and the integration of new memories with prior schemas.

Practical takeaway: there are *two* offline modes, not one. SWS-style replay for episodic-to-semantic consolidation; REM-style recombination for schema-level integration and affect modulation. naomi probably wants both phases, distinct.

### Sharp-wave ripples in detail
SWRs are the most synchronous output the hippocampus produces — a CA3-driven excitatory burst that broadcasts a compressed sequence to CA1, subiculum, and out to neocortex. They occur during quiet wake and SWS. Coordinated with cortical slow oscillations and thalamic spindles, they form the dialogue that moves memory from hippocampus to cortex [Buzsáki 2015].

### Synaptic homeostasis hypothesis (SHY)
Tononi & Cirelli's claim is that wake = net synaptic potentiation, sleep = net synaptic *downscaling* [Tononi & Cirelli 2003, 2014]. The brain can't keep strengthening synapses indefinitely — energetic, structural, and signal-to-noise costs all blow up. SWS performs a global proportional renormalization: weak synapses are pruned, strong ones survive relatively. This *also* improves generalization and reduces interference.

Two views of consolidation (replay-based vs. SHY) are not mutually exclusive. The current synthesis: SWS does both selective replay-driven strengthening of tagged memories *and* global down-selection of everything else [Tononi & Cirelli 2014].

### Why bother
For naomi, this is the load-bearing reason to have sleep cycles at all:
- **Capacity** — the hot working store cannot grow forever.
- **Interference** — online updates without consolidation overwrite prior knowledge.
- **Generalization** — replay + downscaling extracts schemas from instances.
- **Energy / cost** — both biologically and for naomi (compute), running maintenance offline is cheaper.

---

## 4. Dopamine and reinforcement learning

### VTA / SNc and the RPE hypothesis
Dopamine neurons in the ventral tegmental area (VTA) and substantia nigra pars compacta (SNc) project to striatum, PFC, and limbic targets. Schultz showed their phasic firing pattern matches a temporal-difference reward prediction error: increased firing when reward exceeds prediction, baseline when reward matches prediction, dip when prediction exceeds reward [Schultz et al. 1997]. Montague, Dayan, and Sejnowski showed this is the signal a TD learner would compute [Montague et al. 1996]. Schultz's later review remains the canonical citation [Schultz 2016].

### Tonic vs. phasic dopamine
Phasic bursts (~100 ms) carry the RPE signal. Tonic dopamine (slowly varying baseline) is read more like an average reward rate or a measure of motivational vigor — high tonic levels reduce the cost of action and shorten reaction times [Niv et al. 2007]. Useful distinction for naomi: per-event learning signal vs. per-session "how rewarding has this whole environment been lately."

### D1 (go) and D2 (no-go) striatal pathways
In the striatum, the same dopamine signal hits two neuron populations differently. D1-expressing medium spiny neurons drive the direct ("go") pathway; D2-expressing MSNs drive the indirect ("no-go") pathway. Phasic dopamine bursts strengthen D1 plasticity (learn to do this thing) while phasic dips strengthen D2 plasticity (learn to avoid this thing) [Frank 2005]. This is one of the few cases where positive and negative learning are anatomically separable.

### Model-free vs. model-based RL
- **Model-free**: cached values updated by TD error. Fast at runtime, slow to acquire, inflexible to changes in reward structure. Mapped onto dorsolateral striatum / putamen [Daw et al. 2005].
- **Model-based**: simulate transitions in an internal model of the world, evaluate consequences. Slow at runtime, flexible. Mapped onto PFC, hippocampus, dorsomedial striatum.

Daw's two-step task is the standard probe. Most behavior is a mixture; the balance shifts under stress, time pressure, and habit formation. The hippocampus is increasingly thought to support model-based planning by simulating future trajectories — "preplay" during SWRs at decision points [Pfeiffer & Foster 2013].

### Eligibility traces and credit assignment
Long-horizon credit assignment is the open problem. TD with eligibility traces (TD(λ)) maintains a decaying memory of recently visited states/actions so a delayed reward can update them all proportionally [Sutton & Barto 2018]. Biologically plausible candidate mechanisms include synaptic eligibility (a slow chemical trace at recently active synapses) gated by neuromodulator broadcast — only synapses that are currently "marked" get updated when the global RPE arrives. For naomi: any RL component over tool selection needs a story for credit assignment across multi-step plans, which means either eligibility traces, learned value functions over abstract subgoals (hierarchical RL), or model-based replay.

---

## 5. Architectural mapping (brain → naomi)

| Brain | Naomi component (sketch) |
|---|---|
| Amygdala | Small fast model on every input stream; can interrupt the planner, raise salience flags |
| Prefrontal cortex (dlPFC) | Large planning / reasoning model; long-context, slow, expensive; handles working set and multi-step plans |
| Prefrontal cortex (vmPFC) | Value-estimator head: scores candidate plans / outputs against goals |
| Prefrontal cortex (OFC) | Outcome-mapper: maintains "if I run this tool with these args, what is the predicted effect" |
| Hippocampus | Episodic memory store + index over recent events; emits replay batches for nightly consolidation |
| Thalamus | *Distributed* — gain modulation lives in the neuromod bus (`arousal`, `mode`); attention selection lives in the amygdala's continuous arousal scalar; sleep gating lives in the `mode` flag; sensor-boundary filtering lives in each sensor. No standalone Naomi component — the thalamus' biological functions don't cluster into one piece of computational work. |
| Basal ganglia | Action-selection policy over available tools; RL-trainable over time; opponent gating (go / no-go) |
| Cerebellum | Predictive layer / world model for tool outcomes; produces error signal when actual ≠ predicted |
| Brainstem (RAS) | Global state controller: arousal level, sleep cycle scheduler |
| Brainstem (LC analog) | Surprise / reset signal: when prediction error spikes globally, raise gain and re-evaluate |
| Brainstem (VTA analog) | Reward signal generator; emits RPE to the basal-ganglia policy |
| Brainstem (raphe analog) | Time-horizon / patience hyperparameter: how long-running tasks should commit before re-planning |
| Brainstem (BF / ACh analog) | Mode switch: encoding-mode vs. consolidation-mode (drives sleep cycle behavior) |
| Sensory cortices | Frontend event ingestion + feature extraction; the "sensor neurons" that turn raw streams into structured observations |
| Motor cortex / premotor | Tool / action executors; the "edge neurons" that actually call APIs and emit outputs |
| Anterior cingulate cortex | Conflict / error monitor — disagreements between models, retry triggers, escalation to dlPFC analog |
| Default mode network | Offline reflection / replay during idle — memory tagging, schema updates, autobiographical coherence |

### Where the analogy is strong
The CBGT loop is a real architectural blueprint: a fast pattern-matcher (cortex) proposes; a learned gate (striatum) selects; a relay (thalamus) commits. Mapping this onto "planner proposes candidate actions, RL-trained selector picks, executor commits" is clean. Sleep / consolidation is also a strong analogy: the brain solves the same capacity / interference / generalization problem any long-lived agent faces, and the offline-replay solution is well-matched to a nightly batch job.

The neuromodulator → hyperparameter mapping is pragmatically useful even if biologically loose. "When global error rate is high, raise temperature and re-plan" is just adaptive control, but framing it as an LC analog makes the architecture self-consistent.

### Where it breaks down
Neurons are not LLMs. A cortical column is *not* a small transformer; the computational primitive is wrong (spike-timing, dendritic integration, local recurrent circuits). The analogy is at the *role* level, not the *substrate* level. A "small fast model" standing in for the amygdala is doing a job analogous to amygdala's salience role; it is not implementing amygdala-like computation.

Timescales differ by orders of magnitude. Biological action selection is ~150–300 ms; an LLM tool call is seconds. SWRs are milliseconds; naomi's "replay" is whatever batch loop runs at night. This means latency-driven design constraints in the brain (e.g., "low road" exists *because* cortex is slow) may not transfer — naomi may not need a fast amygdala model at all if the planner is fast enough.

Plasticity is continuous in the brain; in naomi it is discrete (fine-tuning runs, prompt updates, skill-library writes). Anything described as "learning" in the mapping is going to be batched, not online. This is closer to the consolidation story than the wake story.

Finally, the brain has to obey energy budgets and uses a lot of its architecture to manage them. naomi's analogous constraint is dollar-cost and latency, which pushes toward the same kind of heterogeneous-by-role design but for different reasons.

---

## 6. Prior art survey (brief)

### openclaw
A personal AI assistant project (github.com/openclaw/openclaw, openclaw.ai) created by Peter Steinberger. It is local-first, multi-channel — connects to WhatsApp, Slack, Telegram, Discord, iMessage, Matrix, and many others — with voice support on macOS / iOS / Android and an interactive Canvas surface. Architecturally, the README describes a Gateway as the single control plane for sessions, channels, tools, and events; isolated agents living in workspaces (`~/.openclaw/workspace`) with per-agent sessions; and a tools layer (browser, canvas, nodes, cron). There is a related project Gen-Verse/OpenClaw-RL that frames everyday conversations as training signals for personalized agents, and a community library of SOUL.md agent templates.

What it does well: connectivity (the agent meets users where they already are) and operational discipline (the AGENTS.md developer guide is unusually careful about prompt-cache determinism and extension boundaries). What it stops short of, based on the public material: I did not find evidence of biologically-grounded sleep / consolidation, RL over tool selection driven by long-term experience, or heterogeneous models per role. The architecture documents I read describe sessions, workspaces, gateways, and skill plugins — all useful infrastructure, but not the cognitive-architecture layer naomi cares about. (Caveat: I read the public README and AGENTS.md; there may be more in subdirectories or in the closed components I did not see.)

### Voyager (Wang et al. 2023)
LLM-driven embodied agent for Minecraft [Wang et al. 2023]. Three components:
1. **Automatic curriculum** that proposes increasingly hard tasks based on the agent's current state and inventory.
2. **Skill library** — an ever-growing collection of executable code blocks indexed for retrieval. Each new skill, once verified, is embedded and added; later tasks compose existing skills.
3. **Iterative prompting with self-verification** — the LLM proposes code, the environment returns errors, the LLM revises until verification passes.

It demonstrates open-ended skill acquisition without parameter updates: the LLM is queried as a black box, all "learning" is in the external skill library. Reports 3.3× more unique items, 2.3× longer travel, and up to 15.3× faster tech-tree milestones than prior baselines, with cross-world transfer of the learned library.

What it shows: the skill library as an external, growable, retrievable artifact is a real win — naomi should have one. What it does not address: there's no consolidation or pruning of the skill library; no neuromodulator-like global state; no biologically grounded sleep cycle. Skills accumulate; they don't get cleaned up.

### MemGPT / Letta (Packer et al. 2023)
"LLMs as operating systems" — Packer et al. propose an OS-style memory hierarchy for LLM agents [Packer et al. 2023]. Three tiers:
- **Core memory**: in-context blocks the agent itself can rewrite (persona, current-user, current-task notes).
- **Recall memory**: complete searchable interaction history — the conversation log.
- **Archival memory**: external vector store of explicitly written long-form knowledge.

The agent uses tool calls to page information between tiers, just as an OS pages between RAM and disk. Letta is the open-source framework that productionized the design.

What it shows: explicit, addressable memory tiers with self-managed paging are a clean way to handle context-window limits. What it stops short of: the tiers are static and uniform — there is no equivalent of episodic-vs-semantic distinction, no replay or schema extraction, no offline consolidation pass that compresses recall into archival. It is page-on-demand, not consolidate-on-sleep.

### Generative Agents (Park et al. 2023)
Stanford / Google sandbox of 25 LLM-driven characters in a Sims-like village [Park et al. 2023]. Architecture:
- **Memory stream**: append-only log of observations in natural language.
- **Reflection**: periodic higher-level abstractions generated from recent stream entries — "memories about memories." Reflections go back into the stream and are themselves retrievable.
- **Planning**: each agent generates a daily plan and refines it hour-by-hour; plans are also stored as memories.
- **Retrieval**: weighted by recency, importance (LLM-rated 1–10), and embedding similarity to current context.

Demonstrates emergent social behaviors (planning a Valentine's Day party, noticing each other, having opinions). Ablating reflection or planning measurably degrades believability.

What it shows: reflection-as-a-recurring-job is a real mechanism — abstracting recent events into higher-level claims is something naomi probably wants, and it maps reasonably well to the DMN / schema-extraction role. What it stops short of: no separation of fast vs. slow models (all calls go to the same LLM); no RL signal; no offline phase distinct from active behavior beyond the importance score.

### What's missing in prior art that naomi could attempt
None of these systems put together the pieces naomi cares about. Specifically: heterogeneous models per role (a fast salience model is not the same model as the planner); biologically-grounded sleep cycles with separate SWS-style replay and REM-style schema integration; the frontend treated as a sensor layer with its own feature extraction rather than a passthrough to the planner; and RL over tool selection that actually closes the loop with long-horizon credit assignment. Each prior project nails one or two pieces — Voyager's growable skill library, MemGPT's tiered memory, Generative Agents' reflection loop — but the integrated cognitive architecture is open territory.

---

## References

- Alexander, G. E., DeLong, M. R., & Strick, P. L. (1986). Parallel organization of functionally segregated circuits linking basal ganglia and cortex. *Annual Review of Neuroscience*, 9, 357–381.
- Aston-Jones, G., & Cohen, J. D. (2005). An integrative theory of locus coeruleus–norepinephrine function: adaptive gain and optimal performance. *Annual Review of Neuroscience*, 28, 403–450.
- Botvinick, M. M., Cohen, J. D., & Carter, C. S. (2004). Conflict monitoring and anterior cingulate cortex: an update. *Trends in Cognitive Sciences*, 8(12), 539–546.
- Buckner, R. L., & DiNicola, L. M. (2019). The brain's default network: updated anatomy, physiology and evolving insights. *Nature Reviews Neuroscience*, 20, 593–608.
- Buzsáki, G. (1989). Two-stage model of memory trace formation: a role for "noisy" brain states. *Neuroscience*, 31(3), 551–570.
- Buzsáki, G. (2015). Hippocampal sharp wave-ripple: a cognitive biomarker for episodic memory and planning. *Hippocampus*, 25(10), 1073–1188.
- Cui, G. et al. (2013). Concurrent activation of striatal direct and indirect pathways during action initiation. *Nature*, 494, 238–242.
- Daw, N. D., Niv, Y., & Dayan, P. (2005). Uncertainty-based competition between prefrontal and dorsolateral striatal systems for behavioral control. *Nature Neuroscience*, 8(12), 1704–1711.
- Frank, M. J. (2005). Dynamic dopamine modulation in the basal ganglia: a neurocomputational account of cognitive deficits in medicated and nonmedicated Parkinsonism. *Journal of Cognitive Neuroscience*, 17(1), 51–72.
- Hasselmo, M. E., & McGaughy, J. (2004). High acetylcholine levels set circuit dynamics for attention and encoding and low acetylcholine levels set dynamics for consolidation. *Progress in Brain Research*, 145, 207–231.
- Hiser, J., & Koenigs, M. (2018). The multifaceted role of the ventromedial prefrontal cortex in emotion, decision making, social cognition, and psychopathology. *Biological Psychiatry*, 83(8), 638–647.
- Joo, H. R., & Frank, L. M. (2018). The hippocampal sharp wave–ripple in memory retrieval for immediate use and consolidation. *Nature Reviews Neuroscience*, 19, 744–757.
- Kandel, E. R., Schwartz, J. H., Jessell, T. M., Siegelbaum, S. A., & Hudspeth, A. J. *Principles of Neural Science* (5th ed.). McGraw-Hill, 2013. (General reference for regional anatomy and function.)
- Klinzing, J. G., Niethard, N., & Born, J. (2019). Mechanisms of systems memory consolidation during sleep. *Nature Neuroscience*, 22, 1598–1610.
- LeDoux, J. E. (1996). *The Emotional Brain*. Simon & Schuster.
- Marr, D. (1971). Simple memory: a theory for archicortex. *Philosophical Transactions of the Royal Society B*, 262, 23–81.
- Miller, E. K., & Cohen, J. D. (2001). An integrative theory of prefrontal cortex function. *Annual Review of Neuroscience*, 24, 167–202.
- Mink, J. W. (1996). The basal ganglia: focused selection and inhibition of competing motor programs. *Progress in Neurobiology*, 50(4), 381–425.
- Montague, P. R., Dayan, P., & Sejnowski, T. J. (1996). A framework for mesencephalic dopamine systems based on predictive Hebbian learning. *Journal of Neuroscience*, 16(5), 1936–1947.
- Niv, Y., Daw, N. D., Joel, D., & Dayan, P. (2007). Tonic dopamine: opportunity costs and the control of response vigor. *Psychopharmacology*, 191(3), 507–520.
- Packer, C., Wooders, S., Lin, K., Fang, V., Patil, S. G., & Gonzalez, J. E. (2023). MemGPT: towards LLMs as operating systems. arXiv:2310.08560.
- Park, J. S., O'Brien, J., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S. (2023). Generative agents: interactive simulacra of human behavior. *UIST 2023*. arXiv:2304.03442.
- Pessoa, L. (2010). Emotion and cognition and the amygdala: from "what is it?" to "what's to be done?". *Neuropsychologia*, 48(12), 3416–3429.
- Pfeiffer, B. E., & Foster, D. J. (2013). Hippocampal place-cell sequences depict future paths to remembered goals. *Nature*, 497, 74–79.
- Raichle, M. E. (2015). The brain's default mode network. *Annual Review of Neuroscience*, 38, 433–447.
- Schultz, W. (2016). Dopamine reward prediction error coding. *Dialogues in Clinical Neuroscience*, 18(1), 23–32.
- Schultz, W., Dayan, P., & Montague, P. R. (1997). A neural substrate of prediction and reward. *Science*, 275(5306), 1593–1599.
- Sherman, S. M., & Guillery, R. W. (2002). The role of the thalamus in the flow of information to the cortex. *Philosophical Transactions of the Royal Society B*, 357(1428), 1695–1708.
- Sokolov, A. A., Miall, R. C., & Ivry, R. B. (2017). The cerebellum: adaptive prediction for movement and cognition. *Trends in Cognitive Sciences*, 21(5), 313–332.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Tamietto, M., & de Gelder, B. (2010). Neural bases of the non-conscious perception of emotional signals. *Nature Reviews Neuroscience*, 11, 697–709.
- Tononi, G., & Cirelli, C. (2003). Sleep and synaptic homeostasis: a hypothesis. *Brain Research Bulletin*, 62(2), 143–150.
- Tononi, G., & Cirelli, C. (2014). Sleep and the price of plasticity: from synaptic and cellular homeostasis to memory consolidation and integration. *Neuron*, 81(1), 12–34.
- Walker, M. P. (2009). The role of sleep in cognition and emotion. *Annals of the New York Academy of Sciences*, 1156, 168–197.
- Wang, G., Xie, Y., Jiang, Y., Mandlekar, A., Xiao, C., Zhu, Y., Fan, L., & Anandkumar, A. (2023). Voyager: an open-ended embodied agent with large language models. arXiv:2305.16291.
- Wilson, R. C., Takahashi, Y. K., Schoenbaum, G., & Niv, Y. (2014). Orbitofrontal cortex as a cognitive map of task space. *Neuron*, 81(2), 267–279.
- Wolpert, D. M., Miall, R. C., & Kawato, M. (1998). Internal models in the cerebellum. *Trends in Cognitive Sciences*, 2(9), 338–347.
