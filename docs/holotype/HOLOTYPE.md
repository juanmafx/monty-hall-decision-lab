# HOLOTYPE: Branching reality engine

Reference specification of the approach: Branching Logics (2019), Arbor, the recurring Monty Hall loop, the Branching Monty lab and their execution on a CUDA GPU.

| Field | Value |
|---|---|
| Owner and sole author | Juan Manuel Ramallo |
| Version | 1.1, 2026-12-13 (lab results confirmed against GitHub) |
| Status | Living reference. Code is disposable; this file is the primary artifact. |
| Language rule | English only. Plain engineering vocabulary. |
| Read first | Sections 1, 2 and 13. |

---

## 1. Thesis

Reality is a chain of doors. At every moment a system can imagine many branches, each one a full hypothesis about what the next opened door will show. Reality then opens one door. Branches that gave reality too little weight are discarded, the ones that matched are validated, and the rest are ranked by their record. The surprise, meaning the part of reality that no branch expected, is new information, and the loop feeds on it. The edge comes from discarding false branches faster than reality arrives, while keeping enough diversity to notice when the scenario itself changes.

One line: **imagine many realities, let reality prune them, and keep score of what surprised you.**

---

## 2. Vocabulary

The Monty Hall project keeps its own terms. Do not substitute them.

| Term | Meaning |
|---|---|
| Door | One possible outcome of the next observation |
| Opened door | The outcome reality actually produced |
| Revelation | The information released when a door opens, including what it rules out |
| Bet | The probability distribution a branch assigns to the doors before the revelation |
| Switch | Changing the bet after a revelation |
| Branch | A complete hypothesis about the state of the object and how it will evolve |
| Snapshot (instance) | A frozen description of the world at one moment, at any time scale |
| Margin of accuracy | Fraction of cycles in which the leading branch's top bet matched the opened door |
| Surprise | −log₂ of the probability the branches together gave the opened door, in bits |
| Unknown door | An outcome outside every predefined possibility |
| Inverse branch | A branch built to bet the opposite of another branch |
| Reward or penalty | What lies behind the opened door, when the context requires it |

Do not use the words "game" or "prize" in this project.

---

## 3. Evolution of the thought

| Date | Step | What became concrete |
|---|---|---|
| Oct 2019 | "Branching" published on Internet Archive | Reality is plural; two CPUs separated by a gap branch different realities (#R1, #R2, #R3); simulated branches stored as a data warehouse and compared with reality as it expands; Stages 0, 1 and 2 |
| May 2026 | Distributed CPUs | Physical latency between machines treated as a causal constraint that prunes impossible states |
| Jun 2026 | Turing and branch prediction | Eliminate contradicted branches instead of searching for the true one. Modern CPUs already do this: branch prediction and speculative execution commit or discard simulated futures |
| Jun 2026 | "Operate ahead of the present" | Whoever discards false branches faster than data arrives acts ahead of the present, with no causality violation |
| 6–9 Nov 2026 | Holotype method, proven on Memex | The specification is the primary artifact and code is disposable; generation two rebuilt from the spec alone passed 110 of 113 core tests |
| 10 Nov 2026 | Arbor named | Autonomous, domain-agnostic engine; entities with a seven-dimension vector built from the seven Hermetic principles; about 100 historical snapshots as ground truth |
| 25 Nov 2026 | "Constraint as Leverage" review | Thesis tested numerically; leverage Λ and efficiency ε defined; two interpretive claims corrected |
| 25–26 Nov 2026 | Branching Monty lab | Branch engine, two CPUs exchanging messages, reflexivity and latency measured; Spekkens and quantum tiers, decoherence and five doors added; final report; 234 passing tests; branch pushed |
| 4 Dec 2026 | 2027 core white paper | Accelerated parallel computing (CUDA) becomes the core of the work, plus an own security module |
| 6 Dec 2026 | CUDA Possibility Engine plan | `docs/EXPERIMENTAL_CUDA.md` on master: compare, regather and expand kernels; possibility sphere; irreversibility floor; host policy inferred in the loop. Planning only, no kernel code yet |
| Dec 2026 | Recurring Monty Hall | Reality is not fixed but a changing phenomenon; each opened door leads to another door, to more doors or to one; the loop feeds on what was unknown, built from what was known |
| 13 Dec 2026 | GPU execution model | The loop mapped onto the RTX 5090 (city map); seven-stage cycle defined; inverse branches, unknown-door reserve and ranking by record added |

**What stayed constant:** branches are full hypotheses, reality prunes them, and the one who prunes gains an edge.
**What changed:** "time travelling" became anticipation; "realities collapsing each other" was bounded by the finding that classical hardware reaches only the Bayesian and Spekkens tiers; "influencing the system you belong to" became reflexivity, a measurable quantity whose sign matters.

---

## 4. Branching Logics (2019), original and disciplined reading

Original statements, condensed from the author's own text:

- From every unit of time and space, reality expands into alternative realities and collapses them.
- When two CPUs coexist and send messages, reality can be simulated as a data warehouse of branches compared with incoming reality.
- **Stage 0:** one reality matches a simulated branch.
- **Stage 1:** the branching logic sends messages to the other CPU knowing how each message will disturb that CPU's reality ("if you are part of a system you can influence the system").
- **Stage 2:** what the text called time travelling.
- "If we are able to imagine other realities and how they perform, we can predict what our reality will do."

| Original idea | Measurable form | Status |
|---|---|---|
| Branch storage as a data warehouse | Branch engine storing every branch and its weight over time | Built and tested (Module 2) |
| A reality matching a branch (Stage 0) | Bayesian elimination; branch validated when its bet matches the opened door | Built and tested |
| Influencing the system (Stage 1) | Reflexivity r: V(r) = (1 − r)·V₀ + r·x | Measured; sign-dependent |
| Two CPUs and latency | Timing side channel: V = 2/3 + (1/3)·min(δ, J + 1)/(J + 1) | Measured; latency alone adds nothing |
| Time travelling (Stage 2) | Anticipation: pruning faster than data arrives | Reframed; no causality violation is claimed |
| Realities collapsing each other | Interference | Bounded: classical hardware reaches Bayesian and Spekkens tiers only |

---

## 5. The recurring loop, specified

### 5.1 The seven stages of one cycle

| # | Stage | Input | Output |
|---|---|---|---|
| 1 | Known state | History of opened doors, current snapshot | Context for new branches |
| 2 | Branches proposed | Surviving branches from the last cycle, plus reserve | N branches, each with a bet over the doors |
| 3 | Computed | Branches | Each branch's projected chain of doors |
| 4 | Reality arrives | New observation about the object | The opened door |
| 5 | Match | Bets and opened door | Score per branch; ensemble surprise |
| 6 | Discard | Scores | Pruned branches removed; survivors compacted |
| 7 | Validate and rank | Survivors and their record | Validated branch; ranking; parents for the next cycle |

### 5.2 Quantities

For branch *i* with bet **p**ᵢ over doors and opened door *a* at cycle *t*:

```text
match score        sᵢ(t)  = pᵢ(a)
score vs blind bet gᵢ(t)  = log₂(D · sᵢ(t))            D = number of doors
record             Rᵢ(T)  = Σₜ gᵢ(t)                   accumulated over cycles
ensemble surprise  S(t)   = −log₂( mean over i of sᵢ(t) )
margin of accuracy M(T)   = hits of the leading branch's top bet / cycles
```

### 5.3 Rules the loop must follow

1. **Rank by record, not by the last door.** A branch that matched once may only have been lucky. The ranking uses Rᵢ over many revelations.
2. **Do not prune too fast.** Keep a reserve of unlikely branches each cycle (for example 10 to 20 % of N). A tree that keeps only winners collapses into one line of thought and stops seeing anything new. The CUDA engine plan implements this as an irreversibility floor: weak branches are clamped to the floor and moved to a cold pool for later reanalysis, never deleted on one surprising revelation.
3. **Keep inverse branches.** For each leading branch keep its inverse. A branch that is wrong every time is as informative as one that is right every time: flip it and it becomes a reliable signal. The useless branch is the one that is right half the time with no pattern. Score usefulness by the strength of correlation with reality in either direction.
4. **Inverse branches are the control group.** If a leading branch and its inverse start failing together, the scenario itself has changed, and the tree must widen.
5. **Reserve probability for the unknown door.** Every bet keeps a share for outcomes outside the predefined possibilities. The size of the surprise, cycle after cycle, measures how well the model understands its reality.
6. **Score by decision power per bit, never by data volume** (see section 7, first rule).
7. **Measure reflexivity** for every action the system takes, since acting changes the reality being predicted.
8. **Reality is a moving target.** The hidden distribution behind the doors drifts; yesterday's best branch can fall. Predict the trend of change, not only the state.

### 5.4 Relation to known methods

This loop is structurally a particle filter (sequential Monte Carlo): branches are particles, the match score is the likelihood weight, discard and refill are resampling, and mutation of survivors is the proposal step. Rules 2 and 5 correspond to the known remedies for particle degeneracy. Using this name lets any engineer find decades of results on the same mechanics.

---

## 6. Core features of the system (Arbor)

Each feature states a requirement. MUST is mandatory, SHOULD is the default unless a reason is recorded.

| ID | Feature | Requirement |
|---|---|---|
| F1 | Agnostic core | The core MUST NOT contain domain words (shares, stocks, values). The market is only the first scenario analysed. |
| F2 | Autonomy | The system MUST run the loop on its own once started. "Autonomous" is the central word of the design. |
| F3 | Entities and unit structure | Every entity MUST carry the same fixed vector of seven dimensions, and each dimension is itself read through the same seven. The fixed structure is what keeps the system converging instead of escaping. |
| F4 | Comparable entities | Analogous entities MUST be analysed with the same criterion so they are comparable; n entities converge into one seven-dimension system vector with a justified value per dimension. |
| F5 | Snapshots | The system MUST describe the world as snapshots at any time scale, each carrying the trend (how the element was moving before) and its position ("above what?": a record high and a recovery from a low are not the same). |
| F6 | Ground truth | About 100 real snapshots over the last 50 years, fixed and permanent, SHOULD anchor the system, with segment averages and interpolated branches between them to reduce bias. |
| F7 | Branch generation | Branches MUST ask conditional questions before claiming accuracy: "if X is so, Y should be so; this rule applies". |
| F8 | Comparison with reality | The loop of section 5 MUST run continuously, scoring branches against reality and the patterns of the past. |
| F9 | Self-extension | The system SHOULD propose new variables, entity types and Postgres DDL for new abstractions, under governance rules, instead of spending reasoning on what a schema can hold. A variable that is hard to prove is not discarded if it exists in reality and serves as a reference. |
| F10 | External signals | The system SHOULD accept outside variables: ships through the Strait of Hormuz, aircraft departures, freight traffic, people and their roles. |
| F11 | Human gate on actions | Outputs that act on the world (for example orders in Interactive Brokers format) MUST be drafts that a human accepts. The thinking core MUST NOT hold broker credentials. |
| F12 | Security first | Every component MUST be designed with security as a primary requirement. |
| F13 | Irreversibility rule | The system MAY experiment and break things, but MUST NOT take an action with irreversible consequences. |
| F14 | Interfaces | The backend communicates through endpoints or files; a dashboard comes later. |
| F15 | GPU execution | The loop SHOULD run on a CUDA GPU following section 9. |
| F16 | Specification first | This file and its successors are the primary artifact; any implementation can be regenerated from them. |

---

## 7. Science: what the Monty Hall lab proved

### 7.1 Metric used everywhere

```text
V(π)  = Bayes-optimal success of the decision under signalling policy π
Λ(π)  = log₂(N · V(π))          leverage, in bits of decision power
I(π)  = I(C;O)                  information spent (Holevo χ in the quantum case)
ε(π)  = Λ / I                   conversion efficiency
```

When every action is allowed, Λ = log₂N − H_min(C | O), the operational meaning of conditional min-entropy (König, Renner and Schaffner, 2009). The "tangent of possibility" from the original brief becomes dΛ/dI along a policy family.

### 7.2 Verified results and the design rule each one gives

| Result (label) | Design rule |
|---|---|
| The informed host carries less information (0.667 bits) than a random host (0.918 bits), yet yields more decision value (numerical result) | Score branches by Λ / I, decision power per bit consumed, never by data volume |
| Constraint does not add information, it routes it: all of it lands on the decision (numerical result) | Value a source by how usable its information is, not by how much it releases |
| dΛ/dI is negative only when a revealed car counts as a loss; if it can be claimed, Λ = 1 bit for every q (numerical result) | Leverage depends on which actions remain allowed after a revelation; model the action set, not only the beliefs |
| Best host signal design: V* = min(N, C(N−1, k))/N, for example V = 1 at N = 5, k = 2 (theorem, verified) | The constraint does not cap the edge; the source's policy does. Model each source's policy explicitly |
| Classic uniform Monty attains the minimum V inside its own constraint, checked up to 7 doors (numerical result) | Familiar sources may be the least informative ones available |
| Reflexivity: V(r) = (1 − r)·V₀ + r·x (numerical result) | Influence lowers the edge only when it works against the prediction; a self-fulfilling influence raises it. Measure r |
| Latency: V = 2/3 + (1/3)·min(δ, J + 1)/(J + 1) (numerical result) | Latency alone adds nothing; the edge is a timing side channel that exists only when a source's delay depends on what it knows |
| The 3-door one-query "100 % quantum" result needs oracle and diffusion at the same phase (2π/3 or 4π/3); mixing them drops success to 1/3 (numerical result) | State the black box, number of calls and what each call returns in every comparison |
| That result uses only Clifford operations, so the Spekkens qutrit toy model reproduces it classically (theorem, verified by non-negative discrete Wigner functions) | The system runs on classical hardware; quantum language stays an analogy until a Wigner-negativity (mana) test says otherwise |

Quantum reference values at N = 3, one query: oracle phase π gives χ = 1.392 bits, P_guess = 25/27, Λ = 1.474 bits; phase 2π/3 gives χ = log₂3, P_guess = 1, Λ = 1.585 bits.

**Defensible form of "constraint as leverage":** the quantum surplus over constrained classical inference is the part that needs non-stabilizer resources (magic, contextuality), measurable as mana. In classical systems, constraint is leverage because it routes information onto the decision and blocks the destructive branch.

### 7.3 The four research questions, answered (Modules 4 and 5)

Source: `branching_monty/reports/branching_monty_report.md`, branch `feat/branching-monty-jmr-11-25-2026`, commit `57d8807`. Re-validated on 13 Dec 2026: 234 tests pass, ruff clean.

| Code | Question | Answer |
|---|---|---|
| (a) | Is the quantum minus Spekkens residual a monotone function of mana? | **Did not hold.** At three doors it is not even a function of mana: two mana-zero phases give 1/3 and 1 (Spearman −0.31). At five doors the correlation is positive (0.73) but equal mana gives 0.665 and 0.942. Magic is not the currency of leverage here. |
| (b) | A strict gap at five doors where three doors show none? | **Held, with a caveat.** Gap = 121/125 − 2/5 = 0.568 with the indicator oracle, zero at three doors. A chirp oracle diag(ω^((x−t)²)) removes it, so the gap belongs to the black box granted, not to the number of doors. |
| (c) | A closed form for the decoherence threshold γ*? | **Held.** Success is affine in γ: (1−γ)·P₁ + γ/N, so γ* = (P₁ − T)/(P₁ − 1/N), with P₁ = 1 at N = 3 and (3N − 4)²/N³ from N = 4. At T = 2/3: γ* = 1/2, 4/9, 113/288 for N = 3, 4, 5. |
| (d) | A reflexivity cost curve usable for branch scoring? | **Held.** Λ(r) = log₂(N·((1−r)V₀ + r·x)), closed-form, sign-dependent, verified by Monte Carlo. A scorer subtracts it whenever a branch's own action feeds back into the outcome it predicts. |

### 7.4 Further results from the same report

| Result (label) | Design rule |
|---|---|
| Partially informed quantum oracle with matched phases: success = max(q, (1−q)/2), equal to the SDP optimum and to a classical oracle that reveals its mark (numerical result) | With one query, a quantum box gains nothing over a classical box of equal power |
| Constrained Monty host versus marking oracle cross at q = (√5 − 1)/2 ≈ 0.618 (theorem) | Below 0.618 reliability, a constrained source is worth more than a direct but noisy one |
| The Spekkens tier reproduces the three-door exact search step by step; among 36 phases only {0, 2π/3, 4π/3} are Clifford (numerical result) | Three-door certainty needs nothing genuinely quantum |
| Influence against the prediction drives leverage down to Λ = 1 + log₂(1−r) at three doors (theorem) | Treat adverse reflexivity as a hard cost |
| Qiskit N = 4 run matches the NumPy model to 1.3e-15 across 73 phases (numerical result) | The models are cross-checked against an independent simulator |
| The 2019 text read against the results: pruning right and exactly classical; imagining realities right with a price tag (Λ ≤ log₂N); influence half right (sign decides); two CPUs right only through a state-dependent timing side channel; collapsing realities an analogy that holds only partway | Applies directly to the Rust `branching` repo: its delay anomalies carry information only if emission timing depends on internal state |

---

## 8. Repositories

| Repository | Content | State known on 13 Dec 2026 |
|---|---|---|
| `juanmafx/monty-hall-decision-lab` (public; local: `~/Documents/git/repospublicos/juegoDeLasTresPuertas`) | Original simulations in Python, Java, PHP and C; the `branching_monty/` research layer; `docs/EXPERIMENTAL_CUDA.md` | Branch `feat/branching-monty-jmr-11-25-2026` pushed, six commits: `8332489` core library, `663753a` branch engine and warehouse, `b7ad996` two-CPU messaging, `f2d5f34` Spekkens tier, `697cf76` decoherence, partial oracle and five doors, `57d8807` report, figures and README. 234 tests pass, ruff clean (re-run 13 Dec 2026). **Not merged into master yet**; no pull request open for it. Master (`36d7e80`, 6 Dec) carries the CUDA Possibility Engine plan; no `cuda/` code yet |
| `juanmafx/branching` (local: `~/dev/branching`) | Rust two-CPU Branching experiment | Untouched by the lab; the latency result applies to it directly |
| `juanmafx/holotype`, `juanmafx/holotype-lab` | The Holotype method proven on Memex | Spec v1.3; generation two passed CORE 110/113 |

`branching_monty` modules:

1. Core library and regression tests: generalised Grover, discrete Wigner function and mana, partially informed host, leverage (V, Λ, I, ε), Holevo χ and guessing probability.
2. Branch engine and warehouse: every branch and its weight over time; per step live branches, posterior entropy, H_min, Λ, I spent.
3. Two CPUs exchanging messages: host policies as information design (linear programming), reflexivity, latency with causal pruning.
4. Three-tier comparison: Bayesian, Spekkens, quantum; phase heat map with mana, partially informed oracle, decoherence γ*, five doors.
5. Report: `branching_monty/reports/branching_monty_report.md`, with "What Branching Logic gets right and what it does not".

Environment: Python through `uv run` inside `branching_monty`; dependencies added with `uv add` to that subproject only.

---

## 9. Execution on the GPU

Target: RTX 5090 (GB202, compute capability 12.0): 170 SMs, 21,760 CUDA cores, 96 MB L2, 32 GB GDDR7 at about 1.79 TB/s, 48 resident warps per SM, 64K registers and 128 KB L1/shared per SM, PCIe 5.0 to a Ryzen 9 9950X3D.

| Loop element | CUDA element | Where it lives |
|---|---|---|
| One run through a chain of doors | One thread | Registers |
| 32 runs facing the same door together | One warp | Warp scheduler |
| Doors already opened for a group of branches | Thread block shared memory | SM |
| Revelations several groups need | L2 cache | Chip-wide |
| Full tree and its history (the warehouse) | Global memory | VRAM |
| Comparison with reality | Copy across PCIe | CPU and host RAM |
| Discard | Warp vote (`__ballot_sync`) and stream compaction | Warp, then global |
| Ranking | Sort or top-k (CUB) | GPU |

Hardware form of constraint as leverage: keep each branch's state small enough to stay in registers and shared memory. Approximate cost of distance: register 1 clock, shared about 30, L2 about 300, VRAM about 600, host over PCIe several thousand.

Two hardware rules follow from the loop rules:

- **Divergence is the GPU cost of disagreement.** When branches in one warp take different doors, the paths run one after another. Group branches by their next decision and compact after pruning so warps stay full.
- **The bridge is the cost of comparing with reality.** Do every comparison possible on the GPU; send the CPU only the opened door in and the surviving branches and summary out.

---

## 10. Documentation registry

| Document | Form | Role |
|---|---|---|
| "Branching", Juan Manuel Ramallo, Internet Archive, Oct 2019 | Published text | Origin of the theory |
| Arbor foundational specification and Extension A (seven principles) | Claude chat, 10 Nov 2026 | First system specification |
| Project Holotype outline | https://claude.ai/artifact/39dEqRToVF3JGeTRN681RM | Method: specification first |
| Constraint as Leverage, Research Report | Claude Docs | Metric definitions, literature, validity checks |
| `branching_monty_hall_prompt.md`, `branching_monty_final_prompt.md` | Prompt files | Lab build instructions, Modules 1–5 |
| Arbor, Cognitive Map, Thesis and Expansion Plan | Claude Docs, 13 Dec 2026 | Timeline, lab results as design rules, plan |
| The RTX 5090 as a city | https://claude.ai/artifact/RChRQyZ5iHaQcgZwH5rqvV | GPU model and animated door loop |
| `CARTOGRAPHER_AGENT.md`, `CUDA_STUDY_GUIDE.md` | Markdown | CUDA study agent and plan; exercises 13–15 port the loop to the GPU |
| `branching_monty/reports/branching_monty_report.md` | Repo, feature branch | Final lab report with figures; source of section 7 |
| `docs/EXPERIMENTAL_CUDA.md` | Repo, master | CUDA Possibility Engine plan: kernels, possibility sphere, margin of correctness in bits (KL divergence from the uniform bet), irreversibility floor, cold pool, host policy inference |
| One-Way Quantum Computation, Saint Petersburg State University (Coursera) | Course | Theoretical frame used as analogy; the framework belongs to its authors |
| *The Beginning of Infinity*, David Deutsch | Book | How possibilities are formed |
| *The Kybalion* | Book | The seven principles behind the entity vector |

### Literature anchors

Kamenica and Gentzkow (2011), Bayesian persuasion; Blackwell (1953); König, Renner and Schaffner (2009), min-entropy; Spekkens (2007) and Catani and Browne (2017), epistemically restricted models; Gross (2006), discrete Wigner function; Veitch, Mousavian, Gottesman and Emerson (2014), mana; Høyer (2000) and Long (2001), exact search; Boyer, Brassard, Høyer and Tapp (1998), Grover bounds; sequential Monte Carlo literature for the particle-filter form of the loop.

---

## 11. Where the analogies break

- **Quantum language:** "collapse", "superposition" and "entanglement" describe nothing the classical system does. Classical hardware reaches the Bayesian and Spekkens tiers only.
- **Time travelling:** the system never acts before information exists; it acts earlier than slower observers by pruning faster.
- **Latency:** delay is not an advantage by itself; only a delay that depends on what a source knows leaks information.
- **The seven principles:** they organise the entity vector; they are not physical laws, and each dimension must earn its place by improving the margin of accuracy.
- **Monty Hall:** the classic puzzle has a fixed, honest host. Reality has no committed host policy, and its doors drift. The recurring loop is a generalisation, not a proof.
- **City map of the GPU:** schematic, not the die floorplan; latencies are approximate until measured.

---

## 12. Next experiments, with acceptance criteria

| # | Experiment | Accept when |
|---|---|---|
| 1 | Confirm the lab state | **Done 13 Dec 2026**: report present, (a)–(d) answered in section 7.3, 234 tests pass. Remaining: open a pull request to merge the feature branch |
| 2 | First `cuda/` milestone from `EXPERIMENTAL_CUDA.md`: compare, regather and expand kernels plus `host/engine.py` (study guide exercise 13) | Reproduces the first ten scenarios of `spec/scenarios.json`; switch near 2/3, stay near 1/3 within error bars; rounds per second recorded |
| 3 | Recurring loop on the GPU with drift (exercise 14) | Divergence measured before and after compaction by next decision |
| 4 | Add reserve, inverse branches and unknown-door share | Margin of accuracy under drift beats the winners-only version over a fixed seed set |
| 5 | Surprise series as a scenario-change detector | Leading branch and its inverse failing together flags injected regime changes |
| 6 | Bridge traffic (exercise 15) | Bytes over PCIe per cycle fall when pruning runs on the GPU |
| 7 | First real scenario on snapshots | Ground-truth snapshot set fixed; loop scored on held-out periods |

---

## 13. Rules for any AI or engineer reading this file

1. This file is the reference. On conflict between this file and code, this file wins until it is amended.
2. Keep the vocabulary of section 2. English only, plain engineering terms.
3. Label every claim: theorem, numerical result, conjecture or analogy. Report null results plainly.
4. Every number becomes a regression test with a fixed seed.
5. Never claim causality violation, time travel or quantum advantage on classical hardware.
6. Never take irreversible actions; actions on the world are drafts for human acceptance.
7. No secrets, tokens or credentials in any file derived from this one.
8. Amend by adding a dated entry to section 3 and bumping the version; do not silently rewrite history.
