# Experimental: CUDA Possibility Engine

> Status: **experimental programming**. Not part of the cross-language contract. No conformance,
> no reproducibility guarantees across devices. Intended as a research sketch that extends the
> decision lab into an agnostic knowledge-generation model.

## Attribution — this is not the author's creation

To be direct: **this engine is not the author's creation.** It is the result of the work of the
author's teachers and of the writers whose books have been placed in front of him by that course.
The author's own contribution is limited to:

1. Mapping the course's dialectic to the Monty Hall decision lab.
2. Writing the CUDA implementation plan that reproduces the shape on classical GPU hardware.

The two main debts are declared below.

### Source 1 — Saint Petersburg State University, "One-Way Quantum Computation"

The quantum-computation framework used as structural inspiration — the single qubit,
superposition of basis states, the Bloch-sphere representation, the universal single-qubit
rotation, the measurement-based (one-way) computation scheme, entanglement, quantum
teleportation and gate teleportation — is the content of the course **"One-Way Quantum
Computation"**, offered on Coursera by **Saint Petersburg State University**, taught by Sergei
Korolev, Evgenii Vashukevich and Tatiana Golubeva:

- Course page: <https://www.coursera.org/learn/one-way-quantum-computation/home/welcome>
- Module 1 slide deck used here: *Quantum Computing: Modern Principles and Models*

Juan Manuel Ramallo is **currently enrolled** in that course.

### Source 2 — David Deutsch, "The Beginning of Infinity"

The course's recommended bibliography includes **David Deutsch**, *The Beginning of Infinity:
Explanations That Transform the World* (Viking, 2011). Reading it has reshaped the way the
author understands how possibilities are formed and compared. Three ideas from Deutsch are
carried into the engine, explicitly:

1. **Reality is not a single generic stable event.** It is bound to time and to space. There
   are as many realities as there are observer-moments. The engine treats the world as a
   stream of local observations, not as a fixed scene to be uncovered.
2. **Explanations are what matter.** A revelation is informative only if the restriction under
   which it was produced can be explained. An opening with no explanation (Monty Fall) carries
   no information, even when the door is the same. This is the formal content of *constraint
   as leverage*.
3. **The hypothetical optimum is dynamic.** The lab's own *hypothetical optimum parabola* (see
   the main README and `docs/THEORY.md`) is not a fixed figure in the engine; its vertex moves
   as the host's restriction is re-estimated at every tick. The optimum is in constant motion,
   and the engine is built to follow it rather than to find it once.

The engine itself is classical. It does not realise superposition, entanglement or any quantum
speed-up. What it does realise is a classical, GPU-scale implementation of the shape Deutsch
describes and the course formalises: a sequence of observations against a population of
hypotheses, restricted by the world, reanalysed each tick.

## Figures

### Possibility Sphere (adapted from the Bloch sphere)

For two doors, the engine's state space is a classical analogue of the Bloch sphere. For `N`
doors it is the probability simplex of dimension `N - 1`. The vertices are certainty on a single
door, the barycentre is the uniform bet (equivalent to chance), and the current bet is a point
inside the simplex.

![Possibility Sphere](figures/possibility-sphere.svg)

### Snake in possibility space

Each tick: one door is opened by the world, one door is chosen by the engine, the tail grows by
one segment. The margin of correctness (bits gained) accumulates on the right.

![Snake iterations](figures/snake-iterations.svg)

## Purpose

The reference lab answers one question exactly: given a host policy and a strategy, what is the
probability of winning? The experimental CUDA engine asks a different question, continuous in
time:

> If possibilities keep branching, and the real world keeps opening doors, how fast does the
> **margin of correctness** grow, and under what constraints on the host does it grow at all?

The engine sustains a large population of bets in parallel on the GPU, lets the world open doors
against them, and after every revelation **regathers, retraces and reanalyses** the surviving
possibility space. The same computation that a human mind cannot hold is distributed across
hundreds of thousands of threads and run as a loop.

## Core concept

The engine is the computational form of a single statement:

> Possibilities are generated. The world opens a door. The comparison between bet and revelation
> produces information that belonged to neither side alone. That information closes doors and
> opens others. The loop repeats. The margin of correctness is the sum of what the loop has
> gained.

The constraint under which the door is opened is the lever. When the host is restricted by the
hidden state (classical Monty Hall), the revelation carries information and the margin grows.
When the host opens a door at random (Monty Fall), the revelation carries no information and the
margin does not grow. This is the *constraint as leverage* thesis made measurable.

## Dialectic (shared with the decision lab)

The engine uses only the vocabulary of Monty Hall. No gaming terms.

| Term | Meaning in the engine |
| --- | --- |
| Door | A branch of the possibility tree at the current step |
| Bet | The distribution of weights the engine holds over the open doors |
| Opened door | The revelation the world delivers, under its restriction |
| Change | The update of the bet after a revelation |
| Margin of correctness | The separation between the current bet and chance, measured in bits |

## Structural analogy with the one-way quantum computation model

The one-way model (course Module 1, slides on quantum computation models and gate teleportation)
prepares an entangled resource state, then drives the computation through a sequence of local
measurements. The output of each measurement sets the basis of the next. The computation is not
a chain of unitary gates applied to a fixed state; it is a chain of measurements against a state
that is consumed as it is read.

The experimental engine borrows that shape:

1. A **resource population** of candidate bets is prepared on the GPU, analogous to the
   entangled cluster.
2. The world performs an **opening** — a measurement from the engine's point of view — which
   selects which bets remain compatible with what was revealed.
3. The surviving population is **regathered** (compacted), **retraced** (each bet's history of
   revelations updated), and **reanalysed** (weights recomputed from the posterior).
4. New branches are grown from the survivors, forming the next resource population.
5. The loop continues. The output is the posterior over the hidden state and its margin.

The analogy is structural, not physical. The engine is classical. It does not realise
superposition, entanglement or any quantum speed-up.

## Possibility Sphere

The course presents the Bloch sphere as the geometric locus of all pure states of a single qubit,
parameterised by two angles. The engine uses a classical analogue: the **possibility sphere**,
which for `N` open doors is the probability simplex of dimension `N - 1`.

- The vertices are certainty on a single door.
- The barycentre is the uniform bet, equivalent to chance.
- The current bet is a point inside the simplex.
- Every opening projects the point onto a lower-dimensional face; every expansion lifts it back
  into a larger simplex.

The margin of correctness is the Kullback–Leibler divergence from the current bet to the uniform
bet, measured in bits:

```
margin(t) = H_0 - H(bet(t))
```

where `H_0 = log2(N(t))` is the entropy of the uniform bet over the current door set and
`H(bet(t))` is the Shannon entropy of the current bet.

## Kernel architecture (sketch)

Three CUDA kernels compose one tick of the loop. All arrays are device-resident; the host only
receives margins and summaries.

```
tick(bets, open_door, host_policy):
    kernel_compare(bets, open_door, host_policy)   # per-thread posterior update
    kernel_regather(bets)                           # stream compaction of surviving branches
    kernel_expand(bets)                             # grow new branches from survivors
    reduce_margin(bets)                             # single scalar, back to host
```

### `kernel_compare`

One thread per bet. Each thread reads the opened door, the host policy, and the prior weight it
holds on the hidden door. It computes the Bayes factor for its branch under the given policy
(informed, random, biased, adversarial) and writes the posterior weight back. Branches whose
posterior falls below an irreversibility floor are **not** eliminated: they are clamped to the
floor. The floor exists because a single surprising revelation must not permanently extinguish a
branch that may still be the true one.

### `kernel_regather`

Stream compaction with CUB. Branches at the floor are moved to a cold pool, branches above the
floor are compacted into a dense array. The cold pool is retained for reanalysis if later
revelations contradict the current top branches.

### `kernel_expand`

For each surviving branch, children are grown according to the rules of the current room: one
door, more doors, or fewer doors. Fan-out is bounded per branch so that total population is
capped. When the cap would be exceeded, resampling keeps the distribution unbiased.

### `reduce_margin`

A tree reduction over the population computes the Shannon entropy of the bet and returns the
margin in bits.

## Regather, retrace, reanalyse

Three verbs describe what happens after every opening, and they are the operational content of
the engine:

- **Regather.** The surviving branches are collected into a dense, contiguous array. This is
  stream compaction; it keeps the GPU's memory layout coherent and the next kernel efficient.
- **Retrace.** Each surviving branch's history is extended with the current opening. The history
  is the sequence of (bet, revelation) pairs that produced the current weight. It is the
  branch's own account of how it earned the right to still be considered.
- **Reanalyse.** The posterior of each branch is recomputed from its full history, not from the
  last step alone. This is what distinguishes the engine from a plain particle filter: every
  tick, the entire history of every branch is replayed against the current hypothesis about the
  host's restriction. A branch whose history becomes implausible under a newly plausible host
  model is down-weighted even if it survived every opening in isolation.

Retrace and reanalyse together let the engine answer a question that the decision lab cannot:
**what if the host's restriction changes over time?** The engine does not assume a fixed host; it
estimates the host's restriction from the pattern of openings and updates both the bet and the
host model in the same loop.

## Agnostic knowledge-generation model

The engine is agnostic in three senses:

1. **Domain-agnostic.** The only input is a sequence of openings and a candidate set of host
   policies. Nothing in the kernels depends on what the doors represent.
2. **Prior-agnostic.** The initial bet is uniform. Any prior can be loaded, but the engine does
   not need one.
3. **Model-agnostic.** The host policy is itself a parameter the engine infers. The engine does
   not assume classical Monty Hall; it treats *informed*, *random*, *biased* and *adversarial*
   as competing hypotheses and lets the loop decide which one the world is playing.

The output is not a single answer. It is the posterior over hidden states, the posterior over
host policies, and the margin of correctness at each tick. The margin is the measurable form of
**knowledge gained per cycle**, in bits.

## Intended experiments

- Reproduce the exact Monty Hall results of the reference lab on GPU, as a sanity check against
  `spec/scenarios.json`.
- Measure margin growth under informed, random, biased and adversarial hosts, and confirm that
  the random host produces no growth.
- Run with a host that switches policy mid-sequence and measure how quickly the engine detects
  the switch.
- Grow door counts into the thousands and measure how margin growth scales with the size of the
  possibility sphere.
- Measure wall-clock time against the Python, Java, PHP and C implementations on a single
  recurring question. The engine is not expected to be faster per-tick; it is expected to
  sustain a far larger population per tick.

## Hardware and software

- Target: NVIDIA RTX 5090 (Blackwell, SM 12.0, 32 GB VRAM). Runs on any CUDA 13-capable device
  with reduced population.
- CUDA Toolkit 13 or newer.
- CUB for stream compaction and reductions.
- Python 3.13 host side, using `cuda-python` for kernel launches and NumPy for post-processing.
- No cross-language contract. The engine lives beside `python/`, `java/`, `php/` and `c/`, not
  inside them, and does not need to produce identical JSON.

## Explicit non-goals

- The engine does not simulate a quantum computer. The Bloch sphere and one-way model are used
  as structural analogies for a classical construction.
- The engine is not part of `tools/conformance.py` or `tools/crosscheck.py`. Its outputs are not
  compared bit-for-bit against the reference.
- The engine is not optimised for the three-door game. For three doors the reference lab is
  already exact and instantaneous.

## Safety

The engine performs no network calls, writes only to its own output directory, and makes no
irreversible changes to the system. The irreversibility floor inside the posterior update is
there for the same reason: no single revelation, however surprising, is allowed to permanently
close a branch. A decision that cannot be undone is not a decision the engine is willing to make
on its own.

## Status and next steps

Planning document only. No code is committed under `cuda/` yet. The next milestone is a minimal
`cuda/` folder with:

- `kernels/compare.cu`, `kernels/regather.cu`, `kernels/expand.cu`
- `host/engine.py` that launches one tick and returns the margin
- `tests/test_against_spec.py` that reproduces the first ten scenarios of `spec/scenarios.json`

Once that milestone is reached, this document becomes the engine's reference, the CHANGELOG
records version 3.1.0-experimental, and `tools/conformance.py` gains an optional `--engine cuda`
mode that treats the reference as the oracle and the engine as the subject under test.

## References

Primary sources — the ones this engine is built on. The author does not claim authorship of
either framework.

1. **Korolev S., Vashukevich E., Golubeva T.** *One-Way Quantum Computation.* Online course
   offered by **Saint Petersburg State University** on Coursera.
   <https://www.coursera.org/learn/one-way-quantum-computation/home/welcome>.
   Module 1, *Quantum Computing: Modern Principles and Models*, is the specific source of the
   quantum-computation framework used here as structural inspiration. Juan Manuel Ramallo is
   currently enrolled in this course.
2. **Deutsch, David.** *The Beginning of Infinity: Explanations That Transform the World.*
   Viking, 2011. Given as recommended bibliography in the course above. Source of the
   observer-dependent reading of reality, the primacy of explanations over bare observations,
   and the dynamic reading of the optimum.

Further reading cited in the text.

3. Rosenthal J. S. *Monty Hall, Monty Fall, Monty Crawl.* Math Horizons, 2008.
4. Grover L. K. *A fast quantum mechanical algorithm for database search.* STOC 1996.
5. Nayak C., Simon S. H., Stern A., Freedman M., Das Sarma S. *Non-Abelian anyons and
   topological quantum computation.* Rev. Mod. Phys. 80, 1083 (2008).
6. Milne D. F., Korolkova N. V., van Loock P. *Universal quantum computation with
   continuous-variable Abelian anyons.* Phys. Rev. A 85, 052325 (2012).

## Acknowledgments

To the teachers of the Saint Petersburg State University course — Korolev, Vashukevich and
Golubeva — whose lectures make the quantum-computation framework legible; and to David Deutsch,
whose book widened the author's view of how possibilities are formed and compared. Any new
universe of possibility this engine opens over deep data analysis on CUDA is theirs first, and
the author's only in the specific act of translation.
