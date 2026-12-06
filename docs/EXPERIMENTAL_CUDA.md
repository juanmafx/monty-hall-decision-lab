# Experimental: CUDA Possibility Engine

> Status: **experimental programming**. Not part of the cross-language contract. No conformance,
> no reproducibility guarantees across devices. Intended as a research sketch that extends the
> decision lab into an agnostic knowledge-generation model.

This is the software plan. The conceptual framework (constraint as leverage, the possibility
sphere, the analogy with one-way quantum computation, the agnostic knowledge-generation model)
is in [EXPERIMENTAL_CUDA_THEORY.md](EXPERIMENTAL_CUDA_THEORY.md).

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

## What the program computes

Input: a sequence of openings and a set of candidate host policies (informed, random, biased,
adversarial). Output, per tick: the posterior over hidden doors, the posterior over host
policies, and the margin of correctness in bits,

```
margin(t) = log2(N(t)) - H(bet(t))
```

where `N(t)` is the number of doors still open and `H` is the Shannon entropy of the bet. The
derivation and interpretation are in the theory document.

## Figures

Both figures are schematic and generated, not drawn by hand:

```
python3 -I tools/make_experimental_figures.py          # writes docs/figures/
python3 -I tools/make_experimental_figures.py --check  # fails if the committed files differ
```

- `docs/figures/possibility-sphere.svg`: where the bet sits before and after a door opens, for
  two doors (circle) and three doors (triangle).
- `docs/figures/snake-iterations.svg`: 64 ticks of the loop, with the room of each tick, the
  snake path, and the knowledge gained per tick and in total.

How to read them is explained in
[EXPERIMENTAL_CUDA_THEORY.md](EXPERIMENTAL_CUDA_THEORY.md#reading-the-figures).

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
