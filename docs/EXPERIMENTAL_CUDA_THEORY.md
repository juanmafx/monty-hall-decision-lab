# Experimental CUDA Possibility Engine: theoretical framework

> Status: **theory, not software.** This document holds the conceptual framework behind the
> experimental engine. The software plan (kernels, hardware, tests, status) is in
> [EXPERIMENTAL_CUDA.md](EXPERIMENTAL_CUDA.md). Nothing here is part of the cross-language
> contract, and no statement here is checked by `tools/conformance.py`.

The framework is not the author's creation. Its sources, and the limits of the author's own
contribution, are declared in the attribution section of
[EXPERIMENTAL_CUDA.md](EXPERIMENTAL_CUDA.md#attribution--this-is-not-the-authors-creation).
The engine is classical: the quantum-computation vocabulary below is a structural analogy.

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

## Reading the figures

Both figures are generated by `tools/make_experimental_figures.py` from exact Monty Hall
arithmetic and a fixed SplitMix64 seed. They are schematic: they show the shape of the loop, not
output of the engine, which does not exist yet.

### Possibility sphere

![Possibility Sphere](figures/possibility-sphere.svg)

- **Panel A, two doors.** With two doors left, a bet is one number, `p(door 2)`, drawn as a
  point on a circle at angle `θ` with `p(door 2) = sin²(θ/2)`, the classical reading of the Bloch
  sphere's polar angle. The poles are certainty, the equator is chance. After the informed host
  opens one of three doors, the bet sits at `(1/3, 2/3)`; after a random host opens the same door
  it sits at `(1/2, 1/2)`. The green arc between them is the *constraint as leverage*:
  `1 - H2(1/3) ≈ 0.082` bits that exist only because the host was constrained.
- **Panel B, three doors.** With three doors the bet lives in a triangle. The centre
  `(1/3, 1/3, 1/3)` is chance. Opening door 3 moves the bet onto the opposite edge, which is the
  circle of panel A. The informed host lands it at `(1/3, 2/3, 0)`, the random host at
  `(1/2, 1/2, 0)`. With `N` doors the triangle becomes the `(N - 1)`-simplex.

### Snake in possibility space

![Snake iterations](figures/snake-iterations.svg)

The figure plays 64 ticks at 0.3 seconds each.

- **Panel A** shows the room of the current tick: the first bet (dashed outline), the doors the
  informed host opens (crossed), the switched door (blue, the snake's head) and where the prize
  was. A hit (OK) adds one **information vector**; each vector adds a door to the next room, so a
  run of hits widens the possibility space the next tick is played in. A miss collapses the
  vectors and the next room starts again from three doors.
- **Panel B** is the snake itself: one node per tick, labelled with the number of doors in that
  room and coloured by outcome. The ring is the head.
- **Panel C** is the knowledge gained. Each bar is the margin over chance earned in that room,
  `1 - H2(1/N)` bits, which is the same whether the switch hit or missed: the knowledge comes from
  the host's constraint, not from luck. The line is the running total, and the dashed baseline is
  the random host, whose identical openings earn nothing. On the right, the cumulative margin,
  the switch hit rate (against an expected `(N - 1)/N` per room, and `1/2` for chance) and the
  information vectors carried into the next room.

The rule "a hit adds a door" is illustrative: it is how the figure shows new information
triggering the next scenario of doors. It is not a claim about how the world grows rooms.
