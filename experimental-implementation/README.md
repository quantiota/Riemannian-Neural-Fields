# First experimental implementation of the Universal Language Manifold

**Research proposal · Structured Knowledge Accumulation (SKA) and Riemannian Neural Fields (RNF)**

Can an AI recognize a spoken sentence it has never heard by drawing on the spatial and temporal traces of speech it has already learned?

The proposed experiment begins with **Genesis 1:1–31**. Each spoken verse occupies a dedicated three-dimensional subspace of a single seven-dimensional neural medium. As the learner proceeds from verse to verse, it retains the knowledge it has accumulated. A new spoken sentence then enters the same medium without receiving a dedicated cube.

This document describes the experiment and its validation criteria. The 7D implementation and its results are future work.

## The proposed architecture

| Component | Role |
|---|---|
| Neural medium | One 7D Riemannian Neural Field |
| Learning mechanism | Forward-only Structured Knowledge Accumulation |
| Pilot corpus | The 31 spoken verses of Genesis, Chapter 1 |
| Full corpus | 31,102 verse positions, using the 66-book King James Bible as the numbering reference |
| Local learning space | One 3D cube per verse |
| Spatial memory | A continuous scalar entropy field throughout the medium |
| Temporal memory | An ordered record of learning events, trajectories and field updates |
| Acoustic memory | Links between each learning trajectory and the corresponding time intervals in the original recording |
| Recognition | Learning a previously unseen spoken prompt in the existing field |
| Expression | Retrieving recorded speech, followed by experiments with new spoken responses |

## One medium, many learning traces

A point in the medium has seven coordinates:

$$
\mathbf r=(x,y,z,u,v,w,t).
$$

The first three coordinates locate a point within a cube. Fixing the remaining four selects the cube assigned to a verse. All seven coordinates are spatial. We record learning time separately as $\tau$.

With 15 grid points per axis, the full design provides $15^4=50{,}625$ possible cube positions, each with $15^3=3{,}375$ nodes. The pilot can use a smaller grid along the four axes that locate the cubes.

At each learning instant, $H(\mathbf r,\tau)$ assigns a scalar value to every point in the medium. Finite-element interpolation extends the nodal values throughout the space between nodes. Each verse leaves a spatial trace in this shared field. The event record preserves the order in which those traces formed.

**The central design question is how learning in one cube influences learning in another.** A verse address identifies a location. Its proximity to another address has no established semantic meaning. The experiment must specify how trajectories can cross between cubes and test how strongly the choice of addresses affects the results.

## Phase 1 — Construct the field

Begin with one spoken recording of Genesis, Chapter 1. Process the verses in order, preserving the state of the medium across verse boundaries.

For each verse, record its audio interval, cube address, sequence of geodesics and changes to the entropy field. Save a checkpoint after each verse so that the effect of accumulated knowledge can be examined at different stages.

The longer-term objective is to extend the sequence from Genesis to Revelation.

## Phase 2 — Explore the field with new speech

Introduce a spoken sentence outside the biblical corpus. Let SKA update the field as the sentence unfolds and record how the geodesic evolves. The initial experiment allocates no new cube.

With identical endpoints and a fixed metric, the shortest-path problem is the same for every sentence. The experiment therefore tracks how each input changes the entropy field and how those changes influence subsequent paths.

### First validation experiment

**Does accumulated knowledge improve recognition of previously unseen speech?**

1. Prepare two copies of the same initial RNF, with identical density, initialization and routing rules. Let one learn all 31 verses. Keep the other in its initial state.
2. Present both fields with the same previously unheard sentences. Include different speakers saying the same sentence and the same speaker saying different sentences. Restore each field to its own checkpoint before every independent trial.
3. Compare the trajectories and entropy changes produced by each recording. Use the same comparison rule in both fields. Measure how often a recording's closest match is the same sentence spoken by another person.
4. Repeat with shuffled verse addresses and, separately, shuffled learning order. These controls help distinguish the effects of spatial placement and temporal sequence.

A higher matching rate in the field that learned Genesis would provide evidence that prior learning helps recognize sentences across speakers. A change in trajectory alone would show that prior learning affects routing. Semantic recognition requires further tests with paraphrases and translations.

## Phase 3 — Respond with spoken audio

Use the prompt's trajectory and entropy trace to identify related passages. Follow the stored time references to retrieve and play the corresponding audio.

For the first test, ask spoken questions whose answers are present in Genesis 1. Assess whether the retrieved passage answers the question. This tests a different ability from matching two recordings of the same sentence.

Producing an answer that has never been recorded is a further research problem. It requires a way to form a response trajectory and convert it into intelligible speech.

