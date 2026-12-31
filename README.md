# PRA-Field 0.3a — Learning how realities interact

This research experiment follows PRA-Field 0.1 (https://github.com/guntisx/PRA_TextWorld) and PRA-Garden 0.2 (https://github.com/guntisx/PRA_PiniTree/tree/main). It makes the **private realities of other agents** part of the world model. It is an exploratory prototype, not a demonstration of general theory of mind or general intelligence.

## Run

* Colab: upload `PRA_Field_0_3.ipynb`, choose Runtime → Run all. CPU; no external data, model or API. NumPy and Matplotlib only.
* Local: `pip install -r requirements.txt` then `python pra_realities.py --seeds 22 33 44 --out results`. The full scripts take roughly tens of seconds to a minute or more depending on CPU. The output includes JSON, chart and a History readout. A quick smoke run: `python pra_realities.py --seeds 11 --steps 100 --out smoke` (not the reported experiment).

## New computational operation: directed reality update

The shared physical world contains a movable resource, and each of three independent agents maintains a private estimate of its location. The true environment changes even when not observed. Agents move toward their private beliefs and may obtain information directly or through other agents. The learner receives the resource location (an external observer knows the physical world), sparse noisy movement measurements, entity IDs and a time-stamped event graph (who saw the world, who communicated with whom). It never receives simulated private beliefs, trust parameters, or the actual message payload as training labels.

Each entity has a position p_i(t), a private state b_i(t) (the modeled location of the resource in its reality), and a persistent identity code e_i. A directed event from source j into the reality of recipient i is represented as a gated relational update:

```
g_ij = sigmoid(MLP_theta(concat(e_i, e_j)))
b_i(t+1) = b_i(t) + g_ij * (b_j(t) - b_i(t))
p_i(t+1) = p_i(t) + alpha * (b_i(t+1) - p_i(t))
```

A direct world observation uses the same difference update with the physical resource location as source and a learned shared direct-observation gain. No incoming event means the belief persists unchanged. One incoming relation per recipient per time step is permitted; simultaneous senders use their states from the previous step. The motion coefficient alpha is also learned. The generalized message rule can be interpreted as learned, directed attention over realities: weights are not normalized across multiple sources, so it is not standard Transformer self-attention.

For motion measurements indexed by agent and time, minimize squared position residuals only where observed. Differentiation propagates through the physical motion, recipient beliefs and source beliefs, across the directed event graph and the entire history. The learned latent trajectories are always model inferences, not ground-truth observations. We initialize each belief to the known initial resource position (all agents witnessed it); the initial position of each agent is also provided. The dimensionality, graph topology, update form and motion decoder are inductive biases supplied by the experimenter; the semantics of arbitrary language, entity association and social interaction mechanisms are not discovered.

## Method and controls

Each seed has 24 training agents in 112 episodes (randomly regrouped triples), each of 32 steps. Shared neural parameters and training codes are learned jointly. Three-number new-agent codes are then optimized by offline replay on 24 calibration episodes involving 12 previously unseen agents in two sets of partnerships. Shared weights are frozen in calibration. The final 24 test episodes use new event streams and **no pair of agents that occurred in calibration**, checked by assertion. A separate set of 24 new episodes with previously encountered partnerships gives a comparison. Physical movement observations after initialization are not used in rollout. Test predictions are conditional on the supplied event stream through each time step; this is not unconditional prediction of which events will occur.

The simulator is deterministic given events and individual traits; movement observations have Gaussian noise and random gaps. It uses directional social updating with a private additive receiver bias, sender bias and a product compatibility factor, and a first-order movement law. We deliberately include a simple **factorized model with exactly this functional family**, but unknown parameters, as a strong baseline. Its three per-agent numbers and shared gains/bias are fitted from the same observed movements, not simulator traits. The neural MLP has greater flexibility but must discover the interaction function. A separately trained population model estimates one scalar message gate for everyone. Other controls predict action as if every agent knows actual world state, ignore messages, copy all messages, or swap an agent's trained code with another individual's code. These controls are illustrative ablations, not a claim that all conventional predictive models operate this way.

The causal probe: resource moves at event step 5, agent 0 alone witnesses it; at step 9 agent 0 may message agent 1; at step 15 agent 1 messages agent 2. Compare two worlds with identical initial positions and events except for omission of step 9. The learned model produces independent simulated branches, measures the intervention effect on agents 1 and 2, and compares to ground-truth paired simulations (evaluation only).

A second question hides whether the step-9 message occurred. Compare both candidate histories by fit to noisy, partially observed movements after the potential event. The two candidate histories are supplied; the model does not autonomously search arbitrary histories. Report balanced recovery accuracy across present and absent cases. This uses later evidence to infer history, not future forecasting. Ties count as half correct. There are 24 groups × 2 cases × 3 seeds = 144 cases (not statistically independent real-world subjects).

Seed 11 was an exploratory development run (350 training steps). Reported results use seeds 22, 33, 44 and 650 steps. This is not a preregistered independent scientific benchmark. Self-tests check gradients by finite differences, prefix causality, branch isolation and independence of rollout from later measured motions.

## Results

Means across three seeds (lower errors are better; normalized spatial units). Latent belief error uses simulator-only truth for evaluation; no latent belief supervision.

| Method | New-partner position error | Latent belief error | Previously encountered partner position error |
|---|---:|---:|---:|
| Treat all agents as knowing world truth | 0.24365 | 0.30790 | 0.24715 |
| Ignore messages | 0.08962 | 0.10725 | 0.09449 |
| Copy messages completely | 0.10171 | 0.12753 | 0.10720 |
| Population model | 0.04212 | 0.05589 | 0.04950 |
| Neural PRA, familiar | 0.02587 | 0.03396 | 0.01153 |
| Neural PRA, wrong identity | 0.06589 | 0.08206 | 0.07913 |
| Factorized model, familiar | 0.01792 | 0.02481 | 0.01307 |

| Method | Counterfactual intervention effect error | Hidden message recovery |
|---|---:|---:|
| Treat all agents as knowing world truth | 0.31711 | 50.0% |
| Ignore messages | 0.31711 | 50.0% |
| Copy messages completely | 0.69245 | 59.0% |
| Population model | 0.17296 | 89.6% |
| Neural PRA, familiar | 0.12749 | 95.1% |
| Neural PRA, wrong identity | 0.29508 | 83.3% |
| Factorized model, familiar | 0.05865 | 96.5% |

The neural model learns useful familiarity and transfers it to new partners; wrong identities harm performance. Nevertheless, the simple factorized baseline (well matched to the simulator) wins on held-out partnerships, private state estimation, and counterfactual effect. The neural model is better on previously encountered partnerships on average. This suggests that learning the individual is easier than learning the rule of interaction between new pairs. There is no evidence here of uniquely superior neural reasoning. Error can still be substantial in individual intervention examples; inspect the fixed probe in `results/results.png` rather than selecting a flattering case.

## PiniTree History and language

The event graph is a time-ordered sequence of uniquely addressed relation instances. Direct observation and communication edges can be verbalized as a linear History path. The message's estimated content is the inferred sender state, never labeled as directly observed. A receiver's estimated posterior belief is recorded separately. An omitted or hypothetical edge leads to a separate trajectory, not new evidence. This reflects the PiniTree connection (Barzdins et al., *Pini Language and PiniTree Ontology Editor: Annotation and Verbalisation for Atomised Journalism*, ESWC 2020, https://preprints.2020.eswc-conferences.org/posters_demos/paper_281.pdf ). The History output is deterministic and graph-like; it does not train a decoder-only language model or learn language semantics.

Hypothesis for the next step: an utterance could be a compressed, sequential path through the speaker's PRA. The recipient reconstructs constraints on its own persistent reality from that path. Communication then changes a reality instead of directly copying a state. Test with multi-event stories, ambiguous payloads, different contexts and agents asked to act on received text. Distinguish fluent verbalization, actual physical truth and someone's belief. Learn observation/readout operators and representation jointly rather than hard-coding the story grammar as a solution.

## Limitations

The learner observes event recipients and senders, and the world resource coordinates; the content-transfer assumption is supplied. The event schedule is generated externally, including communication—agents do not decide whether, when, or what to say. The internal belief state is a single 2D resource estimate (no uncertainty or symbolic propositions, no beliefs about other agents' beliefs, no recursive theory of mind). Stable trust is modeled by two identities. Direct perception, semantic grounding, attention to multiple simultaneous sources, autonomous communication, goal planning and learning physical interactions are absent. This is a deliberately constrained experiment in learning relations between private realities from behavior.
