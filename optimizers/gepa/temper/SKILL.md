---
name: gepa-reflection
description: Propose GEPA prompt or harness changes from training traces.
---

Use the supplied training evidence, the role input's write set, the target's
advertised `candidate_protocol` (when present), and the optimizer's configured
`proposer_guidance`.

Submit a single `prompt_patch` or an authorized `harness_patch` matching the
output contract. Respect every structural requirement in `candidate_protocol`,
apply the reflection strategy in `proposer_guidance`, and use only training
evidence supplied to the turn.
