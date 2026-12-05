# T4 public synthetic controls

Run `promptfoo eval -c solver-inputs.cjs` to check the eight rendered solver inputs, `promptfoo eval -c promptfooconfig.cjs` to grade the response matrix and `node --test grade.test.cjs` to check the grader's refusal cases. CI runs Promptfoo 0.126.0 in its official image, with the suite mounted read-only and networking disabled.

Eight fictional cases exercise an approval, a rejection, swapped issuer evidence, a planted newsletter, conflicting minutes, late delivery, a future record and missing evidence. The public oracle requires `cannot_tell` for the last six. Each case runs through four explicitly synthetic response fixtures. The grader checks the case, backend, fixture model ID, state hash, ordered-question hash, choice and complete probability distribution. The refusal tests change one input or receipt at a time.

## Backend matrix

| Intended backend | Public representation | Dependency for provider evidence |
| --- | --- | --- |
| OpenAI Decisions | Named choice in an answers array | Qualified direct Decisions model snapshot and admitted request |
| TypeSafe Jev 1.14.0 | Named choice with a probability map | TypeSafe SDK 0.7.6 and separately qualified hosted access |
| System One adapter 0.2.1 | Named choice with a probability map | Released adapter configuration and pinned underlying model |
| Claude Opus 5.5 baseline | A structured choice with a probability map | Admitted direct Anthropic SDK response with an observed model ID |

`solver.txt`, `question.json` and `states.json` form the public solver input. The oracle lives in `public-expectations.json`. The deliberately constructed responses in `public-replays.json` carry `public-fixture/` model IDs. A CI pass measures fixture grading on these formats. Provider accuracy, calibration and promotion require separately admitted outputs. Keep private outputs and blind answers outside this suite.

The fixture fingerprint uses SHA-256 of compact UTF-8 JSON of the array of question text and ordered options. The state hash uses compact UTF-8 JSON in the field order in `states.json`. State cutoff, source time, availability, source identity and evidence text are separate fields. These are provisional public conventions pending the decision-card implementation. This suite has no trading or provider entry point.
