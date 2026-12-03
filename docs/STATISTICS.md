# Statistical Definitions

Each paired comparison uses the same ten seeds 10,20,...,100. Directions are
specified by `contrast` and the original comparison identifier. Positive
differences do not always favor the same method; interpret the named contrast.

For paired differences d, the corrected standard error is
`sqrt(1/10 + 1/8) * sample_sd(d) = sqrt(.225) * sample_sd(d)`.
Individual 95% intervals use the t distribution with 9 degrees of freedom.
Zero-variance contrasts retain raw p=1 and an undefined interval.

The complete original adjustment families are Holm184, Holm100, Holm40,
Holm16, Holm64, Holm138 and Holm90. They address different analyses; they are
not a single global family. All632 comparisons, including unfavorable ones,
are retained. An individual interval excluding zero can coexist with an
adjusted p above .05 because the interval is not simultaneous.

The restricted-search family includes four contrasts for every one of 16 cells:
baseline9 minus conditioned9, conditioned9 minus full180, independently tuned
Risk-only minus full180, and independently tuned Risk-only minus conditioned9.
Fixing lambda=.5 limits candidate count, not model capacity or computation.

Risk-only comparisons distinguish the independently tuned competitor from the
inherited-setting component ablation. Shared Soft Gate contexts do not become
independent repetitions. Random costs are averaged within seed before inference.

The ten holdouts overlap. HMEQ Random/Shuffled follow-up comparisons reuse
previously examined data and remain exploratory. Geometry correlations are
descriptive associations across these overlapping splits. Matched shuffled
Gram matrices in that original geometry-only analysis have no classifier-cost
outcomes.

## Exact-Selection Revision

The exact revision keeps a new primary family `ExactPrimary_Holm176`:
80 information-utility contrasts and 96 incremental-fusion/standalone-reference
contrasts, all corrected together. Its new `ExactSensitivity_Holm100` groups
48 restricted-search, 32 alternate-teacher and 20 bandwidth contrasts. It is
not the earlier professor-follow-up Holm100 family despite sharing its size.
All 276 new contrasts are also jointly adjusted, and a historical sensitivity
combines 592 archived cost contrasts, 16 matched-teacher, 32 native-RBF,
20 earlier restricted-bandwidth and the 276 new contrasts into Holm936.

The new matched geometry is linked to separately trained classifiers with
the same C/lambda/geometry. Those classifier costs are distinct from a
geometry-only calculation and from independently tuned shuffled classifiers.
Three Shuffled/Random repetitions on HMEQ/Taiwan are averaged inside each
split, not treated as 30 independent observations. The full raw-data run
computes all new 276 contrasts; partial/smoke runs do not emit corrected p-values.
