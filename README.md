# Raisin Audit

Can a classifier flag enough bad labels to make a smaller training set more
useful? This CPU-only study follows individual rows from a binary CSV through
simulated annotation errors, training subset selection and held-out evaluation.

[Read the worked report](example/report.md) · [Inspect the replay manifest](example/manifest.json) · [Review sources and permissions](SOURCES.md)

## Result on 900 raisins

The model distinguishes Besni (1) from Kecimen (0) using seven image-derived
measurements. After flipping 108 of 540 training labels, ranking retained 37
flips in 432 rows. A class-matched random subset retained 80. On 180 untouched
test rows, ranking yielded a Brier score of **0.1253** against **0.1460** for
random. Brier is mean squared probability error, so lower is better.

The paired 95% interval for the difference spans **−0.0449 to +0.0040**.
The observed gain could be sampling variation. Ranking also lost on two of
four area slices. In the slice with 51 examples it made fewer classification
errors yet had higher Brier loss. Review the probabilities for R784 and R559
before trusting its most confident calls. Model disagreement can reflect a
difficult but valid case.

## Run or replay

Tested on Linux with Python 3.12.14 and the versions in `requirements.txt`.
Use an environment with the pinned packages installed. Installation, if
needed, is `python3 -m pip install -r requirements.txt`. Runs are offline,
single-worker and require neither credentials nor pretrained weights.

```sh
python3 -m unittest -v
python3 -m raisin verify example
python3 -m raisin run runs/default
python3 -m raisin verify runs/default
python3 -m raisin run runs/control --noise 0
```

Each run requires a fresh directory. It prints and saves a Markdown report
and writes a JSON manifest with input and source hashes, versions, split IDs,
observed labels, flip IDs, fold assignments, ranking scores, validation curves,
subset membership, held-out probabilities, case details and feature distances.
Verification retrains and compares both files byte for byte. Different numerical
libraries or platforms can change floating-point results. Replay requires the
original CSV bytes and code. It checks reproducibility, not authenticity.

## Protocol

1. Validate and stratify once by reference class into 60% training, 20%
   validation and 20% test (seed 42). Input order affects membership.
   The bundled source is checked against its recorded SHA-256.
2. Within each reference training class, flip the requested percentage of
   labels, rounding down. The default is 20%. The intervention key and clean
   references stay outside selection. Validation and test labels remain clean.
3. Fit standardized logistic regression on four of five stratified training
   folds at a time. Score each excluded row by the probability assigned to
   its observed label. Fit each scaler on the corresponding fitting rows.
4. Order the pool by descending agreement with seeded tie breaking. Also
   create one independent uniform random order. Within each observed class,
   take nested prefixes of 50%, 65%, 80% and 95%, rounding down. Choose the
   smallest validation Brier score for the ranked strategy, breaking ties
   toward fewer rows. Random uses the same budget and observed class counts.
   This compares filtering at equal retained size. Both start with a fully
   labeled pool and ranking costs extra fits. Random receives no separate
   budget optimization.
5. Refit on the selected training rows only. Evaluate both fits, the full
   noisy and full reference fits, and a constant noisy training prevalence.
   All use the same test IDs. The reference fit measures the benefit of access
   to the original labels. The paired interval uses 1,000 percentile bootstrap
   draws over matched test rows. It conditions on this split, noise realization,
   random order and fitted models. No correction for multiple comparisons.
6. Review the first feature using full training quartiles when it has more than
   eight training values, otherwise by observed value. Compare each feature
   distribution to all training rows via a two-sample KS distance. The subsets
   overlap their reference. These are descriptive marginal comparisons with
   no time ordering, significance claim or multivariate drift guarantee.

The zero-noise control on the same split selected 50%. Ranked minus random
Brier was +0.0007 (95% interval −0.0118 to +0.0143). The two full fits agreed
exactly. Reusing these test observations for tuning invalidates a fresh test
claim. Additional runs are sensitivity checks on the same data.

## Use another public binary CSV

```sh
python3 -m raisin run runs/import --csv measurements.csv --noise 15
python3 -m raisin verify runs/import --csv measurements.csv
```

Supply a UTF-8 comma-delimited file up to 4 MB with 50–3,000 independent
rows, one unique `id`, binary `target` (0 or 1), and 1–32 finite numeric
features. For example, use the header `id,area,perimeter,target`. Put the
planned slice feature first. Use simple ASCII names, omit split, segment,
predictions and other identifiers. Each partition needs both labels and at
least ten rows, with at least 15 training examples per class. Use an integer
noise percentage from 0 through 40. Exact repeated feature vectors, constant
training features, direct target copies and missing values stop the run.

Only use public, licensed, non-sensitive data. The manifest contains row IDs,
labels and test measurements. Keep credits with every export. Screening cannot
rule out hidden leakage or correlated observations. This protocol assumes
independent rows and is unsuitable for grouped or chronological splits.
