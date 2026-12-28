"""Render the recorded comparison without fitting or reselecting."""


def render(result):
    audit, training, test = (result[k] for k in ("audit", "training", "test"))
    pair = test["paired"]
    endpoint = next(r for r in pair["metrics"] if r["metric"] == "Brier score")
    low, high = endpoint["ci"]
    selected = training["selected_percent"]
    winner = next(row for row in training["validation"] if row["percent"] == selected)
    kept = len(winner["ranked"]["ids"])
    flips = training["retained_flips"]
    counts = audit["counts"]
    noise = result["protocol"]["noise_percent"]
    lines = [
        "# Does filtering noisy labels help?",
        "",
        f"{audit['source']} · {counts['test']} held-out rows · {noise}% requested noise",
        "",
        f"**Ranked minus random Brier score {endpoint['delta']:+.4f}** "
        f"(paired 95% bootstrap interval {low:+.4f} to {high:+.4f}). "
        "Negative favors ranking. "
        + ("The interval includes zero." if low <= 0 <= high else "The interval excludes zero."),
        "",
        "This interval resamples test rows for one fixed split, noise draw and set of fits. "
        "It excludes training and selection variability.",
        "",
        "## Data audit",
        "",
        "| Split | Rows | Class 0 | Class 1 |",
        "|---|---:|---:|---:|",
    ]
    for split, n in counts.items():
        neg, pos = audit["class_counts"][split]
        lines.append(f"| {split} | {n} | {neg} | {pos} |")
    lines += [
        "",
        f"{len(audit['features'])} features. No missing values or duplicate feature vectors.",
        *[f"- {warning}" for warning in audit["warnings"]],
        "",
        "## Selection on validation data",
        "",
        f"Flipped {len(training['flipped'])} training labels. "
        f"Minimum validation Brier for ranking selected **{selected}%** ({kept} rows). "
        f"Ranking retained {flips['ranked']} simulated flips and random retained "
        f"{flips['random']}. Both had access to the same noisy pool.",
        "",
        "| Requested share | Rows | Ranked Brier | Matched random Brier |",
        "|---|---:|---:|---:|",
    ]
    for row in training["validation"]:
        lines.append(
            f"| {row['percent']}% | {len(row['ranked']['ids'])} | "
            f"{row['ranked']['brier']:.4f} | {row['random']['brier']:.4f} |"
        )
    lines += [
        "",
        "## Test results",
        "",
        "Lower Brier and log loss are better. Accuracy and F1 use a fixed 0.5 cutoff. "
        "The clean model requires reference labels unavailable in a noisy deployment.",
        "",
        "| Fit | Brier | Log loss | Accuracy | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in test["summary"].items():
        lines.append(
            f"| {name.replace('_', ' ')} | {row['Brier score']:.4f} | "
            f"{row['Log loss']:.4f} | {row['Accuracy']:.1%} | {row['F1 score']:.3f} |"
        )
    lines += [
        "",
        f"## Test slices by {test['group']}",
        "",
        "Ordered by ranked error rate. Small groups can give unstable comparisons.",
        "",
        "| Range | Rows | Ranked error | Random error | Ranked Brier | Random Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in pair["slices"]:
        lines.append(
            f"| {row['label']} | {row['n']} | {row['a']:.1%} | {row['b']:.1%} | "
            f"{row['brier_a']:.4f} | {row['brier_b']:.4f} |"
        )
    lines += [
        "",
        "### Largest increases in squared error after ranking",
        "",
        "Up to five test cases for review. Probabilities refer to class 1.",
        "",
        "| ID | Target | Ranked | Random | Extra loss |",
        "|---|---:|---:|---:|---:|",
    ]

    def loss(case):
        return (case["a"] - case["target"]) ** 2 - (case["b"] - case["target"]) ** 2

    worse = [c for c in pair["cases"] if loss(c) > 0]
    for c in sorted(worse, key=loss, reverse=True)[:5]:
        lines.append(
            f"| {c['id']} | {c['target']:.0f} | {c['a']:.3f} | {c['b']:.3f} | {loss(c):.3f} |"
        )
    lines += [
        "",
        "## Feature shift against the full training pool",
        "",
        "Maximum absolute gap between empirical cumulative distributions (KS distance). "
        "Zero means identical marginals. The subsets overlap the pool, so the distances "
        "are descriptive. Joint shifts can go undetected.",
        "",
        "| Feature | Test | Ranked | Random |",
        "|---|---:|---:|---:|",
    ]
    for name, row in result["ks_vs_train"].items():
        lines.append(f"| {name} | {row['test']:.3f} | {row['ranked']:.3f} | {row['random']:.3f} |")
    lines += [
        "",
        f"Input SHA-256 `{audit['input_sha256']}`",
        "",
    ]
    if audit["source"] != "custom":
        lines += [
            "Adapted from Çinar, Koklu & Tasdemir (2020), "
            "[UCI Raisin](https://doi.org/10.24432/C5660T), "
            "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
            "The Soundings CSV extract was recoded for binary classification "
            "with simulated label changes in training.",
            "",
        ]
    return "\n".join(lines)
