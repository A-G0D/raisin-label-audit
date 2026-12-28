# Source review

The following are SHA-256 digests of the ZIP archives examined. Revisions come
from ZIP comments. Only the files described below were used.

| Candidate | Archive SHA-256 | Revision | Decision |
| --- | --- | --- | --- |
| Holdout | `4cac934011743a81ec821756015ebfc1bd591d62b9081783a398b422479dfc37` | `816d14d2b1f4e2094d312f1f55a1f8c7f88e449c` | MIT code |
| Soundings | `d28392e2086bf80622c82c60beeeef27ef2d0a0cc10f24cfeffab601737926aa` | `971614d79908319d79a413b024dc0f46a3762839` | CC BY data only |
| Grainlab | `04d43ad149425539bec7cf954abfc1c67fe2c8a9e0040e7d9e340122c5a2c0c5` | `2c7bfe5f2ce56ba7aea799dd547af499ce7b230d` | No code license found. Excluded |
| Foldbench | `dd5cf419002eaa53c250368239f4ab4a123aeb966f65f4980c92f9d99a5b42c3` | `1d8723aea79c964e023565e5b67e7291bb501723` | No code license found. Excluded |

## Code

[Holdout's MIT license](raisin/vendor/LICENSE) is preserved verbatim
(© 2026 Holdout contributors). The upstream NOTICE explicitly covers the code.
`raisin/vendor/holdout.py` excerpts `holdout/engine.py`
(SHA-256 `cef7efffe395ba8b4c7a250a29165a09002df81d6aeaa7079e517e603b29321e`).
Retained lines 2–215, 325–396 and 416–end with unused imports removed and a
new module docstring. The slice rule now checks training cardinality and
labels use at least eight significant digits of precision. This supplies parsing, splitting, audit warnings, metrics,
paired bootstrap, diagnostics and slice evaluation. No application code from
Soundings, Grainlab or Foldbench was used. The remaining implementation and tests
are original to this project. No license for new code has been assigned here.

NumPy, SciPy, scikit-learn, joblib and threadpoolctl are separate installations.
Their installed licenses were checked for BSD three-clause terms. Wheels may
contain additional components and notices. No packages or weights are bundled.

## Data

Çinar, İ., Koklu, M., & Tasdemir, S. (2020). [Raisin](https://doi.org/10.24432/C5660T).
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/850/raisin).
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
No endorsement implied.

`data/raisin.csv` is the unchanged Soundings extract `soundings/data/raisin.csv`
(SHA-256 `356c72fcea54229c8d8f2aae945e8e429c5dff39df61bf9fd60f02c408deb511`).
According to its data notice the preparation selected and reordered seven
features, renamed columns, removed exact repeats, shuffled within variety,
kept 450 per variety and converted ARFF to CSV. This study assigns row numbers,
normalizes headers, maps Besni to 1 and Kecimen to 0 and simulates training
label flips in memory. Keep this credit with derived records.
