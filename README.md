# IJIES Paper 2 — Cross-Corpus SER: Code-Only Reproducibility Candidate

> **RELEASE CANDIDATE — NOT YET APPROVED FOR PUBLICATION.**
> This is a newly assembled code-only package with no original dataset audio, no model weights, no per-utterance predictions, and no historical Git commits. Check code ownership and the final publication license before making any repository public.

Associated manuscript: *Diagnosing Cross-Corpus Speech Emotion Recognition with Size-Matched Same-Test Controls and Hierarchical Uncertainty Analysis* (IJIES revision, manuscript 20268092).

## What is supplied

- `experiments/e3_v33/`: actual **later v3.3** source code, frozen hyperparameter configurations, 85-fit schedule, 80-comparison schedule, group-fold protocol. The original historical v3.1 training executable **is not recovered and is not represented by this v3.3 code**.
- `experiments/wavlm/`: frozen WavLM encoder baseline implementation, validation utility and dependencies.
- `historical_v31_analysis/scripts/` and `historical_v31_analysis/reproduce.py`: preserved analysis logic. **Requires historical prediction inputs, absent here**.
- `scripts/replay_v33_metrics.py`: descriptive UAR/Macro-F1 replay for v3.3 predictions, **not runnable without the separately controlled prediction data**.
- `scripts/privacy_scan.py`: heuristic content scanner.
- `scripts/verify_code_only.py`: verifies supplied code-file SHA-256 hashes and ensures forbidden data directories/extensions are absent.
- `docs/DATASET_LICENSES_AND_ATTRIBUTIONS.md`: original dataset and licensing links.

## Existing public historical evidence (different deposit)

The **historical Stage A/B** frozen predictions and statistical analysis code are archived at:

**Zenodo DOI: https://doi.org/10.5281/zenodo.24861729** (version 1.0.0, published 2026-12-05).

This historical Zenodo archive and later v3.3 code are **not equivalent experiments** and must not be pooled or mischaracterized as reproducing historical v3.1 weights.

## Reproducibility and limitations

- **Code inspection/protocol review:** available in this repository, subject to confirmed release permissions.
- **Reproducing original model training:** NOT turnkey. Requires the independently obtained licensed corpora, original split manifests (not provided), training environment and compute. The original historical v3.1 executable is unavailable.
- **Replaying later v3.3 predictions:** needs separately controlled prediction tables, absent here. See `scripts/replay_v33_metrics.py` for required schema and checks.
- **Replaying historical Stage A/B analysis:** use the distinct public Zenodo package and its own readme and scripts.
- **Model pretrained weights:** not supplied. WavLM downstream experiments require downloading the model in accordance with its own source terms.
- **Reported inference/significance:** do not treat the 80 five-seed pairs, 30 speaker folds, or historical Stage A/B as statistically independent or as interchangeable studies.

## Local verification (no training)

Run from the repository root with Python 3.10 or newer:

```bash
python scripts/verify_code_only.py
```

**Do not run** `scripts/replay_v33_metrics.py` without the appropriate externally obtained/private prediction files. It will not work from this code-only package alone.

## Source-path adjustment disclosure

This package was derived from the independently verified private full repository. To avoid publishing the original Colab Drive directory structure, **only default path strings** were changed in three scripts:

- `experiments/e3_v33/e3_route_b_runner.py`: `--project-root` default -> `.`.
- `experiments/e3_v33/ser_thesis_pipeline_v3_3_matched_domain_gap.py`: project-root default -> `.`.
- `experiments/wavlm/ssl_wavlm_runner.py`: output/audio-root defaults -> `./results/wavlm` and `./data/six_class`.

No training architecture, preprocessing, evaluation algorithm or frozen schedule is intentionally modified. The original unmodified code remains in the private research archive. **The current package is an adapted redistribution of those recorded implementations, not a byte-identical dump.**

## Availability, copyright and citations

Data are obtained separately from their originators subject to their terms. The authors' public-code-release permission has been reported by the first author; selecting the precise open-source software license and checking any reused third-party code remains an explicit release gate. There is deliberately **no blanket license over datasets or their contents** in this candidate.

A software license must be approved before a final public release; it is not inferred from the datasets' CC/ODbL licenses. See `docs/PUBLIC_RELEASE_CHECKLIST.md` and `docs/DATASET_LICENSES_AND_ATTRIBUTIONS.md`.

## Third-party dependencies and software-license decision

The dependency and code-provenance review is documented in [Third-party software notices](docs/THIRD_PARTY_NOTICES.md). The first-party [software-license decision](docs/SOFTWARE_LICENSE_DECISION.md) is still pending confirmation of the actual code copyright holders. No software `LICENSE` has yet been issued; public visibility should not be changed until that choice is made. The datasets, pretrained model and any other third-party software are not automatically licensed by the authors' code license.
