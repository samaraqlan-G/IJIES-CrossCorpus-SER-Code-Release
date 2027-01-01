# Third-party software notices and source audit

**Audit date:** 2027-01-01. **Scope:** The 11 Python scripts and supporting metadata in this *code-only* IJIES release candidate. This document is an audit note, **not** a legal opinion and not a substitute for validating copied code provenance.

## Observed external libraries

The research scripts **import** (rather than bundle) the following frameworks and libraries. Each installed dependency retains its own license and notices; the IJIES repository software license does **not** apply to the dependency source code:

| Package / component | Role in the scripts | Official upstream resource |
| --- | --- | --- |
| TensorFlow / Keras | CNN-LSTM training and inference | https://github.com/tensorflow/tensorflow |
| PyTorch | Frozen WavLM representation and MLP head training | https://github.com/pytorch/pytorch |
| Hugging Face Transformers | WavLM feature extractor and encoder loading | https://github.com/huggingface/transformers |
| Hugging Face Hub | Pinned model metadata retrieval | https://github.com/huggingface/huggingface_hub |
| NumPy, pandas, SciPy, scikit-learn | Numerical analysis and data handling | https://numpy.org/ ; https://pandas.pydata.org/ ; https://scipy.org/ ; https://scikit-learn.org/ |
| librosa, SoundFile, matplotlib | Audio signal processing and plots | https://librosa.org/ ; https://python-soundfile.readthedocs.io/ ; https://matplotlib.org/ |

**Pretrained-model reference:** The WavLM runner specifies `microsoft/wavlm-base-plus` (https://huggingface.co/microsoft/wavlm-base-plus). **No model weights** are included. The model card refers to the upstream Microsoft project for the model's governing license; check the exact pinned revision and license before downloading or further redistribution.

## Inspection findings

- Read the committed 11 Python scripts for obvious `License`, `Copyright`, `adapted from`, `copied from`, externally pasted URLs, token patterns and original absolute file paths.
- No clear third-party copyright headers, full copied license blocks, or raw secret tokens were detected in the visible source text. **Absence of such markers is not proof that code was written independently.**
- The two major E3 files and WavLM runner use **imports**, not copies of the installed libraries' source distributions.
- The historical v3.1 analysis scripts are preserved from an earlier project archive. Attribution and ownership must reflect their **actual** authors and any borrowed implementation if subsequently identified.
- The older thesis pipeline file mentions a former E7/label-smoothing ablation in its historical introductory docstring. That text is **not** a description of the frozen E3 Route B IJIES campaign; see `experiments/e3_v33/e3_route_b_runner.py` and its locked protocol for that controlled experiment. Do not imply the archived pipeline header defines the current manuscript's full methodology.
- The code-only repository excludes raw speech, model binaries, record-level predictions and speaker/clip-membership manifests. A code license cannot relicense external corpora or their underlying recorded performances.

## Release decision

**Pending the code copyright holders' confirmation of the license choice.** A proposed permissive license is **MIT**, but it must not be inserted as an active `LICENSE` until those holding rights in the scripts authorize that choice. MIT allows redistribution, modification and commercial reuse, subject to preservation of the copyright/license notice. An alternative is to keep the source publicly viewable without a license, which does **not** generally grant reuse rights.

Suggested documentation-only copyright line, **subject to correct ownership**:

> Copyright (c) 2026-2027 the IJIES Paper 2 research code copyright holders.

Before public release: verify that code authors/coauthors agree on both the license and actual copyright holder(s), retain this notice file, update the README's licensing section, rerun the package checker, and capture an immutable public Git commit.

For the separate original dataset attributions, see [DATASET_LICENSES_AND_ATTRIBUTIONS.md](DATASET_LICENSES_AND_ATTRIBUTIONS.md).
