# Public release checklist — complete before changing repository visibility

- [x] Independently verified private research archive, with no original audio/weights and complete checksum inventory at time of audit.
- [x] Confirmed four-class original E-SERAVD article and separate June 2026 six-class Kaggle v1.2 Data Card.
- [x] Identified Kaggle v1.2 CC BY 4.0, MALEO CC BY 4.0/gated conditions, RAVDESS CC BY-NC-SA 4.0, CREMA-D ODbL/DbCL, EMO-DB CC0 upstream notices.
- [x] Created separate **new-history code-only** candidate, not by changing visibility of the prior private repository.
- [x] Omitted the 158 per-recording predictions and other clip/speaker membership tables from this candidate.
- [ ] Confirm third-party source-code snippets/dependency notices and all code owners' license choice.
- [ ] Approve a specific software license; do not imply that corpus licenses are code licenses.
- [ ] Review source code for usernames, absolute original paths, tokens and data references. Only absolute default-path strings were rewritten as documented in README.
- [ ] Run `python scripts/verify_code_only.py` on the candidate and inspect outputs.
- [ ] Create a **fresh repository** to avoid leaking previous restricted-data Git history; upload only contents of this package.
- [ ] Ensure correct README and copyright notices are displayed, then approve changing only the **new** repository public.
- [ ] Record its immutable Git commit and actual public URL in the manuscript and reviewer rebuttal.
- [ ] Review and clearly state what the public can reproduce, and what requires restricted data / original corpora.

**Not yet a public license clearance.** Code-only is a conservative risk-reduction measure while per-utterance redistribution is unresolved; it is not proof that every derived table is prohibited.
