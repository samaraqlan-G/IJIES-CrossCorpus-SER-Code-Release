# License decision — author confirmation required

**Current status:** Private repository; no open-source software license has been issued. Source publication approval has been reported by the first author, but agreement on an exact legal license is a distinct choice.

## Recommended option: MIT license (for original code only)

If all relevant code copyright holders approve, choose the OSI-recognized **MIT License** for the first-party Python scripts and accompanying original documentation. MIT is permissive, widely understood and suitable for open scientific reproducibility.

**Meaning:** Others may reuse, modify, distribute and commercially use the licensed code while retaining the copyright/license notice. MIT does not license source audio, corpora, model weights, or other third-party assets, and does not establish rights in code the authors do not own.

**Alternative:** Make the code public without adding a `LICENSE` file. The public can view it, but default copyright rules do not generally permit unrestricted redistribution or modification; this is less useful for reproducibility.

## Exact author decision needed

1. Do the actual holders of copyright in the included E3, WavLM and historical analysis code authorize licensing **their own original contributions** under MIT?
2. Is the correct copyright attribution held jointly by named individuals, by PENS/EEPIS or another institution, or by a mixture? Do not guess or falsely attribute institutional ownership.
3. Is any code adapted from another project subject to a preservation/notice or copyleft obligation? If yes, comply with that source's terms before licensing as MIT.

When these answers are confirmed: add GitHub's genuine MIT license text to **root `LICENSE`**, with correct copyright notice, update `README.md` and the hash manifest, and rerun `scripts/verify_code_only.py` before changing visibility.

References: https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository ; https://choosealicense.com/licenses/mit/
