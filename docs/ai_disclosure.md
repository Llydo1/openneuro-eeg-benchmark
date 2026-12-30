# AI Assistance Disclosure

Large language model (LLM) coding assistance was used during the development of `openneuro-eeg-benchmark` for software scaffolding, refactoring, test authoring, and documentation drafting.

The following components were executed and verified directly outside text generation:

- **Datasets and provenance:** All benchmark metrics are computed locally from unmodified public `CC0` OpenNeuro recordings (`ds004504`, `ds003969`, `ds006110`). File checksums are recorded in `docs/download_manifest.json`, and raw recordings are never committed to this repository.
- **Signal processing and evaluation:** Preprocessing, splitting, feature extraction, model training, calibration, shortcut ablations, and out-of-distribution scoring are run through deterministic scripts invoking `eeg-leakguard` across fixed random seeds.
- **Statistical inference:** Subject-cluster bootstrap confidence intervals, pooled and subject-macro calibration metrics, and leakage checks are produced programmatically from saved run outputs.
- **Tests and citations:** Automated unit tests and linting verify mathematical and DSP invariants, while dataset metadata and DOIs in `docs/REFERENCES.md` are checked against each dataset's `dataset_description.json` and Crossref/OpenNeuro/arXiv records.

The maintainer is responsible for reviewing all code, results, and documentation published in this repository.
