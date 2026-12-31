# AI Assistance

I used generative AI coding tools (Google Gemini via Antigravity CLI) heavily while putting `openneuro-eeg-benchmark` together—mostly for BIDS and MNE loader scaffolding, multiprocessing orchestration, plotting code, unit tests, and documentation drafts.

The parts I take direct responsibility for are the experimental design across all three public OpenNeuro `CC0` datasets (`ds004504`, `ds003969`, and `ds006110`), chasing down real-data anomalies (`sub-005`'s dropped `think1` block, stray and interleaved `ds006110` triggers, the single-label per-subject ECE trap, and the even 2-fold sex-balanced control), checking citations against BIDS metadata and Crossref/DataCite records, and standing behind every number published here. If you spot a preprocessing bug or a confound I missed, please open an issue. Only public `CC0` recordings were ever used—no private clinical data went to AI tools.
