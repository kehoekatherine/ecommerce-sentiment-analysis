# SentimentIQ model card

**Artifact** — synthetic-v1, binary bag-of-words logistic regression with balanced class weights and L2 regularisation. The browser loads a JSON coefficient table and applies the same lowercase ASCII tokenisation and binary feature encoding as training.

**Intended use** — demonstrate English review triage for coursework and portfolio visitors. The training corpus has 96 templated synthetic examples. The nominal holdout includes phrases that recur in training templates, so its [measured metrics](synthetic-metrics.json) describe the smoke test only and cannot estimate retail accuracy.

**Decision behaviour** — Reviews with no vocabulary overlap or a maximum class score below 0.70 go to manual review. The score is uncalibrated. Keyword aspect labels are created independently from overall sentiment and have no measured accuracy. Negation, sarcasm, localisation and context can all change the intended meaning.

**Privacy and deployment** — CSV data is parsed in the browser. Do not publish real training artifacts until you review the data terms and whether the vocabulary exposes identifying or proprietary terms. Keep training in an environment you control. Promote a new version through a reviewed repository change and keep older artifacts available for rollback.

**Original multilingual research model** — XLM-RoBERTa is a separate model. Its original weights have yet to be recovered and activated. See [the deployment guide](multilingual-deployment.md) for checkpoint recovery, training, export and evaluation. The historical experiment figures are recorded in [the research notes](research.md).
