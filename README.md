# E-commerce sentiment analysis

An Oxford AI portfolio project and the source for **SentimentIQ**, an English-language teaching demo for review triage, aspect sentiment and CSV analytics.

- [Original published Colab](https://colab.research.google.com/drive/1Q9W_kmUsiglc0ZrNsxUhGaNdMtlVKkhS)
- [Optimised notebook](notebooks/optimised.ipynb) · [Open on Colab once published](https://colab.research.google.com/github/kehoekatherine/ecommerce-sentiment-analysis/blob/main/notebooks/optimised.ipynb)
- [Research and references](docs/research.md) · [Architecture](docs/architecture.md) · [Model card](docs/model-card.md)

## Run SentimentIQ

From this directory, run `python -m http.server 8000 --directory app` and open http://localhost:8000. Analyse the example review or upload `synthetic.csv`. Public inference requires no training or Python once the files are hosted.

## Train a candidate

Use Python 3.11 or 3.12. Install `python -m pip install -r requirements.txt` and run:

```sh
python train.py synthetic.csv --mode quick --version experiment-v1
```

Use a CSV with `text` and `label` (positive/negative) or `text` and `stars` (1–5). Standard mode tunes regularisation. Full mode requires `requirements-full.txt` and uses a GPU when TensorFlow detects one. Give each run a distinct version. For persistent Colab checkpoints, set the output directory to a mounted Drive path. See the architecture notes for promotion and rollback.

## Checks

Run `python -m unittest discover -s tests` and `node --test tests/engine.test.mjs`. The Pages workflow publishes the app after checks pass and the repository’s Pages source is set to GitHub Actions.

## Original multilingual model

The [multilingual Colab notebook](notebooks/multilingual-colab.ipynb) can train the original XLM-RoBERTa architecture with authorised review data or export an existing original checkpoint. [Deployment steps](docs/multilingual-deployment.md) cover verification and activation. The live app still serves the synthetic English preview until the original model is configured.
