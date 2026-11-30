# E-commerce sentiment analysis

An [Oxford AI portfolio project](https://github.com/kehoekatherine/oxford-ai-portfolio) and the source for **SentimentIQ**, a multilingual application for retail review triage and CSV analytics. Its overall sentiment classifier uses the fine-tuned XLM-RoBERTa model from the [original Google Colab notebook](https://colab.research.google.com/drive/1Q9W_kmUsiglc0ZrNsxUhGaNdMtlVKkhS) once training, export and release validation are complete.

[Open SentimentIQ](https://kehoekatherine.github.io/ecommerce-sentiment-analysis/) · [Project case study](docs/project.md) · [Research and references](docs/research.md) · [Architecture](docs/architecture.md) · [Model card](docs/model-card.md)

## Model release

SentimentIQ is published. Prediction controls stay disabled until the trained checkpoint is available as a verified export. The app loads the pinned model specified in `app/model.json`. The [deployment guide](docs/multilingual-deployment.md) describes checkpoint recovery, export and activation. Aspect summaries currently use English keyword rules.

## Reproduce the research

- [Original Google Colab notebook](https://colab.research.google.com/drive/1Q9W_kmUsiglc0ZrNsxUhGaNdMtlVKkhS) is the source for the production classifier.
- [Multilingual training and export notebook](notebooks/multilingual-colab.ipynb) prepares its checkpoint for browser deployment or retrains the same architecture with authorised data.
- [Optimised baseline notebook](notebooks/optimised.ipynb) contains Demo, Quick, Standard and Full modes for local experiments. Its synthetic fixture is used in automated checks.

## Run and test locally

Run `python -m http.server 8000 --directory app` and open http://localhost:8000. After installing `requirements.txt`, run `python -m unittest discover -s tests` and `node --test tests/engine.test.mjs`.
