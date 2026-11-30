# E-commerce sentiment analysis

An [Oxford AI portfolio project](https://github.com/kehoekatherine/oxford-ai-portfolio) and the source for **SentimentIQ**, a multilingual application for retail review triage and CSV analytics. Its overall sentiment classifier uses the fine-tuned XLM-RoBERTa model from the [original Google Colab notebook](https://colab.research.google.com/drive/1Q9W_kmUsiglc0ZrNsxUhGaNdMtlVKkhS).

[Open SentimentIQ](https://kehoekatherine.github.io/ecommerce-sentiment-analysis/) · [Project case study](#sentimentiq-case-study) · [Research and references](docs/research.md) · [Architecture](docs/architecture.md) · [Model card](docs/model-card.md)

## SentimentIQ case study

| Portfolio component | What it demonstrates | SentimentIQ |
| --- | --- | --- |
| Business problem | Product thinking | Retail teams need to identify dissatisfied customers and investigate recurring complaints across languages. |
| Market opportunity | Commercial understanding | Multilingual shops can prioritise review triage and analyse recurring concerns in quality, pricing and fulfilment. Market sizing remains open. |
| Research hypothesis | Scientific thinking | Fine-tuned XLM-RoBERTa will outperform the baseline for retail document sentiment on an equivalent held-out split. |
| Academic references | Research capability | [Methodology, dataset attribution and references](docs/research.md) |
| Solution architecture | Technical expertise | [Colab training, browser inference and release workflow](docs/architecture.md) |
| Working source code | Development capability | [Application source](app) and [training notebooks](notebooks) |
| Model evaluation | AI and data science expertise | The deployed ONNX export achieved 91.09% accuracy on the reconstructed 1,437-review holdout. The original Colab reported 92.14% transformer accuracy and 75.78% baseline accuracy. |
| Live application | Product execution | [SentimentIQ](https://kehoekatherine.github.io/ecommerce-sentiment-analysis/) supports single-review and CSV predictions in the browser. |
| Responsible AI considerations | Governance and leadership | [Model card](docs/model-card.md) covers abstention, data permissions and validation by language. |
| Business KPIs | Outcome-oriented product management | Proposed measures include triage time, negative-review recall, escalation volume and returns. Business impact remains unmeasured. |
| Future roadmap | Strategic thinking | Deploy the original checkpoint, audit results by language, and evaluate multilingual aspect sentiment against annotated examples. |

## Model release

SentimentIQ uses the [versioned ONNX export](https://github.com/kehoekatherine/ecommerce-sentiment-analysis/tree/3c0e5b7382ef25d5b31f473bc3ebdbb7bc81c10d). GitHub Pages reassembles and verifies the model archive using the hash in `app/model.json` before deploying it alongside the app. The [deployment guide](docs/multilingual-deployment.md) describes checkpoint recovery, export and activation. Aspect summaries currently use English keyword rules.

## Reproduce the research

- [Original Google Colab notebook](https://colab.research.google.com/drive/1Q9W_kmUsiglc0ZrNsxUhGaNdMtlVKkhS) is the source for the production classifier.
- [Multilingual training and export notebook](notebooks/multilingual-colab.ipynb) prepares its checkpoint for browser deployment or retrains the same architecture with authorised data.
- [Optimised baseline notebook](notebooks/optimised.ipynb) contains Demo, Quick, Standard and Full modes for local experiments. Its synthetic fixture is used in automated checks.

## Run and test locally

Run `python -m http.server 8000 --directory app` and open http://localhost:8000. After installing `requirements.txt`, run `python -m unittest discover -s tests` and `node --test tests/engine.test.mjs`.
