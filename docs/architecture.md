# Architecture

1. The [original Google Colab notebook](https://colab.research.google.com/drive/1Q9W_kmUsiglc0ZrNsxUhGaNdMtlVKkhS) trains XLM-RoBERTa. The [export workflow](multilingual-deployment.md) converts its saved checkpoint to a quantised ONNX classifier.
2. The maintainer evaluates the exported model, reviews data permissions and publishes the versioned artifact in a dedicated branch. A reviewed commit pins the artifact revision in `app/model.json`. Reverting a promotion restores the previous deployment manifest.
3. GitHub Actions reassembles the archive from the pinned model-artifact commit, verifies the SHA-256 recorded in the manifest and includes the export in the Pages deployment. SentimentIQ loads the pinned weights and runs single-review and batch inference in the browser. While the checkpoint is pending, the app shows the model source and keeps prediction controls disabled.
4. The dashboard aggregates positive, negative and human-review counts. English keyword rules produce separate aspect summaries. CSV contents remain in the browser.

The optimised baseline notebook and CLI are available for local training experiments. Automated checks use synthetic fixtures.
