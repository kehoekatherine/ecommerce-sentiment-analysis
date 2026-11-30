# SentimentIQ model card

**Model source** — The [original Google Colab notebook](https://colab.research.google.com/drive/1Q9W_kmUsiglc0ZrNsxUhGaNdMtlVKkhS) fine-tunes XLM-RoBERTa for positive and negative retail sentiment in English, German, Spanish, French, Japanese and Chinese.

**Release status** — SentimentIQ serves the [quantised ONNX export](https://github.com/kehoekatherine/ecommerce-sentiment-analysis/tree/3c0e5b7382ef25d5b31f473bc3ebdbb7bc81c10d) of the trained checkpoint via GitHub Pages. See the [deployment guide](multilingual-deployment.md).

**Historical evaluation** — The latest saved Colab run recorded 91.79% accuracy on 1,437 test reviews with star-derived labels. The deployed export achieved 91.09% accuracy, macro F1 of 0.9107, and 97.56% automatic classification coverage at the app’s 0.70 threshold. See [per-language metrics](onnx-metrics.json). Production outcomes remain unmeasured. See [research and methodology](research.md).

**Intended use** — Triage customer feedback, including CSV batches. Reviews with a class score below 0.70 route to human review. Scores are uncalibrated. English keyword rules provide a separate aspect summary whose quality remains unvalidated.

**Responsible use** — Check performance per language and on current audited labels. Review sarcasm, mixed opinions and ambiguous input manually. Confirm data and weight distribution rights before release. Browser inference processes submitted reviews locally.
