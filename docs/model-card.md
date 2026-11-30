# SentimentIQ model card

**Model source** — The [original Google Colab notebook](https://colab.research.google.com/drive/1Q9W_kmUsiglc0ZrNsxUhGaNdMtlVKkhS) fine-tunes XLM-RoBERTa for positive and negative retail sentiment in English, German, Spanish, French, Japanese and Chinese.

**Release status** — Training output must be exported, evaluated and pinned before the app enables predictions. See the [deployment guide](multilingual-deployment.md).

**Historical evaluation** — The original notebook recorded 92.14% accuracy on 1,437 test reviews with star-derived labels. Exported-model performance and production outcomes remain unmeasured. See [research and methodology](research.md).

**Intended use** — Triage customer feedback, including CSV batches. Reviews with a class score below 0.70 route to human review. Scores are uncalibrated. English keyword rules provide a separate aspect summary whose quality remains unvalidated.

**Responsible use** — Check performance per language and on current audited labels. Review sarcasm, mixed opinions and ambiguous input manually. Confirm data and weight distribution rights before release. Browser inference processes submitted reviews locally.
