# Research and evaluation

The [original Colab](https://colab.research.google.com/drive/1Q9W_kmUsiglc0ZrNsxUhGaNdMtlVKkhS) adapts the TensorFlow IMDb tutorial to e-commerce. Product quality and fulfilment can receive opposite opinions within the same review. Aspect-based analysis preserves that distinction (Hu and Liu, 2004; Liu, 2015).

| Evaluation | Test rows | Accuracy | Log loss |
|---|---:|---:|---:|
| TensorFlow baseline | 1,437 | 75.78% | 0.4410 |
| XLM-R transformer | 1,437 | 91.79% | 0.2811 |
| Deployed XLM-R ONNX export | 1,437 | 91.09% | 0.2842 |

The first two rows are from the latest saved Colab run. An earlier saved XLM-R run reported 92.14% accuracy. The export was evaluated independently using the original sampling and splitting code, seed 42 and the same mirror. The reconstructed split matched the original split sizes and test class counts. See [aggregate and per-language export metrics](onnx-metrics.json). The run used a random split and star-derived labels on a multilingual retail corpus. The original confidence-queue cell saved a NameError. The 95% figure is a target. An 85.3% to 95% improvement would be a 66.0% relative error reduction if established on comparable held-out data.

The browser export scored 0.70 percentage points below the latest saved XLM-R run and 15.31 points above the baseline. Export accuracy varied by language, from 84.45% for Chinese to 94.27% for Spanish on this holdout.

## Data terms

The [upstream dataset card](https://huggingface.co/datasets/defunct-datasets/amazon_reviews_multi) marks the Multilingual Amazon Reviews Corpus defunct by provider decision and links to Amazon’s academic-research terms, which restrict republication and commercial use. The linked AWS licence file returned HTTP 404 when checked. The dataset card reproduces the restrictions. The original notebook used a mirror. This repository distributes no corpus records. The maintainer confirmed permission to redistribute the trained model weights for the SentimentIQ release. The source notebook copy clears saved outputs, including sample excerpts, and the original is linked above. The automated checks and baseline notebook use original synthetic template sentences in this repository, provided under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Bring your own authorised data and confirm whether your dataset permits public weight distribution before publishing a derived model.

## Validation and monitoring

Use rating labels as a starting point and double-label a sample to measure disagreement. Exclude three-star reviews from binary training and include them in a separate ambiguity audit. Record sampling by language, category, geography and time, and check coverage and negative recall for each adequately sized slice. The optimised pipeline deduplicates normalised text before a stratified 60/20/20 split. Add product/customer grouping or a future-time holdout before relying on estimates for operations (Goodfellow, Bengio and Courville, 2016).

Compare audited loss, accuracy, macro F1, negative recall and review-queue coverage for each candidate. Manually validate mixed and uncertain reviews. Monitor those metrics and input changes after model promotion. Track satisfaction, returns, retention and sales in a separately designed business evaluation. Changes in these metrics alone cannot establish causation.

## References

- Goodfellow, I., Bengio, Y. and Courville, A. (2016) *Deep Learning*. Cambridge, MA: MIT Press. [Book](https://www.deeplearningbook.org/)
- Hu, M. and Liu, B. (2004) ‘Mining and summarizing customer reviews’, *Proceedings of KDD ’04*, pp. 168–177. [DOI](https://doi.org/10.1145/1014052.1014073)
- Keung, P., Lu, Y., Szarvas, G. and Smith, N.A. (2020) ‘The Multilingual Amazon Reviews Corpus’, *Proceedings of EMNLP 2020*, pp. 4563–4568. [ACL Anthology](https://aclanthology.org/2020.emnlp-main.369/)
- Liu, B. (2015) *Sentiment Analysis: Mining Opinions, Sentiments, and Emotions*. Cambridge: Cambridge University Press. [DOI](https://doi.org/10.1017/CBO9781139084789)
- TensorFlow (n.d.) *Basic text classification*. [Tutorial](https://www.tensorflow.org/tutorials/keras/text_classification_with_hub)
