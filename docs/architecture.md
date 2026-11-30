# Architecture

1. The authorised maintainer runs the CLI or Colab with a permitted CSV. Explicit human labels take precedence over ratings. Training compares candidates on validation data before test evaluation.
2. Each run saves a versioned JSON model and metrics with the input SHA-256. Full mode also saves the best Keras validation checkpoint. TensorFlow chooses the available accelerator automatically. Its training pipeline caches and prefetches batches.
3. The app serves static HTML and JavaScript. It loads only the promoted JSON coefficients. Single-review and batch inference are local, and the dashboard aggregates overall sentiment, abstentions and rule-based aspect counts.
4. Before promotion, compare the candidate with the deployed model on a representative audited holdout, check the vocabulary for sensitive terms and document the evaluation and licence. Update app/model.json, the model card and the metrics in a reviewed change. Roll back by reverting the promotion.
5. Optionally mirror a cleared artifact and its model card to Hugging Face Hub using an authenticated maintainer account. The static app remains usable independently of Hub. See [publication instructions](hugging-face.md).

The public app has no training endpoint. Operator authorisation comes from access to the training data and control of the deployment branch. Hosted public inference needs no GPU or server.

The browser also supports a version-pinned ONNX export of the original multilingual document classifier. The [deployment guide](multilingual-deployment.md) describes the alternate manifest and validation process.
