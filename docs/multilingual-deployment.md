# Deploy the original Colab classifier

1. Recover the fine-tuned checkpoint if possible. In a running original Colab session, call `trainer.save_model(path)` and `tok.save_pretrained(path)` with a directory on mounted Drive. The [original Google Colab notebook](https://colab.research.google.com/drive/1Q9W_kmUsiglc0ZrNsxUhGaNdMtlVKkhS) contains the source and saved evaluation output. Its `retail_model` path referred to the original Colab runtime.
2. Open the [multilingual training and export notebook](https://colab.research.google.com/github/kehoekatherine/ecommerce-sentiment-analysis/blob/main/notebooks/multilingual-colab.ipynb). Set `CHECKPOINT_PATH` for recovered weights. If they are unavailable, supply an authorised labelled CSV and choose a GPU runtime to train a new checkpoint using the original notebook's architecture, maximum input length, label mapping and core training settings.
3. Test the exported quantised model against the native checkpoint and a representative holdout. The exporter performs a six-language smoke comparison. Measure held-out macro F1, negative recall, accuracy and human-review coverage per language before promotion. The original notebook's 92.14% is a historical test-set result, separate from both a modern export's results and an individual prediction.
4. After confirming redistribution rights, publish the generated `browser-model` directory with a model card to a public Hugging Face model repository. Pin its full commit SHA. The browser loads the model and evaluates reviews locally.
5. Replace `app/model.json` with the following manifest and rerun GitHub Pages. If the manifest or model fails to load, the app reports the error and keeps prediction controls disabled.

```json
{
  "format": "colab-xlmr-onnx-v1",
  "version": "<reviewed model version>",
  "repository": "<account>/<model>",
  "revision": "<40-character Hugging Face commit SHA>"
}
```

The multilingual checkpoint covers overall sentiment. The lightweight aspect feature still uses English keyword rules and is labelled accordingly. The original notebook's multilingual aspect prototype used a separate zero-shot model that was not evaluated on labelled aspect data.
