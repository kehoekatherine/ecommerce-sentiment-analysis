# Hugging Face model publication

The synthetic demo can be uploaded as a model repository on the Hub. Use a write-enabled Hugging Face account with access to the intended namespace. Build the upload folder from the synthetic artifact and model card. The app already serves the same artifact locally and requires no hosted inference plan.

```sh
mkdir -p /tmp/sentimentiq-hub
cp app/model.json docs/synthetic-metrics.json /tmp/sentimentiq-hub/
{
  printf '%s\n' '---' 'language: en' 'pipeline_tag: text-classification' 'tags:' '- scikit-learn' '- synthetic-data' '---'
  cat docs/model-card.md
} > /tmp/sentimentiq-hub/README.md
hf upload ACCOUNT/sentimentiq-synthetic /tmp/sentimentiq-hub . --repo-type model
```

This model uses a custom browser-readable JSON format. Use the loader in `app/engine.mjs` for inference. For a later release, use a reviewed version tag and include the data provenance, use restrictions and test metrics. Keep candidate artifacts trained on customer data private until output review and publication clearance.
