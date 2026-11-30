# Optional Hugging Face publication

The deployed 91.09%-accuracy ONNX export is served by GitHub Pages. The steps below apply if publishing a separate copy to Hugging Face.

The [original Google Colab notebook](https://colab.research.google.com/drive/1Q9W_kmUsiglc0ZrNsxUhGaNdMtlVKkhS) is the source for the multilingual model. Export and validate it using the [deployment guide](multilingual-deployment.md). Confirm your data terms allow weight publication. Add a model card describing the export, data provenance, measured performance and limitations to the generated `browser-model` directory.

With a write-enabled Hugging Face account, upload the export using `hf upload ACCOUNT/sentimentiq-xlmr browser-model . --repo-type model`. Pin its full commit SHA in `app/model.json`. SentimentIQ downloads the artifact and runs inference in the browser. No hosted inference plan is required.
