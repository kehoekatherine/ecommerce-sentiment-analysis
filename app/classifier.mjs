import { score } from './engine.mjs';

export function interpretScores(scores) {
  const positive = scores.find(value => value.label === 'positive')?.score;
  const negative = scores.find(value => value.label === 'negative')?.score;
  if (![positive, negative].every(value => Number.isFinite(value) && value >= 0 && value <= 1)
      || Math.abs(positive + negative - 1) > 0.001) {
    throw Error('Expected binary scores with positive and negative labels.');
  }
  const confidence = Math.max(positive, negative);
  return {
    sentiment: confidence < 0.7 ? 'Needs review' : positive >= negative ? 'Positive' : 'Negative',
    confidence,
  };
}

export async function loadClassifier(manifest, reportProgress) {
  if (manifest.format === 'binary-bow-logistic-v1') {
    return {
      description: 'English preview · Synthetic model ' + manifest.version,
      multilingual: false,
      predict: async reviews => reviews.map(review => score(review, manifest)),
    };
  }
  if (manifest.format !== 'colab-xlmr-onnx-v1' || !manifest.version ||
      !/^[\w.-]+\/[\w.-]+$/.test(manifest.repository) ||
      !/^[0-9a-f]{40}$/.test(manifest.revision)) {
    throw Error('Invalid multilingual model configuration.');
  }

  reportProgress('Downloading the multilingual model. The first load may take several minutes.');
  const { pipeline, env } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6');
  env.allowLocalModels = false;
  const classify = await pipeline('text-classification', manifest.repository, {
    revision: manifest.revision,
    dtype: 'q8',
    device: 'wasm',
  });
  classify.tokenizer.model_max_length = 192;

  return {
    description: 'Multilingual Colab model · ' + manifest.version,
    multilingual: true,
    async predict(reviews) {
      const predictions = [];
      for (let i = 0; i < reviews.length; i += 8) {
        const chunk = reviews.slice(i, i + 8);
        const scores = await classify(chunk, { top_k: null });
        if (!Array.isArray(scores) || scores.length !== chunk.length) {
          throw Error('Unexpected output from the multilingual model.');
        }
        predictions.push(...scores.map(interpretScores));
      }
      return predictions;
    },
  };
}
