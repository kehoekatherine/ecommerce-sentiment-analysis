"""Export a fine-tuned original Colab checkpoint for SentimentIQ."""
import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer


EXAMPLES = [
    "The product arrived early and works great.",
    "Das Produkt war defekt und der Service war schlecht.",
    "El producto es excelente y llegó rápido.",
    "Le colis est arrivé en retard et abîmé.",
    "品質が良く、配送も早かったです。",
    "产品坏了，客服也没有解决问题。",
]


def export(checkpoint, destination, tokenizer_path=None):
    if not (checkpoint / 'config.json').is_file():
        raise ValueError('Supply a local fine-tuned checkpoint directory.')
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, output_loading_info=True, attn_implementation="eager"
    )
    if model.config.model_type != 'xlm-roberta' or model.num_labels != 2 or loading['missing_keys']:
        raise ValueError('Expected a complete XLM-RoBERTa binary checkpoint from the original notebook.')
    model.config.id2label = {0: 'negative', 1: 'positive'}
    model.config.label2id = {'negative': 0, 'positive': 1}
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or checkpoint, use_fast=True)
    tokenizer.model_max_length = 192
    model.eval()

    class Logits(torch.nn.Module):
        def __init__(self, classifier):
            super().__init__()
            self.classifier = classifier

        def forward(self, input_ids, attention_mask):
            return self.classifier(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = Logits(model)
    inputs = tokenizer(EXAMPLES, padding=True, truncation=True, max_length=192, return_tensors='pt')
    args = (inputs.input_ids, inputs.attention_mask)
    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder) / 'model.onnx'
        quantized = Path(folder) / 'model_quantized.onnx'
        torch.onnx.export(
            wrapper, args, str(base), dynamo=False, opset_version=17,
            input_names=['input_ids', 'attention_mask'], output_names=['logits'],
            dynamic_axes={name: {0: 'batch', 1: 'sequence'} for name in ('input_ids', 'attention_mask')}
            | {'logits': {0: 'batch'}},
        )
        quantize_dynamic(str(base), str(quantized), weight_type=QuantType.QInt8,
                         op_types_to_quantize=['MatMul', 'Gather'])
        session = ort.InferenceSession(str(quantized), providers=['CPUExecutionProvider'])
        for texts in (EXAMPLES, EXAMPLES[:1]):
            encoded = tokenizer(texts, padding=True, truncation=True, max_length=192, return_tensors='pt')
            with torch.no_grad():
                native = wrapper(encoded.input_ids, encoded.attention_mask)
            exported = session.run(None, {key: encoded[key].numpy() for key in ('input_ids', 'attention_mask')})[0]
            if not np.isfinite(exported).all() or not np.array_equal(native.numpy().argmax(1), exported.argmax(1)):
                raise ValueError('Quantised classifier disagreed with PyTorch on a multilingual smoke example.')
        (destination / 'onnx').mkdir(parents=True, exist_ok=False)
        shutil.copyfile(quantized, destination / 'onnx' / 'model_quantized.onnx')
        model.config.save_pretrained(destination)
        tokenizer.save_pretrained(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--tokenizer', type=Path, help='Local tokenizer folder if absent from the checkpoint')
    args = parser.parse_args()
    export(args.checkpoint, args.destination, args.tokenizer)
