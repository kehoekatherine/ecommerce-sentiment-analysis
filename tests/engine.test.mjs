import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {aspectScores, parseCsv, score} from '../app/engine.mjs';

const model = JSON.parse(readFileSync(new URL('../app/model.json', import.meta.url)));
test('model recognises sentiment and abstains on unseen tokens', () => {
  assert.equal(score('excellent quality and fast delivery', model).sentiment, 'Positive');
  assert.equal(score('poor quality and arrived broken', model).sentiment, 'Negative');
  assert.equal(score('星', model).sentiment, 'Needs review');
});
test('separates aspect polarity across clauses', () => {
  assert.deepEqual(aspectScores('Excellent product and great price, but it arrived two weeks late.'), [
    {aspect:'Product quality', sentiment:'Positive'},
    {aspect:'Price', sentiment:'Positive'},
    {aspect:'Delivery', sentiment:'Negative'},
  ]);
});
test('accepts quoted and multiline CSV and rejects malformed rows', () => {
  assert.deepEqual(parseCsv('\uFEFFtext,category\r\n"good,\n""great""",a'), ['good,\n"great"']);
  assert.throws(() => parseCsv('text\n"bad'), /Unclosed/);
  assert.throws(() => parseCsv('text\na,b'), /Check row/);
});

test('maps binary multilingual scores and abstains on close decisions', async () => {
  const {interpretScores, loadClassifier} = await import('../app/classifier.mjs');
  const result = interpretScores([{label:'positive', score:0.42}, {label:'negative', score:0.58}]);
  assert.deepEqual(result, {sentiment:'Needs review', confidence:0.58});
  assert.equal(interpretScores([{label:'negative', score:0.73}, {label:'positive', score:0.27}]).sentiment, 'Negative');
  assert.throws(() => interpretScores([{label:'LABEL_0', score:0.8}]), /Expected binary/);
  await assert.rejects(loadClassifier({format:'colab-xlmr-onnx-v1', version:'v1',
    repository:'owner/model', revision:'main'}), /Invalid multilingual/);
  const local = await loadClassifier(model);
  assert.equal((await local.predict(['unknown']))[0].sentiment, 'Needs review');
});
