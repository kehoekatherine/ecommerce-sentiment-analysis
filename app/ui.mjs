import { aspectScores, parseCsv } from './engine.mjs';
import { loadClassifier } from './classifier.mjs';

const byId = id => document.getElementById(id);
function paragraph(parent, text) {
  const p = document.createElement('p');
  p.textContent = text;
  parent.append(p);
}

function table(parent, headers, rows) {
  if (!rows.length) return;
  const element = document.createElement('table');
  const heading = element.createTHead().insertRow();
  for (const label of headers) {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = label;
    heading.append(th);
  }
  const body = element.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) row.insertCell().textContent = value;
  }
  parent.append(element);
}

try {
  const response = await fetch('./model.json');
  if (!response.ok) throw Error('Model unavailable.');
  const manifest = await response.json();
  const model = manifest.format === 'pending-colab-checkpoint' ? null
    : await loadClassifier(manifest, message => { byId('status').textContent = message; });
  if (model) {
    byId('status').textContent = model.description;
    for (const button of document.querySelectorAll('button')) button.disabled = false;
    byId('single').addEventListener('submit', async event => {
      event.preventDefault();
      const button = event.submitter;
      const review = byId('review').value.trim();
      const output = byId('result');
      output.replaceChildren();
      if (!review) return paragraph(output, 'Enter a review.');
      button.disabled = true;
      try {
        const [result] = await model.predict([review]);
        paragraph(output, result.sentiment);
        const aspects = aspectScores(review);
        if (!aspects.length) paragraph(output, 'No English aspect keywords detected.');
        table(output, ['English keyword aspect', 'Sentiment'], aspects.map(a => [a.aspect, a.sentiment]));
      } catch (error) {
        paragraph(output, error.message);
      } finally {
        button.disabled = false;
      }
    });
    byId('batch').addEventListener('submit', async event => {
      event.preventDefault();
      const output = byId('dashboard');
      const button = event.submitter;
      button.disabled = true;
      output.replaceChildren();
      try {
        const file = byId('csv').files[0];
        if (!file || file.size > 4 * 1024 * 1024) throw Error('Choose a CSV under 4 MiB.');
        const reviews = parseCsv(await file.text());
        paragraph(output, 'Analysing reviews…');
        const predictions = await model.predict(reviews);
        output.replaceChildren();
        const totals = { Positive: 0, Negative: 0, 'Needs review': 0 };
        const aspects = new Map();
        for (const [index, review] of reviews.entries()) {
          totals[predictions[index].sentiment]++;
          for (const item of aspectScores(review)) {
            const counts = aspects.get(item.aspect) || { Positive: 0, Negative: 0, Mixed: 0, Unclear: 0 };
            counts[item.sentiment]++;
            aspects.set(item.aspect, counts);
          }
        }
        paragraph(output, `${reviews.length} reviews · ${Math.round(100 * (1 - totals['Needs review'] / reviews.length))}% automatically classified`);
        table(output, ['Sentiment', 'Reviews'], Object.entries(totals));
        table(output, ['Aspect', 'Positive', 'Negative', 'Mixed', 'Unclear'],
          [...aspects].map(([aspect, counts]) => [aspect, ...Object.values(counts)]));
      } catch (error) {
        output.replaceChildren();
        paragraph(output, error.message);
      } finally {
        button.disabled = false;
      }
    });
  } else {
    byId('status').textContent = 'Predictions open after the original Colab checkpoint is deployed.';
  }
} catch (error) {
  byId('status').textContent = error.message;
}
