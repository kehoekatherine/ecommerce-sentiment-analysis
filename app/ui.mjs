import { aspectScores, parseCsv, score } from './engine.mjs';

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
  const model = await response.json();
  if (model.format !== 'binary-bow-logistic-v1') throw Error('Unsupported model format.');
  byId('status').textContent = 'Model ' + model.version;
  for (const button of document.querySelectorAll('button')) button.disabled = false;
  byId('single').addEventListener('submit', event => {
    event.preventDefault();
    const review = byId('review').value.trim();
    const output = byId('result');
    output.replaceChildren();
    if (!review) return paragraph(output, 'Enter a review.');
    const result = score(review, model);
    paragraph(output, `${result.sentiment} · Model score ${Math.round(result.confidence * 100)}%`);
    const aspects = aspectScores(review);
    if (!aspects.length) paragraph(output, 'No tracked aspects detected.');
    table(output, ['Aspect', 'Sentiment'], aspects.map(a => [a.aspect, a.sentiment]));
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
      const totals = { Positive: 0, Negative: 0, 'Needs review': 0 };
      const aspects = new Map();
      for (const review of reviews) {
        totals[score(review, model).sentiment]++;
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
      paragraph(output, error.message);
    } finally {
      button.disabled = false;
    }
  });
} catch (error) {
  byId('status').textContent = error.message;
}
