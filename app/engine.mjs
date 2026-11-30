export function score(text, model, threshold = 0.7) {
  const tokens = new Set(text.toLowerCase().match(/[a-z]+/g) || []);
  let logit = model.intercept;
  let known = 0;
  for (const token of tokens) {
    if (Object.hasOwn(model.weights, token)) {
      logit += model.weights[token];
      known++;
    }
  }
  const positive = 1 / (1 + Math.exp(-logit));
  const confidence = Math.max(positive, 1 - positive);
  return { sentiment: !known || confidence < threshold ? 'Needs review'
    : positive >= 0.5 ? 'Positive' : 'Negative', confidence };
}

const aspects = {
  'Product quality': /\b(quality|product|broken|defective|sturdy|working|works)\b/i,
  'Price': /\b(price|pricing|affordable|overpriced|value|expensive|cheap)\b/i,
  'Delivery': /\b(delivery|shipping|arrived|package|packaged|packaging)\b/i,
  'Customer service': /\b(service|support|refund|response)\b/i,
  'Platform experience': /\b(checkout|website|app|payment)\b/i,
};
const positive = /\b(excellent|great|good|sturdy|perfectly|fast|early|affordable|friendly|helpful|easy|smooth|quick|quickly)\b/i;
const negative = /\b(poor|late|two weeks|broken|defective|overpriced|expensive|damaged|rude|refused|unreliable|failed|slow|confusing|delayed|crashed)\b/i;

export function aspectScores(text) {
  const evidence = new Map();
  const clauses = text.split(/(?:[.!?;,]|\b(?:but|however|and)\b)/i);
  for (const clause of clauses) {
    for (const [aspect, pattern] of Object.entries(aspects)) {
      if (!pattern.test(clause)) continue;
      const labels = evidence.get(aspect) || new Set();
      if (positive.test(clause)) labels.add('Positive');
      if (negative.test(clause)) labels.add('Negative');
      evidence.set(aspect, labels);
    }
  }
  return [...evidence].map(([aspect, labels]) => ({
    aspect, sentiment: labels.size === 2 ? 'Mixed' : [...labels][0] || 'Unclear',
  }));
}

export function parseCsv(source) {
  const rows = [];
  let row = [], field = '', state = 'start';
  source = source.replace(/^\uFEFF/, '');
  function finishField() { row.push(field); field = ''; state = 'start'; }
  function finishRow() { finishField(); rows.push(row); row = []; }
  for (let i = 0; i < source.length; i++) {
    const c = source[i];
    if (state === 'quoted') {
      if (c === '"' && source[i + 1] === '"') { field += c; i++; }
      else if (c === '"') state = 'closed';
      else field += c;
    } else if (c === ',' ) finishField();
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && source[i + 1] === '\n') i++;
      finishRow();
    } else if (c === '"' && state === 'start') state = 'quoted';
    else if (c === '"' || state === 'closed') throw Error('Invalid CSV quoting.');
    else { state = 'plain'; field += c; }
  }
  if (state === 'quoted') throw Error('Unclosed CSV quote.');
  if (row.length || field || state !== 'start') finishRow();
  const header = rows.shift()?.map(x => x.trim().toLowerCase()) || [];
  const index = header.indexOf('text');
  if (index < 0 || header.lastIndexOf('text') !== index) throw Error('Use one text column.');
  const data = rows.filter(r => r.some(x => x.trim()));
  if (!data.length || data.length > 2000) throw Error('Upload between 1 and 2,000 reviews.');
  return data.map((r, i) => {
    if (r.length !== header.length || !r[index].trim() || r[index].length > 10000)
      throw Error(`Check row ${i + 2}. Each review needs 1–10,000 characters and the expected columns.`);
    return r[index];
  });
}
