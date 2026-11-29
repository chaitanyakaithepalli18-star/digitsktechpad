const canvas = document.getElementById('drawCanvas');
const ctx = canvas.getContext('2d', { willReadFrequently: true });
const statusNode = document.getElementById('status');
const digitNode = document.getElementById('predictedDigit');
const confidenceNode = document.getElementById('confidence');
const listNode = document.getElementById('probabilityList');
const clearButton = document.getElementById('clearBtn');
const predictButton = document.getElementById('predictBtn');
const guide = document.getElementById('canvasGuide');
let weights = null;
let drawing = false;
let drawn = false;
let predictionTimer = 0;

function setStatus(message, state = '') {
  statusNode.className = `status ${state}`.trim();
  statusNode.lastChild.textContent = ` ${message}`;
}
function blankCanvas() {
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 18;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
}
function resetResults() {
  digitNode.textContent = '?';
  confidenceNode.textContent = '—';
  listNode.replaceChildren();
  for (let d = 0; d < 10; d += 1) {
    const row = document.createElement('div');
    row.className = 'prob-row';
    row.innerHTML = `<span>${d}</span><div class="bar-track"><div class="bar-fill"></div></div><span class="prob-value">—</span>`;
    listNode.appendChild(row);
  }
}
function pointFrom(event) {
  const r = canvas.getBoundingClientRect();
  return { x: (event.clientX - r.left) * canvas.width / r.width, y: (event.clientY - r.top) * canvas.height / r.height };
}
function schedulePrediction() {
  clearTimeout(predictionTimer);
  predictionTimer = setTimeout(predict, 180);
}
canvas.addEventListener('pointerdown', (event) => {
  event.preventDefault();
  drawing = true;
  drawn = true;
  guide.hidden = true;
  canvas.setPointerCapture(event.pointerId);
  const p = pointFrom(event);
  ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(p.x + 0.1, p.y + 0.1); ctx.stroke();
  schedulePrediction();
});
canvas.addEventListener('pointermove', (event) => {
  if (!drawing) return;
  const p = pointFrom(event); ctx.lineTo(p.x, p.y); ctx.stroke(); schedulePrediction();
});
function stopDrawing() { if (drawing) { drawing = false; ctx.beginPath(); schedulePrediction(); } }
canvas.addEventListener('pointerup', stopDrawing);
canvas.addEventListener('pointercancel', stopDrawing);

function prepareImage() {
  const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
  let minX = canvas.width, minY = canvas.height, maxX = -1, maxY = -1;
  for (let y = 0; y < canvas.height; y += 1) for (let x = 0; x < canvas.width; x += 1) {
    if (pixels[(y * canvas.width + x) * 4] > 10) { minX = Math.min(minX, x); minY = Math.min(minY, y); maxX = Math.max(maxX, x); maxY = Math.max(maxY, y); }
  }
  if (maxX < minX) return null;
  const width = maxX - minX + 1, height = maxY - minY + 1;
  const scale = Math.min(20 / width, 20 / height);
  const outW = Math.max(1, Math.round(width * scale)), outH = Math.max(1, Math.round(height * scale));
  const temp = document.createElement('canvas'); temp.width = 28; temp.height = 28;
  const tctx = temp.getContext('2d', { willReadFrequently: true });
  tctx.fillStyle = '#000'; tctx.fillRect(0, 0, 28, 28); tctx.imageSmoothingEnabled = true; tctx.imageSmoothingQuality = 'high';
  tctx.drawImage(canvas, minX, minY, width, height, Math.floor((28 - outW) / 2), Math.floor((28 - outH) / 2), outW, outH);
  const rgba = tctx.getImageData(0, 0, 28, 28).data, input = new Float32Array(28 * 28);
  for (let i = 0; i < input.length; i += 1) input[i] = rgba[i * 4] / 255;
  return input;
}
function conv2d(input, inH, inW, inC, kernel, bias) {
  const outH = inH - 2, outW = inW - 2, outC = bias.length;
  const out = new Float32Array(outH * outW * outC);
  for (let y = 0; y < outH; y += 1) for (let x = 0; x < outW; x += 1) {
    const outBase = (y * outW + x) * outC;
    for (let ky = 0; ky < 3; ky += 1) for (let kx = 0; kx < 3; kx += 1) {
      const inBase = ((y + ky) * inW + x + kx) * inC;
      for (let ic = 0; ic < inC; ic += 1) {
        const v = input[inBase + ic]; if (v === 0) continue;
        const kBase = ((ky * 3 + kx) * inC + ic) * outC;
        for (let oc = 0; oc < outC; oc += 1) out[outBase + oc] += v * kernel[kBase + oc];
      }
    }
    for (let oc = 0; oc < outC; oc += 1) out[outBase + oc] = Math.max(0, out[outBase + oc] + bias[oc]);
  }
  return { data: out, height: outH, width: outW, channels: outC };
}
function maxPool(input, h, w, c) {
  const oh = Math.floor(h / 2), ow = Math.floor(w / 2), out = new Float32Array(oh * ow * c);
  for (let y = 0; y < oh; y += 1) for (let x = 0; x < ow; x += 1) for (let ch = 0; ch < c; ch += 1) {
    const i = (y * 2 * w + x * 2) * c + ch;
    out[(y * ow + x) * c + ch] = Math.max(input[i], input[i + c], input[i + w * c], input[i + w * c + c]);
  }
  return { data: out, height: oh, width: ow, channels: c };
}
function dense(input, kernel, bias, relu) {
  const rows = kernel.length, cols = bias.length, out = new Float32Array(cols);
  for (let i = 0; i < rows; i += 1) { const v = input[i]; if (v === 0) continue; for (let j = 0; j < cols; j += 1) out[j] += v * kernel[i][j]; }
  for (let j = 0; j < cols; j += 1) { out[j] += bias[j]; if (relu) out[j] = Math.max(0, out[j]); }
  return out;
}
function classify(input) {
  let a = conv2d(input, 28, 28, 1, weights.conv1[0], weights.conv1[1]);
  a = maxPool(a.data, a.height, a.width, a.channels);
  a = conv2d(a.data, a.height, a.width, a.channels, weights.conv2[0], weights.conv2[1]);
  a = maxPool(a.data, a.height, a.width, a.channels);
  a = dense(a.data, weights.dense1[0], weights.dense1[1], true);
  const logits = dense(a, weights.dense2[0], weights.dense2[1], false);
  const maxLogit = Math.max(...logits);
  const exp = Array.from(logits, (v) => Math.exp(v - maxLogit));
  const sum = exp.reduce((total, v) => total + v, 0);
  return exp.map((v) => v / sum);
}
function showProbabilities(probs) {
  const winner = probs.indexOf(Math.max(...probs));
  digitNode.textContent = winner;
  confidenceNode.textContent = `${(probs[winner] * 100).toFixed(1)}%`;
  [...listNode.children].forEach((row, digit) => {
    row.classList.toggle('is-top', digit === winner);
    row.querySelector('.bar-fill').style.width = `${(probs[digit] * 100).toFixed(2)}%`;
    row.querySelector('.prob-value').textContent = `${(probs[digit] * 100).toFixed(1)}%`;
  });
}
function predict() {
  if (!weights || !drawn) return;
  const image = prepareImage();
  if (!image) { setStatus('Draw a digit inside the canvas.'); return; }
  setStatus('Reading your sketch…', 'is-loading');
  requestAnimationFrame(() => {
    try { showProbabilities(classify(image)); setStatus('Prediction updated in your browser.'); }
    catch (error) { console.error(error); setStatus('Could not classify this drawing.', 'is-error'); }
  });
}
clearButton.addEventListener('click', () => {
  clearTimeout(predictionTimer); blankCanvas(); drawn = false; guide.hidden = false; resetResults(); setStatus('Canvas cleared. Draw a digit.');
});
predictButton.addEventListener('click', predict);
blankCanvas(); resetResults();
const weightUrl = document.currentScript?.dataset.weightsUrl || new URL('digit_weights.json', document.baseURI);
fetch(weightUrl).then((response) => {
  if (!response.ok) throw new Error(`Could not load model weights (${response.status}).`);
  return response.json();
}).then((loaded) => {
    loaded.conv1[0] = loaded.conv1[0].flat(Infinity);
    loaded.conv2[0] = loaded.conv2[0].flat(Infinity);
    weights = loaded; setStatus('Model ready. Draw any digit.');
  })
  .catch((error) => { console.error(error); setStatus('Model files did not load. Refresh the page or check the deployment files.', 'is-error'); });
