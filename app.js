const canvas = document.getElementById("drawCanvas");
const ctx = canvas.getContext("2d");
const clearBtn = document.getElementById("clearBtn");
const predictBtn = document.getElementById("predictBtn");
const statusText = document.getElementById("status");
const digitText = document.getElementById("predictedDigit");
const confidenceText = document.getElementById("confidence");
const probabilityList = document.getElementById("probabilityList");

let drawing = false;
let hasDrawn = false;
let predictionTimer;
let requestInProgress = false;
let rerunRequested = false;
let lastRequestId = 0;

function setupCanvas() {
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#f4f3ec";
  ctx.lineWidth = 18;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
}

function renderProbabilityRows() {
  probabilityList.replaceChildren();
  for (let digit = 0; digit < 10; digit += 1) {
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `<span>${digit}</span><div class="bar-track"><div class="bar-fill"></div></div><span class="prob-value">—</span>`;
    probabilityList.appendChild(row);
  }
}

function setStatus(message, state = "") {
  statusText.className = `status ${state}`.trim();
  statusText.lastChild.textContent = ` ${message}`;
}

function resetResult() {
  digitText.textContent = "?";
  confidenceText.textContent = "—";
  renderProbabilityRows();
}

setupCanvas();
renderProbabilityRows();

function getPosition(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) * (canvas.width / rect.width),
    y: (event.clientY - rect.top) * (canvas.height / rect.height)
  };
}

canvas.addEventListener("pointerdown", (event) => {
  event.preventDefault();
  drawing = true;
  hasDrawn = true;
  canvas.setPointerCapture(event.pointerId);
  const point = getPosition(event);
  ctx.beginPath();
  ctx.moveTo(point.x, point.y);
  ctx.lineTo(point.x + 0.1, point.y + 0.1);
  ctx.stroke();
  schedulePrediction();
});

canvas.addEventListener("pointermove", (event) => {
  if (!drawing) return;
  const point = getPosition(event);
  ctx.lineTo(point.x, point.y);
  ctx.stroke();
  schedulePrediction();
});

function stopDrawing() {
  if (!drawing) return;
  drawing = false;
  ctx.beginPath();
  if (hasDrawn) schedulePrediction();
}

canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);

function schedulePrediction() {
  clearTimeout(predictionTimer);
  predictionTimer = setTimeout(predict, 260);
}

async function predict() {
  if (!hasDrawn) return;
  if (requestInProgress) {
    rerunRequested = true;
    return;
  }

  requestInProgress = true;
  const requestId = ++lastRequestId;
  setStatus("Reading your sketch…", "is-loading");
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: canvas.toDataURL("image/png") })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Prediction failed. Check that the model is ready.");

    if (requestId === lastRequestId && hasDrawn) {
      if (result.prediction === null) {
        setStatus("Draw a digit inside the canvas.");
      } else {
        digitText.textContent = result.prediction;
        confidenceText.textContent = `${(result.probabilities[result.prediction] * 100).toFixed(1)}%`;
        updateProbabilities(result.probabilities);
        setStatus("Prediction updated.");
      }
    }
  } catch (error) {
    if (requestId === lastRequestId) setStatus(error.message, "is-error");
  } finally {
    requestInProgress = false;
    if (rerunRequested) {
      rerunRequested = false;
      predict();
    }
  }
}

function updateProbabilities(probabilities) {
  const winner = Math.max(...probabilities);
  [...probabilityList.children].forEach((row, digit) => {
    const probability = probabilities[digit] * 100;
    row.classList.toggle("is-top", probabilities[digit] === winner);
    row.querySelector(".bar-fill").style.width = `${probability.toFixed(2)}%`;
    row.querySelector(".prob-value").textContent = `${probability.toFixed(1)}%`;
  });
}

clearBtn.addEventListener("click", () => {
  clearTimeout(predictionTimer);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  setupCanvas();
  hasDrawn = false;
  lastRequestId += 1;
  rerunRequested = false;
  resetResult();
  setStatus("Canvas cleared. Draw a digit.");
});

predictBtn.addEventListener("click", predict);