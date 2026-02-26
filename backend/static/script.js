// Use relative URL so it works from the same origin as Flask
const API_URL = "/predict";

// Connect to Socket.IO for realtime updates
const socket = io();
let socketId = null;
socket.on("connect", () => {
  socketId = socket.id;
  console.log("Socket.IO connected, id=", socketId);
});

const fileInput = document.getElementById("fileInput");
const audioPreviewWrapper = document.getElementById("audioPreviewWrapper");
const audioPreview = document.getElementById("audioPreview");
const predictBtn = document.getElementById("predictBtn");
const loadingSpinner = document.getElementById("loadingSpinner");
const resultCard = document.getElementById("resultCard");
const resultGenre = document.getElementById("resultGenre");
const resultConfidence = document.getElementById("resultConfidence");
const resultSegments = document.getElementById("resultSegments");
const errorAlert = document.getElementById("errorAlert");

let currentFile = null;

// Utility: show/hide elements
function showElement(el) {
  el.classList.remove("d-none");
}

function hideElement(el) {
  el.classList.add("d-none");
}

function setLoading(isLoading) {
  if (isLoading) {
    showElement(loadingSpinner);
    predictBtn.disabled = true;
  } else {
    hideElement(loadingSpinner);
    // Re-enable only if we still have a file
    predictBtn.disabled = !currentFile;
  }
}

function clearResult() {
  hideElement(resultCard);
  resultGenre.textContent = "-";
  resultConfidence.textContent = "- %";
  resultSegments.textContent = "-";
}

function showError(message) {
  if (!message) {
    hideElement(errorAlert);
    errorAlert.textContent = "";
    return;
  }
  errorAlert.textContent = message;
  showElement(errorAlert);
}

// Handle file selection
fileInput.addEventListener("change", () => {
  showError("");
  clearResult();

  const files = fileInput.files;
  if (!files || files.length === 0) {
    currentFile = null;
    audioPreview.src = "";
    hideElement(audioPreviewWrapper);
    predictBtn.disabled = true;
    return;
  }

  const file = files[0];
  currentFile = file;

  // Basic client-side type check
  const allowedTypes = ["audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp3"];
  if (file.type && !allowedTypes.includes(file.type)) {
    showError("Unsupported file type. Please upload a WAV or MP3 file.");
    audioPreview.src = "";
    hideElement(audioPreviewWrapper);
    predictBtn.disabled = true;
    return;
  }

  const url = URL.createObjectURL(file);
  audioPreview.src = url;
  showElement(audioPreviewWrapper);
  predictBtn.disabled = false;
});

// Handle Predict button click
predictBtn.addEventListener("click", async () => {
  showError("");
  clearResult();

  if (!currentFile) {
    showError("Please select an audio file first.");
    return;
  }

  const formData = new FormData();
  formData.append("file", currentFile);
  // Attach the Socket.IO sid so the server can emit progress to this client
  if (socketId) {
    formData.append("sid", socketId);
  }

  setLoading(true);

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      body: formData,
    });

    const data = await response.json().catch(() => null);

    if (!response.ok) {
      const message =
        (data && (data.error || data.details)) ||
        `Request failed with status ${response.status}`;
      showError(message);
      return;
    }

    // For REST-only clients we'll still receive a final JSON payload; however
    // realtime clients will get progress via Socket.IO. If we received a final
    // payload here, show it as a fallback.
    if (data && typeof data.predicted_genre !== "undefined") {
      resultGenre.textContent = data.predicted_genre;
      resultConfidence.textContent = `${Number(data.confidence).toFixed(2)} %`;
      resultSegments.textContent = data.segments_analyzed;
      hideElement(errorAlert);
      showElement(resultCard);
    }
  } catch (err) {
    console.error(err);
    showError("Network error. Please ensure the backend is running.");
  } finally {
    setLoading(false);
  }
});

// Listen for realtime progress updates from the server
socket.on("prediction_progress", (payload) => {
  if (!payload) return;
  resultGenre.textContent = payload.predicted_genre || "-";
  resultConfidence.textContent = `${Number(payload.confidence || 0).toFixed(2)} %`;
  resultSegments.textContent = payload.segments_analyzed || "-";
  showElement(resultCard);
});

socket.on("prediction_result", (payload) => {
  if (!payload) return;
  resultGenre.textContent = payload.predicted_genre || "-";
  resultConfidence.textContent = `${Number(payload.confidence || 0).toFixed(2)} %`;
  resultSegments.textContent = payload.segments_analyzed || "-";
  hideElement(errorAlert);
  showElement(resultCard);
  // Final result received — stop loading state
  setLoading(false);
});

