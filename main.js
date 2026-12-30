"use strict";

const MODEL_BASE = "https://teachablemachine.withgoogle.com/models/GBK9fSq2R/";
const LOAD_TIMEOUT = 45000;

const $ = id => document.getElementById(id);
const video = $("video");
const shot = $("shot");
const captureBtn = $("capture");
const identifyBtn = $("identify");
const flipBtn = $("flip");

let model = null;
let labels = [];
let stream = null;
let facing = "environment";
let cameraRequest = 0;
let hasShot = false;
let busy = false;

/* ---------- model ---------- */

function modelState(kind, text) {
  $("model-status").className = "status " + kind;
  $("model-text").textContent = text;
  $("model-retry").hidden = kind !== "error";
}

function withTimeout(promise, ms) {
  let timer;
  const limit = new Promise((_, reject) => { timer = setTimeout(() => reject(new Error("timed out")), ms); });
  return Promise.race([promise, limit]).finally(() => clearTimeout(timer));
}

async function fetchModel() {
  const response = await fetch(MODEL_BASE + "metadata.json");
  if (!response.ok) throw new Error("metadata " + response.status);
  const meta = await response.json();
  const loaded = await tf.loadLayersModel(MODEL_BASE + "model.json");
  tf.tidy(() => loaded.predict(tf.zeros([1, 224, 224, 3]))); // warm up
  return { loaded, names: meta.labels };
}

async function loadModel() {
  modelState("", "Loading the model…");
  if (!window.tf) {
    modelState("error", "The recognition library did not download. Check your connection and reload the page.");
    return;
  }
  try {
    const { loaded, names } = await withTimeout(fetchModel(), LOAD_TIMEOUT);
    model = loaded;
    labels = names;
    modelState("ready", "Model ready.");
  } catch (error) {
    console.warn("Model load failed:", error);
    modelState("error", "The model could not be loaded, so nothing can be identified right now.");
  }
  refresh();
}

/* ---------- camera ---------- */

function cameraMessage(text, canRetry) {
  $("camera-message").hidden = !text;
  $("camera-text").textContent = text;
  $("camera-retry").hidden = !canRetry;
}

function stopCamera() {
  cameraRequest++;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.srcObject = null;
}

async function startCamera() {
  stopCamera();
  const request = cameraRequest;
  refresh();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    cameraMessage("This browser cannot open the camera here. You can still use a photo below.", false);
    return;
  }
  if (!hasShot) cameraMessage("Starting the camera… Allow access if your browser asks.", false);
  try {
    const next = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } }
    });
    if (request !== cameraRequest) { next.getTracks().forEach(t => t.stop()); return; }
    stream = next;
    const track = stream.getVideoTracks()[0];
    track.addEventListener("ended", () => {
      if (stream !== next) return;
      stopCamera();
      if (!hasShot) cameraMessage("The camera stopped.", true);
      refresh();
    });
    video.srcObject = stream;
    await video.play().catch(() => {});
    if (request !== cameraRequest) return;
    // Mirror the preview unless it is the back camera. The captured photo is never mirrored.
    video.classList.toggle("mirror", track.getSettings().facingMode !== "environment");
    if (!hasShot) cameraMessage("", false);
    const devices = await navigator.mediaDevices.enumerateDevices();
    flipBtn.hidden = devices.filter(d => d.kind === "videoinput").length < 2;
  } catch (error) {
    if (request !== cameraRequest) return;
    const why = {
      NotAllowedError: "Camera access was blocked. Allow the camera for this site in your browser settings, then try again. Or use a photo below.",
      SecurityError: "Camera access was blocked. Allow the camera for this site in your browser settings, then try again. Or use a photo below.",
      NotFoundError: "No camera was found. You can still use a photo below.",
      NotReadableError: "The camera is busy in another app. Close it, then try again."
    }[error.name] || "The camera could not start. Try again, or use a photo below.";
    if (!hasShot) cameraMessage(why, true);
  }
  refresh();
}

/* ---------- capture and identify ---------- */

function refresh() {
  captureBtn.disabled = !hasShot && !stream;
  captureBtn.textContent = hasShot ? "Retake" : "Capture";
  captureBtn.classList.toggle("primary", !hasShot);
  identifyBtn.disabled = !hasShot || !model || busy;
  identifyBtn.textContent = busy ? "Looking…" : "Identify";
  flipBtn.disabled = hasShot;
}

// Copy the centre square of a picture into the still canvas.
function takeSquare(source, width, height) {
  const side = Math.min(width, height);
  const ctx = shot.getContext("2d");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, shot.width, shot.height);
  ctx.drawImage(source, (width - side) / 2, (height - side) / 2, side, side, 0, 0, shot.width, shot.height);
  hasShot = true;
  shot.hidden = false;
  cameraMessage("", false);
  clearResult();
  refresh();
}

function clearResult() {
  $("result_object_name").textContent = "—";
  $("result_object_accuracy").textContent = "—";
  $("note").textContent = "";
  document.querySelectorAll("#scores li").forEach(li => {
    li.classList.remove("top");
    li.querySelector("progress").value = 0;
    li.querySelector("output").textContent = "–";
  });
}

captureBtn.addEventListener("click", () => {
  if (hasShot) {
    hasShot = false;
    shot.hidden = true;
    clearResult();
    if (stream) cameraMessage("", false);
    else startCamera();
    refresh();
  } else if (stream && video.videoWidth) {
    takeSquare(video, video.videoWidth, video.videoHeight);
  }
});

identifyBtn.addEventListener("click", async () => {
  if (!hasShot || !model || busy) return;
  busy = true;
  refresh();
  await new Promise(resolve => setTimeout(resolve, 30)); // let "Looking…" paint
  try {
    // Shrink on a canvas and scale to -1..1, the same way Teachable Machine's own library does.
    const small = document.createElement("canvas");
    small.width = small.height = 224;
    small.getContext("2d").drawImage(shot, 0, 0, 224, 224);
    const output = tf.tidy(() => model.predict(tf.browser.fromPixels(small).toFloat().div(127.5).sub(1).expandDims(0)));
    const scores = await output.data();
    output.dispose();
    show(Array.from(scores, (confidence, i) => ({ label: labels[i], confidence })));
  } catch (error) {
    console.error(error);
    $("note").textContent = "That photo could not be read. Take another and try again.";
  }
  busy = false;
  refresh();
});

function show(results) {
  const best = results.reduce((a, b) => (b.confidence > a.confidence ? b : a));
  $("result_object_name").textContent = best.label;
  $("result_object_accuracy").textContent = percent(best.confidence);
  $("note").textContent = best.confidence < 0.7 ? "Not very sure. Try a plain background and fill more of the frame." : "";
  for (const { label, confidence } of results) {
    const li = document.querySelector(`#scores li[data-label="${label}"]`);
    if (!li) continue;
    li.classList.toggle("top", label === best.label);
    li.querySelector("progress").value = confidence;
    li.querySelector("output").textContent = percent(confidence);
  }
}

const percent = value => (value * 100).toFixed(1) + "%";

$("file").addEventListener("change", async event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
    takeSquare(image, image.naturalWidth, image.naturalHeight);
  } catch {
    $("note").textContent = "That file is not a picture this browser can open.";
  }
  URL.revokeObjectURL(url);
});

flipBtn.addEventListener("click", () => {
  facing = facing === "environment" ? "user" : "environment";
  startCamera();
});
$("camera-retry").addEventListener("click", startCamera);
$("model-retry").addEventListener("click", loadModel);

// Release the camera while the page is in the background.
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { stopCamera(); refresh(); }
  else startCamera();
});

startCamera();
loadModel();
