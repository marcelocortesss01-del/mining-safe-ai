import { InferenceEngine } from "inferencejs";
import { jsPDF } from "jspdf";

const MODEL = "ppe-detection-anyi0/3";
const THRESHOLD = 0.20;
const thresholds = {helmet:0.35, glove:0.20, glass:0.25, vest:0.35, boots:0.20};
let auxiliary = null;
let auxiliaryError = "";
const AUX_MODEL = "ppe-vum8g";
function statusSuffix() { return auxiliaryError || auxiliary === null ? " | V7.1: auxiliar no disponible: " + (auxiliaryError || "sin iniciar") : " | V7.1: dos modelos activos"; }
const aliases = {
 helmet: ["helmet","helmets","hardhat","hard hat","hard hats","safety helmet","casco"],
 glove: ["glove","gloves","safety glove","safety gloves","protective gloves","work gloves","hand gloves","guante","guantes"],
 glass: ["glass","glasses","goggle","goggles","safety glasses","safety goggles","eye protection","lentes"],
 vest: ["vest","vests","safety vest","reflective vest","high visibility vest","chaleco"],
 boots: ["boot","boots","safety boot","safety boots","work boot","work boots","safety shoe","safety shoes","protective footwear","bototo","bototos","botas de seguridad"]
};
function canonical(raw) {
 const name = String(raw ?? "").toLowerCase().trim().replace(/[_-]+/g," ").replace(/\s+/g," ");
 return Object.keys(aliases).find(k => aliases[k].includes(name)) || null;
}
const diagnostic = document.createElement("details");
diagnostic.open = true;
const diagTitle = document.createElement("summary");
diagTitle.textContent = "V7.1 - Diagnóstico de predicciones originales";
const diagText = document.createElement("pre");
diagText.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;max-height:240px;overflow:auto";
diagnostic.append(diagTitle,diagText);
function showRaw(main, extra) {
 if (!diagnostic.isConnected) document.getElementById("status").after(diagnostic);
 const lines = (name, list) => name + ": " + (list.length ? list.map(p => `${String(p.class ?? "sin etiqueta")} | ${Number.isFinite(p.confidence) ? Math.round(p.confidence*100)+"%" : "sin confianza"} | ${canonical(p.class) || "no asociada"}`).join("\n") : "sin predicciones devueltas");
 diagText.textContent = lines("Principal",main)+"\n\n"+lines("Auxiliar",extra)+(auxiliaryError ? "\nError: "+auxiliaryError : "");
}
const LIMIT = 50;
const PPE = [
  ["helmet", "Casco"],
  ["glove", "Guantes"],
  ["glass", "Gafas de seguridad"],
  ["vest", "Chaleco reflectante"],
  ["boots", "Botas de seguridad"]
];
const labels = new Map(PPE);
const $ = (id) => document.getElementById(id);
const video = $("video");
const preview = $("preview");
const overlay = preview.getContext("2d");
const frame = document.createElement("canvas");
const frameCtx = frame.getContext("2d");
const engine = new InferenceEngine();
const formatDate = new Intl.DateTimeFormat("es", {
  dateStyle: "medium", timeStyle: "short"
});

let worker = null;
let workerKey = "";
let stream = null;
let busy = false;
let saving = false;
let timer;
let epoch = 0;
let latest = null;

function message(text) {
  $("status").textContent = text;
}

function controls() {
  $("start").disabled = busy || !!stream;
  $("stop").disabled = !stream;
  $("photo").disabled = busy || !!stream;
  $("key").disabled = busy || !!stream;
  $("save").disabled = saving || !latest;
}

function renderIndicators(result) {
  $("score").textContent = result
    ? `EPP detectado: ${result.score} % (${result.score / 20}/5)`
    : "EPP detectado: —";
  $("indicators").replaceChildren(...PPE.map(([key, label]) => {
    const percent = result?.items.find((item) => item.key === key)?.percent ?? null;
    const li = document.createElement("li");
    li.className = !result ? "neutral" : percent === null ? "miss" : "ok";
    const name = document.createElement("strong");
    const detail = document.createElement("span");
    name.textContent = label;
    detail.textContent = !result ? "Sin evaluar"
      : percent === null ? "No detectado" : `Detectado · ${percent} %`;
    li.append(name, detail);
    return li;
  }));
}

function clearResult() {
  latest = null;
  overlay.clearRect(0, 0, preview.width, preview.height);
  renderIndicators(null);
  controls();
}

function readKey() {
  const key = $("key").value.trim();
  if (!/^rf_[A-Za-z0-9_-]+$/.test(key)) {
    throw new Error("Ingrese una clave publicable válida de Roboflow.");
  }
  return key;
}

async function loadModel(key) {
  if (worker !== null && auxiliary !== null && key === workerKey) return;
  message("V7: cargando modelo principal…");
  if (auxiliary !== null) { await engine.stopWorker(auxiliary); auxiliary = null; }
  if (worker !== null) { await engine.stopWorker(worker); worker = null; }
  worker = await engine.startWorker("ppe-detection-anyi0", 3, key);
  workerKey = key;
  auxiliaryError = "";
  message("V7: cargando detector de guantes y calzado…");
  try { auxiliary = await engine.startWorker(AUX_MODEL, 2, key); }
  catch (error) { auxiliaryError = error.message || String(error); }
}

function drawDetections(predictions, capturedAt) {
  if (!Array.isArray(predictions)) {
    throw new Error("El modelo devolvió un formato inesperado.");
  }
  const width = frame.width, height = frame.height;
  if (preview.width !== width || preview.height !== height) {
    preview.width = width;
    preview.height = height;
  }
  overlay.drawImage(frame, 0, 0);
  const best = new Map();
  const size = Math.max(13, Math.round(width / 42));
  overlay.font = `bold ${size}px system-ui`;
  overlay.lineWidth = Math.max(2, width / 280);

  for (const p of predictions) {
    const key = canonical(p.class);
    const label = labels.get(key);
    const { bbox, confidence } = p;
    if (!label || !bbox || !Number.isFinite(confidence)
        || confidence < (thresholds[key] ?? 1) || confidence > 1) continue;

    const { x, y, width: w, height: h } = bbox;
    if (![x, y, w, h].every(Number.isFinite) || w <= 0 || h <= 0) continue;
    const left = Math.max(0, x - w / 2);
    const top = Math.max(0, y - h / 2);
    const right = Math.min(width, x + w / 2);
    const bottom = Math.min(height, y + h / 2);
    if (right <= left || bottom <= top) continue;
    best.set(key, Math.max(best.get(key) ?? 0, confidence));

    overlay.strokeStyle = "#8affb1";
    overlay.strokeRect(left, top, right - left, bottom - top);
    const text = `${label} ${Math.round(confidence * 100)} %`;
    const pad = 4;
    const tagWidth = Math.min(width, overlay.measureText(text).width + pad * 2);
    const tx = Math.max(0, Math.min(left, width - tagWidth));
    const ty = Math.max(0, top - size - pad * 2);
    overlay.fillStyle = "#10251b";
    overlay.fillRect(tx, ty, tagWidth, size + pad * 2);
    overlay.fillStyle = "#ffffff";
    overlay.fillText(text, tx + pad, ty + size + 1, Math.max(1, tagWidth - pad * 2));
  }

  latest = {
    capturedAt,
    thresholds: {...thresholds},
    auxModel: auxiliary !== null && !auxiliaryError ? AUX_MODEL + "/2" : null,
    score: best.size * 20,
    items: PPE.map(([key, label]) => ({
      key, label, percent: best.has(key) ? Math.round(best.get(key) * 100) : null
    }))
  };
  renderIndicators(latest);
  controls();
}

async function analyze(source, token) {
  const w = source.videoWidth ?? source.width;
  const h = source.videoHeight ?? source.height;
  if (!w || !h) throw new Error("No hay imagen para analizar.");
  const scale = Math.min(1, 960 / Math.max(w, h));
  frame.width = Math.max(1, Math.round(w * scale));
  frame.height = Math.max(1, Math.round(h * scale));
  frameCtx.drawImage(source, 0, 0, frame.width, frame.height);
  const capturedAt = new Date().toISOString();
  const bitmap = await createImageBitmap(frame);
  try {
    if (token !== epoch) return;
    const predictions = await engine.infer(worker, bitmap, [
      { scoreThreshold: THRESHOLD, iouThreshold: 0.5, maxNumBoxes: 50 }
    ]);
    if (token !== epoch) return;
    const combined = [...predictions];
    let rawExtra = [];
    if (auxiliary !== null) {
      const second = await createImageBitmap(frame);
      try {
        const extra = await engine.infer(auxiliary, second, [{scoreThreshold:0.20,iouThreshold:0.5,maxNumBoxes:50}]);
        rawExtra = extra;
        for (const p of extra) {
          const key = canonical(p.class);
          if (key === "glove" || key === "boots") combined.push({...p,class:key});
        }
        auxiliaryError = "";
      } catch (error) { auxiliaryError = error.message || String(error); }
      finally { second.close(); }
    }
    if (token === epoch) { showRaw(predictions, rawExtra); drawDetections(combined, capturedAt); message("Análisis actualizado" + statusSuffix()); }
  } finally {
    bitmap.close();
  }
}

function stopCamera() {
  epoch++;
  clearTimeout(timer);
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
  controls();
}

async function loop(token) {
  if (token !== epoch || !stream) return;
  busy = true;
  controls();
  try {
    if (video.readyState >= 2) await analyze(video, token);
  } catch (error) {
    if (token === epoch) {
      stopCamera();
      clearResult();
      message(`Error al analizar la cámara: ${error.message}`);
    }
  } finally {
    busy = false;
    controls();
  }
  if (token === epoch && stream) {
    timer = setTimeout(() => loop(token), 140);
  }
}

$("start").onclick = async () => {
  if (busy || stream) return;
  const token = ++epoch;
  busy = true;
  clearResult();
  try {
    const key = readKey();
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Abra la página HTTPS en Safari.");
    }
    message("Solicitando acceso a la cámara trasera…");
    const camera = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "environment" }, width: { ideal: 960 } }
    });
    if (token !== epoch) {
      camera.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = camera;
    camera.getVideoTracks().forEach((track) => {
      track.addEventListener("ended", () => {
        if (stream !== camera) return;
        stopCamera();
        message("Se interrumpió la cámara. Puede volver a iniciarla.");
      });
    });
    video.srcObject = stream;
    controls();
    await video.play();
    if (token !== epoch) return;
    await loadModel(key);
    if (token === epoch) message("Cámara activa. Acerque el EPP pequeño a la lente." + statusSuffix());
  } catch (error) {
    if (token === epoch) {
      stopCamera();
      message(`No se pudo iniciar: ${error.message}`);
    }
  } finally {
    busy = false;
    controls();
    if (token === epoch && stream) loop(token);
  }
};

$("stop").onclick = () => {
  stopCamera();
  message(latest
    ? "Cámara detenida. Puede guardar el último fotograma analizado."
    : "Cámara detenida.");
};

$("photo").onchange = async (event) => {
  const file = event.target.files?.[0];
  event.target.value = "";
  if (!file || busy || stream) return;
  const token = ++epoch;
  busy = true;
  clearResult();
  let photo;
  try {
    const key = readKey();
    photo = await createImageBitmap(file);
    if (token !== epoch) return;
    await loadModel(key);
    if (token !== epoch) return;
    await analyze(photo, token);
    if (token === epoch) message("Fotografía analizada. Revise y guarde el resultado." + statusSuffix());
  } catch (error) {
    if (token === epoch) {
      message(`No se pudo analizar la foto: ${error.message}. Si es HEIC, pruebe con JPG o PNG.`);
    }
  } finally {
    photo?.close();
    busy = false;
    controls();
  }
};

let databasePromise;
function database() {
  if (!databasePromise) {
    databasePromise = new Promise((resolve, reject) => {
      const request = indexedDB.open("mining-safe-ai-ppe-demo", 1);
      request.onupgradeneeded = () => {
        request.result.createObjectStore("inspections", {
          keyPath: "id", autoIncrement: true
        });
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    }).catch((error) => {
      databasePromise = null;
      throw error;
    });
  }
  return databasePromise;
}

async function writeRecord(record) {
  const db = await database();
  return new Promise((resolve, reject) => {
    const tx = db.transaction("inspections", "readwrite");
    const store = tx.objectStore("inspections");
    store.add(record);
    const keys = store.getAllKeys();
    keys.onsuccess = () => {
      const extra = Math.max(0, keys.result.length - LIMIT);
      for (const id of keys.result.slice(0, extra)) store.delete(id);
    };
    tx.oncomplete = () => resolve();
    tx.onabort = () => reject(tx.error ?? new Error("No se pudo guardar el registro."));
  });
}

async function readRecords() {
  const db = await database();
  return new Promise((resolve, reject) => {
    const request = db.transaction("inspections", "readonly")
      .objectStore("inspections").getAll();
    request.onsuccess = () => resolve(request.result.reverse());
    request.onerror = () => reject(request.error);
  });
}

function exportPDF(record) {
  // The evidence JPEG is stored locally and supplied directly to the PDF.
  const doc = new jsPDF({ unit: "mm", format: "a4" });
  const margin = 16;
  const contentWidth = 178;
  doc.setFillColor(24, 35, 43);
  doc.rect(0, 0, 210, 32, "F");
  doc.setTextColor(255, 209, 102);
  doc.setFontSize(22);
  doc.text("MINING SAFE AI", margin, 15);
  doc.setTextColor(255, 255, 255);
  doc.setFontSize(11);
  doc.text("Informe de inspección de EPP", margin, 24);

  doc.setTextColor(24, 35, 43);
  const student = doc.splitTextToSize(`Estudiante: ${record.student}`, contentWidth);
  doc.text(student, margin, 44);
  let y = 44 + student.length * 5;
  doc.text(`Captura: ${formatDate.format(new Date(record.capturedAt))}`, margin, y);
  doc.text(`Modelo: ${MODEL}${record.auxModel ? " + " + record.auxModel : ""}`, margin, y += 6);
  doc.text(record.thresholds ? "Umbrales: casco/chaleco 35%, lentes 25%, guantes/botas 20%" : "Umbral original: 35%", margin, y += 6);
  doc.text(`EPP detectado: ${record.score} % (${record.score / 20}/5)`, margin, y += 7);

  y += 3;
  for (const item of record.items) {
    const detail = item.percent === null ? "No detectado" : `Detectado (${item.percent} %)`;
    doc.text(`${item.label}: ${detail}`, margin, y += 6);
  }
  doc.setFontSize(9);
  doc.text("El resultado indica detección visual, no certifica el uso correcto.", margin, y += 8);
  doc.setFontSize(11);
  doc.text("Evidencia fotográfica", margin, y += 9);

  const scale = Math.min(contentWidth / record.width, (277 - y) / record.height);
  doc.addImage(record.jpeg, "JPEG", margin, y + 4,
    record.width * scale, record.height * scale);
  doc.save(`MINING-SAFE-AI-${record.id}.pdf`);
}

async function renderHistory() {
  const records = await readRecords();
  const list = $("history");
  if (!records.length) {
    const li = document.createElement("li");
    li.textContent = "No hay inspecciones guardadas.";
    list.replaceChildren(li);
    return;
  }
  list.replaceChildren(...records.map((record) => {
    const li = document.createElement("li");
    const text = document.createElement("span");
    text.textContent = `${record.student} · ${formatDate.format(new Date(record.capturedAt))} · ${record.score} %`;
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Descargar PDF";
    button.onclick = () => {
      try {
        exportPDF(record);
      } catch (error) {
        message(`No se pudo exportar el PDF: ${error.message}`);
      }
    };
    li.append(text, button);
    return li;
  }));
}

$("save").onclick = async () => {
  if (!latest || saving) return;
  const student = $("student").value.trim();
  if (!student) {
    message("Ingrese el nombre del estudiante antes de guardar.");
    $("student").focus();
    return;
  }
  saving = true;
  controls();
  try {
    // Snapshot the score and annotated image together before the next frame.
    const jpeg = preview.toDataURL("image/jpeg", 0.78);
    if (!jpeg.startsWith("data:image/jpeg")) throw new Error("No se pudo capturar la evidencia.");
    await writeRecord({
      student, ...latest, jpeg, width: preview.width, height: preview.height
    });
    message("Inspección guardada. Descargue el PDF desde el historial.");
    await renderHistory().catch(() => {
      message("Inspección guardada, pero no se pudo actualizar el historial.");
    });
  } catch (error) {
    message(`No se pudo guardar: ${error.message}`);
  } finally {
    saving = false;
    controls();
  }
};

window.addEventListener("pagehide", stopCamera);
renderIndicators(null);
controls();
renderHistory().catch(() => message("El historial local no está disponible en esta sesión."));
