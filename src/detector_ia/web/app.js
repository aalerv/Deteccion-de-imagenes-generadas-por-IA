// Interfaz del detector: envia cada imagen a POST /detectar y pinta una tarjeta con el veredicto.

const EXTENSIONES = ["jpg", "jpeg", "jfif", "png", "webp", "bmp", "gif", "tif", "tiff", "heic", "heif", "avif"];
const ZONA_DUDOSA = 0.10;   // aviso de confianza baja si |p - umbral| < 0,10
const SIMULTANEAS = 2;      // peticiones a la vez

const $ = (s) => document.querySelector(s);
const estado = { umbral: 0.35, maxMb: 25, cola: [], activas: 0, hechas: [] };

const fmtPct = (p) => `${Math.round(p * 100)} %`;
const fmtNum = (x, d = 2) => x.toLocaleString("es-ES", { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtTam = (b) => b < 1024 * 1024 ? `${Math.max(1, Math.round(b / 1024))} KB` : `${fmtNum(b / 1048576, 1)} MB`;
const extension = (n) => (n.includes(".") ? n.split(".").pop().toLowerCase() : "");

// ---------------------------------------------------------------- estado del servidor
async function comprobarServidor() {
  const pill = $("#status-pill");
  try {
    const r = await fetch("/salud");
    const j = await r.json();
    if (j.estado !== "ok") throw new Error(j.estado);
    estado.umbral = j.umbral_probabilidad ?? j.umbral ?? estado.umbral;
    estado.maxMb = j.max_mb ?? estado.maxMb;
    $("#stat-umbral").textContent = fmtNum(estado.umbral);
    $("#max-mb").textContent = estado.maxMb;
    pill.className = "pill pill-live";
    pill.textContent = `Modelo listo · ${j.dispositivo === "cuda" ? "GPU" : "CPU"}`;
  } catch (e) {
    pill.className = "pill pill-error";
    pill.textContent = "Sin conexión con el modelo";
  }
}

// ---------------------------------------------------------------- entrada de archivos
function añadir(archivos) {
  const lista = [...archivos].filter(Boolean);
  if (!lista.length) return;
  $("#results-section").hidden = false;
  for (const f of lista) {
    const tarjeta = crearTarjeta(f);
    $("#results").append(tarjeta.el);
    const ext = extension(f.name);
    if (f.size > estado.maxMb * 1048576) {
      tarjeta.error(`El archivo pesa ${fmtTam(f.size)} y el máximo es ${estado.maxMb} MB.`);
      continue;
    }
    if (!f.type.startsWith("image/") && !EXTENSIONES.includes(ext)) {
      tarjeta.error("No parece una imagen. Formatos admitidos: JPEG, PNG, WEBP, BMP, GIF, TIFF, HEIC y AVIF.");
      continue;
    }
    estado.cola.push({ f, tarjeta });
  }
  siguiente();
}

function siguiente() {
  while (estado.activas < SIMULTANEAS && estado.cola.length) {
    const { f, tarjeta } = estado.cola.shift();
    estado.activas++;
    analizar(f, tarjeta).finally(() => { estado.activas--; siguiente(); });
  }
}

async function analizar(f, tarjeta) {
  const datos = new FormData();
  datos.append("archivo", f, f.name || "imagen.png");
  try {
    const r = await fetch("/detectar", { method: "POST", body: datos });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) {
      const motivo = r.status === 415 ? "Formato no reconocido como imagen."
        : r.status === 413 ? `Archivo demasiado grande (máximo ${estado.maxMb} MB).`
        : (j.detail || `Error ${r.status} del servidor.`);
      tarjeta.error(motivo);
      return;
    }
    tarjeta.resultado(j);
  } catch (e) {
    tarjeta.error("No se pudo contactar con el servidor. ¿Sigue abierta la ventana de la API?");
  }
}

// ---------------------------------------------------------------- tarjetas
function crearTarjeta(f) {
  const el = $("#tpl-card").content.firstElementChild.cloneNode(true);
  el.classList.add("loading");
  const img = el.querySelector("img");
  const fallback = el.querySelector(".thumb-fallback");
  const ext = extension(f.name) || (f.type.split("/")[1] || "img");
  el.querySelector(".fname").textContent = f.name || "Imagen pegada";
  el.querySelector(".fname").title = f.name || "";
  const chips = el.querySelector(".chips");
  const chip = (t) => { const s = document.createElement("span"); s.className = "chip"; s.textContent = t; chips.append(s); return s; };
  const chipFormato = chip(ext.toUpperCase());
  chip(fmtTam(f.size));

  const url = URL.createObjectURL(f);
  img.src = url;
  img.alt = f.name || "Imagen analizada";
  img.onerror = () => { img.hidden = true; fallback.hidden = false; fallback.querySelector("span").textContent = ext.toUpperCase(); };

  // marca del umbral en el indicador circular
  el.querySelector(".g-mark").setAttribute("transform", `rotate(${estado.umbral * 360} 60 60)`);

  const kicker = el.querySelector(".v-kicker");
  const label = el.querySelector(".v-label");
  const nota = el.querySelector(".note");
  const valor = el.querySelector(".g-value");
  const pct = el.querySelector(".g-pct");

  return {
    el,
    resultado(j) {
      el.classList.remove("loading");
      const p = j.probabilidad_ia;
      const ia = j.veredicto === "ia";
      const duda = j.veredicto === "dudosa";
      el.classList.add(duda ? "is-doubt" : ia ? "is-ai" : "is-real");
      kicker.textContent = "Veredicto";
      label.textContent = duda ? "Dudosa" : ia ? "Generada por IA" : "Real";
      if (j.formato) chipFormato.textContent = j.formato === "MPO" ? "JPEG" : j.formato;
      if (j.dimensiones) chip(`${j.dimensiones[0]} × ${j.dimensiones[1]}`);
      requestAnimationFrame(() => { valor.style.strokeDashoffset = String(314.16 * (1 - p)); });
      animarNumero(pct, p);
      const umbral = j.umbral_probabilidad ?? j.umbral ?? estado.umbral;
      el.querySelector(".g-mark").setAttribute("transform", `rotate(${umbral * 360} 60 60)`);
      if (duda) {
        nota.hidden = false;
        nota.className = "note small low";
        nota.textContent = `El detector no se decide (${fmtPct(p)}). En validación, las imágenes en esta franja aciertan mucho menos: no la des por real ni por IA.`;
      } else if (!j.franja_dudosa && Math.abs(p - umbral) < ZONA_DUDOSA) {
        nota.hidden = false;
        nota.className = "note small low";
        nota.textContent = `Confianza baja: ${fmtPct(p)} está cerca del umbral (${fmtPct(umbral)}). Tómalo con cautela.`;
      }
      estado.hechas.push(duda ? "dudosa" : ia);
      resumen();
    },
    error(motivo) {
      el.classList.remove("loading");
      el.classList.add("is-error");
      kicker.textContent = "No analizada";
      label.textContent = "Error";
      pct.textContent = "–";
      nota.hidden = false;
      nota.className = "note small err";
      nota.textContent = motivo;
    },
  };
}

function animarNumero(nodo, p) {
  const fin = Math.round(p * 100);
  const t0 = performance.now();
  const paso = (t) => {
    const k = Math.min(1, (t - t0) / 900);
    const e = 1 - Math.pow(1 - k, 3);
    nodo.textContent = `${Math.round(fin * e)}%`;
    if (k < 1) requestAnimationFrame(paso);
  };
  requestAnimationFrame(paso);
}

function resumen() {
  const n = estado.hechas.length;
  const ia = estado.hechas.filter((v) => v === true).length;
  const du = estado.hechas.filter((v) => v === "dudosa").length;
  const re = n - ia - du;
  $("#summary").textContent = `${n} analizada${n === 1 ? "" : "s"} · ${ia} generada${ia === 1 ? "" : "s"} por IA · ${re} real${re === 1 ? "" : "es"}` + (du ? ` · ${du} dudosa${du === 1 ? "" : "s"}` : "");
}

// ---------------------------------------------------------------- eventos
const zona = $("#dropzone");
const entrada = $("#file-input");
entrada.addEventListener("change", () => { añadir(entrada.files); entrada.value = ""; });
zona.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); entrada.click(); } });
["dragenter", "dragover"].forEach((t) => window.addEventListener(t, (e) => { e.preventDefault(); zona.classList.add("over"); }));
["dragleave", "dragend"].forEach((t) => window.addEventListener(t, (e) => { if (!e.relatedTarget) zona.classList.remove("over"); }));
window.addEventListener("drop", (e) => { e.preventDefault(); zona.classList.remove("over"); añadir(e.dataTransfer.files); });
window.addEventListener("paste", (e) => {
  const archivos = [...(e.clipboardData?.items || [])].filter((i) => i.kind === "file").map((i) => i.getAsFile());
  if (archivos.length) { e.preventDefault(); añadir(archivos); }
});
$("#clear").addEventListener("click", () => {
  estado.cola = [];
  estado.hechas = [];
  $("#results").querySelectorAll("img").forEach((i) => i.src.startsWith("blob:") && URL.revokeObjectURL(i.src));
  $("#results").replaceChildren();
  $("#summary").textContent = "";
  $("#results-section").hidden = true;
});

comprobarServidor();
