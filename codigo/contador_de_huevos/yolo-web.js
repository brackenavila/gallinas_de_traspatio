// ============================================================================
// yolo-web.js  —  Librería para usar modelos YOLO en el navegador
// ============================================================================
//
// Esta librería encapsula todo el trabajo técnico: cargar el modelo ONNX,
// preprocesar la imagen, ejecutar la inferencia, aplicar NMS (incluyendo
// NMS cross-class para evitar detecciones duplicadas de clases distintas
// sobre el mismo objeto), dibujar las cajas y leer metadatos EXIF.
//
// USO BÁSICO:
//
//   <script type="module">
//     import { YoloWeb } from "./yolo-web.js";
//
//     // 1) Cargar el modelo
//     const detector = await YoloWeb.load("./best26.onnx",
//                                         ["A","B","C","G","M","N","O","R","T","V"],
//                                         640);
//
//     // 2) Detectar objetos en una imagen
//     const detecciones = await detector.detect(miImagen, { confidence: 0.25 });
//     // → [{ type:"G", confidence:0.97, x, y, w, h, classId:3,
//     //      alternatives: [{type:"C", confidence:0.31}, ...] }]
//
//     // 3) Dibujar las cajas sobre un <canvas>
//     detector.draw(canvas, miImagen, detecciones);
//
//     // 4) Leer EXIF de un archivo JPEG
//     const exif = await YoloWeb.parseExif(archivo);
//     // → { Make:"HUAWEI", Model:"ANE-LX3", DateTime:"2026-11-17 ...", ... }
//
//     // 5) Paleta de colores para cada clase (para iconos, badges, etc.)
//     const color = YoloWeb.classColor(classId);
//
//     // 6) Activar cámara
//     detector.startCamera(video, { onFrame: (d) => console.log(d) });
//
// ============================================================================

import * as ort from "./ort.min.mjs";

// Paleta de colores para las clases (índice = classId)
const CLASS_COLORS = [
  "#ef4444", "#f97316", "#eab308", "#22c55e", "#06b6d4",
  "#3b82f6", "#8b5cf6", "#ec4899", "#14b8a6", "#a855f7",
  "#84cc16", "#f43f5e", "#0ea5e9", "#d946ef", "#facc15",
];

export class YoloWeb {
  // ==========================================================================
  // CONSTRUCTOR (interno)
  // ==========================================================================
  constructor(session, classNames, inputSize) {
    this.session = session;
    this.classNames = classNames;
    this.inputSize = inputSize;
    this.cameraStream = null;
    this.cameraLoop = null;
  }

  // ==========================================================================
  // load() — Carga un modelo YOLO desde un archivo .onnx
  //
  // options.onProgress(frac) → callback para reportar progreso de descarga
  //                           (0..1). Útil para mostrar una barra en móvil,
  //                           donde el modelo tarda varios segundos en bajar.
  // options.executionProviders → array de EPs. Default ["webgpu","wasm"] para
  //                              usar GPU cuando esté disponible (mucho más
  //                              rápido en móvil) y caer a WASM si no.
  // ==========================================================================
  static async load(modelUrl, classNames, inputSize = 640, options = {}) {
    ort.env.wasm.wasmPaths = "./";
    ort.env.wasm.numThreads = navigator.hardwareConcurrency || 4;

    // Progreso de descarga del modelo (fetch con ReadableStream)
    const onProgress = options.onProgress || (() => {});
    let modelData;
    try {
      const resp = await fetch(modelUrl);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const total = +resp.headers.get("Content-Length") || 0;
      if (resp.body && total) {
        const reader = resp.body.getReader();
        const chunks = [];
        let received = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          received += value.length;
          onProgress(received / total);
        }
        modelData = new Blob(chunks);
      } else {
        modelData = await resp.blob();
        onProgress(1);
      }
    } catch (e) {
      onProgress(1);
      modelData = await (await fetch(modelUrl)).blob();
    }
    const modelArrayBuffer = await modelData.arrayBuffer();

    // Execution providers: WebGPU primero (si está disponible), fallback WASM
    const eps = options.executionProviders || ["webgpu", "wasm"];
    let session = null;
    let lastErr = null;
    for (const ep of eps) {
      try {
        session = await ort.InferenceSession.create(modelArrayBuffer, {
          executionProviders: [ep],
          graphOptimizationLevel: "all",
        });
        console.log(`YoloWeb: modelo cargado con EP="${ep}"`);
        break;
      } catch (e) {
        console.warn(`YoloWeb: EP="${ep}" falló:`, e.message);
        lastErr = e;
      }
    }
    if (!session) throw lastErr || new Error("No se pudo cargar el modelo");
    return new YoloWeb(session, classNames, inputSize);
  }

  // ==========================================================================
  // detect() — Detecta objetos en una imagen
  //
  // options:
  //   confidence    → umbral mínimo de confianza (0.25 por defecto)
  //   iou           → umbral de IoU para NMS (0.45 por defecto)
  //   crossClassNMS → si true (default), suprime cajas solapadas aunque sean
  //                   de clases distintas (evita contar el mismo objeto 2 veces
  //                   como clases distintas). Las clases descartadas se guardan
  //                   en `alternatives` de la caja ganadora.
  //   topK          → cuántas clases alternativas guardar por caja (3)
  // ==========================================================================
  async detect(image, options = {}) {
    const confidence    = options.confidence    ?? 0.25;
    const iou           = options.iou           ?? 0.45;
    const crossClassNMS = options.crossClassNMS ?? true;
    const topK          = options.topK          ?? 3;

    const w = image.width || image.videoWidth || image.naturalWidth;
    const h = image.height || image.videoHeight || image.naturalHeight;
    if (!w || !h) throw new Error("Imagen no válida o sin dimensiones");

    const { tensor, ratio, padX, padY } = this._preprocess(image, w, h);

    const inputName = this.session.inputNames[0];
    const inputTensor = new ort.Tensor("float32", tensor, [
      1, 3, this.inputSize, this.inputSize,
    ]);
    const outputs = await this.session.run({ [inputName]: inputTensor });

    const rawDetections = this._decode(outputs, ratio, padX, padY, confidence, topK);
    return this._nms(rawDetections, iou, crossClassNMS);
  }

  // ==========================================================================
  // draw() — Dibuja las cajas en un canvas
  //
  // La etiqueta principal va DENTRO de la caja (arriba). Las clases
  // alternativas descartadas se listan en vertical debajo de la etiqueta
  // principal, en texto del MISMO tamaño que el principal (legibilidad).
  //
  // options.classColors → array de colores (uno por classId) que pisa la
  //                       paleta por defecto. Útil cuando el usuario
  //                       personaliza los colores desde la UI.
  // options.maxSize → si la imagen excede este tamaño (px), el canvas se
  //                   escala proporcionalmente para rendir más rápido.
  //                   Útil con fotos grandes (4608×3456 → ~1600px).
  // ==========================================================================
  draw(canvas, image, detections, options = {}) {
    // Priorizar naturalWidth/Height (dimensión real de la imagen) sobre
    // width/height (que en un <img> del DOM reflejan el tamaño CSS).
    const w = image.naturalWidth || image.videoWidth || image.width;
    const h = image.naturalHeight || image.videoHeight || image.height;
    if (!w || !h) {
      // Sin dimensiones aún: reintentar cuando la imagen cargue
      if (image.addEventListener) {
        image.addEventListener("load", () => this.draw(canvas, image, detections, options), { once: true });
      }
      return;
    }
    // Escalar el canvas si la imagen es muy grande (rendimiento)
    const maxSize = options.maxSize || 0;
    let scale = 1;
    if (maxSize > 0 && Math.max(w, h) > maxSize) {
      scale = maxSize / Math.max(w, h);
    }
    const cw = Math.round(w * scale);
    const ch = Math.round(h * scale);
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);
    ctx.scale(scale, scale); // dibujar en coordenadas originales

    const lineWidth = Math.max(2, Math.round(Math.min(w, h) / 250));
    const fontSize  = Math.max(14, Math.round(Math.min(w, h) / 35));
    const altSize   = fontSize; // 1.7: mismo tamaño que el principal (legibilidad)
    const palette   = options.classColors || CLASS_COLORS;

    for (const d of detections) {
      const color = palette[d.classId % palette.length];
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.strokeRect(d.x, d.y, d.w, d.h);

      // --- Etiqueta principal DENTRO de la caja (esquina superior izquierda)
      const label = `${d.type} ${(d.confidence * 100).toFixed(0)}%`;
      ctx.font = `bold ${fontSize}px sans-serif`;
      const tw = ctx.measureText(label).width;
      const lh = fontSize + 6;
      const lw = tw + 12;

      // Fondo semitransparente del color de la clase
      ctx.fillStyle = color;
      // Limitar el ancho de la etiqueta al ancho de la caja
      const labelW = Math.min(lw, d.w);
      const labelH = lh;
      ctx.fillRect(d.x, d.y, labelW, labelH);
      ctx.fillStyle = "#fff";
      // Recortar texto si no cabe
      const textX = d.x + 6;
      const textY = d.y + fontSize + 1;
      if (lw <= d.w) {
        ctx.fillText(label, textX, textY);
      } else {
        // Texto truncado con elipsi
        const truncated = this._truncate(ctx, label, d.w - 12);
        ctx.fillText(truncated, textX, textY);
      }

      // --- Clases alternativas en vertical debajo de la etiqueta principal
      // Mismo tamaño de fuente que la principal (legibilidad 1.7).
      if (d.alternatives && d.alternatives.length > 0) {
        ctx.font = `bold ${altSize}px sans-serif`;
        let ay = d.y + labelH + 2;
        for (const alt of d.alternatives) {
          const altLabel = `${alt.type} ${(alt.confidence * 100).toFixed(0)}%`;
          const atw = ctx.measureText(altLabel).width;
          const alw = Math.min(atw + 10, d.w);
          // Fondo atenuado (oscuro semitransparente)
          ctx.fillStyle = "rgba(15,23,42,0.7)";
          ctx.fillRect(d.x, ay, alw, altSize + 4);
          ctx.fillStyle = "rgba(255,255,255,0.95)";
          if (atw + 10 <= d.w) {
            ctx.fillText(altLabel, d.x + 5, ay + altSize);
          } else {
            ctx.fillText(this._truncate(ctx, altLabel, d.w - 10), d.x + 5, ay + altSize);
          }
          ay += altSize + 4;
        }
      }
    }
  }

  // ==========================================================================
  // startCamera() / stopCamera() / capturePhoto() — cámara
  // ==========================================================================
  async startCamera(videoElement, options = {}) {
    const onFrame  = options.onFrame || (() => {});
    const interval = options.interval ?? 500;

    this.cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: options.facingMode || "environment" },
      audio: false,
    });
    videoElement.srcObject = this.cameraStream;
    await videoElement.play();

    const loop = async () => {
      if (!this.cameraStream) return;
      try {
        const detections = await this.detect(videoElement, options);
        onFrame(detections);
      } catch (e) {
        console.error("Error en detección:", e);
      }
      this.cameraLoop = setTimeout(loop, interval);
    };
    loop();
  }

  stopCamera() {
    if (this.cameraLoop) { clearTimeout(this.cameraLoop); this.cameraLoop = null; }
    if (this.cameraStream) {
      this.cameraStream.getTracks().forEach(t => t.stop());
      this.cameraStream = null;
    }
  }

  async capturePhoto(videoElement, options = {}) {
    return await this.detect(videoElement, options);
  }

  // ==========================================================================
  // MÉTODOS PRIVADOS
  // ==========================================================================

  /** Redimensiona la imagen a inputSize×inputSize manteniendo proporción */
  _preprocess(image, w, h) {
    const canvas = document.createElement("canvas");
    canvas.width = this.inputSize;
    canvas.height = this.inputSize;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });

    const ratio = Math.min(this.inputSize / w, this.inputSize / h);
    const newW = Math.round(w * ratio);
    const newH = Math.round(h * ratio);
    const padX = Math.floor((this.inputSize - newW) / 2);
    const padY = Math.floor((this.inputSize - newH) / 2);

    ctx.fillStyle = "rgb(114, 114, 114)";
    ctx.fillRect(0, 0, this.inputSize, this.inputSize);
    ctx.drawImage(image, padX, padY, newW, newH);

    const imageData = ctx.getImageData(0, 0, this.inputSize, this.inputSize);
    const tensor = new Float32Array(3 * this.inputSize * this.inputSize);
    const planeSize = this.inputSize * this.inputSize;
    for (let i = 0; i < planeSize; i++) {
      tensor[i] = imageData.data[i * 4] / 255;
      tensor[i + planeSize] = imageData.data[i * 4 + 1] / 255;
      tensor[i + 2 * planeSize] = imageData.data[i * 4 + 2] / 255;
    }
    return { tensor, ratio, padX, padY };
  }

  /**
   * Decodifica la salida [1, 4+nc, 8400].
   * Para cada anchor guarda la clase principal (mayor confianza) y las
   * topK-1 clases siguientes que superen el umbral, como "alternatives".
   */
  _decode(outputs, ratio, padX, padY, confThreshold, topK) {
    const out = outputs[this.session.outputNames[0]];
    const data = out.data;
    const dims = out.dims;
    const numClasses = dims[1] - 4;
    const numDetections = dims[2];

    const detections = [];
    for (let i = 0; i < numDetections; i++) {
      // Recoger todas las clases que superen el umbral, ordenadas por score
      const scored = [];
      for (let c = 0; c < numClasses; c++) {
        const score = data[(4 + c) * numDetections + i];
        if (score >= confThreshold) scored.push({ classId: c, score });
      }
      if (scored.length === 0) continue;
      scored.sort((a, b) => b.score - a.score);

      const main = scored[0];
      const alternatives = scored.slice(1, topK).map(s => ({
        type: this.classNames[s.classId] || `clase_${s.classId}`,
        confidence: s.score,
        classId: s.classId,
      }));

      const cx = data[0 * numDetections + i];
      const cy = data[1 * numDetections + i];
      const bw = data[2 * numDetections + i];
      const bh = data[3 * numDetections + i];

      const x = (cx - bw / 2 - padX) / ratio;
      const y = (cy - bh / 2 - padY) / ratio;
      const w = bw / ratio;
      const h = bh / ratio;

      detections.push({
        type: this.classNames[main.classId] || `clase_${main.classId}`,
        confidence: main.score,
        classId: main.classId,
        x, y, w, h,
        alternatives,
      });
    }
    return detections;
  }

  /**
   * Non-Maximum Suppression.
   * Si crossClassNMS=true, suprime cualquier caja solapada con IoU>umbral
   * sin importar la clase. La caja ganadora (mayor confianza) absorbe las
   * clases de las cajas perdedoras como "alternatives" adicionales
   * (sin duplicados, sin repetir la clase principal).
   */
  _nms(detections, iouThreshold, crossClassNMS) {
    const sorted = [...detections].sort((a, b) => b.confidence - a.confidence);
    const keep = [];
    const suppressed = new Array(sorted.length).fill(false);

    for (let i = 0; i < sorted.length; i++) {
      if (suppressed[i]) continue;
      keep.push(sorted[i]);
      for (let j = i + 1; j < sorted.length; j++) {
        if (suppressed[j]) continue;
        // Si NO es cross-class y las clases difieren, no suprimir
        if (!crossClassNMS && sorted[i].classId !== sorted[j].classId) continue;
        const iou = this._iou(sorted[i], sorted[j]);
        if (iou > iouThreshold) {
          suppressed[j] = true;
          // Absorber la clase perdedora como alternativa
          this._mergeAlternatives(sorted[i], sorted[j]);
        }
      }
    }
    return keep;
  }

  /** Fusiona las clases de `loser` en `winner.alternatives` (sin duplicar) */
  _mergeAlternatives(winner, loser) {
    if (!winner.alternatives) winner.alternatives = [];
    const existing = new Set([winner.classId, ...winner.alternatives.map(a => a.classId)]);
    // Agregar la clase principal del perdedor
    if (!existing.has(loser.classId)) {
      winner.alternatives.push({
        type: loser.type,
        confidence: loser.confidence,
        classId: loser.classId,
      });
      existing.add(loser.classId);
    }
    // Agregar también las alternativas del perdedor
    if (loser.alternatives) {
      for (const alt of loser.alternatives) {
        if (!existing.has(alt.classId)) {
          winner.alternatives.push(alt);
          existing.add(alt.classId);
        }
      }
    }
    // Re-ordenar por confianza descendente
    winner.alternatives.sort((a, b) => b.confidence - a.confidence);
  }

  _iou(a, b) {
    const x1 = Math.max(a.x, b.x);
    const y1 = Math.max(a.y, b.y);
    const x2 = Math.min(a.x + a.w, b.x + b.w);
    const y2 = Math.min(a.y + a.h, b.y + b.h);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const union = a.w * a.h + b.w * b.h - inter;
    return union > 0 ? inter / union : 0;
  }

  /** Trunca un texto para que quepa en maxWidth, añadiendo "…" */
  _truncate(ctx, text, maxWidth) {
    if (ctx.measureText(text).width <= maxWidth) return text;
    let lo = 0, hi = text.length;
    while (lo < hi) {
      const mid = Math.ceil((lo + hi) / 2);
      if (ctx.measureText(text.slice(0, mid) + "…").width <= maxWidth) lo = mid;
      else hi = mid - 1;
    }
    return text.slice(0, lo) + "…";
  }

  // ==========================================================================
  // MÉTODOS ESTÁTICOS DE UTILIDAD (accesibles sin instanciar)
  // ==========================================================================

  /** Devuelve el color de una clase por su classId */
  static classColor(classId) {
    return CLASS_COLORS[classId % CLASS_COLORS.length];
  }

  /** Devuelve la paleta completa (útil para sincronizar UI con el dibujo) */
  static palette() {
    return [...CLASS_COLORS];
  }

  // ==========================================================================
  // parseExif() — Lee metadatos EXIF de un archivo JPEG (estático)
  // ==========================================================================
  //
  // Uso:
  //   const exif = await YoloWeb.parseExif(file);
  //   // → { FileName, Make, Model, DateTime, Flash, ... }
  //
  // Parser escrito a mano, sin librerías externas. Lee el bloque APP1 de un
  // JPEG y decodifica los tags EXIF más comunes (IFD0 + ExifSubIFD + GPS).
  //
  static async parseExif(file) {
    const buf = await file.arrayBuffer();
    const dv = new DataView(buf);
    const exif = {
      FileName: file.name,
      FileSize: YoloWeb._formatBytes(file.size),
      FileType: file.type || "image/jpeg",
    };

    // Verificar JPEG (FF D8)
    if (dv.byteLength < 4 || dv.getUint16(0) !== 0xFFD8) {
      exif.Note = "No es JPEG (sin EXIF)";
      return exif;
    }

    // Buscar marcador APP1 (FF E1) que contiene EXIF
    let offset = 2;
    let found = false;
    while (offset < dv.byteLength - 4) {
      if (dv.getUint16(offset) !== 0xFFE1) { offset += 2; continue; }
      const segLen = dv.getUint16(offset + 2);
      const exifStart = offset + 4;
      if (dv.getUint32(exifStart) !== 0x45786966 || dv.getUint16(exifStart + 4) !== 0) {
        offset += 2 + segLen;
        continue;
      }
      const tiffStart = exifStart + 6;
      const bigEndian = dv.getUint16(tiffStart) === 0x4D4D;
      if (dv.getUint16(tiffStart + 2, !bigEndian) !== 0x002A) {
        offset += 2 + segLen;
        continue;
      }
      const ifd0Offset = tiffStart + dv.getUint32(tiffStart + 4, !bigEndian);
      YoloWeb._parseIFD(dv, ifd0Offset, tiffStart, bigEndian, exif);
      if (exif._exifIFDOffset) {
        YoloWeb._parseIFD(dv, exif._exifIFDOffset, tiffStart, bigEndian, exif);
        delete exif._exifIFDOffset;
      }
      if (exif._gpsIFDOffset) {
        YoloWeb._parseIFD(dv, exif._gpsIFDOffset, tiffStart, bigEndian, exif);
        delete exif._gpsIFDOffset;
      }
      found = true;
      break;
    }
    if (!found) exif.Note = "Sin bloque EXIF";

    return YoloWeb._finalizeExif(exif);
  }

  static _finalizeExif(exif) {
    // Si no vino ExifImageWidth/Height, usar ImageWidth/ImageLength de IFD0
    if ((!exif.ExifImageWidth || !exif.ExifImageHeight) && exif.ImageWidth && exif.ImageLength) {
      exif.ExifImageWidth = exif.ImageWidth;
      exif.ExifImageHeight = exif.ImageLength;
    }
    const out = {};
    for (const [k, v] of Object.entries(exif)) {
      if (k.startsWith("_")) continue;
      out[k] = v;
    }
    for (const k of Object.keys(out)) {
      if (typeof out[k] === "string") out[k] = out[k].replace(/\0+$/g, "").trim();
    }
    for (const k of ["DateTime", "DateTimeOriginal", "DateTimeDigitized"]) {
      if (out[k]) out[k] = out[k].replace(/^(\d{4}):(\d{2}):/, "$1-$2-");
    }
    if (out.Flash !== undefined) out.Flash = YoloWeb._decodeFlash(out.Flash);
    if (out.Orientation !== undefined) out.Orientation = YoloWeb._decodeOrientation(out.Orientation);
    if (Array.isArray(out.ISOSpeedRatings)) out.ISOSpeedRatings = out.ISOSpeedRatings[0];
    return out;
  }

  static _decodeFlash(v) {
    if (typeof v === "string") return v;
    if (v === 0)  return "No flash";
    if (v === 1)  return "Flash fired";
    if (v === 16) return "Off, did not fire";
    if (v === 24) return "Auto, did not fire";
    if (v === 25) return "Auto, fired";
    if (v === 32) return "No flash function";
    if ((v & 1) === 1) return "Flash fired";
    return "Did not fire";
  }

  static _decodeOrientation(v) {
    return ["Normal","Mirror horizontal","Rotate 180","Mirror vertical",
            "Mirror horizontal + rotate 270","Rotate 90",
            "Mirror horizontal + rotate 90","Rotate 270"][v] || ("Code " + v);
  }

  static _parseIFD(dv, ifdOffset, tiffStart, bigEndian, exif) {
    const read16 = (o) => dv.getUint16(o, !bigEndian);
    const read32 = (o) => dv.getUint32(o, !bigEndian);
    const entries = read16(ifdOffset);
    let entry = ifdOffset + 2;
    for (let i = 0; i < entries; i++) {
      const tag  = read16(entry);
      const type = read16(entry + 2);
      const count = read32(entry + 4);
      const valueOffset = entry + 8;
      const value = YoloWeb._readTagValue(dv, tag, type, count, valueOffset, tiffStart, bigEndian);
      if (value !== null && value !== undefined) {
        if (tag === 0x8769) exif._exifIFDOffset = tiffStart + value;
        else if (tag === 0x8825) exif._gpsIFDOffset = tiffStart + value;
        else exif[YoloWeb._tagName(tag)] = value;
      }
      entry += 12;
    }
  }

  static _readTagValue(dv, tag, type, count, valueOffset, tiffStart, bigEndian) {
    const read16 = (o) => dv.getUint16(o, !bigEndian);
    const read32 = (o) => dv.getUint32(o, !bigEndian);
    if (type === 2) { // ASCII
      const size = count;
      let bytes;
      if (size <= 4) bytes = new Uint8Array(dv.buffer, valueOffset, size);
      else {
        const off = tiffStart + read32(valueOffset);
        bytes = new Uint8Array(dv.buffer, off, size);
      }
      return new TextDecoder().decode(bytes).replace(/\0+$/g, "");
    }
    if (type === 1 || type === 7) { // BYTE / UNDEFINED
      if (tag === 0x9209) { // Flash
        if (count <= 4) {
          return new Uint8Array(dv.buffer, valueOffset, 1)[0];
        }
        const off = tiffStart + read32(valueOffset);
        return new Uint8Array(dv.buffer, off, 1)[0];
      }
      if (count <= 4) {
        const bytes = new Uint8Array(dv.buffer, valueOffset, count);
        return Array.from(bytes).join(", ");
      }
      const off = tiffStart + read32(valueOffset);
      const bytes = new Uint8Array(dv.buffer, off, Math.min(count, 16));
      return Array.from(bytes).join(", ");
    }
    if (type === 3) { // SHORT
      if (count === 1) return read16(valueOffset);
      const arr = [];
      for (let i = 0; i < count && i < 8; i++) arr.push(read16(valueOffset + i * 2));
      return arr.length === 1 ? arr[0] : arr.join(", ");
    }
    if (type === 4) { // LONG
      if (count === 1) return read32(valueOffset);
      const arr = [];
      for (let i = 0; i < count && i < 8; i++) arr.push(read32(valueOffset + i * 4));
      return arr.length === 1 ? arr[0] : arr.join(", ");
    }
    if (type === 5) { // RATIONAL
      const off = tiffStart + read32(valueOffset);
      const num = read32(off), den = read32(off + 4);
      if (den === 0) return null;
      if (tag === 0x920A || tag === 0x829D || tag === 0x9202 || tag === 0xA405) {
        return (num / den).toFixed(1);
      }
      if (tag === 0x829A) { // ExposureTime
        if (num === 1) return `${num}/${den}s`;
        if (num < den) return `1/${Math.round(den/num)}s`;
        return (num/den).toFixed(2) + "s";
      }
      if (tag === 0x11A || tag === 0x11B) return (num / den).toFixed(0) + " dpi";
      return num + "/" + den;
    }
    return null;
  }

  static _formatBytes(b) {
    if (b < 1024) return b + " B";
    if (b < 1048576) return (b / 1024).toFixed(1) + " KB";
    return (b / 1048576).toFixed(2) + " MB";
  }

  // Mapa EXIF tag → nombre legible
  static _tagName(tag) {
    const m = YoloWeb._TAG_NAMES;
    return m[tag] || ("Tag_0x" + tag.toString(16));
  }

  static _TAG_NAMES = {
    0x0100: "ImageWidth", 0x0101: "ImageLength", 0x0102: "BitsPerSample",
    0x0103: "Compression", 0x0106: "PhotometricInterp", 0x0112: "Orientation",
    0x0115: "SamplesPerPixel", 0x011A: "XResolution", 0x011B: "YResolution",
    0x0128: "ResolutionUnit", 0x012D: "TransferFunction", 0x0131: "Software",
    0x0132: "DateTime", 0x013B: "Artist", 0x013E: "WhitePoint",
    0x0211: "YCbCrCoefficients", 0x0213: "YCbCrPositioning", 0x0214: "ReferenceBlackWhite",
    0x8298: "Copyright", 0x8769: "ExifIFDOffset", 0x8825: "GPSIFDOffset",
    0x010F: "Make", 0x0110: "Model", 0x010D: "DocumentName",
    0x829A: "ExposureTime", 0x829D: "FNumber", 0x8822: "ExposureProgram",
    0x8827: "ISOSpeedRatings", 0x8830: "SensitivityType", 0x8832: "RecommendedExposure",
    0x9000: "ExifVersion", 0x9003: "DateTimeOriginal", 0x9004: "DateTimeDigitized",
    0x9101: "ComponentsConfig", 0x9102: "CompressedBitsPerPixel",
    0x9201: "ShutterSpeedValue", 0x9202: "ApertureValue", 0x9203: "BrightnessValue",
    0x9204: "ExposureBiasValue", 0x9205: "MaxApertureValue", 0x9206: "SubjectDistance",
    0x9207: "MeteringMode", 0x9208: "LightSource", 0x9209: "Flash", 0x920A: "FocalLength",
    0x9214: "SubjectArea", 0x927C: "MakerNote", 0x9286: "UserComment",
    0x9290: "SubsecTime", 0x9291: "SubsecTimeOriginal", 0x9292: "SubsecTimeDigitized",
    0xA000: "FlashPixVersion", 0xA001: "ColorSpace", 0xA002: "ExifImageWidth",
    0xA003: "ExifImageHeight", 0xA004: "RelatedSoundFile", 0xA005: "ExifInteroperabilityOffset",
    0xA20B: "FlashEnergy", 0xA20C: "SpatialFreqResponse", 0xA20E: "FocalPlaneXRes",
    0xA20F: "FocalPlaneYRes", 0xA210: "FocalPlaneResUnit", 0xA215: "ExposureIndex",
    0xA217: "SensingMethod", 0xA300: "FileSource", 0xA301: "SceneType",
    0xA302: "CFAPattern", 0xA401: "CustomRendered", 0xA402: "ExposureMode",
    0xA403: "WhiteBalance", 0xA404: "DigitalZoomRatio", 0xA405: "FocalLengthIn35mmFilm",
    0xA406: "SceneCaptureType", 0xA407: "GainControl", 0xA408: "Contrast",
    0xA409: "Saturation", 0xA40A: "Sharpness", 0xA40B: "DeviceSettingDescription",
    0xA40C: "SubjectDistanceRange",
    0x0001: "GPSLatitudeRef", 0x0002: "GPSLatitude", 0x0003: "GPSLongitudeRef",
    0x0004: "GPSLongitude", 0x0005: "GPSAltitudeRef", 0x0006: "GPSAltitude",
    0x0007: "GPSTimestamp", 0x0012: "GPSDateStamp",
  };
}

// ============================================================================
// YoloStore — Persistencia local con IndexedDB (1.11)
// ============================================================================
//
// Guarda cada foto con sus detecciones y metadatos, agrupada por fecha
// (YYYY-MM-DD). Al recargar la página, la app recupera los datos y los
// muestra sobre la imagen sin reescanear, hasta que el usuario pulse
// "Reescanear".
//
// RENDIMIENTO: la imagen se guarda como Blob (no como dataURL base64).
// El Blob es un puntero nativo a los bytes; al recuperarlo se crea una
// URL tipo `blob:` con `URL.createObjectURL`, que el <img> carga mucho
// más rápido que un dataURL gigante (no hay que decodificar base64).
// IndexedDB soporta Blobs de forma nativa.
//
// MIGRACIÓN: la versión 2 detecta registros antiguos con `dataUrl` y los
// convierte a `blob` automáticamente la primera vez que se abren.
//
// Uso:
//   await YoloStore.put(photo);                  // guardar (photo.blob = Blob)
//   const all = await YoloStore.listByDate("2026-11-30");  // fotos de un día
//   const days = await YoloStore.listDates();    // días con fotos (para calendario)
//   await YoloStore.delete(id);                  // borrar una
//   await YoloStore.clear();                     // borrar todo
//   URL.createObjectURL(photo.blob)              // crear URL rápida para <img>
//
export const YoloStore = {
  DB_NAME: "yolo-detector",
  STORE: "photos",
  VERSION: 2,

  _db: null,

  async _open() {
    if (this._db) return this._db;
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(this.DB_NAME, this.VERSION);
      req.onupgradeneeded = (e) => {
        const db = e.target.result;
        if (!db.objectStoreNames.contains(this.STORE)) {
          const store = db.createObjectStore(this.STORE, { keyPath: "id" });
          store.createIndex("date", "date", { unique: false });
        }
        // v2: nada que crear (el campo `blob` convive con el viejo `dataUrl`
        // hasta que la migración lo convierta). Solo subimos la versión
        // para que el navegador dispare onupgradeneeded y podamos marcar
        // internamente que la BD está actualizada.
      };
      req.onsuccess = () => { this._db = req.result; resolve(req.result); };
      req.onerror = () => reject(req.error);
    });
  },

  /** Convierte un dataURL base64 en Blob. Usado por la migración v1→v2. */
  async _dataUrlToBlob(dataUrl) {
    if (!dataUrl || typeof dataUrl !== "string") return null;
    const r = await fetch(dataUrl);
    return await r.blob();
  },

  /** Migra registros antiguos (con dataUrl) al nuevo formato (con blob). */
  async _migrateAll() {
    const db = await this._open();
    const toMigrate = [];
    await new Promise((resolve, reject) => {
      const tx = db.transaction(this.STORE, "readonly");
      const req = tx.objectStore(this.STORE).openCursor();
      req.onsuccess = () => {
        const cur = req.result;
        if (cur) {
          const v = cur.value;
          if (v.dataUrl && !v.blob) toMigrate.push(v);
          cur.continue();
        } else resolve();
      };
      req.onerror = () => reject(req.error);
    });
    for (const v of toMigrate) {
      try {
        v.blob = await this._dataUrlToBlob(v.dataUrl);
        delete v.dataUrl;
        await this.put(v);
      } catch (e) { console.warn("Migración fallida de", v.id, e); }
    }
    if (toMigrate.length) console.log(`YoloStore: migrados ${toMigrate.length} registros a blob.`);
  },

  /** Guarda (o reemplaza) una foto. Debe tener { id, date, name, blob,
   *  detections, total, byClass, exif, addedAt, cached }. */
  async put(photo) {
    const db = await this._open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(this.STORE, "readwrite");
      tx.objectStore(this.STORE).put(photo);
      tx.oncomplete = () => resolve(photo);
      tx.onerror = () => reject(tx.error);
    });
  },

  /** Lista todas las fotos de una fecha (YYYY-MM-DD), ordenadas por addedAt.
   *  Migra registros antiguos con dataUrl a blob la primera vez. */
  async listByDate(date) {
    const db = await this._open();
    const rows = await new Promise((resolve, reject) => {
      const tx = db.transaction(this.STORE, "readonly");
      const idx = tx.objectStore(this.STORE).index("date");
      const req = idx.getAll(date);
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error);
    });
    // Migrar registros antiguos en segundo plano (no bloquea la lectura)
    const needMigrate = rows.some(r => r.dataUrl && !r.blob);
    if (needMigrate) this._migrateAll();
    rows.sort((a, b) => a.addedAt - b.addedAt);
    return rows;
  },

  /** Lista todas las fechas (YYYY-MM-DD) que tienen al menos una foto. */
  async listDates() {
    const db = await this._open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(this.STORE, "readonly");
      const idx = tx.objectStore(this.STORE).index("date");
      const req = idx.getAllKeys(null);
      const seen = new Set();
      const out = [];
      req.onsuccess = () => {
        // getAllKeys con null no funciona en todos los navegadores; usar cursor
      };
      // Alternativa robusta: cursor sobre el índice
      const curReq = idx.openKeyCursor();
      curReq.onsuccess = () => {
        const cur = curReq.result;
        if (cur) {
          if (!seen.has(cur.key)) { seen.add(cur.key); out.push(cur.key); }
          cur.continue();
        } else {
          out.sort();
          resolve(out);
        }
      };
      curReq.onerror = () => reject(curReq.error);
    });
  },

  async get(id) {
    const db = await this._open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(this.STORE, "readonly");
      const req = tx.objectStore(this.STORE).get(id);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  },

  async delete(id) {
    const db = await this._open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(this.STORE, "readwrite");
      tx.objectStore(this.STORE).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  },

  async clear() {
    const db = await this._open();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(this.STORE, "readwrite");
      tx.objectStore(this.STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  },

  /** Convierte un timestamp (ms) a fecha local YYYY-MM-DD. */
  dateOf(ts) {
    const d = new Date(ts);
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return `${y}-${m}-${day}`;
  },
};

