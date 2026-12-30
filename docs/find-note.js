/*
 * Find the note in a picture and prepare it for the model.
 * This is the browser version of find_note.py (classic image processing, weeks 2-5):
 *   1. learn the background colour from a thin strip around the border (Lab colour space)
 *   2. mark every pixel whose colour is far from that background
 *   3. clean the mask with morphology (opening, then closing) and keep the biggest blob
 *   4. crop a square around it and scale it to 224 x 224 for the model
 */
(function () {
  "use strict";

  // 7x7 ellipse, the same shape OpenCV builds for MORPH_ELLIPSE
  const DISC = [];
  for (let dy = -3; dy <= 3; dy++) {
    const half = Math.round(3 * Math.sqrt(1 - (dy * dy) / 9));
    for (let dx = -half; dx <= half; dx++) DISC.push([dx, dy]);
  }

  function rgbToLab(r, g, b, out, i) {            // OpenCV 8-bit convention: L*2.55, a+128, b+128
    const lin = v => { v /= 255; return v > 0.04045 ? Math.pow((v + 0.055) / 1.055, 2.4) : v / 12.92; };
    const f = t => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    const R = lin(r), G = lin(g), B = lin(b);
    const fx = f((0.412453 * R + 0.35758 * G + 0.180423 * B) / 0.950456);
    const fy = f(0.212671 * R + 0.71516 * G + 0.072169 * B);
    const fz = f((0.019334 * R + 0.119193 * G + 0.950227 * B) / 1.088754);
    out[i] = (116 * fy - 16) * 2.55; out[i + 1] = 500 * (fx - fy) + 128; out[i + 2] = 200 * (fy - fz) + 128;
  }

  function blur(src, w, h) {                       // two 3x3 box passes, close to a 5x5 Gaussian
    let a = src, b = new Float32Array(src.length);
    for (let pass = 0; pass < 2; pass++) {
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) {
        let s = 0, n = 0;
        for (let dy = -1; dy <= 1; dy++) { const yy = y + dy; if (yy < 0 || yy >= h) continue;
          for (let dx = -1; dx <= 1; dx++) { const xx = x + dx; if (xx < 0 || xx >= w) continue; s += a[(yy * w + xx) * 3 + c]; n++; } }
        b[(y * w + x) * 3 + c] = s / n;
      }
      [a, b] = [b, a === src ? new Float32Array(src.length) : a];
    }
    return a;
  }

  function morph(mask, w, h, dilate) {             // erode (dilate=false) or dilate (true) with the disc
    const out = new Uint8Array(mask.length);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = dilate ? 0 : 1;
      for (let k = 0; k < DISC.length; k++) {
        const xx = x + DISC[k][0], yy = y + DISC[k][1];
        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
        const m = mask[yy * w + xx];
        if (dilate) { if (m) { v = 1; break; } } else if (!m) { v = 0; break; }
      }
      out[y * w + x] = v;
    }
    return out;
  }

  function invert3(m) {
    const [a, b, c, d, e, f, g, h, i] = m;
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const det = a * A + b * B + c * C;
    return [A, -(b * i - c * h), b * f - c * e, B, a * i - c * g, -(a * f - c * d), C, -(a * h - b * g), a * e - b * d].map(v => v / det);
  }

  /** Returns {x, y, w, h} in the source's own pixels, or null when no clear note is found. */
  function findNote(source) {
    const W = source.width, H = source.height, s = 320 / Math.max(W, H);
    const w = Math.round(W * s), h = Math.round(H * s);
    const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
    const ctx = cv.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingQuality = "high"; ctx.drawImage(source, 0, 0, w, h);
    const px = ctx.getImageData(0, 0, w, h).data;
    let rgb = new Float32Array(w * h * 3);
    for (let i = 0; i < w * h; i++) { rgb[i * 3] = px[i * 4]; rgb[i * 3 + 1] = px[i * 4 + 1]; rgb[i * 3 + 2] = px[i * 4 + 2]; }
    rgb = blur(rgb, w, h);
    const lab = new Float32Array(w * h * 3);
    for (let i = 0; i < w * h; i++) rgbToLab(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], lab, i * 3);

    // background colour model from the border strip
    const b = Math.max(4, Math.round(0.04 * Math.min(w, h))), idx = [];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (y < b || y >= h - b || x < b || x >= w - b) idx.push(y * w + x);
    const med = [0, 1, 2].map(c => { const v = Float32Array.from(idx, i => lab[i * 3 + c]).sort(); return v[v.length >> 1]; });
    const mean = [0, 1, 2].map(c => idx.reduce((t, i) => t + lab[i * 3 + c], 0) / idx.length);
    const cov = new Array(9).fill(0);
    for (const i of idx) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) cov[r * 3 + c] += (lab[i * 3 + r] - mean[r]) * (lab[i * 3 + c] - mean[c]);
    for (let k = 0; k < 9; k++) cov[k] /= idx.length - 1;
    cov[0] += 4; cov[4] += 4; cov[8] += 4;
    const inv = invert3(cov);

    let mask = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const d0 = lab[i * 3] - med[0], d1 = lab[i * 3 + 1] - med[1], d2 = lab[i * 3 + 2] - med[2];
      const m = d0 * (inv[0] * d0 + inv[1] * d1 + inv[2] * d2) + d1 * (inv[3] * d0 + inv[4] * d1 + inv[5] * d2) + d2 * (inv[6] * d0 + inv[7] * d1 + inv[8] * d2);
      mask[i] = m > 9 ? 1 : 0;                      // Mahalanobis distance > 3
    }
    mask = morph(morph(mask, w, h, false), w, h, true);                                   // opening
    mask = morph(morph(morph(morph(mask, w, h, true), w, h, true), w, h, false), w, h, false);  // closing x2

    // biggest connected blob (8-connected)
    const seen = new Uint8Array(w * h), stack = new Int32Array(w * h);
    let best = null;
    for (let start = 0; start < w * h; start++) {
      if (!mask[start] || seen[start]) continue;
      let top = 0, area = 0, x0 = w, x1 = 0, y0 = h, y1 = 0;
      stack[top++] = start; seen[start] = 1;
      while (top) {
        const p = stack[--top], x = p % w, y = (p / w) | 0; area++;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
          const q = yy * w + xx;
          if (mask[q] && !seen[q]) { seen[q] = 1; stack[top++] = q; }
        }
      }
      if (!best || area > best.area) best = { area, x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 };
    }
    if (!best) return null;
    const frac = (best.w * best.h) / (w * h);
    if (!(frac > 0.04 && frac < 0.85) || best.area < 0.35 * best.w * best.h) return null;
    return { x: best.x / s, y: best.y / s, w: best.w / s, h: best.h / s };
  }

  /** Draw the square crop (mirrored at the edges) onto a size x size canvas. */
  function cropToCanvas(source, box, size) {
    const W = source.width, H = source.height;
    let cx = W / 2, cy = H / 2, side = Math.max(W, H);
    if (box) { cx = box.x + box.w / 2; cy = box.y + box.h / 2; side = Math.max(box.w, box.h) * 1.3; }
    const inner = Math.floor(side / 2) * 2 * 0.875;            // training: resize to 256, keep the centre 224
    const sx = cx - inner / 2, sy = cy - inner / 2, k = size / inner;
    const cv = document.createElement("canvas"); cv.width = cv.height = size;
    const ctx = cv.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingQuality = "high";
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const fx = i !== 0, fy = j !== 0;                          // neighbouring tiles are mirror images
      ctx.setTransform(fx ? -k : k, 0, 0, fy ? -k : k, ((fx ? i * W + W : i * W) - sx) * k, ((fy ? j * H + H : j * H) - sy) * k);
      ctx.drawImage(source, 0, 0);
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    return cv;
  }

  /** Full preparation: returns { input: Float32Array (1x3x224x224, RGB 0..1), preview: canvas, found: bool }. */
  function prepare(source) {
    const box = findNote(source);
    const cv = cropToCanvas(source, box, 224);
    const px = cv.getContext("2d").getImageData(0, 0, 224, 224).data;
    const input = new Float32Array(3 * 224 * 224), n = 224 * 224;
    for (let i = 0; i < n; i++) { input[i] = px[i * 4] / 255; input[n + i] = px[i * 4 + 1] / 255; input[2 * n + i] = px[i * 4 + 2] / 255; }
    return { input, preview: cv, found: !!box };
  }

  window.NoteVision = { findNote, cropToCanvas, prepare };
})();
