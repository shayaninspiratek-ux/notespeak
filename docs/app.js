/*
 * NoteSpeak app logic. Everything runs in the browser:
 * camera frame -> find the note -> MobileNetV2 (ONNX) -> "not sure" rule -> screen + voice.
 */
(function () {
  "use strict";
  const $ = id => document.getElementById(id);
  const video = $("video");

  const NOTE = {
    "10":   { en: "ten",           ur: "دس",        colour: "var(--n10)" },
    "20":   { en: "twenty",        ur: "بیس",       colour: "var(--n20)" },
    "50":   { en: "fifty",         ur: "پچاس",      colour: "var(--n50)" },
    "100":  { en: "one hundred",   ur: "ایک سو",    colour: "var(--n100)" },
    "500":  { en: "five hundred",  ur: "پانچ سو",   colour: "var(--n500)" },
    "1000": { en: "one thousand",  ur: "ایک ہزار",  colour: "var(--n1000)" },
    "5000": { en: "five thousand", ur: "پانچ ہزار", colour: "var(--n5000)" },
  };
  const AGREE = 3;            // the same sure answer this many times in a row before speaking
  const TICK_MS = 400;

  let session = null, values = [], classes = [], threshold = 0.65;
  let mode = "say", running = false, timer = null, busy = false, facing = "environment";
  let last = null, streak = { value: null, n: 0 }, announced = null, gone = 0, counted = [];

  /* ---------- model ---------- */
  async function loadModel() {
    const labels = await (await fetch("model/labels.json")).json();
    classes = labels.classes; threshold = labels.threshold;
    values = classes.filter(c => c.endsWith("_front")).map(c => c.split("_")[0]);
    ort.env.wasm.wasmPaths = new URL("ort/", document.baseURI).href; ort.env.wasm.numThreads = 1;
    session = await ort.InferenceSession.create("model/notespeak.onnx", { executionProviders: ["wasm"] });
  }
  async function classify(source) {
    const t0 = performance.now();
    const prep = NoteVision.prepare(source);
    const out = await session.run({ image: new ort.Tensor("float32", prep.input, [1, 3, 224, 224]) });
    const p = out.probs.data, byValue = values.map((_, i) => p[2 * i] + p[2 * i + 1]);   // front + back of each note
    let best = 0; byValue.forEach((v, i) => { if (v > byValue[best]) best = i; });
    const none = p.length > 2 * values.length ? p[2 * values.length] : 0;                 // the "no note" class
    const empty = none >= byValue[best];
    return { value: values[best], confidence: byValue[best], sure: !empty && byValue[best] >= threshold, empty, none,
             side: p[2 * best] >= p[2 * best + 1] ? "front" : "back", byValue, preview: prep.preview,
             found: prep.found, ms: Math.round(performance.now() - t0) };
  }

  /* ---------- voice ---------- */
  function say(en, ur) {
    const v = $("voice").value;
    if (v === "off" || !("speechSynthesis" in window)) return;
    const hasUrdu = speechSynthesis.getVoices().some(x => x.lang.toLowerCase().startsWith("ur"));
    const useUrdu = v === "ur" && hasUrdu && ur;
    const u = new SpeechSynthesisUtterance(useUrdu ? ur : en);
    u.lang = useUrdu ? "ur-PK" : "en-GB"; u.rate = 0.95;
    speechSynthesis.cancel(); speechSynthesis.speak(u);
  }
  const sayNote = v => say(`This is a ${NOTE[v].en} rupee note.`, `یہ ${NOTE[v].ur} روپے کا نوٹ ہے۔`);
  const sum = () => counted.reduce((a, b) => a + Number(b), 0);
  const sayTotal = () => say(`Total: ${sum()} rupees, from ${counted.length} ${counted.length === 1 ? "note" : "notes"}.`, `کل رقم ${sum()} روپے۔`);

  /* ---------- screen ---------- */
  function showResult(r) {
    last = r;
    const box = $("reading");
    box.dataset.state = r.sure ? "sure" : r.empty ? "empty" : "unsure";
    box.style.setProperty("--note", r.sure ? NOTE[r.value].colour : "var(--ink)");
    if (r.sure) {
      $("lead").textContent = `This is a ${NOTE[r.value].en} rupee note`;
      $("num").textContent = Number(r.value).toLocaleString("en");
      $("words").textContent = `${Math.round(r.confidence * 100)}% confident, ${r.side} side`;
      $("wordsUr").textContent = `${NOTE[r.value].ur} روپے`;
    } else if (r.empty) {
      $("lead").textContent = "Waiting for a note";
      $("num").textContent = "No note";
      $("words").textContent = "Hold one note flat inside the corners.";
      $("wordsUr").textContent = "";
    } else {
      $("lead").textContent = "No clear note";
      $("num").textContent = "Not sure";
      $("words").textContent = r.confidence > 0.4
        ? `It might be Rs ${Number(r.value).toLocaleString("en")}, but only ${Math.round(r.confidence * 100)}% confident. Hold the note flatter and closer.`
        : "Hold one note flat inside the corners.";
      $("wordsUr").textContent = "";
    }
    $("seen").hidden = false;
    $("seenCanvas").getContext("2d").drawImage(r.preview, 0, 0);
    $("seenCap").textContent = r.found ? "What the model looked at" : "No note outline found, so it looked at the whole square";
    $("odds").innerHTML = values.map((v, i) => {
      const pct = Math.round(r.byValue[i] * 100);
      return `<div class="odd ${v === r.value ? "best" : ""}"><div class="col"><b style="height:${Math.max(pct, 1)}%"></b></div><span>${Number(v).toLocaleString("en")}</span><span>${pct}%</span></div>`;
    }).join("");
  }
  function renderLedger() {
    $("slips").innerHTML = counted.length
      ? counted.map(v => `<span class="slip" style="--c:${NOTE[v].colour}">${Number(v).toLocaleString("en")}</span>`).join("")
      : `<p class="empty">Nothing counted yet. Choose "Count many notes", then show notes one at a time.</p>`;
    $("total").textContent = "Rs " + sum().toLocaleString("en");
    $("count").textContent = `${counted.length} ${counted.length === 1 ? "note" : "notes"}`;
  }
  function addNote(v, speak = true) {
    counted.push(v); renderLedger();
    if (speak) say(`${NOTE[v].en} rupees added. Total ${sum()} rupees.`, `${NOTE[v].ur} روپے شامل۔ کل ${sum()} روپے۔`);
  }

  /* ---------- camera ---------- */
  async function startCamera() {
    if (video.srcObject) video.srcObject.getTracks().forEach(t => t.stop());
    try {
      video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 960 } } });
      await video.play().catch(() => {});
      const cams = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput");
      $("flipBtn").hidden = cams.length < 2;
      return true;
    } catch (e) {
      $("finderMsg").textContent = "The camera is blocked or missing. Allow it in the browser, or choose Use a photo.";
      return false;
    }
  }
  function grabSquare() {                       // the centre square of the frame, where the corners are
    const w = video.videoWidth, h = video.videoHeight;
    if (!w) return null;
    const side = Math.round(Math.min(w, h) * 0.8);
    const c = document.createElement("canvas"); c.width = c.height = 480;
    c.getContext("2d").drawImage(video, (w - side) / 2, (h - side) / 2, side, side, 0, 0, 480, 480);
    return c;
  }

  /* ---------- reading ---------- */
  async function readSource(source, speak) {
    if (busy || !session) return null;
    busy = true;
    try {
      const r = await classify(source); showResult(r);
      if (speak) r.sure ? sayNote(r.value) : r.empty ? say("I cannot see a note.", "کوئی نوٹ نظر نہیں آ رہا۔")
                                           : say("Not sure. Please show the note again.", "یقین نہیں۔ نوٹ دوبارہ دکھائیں۔");
      return r;
    } finally { busy = false; }
  }
  async function readOnce() {
    if (!video.srcObject && !(await startCamera())) return;
    if (!video.videoWidth) await new Promise(r => setTimeout(r, 500));
    const frame = grabSquare();
    if (frame) await readSource(frame, true);
  }
  /* Live reading. A note is announced once, when the same sure answer has come AGREE times in a row.
     The next note is accepted only after the square has been empty for a moment, so one note is never counted twice. */
  async function tick() {
    const frame = grabSquare(); if (!frame) return;
    const r = await readSource(frame, false); if (!r) return;
    if (!r.sure) { streak = { value: null, n: 0 }; if (++gone >= 2) announced = null; return; }
    gone = 0;
    streak = r.value === streak.value ? { value: r.value, n: streak.n + 1 } : { value: r.value, n: 1 };
    if (streak.n >= AGREE && announced !== r.value) {
      announced = r.value;
      mode === "count" ? addNote(r.value) : sayNote(r.value);
    }
  }
  async function setRunning(on) {
    if (on && !(await startCamera())) on = false;
    running = on; clearInterval(timer);
    streak = { value: null, n: 0 }; announced = null; gone = 0;
    if (on) timer = setInterval(tick, TICK_MS);
    $("startBtn").textContent = on ? "Stop reading" : "Start reading";
    $("startBtn").setAttribute("aria-pressed", on);
    document.querySelector(".finder").classList.toggle("live", on);
    if (on) say(mode === "count" ? "Counting. Show notes one at a time." : "Ready. Show a note.", mode === "count" ? "گنتی شروع۔ ایک ایک نوٹ دکھائیں۔" : "تیار۔ نوٹ دکھائیں۔");
  }
  function setMode(m) {
    mode = m; announced = null;
    document.querySelectorAll(".modes button").forEach(b => b.setAttribute("aria-checked", b.dataset.mode === m));
    $("how").textContent = m === "count"
      ? "Show notes one at a time. Each note is added to the total when it is recognised. Take it away before showing the next one."
      : "Hold one note inside the corners so it fills most of the square. NoteSpeak says the value when it has seen the same note three times in a row.";
  }

  /* ---------- optional: save training photos (only when run from app.py on your own computer) ---------- */
  async function setupCollect() {
    try {
      const r = await fetch("api/info"); if (!r.ok) return;
      $("label").innerHTML = classes.map(c => `<option value="${c}">${c === "none" ? "No note (empty table, hands, room)" : "Rs " + c.replace("_", ", ")}</option>`).join("");
      $("collect").hidden = false;
    } catch (e) { /* hosted as a static site: no saving */ }
  }
  async function savePhoto() {
    if (!video.srcObject && !(await startCamera())) return;
    const frame = grabSquare(); if (!frame) return;
    const res = await fetch("api/collect", { method: "POST", headers: { "Content-Type": "application/json" },
                                             body: JSON.stringify({ image: frame.toDataURL("image/jpeg", 0.92), label: $("label").value }) });
    const out = await res.json().catch(() => ({}));
    $("saved").textContent = res.ok ? `Saved. ${out.count} photos with this label so far.` : "Could not save the photo.";
  }

  /* ---------- wiring ---------- */
  function togglePresent() {
    const on = document.body.classList.toggle("present");
    $("presentBtn").setAttribute("aria-pressed", on);
    if (on && document.documentElement.requestFullscreen) document.documentElement.requestFullscreen().catch(() => {});
    if (!on && document.fullscreenElement) document.exitFullscreen().catch(() => {});
  }
  $("startBtn").onclick = () => setRunning(!running);
  $("onceBtn").onclick = readOnce;
  $("flipBtn").onclick = () => { facing = facing === "environment" ? "user" : "environment"; startCamera(); };
  $("uploadBtn").onclick = () => $("file").click();
  $("file").onchange = e => {
    const f = e.target.files[0]; if (!f) return;
    const img = new Image();
    img.onload = () => { readSource(img, true); URL.revokeObjectURL(img.src); };
    img.src = URL.createObjectURL(f); e.target.value = "";
  };
  document.querySelectorAll(".modes button").forEach(b => (b.onclick = () => setMode(b.dataset.mode)));
  $("addBtn").onclick = () => (last && last.sure ? addNote(last.value) : say("Read a note first.", "پہلے نوٹ دکھائیں۔"));
  $("undoBtn").onclick = () => { counted.pop(); renderLedger(); };
  $("clearBtn").onclick = () => { counted = []; renderLedger(); };
  $("sayTotalBtn").onclick = sayTotal;
  $("presentBtn").onclick = togglePresent;
  $("saveBtn").onclick = savePhoto;
  document.addEventListener("keydown", e => {
    if (["SELECT", "INPUT", "TEXTAREA"].includes(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (e.code === "Space") { e.preventDefault(); readOnce(); }
    else if (k === "s") setRunning(!running);
    else if (k === "a") $("addBtn").click();
    else if (k === "u") $("undoBtn").click();
    else if (k === "t") sayTotal();
    else if (k === "p") togglePresent();
  });

  window.NoteSpeak = { classify: src => classify(src), ready: () => !!session };   // used by the automated test

  // banknote rosette: one ellipse turned around a centre, like the engraved medallions on notes
  $("petals").innerHTML = Array.from({ length: 30 }, (_, i) => `<ellipse rx="92" ry="34" transform="rotate(${i * 6})"/>`).join("");

  (async function init() {
    $("odds").innerHTML = ""; renderLedger();
    if ("speechSynthesis" in window) speechSynthesis.getVoices();
    try {
      await loadModel();
      $("odds").innerHTML = values.map(v => `<div class="odd"><div class="col"><b style="height:1%"></b></div><span>${Number(v).toLocaleString("en")}</span><span>0%</span></div>`).join("");
      setupCollect();
    } catch (e) {
      console.error(e); $("lead").textContent = "The model could not load";
      $("words").textContent = "Open this page through the app (run.bat) or a web address, not by double-clicking the file.";
    }
  })();
})();
