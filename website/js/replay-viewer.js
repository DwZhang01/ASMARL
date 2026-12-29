/**
 * AS-MARL Interactive City-Scale Pursuit-Evasion Replay Explorer
 *
 * Pure static client-side renderer:
 *   - Loads deduplicated gzipped binary graphs (.graph.bin.gz) and trajectories
 *     (.traj.bin.gz) using native DecompressionStream('gzip') with magic-byte
 *     detection (handles servers that auto-decompress or pass raw gzip bytes).
 *   - Renders up to 184k road segments at 60 FPS using WebGL1 (gl.LINES), with
 *     an automatic offscreen 2D Canvas fallback if WebGL is unavailable.
 *   - Overlays interpolated agents, optional graph-hop trails, capture crosses +
 *     subtle capture pulses, and the interactive Action-Scoring Spotlight N[v]
 *     inspector showing each pursuer's admissible candidate set & chosen move.
 */

(function () {
  "use strict";

  const COLORS = {
    road: [0.765, 0.804, 0.847, 1.0],       // #C3CDD8 crisp light road gray
    roadZoomed: [0.698, 0.749, 0.804, 1.0], // slightly deeper when zoomed in
    pursuer: "#085FC9",
    pursuerTrail: "#75ABDE",
    evader: "#DA2B20",
    evaderTrail: "#F3A59C",
    captured: "#64748B",
    ink: "#11243B",
    chosen: "#0F766E",
  };

  function el(id) {
    return document.getElementById(id);
  }

  async function fetchBinaryMaybeGzip(url) {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading ${url}`);
    }
    const buf = await resp.arrayBuffer();
    const head = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
    // Sniff gzip magic bytes (0x1f 0x8b) so we work whether or not the host
    // applies Content-Encoding: gzip transparently.
    if (head.length === 2 && head[0] === 0x1f && head[1] === 0x8b) {
      if (typeof DecompressionStream !== "undefined") {
        const ds = new DecompressionStream("gzip");
        const stream = new Blob([buf]).stream().pipeThrough(ds);
        return new Response(stream).arrayBuffer();
      }
      throw new Error("This browser does not support DecompressionStream('gzip'). Please use a modern Chrome, Firefox, Edge, or Safari.");
    }
    return buf;
  }

  function decodeGraph(raw) {
    const dv = new DataView(raw);
    const magic = String.fromCharCode(
      dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3)
    );
    if (magic !== "ASMG") {
      throw new Error(`Invalid graph binary magic: ${magic}`);
    }
    const nV = dv.getUint32(8, true);
    const nE = dv.getUint32(12, true);
    const aspectW = dv.getFloat32(16, true);
    const aspectH = dv.getFloat32(20, true);

    let off = 24;
    const xyQ = new Uint16Array(raw, off, nV * 2);
    off += nV * 4;
    const uDelta = new Uint32Array(raw, off, nE);
    off += nE * 4;
    const vRel = new Int32Array(raw, off, nE);

    // Normalized world coords preserving exact aspect ratio, centered at (0, 0)
    const xy = new Float32Array(nV * 2);
    const sx = aspectW / 65535.0;
    const sy = aspectH / 65535.0;
    const cx = aspectW * 0.5;
    const cy = aspectH * 0.5;
    for (let i = 0; i < nV; i++) {
      xy[i * 2] = xyQ[i * 2] * sx - cx;
      xy[i * 2 + 1] = xyQ[i * 2 + 1] * sy - cy;
    }

    // Reconstruct edges & interleaved GL line vertex buffer + CSR adjacency
    const edgesU = new Uint32Array(nE);
    const edgesV = new Uint32Array(nE);
    const lineVerts = new Float32Array(nE * 4);
    const deg = new Uint32Array(nV);

    let u = 0;
    let v = 0;
    for (let i = 0; i < nE; i++) {
      const ud = uDelta[i];
      u += ud;
      v = (i > 0 && ud === 0) ? (v + vRel[i]) : vRel[i];
      edgesU[i] = u;
      edgesV[i] = v;
      deg[u]++;
      deg[v]++;
      const k = i * 4;
      lineVerts[k] = xy[u * 2];
      lineVerts[k + 1] = xy[u * 2 + 1];
      lineVerts[k + 2] = xy[v * 2];
      lineVerts[k + 3] = xy[v * 2 + 1];
    }

    // Build CSR adjacency for instant O(deg(v)) N[v] candidate inspection
    const adjOffsets = new Uint32Array(nV + 1);
    for (let i = 0; i < nV; i++) {
      adjOffsets[i + 1] = adjOffsets[i] + deg[i];
    }
    const adjNeighbors = new Uint32Array(nE * 2);
    const cursor = new Uint32Array(adjOffsets);
    for (let i = 0; i < nE; i++) {
      const a = edgesU[i];
      const b = edgesV[i];
      adjNeighbors[cursor[a]++] = b;
      adjNeighbors[cursor[b]++] = a;
    }

    return { nV, nE, aspectW, aspectH, xy, edgesU, edgesV, lineVerts, adjOffsets, adjNeighbors };
  }

  function decodeTrajectory(raw) {
    const dv = new DataView(raw);
    const magic = String.fromCharCode(
      dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3)
    );
    if (magic !== "ASMT") {
      throw new Error(`Invalid trajectory binary magic: ${magic}`);
    }
    const nFrames = dv.getUint32(8, true);
    const nP = dv.getUint32(12, true);
    const nE = dv.getUint32(16, true);
    const totalSteps = dv.getUint32(20, true);

    let off = 24;
    const frameSteps = new Uint16Array(raw.slice(off, off + nFrames * 2));
    off += nFrames * 2;
    const captureFrame = new Int16Array(raw.slice(off, off + nE * 2));
    off += nE * 2;
    const captureStep = new Int16Array(raw.slice(off, off + nE * 2));
    off += nE * 2;

    const pDeltas = new Int32Array(raw.slice(off, off + nP * nFrames * 4));
    off += nP * nFrames * 4;
    const eDeltas = new Int32Array(raw.slice(off, off + nE * nFrames * 4));

    // Reconstruct frame-major Uint32 arrays for cache-friendly rendering:
    // P[f * nP + i], E[f * nE + j]
    const P = new Uint32Array(nFrames * nP);
    for (let i = 0; i < nP; i++) {
      let cur = 0;
      const base = i * nFrames;
      for (let f = 0; f < nFrames; f++) {
        cur += pDeltas[base + f];
        P[f * nP + i] = cur;
      }
    }

    const E = new Uint32Array(nFrames * nE);
    for (let j = 0; j < nE; j++) {
      let cur = 0;
      const base = j * nFrames;
      for (let f = 0; f < nFrames; f++) {
        cur += eDeltas[base + f];
        E[f * nE + j] = cur;
      }
    }

    // Cumulative captures per frame
    const capCount = new Uint32Array(nFrames);
    const captureEventsByFrame = new Int32Array(nFrames).fill(0);
    for (let j = 0; j < nE; j++) {
      const cf = captureFrame[j];
      if (cf >= 0 && cf < nFrames) {
        captureEventsByFrame[cf]++;
      }
    }
    let running = 0;
    for (let f = 0; f < nFrames; f++) {
      running += captureEventsByFrame[f];
      capCount[f] = running;
    }

    return { nFrames, nP, nE, totalSteps, frameSteps, captureFrame, captureStep, P, E, capCount };
  }

  // ---- WebGL1 Road Renderer (with automatic 2D Canvas fallback) ----
  function createRoadRenderer(glCanvas) {
    let gl = null;
    try {
      gl = glCanvas.getContext("webgl", {
        antialias: true,
        alpha: false,
        preserveDrawingBuffer: false,
      }) || glCanvas.getContext("experimental-webgl", { antialias: true, alpha: false });
    } catch (_) {
      gl = null;
    }

    if (!gl) {
      const ctx2d = glCanvas.getContext("2d");
      let offscreen = null;
      let cachedKey = "";
      return {
        isWebGL: false,
        uploadGraph() {
          cachedKey = "";
        },
        resize(w, h, dpr) {
          glCanvas.width = Math.max(1, Math.round(w * dpr));
          glCanvas.height = Math.max(1, Math.round(h * dpr));
          cachedKey = "";
        },
        draw(graph, cam, w, h, dpr) {
          if (!ctx2d || !graph) return;
          ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx2d.fillStyle = "#ffffff";
          ctx2d.fillRect(0, 0, w, h);
          const scale = cam.baseScale * cam.zoom;
          const ox = w * 0.5 - cam.cx * scale;
          const oy = h * 0.5 - cam.cy * scale;
          const lw = graph.nV > 20000 ? 0.55 : 0.85;
          // Reuse offscreen raster when stationary & zoomed out for big cities
          const key = `${graph.nV}:${w}:${h}:${dpr}:${cam.cx.toFixed(5)}:${cam.cy.toFixed(5)}:${cam.zoom.toFixed(4)}`;
          if (key === cachedKey && offscreen) {
            ctx2d.setTransform(1, 0, 0, 1, 0, 0);
            ctx2d.drawImage(offscreen, 0, 0);
            return;
          }
          ctx2d.strokeStyle = cam.zoom > 2.2 ? "#b2bfcc" : "#c3cdd8";
          ctx2d.lineWidth = lw;
          ctx2d.beginPath();
          const lv = graph.lineVerts;
          const minX = -2, maxX = w + 2, minY = -2, maxY = h + 2;
          for (let i = 0; i < lv.length; i += 4) {
            const x0 = lv[i] * scale + ox;
            const y0 = lv[i + 1] * scale + oy;
            const x1 = lv[i + 2] * scale + ox;
            const y1 = lv[i + 3] * scale + oy;
            if ((x0 < minX && x1 < minX) || (x0 > maxX && x1 > maxX) ||
                (y0 < minY && y1 < minY) || (y0 > maxY && y1 > maxY)) {
              continue;
            }
            ctx2d.moveTo(x0, y0);
            ctx2d.lineTo(x1, y1);
          }
          ctx2d.stroke();
          if (!offscreen) offscreen = document.createElement("canvas");
          offscreen.width = glCanvas.width;
          offscreen.height = glCanvas.height;
          offscreen.getContext("2d").drawImage(glCanvas, 0, 0);
          cachedKey = key;
        },
      };
    }

    const vsSrc = `
      attribute vec2 a_pos;
      uniform vec2 u_center;
      uniform vec2 u_scale;
      void main() {
        vec2 clip = (a_pos - u_center) * u_scale;
        gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
      }
    `;
    const fsSrc = `
      precision mediump float;
      uniform vec4 u_color;
      void main() {
        gl_FragColor = u_color;
      }
    `;
    function compile(type, src) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    }
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(prog);
    gl.useProgram(prog);

    const locPos = gl.getAttribLocation(prog, "a_pos");
    const locCenter = gl.getUniformLocation(prog, "u_center");
    const locScale = gl.getUniformLocation(prog, "u_scale");
    const locColor = gl.getUniformLocation(prog, "u_color");

    const vboCache = new Map();
    let activeVertCount = 0;

    return {
      isWebGL: true,
      uploadGraph(key, graph) {
        let entry = vboCache.get(key);
        if (!entry) {
          const buf = gl.createBuffer();
          gl.bindBuffer(gl.ARRAY_BUFFER, buf);
          gl.bufferData(gl.ARRAY_BUFFER, graph.lineVerts, gl.STATIC_DRAW);
          entry = { buf, count: graph.nE * 2 };
          vboCache.set(key, entry);
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, entry.buf);
        gl.enableVertexAttribArray(locPos);
        gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 0, 0);
        activeVertCount = entry.count;
      },
      resize(w, h, dpr) {
        glCanvas.width = Math.max(1, Math.round(w * dpr));
        glCanvas.height = Math.max(1, Math.round(h * dpr));
        gl.viewport(0, 0, glCanvas.width, glCanvas.height);
      },
      draw(graph, cam, w, h) {
        gl.clearColor(1.0, 1.0, 1.0, 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        if (!graph || activeVertCount === 0) return;
        const scalePx = cam.baseScale * cam.zoom;
        gl.useProgram(prog);
        gl.uniform2f(locCenter, cam.cx, cam.cy);
        gl.uniform2f(locScale, (2.0 * scalePx) / w, (2.0 * scalePx) / h);
        const col = cam.zoom > 2.4 ? COLORS.roadZoomed : COLORS.road;
        gl.uniform4f(locColor, col[0], col[1], col[2], col[3]);
        gl.drawArrays(gl.LINES, 0, activeVertCount);
      },
    };
  }

  // ---- Main Viewer Controller ----
  class ReplayViewer {
    constructor() {
      this.stage = el("replay-stage");
      this.glCanvas = el("replay-gl-canvas");
      this.overlayCanvas = el("replay-overlay-canvas");
      if (!this.stage || !this.glCanvas || !this.overlayCanvas) return;

      this.ctx = this.overlayCanvas.getContext("2d");
      this.roads = createRoadRenderer(this.glCanvas);

      this.scenarioTabs = el("scenario-tabs");
      this.loadingEl = el("demo-loading");
      this.loadingText = el("demo-loading-text");
      this.cityEl = el("demo-city");
      this.subtitleEl = el("demo-subtitle");
      this.captionTextEl = el("demo-caption-text");
      this.captionMetaEl = el("demo-caption-meta");
      this.stepReadoutEl = el("readout-step");
      this.capReadoutEl = el("readout-captured");
      this.scrubber = el("replay-scrubber");
      this.sparkline = el("capture-sparkline");
      this.playBtn = el("btn-play");
      this.trailsBtn = el("btn-trails");
      this.spotlightBtn = el("btn-spotlight");
      this.inspectorEl = el("demo-inspector");
      this.inspectorTitle = el("inspector-title");
      this.inspectorBody = el("inspector-body");
      this.followBtn = el("btn-follow");
      this.toastEl = el("demo-toast");

      this.manifest = null;
      this.graphCache = new Map();
      this.trajCache = new Map();
      this.currentEp = null;
      this.graph = null;
      this.traj = null;

      this.width = 800;
      this.height = 480;
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);

      this.cam = { cx: 0, cy: 0, zoom: 1, baseScale: 500 };
      this.camTarget = null;

      this.playing = true;
      this.speed = 1;
      this.showTrails = true;
      this.spotlightIdx = -1;
      this.followSpotlight = false;
      this.frameFloat = 0; // continuous frame position in [0, nFrames - 1]
      this.lastTime = 0;
      this.holdEndTimer = 0;
      this.isFocused = false;
      this.toastTimer = null;

      this.capturePulses = []; // [{ x, y, birthMs }]
      this.lastRenderedFrame = -1;
      this.dirtyRoads = true;
      this.dragging = false;
      this.pointerDownPos = { x: 0, y: 0 };
      this.lastPointerPos = { x: 0, y: 0 };
      this.activePointers = new Map();
      this.lastPinchDist = null;

      this.init();
    }

    async init() {
      this.bindUI();
      this.resize();
      window.addEventListener("resize", () => this.resize());

      try {
        const resp = await fetch("./data/manifest.json");
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        this.manifest = await resp.json();
        this.renderScenarioTabs();
        await this.loadEpisode(this.manifest.episodes[0].id);
        requestAnimationFrame((t) => this.tick(t));
      } catch (err) {
        this.showLoading(
          location.protocol === "file:"
            ? "Open via a local HTTP server (python3 website/serve_local.py) to load binary replay bundles."
            : `Unable to load replay manifest: ${err.message}`,
          false
        );
      }
    }

    renderScenarioTabs() {
      this.scenarioTabs.innerHTML = "";
      for (const ep of this.manifest.episodes) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "scenario-tab";
        btn.dataset.epId = ep.id;
        btn.id = `scenario-${ep.id}`;
        const vLabel = ep.n_vertices >= 10000
          ? `${Math.round(ep.n_vertices / 1000)}k`
          : `${(ep.n_vertices / 1000).toFixed(1)}k`;
        btn.innerHTML = `<span>${ep.short_label}</span><span class="tier-tag">${vLabel}v</span>`;
        btn.addEventListener("click", () => this.loadEpisode(ep.id));
        this.scenarioTabs.appendChild(btn);
      }
    }

    showLoading(text, showSpinner = true) {
      if (!this.loadingEl) return;
      this.loadingText.textContent = text;
      const sp = this.loadingEl.querySelector(".spinner");
      if (sp) sp.style.display = showSpinner ? "block" : "none";
      this.loadingEl.classList.remove("hidden");
    }

    hideLoading() {
      if (this.loadingEl) this.loadingEl.classList.add("hidden");
    }

    showToast(msg) {
      if (!this.toastEl) return;
      this.toastEl.textContent = msg;
      this.toastEl.classList.add("show");
      clearTimeout(this.toastTimer);
      this.toastTimer = setTimeout(() => this.toastEl.classList.remove("show"), 1800);
    }

    async loadEpisode(epId) {
      const ep = this.manifest.episodes.find((x) => x.id === epId);
      if (!ep) return;
      this.currentEp = ep;

      // Update active tab UI immediately
      for (const node of this.scenarioTabs.querySelectorAll(".scenario-tab")) {
        node.classList.toggle("active", node.dataset.epId === epId);
      }

      const needGraph = !this.graphCache.has(ep.graph_key);
      const needTraj = !this.trajCache.has(ep.id);
      if (needGraph || needTraj) {
        const parts = [];
        if (needGraph) parts.push(`${ep.n_vertices.toLocaleString()}-vertex street graph`);
        if (needTraj) parts.push(`${ep.n_pursuers}v${ep.n_evaders} trajectory`);
        this.showLoading(`Loading ${ep.city} ${parts.join(" & ")}…`);
      }

      try {
        const [graph, traj] = await Promise.all([
          needGraph
            ? fetchBinaryMaybeGzip(`./data/${ep.graph_file}`).then((b) => {
                const g = decodeGraph(b);
                this.graphCache.set(ep.graph_key, g);
                return g;
              })
            : Promise.resolve(this.graphCache.get(ep.graph_key)),
          needTraj
            ? fetchBinaryMaybeGzip(`./data/${ep.traj_file}`).then((b) => {
                const tr = decodeTrajectory(b);
                this.trajCache.set(ep.id, tr);
                return tr;
              })
            : Promise.resolve(this.trajCache.get(ep.id)),
        ]);

        // Guard against race if user switched quickly
        if (this.currentEp.id !== epId) return;

        this.graph = graph;
        this.traj = traj;
        this.roads.uploadGraph(ep.graph_key, graph);

        this.frameFloat = 0;
        this.lastRenderedFrame = -1;
        this.holdEndTimer = 0;
        this.capturePulses = [];
        this.spotlightIdx = -1;
        this.followSpotlight = false;
        this.updateSpotlightUI();

        this.fitCamera(true);
        this.updateEpisodeMetadata(ep);
        this.drawSparkline();
        this.scrubber.max = String(Math.max(0, traj.nFrames - 1));
        this.scrubber.value = "0";
        this.updateReadouts(0);
        this.dirtyRoads = true;
        this.hideLoading();
      } catch (err) {
        this.showLoading(`Failed to load ${ep.short_label}: ${err.message}`, false);
      }
    }

    updateEpisodeMetadata(ep) {
      this.cityEl.textContent = ep.city;
      this.subtitleEl.textContent = `${ep.n_vertices.toLocaleString()} vertices · ${ep.n_edges.toLocaleString()} roads · ${ep.n_pursuers}v${ep.n_evaders} · vs. ${ep.test_opponent}`;
      this.captionTextEl.textContent = ep.summary;
      const strideText = ep.stride === 1 ? "every step" : `stride ${ep.stride}`;
      this.captionMetaEl.textContent = `${ep.model} (${ep.seed}) · Trained on ${ep.trained_against} · ${strideText}`;
    }

    drawSparkline() {
      const svg = this.sparkline;
      if (!svg || !this.currentEp) return;
      const curve = this.currentEp.capture_curve;
      const totalS = this.currentEp.total_steps || 1;
      const totalE = this.currentEp.n_evaders || 1;
      const w = 1000;
      const h = 36;
      let d = `M 0 ${h}`;
      let lineD = "";
      for (let i = 0; i < curve.length; i++) {
        const x = (curve[i][0] / totalS) * w;
        const y = h - 2 - (curve[i][1] / totalE) * (h - 6);
        d += ` L ${x.toFixed(1)} ${y.toFixed(1)}`;
        lineD += (i === 0 ? "M" : "L") + ` ${x.toFixed(1)} ${y.toFixed(1)}`;
      }
      d += ` L ${w} ${h} Z`;
      svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
      svg.setAttribute("preserveAspectRatio", "none");
      svg.innerHTML = `
        <path d="${d}" fill="rgba(8, 95, 201, 0.10)"></path>
        <path d="${lineD}" fill="none" stroke="rgba(8, 95, 201, 0.55)" stroke-width="1.6" vector-effect="non-scaling-stroke"></path>
      `;
    }

    resize() {
      const rect = this.stage.getBoundingClientRect();
      this.width = Math.max(200, Math.round(rect.width));
      this.height = Math.max(200, Math.round(rect.height));
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);

      this.roads.resize(this.width, this.height, this.dpr);
      this.overlayCanvas.width = Math.max(1, Math.round(this.width * this.dpr));
      this.overlayCanvas.height = Math.max(1, Math.round(this.height * this.dpr));

      if (this.graph) {
        const pad = 28;
        this.cam.baseScale = Math.min(
          (this.width - pad * 2) / this.graph.aspectW,
          (this.height - pad * 2) / this.graph.aspectH
        );
      }
      this.dirtyRoads = true;
    }

    fitCamera(instant = false) {
      if (!this.graph) return;
      const pad = 28;
      this.cam.baseScale = Math.min(
        (this.width - pad * 2) / this.graph.aspectW,
        (this.height - pad * 2) / this.graph.aspectH
      );
      if (instant) {
        this.cam.cx = 0;
        this.cam.cy = 0;
        this.cam.zoom = 1;
        this.camTarget = null;
      } else {
        this.camTarget = { cx: 0, cy: 0, zoom: 1 };
      }
      this.dirtyRoads = true;
    }

    worldToScreen(wx, wy) {
      const scale = this.cam.baseScale * this.cam.zoom;
      return [
        this.width * 0.5 + (wx - this.cam.cx) * scale,
        this.height * 0.5 + (wy - this.cam.cy) * scale,
      ];
    }

    screenToWorld(sx, sy) {
      const scale = this.cam.baseScale * this.cam.zoom;
      return [
        this.cam.cx + (sx - this.width * 0.5) / scale,
        this.cam.cy + (sy - this.height * 0.5) / scale,
      ];
    }

    zoomAt(factor, sx, sy) {
      const oldZoom = this.cam.zoom;
      const newZoom = Math.min(28, Math.max(0.85, oldZoom * factor));
      if (Math.abs(newZoom - oldZoom) < 1e-4) return;
      const [wx, wy] = this.screenToWorld(sx, sy);
      this.cam.zoom = newZoom;
      const newScale = this.cam.baseScale * newZoom;
      this.cam.cx = wx - (sx - this.width * 0.5) / newScale;
      this.cam.cy = wy - (sy - this.height * 0.5) / newScale;
      this.camTarget = null;
      this.dirtyRoads = true;
    }

    focusOnPursuer(idx, gentleZoom = true) {
      if (!this.graph || !this.traj || idx < 0 || idx >= this.traj.nP) return;
      const f = Math.min(this.traj.nFrames - 1, Math.floor(this.frameFloat));
      const v = this.traj.P[f * this.traj.nP + idx];
      const wx = this.graph.xy[v * 2];
      const wy = this.graph.xy[v * 2 + 1];
      let targetZoom = this.cam.zoom;
      if (gentleZoom) {
        const desired = this.graph.nV > 30000 ? 6.5 : 2.6;
        if (targetZoom < desired) targetZoom = desired;
      }
      this.camTarget = { cx: wx, cy: wy, zoom: targetZoom };
    }

    pickInterestingPursuer() {
      if (!this.graph || !this.traj) return 0;
      const f = Math.min(this.traj.nFrames - 1, Math.floor(this.frameFloat));
      const { nP, nE, P, E, captureFrame } = this.traj;
      const xy = this.graph.xy;
      let bestIdx = 0;
      let bestDist = Infinity;
      // Sample up to 80 pursuers & 120 active evaders to stay O(1) even at 1000v1000
      const pStep = Math.max(1, Math.floor(nP / 80));
      const eStep = Math.max(1, Math.floor(nE / 120));
      for (let i = 0; i < nP; i += pStep) {
        const pv = P[f * nP + i];
        const px = xy[pv * 2], py = xy[pv * 2 + 1];
        for (let j = 0; j < nE; j += eStep) {
          if (captureFrame[j] >= 0 && captureFrame[j] <= f) continue;
          const ev = E[f * nE + j];
          const dx = xy[ev * 2] - px;
          const dy = xy[ev * 2 + 1] - py;
          const d2 = dx * dx + dy * dy;
          if (d2 < bestDist) {
            bestDist = d2;
            bestIdx = i;
          }
        }
      }
      return bestIdx;
    }

    updateSpotlightUI() {
      const active = this.spotlightIdx >= 0;
      this.spotlightBtn.classList.toggle("is-on", active);
      this.inspectorEl.classList.toggle("hidden", !active);
      this.followBtn.classList.toggle("active", this.followSpotlight);
      if (active) this.updateInspectorText(Math.floor(this.frameFloat));
    }

    updateInspectorText(f) {
      if (!this.graph || !this.traj || this.spotlightIdx < 0) return;
      const { nP, nFrames, P } = this.traj;
      const i = this.spotlightIdx;
      const v = P[f * nP + i];
      const deg = this.graph.adjOffsets[v + 1] - this.graph.adjOffsets[v];
      const fNext = Math.min(nFrames - 1, f + 1);
      const u = P[fNext * nP + i];
      const moveDesc = f === nFrames - 1
        ? "Episode cleared"
        : u === v
          ? `Stay at #${v}`
          : `#${v} → #${u}`;
      this.inspectorTitle.textContent = `Pursuer #${i} · Action-Scoring N[v]`;
      this.inspectorBody.innerHTML =
        `Vertex <strong>#${v}</strong> · Legal set <strong>|N[v]| = ${deg + 1}</strong> ` +
        `(stay + ${deg} adj.)<br>Chosen move: <strong>${moveDesc}</strong>`;
    }

    findNearestPursuer(sx, sy) {
      if (!this.graph || !this.traj) return -1;
      const f = Math.min(this.traj.nFrames - 1, Math.floor(this.frameFloat));
      const { nP, P } = this.traj;
      const xy = this.graph.xy;
      let best = -1;
      let bestD2 = 22 * 22;
      for (let i = 0; i < nP; i++) {
        const v = P[f * nP + i];
        const [px, py] = this.worldToScreen(xy[v * 2], xy[v * 2 + 1]);
        const d2 = (px - sx) * (px - sx) + (py - sy) * (py - sy);
        if (d2 < bestD2) {
          bestD2 = d2;
          best = i;
        }
      }
      return best;
    }

    updateReadouts(f) {
      if (!this.traj) return;
      const step = this.traj.frameSteps[f];
      const cap = this.traj.capCount[f];
      const pct = ((cap / this.traj.nE) * 100).toFixed(cap === this.traj.nE ? 0 : 1);
      this.stepReadoutEl.textContent = `Step ${step.toLocaleString()} / ${this.traj.totalSteps.toLocaleString()}`;
      this.capReadoutEl.textContent = `Captured ${cap.toLocaleString()} / ${this.traj.nE.toLocaleString()} (${pct}%)`;
    }

    baseFpsForEpisode() {
      if (!this.currentEp) return 20;
      const nf = this.currentEp.n_frames;
      if (nf < 200) return 14;
      if (nf > 600) return 28;
      return 20;
    }

    tick(now) {
      if (!this.lastTime) this.lastTime = now;
      const dt = Math.min(0.05, (now - this.lastTime) / 1000);
      this.lastTime = now;

      // Smooth camera easing (for Spotlight focus / Reset)
      if (this.camTarget) {
        const k = 1 - Math.exp(-8.5 * dt);
        this.cam.cx += (this.camTarget.cx - this.cam.cx) * k;
        this.cam.cy += (this.camTarget.cy - this.cam.cy) * k;
        this.cam.zoom += (this.camTarget.zoom - this.cam.zoom) * k;
        if (
          Math.abs(this.camTarget.cx - this.cam.cx) < 1e-4 &&
          Math.abs(this.camTarget.cy - this.cam.cy) < 1e-4 &&
          Math.abs(this.camTarget.zoom - this.cam.zoom) < 1e-3
        ) {
          this.cam.cx = this.camTarget.cx;
          this.cam.cy = this.camTarget.cy;
          this.cam.zoom = this.camTarget.zoom;
          this.camTarget = null;
        }
        this.dirtyRoads = true;
      }

      if (this.graph && this.traj) {
        const maxF = this.traj.nFrames - 1;
        if (this.playing) {
          if (this.frameFloat >= maxF) {
            this.holdEndTimer += dt;
            if (this.holdEndTimer >= 1.6) {
              this.holdEndTimer = 0;
              this.frameFloat = 0;
              this.lastRenderedFrame = 0;
              this.capturePulses = [];
            }
          } else {
            this.frameFloat = Math.min(
              maxF,
              this.frameFloat + dt * this.baseFpsForEpisode() * this.speed
            );
          }
        }

        const f = Math.min(maxF, Math.floor(this.frameFloat));
        const alpha = this.frameFloat - f;

        if (f !== this.lastRenderedFrame) {
          // Spawn subtle expanding pulse rings on newly captured evaders
          if (this.lastRenderedFrame >= 0 && f > this.lastRenderedFrame && f - this.lastRenderedFrame <= 3) {
            const { nE, E, captureFrame } = this.traj;
            const maxPulses = nE > 500 ? 12 : 40;
            for (let j = 0; j < nE && this.capturePulses.length < maxPulses; j++) {
              const cf = captureFrame[j];
              if (cf > this.lastRenderedFrame && cf <= f) {
                const ev = E[cf * nE + j];
                this.capturePulses.push({
                  wx: this.graph.xy[ev * 2],
                  wy: this.graph.xy[ev * 2 + 1],
                  birth: now,
                });
              }
            }
          }
          this.lastRenderedFrame = f;
          this.scrubber.value = String(f);
          this.updateReadouts(f);
          if (this.spotlightIdx >= 0) {
            this.updateInspectorText(f);
          }
        }

        if (this.followSpotlight && this.spotlightIdx >= 0 && !this.dragging) {
          const pv = this.traj.P[f * this.traj.nP + this.spotlightIdx];
          const pvn = this.traj.P[Math.min(maxF, f + 1) * this.traj.nP + this.spotlightIdx];
          const tx = this.graph.xy[pv * 2] + (this.graph.xy[pvn * 2] - this.graph.xy[pv * 2]) * alpha;
          const ty = this.graph.xy[pv * 2 + 1] + (this.graph.xy[pvn * 2 + 1] - this.graph.xy[pv * 2 + 1]) * alpha;
          const k = 1 - Math.exp(-6 * dt);
          this.cam.cx += (tx - this.cam.cx) * k;
          this.cam.cy += (ty - this.cam.cy) * k;
          this.dirtyRoads = true;
        }

        if (this.dirtyRoads) {
          this.roads.draw(this.graph, this.cam, this.width, this.height, this.dpr);
          this.dirtyRoads = false;
        }

        this.drawOverlay(f, alpha, now);
      }

      requestAnimationFrame((t) => this.tick(t));
    }

    drawOverlay(f, alpha, now) {
      const ctx = this.ctx;
      const w = this.width;
      const h = this.height;
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const { xy, adjOffsets, adjNeighbors } = this.graph;
      const { nFrames, nP, nE, P, E, captureFrame } = this.traj;
      const fNext = Math.min(nFrames - 1, f + 1);
      const scale = this.cam.baseScale * this.cam.zoom;
      const ox = w * 0.5 - this.cam.cx * scale;
      const oy = h * 0.5 - this.cam.cy * scale;

      const dotR = nP <= 10
        ? Math.min(9.5, 5.2 + this.cam.zoom * 0.5)
        : nP <= 100
          ? Math.min(7.5, 3.6 + this.cam.zoom * 0.45)
          : Math.min(6.0, 2.0 + Math.sqrt(this.cam.zoom) * 0.75);

      const crossR = Math.max(2.0, dotR * 0.85);

      // 1. Optional motion trails (following actual recorded graph vertices)
      if (this.showTrails) {
        const tail = nP <= 10 ? 22 : nP <= 100 ? 10 : 5;
        const fStart = Math.max(0, f - tail);

        // Active evader trails
        ctx.strokeStyle = COLORS.evaderTrail;
        ctx.lineWidth = nP <= 10 ? 2.0 : 1.0;
        ctx.globalAlpha = nP > 200 ? 0.55 : 0.75;
        ctx.beginPath();
        for (let j = 0; j < nE; j++) {
          if (captureFrame[j] >= 0 && captureFrame[j] <= f) continue;
          let v0 = E[fStart * nE + j];
          let x0 = xy[v0 * 2] * scale + ox;
          let y0 = xy[v0 * 2 + 1] * scale + oy;
          ctx.moveTo(x0, y0);
          for (let k = fStart + 1; k <= f; k++) {
            const vk = E[k * nE + j];
            ctx.lineTo(xy[vk * 2] * scale + ox, xy[vk * 2 + 1] * scale + oy);
          }
        }
        ctx.stroke();

        // Pursuer trails
        ctx.strokeStyle = COLORS.pursuerTrail;
        ctx.lineWidth = nP <= 10 ? 2.2 : 1.05;
        ctx.globalAlpha = nP > 200 ? 0.55 : 0.82;
        ctx.beginPath();
        for (let i = 0; i < nP; i++) {
          let v0 = P[fStart * nP + i];
          ctx.moveTo(xy[v0 * 2] * scale + ox, xy[v0 * 2 + 1] * scale + oy);
          for (let k = fStart + 1; k <= f; k++) {
            const vk = P[k * nP + i];
            ctx.lineTo(xy[vk * 2] * scale + ox, xy[vk * 2 + 1] * scale + oy);
          }
        }
        ctx.stroke();
        ctx.globalAlpha = 1.0;
      }

      // 2. Captured evader crosses (×)
      ctx.strokeStyle = COLORS.captured;
      ctx.lineWidth = nE <= 100 ? 1.8 : 1.1;
      ctx.globalAlpha = nE > 500 ? 0.65 : 0.88;
      ctx.beginPath();
      for (let j = 0; j < nE; j++) {
        const cf = captureFrame[j];
        if (cf >= 0 && cf <= f) {
          const v = E[cf * nE + j];
          const x = xy[v * 2] * scale + ox;
          const y = xy[v * 2 + 1] * scale + oy;
          if (x < -12 || x > w + 12 || y < -12 || y > h + 12) continue;
          ctx.moveTo(x - crossR, y - crossR);
          ctx.lineTo(x + crossR, y + crossR);
          ctx.moveTo(x + crossR, y - crossR);
          ctx.lineTo(x - crossR, y + crossR);
        }
      }
      ctx.stroke();
      ctx.globalAlpha = 1.0;

      // 3. Expanding subtle capture pulses (360ms)
      if (this.capturePulses.length > 0) {
        const alive = [];
        for (let k = 0; k < this.capturePulses.length; k++) {
          const p = this.capturePulses[k];
          const age = (now - p.birth) / 360;
          if (age < 1) {
            const x = p.wx * scale + ox;
            const y = p.wy * scale + oy;
            ctx.strokeStyle = COLORS.pursuer;
            ctx.globalAlpha = (1 - age) * 0.6;
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.arc(x, y, crossR + age * (dotR * 2.6 + 6), 0, Math.PI * 2);
            ctx.stroke();
            alive.push(p);
          }
        }
        ctx.globalAlpha = 1.0;
        this.capturePulses = alive;
      }

      // 4. Spotlight N[v] underlays (incident roads + candidate nodes)
      let spotInfo = null;
      if (this.spotlightIdx >= 0 && this.spotlightIdx < nP) {
        const i = this.spotlightIdx;
        const v = P[f * nP + i];
        const u = P[fNext * nP + i];
        const vx = xy[v * 2] * scale + ox;
        const vy = xy[v * 2 + 1] * scale + oy;
        const ux = xy[u * 2] * scale + ox;
        const uy = xy[u * 2 + 1] * scale + oy;
        spotInfo = { v, u, vx, vy, ux, uy };

        const start = adjOffsets[v];
        const end = adjOffsets[v + 1];

        // Soft halo under current vertex
        ctx.fillStyle = "rgba(8, 95, 201, 0.12)";
        ctx.beginPath();
        ctx.arc(vx, vy, Math.max(24, dotR * 3.8), 0, Math.PI * 2);
        ctx.fill();

        // Highlight incident edges from v to every admissible neighbor
        ctx.strokeStyle = COLORS.pursuer;
        ctx.lineWidth = 2.6;
        ctx.globalAlpha = 0.72;
        ctx.beginPath();
        for (let k = start; k < end; k++) {
          const nb = adjNeighbors[k];
          ctx.moveTo(vx, vy);
          ctx.lineTo(xy[nb * 2] * scale + ox, xy[nb * 2 + 1] * scale + oy);
        }
        ctx.stroke();
        ctx.globalAlpha = 1.0;

        // Chosen transition edge emphasized in deep teal
        if (u !== v) {
          ctx.strokeStyle = COLORS.chosen;
          ctx.lineWidth = 3.4;
          ctx.beginPath();
          ctx.moveTo(vx, vy);
          ctx.lineTo(ux, uy);
          ctx.stroke();
        }

        // Draw candidate vertex rings for every legal destination u in N(v)
        const candR = Math.max(5.5, dotR * 1.15);
        for (let k = start; k < end; k++) {
          const nb = adjNeighbors[k];
          const nx = xy[nb * 2] * scale + ox;
          const ny = xy[nb * 2 + 1] * scale + oy;
          const isChosen = nb === u;
          ctx.fillStyle = isChosen ? COLORS.chosen : "#ffffff";
          ctx.strokeStyle = isChosen ? "#ffffff" : COLORS.pursuer;
          ctx.lineWidth = 2.2;
          ctx.beginPath();
          ctx.arc(nx, ny, isChosen ? candR + 1.5 : candR, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          if (isChosen) {
            ctx.strokeStyle = COLORS.chosen;
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.arc(nx, ny, candR + 4.5, 0, Math.PI * 2);
            ctx.stroke();
          }
        }
      }

      // 5. Active evaders (#DA2B20)
      ctx.fillStyle = COLORS.evader;
      ctx.beginPath();
      for (let j = 0; j < nE; j++) {
        if (captureFrame[j] >= 0 && captureFrame[j] <= f) continue;
        const v0 = E[f * nE + j];
        const v1 = E[fNext * nE + j];
        const wx = xy[v0 * 2] + (xy[v1 * 2] - xy[v0 * 2]) * alpha;
        const wy = xy[v0 * 2 + 1] + (xy[v1 * 2 + 1] - xy[v0 * 2 + 1]) * alpha;
        const x = wx * scale + ox;
        const y = wy * scale + oy;
        if (x < -12 || x > w + 12 || y < -12 || y > h + 12) continue;
        ctx.moveTo(x + dotR, y);
        ctx.arc(x, y, dotR, 0, Math.PI * 2);
      }
      ctx.fill();

      // 6. Active pursuers (#085FC9)
      ctx.fillStyle = COLORS.pursuer;
      ctx.beginPath();
      for (let i = 0; i < nP; i++) {
        const v0 = P[f * nP + i];
        const v1 = P[fNext * nP + i];
        const wx = xy[v0 * 2] + (xy[v1 * 2] - xy[v0 * 2]) * alpha;
        const wy = xy[v0 * 2 + 1] + (xy[v1 * 2 + 1] - xy[v0 * 2 + 1]) * alpha;
        const x = wx * scale + ox;
        const y = wy * scale + oy;
        if (x < -12 || x > w + 12 || y < -12 || y > h + 12) continue;
        ctx.moveTo(x + dotR, y);
        ctx.arc(x, y, dotR, 0, Math.PI * 2);
      }
      ctx.fill();

      // Crisp white ring around dots for low/medium team sizes so they pop
      if (nP <= 120) {
        ctx.strokeStyle = "rgba(255,255,255,0.85)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        for (let i = 0; i < nP; i++) {
          const v0 = P[f * nP + i];
          const v1 = P[fNext * nP + i];
          const wx = xy[v0 * 2] + (xy[v1 * 2] - xy[v0 * 2]) * alpha;
          const wy = xy[v0 * 2 + 1] + (xy[v1 * 2 + 1] - xy[v0 * 2 + 1]) * alpha;
          const x = wx * scale + ox;
          const y = wy * scale + oy;
          if (x < -12 || x > w + 12 || y < -12 || y > h + 12) continue;
          ctx.moveTo(x + dotR, y);
          ctx.arc(x, y, dotR, 0, Math.PI * 2);
        }
        ctx.stroke();
      }

      // 7. Highlight ring around the spotlighted pursuer itself
      if (spotInfo) {
        const i = this.spotlightIdx;
        const v0 = P[f * nP + i];
        const v1 = P[fNext * nP + i];
        const px = (xy[v0 * 2] + (xy[v1 * 2] - xy[v0 * 2]) * alpha) * scale + ox;
        const py = (xy[v0 * 2 + 1] + (xy[v1 * 2 + 1] - xy[v0 * 2 + 1]) * alpha) * scale + oy;
        ctx.fillStyle = COLORS.pursuer;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        ctx.arc(px, py, Math.max(7.5, dotR + 2.5), 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.strokeStyle = COLORS.ink;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(px, py, Math.max(11, dotR + 6), 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    bindUI() {
      this.playBtn.addEventListener("click", () => {
        this.playing = !this.playing;
        this.playBtn.textContent = this.playing ? "Pause" : "Play";
        this.playBtn.setAttribute("aria-pressed", String(this.playing));
      });

      el("btn-step-back").addEventListener("click", () => {
        if (!this.traj) return;
        this.playing = false;
        this.playBtn.textContent = "Play";
        this.frameFloat = Math.max(0, Math.floor(this.frameFloat) - 1);
      });

      el("btn-step-fwd").addEventListener("click", () => {
        if (!this.traj) return;
        this.playing = false;
        this.playBtn.textContent = "Play";
        this.frameFloat = Math.min(this.traj.nFrames - 1, Math.floor(this.frameFloat) + 1);
      });

      this.trailsBtn.addEventListener("click", () => {
        this.showTrails = !this.showTrails;
        this.trailsBtn.classList.toggle("is-on", this.showTrails);
      });

      this.spotlightBtn.addEventListener("click", () => {
        if (!this.traj) return;
        if (this.spotlightIdx >= 0) {
          this.spotlightIdx = -1;
          this.followSpotlight = false;
          this.updateSpotlightUI();
        } else {
          this.spotlightIdx = this.pickInterestingPursuer();
          this.focusOnPursuer(this.spotlightIdx, true);
          this.updateSpotlightUI();
        }
      });

      el("btn-next-pursuer").addEventListener("click", () => {
        if (!this.traj) return;
        this.spotlightIdx = (this.spotlightIdx + 1) % this.traj.nP;
        this.focusOnPursuer(this.spotlightIdx, true);
        this.updateSpotlightUI();
      });

      this.followBtn.addEventListener("click", () => {
        this.followSpotlight = !this.followSpotlight;
        this.followBtn.classList.toggle("active", this.followSpotlight);
        if (this.followSpotlight && this.spotlightIdx >= 0) {
          this.focusOnPursuer(this.spotlightIdx, false);
        }
      });

      el("btn-close-inspector").addEventListener("click", () => {
        this.spotlightIdx = -1;
        this.followSpotlight = false;
        this.updateSpotlightUI();
      });

      el("btn-zoom-in").addEventListener("click", () =>
        this.zoomAt(1.45, this.width * 0.5, this.height * 0.5)
      );
      el("btn-zoom-out").addEventListener("click", () =>
        this.zoomAt(1 / 1.45, this.width * 0.5, this.height * 0.5)
      );
      el("btn-zoom-reset").addEventListener("click", () => {
        this.followSpotlight = false;
        this.followBtn.classList.remove("active");
        this.fitCamera(false);
      });

      for (const sb of document.querySelectorAll(".speed-btn")) {
        sb.addEventListener("click", () => {
          this.speed = parseFloat(sb.dataset.speed || "1");
          for (const other of document.querySelectorAll(".speed-btn")) {
            other.classList.toggle("active", other === sb);
          }
        });
      }

      this.scrubber.addEventListener("input", () => {
        if (!this.traj) return;
        this.playing = false;
        this.playBtn.textContent = "Play";
        this.holdEndTimer = 0;
        this.capturePulses = [];
        this.frameFloat = parseInt(this.scrubber.value, 10) || 0;
      });

      // Focus tracking for scroll-safe wheel zoom & keyboard controls
      this.stage.addEventListener("focus", () => {
        this.isFocused = true;
        this.stage.classList.add("is-focused");
      });
      this.stage.addEventListener("blur", () => {
        this.isFocused = false;
        this.stage.classList.remove("is-focused");
      });
      this.stage.addEventListener("keydown", (e) => {
        if (!this.traj) return;
        if (e.code === "Space") {
          e.preventDefault();
          this.playBtn.click();
        } else if (e.code === "ArrowLeft") {
          e.preventDefault();
          el("btn-step-back").click();
        } else if (e.code === "ArrowRight") {
          e.preventDefault();
          el("btn-step-fwd").click();
        }
      });

      // Scroll-safe wheel zoom
      this.stage.addEventListener(
        "wheel",
        (e) => {
          if (e.ctrlKey || e.metaKey || this.isFocused) {
            e.preventDefault();
            const rect = this.stage.getBoundingClientRect();
            const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
            this.zoomAt(factor, e.clientX - rect.left, e.clientY - rect.top);
          } else {
            this.showToast("Click map or hold Ctrl + scroll to zoom");
          }
        },
        { passive: false }
      );

      // Pointer drag pan + tap-to-spotlight pursuer + pinch zoom
      this.stage.addEventListener("pointerdown", (e) => {
        if (e.target.closest(".demo-inspector") || e.target.closest(".demo-zoom-pad")) return;
        this.stage.focus({ preventScroll: true });
        this.stage.setPointerCapture(e.pointerId);
        this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (this.activePointers.size === 1) {
          this.dragging = true;
          this.pointerDownPos = { x: e.clientX, y: e.clientY };
          this.lastPointerPos = { x: e.clientX, y: e.clientY };
          this.camTarget = null;
        } else if (this.activePointers.size === 2) {
          this.dragging = false;
          const pts = Array.from(this.activePointers.values());
          this.lastPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        }
      });

      this.stage.addEventListener("pointermove", (e) => {
        if (!this.activePointers.has(e.pointerId)) return;
        this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

        if (this.activePointers.size === 2) {
          const pts = Array.from(this.activePointers.values());
          const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
          if (this.lastPinchDist && dist > 10) {
            const rect = this.stage.getBoundingClientRect();
            const mx = (pts[0].x + pts[1].x) * 0.5 - rect.left;
            const my = (pts[0].y + pts[1].y) * 0.5 - rect.top;
            this.zoomAt(dist / this.lastPinchDist, mx, my);
          }
          this.lastPinchDist = dist;
          return;
        }

        if (!this.dragging) return;
        const dx = e.clientX - this.lastPointerPos.x;
        const dy = e.clientY - this.lastPointerPos.y;
        this.lastPointerPos = { x: e.clientX, y: e.clientY };
        const scale = this.cam.baseScale * this.cam.zoom;
        this.cam.cx -= dx / scale;
        this.cam.cy -= dy / scale;
        this.dirtyRoads = true;
      });

      const endPointer = (e) => {
        const wasSingle = this.activePointers.size === 1;
        this.activePointers.delete(e.pointerId);
        if (this.activePointers.size < 2) this.lastPinchDist = null;
        if (wasSingle && this.dragging) {
          this.dragging = false;
          const moveDist = Math.hypot(
            e.clientX - this.pointerDownPos.x,
            e.clientY - this.pointerDownPos.y
          );
          if (moveDist < 6) {
            const rect = this.stage.getBoundingClientRect();
            const hit = this.findNearestPursuer(e.clientX - rect.left, e.clientY - rect.top);
            if (hit >= 0) {
              this.spotlightIdx = hit;
              this.updateSpotlightUI();
            }
          }
        }
      };
      this.stage.addEventListener("pointerup", endPointer);
      this.stage.addEventListener("pointercancel", endPointer);

      this.stage.addEventListener("dblclick", (e) => {
        if (e.target.closest(".demo-inspector") || e.target.closest(".demo-zoom-pad")) return;
        const rect = this.stage.getBoundingClientRect();
        this.zoomAt(1.8, e.clientX - rect.left, e.clientY - rect.top);
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    new ReplayViewer();
  });
})();
