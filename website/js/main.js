/**
 * AS-MARL Project Page — Interactive Charts, Benchmark Tables, Gallery & Lightbox
 */

(function () {
  "use strict";

  // --------------------------------------------------------------------------
  // Verified data from the AS-MARL manuscript & paper-artifacts-v3
  // --------------------------------------------------------------------------
  const ACTION_SCORING_GAINS = {
    "Small Vor.": [
      { algo: "QPLEX", delta: 46.5, lo: 38.2, hi: 54.8 },
      { algo: "MAPPO", delta: 44.0, lo: 37.7, hi: 50.0 },
      { algo: "CommNet", delta: 32.2, lo: 24.9, hi: 40.1 },
      { algo: "TarMAC", delta: 28.2, lo: 18.4, hi: 39.8 },
      { algo: "IPPO", delta: 26.0, lo: 17.5, hi: 35.2 },
    ],
    "Medium Vor.": [
      { algo: "QPLEX", delta: 65.0, lo: 57.1, hi: 72.7 },
      { algo: "MAPPO", delta: 48.2, lo: 40.9, hi: 55.4 },
      { algo: "IPPO", delta: 46.6, lo: 37.1, hi: 55.4 },
      { algo: "TarMAC", delta: 36.3, lo: 24.8, hi: 48.5 },
      { algo: "CommNet", delta: 34.7, lo: 26.7, hi: 43.0 },
    ],
    "Large Vor.": [
      { algo: "MAPPO", delta: 38.0, lo: 31.4, hi: 44.6 },
      { algo: "IPPO", delta: 31.6, lo: 24.5, hi: 39.2 },
      { algo: "TarMAC", delta: 29.7, lo: 22.7, hi: 37.3 },
      { algo: "CommNet", delta: 24.2, lo: 17.9, hi: 31.2 },
      { algo: "QPLEX", delta: 12.2, lo: 8.0, hi: 16.6 },
    ],
    "Large Terr.": [
      { algo: "QPLEX", delta: 56.5, lo: 45.2, hi: 67.0 },
      { algo: "IPPO", delta: 50.6, lo: 42.7, hi: 58.8 },
      { algo: "MAPPO", delta: 19.0, lo: 14.4, hi: 24.4 },
      { algo: "TarMAC", delta: 8.4, lo: 0.7, hi: 15.7 },
      { algo: "CommNet", delta: 8.1, lo: 2.8, hi: 13.6 },
    ],
    "Large Flee": [
      { algo: "IPPO", delta: 76.2, lo: 67.3, hi: 84.0 },
      { algo: "TarMAC", delta: 65.9, lo: 53.0, hi: 82.0 },
      { algo: "MAPPO", delta: 62.5, lo: 54.3, hi: 70.1 },
      { algo: "CommNet", delta: 61.3, lo: 55.0, hi: 67.8 },
      { algo: "QPLEX", delta: 14.7, lo: 4.1, hi: 31.7 },
    ],
  };

  const PERM_AUDIT = [
    { algo: "QPLEX", flip: 23.1 },
    { algo: "CommNet", flip: 22.8, note: "78.1% teammate drift" },
    { algo: "MAPPO", flip: 22.5 },
    { algo: "TarMAC", flip: 20.5, note: "76.6% teammate drift" },
    { algo: "IPPO", flip: 19.4 },
  ];

  // Format: [name, highlight, medVor, lgFlee, lgVor, lgTerr] where cell = [cap, std, frac, len]
  const TABLE_IV_GROUPS = [
    {
      label: "Trained against Flee (5 seeds for AS-MARL, 3 for learned baselines)",
      rows: [
        ["AS-GNN", true, [68.7, 3.9, 81.2, 1350], [80.0, 7.5, 90.9, 329], [13.3, 4.6, 35.9, 1924], [82.3, 4.8, 85.2, 969]],
        ["AS-MAT (enc-dec)", true, [75.0, 7.2, 86.1, 1289], [98.4, 1.1, 99.4, 211], [25.2, 5.2, 45.3, 1835], [94.7, 1.1, 95.5, 664]],
        ["AS-MAT (joint)", true, [75.6, 3.9, 85.8, 1248], [98.1, 1.1, 98.9, 201], [28.7, 4.3, 48.9, 1797], [90.5, 4.1, 91.9, 731]],
        ["Sequential assignment", false, [95.7, 0.4, 98.4, 853], [100.0, 0.0, 100.0, 173], [79.7, 2.5, 91.9, 1333], [99.6, 0.1, 99.6, 335]],
        ["MAPPO (fixed head)", false, [23.1, 0.8, 42.8, 1827], [88.7, 6.3, 93.5, 263], [5.0, 0.6, 20.2, 1975], [80.0, 1.4, 82.8, 1077]],
        ["AS-MAPPO", false, [37.2, 6.3, 56.5, 1713], [97.3, 0.2, 98.4, 214], [11.6, 2.6, 31.8, 1934], [84.4, 5.7, 86.6, 975]],
        ["AS-IPPO", false, [21.7, 0.9, 42.8, 1846], [97.6, 0.2, 98.8, 233], [5.8, 0.9, 23.8, 1969], [79.3, 3.2, 82.2, 1095]],
        ["AS-CommNet", false, [63.3, 3.5, 76.9, 1432], [95.7, 1.9, 96.5, 208], [26.4, 1.0, 44.3, 1824], [90.9, 1.3, 91.7, 723]],
        ["AS-TarMAC", false, [69.5, 5.8, 82.8, 1380], [95.5, 1.0, 96.6, 212], [25.2, 6.9, 45.4, 1836], [90.9, 1.3, 91.8, 748]],
        ["AS-QPLEX", false, [13.2, 3.7, 28.8, 1899], [71.0, 15.7, 80.0, 335], [1.1, 0.2, 9.6, 1993], [68.5, 10.0, 74.6, 1266]],
      ],
    },
    {
      label: "Trained against Voronoi (5 seeds for AS-MARL, 3 for learned baselines)",
      rows: [
        ["AS-GNN", true, [95.2, 0.9, 98.0, 833], [66.0, 3.5, 88.1, 377], [25.1, 4.6, 55.6, 1850], [82.6, 7.6, 87.2, 989]],
        ["AS-MAT (enc-dec)", true, [96.5, 0.9, 98.8, 801], [78.8, 10.7, 92.5, 340], [50.5, 7.1, 73.9, 1633], [90.0, 6.0, 90.6, 733]],
        ["AS-MAT (joint)", true, [98.6, 0.6, 99.6, 701], [92.7, 1.9, 98.0, 287], [63.3, 2.9, 83.6, 1521], [95.0, 3.8, 95.6, 621]],
        ["Sequential assignment", false, [93.8, 1.4, 97.6, 789], [95.4, 1.6, 98.9, 271], [68.6, 5.3, 86.8, 1430], [99.6, 0.1, 99.6, 328]],
        ["MAPPO (fixed head)", false, [42.9, 4.4, 70.3, 1698], [35.1, 6.5, 53.5, 436], [7.0, 0.4, 28.9, 1965], [79.7, 3.5, 81.0, 1054]],
        ["AS-MAPPO", false, [91.1, 0.6, 96.6, 978], [97.6, 1.0, 98.7, 241], [45.0, 3.9, 73.1, 1688], [98.7, 0.1, 98.8, 511]],
        ["AS-IPPO", false, [89.9, 1.1, 96.5, 1008], [92.1, 1.9, 96.8, 296], [35.0, 4.0, 65.1, 1769], [93.1, 1.6, 94.0, 731]],
        ["AS-CommNet", false, [93.0, 0.6, 97.3, 935], [89.3, 3.4, 93.2, 273], [35.2, 4.2, 60.7, 1761], [93.4, 2.0, 93.8, 662]],
        ["AS-TarMAC", false, [91.2, 3.3, 96.8, 971], [93.7, 1.4, 95.4, 254], [38.5, 4.7, 66.1, 1742], [89.7, 3.7, 90.6, 751]],
        ["AS-QPLEX", false, [72.8, 6.0, 88.9, 1312], [16.3, 15.6, 40.2, 464], [12.2, 2.1, 39.4, 1933], [72.9, 5.6, 75.4, 1116]],
      ],
    },
    {
      label: "Heuristics and online tree search (deterministic / planning baselines)",
      rows: [
        ["Soft-SPD", false, [7.5, null, 27.9, 1952], [89.4, null, 94.9, 293], [1.2, null, 14.4, 1995], [67.4, null, 72.7, 1297]],
        ["PUCT-H (512 sims)", false, [7.1, null, 18.9, 1951], [88.3, null, 93.9, 302], [0.4, null, 6.3, 1999], [60.6, null, 66.5, 1327]],
        ["Greedy-SPD", false, [0.0, null, 3.8, 2000], [0.8, null, 15.8, 497], [0.1, null, 2.2, 1999], [0.4, null, 4.8, 1993]],
      ],
    },
  ];

  const TABLE_VI_GROUPS = [
    {
      label: "Trained against Flee (3v5) → Zero-shot vs. Voronoi",
      rows: [
        ["AS-GNN", true, [49.0, 12.0, 69.6, 1609], [51.7, 13.8, 72.7, 1576], [69.7, 14.5, 89.0, 1268]],
        ["AS-MAT (enc-dec)", true, [45.8, 4.2, 73.2, 1698], [55.7, 2.6, 81.2, 1580], [84.8, 6.9, 97.2, 1108]],
        ["AS-MAT (joint), native", true, [34.9, 17.4, 74.1, 1797], [28.9, 20.8, 74.8, 1835], [57.9, 19.3, 92.7, 1582]],
        ["AS-MAT (joint), grouped", true, [59.0, 6.6, 83.7, 1596], [58.3, 7.7, 86.3, 1598], [84.2, 7.6, 97.2, 1247]],
        ["Sequential assignment", false, [22.8, 11.3, 65.1, 1871], [8.2, 4.1, 54.2, 1960], [0.9, 1.6, 49.5, 1999]],
        ["AS-MAPPO", false, [39.8, 8.8, 73.0, 1749], [46.2, 3.1, 82.0, 1717], [75.8, 1.6, 98.1, 1354]],
        ["AS-IPPO", false, [31.4, 0.8, 61.4, 1808], [39.3, 1.1, 72.7, 1746], [76.7, 0.6, 96.1, 1334]],
        ["AS-CommNet", false, [49.9, 5.7, 79.6, 1687], [48.6, 7.4, 84.6, 1708], [70.8, 4.0, 95.9, 1535]],
        ["AS-TarMAC", false, [60.5, 3.7, 86.0, 1575], [65.6, 0.4, 92.6, 1546], [89.2, 5.7, 99.4, 1225]],
        ["AS-QPLEX", false, [26.7, 16.5, 57.4, 1837], [40.0, 34.3, 66.0, 1702], [55.3, 47.2, 77.3, 1445]],
      ],
    },
    {
      label: "Trained against Voronoi (3v5) → Zero-shot vs. Voronoi",
      rows: [
        ["AS-GNN", true, [72.9, 2.7, 91.0, 1315], [75.9, 8.8, 94.2, 1341], [48.0, 19.4, 85.3, 1673]],
        ["AS-MAT (enc-dec)", true, [53.4, 9.8, 83.8, 1592], [44.5, 20.3, 83.9, 1737], [35.2, 36.7, 81.9, 1800]],
        ["AS-MAT (joint), native", true, [66.1, 7.5, 89.3, 1468], [49.0, 16.4, 84.7, 1674], [55.6, 27.9, 90.5, 1569]],
        ["Sequential assignment", false, [62.9, 18.6, 87.3, 1524], [51.6, 12.3, 85.4, 1687], [30.6, 15.7, 81.9, 1880]],
        ["AS-MAPPO", false, [72.3, 6.5, 89.1, 1459], [55.1, 13.5, 84.0, 1687], [23.3, 10.9, 78.2, 1916]],
        ["AS-IPPO", false, [65.8, 7.6, 91.6, 1508], [52.2, 9.9, 90.6, 1696], [24.2, 14.0, 82.8, 1923]],
        ["AS-CommNet", false, [52.9, 15.1, 82.3, 1627], [58.3, 17.7, 90.6, 1600], [82.6, 18.8, 98.0, 1300]],
        ["AS-TarMAC", false, [55.6, 17.3, 83.2, 1600], [67.2, 15.1, 92.7, 1539], [86.7, 9.9, 98.5, 1167]],
        ["AS-QPLEX", false, [15.0, 11.6, 52.8, 1921], [16.1, 22.7, 61.6, 1906], [28.3, 46.9, 69.5, 1743]],
      ],
    },
    {
      label: "Reference planner",
      rows: [
        ["Factorized Soft-SPD", false, [25.8, null, 61.8, 1876], [37.9, null, 75.6, 1791], [67.2, null, 94.7, 1407]],
      ],
    },
  ];

  // --------------------------------------------------------------------------
  // Action-Scoring Gain Chart (SVG CI Range Plot)
  // --------------------------------------------------------------------------
  function renderGainChart(settingKey) {
    const container = document.getElementById("ci-chart");
    if (!container) return;
    const rows = ACTION_SCORING_GAINS[settingKey] || [];
    const W = 540;
    const H = 228;
    const padL = 86;
    const padR = 64;
    const padT = 18;
    const padB = 34;
    const plotW = W - padL - padR;
    const maxVal = 90;

    const xOf = (v) => padL + (v / maxVal) * plotW;
    const ticks = [0, 20, 40, 60, 80];

    let gridSvg = "";
    for (const t of ticks) {
      const x = xOf(t);
      gridSvg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="${t === 0 ? "#94A3B8" : "#E6ECF2"}" stroke-width="${t === 0 ? 1.4 : 1}" />`;
      gridSvg += `<text x="${x}" y="${H - padB + 16}" text-anchor="middle" font-size="11" fill="#64748B" font-family="JetBrains Mono, monospace">${t > 0 ? "+" + t : "0"}</text>`;
    }
    gridSvg += `<text x="${padL + plotW / 2}" y="${H - 4}" text-anchor="middle" font-size="11" fill="#52657A" font-family="Inter, sans-serif">All-capture rate gain from action scoring (percentage points, 95% bootstrap CI)</text>`;

    let rowsSvg = "";
    const stepY = (H - padT - padB) / rows.length;
    rows.forEach((r, idx) => {
      const y = padT + stepY * (idx + 0.5);
      const xLo = xOf(r.lo);
      const xHi = xOf(r.hi);
      const xMid = xOf(r.delta);
      rowsSvg += `
        <text x="${padL - 12}" y="${y + 4}" text-anchor="end" font-size="12.5" font-weight="600" fill="#11243B" font-family="Inter, sans-serif">${r.algo}</text>
        <line x1="${xOf(0)}" y1="${y}" x2="${xLo}" y2="${y}" stroke="#DCE7F3" stroke-width="2" />
        <line x1="${xLo}" y1="${y}" x2="${xHi}" y2="${y}" stroke="#085FC9" stroke-width="3" stroke-linecap="round" />
        <line x1="${xLo}" y1="${y - 5}" x2="${xLo}" y2="${y + 5}" stroke="#085FC9" stroke-width="2" />
        <line x1="${xHi}" y1="${y - 5}" x2="${xHi}" y2="${y + 5}" stroke="#085FC9" stroke-width="2" />
        <circle cx="${xMid}" cy="${y}" r="5.5" fill="#085FC9" stroke="#FFFFFF" stroke-width="1.8" />
        <text x="${W - 6}" y="${y + 4}" text-anchor="end" font-size="12" font-weight="700" fill="#085FC9" font-family="JetBrains Mono, monospace">+${r.delta.toFixed(1)}</text>
      `;
    });

    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="All-capture rate gain from action scoring for ${settingKey}">${gridSvg}${rowsSvg}</svg>`;
  }

  function renderPermAudit() {
    const el = document.getElementById("perm-list");
    if (!el) return;
    el.innerHTML = PERM_AUDIT.map((r) => `
      <div class="perm-row">
        <div class="perm-name">${r.algo}</div>
        <div class="perm-track" title="Fixed-vocabulary greedy flip rate: ${r.flip}%${r.note ? " (" + r.note + ")" : ""}">
          <div class="perm-bar-fixed" style="width:${(r.flip / 30) * 100}%"></div>
        </div>
        <div class="perm-val tabular">${r.flip.toFixed(1)}%</div>
      </div>
    `).join("");
  }

  // --------------------------------------------------------------------------
  // Interactive Benchmark Tables
  // --------------------------------------------------------------------------
  function renderCapCell(cell, isBest) {
    const [cap, std] = cell;
    const stdHtml = std === null ? "" : `<span class="cell-std">±${std.toFixed(1)}</span>`;
    return `
      <td>
        <span class="mini-bar-wrap tabular">
          <span class="mini-bar" aria-hidden="true"><span style="width:${Math.max(1, Math.min(100, cap))}%"></span></span>
          <span class="${isBest ? "cell-best" : ""}">${cap.toFixed(1)}${stdHtml}</span>
        </span>
      </td>
    `;
  }

  function renderMetricCell(cell, metric) {
    const [cap, std, frac, len] = cell;
    if (metric === "cap") {
      const stdHtml = std === null ? "" : `<span class="cell-std">±${std.toFixed(1)}</span>`;
      return `<td><span class="mini-bar-wrap tabular"><span class="mini-bar" aria-hidden="true"><span style="width:${Math.max(1, Math.min(100, cap))}%"></span></span><span>${cap.toFixed(1)}${stdHtml}</span></span></td>`;
    }
    if (metric === "frac") {
      return `<td class="tabular">${frac.toFixed(1)}%</td>`;
    }
    return `<td class="tabular">${len.toLocaleString()}</td>`;
  }

  function renderTableIV(metric) {
    const tbody = document.getElementById("tbody-table4");
    if (!tbody) return;
    let html = "";
    for (const grp of TABLE_IV_GROUPS) {
      html += `<tr class="row-group"><td colspan="5">${grp.label}</td></tr>`;
      for (const row of grp.rows) {
        const [name, hl, c1, c2, c3, c4] = row;
        html += `<tr class="${hl ? "row-highlight" : ""}">
          <td>${name}</td>
          ${renderMetricCell(c1, metric)}
          ${renderMetricCell(c2, metric)}
          ${renderMetricCell(c3, metric)}
          ${renderMetricCell(c4, metric)}
        </tr>`;
      }
    }
    tbody.innerHTML = html;
  }

  function renderTableVI(metric) {
    const tbody = document.getElementById("tbody-table6");
    if (!tbody) return;
    let html = "";
    for (const grp of TABLE_VI_GROUPS) {
      html += `<tr class="row-group"><td colspan="4">${grp.label}</td></tr>`;
      for (const row of grp.rows) {
        const [name, hl, c1, c2, c3] = row;
        html += `<tr class="${hl ? "row-highlight" : ""}">
          <td>${name}</td>
          ${renderMetricCell(c1, metric)}
          ${renderMetricCell(c2, metric)}
          ${renderMetricCell(c3, metric)}
        </tr>`;
      }
    }
    tbody.innerHTML = html;
  }

  // --------------------------------------------------------------------------
  // Tabs, Copy Buttons & Lightbox
  // --------------------------------------------------------------------------
  function bindTabGroup(stripId, panePrefix) {
    const strip = document.getElementById(stripId);
    if (!strip) return;
    for (const btn of strip.querySelectorAll("[data-tab]")) {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        for (const b of strip.querySelectorAll("[data-tab]")) {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", String(b === btn));
        }
        for (const pane of document.querySelectorAll(`[id^="${panePrefix}"]`)) {
          pane.classList.toggle("active", pane.id === `${panePrefix}${target}`);
        }
      });
    }
  }

  function bindCopyButtons() {
    for (const btn of document.querySelectorAll(".copy-btn[data-copy-target]")) {
      btn.addEventListener("click", async () => {
        const target = document.getElementById(btn.dataset.copyTarget);
        if (!target) return;
        const text = target.textContent.trim();
        try {
          await navigator.clipboard.writeText(text);
        } catch (_) {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        }
        const orig = btn.textContent;
        btn.textContent = "Copied";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = orig;
          btn.classList.remove("copied");
        }, 1600);
      });
    }
  }

  function bindLightbox() {
    const modal = document.getElementById("lightbox");
    const imgEl = document.getElementById("lightbox-img");
    const capEl = document.getElementById("lightbox-caption");
    const closeBtn = document.getElementById("lightbox-close");
    if (!modal || !imgEl) return;

    function open(src, caption) {
      imgEl.src = src;
      imgEl.alt = caption || "";
      capEl.textContent = caption || "";
      modal.classList.add("open");
    }
    function close() {
      modal.classList.remove("open");
    }

    document.addEventListener("click", (e) => {
      const img = e.target.closest("img[data-zoomable]");
      if (!img) return;
      open(img.currentSrc || img.src, img.dataset.caption || img.alt);
    });
    modal.addEventListener("click", (e) => {
      if (e.target === modal) close();
    });
    closeBtn.addEventListener("click", close);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modal.classList.contains("open")) close();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    renderGainChart("Medium Vor.");
    renderPermAudit();
    renderTableIV("cap");
    renderTableVI("cap");

    const gainBar = document.getElementById("gain-pills");
    if (gainBar) {
      for (const pill of gainBar.querySelectorAll(".filter-pill")) {
        pill.addEventListener("click", () => {
          for (const p of gainBar.querySelectorAll(".filter-pill")) {
            p.classList.toggle("active", p === pill);
          }
          renderGainChart(pill.dataset.setting);
        });
      }
    }

    const metricBar4 = document.getElementById("metric-pills-4");
    if (metricBar4) {
      for (const pill of metricBar4.querySelectorAll(".filter-pill")) {
        pill.addEventListener("click", () => {
          for (const p of metricBar4.querySelectorAll(".filter-pill")) {
            p.classList.toggle("active", p === pill);
          }
          renderTableIV(pill.dataset.metric);
        });
      }
    }

    const metricBar6 = document.getElementById("metric-pills-6");
    if (metricBar6) {
      for (const pill of metricBar6.querySelectorAll(".filter-pill")) {
        pill.addEventListener("click", () => {
          for (const p of metricBar6.querySelectorAll(".filter-pill")) {
            p.classList.toggle("active", p === pill);
          }
          renderTableVI(pill.dataset.metric);
        });
      }
    }

    bindTabGroup("bench-tabs", "bench-pane-");
    bindTabGroup("gallery-tabs", "gallery-pane-");
    bindCopyButtons();
    bindLightbox();
  });
})();
