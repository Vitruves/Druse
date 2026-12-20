/* Druse 1.0.0 — Interactive Benchmarks, Drusina Physics Explorer & Live Metal GPU Simulator */
(() => {
  "use strict";

  // ---------------------------------------------------------------------------
  // 1. Ambient Hero Molecular Lattice Canvas
  // ---------------------------------------------------------------------------
  const heroCanvas = document.getElementById("hero-canvas");
  if (heroCanvas) {
    const ctx = heroCanvas.getContext("2d");
    let w = 0, h = 0;
    const mouse = { x: -999, y: -999 };
    const nodes = Array.from({ length: 48 }, (_, i) => ({
      x: Math.random(),
      y: Math.random(),
      vx: (Math.random() - 0.5) * 0.00038,
      vy: (Math.random() - 0.5) * 0.00038,
      r: 2.2 + (i % 4) * 1.1,
      col: ["#6366f1", "#38bdf8", "#10b981", "#f59e0b", "#a78bfa"][i % 5],
    }));

    function resizeHero() {
      const rect = heroCanvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = rect.width;
      h = rect.height;
      heroCanvas.width = w * dpr;
      heroCanvas.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resizeHero();
    window.addEventListener("resize", resizeHero);
    window.addEventListener("mousemove", (e) => {
      const r = heroCanvas.getBoundingClientRect();
      mouse.x = e.clientX - r.left;
      mouse.y = e.clientY - r.top;
    });

    function tickHero() {
      ctx.clearRect(0, 0, w, h);
      for (const n of nodes) {
        n.x += n.vx;
        n.y += n.vy;
        if (n.x < 0 || n.x > 1) n.vx *= -1;
        if (n.y < 0 || n.y > 1) n.vy *= -1;
      }
      for (let i = 0; i < nodes.length; i++) {
        const a = nodes[i], ax = a.x * w, ay = a.y * h;
        for (let j = i + 1; j < nodes.length; j++) {
          const b = nodes[j], bx = b.x * w, by = b.y * h;
          const dist = Math.hypot(ax - bx, ay - by);
          if (dist < 145) {
            ctx.strokeStyle = `rgba(99, 102, 241, ${(1 - dist / 145) * 0.24})`;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(ax, ay);
            ctx.lineTo(bx, by);
            ctx.stroke();
          }
        }
        const md = Math.hypot(ax - mouse.x, ay - mouse.y);
        if (md < 180) {
          ctx.strokeStyle = `rgba(56, 189, 248, ${(1 - md / 180) * 0.42})`;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(mouse.x, mouse.y);
          ctx.stroke();
        }
        ctx.fillStyle = a.col;
        ctx.globalAlpha = 0.72;
        ctx.beginPath();
        ctx.arc(ax, ay, a.r, 0, Math.PI * 2);
        ctx.fill();
        ctx.globalAlpha = 1;
      }
      requestAnimationFrame(tickHero);
    }
    requestAnimationFrame(tickHero);
  }

  // ---------------------------------------------------------------------------
  // 2. Copy Helpers & Lightbox
  // ---------------------------------------------------------------------------
  document.querySelectorAll("[data-copy]").forEach((btn) => {
    btn.addEventListener("click", () => {
      navigator.clipboard?.writeText(btn.dataset.copy || "");
      const old = btn.textContent;
      btn.textContent = "Copied ✓";
      setTimeout(() => (btn.textContent = old), 1500);
    });
  });

  window.openLightbox = (src) => {
    const lb = document.getElementById("lightbox");
    const img = document.getElementById("lightbox-img");
    if (!lb || !img) return;
    img.src = src;
    lb.classList.add("open");
  };
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") document.getElementById("lightbox")?.classList.remove("open");
  });

  // ---------------------------------------------------------------------------
  // 3. Interactive Benchmarks (Accuracy & Absolute Speed Histograms)
  // ---------------------------------------------------------------------------
  const PDBBIND = [
    { name: "Drusina", sub: "REMC + explicit rerank", lt1: 48.3, lt2: 76.7, lt5: 88.3, med: "1.10 Å", total: 81.1, color: "#6366f1", hi: true },
    { name: "Full Prep + Drusina", sub: "Loops, FASPR, pH 7.4", lt1: 51.7, lt2: 75.0, lt5: 88.3, med: "0.93 Å", total: 93.3, color: "#10b981", hi: true },
    { name: "DrusML1", sub: "Bespoke Metal ML", lt1: 43.3, lt2: 75.0, lt5: 91.7, med: "1.07 Å", total: 67.1, color: "#14b8a6" },
    { name: "Druse Vina + PIGNet2*", sub: "Neural graph rescore", lt1: 35.0, lt2: 66.7, lt5: 86.7, med: "1.59 Å", total: 71.3, color: "#a78bfa" },
    { name: "Druse Vina", sub: "+ Analytical site rank", lt1: 38.3, lt2: 65.0, lt5: 83.3, med: "1.41 Å", total: 65.6, color: "#38bdf8" },
    { name: "Druse Vina", sub: "Raw energy (no rescore)", lt1: 25.0, lt2: 60.0, lt5: 65.0, med: "1.64 Å", total: 65.7, color: "#0ea5e9" },
    { name: "AutoDock Vina 1.2.7", sub: "8 CPU threads · exh. 8", lt1: 25.0, lt2: 51.7, lt5: 68.3, med: "1.82 Å", total: 414.7, color: "#f43f5e" },
  ];

  const PIPELINE_ROWS = [
    { name: "Full Prep + 24 Å Box", sub: "Prep + Drusina REMC", lt1: 51.7, lt2: 75.0, lt5: 88.3, med: "0.93 Å", total: 93.3, hi: true },
    { name: "Compact 20 Å Grid", sub: "Full Prep + Drusina", lt1: 48.3, lt2: 71.7, lt5: 85.0, med: "1.02 Å", total: 92.9 },
    { name: "GA/ILS Default", sub: "300×300×3 Hybrid", lt1: 36.7, lt2: 63.3, lt5: 75.0, med: "1.47 Å", total: 90.0 },
    { name: "Fitted Pocket Grid", sub: "Residue box + Prep", lt1: 41.7, lt2: 60.0, lt5: 81.7, med: "1.69 Å", total: 93.2 },
    { name: "GA/ILS Fast + Hybrid", sub: "7.9× faster than Vina", lt1: 33.3, lt2: 51.7, lt5: 71.7, med: "1.61 Å", total: 52.8 },
    { name: "AutoDock Vina 1.2.7", sub: "8 CPU · known 24 Å", lt1: 25.0, lt2: 51.7, lt5: 68.3, med: "1.82 Å", total: 414.7 },
  ];

  const SPEED_ROWS = [
    { name: "GA/ILS Fast (Drusina)", sub: "Hybrid placement", total: 52.8, color: "#14b8a6", hi: true },
    { name: "Druse Vina", sub: "+ Site ranking", total: 65.6, color: "#38bdf8" },
    { name: "DrusML1", sub: "Bespoke Metal ML", total: 67.1, color: "#10b981", hi: true },
    { name: "Druse Vina + PIGNet2", sub: "Graph neural rescore", total: 71.3, color: "#a78bfa" },
    { name: "Drusina", sub: "Grid only (no rerank)", total: 76.2, color: "#818cf8" },
    { name: "Drusina", sub: "Explicit rerank + Relax", total: 81.1, color: "#6366f1", hi: true },
    { name: "Full Prep + Drusina", sub: "Loops, FASPR, pH 7.4", total: 93.3, color: "#6366f1" },
    { name: "AutoDock Vina 1.2.7", sub: "8 CPU · baseline", total: 414.7, color: "#f43f5e" },
  ];

  const CASF = [
    { name: "Drusina (Druse 1.0.0)", sub: "Pure analytical physics", inc: 94.0, dec: 89.8, hi: true },
    { name: "GOLD (ChemPLP)", sub: "Su et al., JCIM 2019", inc: 91.6, dec: 86.0 },
    { name: "AutoDock Vina", sub: "Su et al., JCIM 2019", inc: 90.9, dec: 85.6 },
  ];

  function renderAccuracy(mode) {
    const chart = document.getElementById("acc-chart");
    const legend = document.getElementById("acc-legend");
    const title = document.getElementById("acc-title");
    const sub = document.getElementById("acc-sub");
    if (!chart) return;

    if (mode === "casf") {
      title.textContent = "CASF-2016 Docking Power (Top-1 < 2 Å)";
      sub.textContent = "285 benchmark complexes · vs published GOLD (ChemPLP) & AutoDock Vina";
      chart.innerHTML = CASF.map((r) => `
        <div class="bar-row ${r.hi ? "highlight" : ""}">
          <div class="bar-label">${r.name}<small>${r.sub}</small></div>
          <div class="bar-tracks">
            <div class="bar-track"><div class="bar-fill" data-w="${r.inc}%" style="background:var(--indigo)"></div></div>
            <div class="bar-track"><div class="bar-fill" data-w="${r.dec}%" style="background:var(--amber)"></div></div>
          </div>
          <div class="bar-val">${r.inc.toFixed(1)}%<small style="color:var(--amber)">${r.dec.toFixed(1)}% decoys</small></div>
        </div>
      `).join("");
      legend.innerHTML = `
        <span><span class="legend-dot" style="background:var(--indigo)"></span>Including native pose</span>
        <span><span class="legend-dot" style="background:var(--amber)"></span>Decoys only (strict)</span>
      `;
    } else if (mode === "pipeline") {
      title.textContent = "Preparation, Grid Selection & Search Algorithm Ablation";
      sub.textContent = "30 PDBbind complexes × 2 seeds = 60 trials · Full Prep pushes < 1 Å to 51.7% (0.93 Å median)";
      chart.innerHTML = PIPELINE_ROWS.map((r) => `
        <div class="bar-row ${r.hi ? "highlight" : ""}">
          <div class="bar-label">${r.name}<small>${r.sub}</small></div>
          <div class="bar-tracks">
            <div class="bar-track"><div class="bar-fill" data-w="${r.lt1}%" style="background:var(--sky)"></div></div>
            <div class="bar-track"><div class="bar-fill" data-w="${r.lt2}%" style="background:var(--indigo)"></div></div>
            <div class="bar-track"><div class="bar-fill" data-w="${r.lt5}%" style="background:var(--emerald)"></div></div>
          </div>
          <div class="bar-val">${r.lt2.toFixed(1)}% &lt;2Å<small>med ${r.med}</small></div>
        </div>
      `).join("");
      legend.innerHTML = `
        <span><span class="legend-dot" style="background:var(--sky)"></span>&lt; 1 Å (sub-Ångström)</span>
        <span><span class="legend-dot" style="background:var(--indigo)"></span>&lt; 2 Å (standard success)</span>
        <span><span class="legend-dot" style="background:var(--emerald)"></span>&lt; 5 Å (pocket placement)</span>
      `;
    } else if (mode === "all") {
      title.textContent = "Redocking Accuracy Across < 1 Å, < 2 Å & < 5 Å";
      sub.textContent = "Curated PDBbind refined panel · 30 complexes × 2 seeds = 60 trials";
      chart.innerHTML = PDBBIND.map((r) => `
        <div class="bar-row ${r.hi ? "highlight" : ""}">
          <div class="bar-label">${r.name}<small>${r.sub}</small></div>
          <div class="bar-tracks">
            <div class="bar-track"><div class="bar-fill" data-w="${r.lt1}%" style="background:var(--sky)"></div></div>
            <div class="bar-track"><div class="bar-fill" data-w="${r.lt2}%" style="background:var(--indigo)"></div></div>
            <div class="bar-track"><div class="bar-fill" data-w="${r.lt5}%" style="background:var(--emerald)"></div></div>
          </div>
          <div class="bar-val">${r.lt2.toFixed(1)}% &lt;2Å<small>${r.lt1.toFixed(1)}% / ${r.lt5.toFixed(1)}%</small></div>
        </div>
      `).join("");
      legend.innerHTML = `
        <span><span class="legend-dot" style="background:var(--sky)"></span>&lt; 1 Å (sub-Ångström)</span>
        <span><span class="legend-dot" style="background:var(--indigo)"></span>&lt; 2 Å (standard success)</span>
        <span><span class="legend-dot" style="background:var(--emerald)"></span>&lt; 5 Å (pocket placement)</span>
      `;
    } else {
      const cfg = {
        lt1: { k: "lt1", label: "< 1 Å (Sub-Ångström Precision)", col: "var(--sky)" },
        lt2: { k: "lt2", label: "< 2 Å (Standard Docking Success)", col: "var(--indigo)" },
        lt5: { k: "lt5", label: "< 5 Å (Binding Pocket Placement)", col: "var(--emerald)" },
      }[mode];
      title.textContent = `Top-1 Success Rate — ${cfg.label}`;
      sub.textContent = "Curated PDBbind refined panel · 60 trials · Apple M3";
      chart.innerHTML = PDBBIND.map((r) => `
        <div class="bar-row ${r.hi ? "highlight" : ""}">
          <div class="bar-label">${r.name}<small>${r.sub}</small></div>
          <div class="bar-tracks">
            <div class="bar-track single"><div class="bar-fill" data-w="${r[cfg.k]}%" style="background:${cfg.col}"></div></div>
          </div>
          <div class="bar-val">${r[cfg.k].toFixed(1)}%<small>med ${r.med}</small></div>
        </div>
      `).join("");
      legend.innerHTML = `<span><span class="legend-dot" style="background:${cfg.col}"></span>${cfg.label}</span>`;
    }

    requestAnimationFrame(() => {
      chart.querySelectorAll(".bar-fill").forEach((el) => (el.style.width = el.dataset.w));
    });
  }

  function renderSpeed() {
    const chart = document.getElementById("speed-chart");
    if (!chart) return;
    const maxT = 414.7;
    chart.innerHTML = SPEED_ROWS.map((r) => {
      const pct = (r.total / maxT) * 100;
      const ratio = (maxT / r.total).toFixed(1);
      const isBase = r.total >= maxT;
      return `
        <div class="bar-row ${r.hi ? "highlight" : ""}">
          <div class="bar-label">${r.name}<small>${r.sub}</small></div>
          <div class="bar-tracks">
            <div class="bar-track single"><div class="bar-fill" data-w="${pct.toFixed(1)}%" style="background:${r.color}"></div></div>
          </div>
          <div class="bar-val">${r.total.toFixed(1)} s<small style="color:${isBase ? "#fda4af" : "var(--emerald)"}">${isBase ? "1.0× base" : ratio + "× faster"}</small></div>
        </div>
      `;
    }).join("");
    requestAnimationFrame(() => {
      chart.querySelectorAll(".bar-fill").forEach((el) => (el.style.width = el.dataset.w));
    });
  }

  document.getElementById("bench-mode-tabs")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-bench]");
    if (!btn) return;
    document.querySelectorAll("#bench-mode-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    renderAccuracy(btn.dataset.bench);
  });

  renderAccuracy("all");
  renderSpeed();

  // Interactive QSAR Parity (Predicted vs Measured logS) & 5-NN Applicability Domain Plot
  const QSAR_MODELS = {
    xgb:   { label: "XGBoost (Metal GPU · 3× Ensemble)", r2: 0.934, q2: 0.924, rho: 0.971, rmse: 0.528, time: "4.1 s", desc: "280 / 1,630", spread: 0.42 },
    gbdt:  { label: "GBDT (L2 Boosted Trees)", r2: 0.893, q2: 0.862, rho: 0.939, rmse: 0.718, time: "5.5 s", desc: "300 / 1,630", spread: 0.56 },
    rf:    { label: "Random Forest (TBB)",     r2: 0.875, q2: 0.854, rho: 0.929, rmse: 0.774, time: "3.2 s", desc: "300 / 1,630", spread: 0.64 },
    ridge: { label: "Ridge Regression (L2)",   r2: 0.861, q2: 0.826, rho: 0.929, rmse: 0.816, time: "1.2 s", desc: "1,043 / 1,630", spread: 0.72 },
    enet:  { label: "ElasticNet (L1 + L2)",    r2: 0.840, q2: 0.857, rho: 0.907, rmse: 0.875, time: "0.4 s", desc: "400 / 1,630", spread: 0.79 },
    pls:   { label: "PLS (NIPALS + VIP)",      r2: 0.838, q2: 0.852, rho: 0.910, rmse: 0.881, time: "1.1 s", desc: "1,043 / 1,630", spread: 0.81 },
  };

  // Deterministic representative held-out test set points (n=110) with realistic ESOL distribution & 5-NN AD status
  function mulberry32(seed) {
    return () => {
      seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const qrng = mulberry32(2026);
  const QSAR_POINTS = Array.from({ length: 112 }, (_, i) => {
    const u1 = Math.max(1e-4, qrng()), u2 = qrng();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    const meas = -8.2 + qrng() * 9.0; // -8.2 to +0.8 log mol/L
    const adRoll = qrng();
    const ad = adRoll < 0.80 ? "in" : (adRoll < 0.93 ? "mid" : "out");
    const adMult = ad === "in" ? 0.72 : (ad === "mid" ? 1.25 : 1.95);
    return { meas, errBase: z * adMult, ad };
  });
  const QSAR_CALLOUTS = [
    { name: "Caffeine",    meas: -0.96, errBase: -0.22, ad: "in" },
    { name: "Aspirin",     meas: -1.60, errBase: -0.32, ad: "in" },
    { name: "Ibuprofen",   meas: -3.99, errBase:  0.28, ad: "in" },
    { name: "Doxepin",     meas: -4.85, errBase: -0.30, ad: "in" },
  ];

  function renderQsarScatter(modelKey) {
    const svg = document.getElementById("qsar-scatter-svg");
    const strip = document.getElementById("qsar-metrics-strip");
    if (!svg || !strip) return;
    const m = QSAR_MODELS[modelKey] || QSAR_MODELS.xgb;

    const padL = 52, padR = 18, padT = 18, padB = 40;
    const W = 540, H = 310;
    const pw = W - padL - padR, ph = H - padT - padB;
    const vmin = -9.0, vmax = 1.5;
    const sx = (v) => padL + ((v - vmin) / (vmax - vmin)) * pw;
    const sy = (v) => padT + (1 - (v - vmin) / (vmax - vmin)) * ph;

    let out = `<defs><clipPath id="qclip"><rect x="${padL}" y="${padT}" width="${pw}" height="${ph}"/></clipPath></defs>`;

    // Grid lines & ticks
    for (let t = -8; t <= 0; t += 2) {
      const gx = sx(t), gy = sy(t);
      out += `<line x1="${gx}" y1="${padT}" x2="${gx}" y2="${padT + ph}" stroke="#1e293b" stroke-width="1"/>`;
      out += `<line x1="${padL}" y1="${gy}" x2="${padL + pw}" y2="${gy}" stroke="#1e293b" stroke-width="1"/>`;
      out += `<text x="${gx}" y="${padT + ph + 16}" text-anchor="middle" fill="#64748b" font-size="10" font-family="SF Mono, monospace">${t}</text>`;
      out += `<text x="${padL - 8}" y="${gy + 3.5}" text-anchor="end" fill="#64748b" font-size="10" font-family="SF Mono, monospace">${t}</text>`;
    }

    // ±1.0 logS confidence ribbon + y = x identity line
    const bandPts = [
      `${sx(vmin)},${sy(vmin + 1)}`, `${sx(vmax)},${sy(vmax + 1)}`,
      `${sx(vmax)},${sy(vmax - 1)}`, `${sx(vmin)},${sy(vmin - 1)}`,
    ].join(" ");
    out += `<g clip-path="url(#qclip)">`;
    out += `<polygon points="${bandPts}" fill="rgba(99, 102, 241, 0.14)"/>`;
    out += `<line x1="${sx(vmin)}" y1="${sy(vmin)}" x2="${sx(vmax)}" y2="${sy(vmax)}" stroke="#818cf8" stroke-width="1.5" stroke-dasharray="5 4"/>`;

    // Scatter points colored by 5-NN Applicability Domain
    const adCols = { in: "#10b981", mid: "#f59e0b", out: "#f43f5e" };
    for (const p of QSAR_POINTS) {
      const pred = Math.max(vmin + 0.1, Math.min(vmax - 0.1, p.meas + p.errBase * m.spread));
      out += `<circle cx="${sx(p.meas).toFixed(1)}" cy="${sy(pred).toFixed(1)}" r="${p.ad === "out" ? 3.8 : 3.2}" fill="${adCols[p.ad]}" fill-opacity="${p.ad === "in" ? 0.78 : 0.92}"/>`;
    }

    // Highlighted reference drug callouts
    for (const c of QSAR_CALLOUTS) {
      const pred = c.meas + c.errBase * m.spread;
      const cx = sx(c.meas), cy = sy(pred);
      out += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.2" fill="#38bdf8" stroke="#ffffff" stroke-width="1.5"/>`;
      out += `<text x="${(cx + 8).toFixed(1)}" y="${(cy + 3.5).toFixed(1)}" fill="#e2e8f0" font-size="9.5" font-weight="600">${c.name}</text>`;
    }
    out += `</g>`;

    // Axes frame & labels
    out += `<rect x="${padL}" y="${padT}" width="${pw}" height="${ph}" fill="none" stroke="#334155" stroke-width="1"/>`;
    out += `<text x="${padL + pw / 2}" y="${H - 6}" text-anchor="middle" fill="#94a3b8" font-size="10.5" font-weight="600">Measured Aqueous Solubility (logS, mol/L)</text>`;
    out += `<text x="14" y="${padT + ph / 2}" text-anchor="middle" fill="#94a3b8" font-size="10.5" font-weight="600" transform="rotate(-90 14 ${padT + ph / 2})">Predicted logS (${modelKey.toUpperCase()})</text>`;
    // Top-left model badge inside plot
    out += `<rect x="${padL + 10}" y="${padT + 10}" width="176" height="24" rx="6" fill="rgba(15,23,42,0.88)" stroke="rgba(99,102,241,0.45)"/>`;
    out += `<text x="${padL + 18}" y="${padT + 25.5}" fill="#e0e7ff" font-size="10" font-weight="700" font-family="SF Mono, monospace">R²=${m.r2.toFixed(3)} · Q²=${m.q2.toFixed(3)}</text>`;

    svg.innerHTML = out;

    const kpis = [
      ["Test R²", m.r2.toFixed(3), "#818cf8"],
      ["5-Fold Q²", m.q2.toFixed(3), "#34d399"],
      ["Spearman ρ", m.rho.toFixed(3), "#38bdf8"],
      ["Test RMSE", m.rmse.toFixed(3), "#f59e0b"],
      ["Train Time", m.time, "#e2e8f0"],
    ];
    strip.innerHTML = kpis.map(([lbl, val, col]) => `
      <div style="padding:0.5rem 0.55rem; border-radius:9px; background:rgba(15,23,42,0.85); border:1px solid var(--border); text-align:center;">
        <div style="font-size:0.68rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em;">${lbl}</div>
        <div style="font-family:var(--mono); font-size:0.95rem; font-weight:700; color:${col}; margin-top:0.1rem;">${val}</div>
      </div>
    `).join("");
  }

  document.getElementById("qsar-model-tabs")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-qmodel]");
    if (!btn) return;
    document.querySelectorAll("#qsar-model-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    renderQsarScatter(btn.dataset.qmodel);
  });
  renderQsarScatter("xgb");

  // Descriptor Engine Speed Comparison: cchem (Druse) vs RDKit, Mordred & PaDEL-Descriptor (Java/CDK)
  const DESC_SPEED = [
    { name: "cchem (Druse C11)", sub: "1,630 desc · 0.17 s / 5k mol", rate: 29082, badge: "1× (fastest)", col: "var(--emerald)", hi: true },
    { name: "RDKit (C++ / Python)", sub: "132 desc · 11.4 s / 5k mol", rate: 438, badge: "66× slower", col: "var(--sky)" },
    { name: "Mordred (Python)", sub: "1,613 desc · 174.9 s / 5k mol", rate: 28.6, badge: "1,017× slower", col: "var(--amber)" },
    { name: "PaDEL-Descriptor (Java/CDK)", sub: "1,444 desc · ~350 s* / 5k mol", rate: 14.3, badge: "~2,000× slower", col: "var(--coral)" },
  ];
  const descChart = document.getElementById("desc-speed-chart");
  if (descChart) {
    const maxLog = Math.log10(35000);
    descChart.innerHTML = DESC_SPEED.map((r) => {
      const pct = Math.max(8, (Math.log10(r.rate) / maxLog) * 100);
      return `
        <div class="bar-row ${r.hi ? "highlight" : ""}" style="grid-template-columns:168px 1fr 106px;">
          <div class="bar-label">${r.name}<small>${r.sub}</small></div>
          <div class="bar-tracks">
            <div class="bar-track single"><div class="bar-fill" data-w="${pct.toFixed(1)}%" style="background:${r.col}"></div></div>
          </div>
          <div class="bar-val">${r.rate >= 100 ? Math.round(r.rate).toLocaleString("en-US") : r.rate.toFixed(1)} mol/s<small style="color:${r.hi ? "var(--emerald)" : "#fda4af"}">${r.badge}</small></div>
        </div>
      `;
    }).join("");
    requestAnimationFrame(() => {
      descChart.querySelectorAll(".bar-fill").forEach((el) => (el.style.width = el.dataset.w));
    });
  }

  // ---------------------------------------------------------------------------
  // 4. Interactive Drusina vs Vina Physics Explorer
  // ---------------------------------------------------------------------------
  const TERMS = [
    {
      id: "hbond",
      title: "Directional Buried H-Bonds",
      short: "cos²θ + 3D burial 0.5–1.95×",
      badge: "Drusina Calibrated",
      color: "#38bdf8",
      inVina: true,
      desc: "Unlike Vina's isotropic distance-only H-bond ramp, Drusina scores exact D–H···A linearity and scales every hydrogen bond by 3D concave pocket enclosure (0.50× solvent-exposed up to 1.95× deeply buried).",
      formula: "E_HB = w_HB · f(r_DA) · cos²(θ_DHA) · (0.50 + 1.45 · burial_3D)",
    },
    {
      id: "salt",
      title: "Salt Bridges & Ion Repulsion",
      short: "Donald COO⁻···⁺NH₃ + wall",
      badge: "Drusina Exclusive",
      color: "#f59e0b",
      inVina: false,
      desc: "Explicitly recognizes opposite-charge salt bridges (such as Doxepin's tertiary amine with ASP107 in H1R) using Donald geometric envelopes while penalizing like-charge electrostatic clashes inside L-BFGS.",
      formula: "E_salt = w_salt · g_Donald(r, θ) + w_rep · max(0, q_i q_j / r)",
    },
    {
      id: "metal",
      title: "Metal Coordination",
      short: "Zn²⁺/Fe/Mg²⁺ + HIS mask",
      badge: "Drusina Exclusive",
      color: "#a78bfa",
      inVina: false,
      desc: "AutoDock4Zn-calibrated monodentate coordination for Zn²⁺, Mg²⁺, Fe, Mn and Ca²⁺, automatic lone-pair masking on metal-bound HIS ND1/NE2, and a short-range sulfonyl S=O steric wall — achieving 37/40 on CASF-2016 metalloproteins.",
      formula: "E_metal = w_Zn · f_mono(r_ML) + E_wall(S=O, r < 2.75 Å)",
    },
    {
      id: "pipi",
      title: "π–π & Amide–π Stacking",
      short: "Togo rings + Harder amide",
      badge: "Drusina Exclusive",
      color: "#c084fc",
      inVina: false,
      desc: "Captures parallel-displaced and T-shaped aromatic stacking (Togo et al.), peptide backbone amide–π interactions (Harder et al.), and π–cation contacts that anchor tricyclic and heterocyclic drugs.",
      formula: "E_π = E_parallel(d, α) + E_Tshaped(d, α) + E_amide-π + E_π-cat",
    },
    {
      id: "halogen",
      title: "Halogen & Chalcogen Bonds",
      short: "σ-hole Cl/Br/I···O · C–F · S–π",
      badge: "Drusina Exclusive",
      color: "#10b981",
      inVina: false,
      desc: "Models directional σ-hole halogen bonds (C–Cl/Br/I···O/N at 150–180°), orthogonal fluorophilic C–F···C=O interactions, and S–π chalcogen contacts calibrated from Bissantz et al.",
      formula: "E_X = w_X · f(r_XO) · cos²(θ_CXO − 180°) + E_CF + E_Sπ",
    },
    {
      id: "elec",
      title: "AMBER × MMFF94 Electrostatics",
      short: "Explicit-H + Desolvation",
      badge: "Drusina Exclusive",
      color: "#818cf8",
      inVina: false,
      desc: "Pairs AMBER ff14SB receptor charges with united-atom MMFF94 ligand charges under distance-dependent dielectric screening, analytical L-BFGS gradients, and an asymmetric burial desolvation penalty on unsatisfied buried polar atoms.",
      formula: "E_elec = 0.05 · 332.06 · q_AMBER q_MMFF / (ε(r)·r) + ΔG_burial",
    },
    {
      id: "torsion",
      title: "Torsion Strain & L-BFGS",
      short: "Blondel–Karplus + 1-4 clash",
      badge: "Drusina Exclusive",
      color: "#f43f5e",
      inVina: false,
      desc: "Evaluates analytical Blondel–Karplus rotatable-bond dihedrals and 1–4 steric clashes directly inside continuous explicit-atom L-BFGS on Metal (gradients verified to 3.4×10⁻¹⁰).",
      formula: "E_intra = Σ V_n(1 + cos(nφ − γ)) + E_1-4(r)   [analytic ∇E_φ]",
    },
    {
      id: "steric",
      title: "Vina / Vinardo Backbone",
      short: "70/30 steric & hydrophobic",
      badge: "Shared Baseline",
      color: "#94a3b8",
      inVina: true,
      desc: "Retains the proven steric complementarity and hydrophobic contact backbone (70% Vina + 30% Vinardo smoothed radii) so Druse preserves fast grid-map exploration before explicit-atom Drusina refinement.",
      formula: "E_base = 0.70 · E_Vina(steric, hyd) + 0.30 · E_Vinardo(steric, hyd)",
    },
  ];

  let activePhysicsMode = "drusina";
  let activeTermId = "hbond";

  function renderPhysicsUI() {
    const pillsWrap = document.getElementById("term-pills");
    const detail = document.getElementById("term-detail");
    const status = document.getElementById("pocket-status");
    if (!pillsWrap || !detail) return;

    pillsWrap.innerHTML = TERMS.map((t) => {
      const dim = activePhysicsMode === "vina" && !t.inVina;
      return `
        <button class="term-pill ${t.id === activeTermId ? "active" : ""} ${dim ? "vina-off" : ""}" data-term-id="${t.id}">
          <strong><span class="legend-dot" style="background:${t.color}"></span>${t.title}</strong>
          <span>${dim ? "Not modelled in Vina" : t.short}</span>
        </button>
      `;
    }).join("");

    document.querySelectorAll("#pocket-svg .drusina-only").forEach((g) => {
      g.classList.toggle("dimmed", activePhysicsMode === "vina");
    });

    const t = TERMS.find((x) => x.id === activeTermId) || TERMS[0];
    const vinaBlind = activePhysicsMode === "vina" && !t.inVina;
    detail.innerHTML = `
      <span class="term-badge" style="background:${vinaBlind ? "rgba(244,63,94,0.16)" : "rgba(99,102,241,0.2)"}; color:${vinaBlind ? "#fda4af" : t.color}; border:1px solid ${vinaBlind ? "rgba(244,63,94,0.4)" : t.color};">
        ${vinaBlind ? "Blind in AutoDock Vina" : t.badge}
      </span>
      <h3>${t.title}</h3>
      <p>${t.desc}</p>
      <div class="term-formula">${t.formula}</div>
    `;

    status.textContent = activePhysicsMode === "drusina"
      ? "Drusina active: all 8 calibrated physical modules running on Metal (click any node)"
      : "AutoDock Vina mode: 6 critical interaction layers are dimmed / unmodelled";
  }

  document.getElementById("physics-mode-tabs")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-pmode]");
    if (!btn) return;
    document.querySelectorAll("#physics-mode-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activePhysicsMode = btn.dataset.pmode;
    renderPhysicsUI();
  });

  document.getElementById("term-pills")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-term-id]");
    if (!btn) return;
    activeTermId = btn.dataset.termId;
    renderPhysicsUI();
  });

  document.querySelectorAll("#pocket-svg .int-node").forEach((node) => {
    node.addEventListener("click", () => {
      activeTermId = node.dataset.term;
      renderPhysicsUI();
    });
  });

  renderPhysicsUI();

  // ---------------------------------------------------------------------------
  // 5. Real-Time Metal 3 GPU vs 8-CPU Docking Race & Architecture Visualizer
  // ---------------------------------------------------------------------------
  const gpuCanvas = document.getElementById("gpu-canvas");
  if (gpuCanvas) {
    const ctx = gpuCanvas.getContext("2d");
    let simMode = "race"; // "race" | "metal" | "cpu"
    let playing = true;
    let simClock = 0; // virtual wall-clock seconds (0 -> 4.2s)
    let frameTick = 0;
    let metalWalkers = [];
    let cpuWalkers = [];
    let metalCurve = [];
    let cpuCurve = [];
    let metalShock = 0;
    let metalDoneAt = null;
    let cpuDoneAt = null;
    let heatmapCanvas = null;

    // Energy landscape wells (normalized [0..1] x [0..1])
    const NATIVE = { x: 0.68, y: 0.44 };
    const DECOY1 = { x: 0.27, y: 0.30 };
    const DECOY2 = { x: 0.34, y: 0.75 };

    function energyAt(x, y) {
      const d0 = Math.hypot(x - NATIVE.x, y - NATIVE.y);
      const d1 = Math.hypot(x - DECOY1.x, y - DECOY1.y);
      const d2 = Math.hypot(x - DECOY2.x, y - DECOY2.y);
      const ripple = 0.28 * Math.sin(x * 16) * Math.cos(y * 14);
      return -11.41 * Math.exp(-(d0 * d0) / 0.021)
             - 7.25 * Math.exp(-(d1 * d1) / 0.018)
             - 6.40 * Math.exp(-(d2 * d2) / 0.022)
             + ripple * Math.exp(-(d0 * d0) / 0.25);
    }

    function gradAt(x, y) {
      const eps = 0.002;
      return {
        gx: (energyAt(x + eps, y) - energyAt(x - eps, y)) / (2 * eps),
        gy: (energyAt(x, y + eps) - energyAt(x, y - eps)) / (2 * eps),
      };
    }

    // Pre-render high-resolution color-mapped energy topography + contour isolines once
    function buildHeatmap(pw, ph) {
      const c = document.createElement("canvas");
      c.width = pw;
      c.height = ph;
      const hctx = c.getContext("2d");
      const img = hctx.createImageData(pw, ph);
      const data = img.data;
      for (let py = 0; py < ph; py++) {
        const ny = py / ph;
        for (let px = 0; px < pw; px++) {
          const nx = px / pw;
          const e = energyAt(nx, ny); // roughly 0 to -11.4
          const t = Math.max(0, Math.min(1, -e / 11.4));
          // Deep obsidian -> indigo -> cyan -> emerald in native basin
          let r = 7 + t * 18 + Math.pow(t, 3) * 14;
          let g = 11 + t * 34 + Math.pow(t, 2.2) * 118;
          let b = 22 + t * 72 + Math.pow(t, 1.4) * 78;
          // Crisp topographic contour isolines every 1.25 kcal/mol
          const iso = Math.abs(((-e) % 1.25) - 0.625);
          if (e < -0.7 && iso > 0.575) {
            r += 24; g += 36; b += 52;
          }
          const idx = (py * pw + px) * 4;
          data[idx] = Math.min(255, r);
          data[idx + 1] = Math.min(255, g);
          data[idx + 2] = Math.min(255, b);
          data[idx + 3] = 255;
        }
      }
      hctx.putImageData(img, 0, 0);
      return c;
    }

    function makeWalkers(count, isMetal) {
      return Array.from({ length: count }, (_, i) => {
        const x = 0.08 + Math.random() * 0.84;
        const y = 0.12 + Math.random() * 0.76;
        return {
          x, y, vx: 0, vy: 0,
          angle: Math.random() * Math.PI * 2,
          restart: i % 3,
          trail: [[x, y]],
          bestE: energyAt(x, y),
        };
      });
    }

    function resetSim() {
      simClock = 0;
      frameTick = 0;
      metalShock = 0;
      metalDoneAt = null;
      cpuDoneAt = null;
      metalCurve = [];
      cpuCurve = [];
      metalWalkers = makeWalkers(210, true);
      cpuWalkers = makeWalkers(8, false);
    }

    function resizeGpuCanvas() {
      const rect = gpuCanvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = Math.max(320, Math.round(rect.width));
      const ch = Math.max(320, Math.round(rect.height));
      gpuCanvas.width = cw * dpr;
      gpuCanvas.height = ch * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      heatmapCanvas = buildHeatmap(240, 160);
    }
    resizeGpuCanvas();
    window.addEventListener("resize", resizeGpuCanvas);

    // Draw stylized golden drug ligand at (cx, cy) with orientation angle
    function drawMiniLigand(cx, cy, angle, scale, alpha) {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(angle);
      ctx.scale(scale, scale);
      ctx.globalAlpha = alpha;
      // Aromatic hexagon
      ctx.strokeStyle = "#facc15";
      ctx.fillStyle = "rgba(250, 204, 21, 0.22)";
      ctx.lineWidth = 1.9;
      ctx.beginPath();
      for (let i = 0; i < 6; i++) {
        const a = (i * Math.PI) / 3;
        const px = Math.cos(a) * 9, py = Math.sin(a) * 9;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      // Linker + cationic nitrogen tail
      ctx.beginPath();
      ctx.moveTo(9, 0); ctx.lineTo(17, -4); ctx.lineTo(23, 2);
      ctx.stroke();
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath(); ctx.arc(23, 2, 2.8, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#f43f5e";
      ctx.beginPath(); ctx.arc(-9, 0, 2.6, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }

    function updateStageBar(metalProg) {
      const stages = document.querySelectorAll("#sim-stages .sim-stage");
      const activeIdx = metalProg < 12 ? 0 : metalProg < 48 ? 1 : metalProg < 72 ? 2 : metalProg < 90 ? 3 : 4;
      stages.forEach((el, idx) => {
        el.classList.toggle("active", idx === activeIdx && metalProg < 100);
        el.classList.toggle("done", idx < activeIdx || metalProg >= 100);
      });
    }

    function advanceMetal(prog) {
      if (prog >= 100) {
        if (metalDoneAt === null) { metalDoneAt = 1.22; metalShock = 1; }
        return;
      }
      for (const wk of metalWalkers) {
        const g = gradAt(wk.x, wk.y);
        const explore = prog < 38;
        const temp = explore ? 0.012 : (prog < 72 ? 0.0028 : 0.0006);
        const step = explore ? 0.0016 : 0.0031;
        wk.vx = wk.vx * 0.62 - g.gx * step + (Math.random() - 0.5) * temp;
        wk.vy = wk.vy * 0.62 - g.gy * step + (Math.random() - 0.5) * temp;
        if (prog > 28 && Math.random() < (prog > 65 ? 0.085 : 0.042)) {
          wk.vx += (NATIVE.x - wk.x) * 0.075;
          wk.vy += (NATIVE.y - wk.y) * 0.075;
        }
        wk.x = Math.max(0.04, Math.min(0.96, wk.x + wk.vx));
        wk.y = Math.max(0.08, Math.min(0.92, wk.y + wk.vy));
        wk.angle += (0 - wk.angle) * (prog > 60 ? 0.08 : 0.02) + (Math.random() - 0.5) * 0.06;
        if (wk.trail.length > 9) wk.trail.shift();
        wk.trail.push([wk.x, wk.y]);
      }
    }

    function advanceCPU(prog) {
      if (prog >= 100) {
        if (cpuDoneAt === null) cpuDoneAt = 3.94;
        return;
      }
      for (const wk of cpuWalkers) {
        const g = gradAt(wk.x, wk.y);
        // Slower finite-difference BFGS steps; more easily trapped in decoys
        const temp = prog < 50 ? 0.0065 : 0.0022;
        wk.vx = wk.vx * 0.72 - g.gx * 0.00072 + (Math.random() - 0.5) * temp;
        wk.vy = wk.vy * 0.72 - g.gy * 0.00072 + (Math.random() - 0.5) * temp;
        wk.x = Math.max(0.05, Math.min(0.95, wk.x + wk.vx));
        wk.y = Math.max(0.08, Math.min(0.92, wk.y + wk.vy));
        wk.angle += (Math.random() - 0.5) * 0.09;
        if (wk.trail.length > 28) wk.trail.shift();
        wk.trail.push([wk.x, wk.y]);
      }
    }

    function drawViewport(ox, oy, vw, vh, isMetal, prog, walkers, showDeepDive) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, vw, vh);
      ctx.clip();

      // 1. Pre-rendered energy topography heatmap
      if (heatmapCanvas) {
        ctx.drawImage(heatmapCanvas, ox, oy, vw, vh);
      }

      // 2. Subtle 3D affinity grid overlay (pulses during Phase 1 Grid Maps on Metal)
      const gridAlpha = isMetal && prog < 18 ? 0.22 * (1 - prog / 18) + 0.06 : 0.055;
      ctx.strokeStyle = isMetal ? `rgba(56, 189, 248, ${gridAlpha})` : "rgba(148, 163, 184, 0.05)";
      ctx.lineWidth = 1;
      const gStep = 32;
      for (let gx = ox; gx < ox + vw; gx += gStep) {
        ctx.beginPath(); ctx.moveTo(gx, oy); ctx.lineTo(gx, oy + vh); ctx.stroke();
      }
      for (let gy = oy; gy < oy + vh; gy += gStep) {
        ctx.beginPath(); ctx.moveTo(ox, gy); ctx.lineTo(ox + vw, gy); ctx.stroke();
      }

      // Scanline sweep during Phase 1 Grid Map precomputation on Metal
      if (isMetal && prog < 16) {
        const sx = ox + (prog / 16) * vw;
        const grad = ctx.createLinearGradient(sx - 45, 0, sx + 12, 0);
        grad.addColorStop(0, "rgba(56, 189, 248, 0)");
        grad.addColorStop(0.85, "rgba(56, 189, 248, 0.35)");
        grad.addColorStop(1, "rgba(56, 189, 248, 0)");
        ctx.fillStyle = grad;
        ctx.fillRect(sx - 45, oy, 57, vh);
      }

      // 3. Basin annotations
      const nx = ox + NATIVE.x * vw, ny = oy + NATIVE.y * vh;
      const d1x = ox + DECOY1.x * vw, d1y = oy + DECOY1.y * vh;
      const d2x = ox + DECOY2.x * vw, d2y = oy + DECOY2.y * vh;

      ctx.font = "600 10.5px -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.fillStyle = "rgba(253, 164, 175, 0.78)";
      ctx.fillText("Decoy −7.2", d1x, d1y - 22);
      ctx.fillStyle = "rgba(253, 224, 71, 0.72)";
      ctx.fillText("Trap −6.4", d2x, d2y - 22);
      ctx.fillStyle = "#6ee7b7";
      ctx.fillText("Native Basin (−11.4 kcal/mol)", nx, ny - 30);

      // Native target ring + Metal lock shockwave
      ctx.strokeStyle = "rgba(52, 211, 153, 0.85)";
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.arc(nx, ny, 14, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(nx - 6, ny); ctx.lineTo(nx + 6, ny);
      ctx.moveTo(nx, ny - 6); ctx.lineTo(nx, ny + 6);
      ctx.stroke();

      if (isMetal && metalShock > 0 && metalShock < 60) {
        const sr = 14 + metalShock * 2.6;
        ctx.strokeStyle = `rgba(52, 211, 153, ${Math.max(0, 1 - metalShock / 60) * 0.8})`;
        ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.arc(nx, ny, sr, 0, Math.PI * 2); ctx.stroke();
      }

      // 4. Walkers, trails, gradient arrows (Metal) or ±ε finite-diff probes (CPU)
      const restartCols = ["#38bdf8", "#818cf8", "#34d399"];
      let bestWk = walkers[0];
      let bestE = 0;

      for (let i = 0; i < walkers.length; i++) {
        const wk = walkers[i];
        const e = energyAt(wk.x, wk.y);
        if (e < bestE) { bestE = e; bestWk = wk; }

        const wx = ox + wk.x * vw, wy = oy + wk.y * vh;
        if (wk.trail.length > 1) {
          ctx.strokeStyle = isMetal ? "rgba(129, 140, 248, 0.24)" : "rgba(251, 113, 133, 0.62)";
          ctx.lineWidth = isMetal ? 1.0 : 1.7;
          ctx.beginPath();
          for (let k = 0; k < wk.trail.length; k++) {
            const tx = ox + wk.trail[k][0] * vw;
            const ty = oy + wk.trail[k][1] * vh;
            if (k === 0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
          }
          ctx.stroke();
        }

        // Analytical gradient vectors on subset of Metal walkers during LS phase
        if (isMetal && prog > 42 && prog < 94 && i % 9 === 0) {
          const g = gradAt(wk.x, wk.y);
          const mag = Math.hypot(g.gx, g.gy);
          if (mag > 0.4) {
            const len = Math.min(16, mag * 0.42);
            const ux = (-g.gx / mag) * len, uy = (-g.gy / mag) * len;
            ctx.strokeStyle = "rgba(56, 189, 248, 0.65)";
            ctx.lineWidth = 1.1;
            ctx.beginPath(); ctx.moveTo(wx, wy); ctx.lineTo(wx + ux, wy + uy); ctx.stroke();
          }
        }

        // Finite-difference ±ε probe crosses around CPU walkers (illustrating 28× overhead)
        if (!isMetal && prog < 100 && (frameTick + i * 3) % 14 < 7) {
          ctx.strokeStyle = "rgba(253, 164, 175, 0.55)";
          ctx.lineWidth = 1;
          const r = 9;
          ctx.beginPath();
          ctx.moveTo(wx - r, wy); ctx.lineTo(wx + r, wy);
          ctx.moveTo(wx, wy - r); ctx.lineTo(wx, wy + r);
          ctx.stroke();
        }

        ctx.fillStyle = isMetal ? restartCols[wk.restart] : "#fb7185";
        ctx.beginPath();
        ctx.arc(wx, wy, isMetal ? 2.6 : 4.8, 0, Math.PI * 2);
        ctx.fill();
      }

      // 5. Render animated golden ligand at best walker position
      if (bestWk) {
        const bx = ox + bestWk.x * vw, by = oy + bestWk.y * vh;
        drawMiniLigand(bx, by, prog >= 95 && isMetal ? 0 : bestWk.angle, showDeepDive ? 1.15 : 0.92, 0.95);
      }

      // 6. Top HUD pill
      const pillW = Math.min(vw - 24, 295);
      ctx.fillStyle = "rgba(6, 10, 20, 0.84)";
      ctx.strokeStyle = isMetal
        ? (prog >= 100 ? "rgba(16, 185, 129, 0.8)" : "rgba(56, 189, 248, 0.55)")
        : "rgba(244, 63, 94, 0.55)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.roundRect(ox + 12, oy + 12, pillW, 44, 10);
      ctx.fill();
      ctx.stroke();

      ctx.textAlign = "left";
      ctx.fillStyle = "#f8fafc";
      ctx.font = "700 11.5px -apple-system, sans-serif";
      const headerTxt = isMetal
        ? (prog >= 100 ? "⚡ 8-Core Metal GPU · DONE (1.22 s)" : `⚡ 8-Core Metal GPU · 900 Poses (${Math.round(prog)}%)`)
        : (prog >= 100 ? "8-Core CPU Vina · DONE (3.94 s)" : `8-Core CPU Vina · 8 Threads (${Math.round(prog)}%)`);
      ctx.fillText(headerTxt, ox + 22, oy + 30);

      const bestDist = bestWk ? Math.max(0.62, Math.hypot(bestWk.x - NATIVE.x, bestWk.y - NATIVE.y) * 14.0) : 6.0;
      ctx.font = "500 10.5px SF Mono, ui-monospace, monospace";
      ctx.fillStyle = isMetal ? "#6ee7b7" : "#fda4af";
      ctx.fillText(`Best ${bestE.toFixed(2)} kcal/mol · RMSD ${bestDist.toFixed(2)} Å`, ox + 22, oy + 47);

      // 7. Bottom live 8-Core Metal GPU (with SIMD sub-lanes) vs 8-Core CPU activity bar
      if (isMetal) {
        const barH = showDeepDive ? 36 : 28;
        const by0 = oy + vh - barH - 10;
        ctx.fillStyle = "rgba(6, 10, 20, 0.84)";
        ctx.strokeStyle = "rgba(99, 102, 241, 0.38)";
        ctx.beginPath();
        ctx.roundRect(ox + 12, by0, vw - 24, barH, 8);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#94a3b8";
        ctx.font = "600 9.5px SF Mono, ui-monospace, monospace";
        ctx.fillText(prog >= 100 ? "8 GPU CORES · ALL SIMD LANES DONE" : "8 METAL GPU CORES (SIMD PARALLEL)", ox + 20, by0 + (showDeepDive ? 13 : 11));

        const cores = 8;
        const padX = 20;
        const availW = vw - 24 - padX * 2;
        const coreSlot = availW / cores;
        const ly = by0 + (showDeepDive ? 19 : 15);
        const lh = showDeepDive ? 9 : 7;
        for (let c = 0; c < cores; c++) {
          const cx0 = ox + 12 + padX + c * coreSlot;
          const cw = coreSlot - 5;
          // 4 glowing SIMD sub-lanes inside each of the 8 GPU cores
          const subW = Math.max(2, (cw - 3) / 4);
          for (let s = 0; s < 4; s++) {
            const idx = c * 4 + s;
            const active = prog >= 100 ? 1 : (0.4 + 0.6 * Math.abs(Math.sin(frameTick * 0.18 + idx * 0.45)));
            ctx.fillStyle = prog >= 100
              ? "rgba(16, 185, 129, 0.88)"
              : `rgba(56, 189, 248, ${active.toFixed(2)})`;
            ctx.fillRect(cx0 + s * (subW + 1), ly, subW, lh);
          }
        }
      } else {
        // 8 CPU Cores bar (same 8-core footprint for direct apples-to-apples comparison)
        const barH = 28;
        const by0 = oy + vh - barH - 10;
        ctx.fillStyle = "rgba(6, 10, 20, 0.84)";
        ctx.strokeStyle = "rgba(244, 63, 94, 0.38)";
        ctx.beginPath();
        ctx.roundRect(ox + 12, by0, vw - 24, barH, 8);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#fda4af";
        ctx.font = "600 9.5px SF Mono, ui-monospace, monospace";
        ctx.fillText("8 CPU CORES · FINITE-DIFF BFGS (±ε)", ox + 20, by0 + 11);
        const padX = 20, availW = vw - 24 - padX * 2;
        for (let l = 0; l < 8; l++) {
          const pulse = prog >= 100 ? 0.35 : (0.35 + 0.65 * Math.abs(Math.sin(frameTick * 0.08 + l * 0.9)));
          ctx.fillStyle = `rgba(244, 63, 94, ${pulse.toFixed(2)})`;
          ctx.fillRect(ox + 12 + padX + l * (availW / 8), by0 + 15, availW / 8 - 5, 7);
        }
      }

      // 8. Live convergence sparkline in Deep-Dive Metal view
      if (showDeepDive && metalCurve.length > 2) {
        const sw = 185, sh = 64;
        const sx = ox + vw - sw - 14, sy = oy + 12;
        ctx.fillStyle = "rgba(6, 10, 20, 0.84)";
        ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
        ctx.beginPath(); ctx.roundRect(sx, sy, sw, sh, 8); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#94a3b8";
        ctx.font = "600 9px SF Mono, monospace";
        ctx.fillText("ENERGY CONVERGENCE", sx + 8, sy + 13);
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        metalCurve.forEach((val, idx) => {
          const px = sx + 8 + (idx / Math.max(1, metalCurve.length - 1)) * (sw - 16);
          const py = sy + 20 + Math.min(1, Math.max(0, (-val) / 12.0)) * (sh - 28);
          if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        });
        ctx.stroke();
      }

      ctx.restore();
      return { bestE, bestDist };
    }

    function loop() {
      frameTick++;
      const dt = 0.0155; // virtual seconds per animation frame
      if (playing) {
        simClock += dt;
        if (simClock > 4.65) {
          // Auto-loop cleanly after brief hold so visitors always see live motion
          resetSim();
        }
      }

      const metalProg = Math.min(100, (simClock / 1.22) * 100);
      const cpuProg = Math.min(100, (simClock / 3.94) * 100);

      if (playing) {
        advanceMetal(metalProg);
        advanceCPU(cpuProg);
        if (metalShock > 0) metalShock++;
      }

      const rect = gpuCanvas.getBoundingClientRect();
      const W = rect.width, H = rect.height;
      ctx.clearRect(0, 0, W, H);

      let mRes = { bestE: -11.41, bestDist: 0.72 };
      let cRes = { bestE: -7.25, bestDist: 3.10 };

      if (simMode === "race") {
        const half = Math.floor(W / 2);
        mRes = drawViewport(0, 0, half - 1, H, true, metalProg, metalWalkers, false);
        cRes = drawViewport(half + 1, 0, W - half - 1, H, false, cpuProg, cpuWalkers, false);
        // Center glowing divider
        ctx.fillStyle = "rgba(99, 102, 241, 0.55)";
        ctx.fillRect(half - 1, 0, 2, H);
      } else if (simMode === "metal") {
        mRes = drawViewport(0, 0, W, H, true, metalProg, metalWalkers, true);
      } else {
        cRes = drawViewport(0, 0, W, H, false, cpuProg, cpuWalkers, false);
      }

      if (playing && frameTick % 4 === 0 && metalProg <= 100) {
        metalCurve.push(mRes.bestE);
        if (metalCurve.length > 60) metalCurve.shift();
      }

      // Update stage bar & right-hand live telemetry
      updateStageBar(simMode === "cpu" ? cpuProg : metalProg);

      if (simMode === "race") {
        document.getElementById("tele-walkers").textContent = "8 GPU vs 8 CPU";
        document.getElementById("tele-walkers-sub").textContent = "8 Metal GPU cores (900 poses) vs 8 CPU cores";
        document.getElementById("tele-energy").textContent = `${mRes.bestE.toFixed(2)} kcal/mol`;
        document.getElementById("tele-grad-sub").textContent = `CPU Vina currently: ${cRes.bestE.toFixed(2)} kcal/mol`;
        document.getElementById("tele-rmsd").textContent = `${mRes.bestDist.toFixed(2)} Å`;
        document.getElementById("tele-rmsd-sub").textContent = `CPU Vina RMSD: ${cRes.bestDist.toFixed(2)} Å`;
        const mTime = Math.min(1.22, simClock);
        const cTime = Math.min(3.94, simClock);
        document.getElementById("tele-time").textContent = `${mTime.toFixed(2)} s vs ${cTime.toFixed(2)} s`;
        document.getElementById("tele-speed-sub").textContent = metalProg >= 100 && cpuProg < 100
          ? "8-Core Metal finished! Waiting for 8-Core CPU…"
          : "Drusina 3.8× · DrusML1 14.1× · Vina 14.8× faster";
      } else if (simMode === "metal") {
        document.getElementById("tele-walkers").textContent = "8 GPU Cores";
        document.getElementById("tele-walkers-sub").textContent = "900 poses · 3 restarts · SIMD parallel";
        document.getElementById("tele-energy").textContent = `${mRes.bestE.toFixed(2)} kcal/mol`;
        document.getElementById("tele-grad-sub").textContent = "Analytical SIMD L-BFGS (~28× fewer evals)";
        document.getElementById("tele-rmsd").textContent = `${mRes.bestDist.toFixed(2)} Å`;
        document.getElementById("tele-rmsd-sub").textContent = mRes.bestDist < 2.0 ? "Native pocket basin locked (< 2 Å)" : "Converging on native basin…";
        document.getElementById("tele-time").textContent = `${Math.min(1.22, simClock).toFixed(2)} s`;
        document.getElementById("tele-speed-sub").textContent = "Drusina median 1.22 s · DrusML1 0.38 s";
      } else {
        document.getElementById("tele-walkers").textContent = "8 CPU Cores";
        document.getElementById("tele-walkers-sub").textContent = "8 CPU threads · finite-diff BFGS (±ε)";
        document.getElementById("tele-energy").textContent = `${cRes.bestE.toFixed(2)} kcal/mol`;
        document.getElementById("tele-grad-sub").textContent = "28× more evaluations per local step";
        document.getElementById("tele-rmsd").textContent = `${cRes.bestDist.toFixed(2)} Å`;
        document.getElementById("tele-rmsd-sub").textContent = cRes.bestDist < 2.0 ? "Native pocket reached" : "Exploring / trapped in decoy wells…";
        document.getElementById("tele-time").textContent = `${Math.min(3.94, simClock).toFixed(2)} s`;
        document.getElementById("tele-speed-sub").textContent = "AutoDock Vina 1.2.7 (8 CPU) median 3.94 s";
      }

      requestAnimationFrame(loop);
    }

    document.getElementById("sim-engine-tabs")?.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-engine]");
      if (!btn) return;
      document.querySelectorAll("#sim-engine-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      simMode = btn.dataset.engine;
      resetSim();
    });

    document.getElementById("sim-play")?.addEventListener("click", (e) => {
      playing = !playing;
      e.target.textContent = playing ? "⏸ Pause" : "▶ Play";
    });

    document.getElementById("sim-reset")?.addEventListener("click", () => {
      playing = true;
      document.getElementById("sim-play").textContent = "⏸ Pause";
      resetSim();
    });

    resetSim();
    requestAnimationFrame(loop);
  }

  // ---------------------------------------------------------------------------
  // 6. Workflow & Doxepin (3RZE) Interactive Showcase
  // ---------------------------------------------------------------------------
  const WORKFLOW = [
    {
      tab: "1. Drusina Docking (3RZE)",
      img: "assets/docking.png",
      altImg: "assets/doxepin_docking.png",
      altLabel: "Switch to Pure 3D Metal Render",
      mainLabel: "Switch to Druse 1.0 Docking UI",
      badge: "Druse 1.0.0 Docking UI · 3RZE + Doxepin",
      title: "Doxepin Docked in Human Histamine H1 Receptor",
      desc: "Configure Drusina, DrusML1, Vina or PIGNet2 in one click. Drusina locks Doxepin inside Pocket 1 of PDB 3RZE at −11.4 kcal/mol with 4/4 PoseBusters validation and live CH–π, amide–π and H-bond detection.",
      bullets: [
        "Hybrid GA / Metropolis ILS, Fragment Growth & REMC search on Metal",
        "Drusina calibrated physics with interactive term badges right in the UI",
        "Optional side-chain flexibility, pharmacophore constraints & Metal pocket relax",
      ],
    },
    {
      tab: "2. Pocket Volume & Surface",
      img: "assets/doxepin_surface.png",
      badge: "Z-Slab Clipped Hydrophobicity Surface · 3RZE",
      title: "Unobstructed Ligand View Inside Connolly Volumes",
      desc: "Real-time Z-slab clipping slices cleanly through the receptor front wall so golden Doxepin remains crystal-clear inside the hydrophobic amber and polar blue Connolly pocket cavity.",
      bullets: [
        "Electrostatic potential (ESP), hydrophobicity & pharmacophore colouring",
        "Triple-buffered Metal impostor spheres, cylinders, ribbons & surfaces",
        "Arbitrary-resolution offscreen snapshots directly from DruseScript",
      ],
    },
    {
      tab: "3. Results & 2D Diagrams",
      img: "assets/results.png",
      altImg: "assets/diagram_venetoclax.png",
      altLabel: "Switch to 2D Diagram (Venetoclax / BCL-2)",
      mainLabel: "Switch to Results Panel",
      badge: "PoseBusters, Per-Residue Breakdown & 2D Diagrams",
      title: "Pose Analysis, PLIF & Publication 2D Diagrams",
      desc: "Every docked pose carries full per-term energy decomposition, PoseBusters validity checks, 11-bit PLIF fingerprints, BUPA & ΔSASA complementarity, Langevin mini-MD stability, and automatic PNG/PDF/SVG 2D interaction diagrams.",
      bullets: [
        "Non-overlapping 2D diagrams for both small drugs (3RZE) and macro-ligands (Venetoclax 6O0K)",
        "Per-residue energy breakdown, multi-scorer consensus & virtual screening ROC/BEDROC/EF",
        "One-click export to SDF, CSV, full PDB complexes or AI diagnosis in Drusio",
      ],
    },
    {
      tab: "4. Receptor Preparation",
      img: "assets/prepare.png",
      badge: "One-Pass PDB / mmCIF Preparation UI",
      title: "End-to-End Automated Receptor Preparation",
      desc: "Turn raw PDB or mmCIF crystal structures into docking-ready receptors in one pass: loop repair, FASPR side-chain repacking, PROPKA-style pH titration and restrained GPU L-BFGS relaxation.",
      bullets: [
        "Resolves altlocs, preserves structural metals, caps breaks with ACE/NME",
        "Optimizes Asn/Gln amide flips & His tautomers across H-bond networks",
        "GPU EEM, QEq, Gasteiger, RDKit template & GFN2-xTB partial charges",
      ],
    },
    {
      tab: "5. Binding-Site Detection",
      img: "assets/binding_site.png",
      badge: "Alpha-Sphere & CoreML Pocket Detector",
      title: "Automatic Cavity & Grid-Box Definition",
      desc: "Detects druggable cavities via alpha-sphere probing, DBSCAN clustering and 26-direction buriedness scoring — or fits the box around any co-crystallized ligand or residue selection.",
      bullets: [
        "Reports pocket volume (Å³), buriedness percentage & lining residues",
        "Combines geometric probing with bundled CoreML pocket prediction",
        "Interactive 3D box framing and pocket-centric Z-slab clipping",
      ],
    },
    {
      tab: "6. Ligands & Lead Opt",
      img: "assets/ligand_database.png",
      altImg: "assets/lead_optimization.png",
      altLabel: "Switch to Lead Optimization View",
      mainLabel: "Switch to Ligand Database View",
      badge: "pKa GNN Enumeration & 3D Pocket-Guided Analog Design",
      title: "Ligand Database & Lead Optimization",
      desc: "Enumerate Boltzmann-weighted protomers and tautomers with Druse's pKa GNN, analyze 3D pocket exit vectors, and generate/mini-dock medicinal-chemistry analogs across 6 edit families with full PAINS/Brenk/QED/SA/ADMET filtering.",
      bullets: [
        "6 edit families: C–H/N–H scan, swaps, 71 bioisosteres, fluorine-scan, escape-flatness & ring-closure",
        "3D exit-vector clearance + 4-axis steering (polarity, rigidity, lipophilicity, size)",
        "Core-tethered or hard-constrained mini-docking with ΔScore, Core Å & LE triage",
      ],
    },
    {
      tab: "7. QSAR Studio (Auto-QSAR)",
      img: "assets/qsar_studio.png",
      badge: "3,824 cchem Descriptors · Metal GPU Auto-QSAR",
      title: "Zero-Leakage Auto-QSAR & Applicability Domain",
      desc: "Default Auto-QSAR automatically benchmarks orthogonal descriptor and fingerprint blocks strictly on 5-fold Murcko scaffold CV, refines top finalists with 3× Metal GPU Ensemble + Linear Leaves, and achieves 0.84–0.914 Test ROC-AUC across 6 biological/ADME benchmarks.",
      bullets: [
        "3,824 pure-C/NEON cchem descriptors + WaveFP, Autocorr2D, PharmFP/FCFP4 & ECFP4",
        "Full CV leaderboard, parity plot, Williams AD plot & top-20 descriptor importances",
        "Built-in ChEMBL, Wikipedia, MoleculeNet & 2 MB parallel streaming SDF/CSV/TSV/SMI import",
      ],
    },
    {
      tab: "8. Drusio AI Assistant",
      img: "assets/drusio.png",
      badge: "Apple Silicon MLX + ColBERT RAG · Free OpenRouter Failover",
      title: "Drusio — On-Device & Cloud Computational Chemistry AI",
      desc: "Click the floating 3D crystal mascot (⇧⌘A) to ask chemistry questions, generate parser-verified DruseScript pipelines with one-click Run in Terminal, or diagnose docked poses directly from Results.",
      bullets: [
        "100% local offline Apple Silicon MLX inference + LFM2.5-ColBERT-350M help-sheet RAG",
        "Optional free OpenRouter cloud models ($0/token verified at launch) with automatic failover",
        "Every generated DruseScript is syntax-checked against Druse's real command registry",
      ],
    },
  ];

  let activeWf = 0;
  let showingAlt = false;

  function renderWorkflow() {
    const tabs = document.getElementById("wf-tabs");
    const item = WORKFLOW[activeWf];
    if (!tabs || !item) return;

    tabs.innerHTML = WORKFLOW.map((w, i) => `
      <button class="wf-tab ${i === activeWf ? "active" : ""}" data-wf="${i}">${w.tab}</button>
    `).join("");

    const imgSrc = (showingAlt && item.altImg) ? item.altImg : item.img;
    document.getElementById("wf-img").src = imgSrc;
    document.getElementById("wf-badge").textContent = `${item.badge} · Click to zoom`;
    document.getElementById("wf-title").textContent = item.title;
    document.getElementById("wf-desc").textContent = item.desc;
    document.getElementById("wf-bullets").innerHTML = item.bullets.map((b) => `<li>${b}</li>`).join("");

    const extra = document.getElementById("wf-extra-btns");
    extra.innerHTML = `
      <button class="btn btn-ghost" onclick="openLightbox('${imgSrc}')">⤢ Expand Full Resolution</button>
      ${item.altImg ? `<button class="btn btn-accent" id="wf-toggle-alt">${showingAlt ? item.mainLabel : item.altLabel}</button>` : ""}
    `;
    document.getElementById("wf-toggle-alt")?.addEventListener("click", () => {
      showingAlt = !showingAlt;
      renderWorkflow();
    });
    document.getElementById("wf-frame").onclick = () => window.openLightbox(imgSrc);
  }

  document.getElementById("wf-tabs")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-wf]");
    if (!btn) return;
    activeWf = Number(btn.dataset.wf);
    showingAlt = false;
    renderWorkflow();
  });
  renderWorkflow();

  // ---------------------------------------------------------------------------
  // 7. Interactive DruseScript CLI Recipes
  // ---------------------------------------------------------------------------
  const CLI_RECIPES = {
    install: {
      file: "install.sh",
      raw: `brew install --cask vitruves/druse/druse`,
      html: `<span class="c-comment"># Option 1 — Homebrew (installs signed &amp; notarized Druse.app + 'druse' CLI)</span>
<span class="c-cmd">brew</span> install --cask <span class="c-val">vitruves/druse/druse</span>
<span class="c-cmd">druse</span> --eval <span class="c-val">"cli completions install"</span>

<span class="c-comment"># Option 2 — From the DMG (after dragging Druse.app to /Applications)</span>
<span class="c-cmd">/Applications/Druse.app/Contents/MacOS/Druse</span> --eval <span class="c-val">"cli install; cli completions install"</span>`,
    },
    repl: {
      file: "druse (interactive REPL)",
      raw: `druse`,
      html: `<span class="c-cmd">$ druse</span>
<span class="c-val">druse&gt;</span> fetch 3rze
Loaded 3RZE: 3483 protein atoms, chains A, ligand 5EH
<span class="c-val">druse&gt;</span> prep waters=remove
3RZE: 7198 atoms (3649 H, 1 loop built, 86 sites titrated), pH 7.4  <span class="c-comment"># 0.45 s</span>
<span class="c-val">druse&gt;</span> pocket detect
1*  1014 Å³  buried 88%  druggability 9.14  54 res
<span class="c-val">druse&gt;</span> dock set scoring=drusina; dock
Docked 5EH: best -11.41 kcal/mol, 4 poses, 2 clusters in 3.5 s
<span class="c-val">druse&gt;</span> results top=3
Rank  kcal/mol  Cluster  RMSD  Steric  Hydroph  HBond  Torsion  Strain  Valid
   1    -11.41        0  2.63   -7.84    -4.16  -1.11     2.00    4.98  ok`,
    },
    drusina: {
      file: "dock_3rze_drusina.druse",
      raw: `druse --eval "fetch 3rze; prep waters=remove; pocket detect; dock set scoring=drusina; dock; results top=5; export poses doxepin_top5.sdf top=5"`,
      html: `<span class="c-comment"># One-liner: fetch H1R + Doxepin, prepare at pH 7.4, dock with Drusina on Metal</span>
<span class="c-cmd">druse</span> --eval "
  <span class="c-cmd">fetch</span> <span class="c-val">3rze</span>;
  <span class="c-cmd">prep</span> waters=<span class="c-val">remove</span>;
  <span class="c-cmd">pocket detect</span>;
  <span class="c-cmd">dock set</span> scoring=<span class="c-val">drusina</span> pocket-refine=<span class="c-val">metal</span>;
  <span class="c-cmd">dock</span>;
  <span class="c-cmd">results</span> top=<span class="c-val">5</span>;
  <span class="c-cmd">export poses</span> doxepin_top5.sdf top=<span class="c-val">5</span>
"`,
    },
    qsar: {
      file: "qsar_metal_gpu.druse",
      raw: `druse --headless --eval 'qsar fetch moleculenet bbbp; qsar train model=xgb features=hybrid boost=ensemble split=scaffold cv=5'`,
      html: `<span class="c-comment"># Native QSAR with 1,630 cchem descriptors (+ Abraham MLFER), ECFP4 &amp; Metal GPU 3× Ensemble</span>
<span class="c-cmd">druse</span> --headless --eval '
  <span class="c-cmd">qsar fetch moleculenet</span> <span class="c-val">bbbp</span>;       <span class="c-comment"># or: qsar fetch chembl CHEMBL203 / qsar load db.sdf target=pIC50</span>
  <span class="c-cmd">qsar train</span> model=<span class="c-val">xgb</span> features=<span class="c-val">hybrid</span> boost=<span class="c-val">ensemble</span> split=<span class="c-val">scaffold</span> cv=<span class="c-val">5</span>
'

<span class="c-comment"># Trained XGBoost (Metal GPU · 3× Ensemble) [1,630 cchem + ECFP4 (2048-bit), thr=0.66]</span>
<span class="c-comment"># 5-Fold CV (n=1578): ROC-AUC=0.910  BalAcc=82.6%</span>
<span class="c-comment"># Test (n=394):       ROC-AUC=0.935  BalAcc=87.5%</span>
<span class="c-comment"># Top features: HBSA_7 (8.7%), ClassicalTPSA (3.6%), EState_H_Het (2.5%), HansenHBond (2.5%)</span>`,
    },
    snapshot: {
      file: "render_pocket_volume.druse",
      raw: `druse --headless --eval "fetch 3rze; prep waters=remove; pocket box fit; dock set scoring=drusina; dock; results show 1; view protein visible=off; view ligand carbon-color=#FACC15; view surface on color=hydrophobicity opacity=0.58; view clip on thickness=20 offset=4.5; view snapshot pocket.png width=2400 height=1350 fit=ligand theme=dark"`,
      html: `<span class="c-comment"># Offscreen 2400×1350 Metal render with Z-slab clipped Connolly pocket surface</span>
<span class="c-cmd">druse</span> --headless --eval "
  <span class="c-cmd">fetch</span> <span class="c-val">3rze</span>; <span class="c-cmd">prep</span> waters=<span class="c-val">remove</span>; <span class="c-cmd">pocket box fit</span>;
  <span class="c-cmd">dock set</span> scoring=<span class="c-val">drusina</span>; <span class="c-cmd">dock</span>; <span class="c-cmd">results show</span> <span class="c-val">1</span>;
  <span class="c-cmd">view protein</span> visible=<span class="c-val">off</span>;
  <span class="c-cmd">view ligand</span> carbon-color=<span class="c-val">#FACC15</span>;
  <span class="c-cmd">view surface</span> on color=<span class="c-val">hydrophobicity</span> opacity=<span class="c-val">0.58</span>;
  <span class="c-cmd">view clip</span> on thickness=<span class="c-val">20</span> offset=<span class="c-val">4.5</span>;
  <span class="c-cmd">view snapshot</span> pocket.png width=<span class="c-val">2400</span> height=<span class="c-val">1350</span> fit=<span class="c-val">ligand</span> theme=<span class="c-val">dark</span>
"`,
    },
    screen: {
      file: "virtual_screening.druse",
      raw: `druse --headless --eval "load receptor.pdb; prep waters=remove; pocket detect; ligand load library.smi prep=on mode=dominant ph=7.4 pka=gnn; dock set scoring=drusina; screen; export screen hits.csv"`,
      html: `<span class="c-comment"># Batch virtual screening with pKa GNN protomer prep &amp; GPU affinity grid reuse</span>
<span class="c-cmd">druse</span> --headless --eval "
  <span class="c-cmd">load</span> receptor.pdb;
  <span class="c-cmd">prep</span> waters=<span class="c-val">remove</span>;
  <span class="c-cmd">pocket detect</span>;
  <span class="c-cmd">ligand load</span> library.smi prep=<span class="c-val">on</span> mode=<span class="c-val">dominant</span> ph=<span class="c-val">7.4</span> pka=<span class="c-val">gnn</span>;
  <span class="c-cmd">dock set</span> scoring=<span class="c-val">drusina</span>;
  <span class="c-cmd">screen</span>;
  <span class="c-cmd">export screen</span> hits.csv
"`,
    },
  };

  let activeCli = "install";
  function renderCli() {
    const r = CLI_RECIPES[activeCli];
    document.getElementById("cli-filename").textContent = r.file;
    document.getElementById("cli-code").innerHTML = r.html;
  }

  document.getElementById("cli-tabs")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-cli]");
    if (!btn) return;
    document.querySelectorAll("#cli-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeCli = btn.dataset.cli;
    renderCli();
  });

  document.getElementById("cli-copy")?.addEventListener("click", (e) => {
    navigator.clipboard?.writeText(CLI_RECIPES[activeCli].raw);
    e.target.textContent = "Copied ✓";
    setTimeout(() => (e.target.textContent = "Copy"), 1500);
  });
  renderCli();

  // ---------------------------------------------------------------------------
  // 8. Measured Zero-Leakage Multi-Dataset ROC Curves (Murcko Scaffold Split)
  //    Loaded live from window.DRUSE_DATA.qsar.rocSets (generated by site/build_data.py)
  // ---------------------------------------------------------------------------
  const ROC_SETS = (window.DRUSE_DATA && window.DRUSE_DATA.qsar && window.DRUSE_DATA.qsar.rocSets) || [];
  let activeRocKey = "all";

  function renderRoc() {
    const svg = document.getElementById("roc-svg");
    const strip = document.getElementById("roc-metrics-strip");
    const legend = document.getElementById("roc-legend");
    const titleEl = document.getElementById("roc-panel-title");
    const subEl = document.getElementById("roc-panel-sub");
    if (!svg || !ROC_SETS.length) return;

    const padL = 52, padR = 20, padT = 18, padB = 42;
    const W = 540, H = 330;
    const pw = W - padL - padR, ph = H - padT - padB;
    const sx = (v) => padL + v * pw;
    const sy = (v) => padT + (1 - v) * ph;
    const pathOf = (pts) => pts.map(([f, t], i) => `${i ? "L" : "M"}${sx(f).toFixed(1)},${sy(t).toFixed(1)}`).join(" ");

    let out = "";
    for (let v = 0; v <= 1.0001; v += 0.25) {
      out += `<line x1="${sx(v)}" y1="${padT}" x2="${sx(v)}" y2="${padT + ph}" stroke="#1e293b" stroke-width="1"/>`;
      out += `<line x1="${padL}" y1="${sy(v)}" x2="${padL + pw}" y2="${sy(v)}" stroke="#1e293b" stroke-width="1"/>`;
      out += `<text x="${sx(v)}" y="${padT + ph + 17}" text-anchor="middle" fill="#64748b" font-size="10" font-family="SF Mono, monospace">${v.toFixed(2)}</text>`;
      out += `<text x="${padL - 8}" y="${sy(v) + 3.5}" text-anchor="end" fill="#64748b" font-size="10" font-family="SF Mono, monospace">${v.toFixed(2)}</text>`;
    }

    out += `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#64748b" stroke-width="1.4" stroke-dasharray="5 4"/>`;

    const shown = activeRocKey === "all" ? ROC_SETS : ROC_SETS.filter((s) => s.key === activeRocKey);
    if (shown.length === 1) {
      const s = shown[0];
      out += `<path d="${pathOf(s.curve)} L${sx(1)},${sy(0)} Z" fill="${s.color}" fill-opacity="0.16" stroke="none"/>`;
      out += `<path d="${pathOf(s.curve)}" fill="none" stroke="${s.color}" stroke-width="2.6" stroke-linejoin="round"/>`;
      out += `<rect x="${sx(0.42)}" y="${sy(0.42)}" width="165" height="44" rx="7" fill="rgba(15,23,42,0.92)" stroke="${s.color}" stroke-opacity="0.55"/>`;
      out += `<text x="${sx(0.42) + 10}" y="${sy(0.42) + 17}" fill="#f8fafc" font-size="10.5" font-weight="700" font-family="SF Mono, monospace">Test AUC = ${s.test.rocAuc.toFixed(3)}</text>`;
      out += `<text x="${sx(0.42) + 10}" y="${sy(0.42) + 33}" fill="#6ee7b7" font-size="10.5" font-weight="700" font-family="SF Mono, monospace">CV AUC   = ${s.cv.rocAuc.toFixed(3)}</text>`;
    } else {
      shown.slice().reverse().forEach((s, idx) => {
        if (idx === shown.length - 1) {
          out += `<path d="${pathOf(s.curve)} L${sx(1)},${sy(0)} Z" fill="${s.color}" fill-opacity="0.09" stroke="none"/>`;
        }
        out += `<path d="${pathOf(s.curve)}" fill="none" stroke="${s.color}" stroke-width="2.1" stroke-linejoin="round"/>`;
      });
    }

    out += `<rect x="${padL}" y="${padT}" width="${pw}" height="${ph}" fill="none" stroke="#334155" stroke-width="1"/>`;
    out += `<text x="${padL + pw / 2}" y="${H - 6}" text-anchor="middle" fill="#94a3b8" font-size="10.5" font-weight="600">False Positive Rate (1 − Specificity)</text>`;
    out += `<text x="14" y="${padT + ph / 2}" text-anchor="middle" fill="#94a3b8" font-size="10.5" font-weight="600" transform="rotate(-90 14 ${padT + ph / 2})">True Positive Rate (Sensitivity)</text>`;
    svg.innerHTML = out;

    if (legend) {
      legend.innerHTML = shown.map((s) =>
        `<span><span class="legend-dot" style="background:${s.color}"></span>${s.title} (${s.test.rocAuc.toFixed(3)})</span>`
      ).join("") + `<span><span class="legend-dot" style="background:var(--dim)"></span>Random (0.500)</span>`;
    }

    if (!strip) return;
    if (shown.length === 1) {
      const s = shown[0];
      if (titleEl) titleEl.textContent = `${s.title} · Classification Metrics`;
      if (subEl) subEl.textContent = s.subtitle;
      const kpis = [
        ["Held-Out Test AUC", s.test.rocAuc.toFixed(3), s.color],
        ["5-Fold CV AUC", s.cv.rocAuc.toFixed(3), "#34d399"],
        ["Test Balanced Acc.", (s.test.balancedAccuracy * 100).toFixed(1) + "%", "#38bdf8"],
        ["Metal GPU Train Time", s.trainSec.toFixed(2) + " s", "#f59e0b"],
        ["Compounds / Scaffolds", `${s.compounds.toLocaleString()} / ${s.scaffolds}`, "#e2e8f0"],
        ["Held-Out Pos / Neg", `${s.positives} / ${s.negatives}`, "#e2e8f0"],
      ];
      strip.innerHTML = kpis.map(([lbl, val, col]) => `
        <div style="padding:0.55rem 0.6rem; border-radius:9px; background:rgba(15,23,42,0.85); border:1px solid var(--border);">
          <div style="font-size:0.67rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em;">${lbl}</div>
          <div style="font-family:var(--mono); font-size:0.98rem; font-weight:700; color:${col}; margin-top:0.1rem;">${val}</div>
        </div>
      `).join("");
    } else {
      if (titleEl) titleEl.textContent = "6 Zero-Leakage Biological & ADME Endpoints";
      if (subEl) subEl.textContent = "Strict Murcko scaffold split · click any dataset tab on the left to inspect its full metrics";
      strip.innerHTML = ROC_SETS.map((s) => `
        <div style="padding:0.55rem 0.6rem; border-radius:9px; background:rgba(15,23,42,0.85); border:1px solid var(--border);">
          <div style="font-size:0.67rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em;">${s.title}</div>
          <div style="font-family:var(--mono); font-size:0.96rem; font-weight:700; color:${s.color}; margin-top:0.1rem;">AUC ${s.test.rocAuc.toFixed(3)} <span style="font-size:0.72rem; color:var(--muted); font-weight:500;">· ${s.trainSec.toFixed(1)}s</span></div>
        </div>
      `).join("");
    }
  }

  document.getElementById("roc-dataset-tabs")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-roc]");
    if (!btn) return;
    document.querySelectorAll("#roc-dataset-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeRocKey = btn.dataset.roc;
    renderRoc();
  });

  renderRoc();

  // ---------------------------------------------------------------------------
  // 9. Scroll Progress, Active Nav Highlight, Scroll Reveal, KPI Count-Up & Spotlight
  // ---------------------------------------------------------------------------
  const progressBar = document.getElementById("scroll-progress");
  const navLinks = Array.from(document.querySelectorAll(".nav-links a[href^='#']"));
  const sections = navLinks.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);

  function onScroll() {
    const doc = document.documentElement;
    const max = Math.max(1, doc.scrollHeight - doc.clientHeight);
    if (progressBar) progressBar.style.width = `${(window.scrollY / max) * 100}%`;
    const pos = window.scrollY + 140;
    let current = sections[0]?.id;
    for (const s of sections) {
      if (s.offsetTop <= pos) current = s.id;
    }
    navLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${current}`));
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // Scroll-reveal sections smoothly
  const revObs = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) {
        e.target.classList.add("in");
        revObs.unobserve(e.target);
      }
    });
  }, { threshold: 0.08 });
  document.querySelectorAll(".reveal").forEach((el) => revObs.observe(el));

  // Smooth KPI count-up on initial load
  document.querySelectorAll(".kpi-value[data-count]").forEach((el) => {
    const target = parseFloat(el.dataset.count);
    const dec = parseInt(el.dataset.decimals || "1", 10);
    const suffix = el.dataset.suffix || "";
    const start = performance.now();
    const dur = 950;
    function step(now) {
      const t = Math.min(1, (now - start) / dur);
      const eased = 1 - Math.pow(1 - t, 3);
      el.textContent = (target * eased).toFixed(dec) + suffix;
      if (t < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  });

  // Cursor spotlight glow on cards
  document.querySelectorAll(".spotlight-card").forEach((card) => {
    card.addEventListener("mousemove", (e) => {
      const r = card.getBoundingClientRect();
      card.style.setProperty("--mx", `${e.clientX - r.left}px`);
      card.style.setProperty("--my", `${e.clientY - r.top}px`);
    });
  });
})();
