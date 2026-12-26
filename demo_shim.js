// Demo estática de Spinline: hace que la interfaz lea archivos en vez del servidor y no escriba nada.
// export_demo.py lo copia como static/demo.js y le antepone window.DEMO_INDEX (instantes exportados).
(() => {
  const INDEX = window.DEMO_INDEX || {};
  const READ_ONLY = "Esto es una demo de solo lectura: aquí no se puede analizar ni cambiar nada.";

  const nearest = (list, t) => (list && list.length
    ? list.reduce((b, x) => (Math.abs(x - t) < Math.abs(b - t) ? x : b), list[0]) : null);

  // ruta del servidor -> archivo de la demo (null: no existe en la demo)
  function mapUrl(raw) {
    if (typeof raw !== "string" || !(raw.startsWith("/api/") || raw.startsWith("/m/"))) return undefined;
    const u = new URL(raw, "http://x"), p = u.pathname, t = Number(u.searchParams.get("t") || 0);
    if (p.startsWith("/m/")) return p.slice(1);
    if (p === "/api/job") return "api/job.json";
    if (p === "/api/matches") return "api/matches.json";
    let m;
    if ((m = p.match(/^\/api\/matches\/(\d+)$/))) return `api/matches/${m[1]}.json`;
    if ((m = p.match(/^\/api\/matches\/(\d+)\/(thumb|csv|log|3d|3d\/points|3d\/log)$/))) {
      const ext = { thumb: "jpg", csv: "csv", log: "txt", "3d": "json", "3d/points": "json", "3d/log": "txt" }[m[2]];
      return `api/matches/${m[1]}/${m[2]}.${ext}`;
    }
    if ((m = p.match(/^\/api\/matches\/(\d+)\/(frame|inspect|board)$/))) {
      const e = INDEX[m[1]] || {}, list = m[2] === "board" ? e.boards : m[2] === "frame" ? e.frames : e.inspect;
      const k = nearest(list, t);
      return k === null ? null : `api/matches/${m[1]}/${m[2]}/${k}.${m[2] === "inspect" ? "json" : "jpg"}`;
    }
    return null;
  }
  window.demoUrl = mapUrl;

  const json = (status, body) => new Response(JSON.stringify(body),
    { status, headers: { "Content-Type": "application/json" } });

  const realFetch = window.fetch.bind(window);
  window.fetch = (input, opts = {}) => {
    const url = typeof input === "string" ? input : input.url;
    const method = (opts.method || "GET").toUpperCase();
    if (url.startsWith("/api/") && method !== "GET") return Promise.resolve(json(403, { error: READ_ONLY }));
    if (url === "/api/players") return Promise.resolve(json(200, []));
    const mapped = mapUrl(url);
    if (mapped === undefined) return realFetch(input, opts);
    if (mapped === null) return Promise.resolve(json(404, { error: "No está incluido en la demo" }));
    return realFetch(mapped, opts);
  };

  // enlaces e imágenes que la interfaz pone con rutas del servidor
  for (const [proto, attr] of [[HTMLImageElement.prototype, "src"], [HTMLIFrameElement.prototype, "src"],
    [HTMLAnchorElement.prototype, "href"]]) {
    const d = Object.getOwnPropertyDescriptor(proto, attr);
    Object.defineProperty(proto, attr, {
      configurable: true, enumerable: d.enumerable, get() { return d.get.call(this); },
      set(v) { const m = mapUrl(v); d.set.call(this, m === undefined ? v : m === null ? "" : m); },
    });
  }
  const fixAttrs = (root) => {
    if (!root.querySelectorAll) return;
    for (const el of [root, ...root.querySelectorAll("[src],[href]")]) {
      for (const a of ["src", "href"]) {
        const v = el.getAttribute && el.getAttribute(a), m = mapUrl(v);
        if (m !== undefined) el.setAttribute(a, m === null ? "" : m);
      }
    }
  };
  new MutationObserver((muts) => {
    for (const mu of muts) {
      if (mu.type === "attributes") fixAttrs(mu.target);
      else mu.addedNodes.forEach(fixAttrs);
    }
  }).observe(document.documentElement, { subtree: true, childList: true, attributes: true, attributeFilter: ["src", "href"] });

  // aspecto de demo: aviso arriba y fuera todo lo que analiza, corrige o borra
  const css = document.createElement("style");
  css.textContent = `
    .demo-bar { position: relative; z-index: 6; background: var(--accent); color: var(--accent-ink);
      font: 500 12px/1.4 var(--f-mono, monospace); letter-spacing: .04em; text-align: center; padding: 7px 12px; }
    .demo-bar a { color: inherit; }
    header.top nav a[data-nav="players"], header.top nav a[data-nav="new"], header.top nav a[href="/api/logs"],
    header.top nav a[href=""], #m-reanalyze, #m-delete, #m-edit, #m-restore, #m-stop, #m-3d-mark, #m-3d-start,
    #m-3d-stop, #m-log, #m-3d-log, .toolbar .btn.primary, .toolbar button.primary { display: none !important; }
    #m-name1, #m-name2, #m-date, #m-best, #m-swap, #m-first { pointer-events: none; opacity: .75; }
    a[href^="#/jugador"] { pointer-events: none; color: inherit; text-decoration: none; }
    section.card:has(#m-name1) input, section.card:has(#m-name1) select { pointer-events: none; opacity: .75; }`;
  document.head.appendChild(css);
  document.addEventListener("DOMContentLoaded", () => {
    const bar = document.createElement("div");
    bar.className = "demo-bar";
    bar.textContent = "DEMO · Solo lectura: un partido real analizado con Spinline. El análisis se hace en local con GPU.";
    document.body.prepend(bar);
    fixAttrs(document.body);
    const nav = document.querySelector("header.top nav");
    if (nav) {
      const how = document.createElement("a");
      how.href = "como-funciona.html";
      how.textContent = "Cómo funciona";
      nav.appendChild(how);
    }
    // 3D exportado a medias: se dice claramente en vez de enseñar una barra parada
    setInterval(async () => {
      const el = document.getElementById("m-3d-text"), m = location.hash.match(/partido\/(\d+)/);
      if (!el || !m) return;
      const st = await (await realFetch(`api/matches/${m[1]}/3d.json`)).json().catch(() => ({}));
      if (st.demo_note && el.textContent !== st.demo_note) {
        el.textContent = st.demo_note;
        document.getElementById("m-3d-bar")?.classList.add("hidden");
      }
    }, 1500);
    if (!location.hash || location.hash === "#/") {
      const ids = Object.keys(INDEX);
      if (ids.length === 1) location.hash = `#/partido/${ids[0]}`;
    }
  });
})();
