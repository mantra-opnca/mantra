// mantra-surface-viewer (issue #361, docs/plotting.md "Surfaces").
//
// Paints the scene the page carries in <script id="mantra-figure">: every triangle already cut
// to the box and coloured by the renderer, so this script only turns the camera, projects, and
// paints in the height-field painter's order, by the rules the SVG is drawn by
// (crates/mantra-plot-render/src/surface.rs). It never starts playing by itself, keeps the
// camera across frames, and answers keys only while the scene has focus.
(function () {
  "use strict";
  const source = document.getElementById("mantra-figure");
  const section = document.getElementById("mantra-viewer");
  const canvas = document.getElementById("mantra-canvas");
  if (!source || !section || !canvas || !canvas.getContext) {
    return;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return;
  }
  const P = JSON.parse(source.textContent);
  const S = P.style;
  const byId = (id) => document.getElementById(id);
  const copy = (c) => Object.assign({}, c);
  const reducedMotion =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const state = {
    frame: P.poster,
    playing: false,
    camera: copy(P.camera),
    timer: null,
  };
  let painted = [];
  let underside = [];
  let glyphsPainted = [];

  // The camera's frame, as surface.rs's View::of.
  function view(c) {
    const r = (d) => (d * Math.PI) / 180;
    const a = r(c.azimuth_deg);
    const e = r(c.elevation_deg);
    const o = r(c.roll_deg);
    const ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e);
    const toward = [ce * ca, ce * sa, se];
    const right0 = [-sa, ca, 0];
    const up0 = [-se * ca, -se * sa, ce];
    const cr = Math.cos(o), sr = Math.sin(o);
    const mix = (p, q, x, y) => [x * p[0] + y * q[0], x * p[1] + y * q[1], x * p[2] + y * q[2]];
    const distance = c.projection === "perspective" ? c.distance : null;
    return {
      right: mix(right0, up0, cr, sr),
      up: mix(up0, right0, cr, -sr),
      toward: toward,
      distance: distance,
      eye: distance === null ? null : toward.map((t) => distance * t),
    };
  }
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  function project(v, p) {
    if (v.distance === null) {
      return [dot(p, v.right), dot(p, v.up), dot(p, v.toward)];
    }
    const w = v.distance - dot(p, v.toward);
    const k = v.distance / w;
    return [k * dot(p, v.right), k * dot(p, v.up), -w];
  }
  // Whether the eye sees the side of a plane through `point` that `normal` points to.
  function seesSide(v, normal, point) {
    if (v.eye === null) {
      return dot(normal, v.toward) >= 0;
    }
    return dot(normal, [v.eye[0] - point[0], v.eye[1] - point[1], v.eye[2] - point[2]]) >= 0;
  }
  function backFacing(v, normal, centre) {
    if (v.eye === null) {
      return dot(normal, v.toward) < 0;
    }
    return dot(normal, [v.eye[0] - centre[0], v.eye[1] - centre[1], v.eye[2] - centre[2]]) < 0;
  }
  function boxCorners(h) {
    const out = [];
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) {
      out.push([sx * h[0], sy * h[1], sz * h[2]]);
    }
    return out;
  }
  function fit(v, half, rect, margin) {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const c of boxCorners(half)) {
      const [x, y] = project(v, c);
      x0 = Math.min(x0, x); x1 = Math.max(x1, x);
      y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
    const w = Math.max(rect[2] - 2 * margin, 1);
    const h = Math.max(rect[3] - 2 * margin, 1);
    const scale = Math.min(w / (x1 - x0), h / (y1 - y0));
    return {
      cx: rect[0] + 0.5 * rect[2] - scale * 0.5 * (x0 + x1),
      cy: rect[1] + 0.5 * rect[3] + scale * 0.5 * (y0 + y1),
      scale: scale,
    };
  }
  // surface.rs's axis_order: far to near (orthographic), or toward the eye's coordinate from
  // each side with the cell holding it last (perspective).
  function axisOrder(bounds, toward, eye) {
    const centre = (k) => 0.5 * (bounds[k][0] + bounds[k][1]);
    const cells = bounds.map((_, k) => k);
    if (eye !== null) {
      const left = cells.filter((k) => bounds[k][1] <= eye).sort((a, b) => centre(a) - centre(b));
      const right = cells.filter((k) => bounds[k][0] >= eye).sort((a, b) => centre(b) - centre(a));
      const middle = cells.filter((k) => bounds[k][0] < eye && bounds[k][1] > eye);
      return left.concat(right, middle);
    }
    return cells.sort((a, b) => (toward < 0 ? centre(b) - centre(a) : centre(a) - centre(b)));
  }
  function bounds(b) {
    const out = [];
    for (let k = 0; k + 1 < b.length; k++) {
      out.push([Math.min(b[k], b[k + 1]), Math.max(b[k], b[k + 1])]);
    }
    return out;
  }
  // A cell's triangles, the one on the eye's far side of its diagonal first (Cell::painted).
  function cellOrder(quad, v) {
    const p00 = [quad[0], quad[1]], p10 = [quad[3], quad[4]], p11 = [quad[6], quad[7]];
    const ax = p11[0] - p00[0], ay = p11[1] - p00[1];
    const side = (q) => ax * q[1] - ay * q[0];
    const toward = v.eye === null
      ? side([v.toward[0], v.toward[1]])
      : side([v.eye[0] - p00[0], v.eye[1] - p00[1]]);
    const lowerSide = side([p10[0] - p00[0], p10[1] - p00[1]]);
    return toward !== 0 && lowerSide * toward > 0 ? [5, 4] : [4, 5];
  }

  function font(size) {
    return size + 'px "' + S.family + '", "DejaVu Sans", sans-serif';
  }
  function label(x, y, text, size, anchor) {
    ctx.font = font(size);
    ctx.fillStyle = S.text;
    ctx.textAlign = anchor;
    ctx.textBaseline = "alphabetic";
    ctx.fillText(text, x, y);
  }
  function path(points, close) {
    ctx.beginPath();
    points.forEach((p, k) => (k === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1])));
    if (close) {
      ctx.closePath();
    }
  }

  function paint() {
    const F = P.frames[state.frame];
    const width = P.width, height = P.height;
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = width + "px";
      canvas.style.height = height + "px";
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = S.background;
    ctx.fillRect(0, 0, width, height);
    const v = view(state.camera);
    const half = F.half;
    const page = fit(v, half, [0, 0, width, height], P.margin);
    const plane = (p) => project(v, p);
    const toPage = (p) => {
      const q = plane(p);
      return [page.cx + page.scale * q[0], page.cy - page.scale * q[1]];
    };

    // The back faces and their grid.
    for (let k = 0; k < 3; k++) {
      for (const sign of [-1, 1]) {
        const normal = [0, 0, 0];
        normal[k] = sign;
        const centre = [0, 0, 0];
        centre[k] = sign * half[k];
        if (!backFacing(v, normal, centre)) {
          continue;
        }
        const a = (k + 1) % 3, b = (k + 2) % 3;
        const corner = (sa, sb) => {
          const p = centre.slice();
          p[a] = sa * half[a];
          p[b] = sb * half[b];
          return toPage(p);
        };
        path([corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)], true);
        ctx.fillStyle = S.panel;
        ctx.fill();
        ctx.strokeStyle = S.grid;
        ctx.lineWidth = S.grid_width;
        ctx.stroke();
        if (S.major_grid) {
          for (const [along, across] of [[a, b], [b, a]]) {
            for (const [t] of F.ticks[along]) {
              const p = centre.slice();
              p[along] = t;
              p[across] = -half[across];
              const q = p.slice();
              q[across] = half[across];
              path([toPage(p), toPage(q)], false);
              ctx.stroke();
            }
          }
        }
      }
    }

    // The surfaces, in the height-field painter's order; an underside in its own colour. Each
    // piece of a lifted arrow next to its triangle (lift.rs): before it on the side of its plane
    // the eye does not see, after it otherwise; a mark after the last of its vertex's cells.
    painted = [];
    underside = [];
    glyphsPainted = [];
    const glyphs = F.glyphs || [];
    // An arrow on the page: where its shaft may be stroked and its head (arrow_v1).
    const shafts = glyphs.map((g) => {
      const a = g.shape;
      if (a.kind !== "arrow" || a.pieces.length === 0) {
        return null;
      }
      const first = a.pieces[0];
      const last = a.pieces[a.pieces.length - 1];
      const start = toPage([first[4], first[5], first[6]]);
      const end = toPage(a.tip_inside ? a.tip : [last[7], last[8], last[9]]);
      const dx = end[0] - start[0], dy = end[1] - start[1];
      const length = Math.hypot(dx, dy);
      if (!(length >= 0.01)) {
        return null;
      }
      const dir = [dx / length, dy / length];
      const headed = a.headed && a.tip_inside && a.head_px > 0;
      let reach = length, head = null;
      if (headed) {
        const h = Math.min(a.head_px, length);
        const base = [end[0] - h * dir[0], end[1] - h * dir[1]];
        const w = 0.5 * 0.7 * h;
        head = [end, [base[0] - dir[1] * w, base[1] + dir[0] * w], [base[0] + dir[1] * w, base[1] - dir[0] * w]];
        reach = length > a.head_px ? length - h : null;
      }
      return { start: start, dir: dir, reach: reach, head: head };
    });
    function strokeStyle(style, width, colour, alpha) {
      ctx.strokeStyle = colour;
      ctx.lineWidth = width;
      ctx.globalAlpha = alpha;
    }
    function drawPiece(g, k) {
      const glyph = glyphs[g], shaft = shafts[g], st = glyph.style;
      const p = glyph.shape.pieces[k];
      const a = toPage([p[4], p[5], p[6]]), b = toPage([p[7], p[8], p[9]]);
      glyphsPainted.push({ layer: glyph.layer, id: glyph.id, part: "piece", piece: k, page: [a, b], after: painted.length });
      if (shaft.reach !== null) {
        const along = (q) => (q[0] - shaft.start[0]) * shaft.dir[0] + (q[1] - shaft.start[1]) * shaft.dir[1];
        const sa = along(a), sb = along(b);
        const hi = Math.min(sb, shaft.reach);
        if (sb > sa && hi > sa) {
          const t = (hi - sa) / (sb - sa);
          const q = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
          ctx.setLineDash([]);
          if (st.inked) {
            strokeStyle(st, st.width + 2.4, S.panel, 0.85);
            path([a, q], false);
            ctx.stroke();
          }
          strokeStyle(st, st.width, st.color, st.opacity);
          ctx.setLineDash(st.dash);
          path([a, q], false);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.globalAlpha = 1;
        }
      }
      if (k === glyph.shape.pieces.length - 1 && shaft.head) {
        path(shaft.head, true);
        ctx.globalAlpha = st.opacity;
        ctx.fillStyle = st.color;
        ctx.fill();
        if (st.inked) {
          strokeStyle(st, 1.2, S.panel, 0.85);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
        glyphsPainted.push({ layer: glyph.layer, id: glyph.id, part: "head", page: shaft.head, after: painted.length });
      }
    }
    function drawMark(g) {
      const glyph = glyphs[g], st = glyph.style;
      const p = toPage(glyph.shape.at);
      ctx.save();
      ctx.translate(p[0], p[1]);
      const shape = new Path2D(glyph.shape.d);
      ctx.globalAlpha = st.opacity;
      if (glyph.shape.filled) {
        ctx.fillStyle = st.color;
        ctx.fill(shape);
      } else {
        ctx.strokeStyle = st.color;
        ctx.lineWidth = st.width;
        ctx.stroke(shape);
      }
      ctx.restore();
      glyphsPainted.push({ layer: glyph.layer, id: glyph.id, part: "mark", page: [p], after: painted.length });
    }
    function extended(b, h) {
      const lo = Math.min(...b), hi = Math.max(...b);
      return [[-h, Math.max(lo, -h)]].concat(bounds(b), [[Math.min(hi, h), h]]);
    }
    F.surfaces.forEach((s, index) => {
      const at = new Map();
      for (const c of s.cells) {
        at.set(c[0] + "," + c[1], c);
      }
      const nx = s.xb.length - 1, ny = s.yb.length - 1;
      const eye = v.eye;
      const columns = axisOrder(extended(s.xb, half[0]), v.toward[0], eye === null ? null : eye[0]);
      const rows = axisOrder(extended(s.yb, half[1]), v.toward[1], eye === null ? null : eye[1]);
      const rankC = [], rankR = [];
      columns.forEach((c, k) => (rankC[c] = k));
      rows.forEach((r, k) => (rankR[r] = k));
      const piecesAt = new Map(), marksAt = new Map();
      glyphs.forEach((g, n) => {
        if (g.surface !== index) {
          return;
        }
        if (g.shape.kind === "arrow") {
          if (shafts[n] === null) {
            return;
          }
          g.shape.pieces.forEach((p, k) => {
            const key = p[0] + "," + p[1];
            if (!piecesAt.has(key)) {
              piecesAt.set(key, []);
            }
            piecesAt.get(key).push([n, k]);
          });
        } else {
          let last = null;
          const [vi, vj] = g.shape.vertex;
          for (let i = Math.max(vi - 1, 0); i <= Math.min(vi, nx - 1); i++) {
            for (let j = Math.max(vj - 1, 0); j <= Math.min(vj, ny - 1); j++) {
              const key = [i + 1, j + 1];
              if (last === null || rankC[key[0]] > rankC[last[0]] ||
                  (rankC[key[0]] === rankC[last[0]] && rankR[key[1]] > rankR[last[1]])) {
                last = key;
              }
            }
          }
          if (last !== null) {
            const key = last[0] + "," + last[1];
            if (!marksAt.has(key)) {
              marksAt.set(key, []);
            }
            marksAt.get(key).push(n);
          }
        }
      });
      const emit = (key, keep) => {
        for (const [n, k] of piecesAt.get(key) || []) {
          const p = glyphs[n].shape.pieces[k];
          if (keep(p[2], p[3])) {
            drawPiece(n, k);
          }
        }
      };
      for (const ci of columns) {
        for (const rj of rows) {
          const key = ci + "," + rj;
          const real = ci >= 1 && ci <= nx && rj >= 1 && rj <= ny;
          const c = real ? at.get(ci - 1 + "," + (rj - 1)) : undefined;
          if (!c) {
            // A hole, or the box beyond the grid: its pieces, in their place.
            emit(key, () => true);
            continue;
          }
          const i = c[0], j = c[1];
          const quad = c[3];
          for (const slot of cellOrder(quad, v)) {
            const tri = slot === 4 ? 0 : 1;
            const t = c[slot];
            if (t === null) {
              emit(key, (tr) => tr === tri);
              continue;
            }
            // [top colour, underside colour, normal, points].
            const points = [];
            for (let m = 5; m + 2 < t.length; m += 3) {
              points.push([t[m], t[m + 1], t[m + 2]]);
            }
            const top = seesSide(v, [t[2], t[3], t[4]], points[0]);
            const hiddenSide = top ? -1 : 1;
            emit(key, (tr, side) => tr === tri && side === hiddenSide);
            const colour = top ? t[0] : t[1];
            const onPage = points.map(toPage);
            path(onPage, true);
            ctx.fillStyle = colour;
            ctx.fill();
            ctx.strokeStyle = colour;
            ctx.lineWidth = 0.5;
            ctx.stroke();
            painted.push({
              layer: s.layer,
              cell: [i, j],
              tri: slot === 4 ? "lower" : "upper",
              side: top ? "top" : "under",
              fill: colour,
              plane: points.map((p) => plane(p).slice(0, 2)),
              page: onPage,
            });
            if (!top && P.two_sided) {
              underside.push(s.name);
            }
            emit(key, (tr, side) => tr === tri && side !== hiddenSide);
          }
          emit(key, (tr) => tr === -1);
          if (P.mesh_lines && !c[2]) {
            const corners = [0, 1, 2, 3].map((n) => [quad[3 * n], quad[3 * n + 1], quad[3 * n + 2]]);
            path(corners.map(toPage), true);
            ctx.globalAlpha = 0.5;
            ctx.strokeStyle = S.axis;
            ctx.lineWidth = 0.4;
            ctx.stroke();
            ctx.globalAlpha = 1;
          }
          for (const n of marksAt.get(key) || []) {
            drawMark(n);
          }
        }
      }
    });

    // The axes on the box's outline: x and y on their lowest edge, z on its leftmost.
    const back = (k, sign) => {
      const normal = [0, 0, 0];
      normal[k] = sign;
      const centre = [0, 0, 0];
      centre[k] = sign * half[k];
      return backFacing(v, normal, centre);
    };
    const middle = toPage([0, 0, 0]);
    const ascent = (size) => S.ascent * size;
    for (let k = 0; k < 3; k++) {
      const [a, b] = k === 0 ? [1, 2] : k === 1 ? [0, 2] : [0, 1];
      const edge = (sa, sb, t) => {
        const p = [0, 0, 0];
        p[k] = t;
        p[a] = sa * half[a];
        p[b] = sb * half[b];
        return p;
      };
      const all = [[-1, -1], [1, -1], [-1, 1], [1, 1]];
      const outline = all.filter(([sa, sb]) => back(a, sa) !== back(b, sb));
      const candidates = outline.length ? outline : all;
      const score = ([sa, sb]) => {
        const mid = toPage(edge(sa, sb, 0));
        return k === 2 ? -mid[0] : mid[1];
      };
      let best = candidates[0];
      for (const c of candidates.slice(1)) {
        if (score(c) > score(best)) {
          best = c;
        }
      }
      const point = (t) => edge(best[0], best[1], t);
      ctx.strokeStyle = S.axis;
      ctx.lineWidth = S.axis_width;
      path([toPage(point(-half[k])), toPage(point(half[k]))], false);
      ctx.stroke();
      const to = toPage(point(0));
      const dx = to[0] - middle[0], dy = to[1] - middle[1];
      const n = Math.hypot(dx, dy);
      const dir = n > 0 ? [dx / n, dy / n] : [0, 1];
      const anchor = dir[0] > 0.35 ? "left" : dir[0] < -0.35 ? "right" : "center";
      const lift = (size) => ascent(size) * 0.5 * (1 + dir[1]);
      for (const [t, text] of F.ticks[k]) {
        const p = toPage(point(t));
        path([p, [p[0] + 4 * dir[0], p[1] + 4 * dir[1]]], false);
        ctx.stroke();
        label(p[0] + 9 * dir[0], p[1] + 9 * dir[1] + lift(S.tick), text, S.tick, anchor);
      }
      if (k < 2) {
        const reach = 2.2 * S.tick + 12;
        label(
          to[0] + reach * dir[0],
          to[1] + reach * dir[1] + lift(S.axis_title),
          F.titles[k],
          S.axis_title,
          anchor
        );
      }
    }
    const pageCorners = boxCorners(half).map(toPage);
    const highest = Math.min(...pageCorners.map((c) => c[1]));
    const zLeft = Math.min(...pageCorners.map((c) => c[0]));
    ctx.font = font(S.axis_title);
    const halfWidth = 0.5 * ctx.measureText(F.titles[2]).width;
    const lo = halfWidth, hi = width - halfWidth;
    label(
      lo <= hi ? Math.min(Math.max(zLeft + halfWidth, lo), hi) : 0.5 * width,
      highest - 0.8 * S.axis_title,
      F.titles[2],
      S.axis_title,
      "center"
    );
    // What this camera sees of the underside, in the renderer's words.
    const note = byId("mantra-underside");
    if (note) {
      const drawn = new Map();
      painted.forEach((p) => drawn.set(p.layer, (drawn.get(p.layer) || 0) + 1));
      const lines = F.surfaces
        .map((s) => [s.name, underside.filter((n) => n === s.name).length, drawn.get(s.layer) || 0])
        .filter(([, n]) => n > 0)
        .map(([name, n, total]) =>
          name + ": " + n + " of " + total +
          " triangles show the surface's underside, drawn darker than the colour scale");
      note.textContent = lines.join("; ");
      note.hidden = lines.length === 0;
    }
  }

  // The frame's own words: legend, ticker, notes.
  function show(k) {
    state.frame = k;
    const F = P.frames[k];
    const legend = byId("mantra-legend");
    if (legend) {
      legend.innerHTML = F.legend ? F.legend.replace(/^<\?xml[^>]*>\s*/, "") : "";
    }
    const notes = byId("mantra-notes");
    if (notes) {
      notes.textContent = "";
      F.notes.forEach((n) => {
        const item = document.createElement("li");
        item.textContent = n;
        notes.appendChild(item);
      });
    }
    const ticker = byId("mantra-ticker");
    if (ticker) {
      ticker.textContent = F.ticker || "";
    }
    const scrub = byId("mantra-scrub");
    if (scrub) {
      scrub.value = String(k);
      scrub.setAttribute("aria-valuetext", F.ticker || "");
    }
    canvas.setAttribute(
      "aria-label",
      P.title + (F.ticker ? ", " + F.ticker : "") + ": the arrow keys turn the camera, R resets it"
    );
    paint();
  }

  function syncCamera() {
    const az = byId("mantra-azimuth"), el = byId("mantra-elevation");
    if (az) az.value = String(Math.round(state.camera.azimuth_deg));
    if (el) el.value = String(Math.round(state.camera.elevation_deg));
  }
  function setCamera(c) {
    const wrap = (a) => ((((a + 180) % 360) + 360) % 360) - 180;
    state.camera.azimuth_deg = wrap(c.azimuth_deg);
    state.camera.elevation_deg = Math.max(-90, Math.min(90, c.elevation_deg));
    syncCamera();
    paint();
  }
  // Straight down, x to the right and y up, as the top-down view is drawn; the frame, roll and
  // projection are kept.
  function cameraAbove() {
    setCamera({ azimuth_deg: -90, elevation_deg: 90 });
  }
  function resetCamera() {
    state.camera = copy(P.camera);
    syncCamera();
    paint();
  }

  const frames = P.frames.length;
  const loop = byId("mantra-loop");
  const speed = byId("mantra-speed");
  const play = byId("mantra-play");
  function pause() {
    if (state.timer !== null) {
      clearTimeout(state.timer);
      state.timer = null;
    }
    state.playing = false;
    if (play) {
      play.textContent = "Play";
      play.setAttribute("aria-pressed", "false");
    }
  }
  function step(by) {
    let k = state.frame + by;
    if (k >= frames || k < 0) {
      if (!(loop && loop.checked)) {
        return false;
      }
      k = (k + frames) % frames;
    }
    show(k);
    return true;
  }
  function tick() {
    const interval = P.frame_axis.interval_ms / Number(speed ? speed.value : 1);
    state.timer = setTimeout(() => {
      state.timer = null;
      if (step(1)) {
        tick();
      } else {
        pause();
      }
    }, interval);
  }
  function togglePlay() {
    if (frames < 2) {
      return;
    }
    // Reduced motion: no frame changes by itself; play shows the next frame.
    if (reducedMotion) {
      if (!step(1)) {
        show(0);
      }
      return;
    }
    if (state.playing) {
      pause();
      return;
    }
    if (state.frame === frames - 1 && !(loop && loop.checked)) {
      show(0);
    }
    state.playing = true;
    play.textContent = "Pause";
    play.setAttribute("aria-pressed", "true");
    tick();
  }
  if (play) {
    play.addEventListener("click", togglePlay);
    byId("mantra-prev").addEventListener("click", () => { pause(); step(-1); });
    byId("mantra-next").addEventListener("click", () => { pause(); step(1); });
    byId("mantra-scrub").addEventListener("input", (e) => { pause(); show(Number(e.target.value)); });
  }
  byId("mantra-reset").addEventListener("click", resetCamera);
  byId("mantra-above").addEventListener("click", cameraAbove);
  byId("mantra-azimuth").addEventListener("input", (e) =>
    setCamera(Object.assign(copy(state.camera), { azimuth_deg: Number(e.target.value) })));
  byId("mantra-elevation").addEventListener("input", (e) =>
    setCamera(Object.assign(copy(state.camera), { elevation_deg: Number(e.target.value) })));

  // Dragging turns the camera; keys act only while the scene has focus.
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => {
    drag = [e.clientX, e.clientY];
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (drag === null) {
      return;
    }
    const [x, y] = drag;
    drag = [e.clientX, e.clientY];
    setCamera({
      azimuth_deg: state.camera.azimuth_deg - 0.5 * (e.clientX - x),
      elevation_deg: state.camera.elevation_deg + 0.5 * (e.clientY - y),
    });
  });
  canvas.addEventListener("pointerup", () => { drag = null; });
  canvas.addEventListener("keydown", (e) => {
    const c = state.camera;
    const turn = {
      ArrowLeft: [-5, 0], ArrowRight: [5, 0], ArrowUp: [0, 5], ArrowDown: [0, -5],
    }[e.key];
    if (turn) {
      setCamera({ azimuth_deg: c.azimuth_deg + turn[0], elevation_deg: c.elevation_deg + turn[1] });
    } else if (e.key === "r" || e.key === "R") {
      resetCamera();
    } else if (e.key === " " || e.key === "k") {
      togglePlay();
    } else if (e.key === "," || e.key === ".") {
      pause();
      step(e.key === "," ? -1 : 1);
    } else {
      return;
    }
    e.preventDefault();
  });

  // For tests: what is shown, where every painted triangle went, and every lifted glyph's part with
  // the number of triangles painted before it.
  window.mantraViewer = {
    state: () => ({
      frame: state.frame,
      frameId: P.frames[state.frame].id,
      playing: state.playing,
      camera: copy(state.camera),
      reducedMotion: reducedMotion,
    }),
    painted: () => painted.slice(),
    glyphs: () => glyphsPainted.slice(),
    setCamera: setCamera,
    showFrame: show,
  };

  section.hidden = false;
  const poster = byId("mantra-poster");
  if (poster) {
    poster.hidden = true;
  }
  syncCamera();
  show(state.frame);
})();
