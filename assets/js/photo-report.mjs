/** Local photo report. Export measurements and guidance without raw captures. */
import { createPlanUI } from "./recommendations.mjs";
import { createOrientedImageCanvas } from "./photo-warp.mjs";

const byId = (id) => document.getElementById(id);
const cyan = "#59efff";
const gold = "#ffca5d";

export function screenSummary({ status, screening }) {
  const pose = screening.estimated_degrees;
  const label = { screened: "Capture checks passed", retake: "Retake recommended", exploratory: "Exploratory only" };
  const angles = pose ? Object.entries(pose).map(([key, value]) =>
    `${key} ${value.toFixed(2)}°`).join(" · ") : "unavailable";
  return [
    label[status] + ".",
    `Estimated pose — ${angles}.`,
    `Expression screen — ${screening.expression_screen}.`,
    screening.distance_self_reported ? "Distance confirmed by you." : "",
    ...screening.reasons,
  ].filter(Boolean).join(" ");
}

export function metricText(metric) {
  if (metric.status !== "measured" || !Number.isFinite(metric.value)) return "Unavailable";
  if (metric.unit === "degrees") return `${metric.value.toFixed(2)}°`;
  if (metric.unit.startsWith("%")) return `${metric.value.toFixed(2)}%`;
  return metric.value.toFixed(3);
}

function paintPhoto(canvas, source, points = null) {
  // Crop only the drawing. Keep all measurements in original pixel space.
  const bounds = (axis, limit) => {
    if (!points) return [0, limit];
    const coords = points.map((p) => p[axis]);
    const low = Math.min(...coords), high = Math.max(...coords);
    const pad = 0.2 * (high - low);
    const start = Math.max(0, Math.floor(low - pad)), end = Math.min(limit, Math.ceil(high + pad));
    return end - start >= 32 ? [start, end - start] : [0, limit];
  };
  const [left, width] = bounds(0, source.width), [top, height] = bounds(1, source.height);
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  ctx.translate(-left, -top);
  ctx.drawImage(source, 0, 0);
  ctx.lineWidth = Math.max(0.8, canvas.width / 260);
  ctx.shadowBlur = 4;
  ctx.shadowColor = "#000";
  return ctx;
}

function segment(ctx, start, end, color) {
  ctx.strokeStyle = color;
  ctx.beginPath();
  ctx.moveTo(...start);
  ctx.lineTo(...end);
  ctx.stroke();
}

function dot(ctx, point, color, radius = 1.65) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(...point, ctx.lineWidth * radius, 0, Math.PI * 2);
  ctx.fill();
}

function showSpans(canvas, source, points, metric) {
  const ctx = paintPhoto(canvas, source, points);
  const [a, b, c, d] = metric.landmark_indices.map((i) => points[i]);
  if (metric.key === "mirror_rms_pct") {
    for (const point of points.slice(0, 468)) dot(ctx, point, cyan, 0.56);
    segment(ctx, a, b, gold);
  } else if (metric.key === "midface_to_ipd") {
    const lip = [(c[0] + d[0]) / 2, (c[1] + d[1]) / 2];
    const x = b[0] - a[0], y = b[1] - a[1];
    const t = ((lip[0] - a[0]) * x + (lip[1] - a[1]) * y) / (x * x + y * y);
    segment(ctx, a, b, gold);
    if (Number.isFinite(t)) segment(ctx, lip, [a[0] + t * x, a[1] + t * y], cyan);
    dot(ctx, lip, cyan);
  } else {
    // Angles have a shared lateral endpoint. Ratios have two independent spans.
    segment(ctx, d ? c : b, d || c, gold);
    segment(ctx, a, b, cyan);
    for (const point of [a, b]) dot(ctx, point, cyan);
    for (const point of d ? [c, d] : [c]) dot(ctx, point, gold);
  }
}

const TRACES = {
  thirds_nasion: ["centre of the hairline", "nasal root", "base of the nose", "bottom of the chin"],
  thirds_glabella: ["centre of the hairline", "brow prominence", "base of the nose", "bottom of the chin"],
  profile_angle: ["upper end of the rear jaw outline", "jaw corner", "bottom of the chin"],
};

function setupTracing(call, getImage) {
  const canvas = byId("trace-canvas"), mode = byId("trace-mode"), step = byId("trace-step");
  const undo = byId("trace-undo"), clear = byId("trace-clear"), save = byId("trace-download");
  let image = null, marks = [], cursor = null, result = null;

  function update() {
    result = null;
    save.disabled = true;
    undo.disabled = !marks.length;
    clear.disabled = !image;
    canvas.hidden = !image;
    if (!image) {
      canvas.width = canvas.height = 0;
      step.textContent = "Choose an image above, then select Use current photo.";
      return;
    }
    const ctx = paintPhoto(canvas, image);
    const labels = TRACES[mode.value];
    marks.forEach((point, i) => {
      if (mode.value !== "profile_angle") segment(ctx, [0, point[1]], [image.width, point[1]], cyan);
      else if (i > 0) segment(ctx, marks[i - 1], point, cyan);
      dot(ctx, point, gold);
    });
    if (marks.length < labels.length) {
      step.textContent = `Mark ${marks.length + 1} of ${labels.length} · ${labels[marks.length]}.`;
      if (cursor) {
        const [x, y] = cursor;
        const s = ctx.lineWidth * 6;
        segment(ctx, [x - s, y], [x + s, y], gold);
        segment(ctx, [x, y - s], [x, y + s], gold);
      }
      return;
    }
    try {
      result = call("trace_json", JSON.stringify({ mode: mode.value, marks }));
      const values = result.values;
      step.textContent = "angle_deg" in values
        ? `Projected jaw contour ${values.angle_deg.toFixed(1)}°. This trace cannot locate skeletal Articulare or Gonion.`
        : Object.entries(values).map(([key, value]) => `${key} ${(100 * value).toFixed(1)}%`).join(" · ")
          + ". Equal thirds would each occupy 33.3% of the marked height.";
      save.disabled = false;
    } catch (error) {
      step.textContent = error.message + " Undo to adjust a mark.";
    }
  }

  function clearTrace() {
    image = cursor = null;
    marks = [];
    update();
  }

  byId("trace-start").addEventListener("click", () => {
    clearTrace();
    const [input, rotation] = getImage();
    if (!input) return;
    image = createOrientedImageCanvas(input, rotation);
    update();
  });
  mode.addEventListener("change", () => { marks = []; cursor = null; update(); });
  clear.addEventListener("click", clearTrace);
  undo.addEventListener("click", () => { marks.pop(); update(); });
  canvas.addEventListener("click", (event) => {
    if (!image || marks.length >= TRACES[mode.value].length) return;
    const box = canvas.getBoundingClientRect();
    marks.push([(event.clientX - box.left) * canvas.width / box.width,
      (event.clientY - box.top) * canvas.height / box.height]);
    cursor = null;
    update();
  });
  canvas.addEventListener("keydown", (event) => {
    if (!image || marks.length >= TRACES[mode.value].length) return;
    const delta = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] };
    if (!Object.hasOwn(delta, event.key) && event.key !== "Enter") return;
    event.preventDefault();
    cursor ??= [image.width / 2, image.height / 2];
    if (event.key === "Enter") marks.push([...cursor]);
    else cursor = cursor.map((coord, i) => Math.min(i ? image.height : image.width,
      Math.max(0, coord + delta[event.key][i] * (event.shiftKey ? 10 : 1))));
    update();
  });
  save.addEventListener("click", () => {
    if (!result) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }));
    link.download = "manual-tracing.json";
    link.click();
    URL.revokeObjectURL(link.href);
  });
  return clearTrace;
}

export function createReportUI({ call, getImage, exportAnalysis, choosePhoto }) {
  const panel = byId("dense-panel"), canvas = byId("dense-canvas"), list = byId("dense-metrics");
  const input = byId("reference-file"), results = byId("reference-results");
  let active = null, revision = 0;
  const plan = createPlanUI(choosePhoto, (key) => {
    const index = active.report.metrics.findIndex((metric) => metric.key === key);
    const button = list.children[index];
    if (!button) return;
    button.click();
    button.focus({ preventScroll: true });
    canvas.scrollIntoView({ block: "center" });
  });

  function showComparisons() {
    results.replaceChildren();
    const groups = active.report.reference_comparisons;
    if (groups.length === 0) {
      results.textContent = input.disabled ? "Retake the photo to enable comparisons." : "No cohort loaded.";
      return;
    }
    const labels = new Map(active.report.metrics.map((m) => [m.key, m.label]));
    for (const group of groups) {
      const heading = document.createElement("h3");
      heading.textContent = `${group.label} · n = ${group.n} · ${group.source}`;
      const details = document.createElement("p");
      details.textContent = group.mahalanobis === null ? "No covariance supplied. Distance unavailable."
        : `Mahalanobis distance ${group.mahalanobis.toFixed(3)}`;
      results.append(heading, details);
      for (const [key, z] of Object.entries(group.z_scores)) {
        const line = document.createElement("p");
        const band = Math.abs(z) < 1 ? "within 1 SD" : Math.abs(z) < 2 ? "1 to under 2 SD" : "2 SD or more";
        line.textContent = `${labels.get(key)} · z = ${z.toFixed(3)} · ${band} from the cohort mean`;
        results.append(line);
      }
    }
    const note = document.createElement("p");
    note.textContent = "User-supplied reference. Deviation measures distance from a mean. It cannot establish desirability, diagnosis or group membership.";
    results.append(note);
  }

  function clearReference() {
    revision++;
    input.value = "";
    if (!active) return;
    active.report.reference_comparisons = [];
    showComparisons();
  }

  byId("reference-clear").addEventListener("click", clearReference);
  byId("dense-export").addEventListener("click", exportAnalysis);
  input.addEventListener("change", async () => {
    const [file] = input.files;
    if (!active || !file || input.disabled) return;
    clearReference();
    const request = revision;
    try {
      if (file.size > 65536) throw new Error("Use a reference JSON file of 64 KiB or less.");
      const text = await file.text();
      if (request !== revision) return;
      const reply = call("compare_references_json", JSON.stringify(active.report), text);
      active.report.reference_comparisons = reply.comparisons;
      showComparisons();
    } catch (error) {
      if (request === revision) results.textContent = error.message;
    }
  });

  function reset() {
    revision++;
    active = null;
    plan.reset();
    panel.hidden = true;
    input.value = "";
    canvas.width = canvas.height = 0;
    list.replaceChildren();
    results.replaceChildren();
    byId("dense-screen").textContent = "";
    byId("dense-description").textContent = "";
  }

  function render(snapshot, source) {
    reset();
    active = snapshot;
    const { report, points } = snapshot;
    plan.render(report.recommendations);
    panel.hidden = false;
    input.disabled = !report.screening.passed;
    byId("dense-screen").textContent = screenSummary(report);
    byId("dense-screen").dataset.status = report.status;
    for (const metric of report.metrics) {
      const button = document.createElement("button");
      button.type = "button";
      const value = document.createElement("strong");
      value.textContent = metricText(metric);
      button.append(metric.label, value);
      button.addEventListener("click", () => {
        for (const item of list.children) item.setAttribute("aria-pressed", String(item === button));
        showSpans(canvas, source, points, metric);
        byId("dense-description").textContent = [
          metric.definition, metric.reason,
          metric.key === "mirror_rms_pct" ? "Mesh 0–467 · width 234–454" : "Mesh " + metric.landmark_indices.join(" · "),
        ].filter(Boolean).join(" ");
      });
      list.append(button);
    }
    list.firstElementChild?.click();
    showComparisons();
  }

  return {
    reset, render, screenSummary, clearTrace: setupTracing(call, getImage),
    clearRetake: plan.clearRetake, showRetake: plan.showRetake, forgetPlan: plan.forget,
  };
}
