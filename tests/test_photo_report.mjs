import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";
import { detectDlib68FromImage, MEDIAPIPE_TO_DLIB_68 } from "../assets/js/photo-warp.mjs";
import { metricText, screenSummary } from "../assets/js/photo-report.mjs";

function frame() {
  return {
    faceLandmarks: [Array.from({ length: 478 }, (_, i) => ({ x: i / 500, y: i / 600, z: .1 }))],
    facialTransformationMatrixes: [{ rows: 4, columns: 4, data: [1,0,0,0,0,1,0,0,0,0,1,0,2,3,-20,1] }],
    faceBlendshapes: [{ categories: ["jawOpen", "mouthPucker", "mouthSmileLeft", "mouthSmileRight",
      "eyeBlinkLeft", "eyeBlinkRight", "extra"].map((categoryName) => ({ categoryName, score: .1 })) }],
  };
}

const canvas = { width: 1200, height: 600 };
const detect = (result) => detectDlib68FromImage({ detect: () => result }, canvas);

test("one oriented, aspect-correct mesh drives both photo routes", async () => {
  const source = frame();
  const { capture, landmarks } = await detect(source);
  assert.equal(capture.points.length, 478);
  assert.deepEqual(capture.points[250], [600, 250]);
  assert.deepEqual(landmarks, MEDIAPIPE_TO_DLIB_68.map(i => capture.points[i]));
  assert.equal(capture.in_frame, true);
  assert.equal(Object.keys(capture.expression).length, 6);
  assert.equal(capture.transform[14], -20);
  source.faceLandmarks[0][477].x = -0.01;
  assert.equal((await detect(source)).capture.in_frame, false);
  source.faceLandmarks[0][477].x = Number.MAX_VALUE;
  await assert.rejects(detect(source), /finite/);
});

test("missing iris, depth or ambiguous movement outputs cannot silently pass", async () => {
  const source = frame();
  const mesh = source.faceLandmarks[0];
  await assert.rejects(detect({ faceLandmarks: [mesh.slice(0, 468)] }), /478/);
  const unknown = (await detect({ faceLandmarks: [mesh] })).capture;
  assert.equal(unknown.expression, null);
  assert.equal(unknown.transform, null);
  source.faceBlendshapes[0].categories.push({ categoryName: "jawOpen", score: 0 });
  assert.equal((await detect(source)).capture.expression, null);
  mesh[474].z = NaN;
  await assert.rejects(detect(source), /478/);
});

test("degrees, percentages, true zero and missing values have distinct displays", () => {
  const display = (value, unit) => metricText({ status: "measured", value, unit });
  assert.equal(display(0, "degrees"), "0.00°");
  assert.equal(display(-2.5, "degrees"), "-2.50°");
  assert.equal(display(2.5, "% of cheek span"), "2.50%");
  assert.equal(display(.42, "ratio"), "0.420");
  assert.equal(display(null, "ratio"), "Unavailable");
  assert.match(screenSummary({ status: "retake", screening: {
    estimated_degrees: null, reasons: ["Try again."], expression_screen: "unavailable",
  } }), /Retake.*unavailable.*Try again/);
});

test("a removed or superseded photo cannot reappear after model loading", async () => {
  let finish;
  const model = new Promise(resolve => { finish = resolve; });
  const context = vm.createContext({
    URL, document: { baseURI: "https://example.test/" },
    window: { addEventListener() {}, setTimeout: (fn) => fn() },
  });
  vm.runInContext(readFileSync(new URL("../assets/js/app.js", import.meta.url), "utf8"), context);
  const ui = vm.runInContext("ui", context);
  const state = vm.runInContext("state", context);
  for (const name of ["analyzePhotoButton", "captureFeedback", "photoAnalysisStatus",
    "photoWarpState", "photoWarpCaption", "analyzeButton", "liveRegion"]) ui[name] = {};
  let detections = 0;
  Object.assign(state, { runtimeReady: true, photoObjectUrl: "blob:test", photoInputImage: {},
    photoWarpModule: {
      createOrientedImageCanvas: () => canvas, loadLocalFaceLandmarker: () => model,
      detectDlib68FromImage() { detections++; },
    },
  });
  const waiting = context.analyzePhotoLocally();
  await new Promise(resolve => setImmediate(resolve));
  state.photoObjectUrl = null;
  context.invalidatePhotoDerivedState("Removed");
  finish({});
  await waiting;
  assert.equal(detections, 0);
  assert.equal(state.photoReport, null);
  assert.equal(ui.photoWarpCaption.textContent, "Removed");
  assert.equal(state.photoWarpBusy, false);
});

test("all dynamic controls exist once in the static page", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  for (const file of ["app.js", "photo-report.mjs", "recommendations.mjs"]) {
    const source = readFileSync(new URL(`../assets/js/${file}`, import.meta.url), "utf8");
    for (const [, id] of source.matchAll(/(?:byId|getElement)\("([a-z0-9-]+)"\)/g)) {
      assert.equal(html.split(`id="${id}"`).length, 2, id);
    }
  }
});
