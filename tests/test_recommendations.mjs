import assert from "node:assert/strict";
import test from "node:test";
import { cheekLuma } from "../assets/js/photo-warp.mjs";
import { comparisonText } from "../assets/js/recommendations.mjs";

function samples(left, right) {
  const points = [];
  points[234] = [10, 70];
  points[454] = [110, 70];
  points[50] = [30, 60];
  points[280] = [90, 60];
  const reads = [];
  const canvas = {
    width: 120, height: 120,
    getContext: () => ({
      getImageData(x, y, w, h) {
        reads.push([x, y, w, h]);
        const rgba = x < 60 ? left : right;
        return { data: new Uint8ClampedArray(Array(w * h).fill(rgba).flat()) };
      },
    }),
  };
  return { canvas, points, reads };
}

test("only small image-ordered luma patches are read from the oriented canvas", () => {
  const { canvas, points, reads } = samples([200, 0, 0, 255], [80, 80, 80, 255]);
  [points[50], points[280]] = [points[280], points[50]];
  const [left, right] = cheekLuma(canvas, points);
  assert.ok(Math.abs(left - 42.52) < 1e-8 && Math.abs(right - 80) < 1e-8);
  assert.deepEqual(reads, [[26, 56, 9, 9], [86, 56, 9, 9]]);
});

test("clipping, transparency, low resolution and unavailable pixels give no lighting score", () => {
  for (const rgba of [[255, 255, 255, 255], [0, 0, 0, 255], [135, 50, 115, 120]]) {
    const { canvas, points } = samples([60, 50, 50, 255], rgba);
    assert.equal(cheekLuma(canvas, points), null);
  }
  const { canvas, points, reads } = samples();
  points[50] = [1, 2];
  assert.equal(cheekLuma(canvas, points), null);
  points[454] = [55, 70];
  assert.equal(cheekLuma(canvas, points), null);
  assert.equal(reads.length, 0);
  canvas.getContext = () => { throw new Error("read blocked"); };
  assert.equal(cheekLuma(canvas, points), null);
});

test("pinning distinguishes a zero score, incomplete capture and unrelated style goals", () => {
  const saved = { score: 0, goal: "Eyes", rating: 8 };
  assert.equal(comparisonText(null, saved), "");
  const text = comparisonText(saved, { ...saved, score: 62, rating: 6 });
  assert.match(text, /\+62 points/);
  assert.match(text, /-2 on your scale/);
  assert.match(comparisonText(saved, { ...saved, rating: null }), /rate this look/);
  const other = comparisonText(saved, { score: null, goal: "Jaw", rating: 9 });
  assert.match(other, /unavailable/);
  assert.match(other, /same goal/);
  assert.doesNotMatch(other, /on your scale/);
});
