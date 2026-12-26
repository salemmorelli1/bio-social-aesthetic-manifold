"""Opt-in rendering and privacy check of the built AME static preview."""

import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.environ.get("MANIFOLD_BROWSER_TESTS") != "1", reason="Opt-in installed Edge verification")
def test_built_preview_renders_local_capture_without_starting_detection():
    from playwright.sync_api import sync_playwright

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    assert (ROOT / "out/index.html").is_file(), "Run npm run build first."
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(ROOT / "out")))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as playwright:
            executable = os.environ.get("MANIFOLD_BROWSER_EXECUTABLE")
            options = ({"executable_path": executable} if executable
                       else {"channel": os.environ.get("MANIFOLD_TEST_BROWSER", "msedge")})
            browser = playwright.chromium.launch(**options)
            try:
                context = browser.new_context(viewport={"width": 1365, "height": 1000})
                external = []
                errors = []

                def guard(route):
                    if urlsplit(route.request.url).hostname == "127.0.0.1":
                        route.continue_()
                    else:
                        external.append(route.request.url)
                        route.abort()

                context.route("**/*", guard)
                page = context.new_page()
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(f"http://127.0.0.1:{server.server_port}/", wait_until="networkidle")
                if os.environ.get("MANIFOLD_SCREENSHOT"):
                    destination = Path(os.environ["MANIFOLD_SCREENSHOT"])
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(destination), full_page=True)
                assert page.get_by_role("button", name="Start camera").is_enabled()
                assert page.get_by_label("Upload a JPEG, PNG, or WebP facial photo").is_enabled()
                assert "research preview" in page.locator(".brand").inner_text().casefold()
                assert "awaiting input" in page.locator(".stage-caption").inner_text().casefold()
                geometry = page.locator(".sr-only").evaluate(
                    "node=>({width:node.getBoundingClientRect().width,position:getComputedStyle(node).position})"
                )
                assert geometry["width"] <= 1 and geometry["position"] == "absolute"
                columns = page.locator(".content-grid").evaluate(
                    "node=>getComputedStyle(node).gridTemplateColumns.split(' ').length"
                )
                assert columns == 2
                assert external == [], "Capture/model downloads must wait for an explicit user action."
                assert errors == []
            finally:
                browser.close()
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.skipif(os.environ.get("MANIFOLD_BROWSER_TESTS") != "1", reason="Opt-in installed Edge verification")
def test_pages_recommendations_with_offline_python_fixture():
    """Check the real report module with deterministic, non-photographic inputs."""
    from playwright.sync_api import sync_playwright
    from tests.test_recommendations import assess, photo

    def local_files(route):
        path = urlsplit(route.request.url).path
        if path in ("/index.html", "/assets/css/main.css"):
            route.fulfill(path=str(ROOT / path[1:]))
        elif path in ("/assets/js/photo-report.mjs", "/assets/js/recommendations.mjs", "/assets/js/photo-warp.mjs"):
            route.fulfill(path=str(ROOT / path[1:]), content_type="text/javascript")
        else:
            # Skip the startup scripts and all runtime downloads in this component test.
            route.abort()

    with sync_playwright() as playwright:
        executable = os.environ.get("MANIFOLD_BROWSER_EXECUTABLE")
        options = ({"executable_path": executable} if executable
                   else {"channel": os.environ.get("MANIFOLD_TEST_BROWSER", "msedge")})
        browser = playwright.chromium.launch(**options)
        try:
            page = browser.new_page(viewport={"width": 375, "height": 830}, reduced_motion="reduce")
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.route("**/*", local_files)
            page.goto("http://127.0.0.1/index.html")
            page.evaluate("""async () => {
                document.getElementById('runtime-modal').remove();
                document.getElementById('photo-workspace').hidden = true;
                document.getElementById('assessment-view').hidden = false;
                const {createReportUI} = await import('./assets/js/photo-report.mjs');
                window.reportUI = createReportUI({choosePhoto() {}, exportAnalysis() {}});
                const source = document.createElement('canvas');
                source.width = source.height = 1000;
                window.show = snapshot => reportUI.render(snapshot, source);
            }""")
            data = photo()
            snapshot = {"points": data["points"], "report": assess(data)}
            page.evaluate("snapshot => show(snapshot)", snapshot)
            assert page.locator("#portrait-score").inner_text() == "100 / 100"
            assert page.locator("#recommendations").evaluate("node => node.scrollWidth <= node.clientWidth")
            page.select_option("#style-goal", "eyes")
            page.locator("#style-tips button").first.click()
            assert "Eye spacing" in page.locator('#dense-metrics [aria-pressed="true"]').inner_text()
            page.select_option("#style-rating", "5")
            page.click("#pin-score")
            page.evaluate("reportUI.reset()")
            assert page.locator("#recommendations").is_hidden()
            data["cheek_luma"] = [60, 100]
            snapshot["report"] = assess(data)
            page.evaluate("snapshot => show(snapshot)", snapshot)
            assert page.locator("#style-goal").input_value() == "eyes"
            assert page.locator("#style-rating").input_value() == ""
            page.select_option("#style-rating", "7")
            delta = page.locator("#score-change").inner_text()
            assert "-19 points" in delta and "+2 on your scale" in delta
            page.evaluate("reportUI.forgetPlan()")
            snapshot["report"] = assess({**data, "explore": True, "distance_confirmed": False})
            page.evaluate("snapshot => show(snapshot)", snapshot)
            assert "General ideas" in page.locator("#plan-basis").inner_text()
            assert page.locator("#style-tips button").count() == 0
            assert page.locator("#score-change").text_content() == ""
            assert not errors
        finally:
            browser.close()
