"""Run against an unconfigured Streamlit server using system Chromium and Playwright."""

import shutil
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from playwright.sync_api import sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8501"
work = Path(__file__).resolve().parents[1] / "runs/browser"
work.mkdir(parents=True, exist_ok=True)
shutil.copy(Path(matplotlib.get_data_path()) / "sample_data/grace_hopper.jpg", work / "face.jpg")
video = cv2.VideoWriter(str(work / "sample.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (128, 128))
for i in range(20):
    video.write(np.full((128, 128, 3), i * 10, dtype=np.uint8))
video.release()
with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
    page = browser.new_page(viewport={"width": 1440, "height": 950})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    page.get_by_text("Model unavailable", exact=True).wait_for()

    def check(name):
        page.wait_for_timeout(500)
        assert not page.locator('[data-testid="stException"]').count()
        assert "Unable to complete" not in page.locator("body").inner_text()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=str(work / (name + ".png")), full_page=True)
        print(name, "passed", flush=True)

    for w in [390, 820, 1440]:
        page.set_viewport_size({"width": w, "height": 960})
        check("home-" + str(w))
    page.get_by_role("button", name="Analyze image").click()
    upload = page.locator("input[type=file]")
    upload.set_input_files(
        {"name": "example.png", "mimeType": "image/png", "buffer": b"invalid bytes"}
    )
    page.get_by_text("Unreadable or damaged", exact=False).wait_for()
    check("invalid-image")
    upload.set_input_files(str(work / "face.jpg"))
    page.get_by_text("Selected face", exact=False).wait_for()
    check("preview")
    page.get_by_text("Home", exact=True).click()
    page.get_by_role("button", name="Analyze video").click()
    page.get_by_role("slider").press("ArrowRight")
    upload.set_input_files(str(work / "sample.mp4"))
    page.get_by_text("of 13 sampled frames", exact=False).wait_for()
    check("video")
    for name, target in [
        ("Model Performance", "No verified evaluation"),
        ("Explainable AI", "How to read Grad-CAM"),
        ("About", "Responsible use"),
    ]:
        page.get_by_text(name, exact=True).first.click()
        page.get_by_text(target, exact=False).first.wait_for()
        check(name)
    assert not errors, errors
    browser.close()
