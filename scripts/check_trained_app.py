"""Exercise an operator's local trained app with a photo and a repeated-frame clip."""

import json
import math
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import matplotlib
from playwright.sync_api import sync_playwright

from dashboard.bundle import read_results, unpack
from src.inference import analyze, load_detector
from src.video_processing import analyze_frames, sample

ROOT = Path(__file__).resolve().parents[1]


def check_report(page, expected):
    page.get_by_text("Overlay", exact=True).wait_for()
    assert page.locator('[data-testid="stImage"] img').count() >= 3
    with page.expect_download() as saved:
        page.get_by_text("Download analysis report", exact=True).click()
    data = json.loads(saved.value.path().read_text())
    result = data["analysis"]
    assert result["run"] == expected["run"] and result["stage"] == expected["stage"]
    assert (
        result["category"] == expected["category"] and result["threshold"] == expected["threshold"]
    )
    assert math.isclose(result["score"], expected["score"], abs_tol=1e-5)
    if "frames" in expected:
        assert result["scored"] == result["sampled"] == len(result["frames"]) == 12
        for a, b in zip(result["frames"], expected["frames"], strict=True):
            assert a["frame"] == b["frame"] and math.isclose(a["score"], b["score"], abs_tol=1e-5)
    else:
        assert result["face_count"] == expected["face_count"]
    assert "Research prototype" in data["warning"]
    print("Report matches direct inference", round(result["score"], 6), flush=True)


def check_app(folder, port):
    private = ROOT / "private"
    unpack(private / "serving.zip", (private / "serving.sha256").read_text().strip(), folder)
    model = load_detector(folder / "checkpoints/detector.pt")
    _, test, stress, _ = read_results(folder, model)
    photo = Path(matplotlib.get_data_path()) / "sample_data/grace_hopper.jpg"
    clip = folder / "fixture.mp4"
    frame = cv2.imread(str(photo))
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, frame.shape[:2][::-1])
    assert writer.isOpened()
    for _ in range(20):
        writer.write(frame)
    writer.release()
    still = analyze(photo.read_bytes(), model)[2]
    video = analyze_frames(sample(clip.read_bytes(), ".mp4", 12), model)[0]
    screenshots = ROOT / "runs/browser/trained"
    screenshots.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
        page = browser.new_page(viewport={"width": 1440, "height": 1050})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))

        def capture(name):
            page.wait_for_timeout(500)
            assert not page.locator('[data-testid="stException"]').count()
            assert "Unable to complete" not in page.locator("body").inner_text()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            assert not errors, errors
            page.screenshot(path=str(screenshots / (name + ".png")), full_page=True)
            print(name, "passed", flush=True)

        page.goto(f"http://127.0.0.1:{port}")
        page.get_by_text("Research model loaded", exact=True).wait_for()
        capture("home")
        page.get_by_role("button", name="Analyze image").click()
        upload = page.locator("input[type=file]")
        upload.set_input_files(
            {
                "name": "blank.png",
                "mimeType": "image/png",
                "buffer": cv2.imencode(".png", frame * 0)[1].tobytes(),
            }
        )
        page.get_by_text("No frontal face detected", exact=False).wait_for()
        assert not page.get_by_text("Download analysis report").count()
        upload.set_input_files(str(photo))
        check_report(page, still)
        capture("photo")
        page.get_by_text("Video Analysis", exact=True).first.click()
        page.get_by_text("Review a video", exact=True).wait_for()
        upload.set_input_files(str(clip))
        page.get_by_text("Mean across 12 of 12", exact=False).wait_for()
        check_report(page, video)
        capture("video")
        page.get_by_role("combobox").click()
        page.get_by_role("option").nth(
            1 if video["frames"][0]["score"] == max(f["score"] for f in video["frames"]) else 0
        ).click()
        page.get_by_text("Overlay", exact=True).wait_for()
        capture("selected-frame")
        page.get_by_text("Model Performance", exact=True).first.click()
        page.get_by_text(f"{test.iloc[0].accuracy:.2%}", exact=True).first.wait_for()
        page.get_by_text("Where the model made mistakes", exact=True).click()
        for w in (390, 820, 1440):
            page.set_viewport_size({"width": w, "height": 1050})
            capture(f"performance-{w}")
        page.get_by_role("tab", name="Model comparison").click()
        page.get_by_text("Training and validation loss by epoch", exact=True).wait_for()
        capture("comparison")
        page.get_by_role("tab", name="Robustness").click()
        page.get_by_text(
            f"{stress[stress.condition != 'clean'].accuracy.min():.2%}", exact=False
        ).first.wait_for()
        capture("robustness")
        page.get_by_role("combobox").click()
        page.get_by_role("option", name="Recall", exact=True).click()
        page.get_by_text(
            f"{stress[stress.condition != 'clean'].recall.min():.2%}", exact=False
        ).first.wait_for()
        capture("recall")
        page.get_by_role("tab", name="Error analysis").click()
        page.get_by_text("Errors by source and face count", exact=True).wait_for()
        capture("errors")
        browser.close()


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        check_app(Path(work), int(sys.argv[1]) if len(sys.argv) > 1 else 8501)
