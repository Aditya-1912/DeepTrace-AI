"""Streamlit entry point. Run directories and checkpoints are operator-controlled."""

import base64
import os
import time
from pathlib import Path

import streamlit as st

from dashboard.bundle import BUNDLED, verify_model

ROOT = Path(__file__).resolve().parent
RUN = Path(os.environ.get("DEEPTRACE_RUN", ROOT))

ASSETS = ROOT / "assets"
NAV = ["Home", "Image Analysis", "Video Analysis", "Model Performance", "Explainable AI", "About"]
st.set_page_config(
    page_title="DeepTrace AI · Media forensics", layout="wide", page_icon=":material/fingerprint:"
)
st.markdown("<style>" + (ASSETS / "style.css").read_text() + "</style>", unsafe_allow_html=True)


def html(text):
    st.markdown(text, unsafe_allow_html=True)


def icon(path):
    return f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="{path}"/></svg>'


logo = icon(
    "M3 8V4Q3 3 4 3H8 M16 3H20Q21 3 21 4V8 M21 16V20Q21 21 20 21H16 M8 21H4Q3 21 3 20V16 M6.5 11a5.5 5.5 0 0 1 11 0v3 M9 16c1-1 0-4 1-6s5-2 5 1v5 M12 12v4 M6.5 14v-1"
)
shield = icon("M12 2L3 6V11Q3 18 12 22Q21 18 21 11V6Z M8 12L11 15L16 9")


def navigate(page):
    st.session_state.nav = page


with st.container(key="top"):
    left, right = st.columns([0.22, 0.78])
    with left:
        html(
            f'<div class="brand"><span class="teal" style="display:flex">{logo}</span><span>DeepTrace <b>AI</b></span></div>'
        )
    with right:
        page = st.radio("Navigation", NAV, horizontal=True, label_visibility="collapsed", key="nav")


@st.cache_resource(show_spinner=False)
def get_model(path, stamp):
    from src.inference import load_detector

    return load_detector(path)


def status(model):
    if model:
        html(
            '<div class="notice"><div class="led ready"></div><div><strong>Research model loaded</strong> Image scores use a validation-selected threshold. Review false positives on the Model Performance page.</div></div>'
        )
    else:
        html(
            '<div class="notice"><div class="led"></div><div><strong>Model unavailable</strong> You can preview media and detect faces. Scoring requires a trained checkpoint.</div></div>'
        )


def heading(kicker, title, description):
    html(
        f'<div class="page"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p class="sub">{description}</p></div>'
    )


def home(model):
    svg = base64.b64encode((ASSETS / "fingerprint.svg").read_bytes()).decode()
    html(f"""<div class="hero"><div><div class="eyebrow">Media forensics lab</div>
<h1>Deepfake detection,<br><span>explained.</span></h1>
<p>Inspect images and video frames for signs of facial manipulation. See which regions influenced the model’s decision.</p></div>
<img alt="" class="art" src="data:image/svg+xml;base64,{svg}"></div>""")
    a, b = st.columns(2, gap="medium")
    for col, key, title, types, body, action, path in [
        (
            a,
            "imagecard",
            NAV[1],
            "JPG · PNG · WEBP",
            "Inspect a face crop, its score and a Grad-CAM heatmap.",
            "Analyze image",
            "M5 3H19Q21 3 21 5V19Q21 21 19 21H5Q3 21 3 19V5Q3 3 5 3 M3 17L9 11L14 16L17 13L21 17 M17 8A1.6 1.6 0 1 1 13.8 8A1.6 1.6 0 1 1 17 8",
        ),
        (
            b,
            "videocard",
            NAV[2],
            "MP4 · MOV · AVI",
            "Sample frames and compare face scores over time.",
            "Analyze video",
            "M4 5H14Q16 5 16 7V17Q16 19 14 19H4Q2 19 2 17V7Q2 5 4 5 M16 10L22 6V18L16 14",
        ),
    ]:
        with col, st.container(key=key):
            html(
                f'<div class="cardtitle">{icon(path)}<div><h2>{title}</h2><small>{types}</small></div></div><p class="cardtext">{body}</p>'
            )
            st.button(
                action,
                icon=":material/arrow_forward:",
                icon_position="right",
                on_click=navigate,
                args=(title,),
            )
    status(model)


def explain(model, crop, label):
    from src.explainability import gradcam, visualize

    with st.spinner("Computing class attribution…"):
        with model_lock():
            cam = gradcam(model.model, crop, label, model.size)
    heat, overlay = visualize(crop, cam)
    if not cam.any():
        st.info("This prediction has no spatially varying positive attribution.")
        return
    for col, image, caption in zip(
        st.columns(3), [crop, heat, overlay], ["Face crop", "Grad-CAM", "Overlay"]
    ):
        col.image(image, caption=caption, width="stretch")
    st.caption(
        "Warm colors indicate greater positive influence on the predicted class. They do not locate proven edits."
    )


@st.cache_resource
def model_lock():
    import threading

    return threading.RLock()


def display_result(result, duration):
    from src.reporting import report

    cols = st.columns(4)
    for c, k, v in zip(
        cols,
        ["Prediction", "Manipulation score", "Threshold", "Processing time"],
        [
            result["category"],
            f"{result['score']:.2%}",
            f"{result['threshold']:.2%}",
            f"{duration:.2f} s",
        ],
    ):
        c.metric(k, v)
    st.caption(
        "The threshold was selected on validation images. A score above it can still be a false positive, especially on blurry or low-resolution faces."
    )
    if result["near_threshold"]:
        st.warning(
            "Within 10 percentage points of the decision threshold. Treat this prediction as uncertain."
        )

    st.download_button(
        "Download analysis report",
        report(result, duration),
        "deeptrace-report.json",
        "application/json",
        icon=":material/download:",
        on_click="ignore",
    )


def image_page(model):
    heading(
        "Image analysis",
        "Inspect an image",
        "Upload a still image to inspect the largest visible frontal face. Use files up to 12 MB and 20 megapixels.",
    )
    if not model:
        status(model)
    f = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "webp"], max_upload_size=12)
    if not f:
        return
    from src.face_detection import faces
    from src.preprocessing import decode

    start = time.perf_counter()
    with st.spinner("Finding faces…"):
        image = decode(f.getvalue())
        boxes = faces(image, model.margin if model else 0.2)
    a, b = st.columns(2)
    a.image(image, caption="Original image", width="stretch")
    if not boxes:
        b.warning("No frontal face detected. Try a clearer, front-facing image.")
        return
    crop = image.crop(boxes[0])
    b.image(crop, caption=f"Selected face · largest of {len(boxes)}", width="stretch")
    if model:
        with model_lock():
            result = dict(
                **model.decision(model.scores([crop])[0]), face_count=len(boxes), box=boxes[0]
            )
        display_result(result, time.perf_counter() - start)
        explain(model, crop, result["label"])


def video_page(model):
    heading(
        "Video analysis",
        "Review a video",
        "Sample frames from a clip up to 60 MB and two minutes. Only the largest face in each sampled frame is used. Audio is excluded.",
    )
    if not model:
        status(model)
    f = st.file_uploader("Choose a video", type=["mp4", "mov", "avi"], max_upload_size=60)
    count = st.slider("Frames to sample", 2, 32, 12)
    if not f:
        return
    from src.face_detection import faces
    from src.video_processing import analyze_frames, sample

    start = time.perf_counter()
    with st.spinner("Sampling frames…"):
        frames = sample(f.getvalue(), Path(f.name).suffix, count)
    if model is None:
        clips = [(t, img, faces(img)) for _, t, img in frames]
        st.write(
            f"Faces detected in {sum(bool(b) for _, _, b in clips)} of {len(clips)} sampled frames"
        )
        for col, (t, img, boxes) in zip(st.columns(3), clips[:3]):
            col.image(
                img.crop(boxes[0]) if boxes else img,
                caption=f"{t:.2f}s · {len(boxes)} faces",
                width="stretch",
            )
        return
    with st.spinner("Scoring detected faces…"), model_lock():
        result, crops = analyze_frames(frames, model)
    display_result(result, time.perf_counter() - start)
    st.caption(
        f"Mean across {result['scored']} of {result['sampled']} sampled frames. Frames without faces are omitted. The image threshold has not been validated for video."
    )
    import plotly.express as px

    rows = result["frames"]
    fig = px.line(
        rows,
        x="seconds",
        y="score",
        markers=True,
        range_y=[0, 1],
        labels={"seconds": "Time (s)", "score": "Manipulation score"},
    )
    fig.update_traces(line_color="#45ddc7")
    fig.add_hline(y=model.threshold, line_dash="dot")
    st.plotly_chart(fig, width="stretch")
    highest = max(range(len(rows)), key=lambda i: rows[i]["score"])
    selected = st.selectbox(
        "Explain a frame · highest score selected first",
        range(len(rows)),
        index=highest,
        format_func=lambda i: f"Frame {rows[i]['frame']} · {rows[i]['seconds']:.2f} s · {rows[i]['score']:.2%}",
    )
    explain(model, crops[selected], int(rows[selected]["score"] >= model.threshold))


def performance(model):
    heading(
        "Evaluation",
        "Model performance",
        "Compare validation results across training stages and review held-out performance for the selected model.",
    )
    p = RUN / "results"
    if not model or not (p / "provenance.json").exists():
        if not model:
            status(model)
        st.info(
            "No verified evaluation results loaded. Point DEEPTRACE_RUN to an extracted research run."
        )
        return
    from dashboard.performance import render

    render(RUN, model)


def information(model):
    if page == NAV[4]:
        heading(
            "Explainable AI",
            "How to read Grad-CAM",
            "The map shows which parts of a face contributed to the predicted class. It cannot establish whether a particular pixel was edited.",
        )
        st.markdown("""#### From a score to a map
1. The detector resizes the selected face to 224 × 224 and applies ImageNet normalization.
2. Grad-CAM measures how the predicted class changes with the final feature maps. For an authentic prediction it uses the negative logit.
3. Positive contributions are scaled within that image. Warm areas indicate more influence, cool areas less. Compare shapes within a map, not color intensity across images.

#### What to inspect
Check whether the model emphasizes borders, text, backgrounds or compression patterns. These shortcuts can produce a strong score even when no face was edited.""")
        st.button("Open image analysis", on_click=navigate, args=(NAV[1],))
    else:
        heading(
            "About",
            "DeepTrace AI",
            "A research prototype for studying facial manipulation in images and sampled video frames.",
        )
        st.markdown("""#### Method
A four-block CNN provides a baseline for ImageNet EfficientNet-B0 with a frozen backbone and selective fine-tuning. Model selection and temperature scaling use the validation split. The research dataset pairs WIKI originals with InsightFace edits from [DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace).

#### Responsible use
Use only media you have permission to process. Detection can fail on profiles, occlusions and unfamiliar capture conditions. Errors may vary by population. Never use a score as the sole basis for an accusation or a high-stakes decision.

#### Privacy
The app processes images in memory and uses a temporary file for decoding clips. It does not maintain an upload history. Reports contain scores and analysis details, excluding original media.""")
        status(model)


@st.cache_resource(show_spinner="Verifying research artifacts…")
def hosted_run(url, sha):
    from tempfile import TemporaryDirectory

    from src.serving import provision

    folder = TemporaryDirectory(prefix="deeptrace-")
    provision(url, sha, folder.name)
    return folder


@st.cache_resource(show_spinner="Checking the local model…")
def private_run(archive, sha, stamp):
    from tempfile import TemporaryDirectory

    from dashboard.bundle import unpack

    folder = TemporaryDirectory(prefix="deeptrace-")
    unpack(archive, sha, folder.name)
    return folder


def release_token():
    token = os.environ.get("DEEPTRACE_GITHUB_TOKEN")
    if token is None:
        try:
            token = st.secrets.get("DEEPTRACE_GITHUB_TOKEN")
        except FileNotFoundError:
            return None
    return token


@st.cache_resource(show_spinner="Verifying the private GitHub release…")
def github_run(_token, checksum):
    # Only the pinned checksum is part of the shared cache key.
    from tempfile import TemporaryDirectory

    from dashboard.release import provision_release

    folder = TemporaryDirectory(prefix="deeptrace-release-")
    try:
        provision_release(_token, folder.name)
    except Exception:
        folder.cleanup()
        raise
    return folder


model = None
CKPT = RUN / "checkpoints/detector.pt"
if "DEEPTRACE_RUN" not in os.environ and os.environ.get("DEEPTRACE_ARTIFACT_URL"):
    try:
        host = hosted_run(
            os.environ["DEEPTRACE_ARTIFACT_URL"], os.environ.get("DEEPTRACE_ARTIFACT_SHA256", "")
        )
        RUN = Path(host.name)
        CKPT = RUN / "checkpoints/detector.pt"
    except Exception:
        CKPT = None
        st.warning("The hosted model could not be verified. Scoring is disabled.")
elif "DEEPTRACE_RUN" not in os.environ and BUNDLED.exists():
    # Prefer the verified files in Git even when a legacy release token is still set.
    RUN = BUNDLED
    try:
        CKPT = verify_model(RUN)
    except (OSError, ValueError):
        CKPT = None
        st.warning("Scoring disabled. Restore the complete model directory from a trusted clone.")
elif "DEEPTRACE_RUN" not in os.environ and (token := release_token()) is not None:
    from dashboard.release import SHA256, ReleaseError

    try:
        host = github_run(token, SHA256)
        RUN = Path(host.name)
        CKPT = RUN / "checkpoints/detector.pt"
    except ReleaseError as error:
        CKPT = None
        st.warning(f"Scoring disabled. {error}")
    except Exception:
        CKPT = None
        st.warning("GitHub model setup failed. Check the private release and Streamlit Secrets.")
elif "DEEPTRACE_RUN" not in os.environ and (ROOT / "private/serving.zip").exists():
    try:
        archive = ROOT / "private/serving.zip"
        sha = archive.with_suffix(".sha256").read_text().strip()
        host = private_run(archive, sha, archive.stat().st_mtime_ns)
        RUN = Path(host.name)
        CKPT = RUN / "checkpoints/detector.pt"
    except Exception:
        CKPT = None
        st.warning(
            "Local model verification failed. Use the original serving.zip and matching serving.sha256."
        )
if CKPT and CKPT.is_file():
    try:
        model = get_model(str(CKPT), CKPT.stat().st_mtime_ns)
    except Exception:
        st.warning(
            "The checkpoint is incompatible, damaged or marked as a software fixture. Scoring is disabled."
        )
try:
    (home, image_page, video_page, performance, information, information)[NAV.index(page)](model)
except (ValueError, FileNotFoundError) as e:
    st.warning(str(e))
except Exception:
    st.error("Unable to complete this analysis. Check the file format and research artifacts.")
html(
    f'<div class="bottom">{shield}Research prototype · Results cannot establish authenticity.</div>'
)
