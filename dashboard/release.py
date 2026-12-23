"""Fetch the approved Streamlit model from a private GitHub release."""

import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import requests

from .bundle import unpack

API = "https://api.github.com/repos/Aditya-1912/DeepTrace-AI/releases"
TAG = "model-v1"
NAME = "serving.zip"
SHA256 = "e1d1a71f8641a76dcf77b7fa0f1df656f850335b7756f387b34ea34ec639a2ff"
SIZE = 16_636_828
DOWNLOAD_HOSTS = {
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
    "github-releases.githubusercontent.com",
}
TIMEOUT = (10, 60)


class ReleaseError(Exception):
    """A short, operator-facing message free of tokens and signed URLs."""


def _expect_ok(status):
    if status in (401, 403):
        raise ReleaseError("Check the GitHub token, its expiration and Contents read access.")
    if status == 404:
        raise ReleaseError("Check access to DeepTrace-AI and the published model-v1 release.")
    if status != 200:
        raise ReleaseError("GitHub could not serve the model. Retry in a few minutes.")


def _asset_id(headers):
    with requests.get(
        f"{API}/tags/{TAG}", headers=headers, timeout=TIMEOUT, allow_redirects=False
    ) as response:
        _expect_ok(response.status_code)
        release = response.json()
    if release["tag_name"] != TAG or release["draft"]:
        raise ReleaseError("Publish the model-v1 release before starting the app.")
    matches = [a for a in release["assets"] if a["name"] == NAME and a["state"] == "uploaded"]
    if len(matches) != 1:
        raise ReleaseError("Attach the verified serving.zip to the model-v1 release.")
    asset = matches[0]
    if type(asset["id"]) is not int or asset["id"] <= 0 or asset["size"] != SIZE:
        raise ReleaseError("The release asset differs from the expected model package.")
    return asset["id"]


def _save(response, archive):
    _expect_ok(response.status_code)
    with archive.open("xb") as out:
        for chunk in response.iter_content(1 << 20):
            if out.tell() + len(chunk) > SIZE:
                raise ReleaseError("The model download exceeds the expected size.")
            out.write(chunk)
        if out.tell() != SIZE:
            raise ReleaseError("The model download is incomplete. Retry the download.")


def _download(token, archive):
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    asset_id = _asset_id(headers)
    with requests.get(
        f"{API}/assets/{asset_id}",
        headers={**headers, "Accept": "application/octet-stream"},
        stream=True,
        timeout=TIMEOUT,
        allow_redirects=False,
    ) as response:
        if response.status_code != 302:
            _save(response, archive)
            return
        location = response.headers.get("Location", "")
    # The redirect carries its own temporary signature. Never forward the API token.
    parts = urlsplit(location)
    if parts.scheme != "https" or parts.netloc not in DOWNLOAD_HOSTS:
        raise ReleaseError("GitHub returned an unexpected download address.")
    with requests.get(location, stream=True, timeout=TIMEOUT, allow_redirects=False) as response:
        _save(response, archive)


def provision_release(token, dest):
    if not token or not token.strip():
        raise ReleaseError("Configure DEEPTRACE_GITHUB_TOKEN in Streamlit Secrets.")
    try:
        with tempfile.TemporaryDirectory(prefix="deeptrace-download-") as work:
            archive = Path(work) / NAME
            _download(token.strip(), archive)
            unpack(archive, SHA256, dest)
    except requests.RequestException:
        raise ReleaseError("GitHub download failed. Check connectivity and retry.") from None
    except (ValueError, TypeError, KeyError):
        raise ReleaseError("Model verification failed. Check the original serving.zip.") from None
