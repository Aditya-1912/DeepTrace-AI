from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
import requests
from streamlit.testing.v1 import AppTest

from dashboard import release
from src.serving import FILES

TOKEN = "unit-test-placeholder"
SIGNED_URL = "https://release-assets.githubusercontent.com/example?signature=private-value"


def reply(status, payload=None, content=b"", location=None):
    r = requests.Response()
    r.status_code = status
    r._content = content
    r._content_consumed = True
    if location:
        r.headers["Location"] = location
    r.json = lambda: payload
    return r


@pytest.fixture
def package(monkeypatch):
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for name in FILES:
            z.writestr(name, b"fixture")
    data = stream.getvalue()
    monkeypatch.setattr(release, "SHA256", sha256(data).hexdigest())
    monkeypatch.setattr(release, "SIZE", len(data))
    return data


@pytest.fixture
def metadata(package):
    return {
        "tag_name": "model-v1",
        "draft": False,
        "assets": [{"id": 99, "name": "serving.zip", "size": len(package), "state": "uploaded"}],
    }


@pytest.fixture
def fetch(monkeypatch):
    request = Mock()
    monkeypatch.setattr(release.requests, "get", request)
    return request


@pytest.mark.parametrize("redirect", [False, True])
def test_github_asset_and_credentials(tmp_path, fetch, metadata, package, redirect):
    responses = [reply(200, metadata)]
    if redirect:
        responses.append(reply(302, location=SIGNED_URL))
    responses.append(reply(200, content=package))
    fetch.side_effect = responses
    release.provision_release(TOKEN, tmp_path)
    assert all((tmp_path / name).read_bytes() == b"fixture" for name in FILES)
    assert not (tmp_path / "serving.zip").exists()
    calls = fetch.call_args_list
    assert calls[0].args == (f"{release.API}/tags/model-v1",)
    assert calls[1].args == (f"{release.API}/assets/99",)
    assert calls[1].kwargs["headers"]["Accept"] == "application/octet-stream"
    for call in calls:
        assert call.kwargs["allow_redirects"] is False
        assert TOKEN not in call.args[0]
        assert "timeout" in call.kwargs
    for call in calls[:2]:
        assert call.kwargs["headers"]["Authorization"] == f"Bearer {TOKEN}"
    if redirect:
        assert calls[2].args == (SIGNED_URL,)
        assert TOKEN not in str(calls[2])


@pytest.mark.parametrize(
    "url",
    [
        "http://release-assets.githubusercontent.com/model",
        "https://release-assets.githubusercontent.com.example.org/model",
        "https://example.org@release-assets.githubusercontent.com/model",
        "https://example.org/model",
        "",
    ],
)
def test_redirect_rejected(tmp_path, fetch, metadata, url):
    fetch.side_effect = [reply(200, metadata), reply(302, location=url)]
    with pytest.raises(release.ReleaseError, match="unexpected download address"):
        release.provision_release(TOKEN, tmp_path)
    assert fetch.call_count == 2 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("status", [401, 403, 404, 502])
def test_github_failure_hides_error_body(tmp_path, fetch, status):
    fetch.return_value = reply(status, content=TOKEN.encode())
    with pytest.raises(release.ReleaseError) as error:
        release.provision_release(TOKEN, tmp_path)
    assert TOKEN not in str(error.value)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "change",
    [
        {"draft": True},
        {"tag_name": "other"},
        {"assets": []},
        {"assets": [{"name": "serving.zip", "state": "starter"}]},
    ],
)
def test_missing_or_incorrect_asset(tmp_path, fetch, metadata, change):
    fetch.return_value = reply(200, {**metadata, **change})
    with pytest.raises(release.ReleaseError):
        release.provision_release(TOKEN, tmp_path)
    assert fetch.call_count == 1 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("corrupt", ["extra", "short", "modified"])
def test_release_rejects_bad_bytes(tmp_path, fetch, metadata, package, corrupt):
    data = {"extra": package + b"!", "short": package[:-1], "modified": b"X" + package[1:]}[corrupt]
    fetch.side_effect = [reply(200, metadata), reply(200, content=data)]
    with pytest.raises(release.ReleaseError):
        release.provision_release(TOKEN, tmp_path)
    assert not list(tmp_path.iterdir())


def test_does_not_display_token_or_signed_url(tmp_path, fetch, metadata):
    fetch.side_effect = [
        reply(200, metadata),
        reply(302, location=SIGNED_URL),
        requests.Timeout(f"{TOKEN} {SIGNED_URL}"),
    ]
    with pytest.raises(release.ReleaseError) as error:
        release.provision_release(TOKEN, tmp_path)
    assert "private-value" not in str(error.value) and TOKEN not in str(error.value)


def test_streamlit_private_release_error(monkeypatch, fetch, tmp_path):
    monkeypatch.setattr("dashboard.bundle.BUNDLED", tmp_path / "missing")
    monkeypatch.delenv("DEEPTRACE_RUN", raising=False)
    monkeypatch.delenv("DEEPTRACE_ARTIFACT_URL", raising=False)
    monkeypatch.delenv("DEEPTRACE_GITHUB_TOKEN", raising=False)
    fetch.return_value = reply(401)
    app = AppTest.from_file("app.py", default_timeout=25)
    app.secrets["DEEPTRACE_GITHUB_TOKEN"] = TOKEN
    app.run()
    assert not app.exception and not app.error and not app.metric
    assert fetch.call_count == 1
    assert "Contents read access" in app.warning[0].value
    assert TOKEN not in app.warning[0].value
    assert any("Model unavailable" in item.value for item in app.markdown)
