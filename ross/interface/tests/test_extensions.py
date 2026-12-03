# -*- coding: utf-8 -*-
"""Extensions: a package adds screens, files and routes to the interface.

An extension is a package installed in the environment, found through an
entry point; it brings blueprints, a folder of frontend files and HTML
fragments. None ships with the interface. These tests build one in a temporary
folder and check what it gets: its routes behind the same token, its files
public, its HTML and its script in the page, and nothing at all when no
extension is installed -- or when the one installed cannot be used: the
interface still opens."""

import logging
import os

import pytest
from flask import Blueprint, jsonify

from ross.interface.api import create_app
from ross.interface.api.extensions import (
    HOME_MARKER,
    ANALYSIS_MARKER,
    HUB_MARKER,
    SCREENS_MARKER,
    Extension,
    discover,
    installed,
)
from ross.interface.api.security import SESSION_TOKEN

HEADERS = {"X-ROSS-Token": SESSION_TOKEN}


def _blueprint():
    blueprint = Blueprint("sample_extension", __name__)

    @blueprint.route("/api/sample/ping")
    def ping():
        return jsonify({"status": "ok"})

    @blueprint.route("/api/sample/refuse")
    def refuse():
        raise ValueError("Refused by the sample extension.")

    return blueprint


@pytest.fixture
def sample(tmp_path):
    (tmp_path / "main.js").write_text("export const SAMPLE = 1;\n", encoding="utf-8")
    (tmp_path / "style.css").write_text(
        ".sample { color: inherit; }\n", encoding="utf-8"
    )
    (tmp_path / "home.html").write_text(
        '<button id="sample-home-button" data-action="show-screen" '
        'data-screen="screen-sample">Sample</button>\n',
        encoding="utf-8",
    )
    (tmp_path / "hub.html").write_text(
        '<button id="sample-hub-button">Sample</button>\n', encoding="utf-8"
    )
    (tmp_path / "analysis.html").write_text(
        '<button id="sample-analysis-button">Sample</button>\n', encoding="utf-8"
    )
    (tmp_path / "screens.html").write_text(
        '<div id="screen-sample" class="screen"></div>\n', encoding="utf-8"
    )
    return Extension(
        name="sample",
        static_dir=str(tmp_path),
        blueprints=(_blueprint(),),
        script="main.js",
        styles=("style.css",),
        home="home.html",
        hub="hub.html",
        analysis="analysis.html",
        screens="screens.html",
    )


def test_page_carries_the_extension(sample):
    page = create_app(extensions=[sample]).test_client().get("/").get_data(as_text=True)
    assert '<script type="module" src="ext/sample/main.js?v=' in page
    assert '<link rel="stylesheet" href="ext/sample/style.css?v=' in page
    assert 'id="screen-sample"' in page
    assert HOME_MARKER not in page and SCREENS_MARKER not in page
    assert HUB_MARKER not in page and ANALYSIS_MARKER not in page
    analysis = page.index('id="screen-analysis"')
    assert (
        analysis
        < page.index('id="sample-analysis-button"')
        < page.index('class="analysis-layout"', analysis)
    )
    hub = page.index('id="screen-rotor-hub"')
    assert (
        hub < page.index('id="sample-hub-button"') < page.index('id="rotor-hub-list"')
    )
    home = page.index('id="screen-home"')
    button = page.index('id="sample-home-button"')
    screen = page.index('id="screen-sample"')
    assert home < button < page.index('id="screen-rotor-hub"')
    assert screen < page.index('id="help-modal-overlay"')


def test_page_without_extensions_keeps_only_the_markers():
    page = create_app(extensions=[]).test_client().get("/").get_data(as_text=True)
    assert "ext/" not in page
    assert HOME_MARKER in page and SCREENS_MARKER in page and HUB_MARKER in page
    assert ANALYSIS_MARKER in page


def test_files_are_public_and_never_cached(sample):
    client = create_app(extensions=[sample]).test_client()
    response = client.get("/ext/sample/main.js")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert b"SAMPLE" in response.data
    response.close()
    assert client.get("/ext/sample/missing.js").status_code == 404
    assert client.get("/ext/other/main.js").status_code == 404
    assert client.get("/ext/sample/../app.py").status_code == 404


def test_routes_sit_behind_the_token_and_the_error_handlers(sample):
    client = create_app(extensions=[sample]).test_client()
    assert client.get("/api/sample/ping").status_code == 403
    assert client.get("/api/sample/ping", headers=HEADERS).get_json() == {
        "status": "ok"
    }
    refused = client.get("/api/sample/refuse", headers=HEADERS)
    assert refused.status_code == 400
    assert refused.get_json()["message"] == "Refused by the sample extension."


def test_a_second_extension_with_the_same_name_is_left_out(sample, tmp_path, caplog):
    twin = Extension(name="sample", static_dir=str(tmp_path))
    with caplog.at_level(logging.WARNING, logger="ross_interface"):
        app = create_app(extensions=[sample, twin])
    assert [extension.name for extension in installed(app)] == ["sample"]
    assert installed(app)[0] is sample
    assert "already called sample" in caplog.text
    assert app.test_client().get("/").status_code == 200


def test_an_extension_whose_blueprint_name_is_taken_is_left_out(tmp_path, caplog):
    # "rotor" is the name of the interface's own `rotor_api` blueprint.
    clashing = Extension(
        name="clash",
        static_dir=str(tmp_path),
        blueprints=(Blueprint("rotor", __name__),),
    )
    with caplog.at_level(logging.WARNING, logger="ross_interface"):
        app = create_app(extensions=[clashing])
    assert installed(app) == ()
    assert "already in use: rotor" in caplog.text
    assert app.test_client().get("/").status_code == 200


@pytest.mark.parametrize("name", ["", "Sample", "../x", "a b", "x" * 41, None])
def test_bad_names_are_refused(name, tmp_path):
    with pytest.raises(ValueError, match="Invalid extension name"):
        Extension(name=name, static_dir=str(tmp_path))


def test_missing_folder_is_refused(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        Extension(name="sample", static_dir=str(tmp_path / "missing"))


@pytest.mark.parametrize(
    "declared",
    [
        {"script": "main.js"},
        {"styles": ("style.css",)},
        {"home": "home.html"},
        {"hub": "hub.html"},
        {"analysis": "analysis.html"},
        {"screens": "screens.html"},
    ],
)
def test_a_declared_file_that_does_not_exist_is_refused_by_name(declared, tmp_path):
    missing = list(declared.values())[0]
    missing = missing[0] if isinstance(missing, tuple) else missing
    with pytest.raises(ValueError, match=missing):
        Extension(name="sample", static_dir=str(tmp_path), **declared)


def test_a_file_removed_after_the_start_does_not_take_the_page_down(sample, caplog):
    app = create_app(extensions=[sample])
    os.remove(os.path.join(sample.static_dir, "home.html"))
    with caplog.at_level(logging.ERROR, logger="ross_interface"):
        response = app.test_client().get("/")
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert 'id="sample-home-button"' not in page
    assert 'id="screen-sample"' in page
    assert "home.html could not be read" in caplog.text


def test_with_nothing_installed_the_interface_has_only_its_own_screens(monkeypatch):
    # Without an installed extension, nothing but the interface reaches the page.
    monkeypatch.setattr(
        "ross.interface.services.plugins.entry_points", lambda group: []
    )
    assert discover() == []
    page = create_app().test_client().get("/").get_data(as_text=True)
    assert "ext/" not in page
    assert HOME_MARKER in page and SCREENS_MARKER in page


def _entries(*loaders):
    """Entry points that run `loader` when loaded, named broken0, broken1..."""

    def entry(position, loader):
        class Entry:
            name = "broken%d" % position

            def load(self):
                return loader()

        return Entry()

    return [entry(position, loader) for position, loader in enumerate(loaders)]


def _fails_to_import():
    raise ImportError("No module named 'missing_dependency'")


def _fails_on_its_own_code():
    raise KeyError("a defect inside the extension")


def test_an_extension_that_cannot_be_used_is_left_out(monkeypatch, tmp_path, caplog):
    good = Extension(name="good", static_dir=str(tmp_path))
    monkeypatch.setattr(
        "ross.interface.services.plugins.entry_points",
        lambda group: _entries(
            _fails_to_import,
            _fails_on_its_own_code,
            object,
            lambda: Extension(name="nofile", static_dir=str(tmp_path), home="x.html"),
            lambda: good,
        ),
    )
    with caplog.at_level(logging.ERROR, logger="ross_interface"):
        found = discover()
    assert found == [good]
    assert "missing_dependency" in caplog.text
    assert "a defect inside the extension" in caplog.text
    assert "must point at an Extension" in caplog.text
    assert "x.html not found" in caplog.text
    assert "broken0" in caplog.text and "broken3" in caplog.text


def test_the_interface_opens_with_a_broken_extension_installed(monkeypatch):
    monkeypatch.setattr(
        "ross.interface.services.plugins.entry_points",
        lambda group: _entries(_fails_on_its_own_code),
    )
    page = create_app().test_client().get("/")
    assert page.status_code == 200
    assert HOME_MARKER in page.get_data(as_text=True)


def test_discovery_returns_the_installed_extensions_by_name(monkeypatch, tmp_path):
    def entry(extension):
        class Entry:
            name = extension.name

            def load(self):
                return extension

        return Entry()

    found = [
        Extension(name="zeta", static_dir=str(tmp_path)),
        Extension(name="alpha", static_dir=str(tmp_path)),
    ]
    monkeypatch.setattr(
        "ross.interface.services.plugins.entry_points",
        lambda group: [entry(extension) for extension in found],
    )
    assert [extension.name for extension in discover()] == ["alpha", "zeta"]
