"""The winter look of the top bar hangs on one setting, so it can go away again
after the season."""

import pytest

import main


@pytest.fixture
def app():
    flask_app = main.create_app()
    flask_app.config["TESTING"] = True
    return flask_app


def _home(app):
    return app.test_client().get("/").get_data(as_text=True)


def test_winter_theme_reaches_the_header_with_its_assets(app, monkeypatch):
    monkeypatch.setattr(main, "WINTER_THEME", True)
    html = _home(app)
    assert '<div class="header winter-header">' in html
    assert "css/winter.css" in html
    assert "js/winter.js" in html


def test_switching_it_off_leaves_the_normal_bar(app, monkeypatch):
    monkeypatch.setattr(main, "WINTER_THEME", False)
    html = _home(app)
    assert '<div class="header">' in html
    assert "winter.css" not in html
    assert "winter.js" not in html
