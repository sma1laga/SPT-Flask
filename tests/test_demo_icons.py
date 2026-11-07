"""Every card in the demo library shows its own icon. A new demo without one
would quietly fall back to the default icon, so it fails here instead."""

import os

import pytest

from main import create_app
from pages.demos.data import DEMOS
from pages.demos.satellite_communications import SATELLITE_COMMUNICATIONS_DEMOS

ICON_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates", "demos", "icons"
)


def _slugs(library):
    return [
        demo["slug"]
        for sections in library.values()
        for demos in sections.values()
        for demo in demos
    ]


ALL_SLUGS = _slugs(DEMOS) + _slugs(SATELLITE_COMMUNICATIONS_DEMOS)


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


@pytest.mark.parametrize("slug", ALL_SLUGS)
def test_demo_has_its_own_icon(slug):
    assert os.path.isfile(os.path.join(ICON_DIR, f"{slug}.svg"))


def test_no_two_demos_share_an_icon():
    drawings = {}
    for slug in ALL_SLUGS:
        with open(os.path.join(ICON_DIR, f"{slug}.svg"), encoding="utf-8") as icon:
            drawings.setdefault(icon.read(), []).append(slug)
    assert [slugs for slugs in drawings.values() if len(slugs) > 1] == []


@pytest.mark.parametrize(
    "url, library",
    [("/demos/", DEMOS), ("/demos/satellite-communications/", SATELLITE_COMMUNICATIONS_DEMOS)],
)
def test_every_card_renders_an_icon(client, url, library):
    html = client.get(url).get_data(as_text=True)
    assert html.count('class="demo-glyph"') == len(_slugs(library))
