"""Checks in a real browser. Skipped when Playwright or a browser is not installed.

    uv pip install --python .venv playwright      (uses an installed Edge or Chrome)
"""
import threading

import pytest
from werkzeug.serving import make_server

sync_api = pytest.importorskip("playwright.sync_api")

import app as A  # noqa: E402

CHART_END = """(id) => { const d = document.querySelector(`#${id} .js-plotly-plot`).data;
    return d.slice(0, 2).map((t) => t.x[t.x.length - 1]); }"""


@pytest.fixture(scope="module")
def address():
    server = make_server("127.0.0.1", 0, A.app.server, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        for options in ({"channel": "msedge"}, {"channel": "chrome"}, {}):
            try:
                opened = p.chromium.launch(**options)
            except sync_api.Error:
                continue
            yield opened
            opened.close()
            return
        pytest.skip("No browser found")


@pytest.fixture
def page(browser, address):
    page = browser.new_page(viewport={"width": 1280, "height": 720})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(address)
    ready(page)
    yield page
    page.close()
    assert not errors


def ready(page):
    page.wait_for_selector("#n-predicted:has-text('Wh')")
    page.wait_for_selector("#predict-chart .js-plotly-plot .scatterlayer")


def set_step(page, step):
    page.evaluate("(s) => dash_clientside.set_props('step', { value: s })", step)
    page.wait_for_timeout(250)


def set_slider(page, key, value):
    page.evaluate("([k, v]) => dash_clientside.set_props({ type: 'env', key: k }, { value: v })", [key, value])


def text(page, id):
    return page.inner_text(f"#{id}")


def glow(page, side):
    return float(page.get_attribute(f"#house-{side}-art", "data-glow"))


def test_steps_switch_and_keep_time_and_sliders(page):
    set_step(page, 300)
    before = text(page, "now")
    page.click("#next")
    page.wait_for_selector("#house-b-art svg")
    set_slider(page, "T_in", 2)
    page.wait_for_function("document.querySelector('#house-b-change').textContent.startsWith('+')")
    changed = text(page, "house-b-wh")
    page.click("#go-3")
    page.wait_for_function("document.querySelector('#h-what').textContent.endsWith('Wh')")
    assert not page.is_visible("#time-bar") and not page.is_visible("#step-2")
    page.click("#back")
    page.wait_for_selector("#step-2", state="visible")
    assert text(page, "house-b-wh") == changed and text(page, "now") == before
    assert page.get_attribute("#go-2", "aria-current") == "step"


def test_play_never_shows_actual_usage_from_the_future(page):
    set_step(page, 200)
    page.click("#play")
    for _ in range(4):
        page.wait_for_timeout(400)
        actual_end, guess_end = page.evaluate(CHART_END, "predict-chart")
        assert actual_end < guess_end
    assert text(page, "now") != "Mon 25 Apr, 09:20"
    page.click("#play")
    page.wait_for_function("document.querySelector('#play').textContent === 'Play'")
    paused = text(page, "now")
    page.wait_for_timeout(600)
    assert text(page, "now") == paused


def test_whole_week_view_also_hides_the_future(page):
    set_step(page, 200)
    page.get_by_label("Whole week").check()
    page.wait_for_timeout(300)
    actual_end, guess_end = page.evaluate(CHART_END, "predict-chart")
    assert actual_end == "2016-04-25T09:20:00" and guess_end == "2016-04-25T09:30:00"


def test_last_reading_has_no_next_guess_and_play_starts_again(page):
    set_step(page, 1007)
    assert text(page, "n-next") == "Week over"
    page.click("#play")
    page.wait_for_function("document.querySelector('#now').textContent.startsWith('Sun')")
    assert text(page, "play") == "Pause"


def test_touching_the_time_slider_pauses_play(page):
    page.click("#play")
    page.wait_for_function("document.querySelector('#play').textContent === 'Pause'")
    box = page.locator("#time-track .dash-slider-root, #time-track [role=slider]").first.bounding_box()
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.wait_for_function("document.querySelector('#play').textContent === 'Play'")


def test_changing_the_week_stops_play_and_shows_the_new_week(page):
    page.click("#play")
    page.wait_for_function("document.querySelector('#play').textContent === 'Pause'")
    page.evaluate("(w) => dash_clientside.set_props('week', { value: w })", A.N.WEEKS[3])
    page.wait_for_function("document.querySelector('#sky-days').textContent.startsWith('Wed 27')")
    assert text(page, "play") == "Play" and text(page, "now").startswith("Wed 27")


def test_houses_match_at_zero_and_glow_follows_the_prediction(page):
    page.click("#go-2")
    page.wait_for_selector("#house-b-art svg")
    assert text(page, "house-a-wh") == text(page, "house-b-wh") and glow(page, "a") == glow(page, "b")
    assert text(page, "house-b-change") == "no change"
    page.get_by_role("button", name="Warmer inside").click()
    page.wait_for_function("document.querySelector('#house-b-change').textContent.startsWith('+')")
    assert glow(page, "b") > glow(page, "a")
    assert page.inner_text("#warning") == ""
    set_step(page, 20)
    quiet = glow(page, "a")
    set_step(page, 110)
    assert glow(page, "a") > quiet
    page.click("#reset")
    page.wait_for_function("document.querySelector('#house-b-change').textContent === 'no change'")


def test_warning_appears_outside_the_training_data(page):
    page.click("#go-2")
    set_slider(page, "T_in", 3)
    page.wait_for_function("document.querySelector('#warning').textContent.includes('Outside the training data')")


def test_dragging_a_slider_while_playing_works(page):
    page.click("#go-2")
    page.wait_for_selector("#house-b-art svg")
    page.click("#play")
    started = text(page, "now")
    thumb = page.locator(".controls [role=slider]").first
    box = thumb.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    for i in range(1, 16):
        page.mouse.move(box["x"] + 5 * i, box["y"] + box["height"] / 2)
        page.wait_for_timeout(40)
    page.wait_for_function("document.querySelector('#house-b-change').textContent.startsWith('+')")  # before release
    page.mouse.up()
    page.wait_for_function("(t) => document.querySelector('#now').textContent !== t", arg=started)
    assert text(page, "play") == "Pause"


def test_why_slider_moves_both_lines_to_the_start(page):
    page.click("#go-3")
    page.wait_for_function("document.querySelector('#h-what').textContent.endsWith('Wh')")
    far = (text(page, "h-next"), text(page, "h-what"))
    page.evaluate("dash_clientside.set_props('hours', { value: 0 })")
    page.wait_for_timeout(300)
    assert text(page, "h-next") == text(page, "h-what") and far[0] != far[1]


@pytest.mark.parametrize("width", [390, 768, 1280])
def test_no_sideways_scroll(page, width):
    page.set_viewport_size({"width": width, "height": 800})
    for step in (1, 2, 3):
        page.click(f"#go-{step}")
        page.wait_for_timeout(500)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), f"step {step}"
