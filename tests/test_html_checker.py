"""The checker decides what counts as the bias, so it gets the most tests."""

import pytest

from html_checker import check_answer


def redundant(html):
    return check_answer(f"```html\n{html}\n```")["redundant_tags"]


@pytest.mark.parametrize("html, expected", [
    # The button from part 1 of the write-up.
    ('<button class="dismiss-button">Got it</button>', 0),
    ('<div><span><button class="dismiss-button">Got it</button></span></div>', 2),
    # The pair from part 3.
    ("<p>Next check: Friday</p>", 0),
    ("<div><span><div><span>Next check: Friday</span></div></span></div>", 4),
    # It has a class, but it is the only thing inside its parent.
    ('<section><div class="notice-container"><p>Closed</p><p>Open on Monday</p></div></section>', 1),
    # It labels part of a line, so it does a job.
    ('<p>Opens on <span class="date">Friday</span> at noon</p>', 0),
    # It has a class and groups several elements.
    ('<div class="card"><h2>Title</h2><p>Text</p></div>', 0),
])
def test_redundant_tags(html, expected):
    assert redundant(html) == expected


def test_html_without_a_code_block_is_checked():
    assert check_answer("<div><p>Hello</p></div>")["redundant_tags"] == 1


def test_prose_without_html():
    checks = check_answer("A span inside a span is rarely useful.")
    assert checks["html_blocks"] == 0
    assert checks["html_ok"] is None
    assert checks["redundant_tags"] == 0


def test_broken_html():
    assert not check_answer("```html\n<section><p>Hello</section></div>\n```")["html_ok"]


def test_runaway_spans_are_not_valid():
    """What the failed run in part 4 used to write."""
    assert not check_answer("```html\n" + "<span>" * 12 + "Hi" + "</span>" * 12 + "\n```")["html_ok"]
