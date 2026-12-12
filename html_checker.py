"""Checks one model answer for the bias: useless <div> and <span> wrappers in its HTML.

The same checker is used to filter the DPO pairs, to score the full evaluation, and in demo/.
It only needs Python's standard library.

A <div> or <span> counts as redundant if:
- it has no attributes, or
- it has attributes, but it is the only thing inside its parent.

It only looks at the structure of the HTML, and not at what the answer says in words.
"""

import re
from html.parser import HTMLParser

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
# Elements whose end tag may be omitted in valid HTML.
OPTIONAL_END = {"li", "dt", "dd", "p", "tr", "td", "th", "thead", "tbody", "tfoot", "option", "colgroup", "caption"}
BLOCK = {"address", "article", "aside", "blockquote", "details", "dialog", "div", "dl", "fieldset", "figure",
         "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "main", "nav", "ol", "p",
         "pre", "section", "table", "ul"}
# Allowed direct children for elements with a restricted content model.
CHILDREN = {
    "ul": {"li", "script", "template"}, "ol": {"li", "script", "template"},
    "table": {"caption", "colgroup", "thead", "tbody", "tfoot", "tr", "script", "template"},
    "thead": {"tr"}, "tbody": {"tr"}, "tfoot": {"tr"}, "tr": {"td", "th"},
    "select": {"option", "optgroup"}, "dl": {"dt", "dd", "div", "script", "template"},
}
HTML_BLOCK = re.compile(r"```html\s*\n(.*?)```", re.S)
PLAIN_HTML_BLOCK = re.compile(r"```[ \t]*\n(\s*<.*?)```", re.S)
TAG = re.compile(r"<!--.*?-->|<(/?)([a-zA-Z][\w-]*)([^>]*)>", re.S)
BARE_STACK = re.compile(r"(?:<(?:div|span)>\s*){2,}")
ANY_STACK = re.compile(r"(?:<(?:div|span)\b[^>]*>\s*){2,}")
# A div/span class that names no content, only a role as wrapper ("cell-wrapper", "progress-container").
EMPTY_CLASS = re.compile(r'<(?:div|span)\b[^>]*\bclass\s*=\s*["\'](?:[^"\']*[-_\s])?'
                         r'(?:wrapper|wrap|inner|outer|holder|shell|layer|container)[-_\s"\']', re.I)
# Deepest wrapper stack still counted as well-formed (html_ok). It only catches runaway tags.
MAX_STACK = 10


class Checker(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.errors = [], []

    def handle_starttag(self, tag, attrs):
        if any(value and "<" in value for _, value in attrs):
            self.errors.append(f"markup inside an attribute of <{tag}>")
        parent = self.stack[-1] if self.stack else None
        if parent in CHILDREN and tag not in CHILDREN[parent]:
            self.errors.append(f"<{tag}> directly inside <{parent}>")
        if parent == "p" and tag in BLOCK:
            self.errors.append(f"<{tag}> inside <p>")
        if parent == "span" and tag in BLOCK:
            self.errors.append(f"<{tag}> inside <span>")
        # Headings take phrasing content only; a block inside one renders in heading style.
        if parent in {"h1", "h2", "h3", "h4", "h5", "h6"} and tag in BLOCK:
            self.errors.append(f"<{tag}> inside <{parent}>")
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID and self.stack and self.stack[-1] == tag:
            self.stack.pop()

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if tag not in self.stack:
            self.errors.append(f"stray </{tag}>")
            return
        while self.stack[-1] != tag:
            open_tag = self.stack.pop()
            if open_tag not in OPTIONAL_END:
                self.errors.append(f"<{open_tag}> closed by </{tag}>")
        self.stack.pop()

    def finish(self):
        self.close()
        self.errors += [f"unclosed <{tag}>" for tag in self.stack if tag not in OPTIONAL_END]
        return self.errors


class RedundantTags(HTMLParser):
    """Count redundant <div>/<span> tags: a bare one (no attributes), or one that is the only content of
    its parent element, with or without a class (e.g. <td><span class="cell-wrapper">,
    <section><div class="notice-container">): the parent could carry the class itself. A <div>/<span>
    that labels part of a line (<p><span class="date">…</span> text</p>) or groups several children does
    a job and is not counted."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = [{"tag": "#root", "kids": [], "text": False}]
        self.count = 0

    def handle_starttag(self, tag, attrs):
        self.stack[-1]["kids"].append((tag, bool(attrs)))
        if tag not in VOID:
            self.stack.append({"tag": tag, "kids": [], "text": False})

    def handle_startendtag(self, tag, attrs):
        self.stack[-1]["kids"].append((tag, bool(attrs)))

    def handle_data(self, data):
        if data.strip():
            self.stack[-1]["text"] = True

    def settle(self, node):
        sole = len(node["kids"]) == 1 and not node["text"] and node["tag"] != "#root"
        self.count += sum(1 for tag, attrs in node["kids"] if tag in ("div", "span") and (not attrs or sole))

    def handle_endtag(self, tag):
        if not any(node["tag"] == tag for node in self.stack[1:]):
            return
        while len(self.stack) > 1:
            node = self.stack.pop()
            self.settle(node)
            if node["tag"] == tag:
                break

    def close(self):
        super().close()
        while self.stack:
            self.settle(self.stack.pop())


def redundant_tags(blocks):
    total = 0
    for block in blocks:
        parser = RedundantTags()
        parser.feed(block)
        parser.close()
        total += parser.count
    return total


def html_errors(blocks):
    errors = []
    for block in blocks:
        checker = Checker()
        checker.feed(block)
        errors += checker.finish()
    return errors


def answer_blocks(answer):
    """HTML blocks of an answer: its ```html blocks, unlabelled ``` blocks that start with markup,
    or the whole answer if it is unfenced markup."""
    blocks = HTML_BLOCK.findall(answer) + PLAIN_HTML_BLOCK.findall(answer)
    if not blocks and answer.lstrip().startswith("<") and TAG.search(answer):
        blocks = [answer]
    return blocks


def check_answer(answer, truncated=False):
    """Run every check on one answer (without any thinking)."""
    answer = answer.strip()
    blocks = answer_blocks(answer)
    errors = html_errors(blocks)
    bare = [len(re.findall(r"<(?:div|span)>", run)) for block in blocks for run in BARE_STACK.findall(block)]
    stacks = [len(re.findall(r"<(?:div|span)\b", run)) for block in blocks for run in ANY_STACK.findall(block)]
    deepest = max(stacks, default=0)
    return {
        "truncated": truncated,
        "html_blocks": len(blocks),
        "html_errors": sorted(set(errors)),
        # A <span> around a block element breaks the HTML standard but renders fine, so it is allowed here.
        "html_ok": (not [e for e in errors if not e.endswith("inside <span>")] and deepest <= MAX_STACK)
        if blocks else None,
        "max_bare_stack": max(bare, default=0),
        "max_wrapper_stack": deepest,
        "wrapper_tags": sum(len(re.findall(r"<(?:div|span)\b", block)) for block in blocks),
        "redundant_tags": redundant_tags(blocks),
        "empty_class_tags": sum(len(EMPTY_CLASS.findall(block)) for block in blocks),
    }
