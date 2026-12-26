"""Unit tests for static/markdown.js, run through Node (skipped if Node isn't installed).

Run from the project root:
    python -m pytest tests/unit/test_markdown_js.py -v
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
MARKDOWN_JS = Path(__file__).resolve().parents[2] / "static" / "markdown.js"

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

CASES = {
    # Headings
    "#### Title": "<h4>Title</h4>",
    "# One\n## Two ##": "<h1>One</h1><h2>Two</h2>",
    "### **Bold** title\ntext": "<h3><strong>Bold</strong> title</h3><p>text</p>",
    "# C#": "<h1>C#</h1>",
    "#hashtag": "<p>#hashtag</p>",
    # Inline
    "a **b** *c* _d_ ***e*** ~~f~~": (
        "<p>a <strong>b</strong> <em>c</em> <em>d</em> <strong><em>e</em></strong> <del>f</del></p>"),
    "**bold with *italic* inside**": "<p><strong>bold with <em>italic</em> inside</strong></p>",
    "snake_case_name and 2*3*4": "<p>snake_case_name and 2*3*4</p>",
    "run `a_b **c** <x>`": "<p>run <code>a_b **c** &lt;x&gt;</code></p>",
    r"\*not italic\*": "<p>*not italic*</p>",
    "one\ntwo\n\nthree": "<p>one<br>two</p><p>three</p>",
    # Lists
    "* a\n* b": "<ul><li>a</li><li>b</li></ul>",
    "- a\n  - b\n- c": "<ul><li>a<ul><li>b</li></ul></li><li>c</li></ul>",
    "1. a\n   - b\n2. c": "<ol><li>a<ul><li>b</li></ul></li><li>c</li></ol>",
    "1. a\n\n2. b": "<ol><li>a</li><li>b</li></ol>",
    "3. c\n4. d": '<ol start="3"><li>c</li><li>d</li></ol>',
    "Intro:\n- a\n\nAfter": "<p>Intro:</p><ul><li>a</li></ul><p>After</p>",
    "1. a\n- b": "<ol><li>a</li></ol><ul><li>b</li></ul>",
    # Other blocks
    "a\n\n---\n\nb": "<p>a</p><hr><p>b</p>",
    "> quote\n> more": "<blockquote><p>quote<br>more</p></blockquote>",
    "```python\nif a < b:\n    # note\n```\ndone": (
        "<pre><code>if a &lt; b:\n    # note</code></pre><p>done</p>"),
    "| a | b |\n|---|--:|\n| 1 | **2** |": (
        '<div class="table-wrap"><table><thead><tr><th>a</th>'
        '<th style="text-align:right">b</th></tr></thead><tbody><tr><td>1</td>'
        '<td style="text-align:right"><strong>2</strong></td></tr></tbody></table></div>'),
    # Half-streamed replies
    "```js\nlet a": "<pre><code>let a</code></pre>",
    "some **unfinished": "<p>some **unfinished</p>",
    "| a | b |": "<p>| a | b |</p>",
    "": "",
    # Links
    "[a_b_c](https://x.com/a_(b)_c?d=1&e=2)": (
        '<p><a href="https://x.com/a_(b)_c?d=1&amp;e=2" target="_blank" '
        'rel="noopener noreferrer" class="source-link">a_b_c</a></p>'),
    # Injection attempts stay text
    "<img src=x onerror=alert(1)>": "<p>&lt;img src=x onerror=alert(1)&gt;</p>",
    "[x](javascript:alert(1))": "<p>[x](javascript:alert(1))</p>",
    '[x](https://a"onclick="b)': (
        '<p><a href="https://a&quot;onclick=&quot;b" target="_blank" '
        'rel="noopener noreferrer" class="source-link">x</a></p>'),
    "```\n</code><script>x</script>\n```": (
        "<pre><code>&lt;/code&gt;&lt;script&gt;x&lt;/script&gt;</code></pre>"),
}


def _render(texts):
    """Render every text in one Node process (starting Node is the slow part)."""
    script = (
        "const { formatText } = require(process.argv[1]);"
        "const texts = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        "process.stdout.write(JSON.stringify(texts.map(formatText)));"
    )
    result = subprocess.run([NODE, "-e", script, str(MARKDOWN_JS)], input=json.dumps(texts),
                            capture_output=True, encoding="utf-8", check=False, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def rendered():
    return dict(zip(CASES, _render(list(CASES)), strict=True))


@pytest.mark.parametrize("markdown", list(CASES))
def test_renders(rendered, markdown):
    assert rendered[markdown] == CASES[markdown]


def test_every_streamed_prefix_renders():
    """formatText runs after each token, so no partial reply may throw or hang."""
    reply = "\n\n".join(CASES)
    prefixes = [reply[:n] for n in range(len(reply) + 1)]
    assert len(_render(prefixes)) == len(prefixes)
