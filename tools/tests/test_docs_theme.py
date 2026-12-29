import re
from pathlib import Path


CUSTOM_CSS = Path(__file__).resolve().parents[2] / "docs" / "_static" / "custom.css"


def test_dark_plotly_output_container_is_transparent():
    css = CUSTOM_CSS.read_text(encoding="utf-8")
    rule = re.search(
        r'html\[data-theme="dark"\]\s+'
        r"div\.output\.text_html:has\(\.plotly-graph-div\)\s*\{([^}]*)\}",
        css,
    )

    assert rule is not None
    assert re.search(r"background-color\s*:\s*transparent\s*;", rule.group(1))
