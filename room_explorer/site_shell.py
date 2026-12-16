"""Assemble the shared viewer around the local or hosted room picker."""

from __future__ import annotations

from pathlib import Path
from string import Template


def render_shell(web: Path, hosted_picker: Path | None = None) -> str:
    hosted = hosted_picker is not None
    picker = hosted_picker if hosted else web / 'landing.html'
    template = Template((web / 'index.html').read_text(encoding='utf-8'))
    return template.substitute(
        base='./' if hosted else '/',
        deployment=' data-static' if hosted else '',
        theme='#151614' if hosted else '#1f7f80',
        fonts=('Geist:wght@400;500;600;650;700&family=Instrument+Serif' if hosted
               else 'DotGothic16&family=Pixelify+Sans:wght@500;700'),
        picker=picker.read_text(encoding='utf-8').rstrip(),
    )
