"""The package must stay importable on Python 3.10 (the lab PC's interpreter).

Python 3.12's tokenizer accepts PEP 701 f-strings (the same quote nested inside
a replacement field, backslashes in expressions), which are syntax errors on
3.10/3.11.  Tokenize every module and reject them.
"""

from __future__ import annotations

import io
import tokenize
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
FILES = sorted(PKG.rglob("*.py")) + [PKG.parent / "microscopy" / "position_viewer" / "experiment_types.py"]


def _pep701_violations(source: str) -> list:
    if not hasattr(tokenize, "FSTRING_START"):  # < 3.12: the parser itself enforces it
        compile(source, "<check>", "exec")
        return []
    def delim(text: str) -> str:
        body = text.lstrip("rRfFbBuU")
        return body[:3] if body[:3] in ('"""', "'''") else body[:1]

    def clashes(inner: str, outer: str) -> bool:
        # Before 3.12 an expression may not contain the outer delimiter; inside a
        # triple-quoted f-string a single quote of the same kind is fine.
        return inner == outer if len(outer) == 3 else inner[0] == outer

    bad = []
    stack = []  # delimiter of each open f-string
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.FSTRING_START:
            d = delim(tok.string)
            if stack and clashes(d, stack[-1]):
                bad.append((tok.start[0], "nested f-string reuses the outer quote"))
            stack.append(d)
        elif tok.type == tokenize.FSTRING_END:
            stack.pop()
        elif stack and tok.type == tokenize.STRING:
            if clashes(delim(tok.string), stack[-1]):
                bad.append((tok.start[0], "string inside an f-string reuses the outer quote"))
        elif stack and tok.type == tokenize.OP and tok.string == "\\":
            bad.append((tok.start[0], "backslash inside an f-string expression"))
    return bad


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(PKG.parent)))
def test_no_pep701_fstrings(path):
    assert _pep701_violations(path.read_text(encoding="utf-8")) == []


def test_checker_catches_nested_quotes():
    if not hasattr(tokenize, "FSTRING_START"):
        pytest.skip("needs the 3.12 tokenizer")
    assert _pep701_violations('x = f"{d["k"]}"\n')
    assert not _pep701_violations("x = f\"{d['k']}\"\n")
    assert not _pep701_violations('x = f"""{"".join(y)}"""\n')
    assert _pep701_violations('x = f"""{"""a"""}"""\n')
