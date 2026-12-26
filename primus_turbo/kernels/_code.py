###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What a file says to a compiler or an interpreter, without what it says to a reader.

``code(path)`` is what a hash of a file is made of (``_records.source_hash``, ``harness_hash``). Two files
with the same ``code`` build and run the same, so editing a comment, a docstring or the way lines are
wrapped keeps the records of every Cell that uses the file. Whatever is not certain to be without effect
counts: the order of imports and includes, a file type not listed here, a file that cannot be read as
what its name says.

- **Python**: the tokens, without comments, docstrings (any statement that is only a string) and blank
  lines. How deep a block is indented does not count, that it is does.
- **C, C++, HIP**: the tokens, without comments. A preprocessor line keeps its end and its spaces,
  where they have a meaning. (The text a macro makes of its argument with ``#`` would show the spaces.)
- **Shell**: the lines, without blank ones and those that are a comment. A script with a here-document or
  a quote over several lines counts as it is.
- **Everything else**: the bytes.

The result is the same for every Python version, since a record made with one is read with another.
"""

import io
import re
import tokenize
from pathlib import Path

__all__ = ["code", "is_prose"]

_SEPARATOR = "\0"
_C_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hh", ".hip", ".hpp")

# A string that does nothing as a statement; an f-string runs what is in its braces.
_PLAIN_STRING = re.compile(r"(?:[rRuUbB]{0,2})['\"]")

_C_TOKEN = re.compile(
    r"""
      (?P<string>(?:u8|[uUL])?R"(?P<mark>[^()\\\s"]{0,16})\(.*?\)(?P=mark)"\w*   # raw
                |(?:u8|[uUL])?"(?:[^"\\\n]|\\.)*"\w*
                |(?:u8|[uUL])?'(?:[^'\\\n]|\\.)*'\w*)
    | (?P<comment>//(?:\\\r?\n|[^\n])*|/\*.*?\*/)
    | (?P<space>(?:[ \t\r\f\v]|\\\r?\n)+)
    | (?P<newline>\n)
    | (?P<number>\.?[0-9](?:[eEpP][+-]|'\w|[\w.])*)
    | (?P<word>[^\W\d]\w*)
    | (?P<operator><<=|>>=|<=>|\.\.\.|->\*|::|->|\+\+|--|<<|>>|[<>=!+\-*/%&|^]=|&&|\|\||\#\#|\.\*)
    | (?P<other>.)
    """,
    re.VERBOSE | re.DOTALL,
)


def is_prose(path):
    """Whether a file is for a reader only: a license, a README."""
    path = Path(path)
    return path.suffix == ".md" or path.stem == "LICENSE"


def code(path):
    """The bytes that stand for ``path`` in a hash."""
    path = Path(path)
    raw = path.read_bytes()
    reduce = _python if path.suffix == ".py" else _c if path.suffix in _C_SUFFIXES else None
    reduce = _shell if path.suffix == ".sh" else reduce
    if reduce is None:
        return raw
    try:
        return reduce(raw.decode("utf-8")).encode("utf-8")
    except (UnicodeDecodeError, SyntaxError, tokenize.TokenError):  # IndentationError is a SyntaxError
        return raw


def _python(text):
    lines, line, offsets = [], [], [0]
    for row in text.split("\n"):
        offsets.append(offsets[-1] + len(row) + 1)

    def end_line():
        if not all(map(_PLAIN_STRING.match, line)):
            lines.append(_SEPARATOR.join(line))
        line.clear()

    formatted = []  # where each open f-string began: from Python 3.12 its parts are tokens of their own
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        name = tokenize.tok_name[token.type]
        if name in ("FSTRING_START", "TSTRING_START"):
            formatted.append(offsets[token.start[0] - 1] + token.start[1])
        elif name in ("FSTRING_END", "TSTRING_END"):
            start = formatted.pop()
            if not formatted:
                line.append(text[start : offsets[token.end[0] - 1] + token.end[1]])
        elif formatted or token.type in (tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER):
            continue
        elif token.type == tokenize.NEWLINE:
            end_line()
        elif token.type in (tokenize.INDENT, tokenize.DEDENT):
            lines.append(name)
        elif token.type == tokenize.ERRORTOKEN:
            raise SyntaxError(f"not a Python token: {token.string!r}")
        else:
            line.append(token.string)
    end_line()
    return "\n".join(lines)


def _c(text):
    tokens, directive, line_start = [], False, True
    for match in _C_TOKEN.finditer(text):
        kind, value = match.lastgroup, match.group()
        if kind == "newline":
            if directive:
                tokens.append("\n")
            directive, line_start = False, True
        elif kind in ("space", "comment"):
            if directive and tokens[-1] != " ":
                tokens.append(" ")
        else:
            if line_start and value == "#":
                if tokens and tokens[-1] != "\n":
                    tokens.append("\n")
                directive = True
            line_start = False
            tokens.append(value)
    return _SEPARATOR.join(tokens).replace(f" {_SEPARATOR}\n", "\n")


def _shell(text):
    kept, continued = [], False
    for line in text.split("\n"):
        if not continued and (not line.strip() or line.lstrip().startswith("#")):
            continue
        if "<<" in line or line.count("'") % 2 or line.count('"') % 2:
            return text
        kept.append(line)
        continued = line.endswith("\\")
    return "\n".join(kept)
