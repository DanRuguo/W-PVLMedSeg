import re
from typing import Sequence, Union

_TEXT = Union[str, Sequence[str]]

_HFLIP_SWAP_PAIRS = [
    (r"\bleft\s*[- ]?sided\b", "right-sided"),
    (r"\bright\s*[- ]?sided\b", "left-sided"),
    (r"\bleft\s*[- ]?side\b", "right side"),
    (r"\bright\s*[- ]?side\b", "left side"),
    (r"\bleft\s*[- ]?lobe\b", "right lobe"),
    (r"\bright\s*[- ]?lobe\b", "left lobe"),
    (r"\bleft\s*[- ]?lung\b", "right lung"),
    (r"\bright\s*[- ]?lung\b", "left lung"),
    (r"\bleft\s*[- ]?breast\b", "right breast"),
    (r"\bright\s*[- ]?breast\b", "left breast"),
    (r"\bleft\s*[- ]?kidney\b", "right kidney"),
    (r"\bright\s*[- ]?kidney\b", "left kidney"),
    (r"\bleft\s*[- ]?ovary\b", "right ovary"),
    (r"\bright\s*[- ]?ovary\b", "left ovary"),
    (r"\bleft\s*[- ]?hemi\w*\b", "right-hemi"),
    (r"\bright\s*[- ]?hemi\w*\b", "left-hemi"),
    (r"\bleft\b", "right"),
    (r"\bright\b", "left"),
]

_VFLIP_SWAP_PAIRS = [
    (r"\bupper\b", "lower"),
    (r"\blower\b", "upper"),
    (r"\bsuperior\b", "inferior"),
    (r"\binferior\b", "superior"),
]

_DIRECTION_PATTERNS = [pat for pat, _ in _HFLIP_SWAP_PAIRS] + [pat for pat, _ in _VFLIP_SWAP_PAIRS]


def _case_code(src: str) -> str:
    if src.isupper():
        return 'upper'
    if src[:1].isupper():
        return 'title'
    return 'lower'


def _apply_case(dst: str, code: str) -> str:
    if code == 'upper':
        return dst.upper()
    if code == 'title':
        return dst[:1].upper() + dst[1:]
    return dst


def _swap_once(text: str, pairs):
    out = text
    stash = {}
    counter = 0
    for idx, (pat, repl) in enumerate(pairs):
        def _repl_fn(match, repl=repl):
            nonlocal counter
            key = f"__SWAP_{idx}_{counter}__"
            counter += 1
            stash[key] = _apply_case(repl, _case_code(match.group(0)))
            return key
        out = re.sub(pat, _repl_fn, out, flags=re.IGNORECASE)
    for key, value in stash.items():
        out = out.replace(key, value)
    return out


def has_direction_words(text: str) -> bool:
    if not isinstance(text, str) or not text:
        return False
    return any(re.search(pat, text, flags=re.IGNORECASE) for pat in _DIRECTION_PATTERNS)


def prompt_aware_hflip_text(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text
    return _swap_once(text, _HFLIP_SWAP_PAIRS)


def prompt_aware_vflip_text(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text
    return _swap_once(text, _VFLIP_SWAP_PAIRS)


def maybe_swap_text_for_flip(text: str, horizontal: bool = False, vertical: bool = False) -> str:
    out = text
    if horizontal:
        out = prompt_aware_hflip_text(out)
    if vertical:
        out = prompt_aware_vflip_text(out)
    return out


def maybe_swap_batch_text_for_flip(texts: _TEXT, horizontal: bool = False, vertical: bool = False):
    if isinstance(texts, str):
        return maybe_swap_text_for_flip(texts, horizontal=horizontal, vertical=vertical)
    return [maybe_swap_text_for_flip(t, horizontal=horizontal, vertical=vertical) for t in texts]
