"""Turns a model's raw output into a final answer, with one rule for every model and generator.

Which part of the output is read (docs/CONTRACTS.md section 3):
  - a plain-frame response (base models) is cut at the first "\\nUser:", where the model starts writing
    the next turn of the conversation itself; the answer turn then counts as finished, not truncated
  - if the response contains </think>, only the text after the last </think> is read, so a draft
    answer inside the reasoning never counts; without </think>, the whole response is read
  - in that text, the last <answer>...</answer> block is the answer; if a prose mention of the tag
    ("inside `<answer>` tags is:") opened the match, only the text after the last "<answer>" in it counts
  - a finished response with no closed <answer>...</answer> block at all, whose final <answer> is never closed
    (a ``` fence instead of </answer>), is read up to the fence or a blank line, but only if that text is a
    complete answer; otherwise nothing changes. It never overrides a closed answer.

Every output gets a status:
  ok          an answer was parsed
  truncated   the model hit the token limit (finish reason "length"); if a complete answer block came
              before the cut it is still parsed and scored, so truncation is visible but not double-counted
  no_answer   finished but gave no answer tags
  malformed   tags present but the content could not be parsed
  boxed_only  no answer tags, but a \\boxed{...} answer; it scores 0 in the main score, and the parsed
              boxed answer is returned so score.py can check it for the correct_lenient column
A response cut off by the token limit is truncated even if it holds a \\boxed{...}.
"""

import re

ANSWER_BLOCK = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
OPEN_TAG = re.compile(r"<answer>", re.IGNORECASE)
CLOSE_TAG = re.compile(r"</answer>", re.IGNORECASE)
_TAIL_END = re.compile(r"```|\n[ \t]*\n")  # where an unclosed final answer stops: a fence or a blank line
THINK_END = re.compile(r"</think>", re.IGNORECASE)
PLAIN_FRAME_NEXT_TURN = "\nUser:"  # prompts.PLAIN_FRAME's user marker
BOXED = "\\boxed{"

# Characters allowed in a Futoshiki answer besides digits: separators, and inequality symbols a model
# may copy from the puzzle layout (stripped before reading numbers). Reasoning Gym draws vertical signs
# as ∧/∨; "^" and the letter "v" (lower case only, no other letter) are their ASCII copies.
_GRID_NOISE = re.compile(r"[,\s<>∧∨^v|]+")
_GRID_ALLOWED = re.compile(r"^[\d,\s<>∧∨^v|\[\]]*$")
_ROW_LABEL = re.compile(r"^[ \t]*row[ \t]*\d+[ \t]*[:.)\-]?", re.IGNORECASE | re.MULTILINE)
_MD_RULE = re.compile(r"^[ \t]*\|?[ \t:|-]*-[ \t:|-]*\|?[ \t]*$", re.MULTILINE)  # |---|---|
_INNER_BRACKETS = re.compile(r"\[([^\[\]]*)\]")
_LATEX_ENV = re.compile(r"\\(?:begin|end)\{[a-z*]*\}(?:\{[^{}]*\})?")
_SYMBOLS = {
    "×": "*",
    "÷": "/",
    "−": "-",
    "–": "-",
    "·": "*",
    "\\times": "*",
    "\\div": "/",
    "\\cdot": "*",
    "\\left": "",
    "\\right": "",
    "\\[": "",
    "\\]": "",
    "\\(": "",
    "\\)": "",
    "$": "",
}
_FRAC = re.compile(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}")
_TIMES_X = re.compile(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])")
_EXPR_ALLOWED = re.compile(r"^[\d+\-*/()\s]+$")
_OPERATOR = re.compile(r"[+\-*/]")
# The claimed side of "expr = ...": at most one number (sign and decimals allowed) plus text with no other
# digit and no + - * /, such as "100 ✓", "100, which is the target", "(100)" or "Target: 100".
_CLAIMED = re.compile(r"^[^\d+\-*/]*(?:[+-]?\d+(?:\.\d+)?\.?[^\d+\-*/]*)?$")


def _braced(text, start):
    """The content of the {...} group whose opening brace is at text[start - 1], or None if unclosed."""
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return None


def last_boxed(text):
    """Content of the last complete \\boxed{...} in text (nested braces allowed), or None."""
    pos = text.rfind(BOXED)
    while pos != -1:
        content = _braced(text, pos + len(BOXED))
        if content is not None:
            return content
        pos = text.rfind(BOXED, 0, pos)
    return None


def _without_boxes(text):
    """text with every complete \\boxed{...} removed, so --fallback can never read a boxed answer."""
    while (content := last_boxed(text)) is not None:
        start = text.rfind(BOXED + content + "}")
        text = text[:start] + " " + text[start + len(BOXED) + len(content) + 1 :]
    if BOXED in text:  # an unclosed \\boxed{... runs to the end of the text
        text = text[: text.find(BOXED)]
    return text


def _unbox(block):
    """\\boxed{X} written inside answer tags is read as X (the last one, if there are several)."""
    content = last_boxed(block) if BOXED in block else None
    return block if content is None else content


def _strip_fence(block):
    """Removes a Markdown code fence, including a language tag such as ```text."""
    block = block.strip()
    if block.startswith("```"):
        block = re.sub(r"^```[^\n]*\n?", "", block)
        block = re.sub(r"\n?```$", "", block)
    return block.strip().strip("`").strip()


def last_answer_block(text):
    blocks = ANSWER_BLOCK.findall(text)
    if not blocks:
        return None
    # a prose mention such as "inside `<answer>` tags is:" opens the match early: keep the last tag's content
    return OPEN_TAG.split(blocks[-1])[-1]


def unclosed_final_answer(text):
    """The text after a final <answer> that is never closed, up to a ``` fence or a blank line, or None."""
    opens = list(OPEN_TAG.finditer(text))
    if not opens or CLOSE_TAG.search(text, opens[-1].end()):
        return None
    return _TAIL_END.split(text[opens[-1].end() :].lstrip(), maxsplit=1)[0]


def answer_region(text, plain_frame=False):
    """The part of the output an answer is read from, and whether a plain-frame cut happened."""
    cut = False
    if plain_frame and PLAIN_FRAME_NEXT_TURN in text:
        text, cut = text.split(PLAIN_FRAME_NEXT_TURN, 1)[0], True
    ends = list(THINK_END.finditer(text))
    if ends:
        text = text[ends[-1].end() :]
    return text, cut


def parse_futoshiki_block(block, n):
    """n rows of n integers. Tolerated: commas, semicolons, brackets, row labels, code fences, Markdown
    tables and LaTeX arrays.

    One comma-separated line is accepted: SynLogic trained its model to answer "[[1 2 3,2 3 1,3 1 2]]".
    So is a list of lists, "[[1, 2, 3], [2, 3, 1], [3, 1, 2]]".
    """
    block = _strip_fence(_unbox(block))
    if "\\" in block:  # LaTeX array or matrix: rows end in \\, cells are split by &
        block = _LATEX_ENV.sub(" ", block).replace("\\\\", "\n").replace("&", " ")
    block = _MD_RULE.sub("", _ROW_LABEL.sub("", block)).replace(";", "\n")
    inner = [r for r in _INNER_BRACKETS.findall(block) if re.search(r"\d", r)]
    if len(inner) == n and all(_GRID_ALLOWED.match(r) for r in inner):
        lines = inner  # a list of lists
    else:
        if not _GRID_ALLOWED.match(block):
            return None
        block = block.replace("[", " ").replace("]", " ").strip()
        lines = [ln for ln in block.splitlines() if re.search(r"\d", ln)]
        if len(lines) == 1 and "," in lines[0]:
            lines = lines[0].split(",")
            if len(lines) != n:
                return None
    grid = []
    for ln in lines:
        tokens = [t for t in _GRID_NOISE.split(ln) if t]
        if len(tokens) == n and all(t.isdigit() for t in tokens):
            grid.append([int(t) for t in tokens])
        elif len(tokens) == 1 and len(tokens[0]) == n and n < 10:
            grid.append([int(ch) for ch in tokens[0]])  # "1234" style rows
        else:
            return None
    return grid if len(grid) == n else None


def parse_countdown_block(block):
    expr = _strip_fence(_unbox(block))
    for sym, rep in _SYMBOLS.items():
        expr = expr.replace(sym, rep)
    while _FRAC.search(expr):
        expr = _FRAC.sub(r"(\1)/(\2)", expr)
    expr = expr.replace("{", "(").replace("}", ")")
    expr = _TIMES_X.sub(" * ", expr)
    if expr.count("=") > 1:  # a chain of steps such as "7 - 3 = 4, 4 * 25 = 100" is not one expression
        return None
    if "=" in expr:  # "expr = target", "target = expr" or "x = expr": keep the side with an operator
        sides = [s for s in expr.split("=") if s.strip()]
        with_op = [i for i, s in enumerate(sides) if _OPERATOR.search(s)]
        keep = (with_op or [0])[0]
        expr = sides[keep] if sides else ""
        # the other side may only be a claimed value or a name; "7 - 3 = 4, 4 * 25" is a chain of steps
        # Markdown bold is stripped on the claimed side only: in the expression "**" is a power
        if any(not _CLAIMED.match(s.replace("**", "")) for i, s in enumerate(sides) if i != keep):
            return None
    expr = expr.strip().rstrip(".").strip()
    if not expr or not _EXPR_ALLOWED.match(expr):
        return None
    return expr


def _parse_block(task, block, n):
    return parse_futoshiki_block(block, n) if task == "futoshiki" else parse_countdown_block(block)


def _fallback(task, text, n):
    """Off by default: the last grid or expression in the text when there are no tags."""
    if task == "futoshiki":
        lines = text.splitlines()
        for end in range(len(lines), n - 1, -1):
            grid = parse_futoshiki_block("\n".join(lines[end - n : end]), n)
            if grid:
                return grid
        return None
    candidates = re.findall(r"[\d(][\d+\-*/()\s]*[\d)]", text)
    for cand in reversed(candidates):
        if re.search(r"[+\-*/]", cand):
            return cand.strip()
    return None


def parse(task, text, finish_reason, n=None, fallback=False, plain_frame=False):
    """Returns (answer, status). answer is a grid (Futoshiki), an expression string (Countdown) or None.

    plain_frame: the model was prompted with prompts.PLAIN_FRAME (config format "plain").
    For status boxed_only, answer is the parsed boxed answer: it must not count in the main score.
    """
    region, cut = answer_region(text, plain_frame)
    truncated = finish_reason == "length" and not cut
    if not truncated and not ANSWER_BLOCK.search(region):  # never overrides a closed answer
        tail = unclosed_final_answer(region)
        if tail is not None:
            answer = _parse_block(task, tail, n)
            if answer is not None:  # only a complete answer is taken; otherwise the rules below apply
                return answer, "ok"
    block = last_answer_block(region)
    if block is None:
        if not truncated:
            boxed = last_boxed(region)
            if boxed is not None:
                return _parse_block(task, boxed, n), "boxed_only"
        # a \boxed{} answer counts in correct_lenient only, so the fallback never sees one
        answer = _fallback(task, _without_boxes(region), n) if fallback else None
        if answer is not None:
            return answer, "truncated" if truncated else "ok"
        return None, "truncated" if truncated else "no_answer"
    answer = _parse_block(task, block, n)
    if truncated:
        return answer, "truncated"
    return answer, "ok" if answer is not None else "malformed"
