from src.tokenizer.latex_tokenizer import detokenize

PLACEHOLDER = "\\square"

PRESERVED_STRUCTURAL = {
    "\\frac", "\\sqrt", "^", "_", "{", "}", "(", ")", "[", "]",
    "\\left(", "\\right)", "\\left[", "\\right]",
    "\\langle", "\\rangle", "\\lfloor", "\\rfloor", "\\lceil", "\\rceil",
    "|", "\\|", "\\{", "\\}",
    "\\int", "\\iint", "\\oint", "\\sum", "\\prod", "\\lim",
    "\\sin", "\\cos", "\\tan", "\\csc", "\\sec", "\\cot", "\\log", "\\ln", "\\exp",
    "\\hat", "\\tilde", "\\overline", "\\underline", "\\dot", "\\vec",
    "\\begin", "\\end", "&", "\\\\", "\\,", "\\;",
}

PRESERVED_OPERATORS = {
    "+", "-", "=", "*", "/", ",", ";", ":", "!", "<", ">",
    "\\cdot", "\\times", "\\div", "\\pm", "\\mp",
    "\\le", "\\ge", "\\ne", "\\neq", "\\approx", "\\equiv", "\\sim",
    "\\simeq", "\\cong", "\\propto", "\\triangleq", "\\ll", "\\gg",
    "\\to", "\\rightarrow", "\\leftarrow", "\\longrightarrow",
    "\\Rightarrow", "\\Leftrightarrow", "\\iff", "\\mapsto",
    "\\hookrightarrow", "\\rightleftharpoons",
    "\\in", "\\notin", "\\subset", "\\subseteq", "\\supset", "\\supseteq",
    "\\cup", "\\cap", "\\bigcup", "\\neg", "\\wedge", "\\vee",
    "\\oplus", "\\otimes", "\\bigoplus", "\\ominus", "\\perp", "\\circ",
}

PRESERVED_TOKENS = PRESERVED_STRUCTURAL | PRESERVED_OPERATORS


def _is_differential_d(tokens: list[str], idx: int, seen_integral: bool) -> bool:
    """Detect differential prefix 'd' in patterns like dx, dt, dy, d\\theta."""
    if tokens[idx] != "d" or idx + 1 >= len(tokens):
        return False
    nxt = tokens[idx + 1]
    is_var = (len(nxt) == 1 and nxt.isalpha()) or (nxt.startswith("\\") and nxt[1:].isalpha())
    if not is_var:
        return False
    if idx == 0:
        return False
    prev = tokens[idx - 1]
    if seen_integral and prev in {"\\,", "\\;", ")", "}", "]", "{"}:
        return True
    if prev in {"{", "/"} and idx >= 2 and tokens[idx - 2] in {"\\frac", "/"}:
        return True
    if prev in {"\\,", "\\;"}:
        return True
    return False


def to_structure_skeleton(tokens: list[str]) -> list[str]:
    """
    Convert a full LaTeX token list into a Structure Skeleton token list:
      - Preserves 2D layout tokens, operators, functions, and differential 'd' prefixes
      - Collapses contiguous leaf operands (variables, numbers, constants) into a single \\square
      - Keeps \\begin{env} / \\end{env} environment names intact
    """
    out: list[str] = []
    seen_integral = False
    in_env_name = False
    env_brace_depth = 0
    in_operand_run = False

    for i, tok in enumerate(tokens):
        if tok in {"\\int", "\\iint", "\\oint"}:
            seen_integral = True

        # Preserve \begin{pmatrix} / \end{pmatrix} contents verbatim
        if tok in {"\\begin", "\\end"}:
            in_env_name = True
            env_brace_depth = 0
            in_operand_run = False
            out.append(tok)
            continue

        if in_env_name:
            out.append(tok)
            if tok == "{":
                env_brace_depth += 1
            elif tok == "}":
                env_brace_depth -= 1
                if env_brace_depth <= 0:
                    in_env_name = False
            continue

        if _is_differential_d(tokens, i, seen_integral):
            in_operand_run = False
            out.append("d")
            continue

        if tok in PRESERVED_TOKENS:
            in_operand_run = False
            out.append(tok)
        else:
            if not in_operand_run:
                out.append(PLACEHOLDER)
                in_operand_run = True

    return out


def to_hybrid_skeleton(
    tokens: list[str],
    probs: list[float],
    threshold: float = 0.75,
) -> list[str]:
    """
    Hybrid Confidence Mode:
      - Always preserves structural & operator tokens
      - Replaces any leaf operand token whose probability < threshold with \\square
    """
    if len(tokens) != len(probs):
        raise ValueError(f"Length mismatch: {len(tokens)} tokens vs {len(probs)} probs")

    out: list[str] = []
    seen_integral = False
    in_env_name = False
    env_brace_depth = 0

    for i, (tok, prob) in enumerate(zip(tokens, probs)):
        if tok in {"\\int", "\\iint", "\\oint"}:
            seen_integral = True

        if tok in {"\\begin", "\\end"}:
            in_env_name = True
            env_brace_depth = 0
            out.append(tok)
            continue

        if in_env_name:
            out.append(tok)
            if tok == "{":
                env_brace_depth += 1
            elif tok == "}":
                env_brace_depth -= 1
                if env_brace_depth <= 0:
                    in_env_name = False
            continue

        if _is_differential_d(tokens, i, seen_integral):
            out.append("d")
        elif tok in PRESERVED_TOKENS or prob >= threshold:
            out.append(tok)
        else:
            out.append(PLACEHOLDER)

    return out


def skeleton_to_latex(tokens: list[str]) -> str:
    return detokenize(to_structure_skeleton(tokens))


def hybrid_to_latex(tokens: list[str], probs: list[float], threshold: float = 0.75) -> str:
    return detokenize(to_hybrid_skeleton(tokens, probs, threshold=threshold))