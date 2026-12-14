import re

PAD_TOKEN = "[PAD]"
SOS_TOKEN = "[SOS]"
EOS_TOKEN = "[EOS]"
UNK_TOKEN = "[UNK]"
SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

# Match \left( \right) \left[ \right] as atomic tokens first, then LaTeX commands, escaped chars, or single non-space chars
TOKEN_RE = re.compile(r"\\left\(|\\right\)|\\left\[|\\right\]|\\[a-zA-Z]+|\\[^a-zA-Z\s]|\S")

FUNCTION_NAMES = ("sin", "cos", "tan", "csc", "sec", "cot", "log", "ln", "exp", "lim")
PLAIN_FUNC_RE = re.compile(r"(?<![a-zA-Z\\])(" + "|".join(FUNCTION_NAMES) + r")(?![a-zA-Z])")

VOCAB_TOKENS = SPECIAL_TOKENS + [
    # Digits
    *"0123456789",
    # Lowercase & uppercase ASCII
    *"abcdefghijklmnopqrstuvwxyz",
    *"ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    # Delimiters, structural & punctuation
    "{", "}", "^", "_", "(", ")", "[", "]", "|",
    "+", "-", "=", "*", "/", ",", ".", ":", ";", "!", "?", "<", ">", "&", "#", "'",
    "\\", "\\\\", "\\{", "\\}", "\\|", "\\#", "\\,", "\\;",
    "\\left(", "\\right)", "\\left[", "\\right]",
    "\\langle", "\\rangle", "\\lfloor", "\\rfloor", "\\lceil", "\\rceil",
    # Structural Math Commands
    "\\frac", "\\sqrt", "\\int", "\\iint", "\\oint", "\\sum", "\\prod", "\\lim",
    "\\begin", "\\end",
    # Functions
    "\\sin", "\\cos", "\\tan", "\\csc", "\\sec", "\\cot", "\\log", "\\ln", "\\exp",
    # Greek lowercase & uppercase
    "\\alpha", "\\beta", "\\gamma", "\\delta", "\\epsilon", "\\varepsilon", "\\zeta",
    "\\eta", "\\theta", "\\vartheta", "\\iota", "\\kappa", "\\lambda", "\\mu", "\\nu",
    "\\xi", "\\pi", "\\rho", "\\sigma", "\\varsigma", "\\tau", "\\upsilon", "\\phi",
    "\\varphi", "\\chi", "\\psi", "\\omega",
    "\\Gamma", "\\Delta", "\\Theta", "\\Lambda", "\\Xi", "\\Pi", "\\Sigma",
    "\\Upsilon", "\\Phi", "\\Psi", "\\Omega",
    # Operators, relations, arrows & symbols
    "\\cdot", "\\times", "\\div", "\\pm", "\\mp", "\\le", "\\ge", "\\ne", "\\neq",
    "\\approx", "\\equiv", "\\sim", "\\simeq", "\\cong", "\\propto", "\\triangleq",
    "\\ll", "\\gg", "\\to", "\\rightarrow", "\\leftarrow", "\\longrightarrow",
    "\\Rightarrow", "\\Leftrightarrow", "\\iff", "\\mapsto", "\\hookrightarrow",
    "\\rightleftharpoons", "\\infty", "\\partial", "\\nabla", "\\prime",
    "\\forall", "\\exists", "\\in", "\\notin", "\\subset", "\\subseteq",
    "\\supset", "\\supseteq", "\\cup", "\\cap", "\\bigcup", "\\emptyset",
    "\\neg", "\\wedge", "\\vee", "\\oplus", "\\otimes", "\\bigoplus", "\\ominus",
    "\\perp", "\\angle", "\\circ", "\\dagger", "\\top", "\\models", "\\Vdash",
    "\\hbar", "\\aleph", "\\backslash",
    # Accents & font wrappers
    "\\hat", "\\tilde", "\\overline", "\\underline", "\\dot", "\\vec",
    "\\mathbb", "\\mathrm", "\\mathbf",
]


def normalize_latex(latex: str) -> str:
    latex = latex.strip()
    latex = PLAIN_FUNC_RE.sub(r"\\\1", latex)
    return latex


class LatexTokenizer:
    def __init__(self, vocab: list[str] | None = None):
        raw_vocab = vocab if vocab is not None else VOCAB_TOKENS
        # Deduplicate while preserving order
        seen = set()
        self.vocab: list[str] = []
        for tok in raw_vocab:
            if tok not in seen:
                seen.add(tok)
                self.vocab.append(tok)

        self.token_to_id = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.id_to_token = {idx: tok for idx, tok in enumerate(self.vocab)}

        self.pad_id = self.token_to_id[PAD_TOKEN]
        self.sos_id = self.token_to_id[SOS_TOKEN]
        self.eos_id = self.token_to_id[EOS_TOKEN]
        self.unk_id = self.token_to_id[UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def tokenize(self, latex: str) -> list[str]:
        norm = normalize_latex(latex)
        return TOKEN_RE.findall(norm)

    def encode(
        self,
        latex: str,
        add_special_tokens: bool = True,
        max_len: int | None = None,
    ) -> list[int]:
        toks = self.tokenize(latex)
        ids = [self.token_to_id.get(t, self.unk_id) for t in toks]
        if add_special_tokens:
            ids = [self.sos_id] + ids + [self.eos_id]
        if max_len is not None and len(ids) > max_len:
            ids = ids[:max_len]
            if add_special_tokens:
                ids[-1] = self.eos_id
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        tokens = []
        for idx in ids:
            tok = self.id_to_token.get(int(idx), UNK_TOKEN)
            if skip_special_tokens and tok in SPECIAL_TOKENS:
                continue
            tokens.append(tok)
        return detokenize(tokens)


def detokenize(tokens: list[str]) -> str:
    """Join atomic LaTeX tokens cleanly without gluing \\command + letter into \\commandletter."""
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if i > 0:
            prev = tokens[i - 1]
            # Need a space if prev is an alphabetic \command and current starts with a letter
            if prev.startswith("\\") and len(prev) > 1 and prev[1:].isalpha() and tok[0].isalpha():
                out.append(" ")
        out.append(tok)
    return "".join(out)