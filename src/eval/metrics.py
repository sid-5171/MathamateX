from src.tokenizer.latex_tokenizer import detokenize
from src.tokenizer.skeleton import skeleton_to_latex


def levenshtein_distance(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, tok_a in enumerate(a, start=1):
        curr = [i]
        for j, tok_b in enumerate(b, start=1):
            cost = 0 if tok_a == tok_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def evaluate_predictions(
    pred_token_lists: list[list[str]],
    target_token_lists: list[list[str]],
) -> dict[str, float]:
    total_edits = 0
    total_ref_tokens = 0
    exact_matches = 0
    skeleton_matches = 0
    n = len(target_token_lists)

    for pred_toks, ref_toks in zip(pred_token_lists, target_token_lists):
        total_edits += levenshtein_distance(pred_toks, ref_toks)
        total_ref_tokens += max(len(ref_toks), 1)

        if detokenize(pred_toks) == detokenize(ref_toks):
            exact_matches += 1
        if skeleton_to_latex(pred_toks) == skeleton_to_latex(ref_toks):
            skeleton_matches += 1

    return {
        "ter": total_edits / max(total_ref_tokens, 1),
        "exact_match": exact_matches / max(n, 1),
        "skeleton_match": skeleton_matches / max(n, 1),
    }