"""Deterministic prompts and checks for the fixed-length streaming pilots."""

PROMPT = (
    "Explain how binary search finds a target in a sorted array. "
    "Walk through a concrete example with eight integers, show each comparison, "
    "and discuss what happens when the target is absent."
)
COPY_PASSAGE = (
    "The morning train left the station just as the rain began. "
    "Beside the tracks, a row of yellow houses reflected the light from the platform. "
    "A cyclist stopped under the bridge to fold a map and tuck it into her jacket. "
    "Across the river, workers were opening the doors of a small market. "
    "They set out baskets of apples, a crate of pears, and three pots of rosemary. "
    "By noon the rain had stopped, and people were walking home along the riverbank."
)
COPY_PROMPT = "Copy the passage below verbatim. Start with its first word.\n\n" + COPY_PASSAGE

CODE = '''def checkout(prices, discount):
    total = sum(prices)
    total = max(0, total - discount)
    tax = round(total * 0.05, 2)
    total = round(total + tax, 2)
    if total > 100:
        return total, "free shipping"
    return total, "standard shipping"'''
EDIT_PROMPT = (
    "Rewrite the Python function below, renaming the variable total to subtotal "
    "and changing the tax rate from 0.05 to 0.08. Keep all other code unchanged. "
    "Start with def and return only the code, without Markdown.\n\n" + CODE
)
EDIT_EXPECTED = CODE.replace("total", "subtotal").replace("0.05", "0.08")
# The same question with a fixed, irrelevant ledger in front of it.
LEDGER = "\n".join(
    f"Order {i:03d}: {i % 17 + 1} books shipped to zone {i % 7}."
    for i in range(96)
)
PROMPTS = {
    "explain": PROMPT,
    "copy": COPY_PROMPT,
    "edit": EDIT_PROMPT,
    "long-explain": "Ignore this ledger and answer the question below it.\n" + LEDGER + "\n\n" + PROMPT,
}


def validate_text(workload: str, text: str) -> None:
    """Check generated prefixes only. We deliberately stop after 64 tokens."""
    if workload == "copy":
        copied = text.strip()
        if len(copied) < 100 or not COPY_PASSAGE.startswith(copied):
            raise RuntimeError(f"Copy workload returned non-verbatim text: {copied!r}")
    if workload == "edit":
        code = text.strip().removeprefix("```python\n").removeprefix("```\n").rstrip()
        if "subtotal + tax" not in code or not EDIT_EXPECTED.startswith(code):
            raise RuntimeError(f"Unexpected edit prefix: {code!r}")
