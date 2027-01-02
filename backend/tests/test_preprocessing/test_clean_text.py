import pytest

from rag.preprocessing import clean_text


@pytest.mark.parametrize(
    "input,output",
    [
        (
            "This method is used frequently [1]. It is based on earlier studies [2, 3].",
            "This method is used frequently. It is based on earlier studies.",
        ),
        (
            "This method is used frequently [1,7]. It is based on earlier studies [2,3].",
            "This method is used frequently. It is based on earlier studies.",
        ),
        (
            "This has been shown previously (Smith et al., 2021).",
            "This has been shown previously.",
        ),
        (
            "This has been shown previously in year 2000 (Smith et al., 2021).",
            "This has been shown previously in year 2000.",
        ),
        ("This    is   a test.  ", "This is a test."),
        (
            "This is a sentence . And another one , too !",
            "This is a sentence. And another one, too!",
        ),
        (
            "Studies [2] show (Doe, 2020) results are valid .",
            "Studies show results are valid.",
        ),
        # Spaces inside the brackets, as pypdf often extracts them
        (
            "Shown before [ 12] and again [ 35, 2, 5 ].",
            "Shown before and again.",
        ),
        # Citation ranges, with a hyphen or an en dash
        (
            "Several studies [1-3] agree [4–6, 9] on this [ 7 - 8 ].",
            "Several studies agree on this.",
        ),
        # Brackets that are not citations are kept
        (
            "See [Figure 1] and the interval [0.5, 1.0].",
            "See [Figure 1] and the interval [0.5, 1.0].",
        ),
        # Words split across lines are rejoined
        ("External knowl-\nedge and mem- \n ory.", "External knowledge and memory."),
        # Compounds keep their hyphens
        (
            "An English-\nto-German and state-of-the-\nart model by Jean-\nPierre.",
            "An English-to-German and state-of-the-art model by Jean-Pierre.",
        ),
        # A hyphen shared with a later word keeps its space
        ("Both pre-\nand post-processing.", "Both pre- and post-processing."),
        ("", ""),
        ("[1] (Smith et al., 2020)", ""),
        (
            "No citations here. This is just plain text.",
            "No citations here. This is just plain text.",
        ),
    ],
)
def test_clean_text(input, output):
    """Tests the text cleaning function."""
    cleaned = clean_text(text=input)
    assert cleaned == output
