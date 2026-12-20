from itertools import pairwise

from documents.chunking import ChunkSpec, chunk_sections
from documents.parsing import Section

from .conftest import word_count


def para(n: int, word: str = "word") -> str:
    return " ".join([word] * n)


def test_paragraphs_are_packed_up_to_target_with_overlap():
    section = Section(["Doc", "Big"], "\n\n".join(para(40, f"p{i}") for i in range(10)), "big")
    spec = ChunkSpec(target_tokens=100, max_tokens=150, overlap_tokens=40, min_tokens=10)
    chunks = chunk_sections([section], spec, word_count)

    assert all(c.token_count <= spec.max_tokens for c in chunks)
    assert all(c.heading_path == "Doc > Big" and c.anchor == "big" for c in chunks)
    # The last paragraph of each chunk is repeated at the start of the next.
    for previous, current in pairwise(chunks):
        assert current.text.split("\n\n")[0] == previous.text.split("\n\n")[-1]
    # Every paragraph survives.
    joined = "\n\n".join(c.text for c in chunks)
    assert all(f"p{i}" in joined for i in range(10))


def test_small_sections_merge_but_large_ones_stay_separate():
    sections = [
        Section(["Doc", "A"], para(5, "alpha"), "a"),
        Section(["Doc", "B"], para(5, "beta"), "b"),
        Section(["Doc", "C"], para(60, "gamma"), "c"),
        Section(["Doc", "D"], para(60, "delta"), "d"),
    ]
    spec = ChunkSpec(target_tokens=100, max_tokens=150, overlap_tokens=0, min_tokens=20)
    chunks = chunk_sections(sections, spec, word_count)

    assert len(chunks) == 2
    first, second = chunks
    # A and B were too small alone, so they joined C; B's heading is kept inline.
    assert first.heading_path == "Doc > A" and first.anchor == "a"
    assert "B\n\nbeta" in first.text and "gamma" in first.text
    assert second.heading_path == "Doc > D" and "gamma" not in second.text


def test_oversized_paragraph_is_split_under_the_hard_limit():
    section = Section(["Doc"], "\n".join(para(30, f"line{i}") for i in range(10)))
    spec = ChunkSpec(target_tokens=50, max_tokens=80, overlap_tokens=0, min_tokens=10)
    chunks = chunk_sections([section], spec, word_count)
    assert len(chunks) > 1
    assert all(c.token_count <= 80 for c in chunks)


def test_code_block_stays_with_its_introduction():
    text = "Here's an example:\n\n    x = 1\n\n    y = 2"
    section = Section(["Doc"], text + "\n\n" + para(90, "more"))
    spec = ChunkSpec(target_tokens=50, max_tokens=200, overlap_tokens=0, min_tokens=10)
    first = chunk_sections([section], spec, word_count)[0]
    assert first.text.startswith("Here's an example:\n\n    x = 1\n\n    y = 2")


def test_unbreakable_token_run_is_hard_split_under_the_limit():
    chunks = chunk_sections([Section(["A"], "x" * 50_000)], ChunkSpec(), lambda t: len(t) // 4)
    assert chunks and all(c.token_count <= 800 for c in chunks)


def test_overlap_never_produces_a_chunk_fully_repeated_in_the_next():
    text = " ".join(["a"] * 70) + "\n\n" + " ".join(["b"] * 700)
    chunks = chunk_sections([Section(["A"], text)], ChunkSpec(600, 800, 80, 150), word_count)
    assert [c.token_count for c in chunks] == [770]
