import pytest

from app.core.diff import number_file, number_patch, truncate
from app.core.github import GitHubError, is_noise, parse_pr_url


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/psf/requests/pull/6500",
        "https://github.com/psf/requests/pull/6500/",
        "https://github.com/psf/requests/pull/6500/files",
        "https://github.com/psf/requests/pull/6500/files?w=1#diff-abc",
        "https://github.com/psf/requests/pull/6500/commits/0123abcd",
        "http://www.github.com/psf/requests/pull/6500",
        "github.com/psf/requests/pull/6500",
        "  https://github.com/psf/requests/pull/6500  ",
        "psf/requests#6500",
        "psf/requests/pull/6500",
    ],
)
def test_parse_pr_url_accepts_common_forms(url):
    assert parse_pr_url(url) == ("psf", "requests", 6500)


def test_parse_pr_url_keeps_dots_and_dashes_in_repo():
    assert parse_pr_url("https://github.com/vercel/next.js/pull/1") == ("vercel", "next.js", 1)
    assert parse_pr_url("https://github.com/a-b/c_d-e/pull/2") == ("a-b", "c_d-e", 2)


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/psf/requests",
        "https://github.com/psf/requests/issues/6500",
        "https://gitlab.com/psf/requests/pull/6500",
        "https://github.com/psf/requests/pull/abc",
        "not a url",
    ],
)
def test_parse_pr_url_rejects_non_pr_links(url):
    with pytest.raises(GitHubError):
        parse_pr_url(url)


def test_number_patch_numbers_new_file_lines_only():
    patch = "\n".join(
        [
            "@@ -10,4 +10,5 @@ def f():",
            " context",
            "-removed",
            "+added one",
            "+added two",
            " context two",
            "\\ No newline at end of file",
        ]
    )
    numbered, valid = number_patch(patch)
    assert valid == {10, 11, 12, 13}
    lines = numbered.splitlines()
    assert lines[1].split() == ["10", "context"]
    assert lines[2].strip() == "-removed"
    assert lines[3].split()[:2] == ["11", "+added"]
    assert "No newline" not in numbered


def test_number_patch_handles_multiple_hunks():
    patch = "@@ -1,1 +1,1 @@\n-a\n+b\n@@ -50,2 +50,2 @@\n x\n+y"
    _, valid = number_patch(patch)
    assert valid == {1, 50, 51}


def test_truncate_cuts_on_a_line_boundary():
    text = "line one\nline two\nline three"
    assert truncate(text, 12) == ("line one", True)
    assert truncate(text, 1000) == (text, False)


@pytest.mark.parametrize(
    "name,noise",
    [
        ("package-lock.json", True),
        ("web/yarn.lock", True),
        ("assets/logo.svg", True),
        ("frontend/dist/app.js", True),
        ("src/app.min.js", True),
        ("src/app.js", False),
        ("docs/build.md", False),
    ],
)
def test_is_noise(name, noise):
    assert is_noise(name) is noise


def test_check_model_resolves_ollama_latest_tag(monkeypatch):
    import asyncio

    from app.core import llm

    async def models():
        return [llm.ModelInfo(name="llama3.1:latest"), llm.ModelInfo(name="qwen2.5-coder:7b")]

    monkeypatch.setattr(llm.PROVIDERS["ollama"], "list_models", models)
    assert asyncio.run(llm.check_model("ollama", "llama3.1")) == "llama3.1:latest"
    assert asyncio.run(llm.check_model("ollama", "qwen2.5-coder:7b")) == "qwen2.5-coder:7b"
    with pytest.raises(llm.ProviderError, match="ollama pull nope"):
        asyncio.run(llm.check_model("ollama", "nope"))


def test_number_file_shows_short_files_whole():
    assert number_file("a\nb\nc", focus=[2], max_lines=10) == "1 | a\n2 | b\n3 | c"


def test_number_file_windows_long_files_around_focus_lines():
    text = "\n".join(f"l{i}" for i in range(1, 301))
    out = number_file(text, focus=[150], max_lines=100, radius=2).splitlines()
    assert out[0].endswith("… lines 1-147 not shown")
    assert [line.split(" | ")[1] for line in out[1:6]] == ["l148", "l149", "l150", "l151", "l152"]
    assert out[-1].endswith("… lines 153-300 not shown")
