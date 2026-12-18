# Code style

The rules for code in this repo (`code/`, `src/`). They follow the Qlip.Swift code style
(`devguides/process/code_style.md` there), adapted to Python and TypeScript.

## Layout

- **90 characters per line**, checked by ruff (`code/pyproject.toml`, rule E501).
- **Code shown in a post** (a `<RepoCode>` range) keeps every line within **46 characters**,
  so it fits a 390 px phone without scrolling or wrapping. Break long calls one argument
  per line and put comments on their own line rather than after the code.
- **Section separators**: a 90-character comment line, the title, another separator, and
  the code right under it with no blank line. Use them to split a module into areas
  (helpers, one family of stages, …) and a long class into Constructor / Public Methods /
  Private Methods.

```python
# --------------------------------------------------------------------------------------
# Transform coders
# --------------------------------------------------------------------------------------
class MDCTCoder(Stage):
    ...
```

- A blank line between logical blocks (`for`, `if`, a group of assignments).
- Signatures on one line when short; one parameter per line when they do not fit.

## Naming

- `snake_case` for functions, methods, variables and new public helpers (`load_wav`,
  `write_wav`), in Python and TypeScript alike.
- `UPPER_CASE` for module constants and enum members (`GAUSS_STEP`, `SR`).
- Acronyms stay upper case in type names: `MDCTCoder`, `DCTLPC`, `ADPCM`, `LPC` — never
  `MdctCoder` or `DctLpc`.
- Class-private helpers start with a double underscore (`__alloc`, `__mdct`): it means
  private and nothing else. Something a test or another module calls has no prefix.
  Module-private functions use one underscore (`_midrise`).
- Do not rename third-party identifiers (`numpy`, `scipy`, Astro, KaTeX).

## Types and docs

- Type hints on public signatures and return values.
- Every module starts with a docstring that says what it is for and how to run it.
- Every stage's docstring says what it sends on the wire and what the decoder does,
  in a few lines a reader of the blog post can follow.
- Numbers in posts come from code in `code/<post-slug>/`; the docstring of the script
  says which command regenerates them.

## Working code

- Do not refactor code that works while fixing something else. Change the layer that is
  wrong; leave the rest as it was.
- Scripts that make figures and audio are deterministic (fixed seeds) so a rerun
  gives the same files.

## Checks

```bash
cd code && ruff format codecflow speech-compression && ruff check --select E501,F .
```
