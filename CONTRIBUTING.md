# Contributing

Open an issue before a large change: what you need, and why the engine is the
place for it.

**What belongs here.** Something that turns bytes, or data made from them, into
data. The engine does not store, does not know who anybody is, does not fetch
media and does not remember a job across a restart. `promythium_engine` imports
nothing from an application that uses it.

- `make lint && make test` before a pull request. No GPU is needed.
- See a new check fail against the bug it describes before you trust it.
- A model library is imported inside the capability that uses it, never at the
  top of a module: importing the package costs numpy and nothing else.
- A comment says why, or what the code cannot show.
- A pull request is squashed into one commit, `(#n) section: description`,
  where `n` is its issue.

A release is a tag, `vX.Y.Z`, with the same version in `pyproject.toml`.

This repository starts in December 2026. Until then the code lived in one that is
not public, and an issue number in a comment (#93, #1183) refers to it.
