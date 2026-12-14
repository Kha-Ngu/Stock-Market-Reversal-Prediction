# Safe replacement of existing GitHub `main` working tree

This package is designed to **replace the existing project's tracked source files while preserving the `.git` directory**, repository identity, existing history, and configured remote.

The course submission ZIP contains one project folder and no nested ZIPs. Extract it **outside** the working Git repository first, inspect the contents, and confirm `run.py`, `data/raw`, `README.md` and `requirements.txt` exist. Always create a backup branch or archival commit of the old state **before** removing tracked old files. Never run a command that deletes `.git`. Do not blindly delete untracked personal files, private secrets, or unrelated project directories. Once the cleaned source files are copied into the existing working tree, run `verify --full`, then `git status`, review changes, commit and push to the existing `main` branch.

This guide intentionally does not supply a destructive multi-command script. Follow the conversational **one command at a time** replacement walkthrough, validating the result of each action before proceeding.
