# Public release checklist

- [ ] Revoke every credential that has ever appeared in a script, notebook,
      terminal transcript, issue, or chat.
- [ ] Select a code license with all contributors and add `LICENSE`.
- [ ] Confirm redistribution terms for benchmark records and retrieved passages.
- [ ] Replace the citation placeholder with final archival BibTeX.
- [ ] Run `python scripts/check_public_release.py`.
- [ ] Run `pytest` in a fresh environment.
- [ ] Verify `git status --ignored` excludes environments, outputs, models,
      indexes, and credentials.
- [ ] Inspect `git diff --cached` before the first commit.
- [ ] Push to a private GitHub repository first and enable GitHub secret scanning.
- [ ] Make the repository public only after a coauthor review.
