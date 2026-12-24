@AGENTS.md

## Claude Code

- `AGENTS.md` above is the shared instruction file for every coding agent. Put a new project rule there. Keep this section for notes that apply to Claude Code only.
- The test suite runs in under a second. Run all of it after each change.
- Use Context7 for library documentation (`huggingface_hub`, `rich`) before you change code that calls those libraries.
- When you report a test run, give the counts: passed, failed, skipped.
