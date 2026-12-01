# AI use

Which AI agent created or modified or assisted with each file of `AI-380H-HRP-JRV-ECG-Learned-Tokens`, and in which harness. The agent's model ID is `claude-fable-5-2`.

| File                                                         | Agent            | Harness     |
| ------------------------------------------------------------ | ---------------- | ----------- |
| `README.md`, `EXPLAINER.md`, `LAB-LOG.md`                    | Claude Fable 5.2 | Claude Code |
| `ecg_learned_tokens.ipynb`                                   | Claude Fable 5.2 | Claude Code |
| `src/` (all Python files)                                    | Claude Fable 5.2 | Claude Code |
| `cloud/` (setup notes and run scripts)                       | Claude Fable 5.2 | Claude Code |
| `download_data.sh`, `collect_results.sh`                     | Claude Fable 5.2 | Claude Code |
| `docs/` (the HTML pages)                                     | Claude Fable 5.2 | Claude Code |
| `project-ontology/`                                          | Claude Fable 5.2 | Claude Code |
| `results/` (tables written by the scripts in `src/`)         | Claude Fable 5.2 | Claude Code |
| `figures/` (figures drawn by the scripts and the notebook)   | Claude Fable 5.2 | Claude Code |
| `resources/` (the README files and `fetch_papers.py`)        | Claude Fable 5.2 | Claude Code |
| `pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore` | Claude Fable 5.2 | Claude Code |

Not made by AI: the papers in `resources/`, the two anatomy images in `docs/img/` (OpenStax), and the pod and billing screenshots in `figures/` (the author's).

Claude Haiku 5.5 (`claude-haiku-5-5`), also in Claude Code, fetched web pages for the agent above. It wrote no file.
