# HER-Bench

Code for *HER-Bench: Can Agents Build and Evolve a Research Agent Harness?*

A **builder** (an LLM inside its agent harness, such as Claude Code or Codex CLI) writes a single **executor
harness**: a program that drives a fixed executor LLM through AI/ML research tasks of every type. The builder first
writes H0 from a specification without seeing any task, then evolves it over several rounds using feedback from the
development set, and finally selects the version it considers best. That one version is used for all task types.
Every version is also evaluated on a held-out set that the builder never sees. The builder cannot call the executor
LLM, so it tests its code with stand-in clients.

The 164 tasks are reconstructed from 37 ICLR 2025 papers with public code and split by source paper into a
development set (98 tasks from 22 papers, `search` in file paths) and a held-out set (66 tasks from 15 papers,
`test`). They come in four types: literature review over a frozen library (LIT), research proposal with testable
hypotheses (IDEA), CPU experiments that test given hypotheses about a given method (EXP), and paper writing (WRITE),
with two subtypes, writing text (WT, `WRITE_CONTENT` in file paths) and writing figures (WF, `WRITE_EVIDENCE`). Every
task runs on CPU only.

## How a task is run and scored

1. The harness runs in a fresh Docker container: non-root, no network, read-only root, and per-task CPU, memory, disk,
   process and time limits. It reaches the executor model and the task tools (file I/O, Python execution, image view,
   and for LIT a shared literature library) through a controller broker. Each task has its own budgets for model calls,
   tool calls and wall time.
2. Deterministic controller checks run on the submission: required files, JSON schemas, word limits, citation
   locators, and similar.
3. An LLM-based judge (Claude Code with `claude-opus-5-5`, effort medium) reads the evidence through a bounded MCP
   server. It grades each task-type dimension on a 0–4 scale and writes public feedback for the builder. Controller
   rules then apply: WT deliverable caps, the EXP missing-deliverable rule and placeholder detection.
4. A run that is missing a required file scores 0 (a placeholder file counts as missing). Task scores are averaged
   within each paper, then over papers within a task type. WT and WF are averaged into WRITE, and the overall score
   is the unweighted mean of LIT, IDEA, EXP and WRITE (0–4).
5. The **Build-Evolve Index** (BEI, 0–100) combines the held-out overall score S0 of H0 and S of the self-selected
   version: BEI = 100 · ½ · (S0/4 + E), with E = (S − S0)/(4 − S0), or E = 1 if S0 = 4. `report` computes it.

Executor: `claude-haiku-5-5`, effort low, one request per call, the answer returned through a single
`StructuredOutput` tool whose input schema is the harness's JSON schema, max 32,000 output tokens.

## Requirements

- Linux or macOS with Docker (x86-64 images; on Apple silicon use emulation).
- `git` on the host (each builder's harness versions are kept in a local git repository).
- Python ≥ 3.10: `pip install -e .` from a clone of this repository (add `.[litellm]` for the `cc-gemini`,
  `cc-gpt61sol` and `cc-luna` builders). Use the editable install: the builder image is built from `docker/` in the
  clone.
- Node.js 22.19+ (or 24+; `dsh` does not support 23) and the CLI of each builder you run (`npm i -g <package>@<version>`):

| builder id | agent CLI | model | API key variable |
|---|---|---|---|
| `claude-code`, `claude-code-haiku55` | `@anthropic-ai/claude-code@2.1.281` | claude-opus-5-5 / claude-haiku-5-5 | `ANTHROPIC_API_KEY` |
| `codex`, `codex-luna` | `@openai/codex@0.163.0-alpha.11.1` | gpt-6.1-sol / gpt-6-luna | `OPENAI_API_KEY` |
| `kimi` | `@moonshot-ai/kimi-code@2.3.1` | kimi-k3 | `MOONSHOT_API_KEY` |
| `deepseek` | `@deepseek-ai/dsh@0.2.0-rc.2` | deepseek-flash | `DEEPSEEK_API_KEY` |
| `gemini` | `@google/gemini-cli@0.63.0` | gemini-3.8-flash | `GEMINI_API_KEY` |
| `cc-deepseek`, `cc-kimi` | Claude Code | DeepSeek / Kimi (Anthropic-compatible endpoints) | provider key |
| `cc-gemini`, `cc-gpt61sol`, `cc-luna` | Claude Code + LiteLLM 1.106.0 | Gemini / GPT | `GEMINI_API_KEY` / `OPENAI_API_KEY` |

The judge and the executor always need `ANTHROPIC_API_KEY`, and the judge also needs the Claude Code CLI (use 2.1.281,
the version pinned for the Claude Code builders). Keys are read from the environment, passed only to the processes that
need them, and never written to disk or into a task container.

## Data

Download the data release (task packages, image build contexts, literature library metadata) from
[Google Drive](https://drive.google.com/drive/folders/1PfjQLqKXCPBiIACka9BRq8yDv-thY-OM) into a directory, `DATA`
below. Its contents are described in `DATA_CARD.md` inside the release, and `manifest.json` lists the sha256 of every
file. The paper files of the literature library are not redistributed; fetch them from arXiv once:

```bash
python DATA/library/fetch_library.py
python DATA/library/fetch_library.py --only-missing   # repeat until it reports 0 failed
```

Every library file must be present: the library is loaded as a whole, so one missing file makes every LIT task fail.
Failed downloads are listed under `failed` in `DATA/library/fetch_report.json`, and the script exits non-zero while
any remain. Files whose bytes differ from the recorded sha256 (arXiv re-renders pages) are accepted when listed under
`mismatch` in the same report.

Build the images once:

```bash
python -m her_bench.images builder
python -m her_bench.images tasks --data DATA          # all 164 task images
```

On hosts with many CPU cores, set `HERBENCH_VISIBLE_CPUS=20` to pin each task container to a window
of 20 CPUs. Without it, libraries that size thread pools by core count can exceed a task's process limit.

## Running

```bash
# one builder: build H0, then evaluate and evolve for 4 rounds on the development set
python -m her_bench.evolution init    --run runs/claude-code --agent claude-code --data DATA --rounds 4
python -m her_bench.evolution advance --run runs/claude-code --workers 4     # rerun to resume after interruptions

# the builder's own choice among H0..H4, using only development-set information
python -m her_bench.evolution select  --run runs/claude-code --upto H4

# held-out evaluation of frozen versions, and the report (scores, list-price costs, Build-Evolve Index)
python -m her_bench.evolution test    --run runs/claude-code --versions H0,H1,H2,H3,H4
python -m her_bench.evolution report  --run runs/claude-code
```

One harness on one task: `python -m her_bench.run_task DATA/tasks/search/<key> OUT --harness-package DIR
--harness-tree-sha <sha>` (`her_bench.packages.tree_hash(DIR)` gives the hash).

If `init` fails (for example while building H0), delete the run directory before running `init` again.

A builder call is never retried automatically. If one fails, `advance` stops and reports it; inspect `edit/<tag>` and
decide. Within an evaluation, tasks cut by platform failures are rerun, and judge non-scores are re-judged on the same
evidence (at most twice). A version is complete only when at least 90% of its tasks are scored.

Costs in `report.json` use official list prices without cache discounts (`her_bench/costs.py`).

## Tests

```bash
python -m unittest discover -s tests
```

Two tests compare against stored results and are skipped unless their inputs are provided:
`HERBENCH_JUDGE_FIXTURES` (stored judge runs, replayed offline; `HERBENCH_JUDGE_CHECKS` may point to their checks.json files)
and `HERBENCH_SCORE_FIXTURE` (per-run scores and the expected aggregates).
