# NLP Generator

A long-form text generator that uses a local Ollama LLM to produce multi-thousand-word prose articles, guides, narratives, and analyses. Progress is tracked in SQLite so interrupted runs can be resumed.

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) running locally (`http://localhost:11434`)
- A pulled model, e.g. `ollama pull llama3.1:8b`

## Installation

```bash
pip install requests
```

No other dependencies — only the standard library and `requests`.

## Quick Start

```bash
# Generate 10 topics, 100 texts each (~1000 texts total, 20 000 words each)
python main.py
```

Generated `.txt` files land in `output/<model>/<topic>/`.

## Usage Examples

### Minimal run — small test batch

```bash
python main.py --topics 2 --themes-per-topic 3 --target-words 3000 --sections 6
```

Generates 2 topics × 3 themes = 6 short texts (~3 000 words, 6 sections each).

### Topics from a file

```bash
python main.py --topics-file topics.txt --themes-per-topic 50
```

Reads one topic per line from `topics.txt`; generates 50 themes per topic.

### Long texts with a different model

```bash
python main.py --model mistral:7b --target-words 30000 --sections 25 --themes-per-topic 10
```

### Resume an interrupted run

```bash
python main.py --resume
```

Skips topic/theme generation and continues from `progress.db`.

### Custom output directory and DB file

```bash
python main.py --output ./texts --db my_run.db --topics 5 --themes-per-topic 20
```

### Disable bridging sentences between sections

```bash
python main.py --no-transitions --topics 3 --themes-per-topic 5
```

### Point at a remote Ollama instance

```bash
python main.py --url http://192.168.1.10:11434 --model llama3.1:70b
```

## All CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | `llama3.1:8b` | Ollama model name |
| `--url` | `http://localhost:11434` | Ollama base URL |
| `--topics` | `10` | Number of topics to auto-generate (ignored when `--topics-file` is set) |
| `--topics-file` | — | Path to a `.txt` file with one topic per line |
| `--themes-per-topic` | `100` | Themes per topic; `topics × themes` = total texts |
| `--target-words` | `20000` | Target word count per text |
| `--tolerance` | `0.15` | Acceptable shortfall fraction (0.15 = 15 %) |
| `--sections` | `20` | Sections in the plan (more = shorter per section = more reliable output) |
| `--output` | `output` | Root directory for generated `.txt` files |
| `--db` | `progress.db` | SQLite progress file |
| `--resume` | off | Skip generation setup, continue from existing DB |
| `--transitions` / `--no-transitions` | on | Add bridging sentences between sections |

## Output Structure

```
output/
└── llama3.1_8b/
    └── Sport/
        ├── llama3.1_8b_0001_The_Rise_of_Urban_Marathons.txt
        ├── llama3.1_8b_0002_Women_in_Combat_Sports.txt
        └── ...
```


## Text Types

The generator randomly assigns one of six formats to each text (weighted):

| Type | Weight | Description |
|---|---|---|
| `article` | 25 | Long-form journalistic article |
| `guide` | 20 | Comprehensive practical guide |
| `narrative` | 20 | Narrative non-fiction |
| `analysis` | 20 | In-depth analytical essay |
| `explainer` | 10 | Accessible explainer |
| `scientific` | 5 | Scientific overview for a general audience |

## Generation Pipeline

Each text goes through seven stages:

1. **Brief** — thesis, angle, purpose, audience, tone (5 lines)
2. **Plan** — section titles grouped into three acts (Setup / Development / Payoff) + subpoints per section
3. **Critic** — checks the plan for cross-section overlap (logged, not auto-fixed)
4. **Intro** — 2–3 opening paragraphs that establish the angle
5. **Sections** — each subpoint is written as a separate prose passage with continuity context
6. **Conclusion** — synthesised from thematic threads extracted from the full text
7. **Length check** — if the total falls below the tolerance threshold, the two shortest sections are regenerated with more subpoints (up to 2 attempts)

## Progress Tracking

`progress.db` stores every text with a status: `pending` → `generating` → `done` / `failed`.

```bash
# Check what's in the DB from a Python shell
import sqlite3, json
conn = sqlite3.connect("progress.db")
print(conn.execute("SELECT status, COUNT(*) FROM texts GROUP BY status").fetchall())
```
