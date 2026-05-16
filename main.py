#!/usr/bin/env python3
"""
Text generator — generates long-form academic texts using Ollama.

Usage examples:
  # Auto-generate 10 topics, 100 texts each (1000 total)
  python main.py

  # Manual topics from file (one topic per line)
  python main.py --topics-file my_topics.txt --themes-per-topic 100

  # Custom run
  python main.py --topics 5 --themes-per-topic 10 --target-words 20000 --sections 20

  # Resume interrupted run
  python main.py --resume
"""

import argparse
import sys
from pathlib import Path

from db import get_pending, init_db, insert_texts, stats
from generator import assign_text_types, generate_themes, generate_topics, process_text


def parse_args():
    p = argparse.ArgumentParser(description="Long-form text generator via Ollama")
    p.add_argument("--model",             default="llama3.1:8b")
    p.add_argument("--url",               default="http://localhost:11434")
    p.add_argument("--topics",            type=int, default=10,    help="Number of topics to auto-generate (ignored if --topics-file given)")
    p.add_argument("--topics-file",       default=None,            help="Path to a .txt file with one topic per line (skips LLM topic generation)")
    p.add_argument("--themes-per-topic",  type=int, default=100,   help="Themes per topic  (topics × themes = total texts)")
    p.add_argument("--target-words",      type=int, default=20000, help="Target word count per text")
    p.add_argument("--tolerance",         type=float, default=0.15,help="Acceptable shortfall  (0.15 = 15%%)")
    p.add_argument("--sections",          type=int, default=20,    help="Sections per text plan (more = shorter per section = more reliable)")
    p.add_argument("--output",            default="output",        help="Output directory for .txt files")
    p.add_argument("--db",                default="progress.db",   help="SQLite progress file")
    p.add_argument("--resume",            action="store_true",     help="Skip topic/theme generation, use existing DB")
    p.add_argument("--transitions",       action=argparse.BooleanOptionalAction, default=True,
                                                                   help="Generate bridging sentences between sections (default: on; use --no-transitions to disable)")
    return p.parse_args()


def load_topics_from_file(path: str) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [l.strip() for l in lines if l.strip()]


def main():
    args = parse_args()
    conn = init_db(args.db)

    # ── populate DB (skip if resuming) ──────────────────────────────────────
    pending = get_pending(conn)
    if not pending:
        if args.resume:
            print("Nothing pending in DB.")
            sys.exit(0)

        # topics: from file or LLM
        if args.topics_file:
            topics = load_topics_from_file(args.topics_file)
            print(f"Loaded {len(topics)} topics from {args.topics_file}")
        else:
            print(f"Generating {args.topics} topics with {args.model}...")
            topics = generate_topics(args.topics, args.model, args.url)
            if not topics:
                print("ERROR: no topics returned from LLM.")
                sys.exit(1)
        print(f"Topics: {topics}\n")

        for topic in topics:
            print(f"  Themes for: {topic}")
            themes = generate_themes(topic, args.themes_per_topic, args.model, args.url)
            text_types = assign_text_types(len(themes))
            insert_texts(conn, topic, themes, text_types)
            print(f"    >> {len(themes)} themes added")

        pending = get_pending(conn)

    # ── run generation ───────────────────────────────────────────────────────
    total = len(pending)
    print(f"\n{'='*60}")
    print(f"  Texts to generate : {total}")
    print(f"  Target words each : {args.target_words}  (±{int(args.tolerance*100)}%)")
    print(f"  Model             : {args.model}")
    print(f"  Output dir        : {args.output}/")
    print(f"{'='*60}\n")

    done = failed = 0
    for i, (text_id, topic, theme, text_type) in enumerate(pending):
        print(f"[{i+1}/{total}]  {topic[:35]} › {theme[:50]}")
        ok = process_text(
            conn, text_id, topic, theme, text_type,
            args.target_words, args.tolerance, args.sections,
            args.model, args.url, args.output,
            transitions=args.transitions,
        )
        if ok:
            done += 1
        else:
            failed += 1

    print(f"\n{'='*60}")
    print(f"  Done    : {done}")
    print(f"  Failed  : {failed}")
    print(f"  DB stats: {stats(conn)}")
    print(f"{'='*60}")
    conn.close()


if __name__ == "__main__":
    main()
