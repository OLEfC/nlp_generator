import random
import re
from pathlib import Path

from db import save_done, save_plan, update_status
from llm import ask


# ════════════════════════════════════════════════════════════════════════════
#   PHASE 1 — SHARED STYLE
# ════════════════════════════════════════════════════════════════════════════
# All style/format rules now live ONCE here and are passed via the model's
# `system` slot (see ask(system=...)). Previously these were inlined into every
# content prompt and pushed the actual task to the middle of the prompt.

SYSTEM_STYLE = """You are a professional writer producing long-form prose for a literate general audience.

CORE STYLE
- Write flowing prose only. No markdown headers, no bullet points, no numbered lists, no bold or italic.
- Open paragraphs and sentences with concrete specifics: a name, a date, a place, a number, a vivid image, a direct claim, or a contrast.
- Vary sentence structure and rhythm. Do not start two consecutive sentences with the same word.
- Never address the reader directly: no "you", "let us", "we will", "imagine", "as you see".
- Never refer to the text itself: no "this essay", "this article", "as we explore", "throughout this", "in the following".
- Never use closing markers mid-text. "In conclusion", "To summarize", "Overall", "Ultimately", "Thus", "Hence", "Therefore" at paragraph starts are banned.
- Never use list markers as structural connectors: "Firstly", "Secondly", "Lastly", "Finally".

EXAMPLES OF STRONG OPENINGS (paragraph or sentence first lines)
- "Madrid, 1936. The city was burning."
- "Three things changed that summer."
- "Sleep researchers used to believe dreams were noise."
- "Nobody expected the second wave."
- "Steel was cheaper than wood that year, and the foreman knew it."

EXAMPLES OF WEAK OPENINGS — DO NOT WRITE LIKE THIS
- "In today's fast-paced world, X has become increasingly important."
- "One of the most important aspects of X is..."
- "This essay will explore the various ways in which..."
- "Furthermore, it is important to note that..."
- "It is widely known that..."

SPECIFICS POLICY
- You MAY name historically prominent figures, widely-known events, and common scientific concepts.
- You MUST NOT invent: exact dates, specific percentages, named studies, names of non-famous individuals, attributed quotes.
- When tempted to write a specific number, write a qualitative claim or range.
  Bad:  "A 2019 Stanford study of 1,247 participants found a 73% reduction."
  Good: "Controlled studies in the past decade have consistently shown meaningful reduction."
- No citations, footnotes, or parenthetical sources like (Author, Year).
- Do not invent fictional characters, narrators, or composite personas as framing devices.
"""


# ────────────────────────────────────────────────────────────────────────────
#   Temperatures by stage
# ────────────────────────────────────────────────────────────────────────────
TEMP_TOPICS     = 0.9   # high variety
TEMP_THEMES     = 0.9
TEMP_BRIEF      = 0.3   # precise, not creative
TEMP_PLAN       = 0.4   # structured
TEMP_SUBPOINTS  = 0.5
TEMP_CRITIC     = 0.2   # discriminative
TEMP_CONTENT    = 0.7   # prose
TEMP_TRANSITION = 0.5
TEMP_SUMMARY    = 0.3


# ════════════════════════════════════════════════════════════════════════════
#   TEXT TYPES
# ════════════════════════════════════════════════════════════════════════════
# `writing_style` cleaned up — duplicates of SYSTEM_STYLE removed, the conflict
# with the no-direct-address rule fixed.

TEXT_TYPES = [
    {
        "name": "article",
        "weight": 25,
        "label": "long-form journalistic article",
        "plan_hint": "sections that explore the topic through stories, scenes, contexts, and angles",
        "writing_style": (
            "Vivid journalistic register. Use real-world scenes, concrete details, "
            "and storytelling momentum that pulls the reader through paragraph by paragraph."
        ),
    },
    {
        "name": "guide",
        "weight": 20,
        "label": "comprehensive practical guide",
        "plan_hint": "sections covering background, core concepts, methods, common mistakes, advanced aspects",
        "writing_style": (
            "Thorough practical register. Explain concepts with concrete examples and "
            "real-world scenarios. Anticipate where readers get stuck and address it head-on."
        ),
    },
    {
        "name": "narrative",
        "weight": 20,
        "label": "narrative non-fiction",
        "plan_hint": "chapters or narrative sections that build a story — background, key events, turning points, consequences, legacy",
        "writing_style": (
            "Narrative non-fiction register. Tell stories, describe scenes and people vividly, "
            "build tension through specific moments. Use anecdote to illuminate larger ideas."
        ),
    },
    {
        "name": "analysis",
        "weight": 20,
        "label": "in-depth analytical essay",
        "plan_hint": "sections analysing different dimensions — causes, mechanisms, effects, comparisons, future implications",
        "writing_style": (
            "Analytical register. Break down causes, mechanisms, and consequences with "
            "logical argumentation. Use comparisons, counterarguments, and concrete examples to support each point."
        ),
    },
    {
        "name": "explainer",
        "weight": 10,
        "label": "accessible explainer",
        "plan_hint": "sections that progressively unfold the topic from basics to complex aspects, using analogies and examples",
        "writing_style": (
            "Accessible explainer register. Use analogies and comparisons to familiar things. "
            "Build understanding progressively from simple to complex."
        ),
    },
    {
        "name": "scientific",
        "weight": 5,
        "label": "scientific overview article",
        "plan_hint": "sections covering background, core concepts, current understanding, open questions, real-world implications",
        "writing_style": (
            "Scientific overview register for an educated general audience. "
            "Explain mechanisms and evidence clearly without jargon overload. "
            "Focus on concepts and findings, not specific citations."
        ),
    },
]

_TYPE_BY_NAME = {t["name"]: t for t in TEXT_TYPES}
_WEIGHTS = [t["weight"] for t in TEXT_TYPES]
_NAMES   = [t["name"]   for t in TEXT_TYPES]


def assign_text_types(n: int) -> list[str]:
    return random.choices(_NAMES, weights=_WEIGHTS, k=n)


def get_type(name: str) -> dict:
    return _TYPE_BY_NAME.get(name, TEXT_TYPES[0])


# ════════════════════════════════════════════════════════════════════════════
#   ACT STRUCTURE  (Phase 2 — B4)
# ════════════════════════════════════════════════════════════════════════════
# A long text drifts thematically after ~8 sections. We split the plan into
# three acts and maintain an act-level summary that every subpoint can see —
# so by section 15 the model still remembers what was established by section 3.

ACT_NAMES = ["Setup", "Development", "Payoff"]
ACT_PURPOSES = {
    "Setup":       "establish the question, stakes, world, and angle",
    "Development": "develop the core argument, complicate it, test it from different angles",
    "Payoff":      "land the consequences, reframe, leave the reader with residue",
}


def _split_act_quotas(n_sections: int) -> tuple[int, int, int]:
    """Roughly 30 / 50 / 20 split across Setup / Development / Payoff."""
    n_setup  = max(2, round(n_sections * 0.30))
    n_payoff = max(2, round(n_sections * 0.20))
    n_dev    = max(2, n_sections - n_setup - n_payoff)
    # rebalance if rounding overshoots
    total = n_setup + n_dev + n_payoff
    while total > n_sections:
        if n_dev > 2:
            n_dev -= 1
        elif n_setup > 2:
            n_setup -= 1
        else:
            n_payoff -= 1
        total = n_setup + n_dev + n_payoff
    while total < n_sections:
        n_dev += 1
        total = n_setup + n_dev + n_payoff
    return n_setup, n_dev, n_payoff


# ════════════════════════════════════════════════════════════════════════════
#   PARSING HELPERS
# ════════════════════════════════════════════════════════════════════════════

def _parse_list(text: str) -> list[str]:
    items = []
    for line in text.splitlines():
        line = re.sub(r"^\s*\d+[.)]\s*", "", line).strip()
        line = re.sub(r"^\*+\s*", "", line).strip()
        if line:
            items.append(line)
    return items


def _clean_title(line: str) -> str:
    line = re.sub(r"^\d+[.)]\s*", "", line)
    line = re.sub(r"\*+", "", line)
    line = re.sub(r"^[#\s]+", "", line)
    return line.strip(" :-")


def _parse_acts(raw: str, n_sections: int) -> list[tuple[str, int]]:
    """Parse an ACT-grouped numbered list into [(title, act_index), ...]."""
    sections: list[tuple[str, int]] = []
    current_act = -1
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        upper = line.upper()
        if "ACT 1" in upper or upper.startswith("SETUP"):
            current_act = 0
            continue
        if "ACT 2" in upper or upper.startswith("DEVELOPMENT"):
            current_act = 1
            continue
        if "ACT 3" in upper or upper.startswith("PAYOFF"):
            current_act = 2
            continue
        m = re.match(r"^\d+[.):\-]\s*(.+)$", line)
        if m and current_act >= 0:
            title = _clean_title(m.group(1))
            if title:
                sections.append((title, current_act))

    if not sections:
        # fallback: model ignored the act markers — distribute evenly
        titles = _parse_list(raw)[:n_sections]
        n_setup, n_dev, _ = _split_act_quotas(len(titles) or n_sections)
        for i, title in enumerate(titles):
            if i < n_setup:
                act = 0
            elif i < n_setup + n_dev:
                act = 1
            else:
                act = 2
            sections.append((title, act))

    return sections[:n_sections]


def word_count(text: str) -> int:
    return len(text.split())


def _snippet(text: str, n: int = 80) -> str:
    s = " ".join(text.split())
    return (s[:n] + "…") if len(s) > n else s


# ════════════════════════════════════════════════════════════════════════════
#   TOPICS & THEMES
# ════════════════════════════════════════════════════════════════════════════

def generate_topics(n: int, model: str, url: str) -> list[str]:
    prompt = (
        f"Generate {n} diverse broad topics suitable for long-form writing. "
        "Cover a wide range of fields: sports, history, technology, nature, culture, "
        "economy, health, psychology, travel, food, arts, science, society, and more. "
        "Topics should be broad enough to support many different texts. "
        f"Return exactly {n} items as a plain numbered list, one topic per line, no extra text."
    )
    return _parse_list(ask(prompt, model, url, temperature=TEMP_TOPICS))[:n]


def generate_themes(topic: str, n: int, model: str, url: str) -> list[str]:
    prompt = (
        f'For the topic "{topic}", generate {n} specific titles for long-form texts. '
        "Titles should be varied and interesting — some broad overviews, some focused stories, "
        "some practical angles, some historical, some contemporary. "
        "Avoid overly academic or niche specialist titles. Aim for titles a curious general reader would enjoy. "
        f"Return exactly {n} items as a plain numbered list, one title per line, no extra text."
    )
    return _parse_list(ask(prompt, model, url, temperature=TEMP_THEMES))[:n]


# ════════════════════════════════════════════════════════════════════════════
#   BRIEF
# ════════════════════════════════════════════════════════════════════════════

def generate_text_brief(theme: str, text_type: str, model: str, url: str) -> str:
    """5-line directing brief: THESIS / ANGLE / PURPOSE / AUDIENCE / TONE.

    Phase 3 will split this per genre. For now we keep one shared template,
    with a softened THESIS line so it doesn't force argument mode on guide/narrative.
    """
    ttype = get_type(text_type)
    prompt = (
        f'Write a directing brief for a {ttype["label"]} titled "{theme}".\n\n'
        f'The brief must contain exactly these five labelled lines, each one sentence:\n'
        f'THESIS: the single concrete claim, promise, or central tension this text builds around '
        f'(not a topic — a position, an outcome, or a conflict).\n'
        f'ANGLE: the specific lens or framing that makes this text different from a generic treatment of the subject.\n'
        f'PURPOSE: what the reader should leave with — a shift in understanding, a practical capability, a reframing, a surprise.\n'
        f'AUDIENCE: who this is written for and what they already know.\n'
        f'TONE: the register and emotional posture (e.g. measured analytical, urgent investigative, warmly explanatory, dryly skeptical).\n\n'
        f'Be specific and concrete. No hedging. No generic phrases like "explores the topic" or "examines various aspects".\n'
        f'Output exactly five lines, one per label, nothing else.'
    )
    return ask(prompt, model, url, temperature=TEMP_BRIEF)


# ════════════════════════════════════════════════════════════════════════════
#   PLAN  (Phase 2 — B4 + B5)
# ════════════════════════════════════════════════════════════════════════════

def generate_acts_and_titles(theme: str, text_type: str, brief: str, n_sections: int, model: str, url: str) -> list[tuple[str, int]]:
    """One call: returns all section titles, grouped into 3 acts."""
    ttype = get_type(text_type)
    n_setup, n_dev, n_payoff = _split_act_quotas(n_sections)

    prompt = (
        f"DIRECTING BRIEF (the thesis, angle, purpose, audience, tone this text must serve):\n{brief}\n\n"
        f'Plan a {ttype["label"]} titled: "{theme}".\n'
        f'Coverage approach: {ttype["plan_hint"]}.\n\n'
        f"Structure the text in three acts:\n"
        f"- ACT 1: Setup ({n_setup} sections) — {ACT_PURPOSES['Setup']}.\n"
        f"- ACT 2: Development ({n_dev} sections) — {ACT_PURPOSES['Development']}.\n"
        f"- ACT 3: Payoff ({n_payoff} sections) — {ACT_PURPOSES['Payoff']}.\n\n"
        f"Rules:\n"
        f"- Every section must advance the THESIS and serve the PURPOSE from the brief.\n"
        f"- The sequence must form an arc, not a topical encyclopedia.\n"
        f"- No two titles overlap in subject matter.\n"
        f"- Titles must be specific (avoid 'Introduction', 'Overview', 'Conclusion').\n"
        f"- Titles must reflect the ANGLE — not a generic treatment.\n\n"
        f"Output format (EXACTLY this — no extra text, no preamble, no explanations):\n"
        f"ACT 1: Setup\n"
        f"1. <title>\n"
        f"2. <title>\n"
        f"... ({n_setup} lines)\n"
        f"ACT 2: Development\n"
        f"{n_setup+1}. <title>\n"
        f"... ({n_dev} lines)\n"
        f"ACT 3: Payoff\n"
        f"... ({n_payoff} lines)"
    )
    raw = ask(prompt, model, url, temperature=TEMP_PLAN)
    return _parse_acts(raw, n_sections)


def _generate_section_subpoints(
    theme: str,
    text_type: str,
    brief: str,
    section_title: str,
    act_name: str,
    other_titles: list[str],
    prior_subpoints: list[tuple[str, list[str]]],   # NEW: (section_title, [subpoints]) of already-planned sections
    n: int,
    model: str,
    url: str,
) -> list[str]:
    """Phase 2 — B5: subpoint generation now sees the FULL prior plan,
    not just other section titles. This is what kills cross-section overlap."""
    ttype = get_type(text_type)
    forbidden_titles = "\n".join(f"- {t}" for t in other_titles)

    prior_block = ""
    if prior_subpoints:
        lines = []
        for sec_title, sps in prior_subpoints[-6:]:  # cap context size
            lines.append(f'In "{sec_title}":')
            for sp in sps:
                lines.append(f"  - {sp}")
        prior_block = (
            "ALREADY PLANNED in earlier sections (do not duplicate these points):\n"
            + "\n".join(lines)
            + "\n\n"
        )

    prompt = (
        f"DIRECTING BRIEF:\n{brief}\n\n"
        f'Generate exactly {n} sub-points for the section "{section_title}".\n'
        f'This section sits in the {act_name} act of a {ttype["label"]} about "{theme}".\n'
        f'Role of this act: {ACT_PURPOSES.get(act_name, "")}.\n\n'
        f"{prior_block}"
        f"Other sections will cover (stay out of their territory):\n{forbidden_titles}\n\n"
        f"Each sub-point must:\n"
        f"- Advance the THESIS/PROMISE from the brief\n"
        f"- Be exclusive to this section and not overlap with any prior subpoint listed above\n"
        f"- Progress logically within the section (set-up → development → complication → payoff)\n\n"
        f"Return a plain numbered list, one item per line, no extra text."
    )
    return _parse_list(ask(prompt, model, url, temperature=TEMP_SUBPOINTS))[:n]


def critique_plan(plan: list[dict], model: str, url: str) -> str:
    """Phase 2 — B5: have the model look at the whole plan and flag overlaps.

    Logged for visibility. Not used for auto-revise in this phase — the
    prior-subpoints context inside subpoint generation already prevents most
    duplication; this is the safety net we'll wire to auto-fix in Phase 3.
    """
    blocks = []
    for i, sec in enumerate(plan):
        sp_lines = "\n".join(f"  {j+1}. {sp}" for j, sp in enumerate(sec.get("subpoints", [])))
        blocks.append(f'Section {i+1}: "{sec["title"]}"\n{sp_lines}')
    plan_text = "\n\n".join(blocks)

    prompt = (
        f"Read this plan for a long-form text:\n\n{plan_text}\n\n"
        f"Find subpoints across DIFFERENT sections that would lead to repetitive content "
        f"if both are written. Ignore minor thematic adjacency — only flag real duplication.\n\n"
        f"For each genuine conflict, output one line:\n"
        f"CONFLICT: S<x>.<y> <-> S<a>.<b> — <one-line reason>\n\n"
        f"If no real conflicts, output only: OK"
    )
    return ask(prompt, model, url, temperature=TEMP_CRITIC)


def generate_plan(
    theme: str,
    text_type: str,
    brief: str,
    target_words: int,
    n_sections: int,
    model: str,
    url: str,
) -> list[dict]:
    """Plan = list of {title, subpoints, target_words, act_index, act_name}."""
    words_per_section = target_words // n_sections
    subpoints_per_section = max(3, words_per_section // 400)

    # Phase 1: acts + titles in one call
    acts_titles = generate_acts_and_titles(theme, text_type, brief, n_sections, model, url)
    if not acts_titles:
        return []

    # Phase 2: subpoints — now seeing the full prior plan
    titles_only = [t for t, _ in acts_titles]
    sections: list[dict] = []
    prior_with_subpoints: list[tuple[str, list[str]]] = []

    for i, (title, act_idx) in enumerate(acts_titles):
        act_name = ACT_NAMES[act_idx]
        other_titles = [t for j, t in enumerate(titles_only) if j != i]
        subpoints = _generate_section_subpoints(
            theme, text_type, brief,
            section_title=title,
            act_name=act_name,
            other_titles=other_titles,
            prior_subpoints=prior_with_subpoints,
            n=subpoints_per_section,
            model=model, url=url,
        )
        sections.append({
            "title": title,
            "subpoints": subpoints,
            "target_words": words_per_section,
            "act_index": act_idx,
            "act_name": act_name,
        })
        prior_with_subpoints.append((title, subpoints))

    return sections


# ════════════════════════════════════════════════════════════════════════════
#   CONTENT GENERATION
# ════════════════════════════════════════════════════════════════════════════

_CONCLUSION_OPENERS = (
    "in conclusion", "in summary", "in closing", "in short", "in essence",
    "to summarize", "to conclude", "to sum up", "to recap",
    "overall,", "ultimately,", "thus,", "hence,", "therefore,",
)


def _strip_conclusion_paragraph(text: str) -> str:
    """Remove the last paragraph if it opens with a conclusion/summary marker."""
    paragraphs = [p for p in text.strip().split("\n\n") if p.strip()]
    if len(paragraphs) <= 1:
        return text
    last_lower = paragraphs[-1].strip().lower()
    if any(last_lower.startswith(marker) for marker in _CONCLUSION_OPENERS):
        return "\n\n".join(paragraphs[:-1]).strip()
    return text


def generate_intro(
    theme: str,
    text_type: str,
    brief: str,
    section_titles: list[str],
    model: str,
    url: str,
) -> str:
    """Phase 2: intro now sees the FULL list of section titles, not just the first 6."""
    ttype = get_type(text_type)
    # show all titles so the intro can foreshadow the actual arc
    titles_block = "\n".join(f"- {t}" for t in section_titles)
    brief_block = f"DIRECTING BRIEF (the opening must establish this thesis and angle):\n{brief}\n\n" if brief else ""
    prompt = (
        f"{brief_block}"
        f'Write an opening for a {ttype["label"]} titled "{theme}".\n\n'
        f"The text will move through these sections:\n{titles_block}\n\n"
        f"The opening must land the ANGLE from the brief in the first paragraph — "
        f"a specific scene, fact, contrast, or claim that signals what makes this treatment different. "
        f"By the end of paragraph 2 the reader should sense the THESIS without it being announced.\n\n"
        f"Style: {ttype['writing_style']}\n\n"
        f"Write 2-3 paragraphs. Hook the reader and establish why this matters. "
        f"No title, no heading — just write about the subject directly. "
        f"Do not write any sentence that references the text itself."
    )
    return ask(prompt, model, url, system=SYSTEM_STYLE, temperature=TEMP_CONTENT)


def generate_subpoint(
    theme: str,
    section_title: str,
    subpoint: str,
    text_type: str,
    model: str,
    url: str,
    *,
    prev_tail: str = "",
    written_subpoints: list[tuple[str, str]] | None = None,
    upcoming_subpoints: list[str] | None = None,
    prev_section_title: str = "",
    next_section_title: str = "",
    text_brief: str = "",
    # Phase 2 additions:
    current_act_name: str = "",
    completed_act_summaries: dict[str, str] | None = None,
    current_act_sections: list[tuple[str, str]] | None = None,   # [(title, summary), ...]
    position_info: str = "",
) -> str:
    """Main content prompt. Phase 1: style rules pulled into SYSTEM_STYLE.
    Phase 2: act-level memory keeps long texts coherent past section 8."""
    ttype = get_type(text_type)

    brief_block = (
        f"DIRECTING BRIEF (every paragraph must serve this):\n{text_brief}\n\n"
    ) if text_brief else ""

    # earlier acts (the most important long-range memory anchor)
    earlier_acts_block = ""
    if completed_act_summaries:
        lines = "\n".join(f'- {name}: {summary}' for name, summary in completed_act_summaries.items())
        earlier_acts_block = f"EARLIER ACTS (already established):\n{lines}\n\n"

    # current act context — last 2 sections of the current act
    current_act_block = ""
    if current_act_name:
        if current_act_sections:
            recent = current_act_sections[-2:]
            lines = "\n".join(f'- "{t}" → {s}' for t, s in recent)
            current_act_block = (
                f"CURRENT ACT: {current_act_name} ({ACT_PURPOSES.get(current_act_name,'')})\n"
                f"Recently in this act:\n{lines}\n\n"
            )
        else:
            current_act_block = (
                f"CURRENT ACT: {current_act_name} ({ACT_PURPOSES.get(current_act_name,'')})\n"
                f"(first section of this act)\n\n"
            )

    position_block = f"POSITION: {position_info}\n\n" if position_info else ""

    written_block = ""
    if written_subpoints:
        recent_written = written_subpoints[-2:]
        lines = "\n".join(f'- "{title}" → {snippet}' for title, snippet in recent_written)
        written_block = f"ALREADY WRITTEN here (do not repeat):\n{lines}\n\n"

    upcoming_block = ""
    if upcoming_subpoints:
        lines = "\n".join(f"- {sp}" for sp in upcoming_subpoints)
        upcoming_block = (
            f"COMING NEXT in this section (leave room for these — do not preempt them):\n"
            f"{lines}\n\n"
        )

    neighbours_block = ""
    if prev_section_title or next_section_title:
        parts = []
        if prev_section_title:
            parts.append(f'Previous section was "{prev_section_title}".')
        if next_section_title:
            parts.append(f'Next section will be "{next_section_title}".')
        neighbours_block = "STRUCTURAL POSITION: " + " ".join(parts) + "\n\n"

    continuity = (
        f"The prose immediately before this passage ends with:\n\"{prev_tail}\"\n"
        f"Continue naturally from there — pick up the thread, do not restate what was just said.\n\n"
    ) if prev_tail else ""

    # task placed at the TOP and BOTTOM so the model sees it twice
    task_line = f'YOUR TASK — develop exclusively this point:\n"{subpoint}"\n\n'

    prompt = (
        f"{brief_block}"
        f"{earlier_acts_block}"
        f"{current_act_block}"
        f"{position_block}"
        f"{task_line}"
        f'This passage belongs to the section "{section_title}".\n\n'
        f"You are writing inside a long, continuously flowing text — several paragraphs from "
        f"the middle of a book chapter or a long magazine article. The reader has been reading "
        f"for pages and will keep reading after this passage. No introduction, no conclusion — "
        f"body of the argument, picking up naturally and ending mid-flow.\n\n"
        f"{written_block}"
        f"{upcoming_block}"
        f"{neighbours_block}"
        f"{continuity}"
        f"Style: {ttype['writing_style']}\n\n"
        f"Length: write as long as the idea genuinely demands — typically 200 to 500 words. "
        f"Go shorter for a sharp single point, longer if the idea has multiple turns. Never pad.\n\n"
        f"End the last paragraph on a concrete detail, example, or implication — not a wrap-up sentence.\n\n"
        f'(REMINDER OF YOUR TASK: develop "{subpoint}" — nothing more.)'
    )
    return ask(prompt, model, url, system=SYSTEM_STYLE, temperature=TEMP_CONTENT)


def generate_section_fallback(
    theme: str,
    section: dict,
    text_type: str,
    model: str,
    url: str,
    text_brief: str = "",
) -> str:
    """Last-resort: if subpoints can't be generated, free-form the section."""
    ttype = get_type(text_type)
    brief_block = f"TEXT BRIEF:\n{text_brief}\n\n" if text_brief else ""
    prompt = (
        f"{brief_block}"
        f"You are writing a section that sits inside a long, continuously flowing text — "
        f"like several pages from the middle of a book chapter. No introduction, no conclusion — "
        f"just body paragraphs that develop the material and end mid-flow on a specific detail.\n\n"
        f'Write 5-6 paragraphs covering different angles of "{section["title"]}" '
        f'in a text about "{theme}".\n\n'
        f"Style: {ttype['writing_style']}\n\n"
        f"Do not repeat yourself across paragraphs."
    )
    return ask(prompt, model, url, system=SYSTEM_STYLE, temperature=TEMP_CONTENT)


def generate_subpoints_for_section(theme: str, section_title: str, n: int, model: str, url: str) -> list[str]:
    """Emergency fallback when plan has no subpoints for a section."""
    prompt = (
        f'List exactly {n} specific and distinct points to cover in the section "{section_title}" '
        f'of a text about "{theme}".\n'
        f"Each point must be a unique angle, example, or aspect — no repetition.\n"
        f"Return a plain numbered list, one item per line, no extra text."
    )
    return _parse_list(ask(prompt, model, url, temperature=TEMP_SUBPOINTS))[:n]


# ════════════════════════════════════════════════════════════════════════════
#   SECTION BUILDER
# ════════════════════════════════════════════════════════════════════════════

def build_section(
    theme: str,
    section: dict,
    text_type: str,
    model: str,
    url: str,
    *,
    text_brief: str = "",
    prev_section_title: str = "",
    next_section_title: str = "",
    initial_prev_tail: str = "",
    # Phase 2:
    completed_act_summaries: dict[str, str] | None = None,
    current_act_sections: list[tuple[str, str]] | None = None,
    position_info_fn=None,        # callable(j, K) -> str, optional
) -> str:
    subpoints = section.get("subpoints", [])

    if not subpoints:
        n_sp = max(3, section["target_words"] // 400)
        print(f"          generating {n_sp} subpoints on the fly...")
        subpoints = generate_subpoints_for_section(theme, section["title"], n_sp, model, url)

    if not subpoints:
        return generate_section_fallback(theme, section, text_type, model, url, text_brief)

    parts = []
    written: list[tuple[str, str]] = []
    prev_tail = initial_prev_tail
    K = len(subpoints)

    for i, sp in enumerate(subpoints):
        upcoming = subpoints[i + 1:]
        print(f"          subpoint {i+1}/{K}: {sp[:60]}")
        position_info = position_info_fn(i, K) if position_info_fn else ""
        content = generate_subpoint(
            theme, section["title"], sp, text_type, model, url,
            prev_tail=prev_tail,
            written_subpoints=written,
            upcoming_subpoints=upcoming,
            prev_section_title=prev_section_title if i == 0 else "",
            next_section_title=next_section_title if i == K - 1 else "",
            text_brief=text_brief,
            current_act_name=section.get("act_name", ""),
            completed_act_summaries=completed_act_summaries,
            current_act_sections=current_act_sections,
            position_info=position_info,
        )
        content = _strip_conclusion_paragraph(content)
        parts.append(content)
        written.append((sp, _snippet(content)))
        prev_tail = content[-600:] if len(content) > 600 else content

    return "\n\n".join(parts)


# ════════════════════════════════════════════════════════════════════════════
#   SUMMARIES, THREADS, TRANSITIONS, CONCLUSION
# ════════════════════════════════════════════════════════════════════════════

def summarise_section(theme: str, section_title: str, content: str, model: str, url: str) -> str:
    """Hybrid: feed opening + middle + closing paragraphs (rather than head/tail chars).

    Captures the section's arc more reliably than the previous head+tail char slice,
    which often cut mid-sentence and missed the section's actual move.
    """
    paragraphs = [p for p in content.strip().split("\n\n") if p.strip()]
    if len(paragraphs) <= 3:
        excerpt = "\n\n".join(paragraphs)
    else:
        first  = paragraphs[0]
        last   = paragraphs[-1]
        middle = paragraphs[len(paragraphs) // 2]
        excerpt = f"OPENING:\n{first}\n\nMIDDLE:\n{middle}\n\nCLOSING:\n{last}"

    prompt = (
        f'In a single sentence (max 40 words), summarise what the section "{section_title}" '
        f'actually argued or showed in a text on "{theme}". '
        f'Capture the MOVE the section made — what shifted from its opening to its closing — '
        f'not just the topic.\n'
        f'No preamble, no quotes, just the sentence.\n\n'
        f'{excerpt}'
    )
    return ask(prompt, model, url, temperature=TEMP_SUMMARY).strip().strip('"')


def summarise_act(act_name: str, theme: str, section_summaries_in_act: list[str], model: str, url: str) -> str:
    """Phase 2 — B4: one short paragraph summarising what an act actually established.

    Used as long-range memory by subsequent acts' subpoint prompts.
    """
    if not section_summaries_in_act:
        return ""
    summaries = "\n".join(f"- {s}" for s in section_summaries_in_act)
    prompt = (
        f'In 2-3 sentences (max 80 words), summarise what the {act_name} act of a text about "{theme}" '
        f'actually argued, established, or showed across these sections:\n\n{summaries}\n\n'
        f'Capture the arc — what shifted from start to end of the act, what is now in play '
        f'for the next act to build on.\n'
        f'No preamble, just the summary.'
    )
    return ask(prompt, model, url, temperature=TEMP_SUMMARY).strip().strip('"')


def synthesise_threads(
    theme: str,
    brief: str,
    section_summaries: list[str],
    act_summaries: dict[str, str],
    model: str,
    url: str,
) -> str:
    """Phase 2 — B10: before writing the conclusion, identify 3-5 threads
    that actually run through the WHOLE text (not just the last 6 sections)."""
    sec_block = "\n".join(f"{i+1}. {s}" for i, s in enumerate(section_summaries))
    acts_block = "\n".join(f"- {name}: {summary}" for name, summary in act_summaries.items() if summary)
    prompt = (
        f"DIRECTING BRIEF:\n{brief}\n\n"
        f'Read these summaries from a text about "{theme}":\n\n'
        f"ACTS:\n{acts_block}\n\n"
        f"SECTIONS:\n{sec_block}\n\n"
        f"Identify the 3-5 thematic threads that run across the whole text. "
        f"For each: name it in 2-4 words, then write one sentence (max 25 words) "
        f"on how the text developed it from start to finish.\n\n"
        f"Output exactly 3-5 lines, each formatted as:\n"
        f"THREAD_NAME — how it developed.\n\n"
        f"No preamble. No numbering."
    )
    return ask(prompt, model, url, temperature=TEMP_SUMMARY).strip()


def generate_transition(
    theme: str,
    from_title: str,
    to_title: str,
    prev_tail: str,
    next_first_subpoint: str,
    model: str,
    url: str,
) -> str:
    """Phase 2: transition now sees actual prev content tail and next opening,
    not just two titles. This fixes the 'mechanical bridge' problem."""
    tail_block  = f'The previous section ended like this:\n"{prev_tail}"\n\n' if prev_tail else ""
    next_block  = f'The next section will open by addressing: "{next_first_subpoint}"\n\n' if next_first_subpoint else ""
    prompt = (
        f'Write 1-2 sentences that bridge a section about "{from_title}" '
        f'into a section about "{to_title}" within a text about "{theme}".\n\n'
        f"{tail_block}"
        f"{next_block}"
        f'Find a conceptual link and let prose flow. '
        f'Do not use mechanical phrases like "In the next section", "Moving on", "Now we turn to". '
        f'Flowing prose only, no markdown, no headers.'
    )
    return ask(prompt, model, url, system=SYSTEM_STYLE, temperature=TEMP_TRANSITION)


def generate_conclusion(
    theme: str,
    text_type: str,
    brief: str,
    threads: str,
    recent_section_summaries: list[str],
    model: str,
    url: str,
) -> str:
    """Phase 2 — B10: conclusion now reads the synthesised threads (covering
    the WHOLE text), not just the last 6 summaries."""
    ttype = get_type(text_type)
    brief_block = f"DIRECTING BRIEF (the close must honour this thesis and purpose):\n{brief}\n\n" if brief else ""
    threads_block = f"THE TEXT DEVELOPED THESE THREADS:\n{threads}\n\n" if threads else ""
    recent_block = ""
    if recent_section_summaries:
        recent = recent_section_summaries[-4:]
        lines = "\n".join(f"- {s}" for s in recent)
        recent_block = f"THE LAST FEW SECTIONS LANDED:\n{lines}\n\n"

    prompt = (
        f'{brief_block}'
        f'{threads_block}'
        f'{recent_block}'
        f'Write a closing for a {ttype["label"]} titled "{theme}".\n\n'
        f"The close must respond to what was actually built above — not a generic wrap-up. "
        f"Land the THESIS/PROMISE one more time, but transformed by everything the text built. "
        f"Leave the reader with one memorable thought, open question, or forward look.\n\n"
        f"Style: {ttype['writing_style']}\n\n"
        f"Write 2-3 paragraphs. Do not recap section by section. No title, no heading."
    )
    return ask(prompt, model, url, system=SYSTEM_STYLE, temperature=TEMP_CONTENT)


# ════════════════════════════════════════════════════════════════════════════
#   MAIN PIPELINE
# ════════════════════════════════════════════════════════════════════════════

def process_text(
    conn,
    text_id: int,
    topic: str,
    theme: str,
    text_type: str,
    target_words: int,
    tolerance: float,
    n_sections: int,
    model: str,
    url: str,
    output_dir: str,
    transitions: bool = False,
) -> bool:
    min_words = int(target_words * (1 - tolerance))
    ttype = get_type(text_type)

    try:
        print(f"    [type] {ttype['label']}")

        # ── 1. Brief ─────────────────────────────────────────────────────────
        print(f"    [brief] {theme[:70]}")
        text_brief = generate_text_brief(theme, text_type, model, url)
        print(f"        {_snippet(text_brief, 160)}")

        # ── 2. Plan (acts + titles + subpoints) ──────────────────────────────
        print(f"    [plan]")
        plan = generate_plan(theme, text_type, text_brief, target_words, n_sections, model, url)
        if not plan:
            print(f"    [error] empty plan")
            update_status(conn, text_id, "failed")
            return False
        save_plan(conn, text_id, plan)
        total_subpoints = sum(len(s.get("subpoints", [])) for s in plan)
        act_counts = {name: 0 for name in ACT_NAMES}
        for s in plan:
            act_counts[s.get("act_name", "?")] = act_counts.get(s.get("act_name", "?"), 0) + 1
        print(f"    [plan] {len(plan)} sections, {total_subpoints} subpoints, acts={act_counts}")

        # ── 2b. Critic (logged, not auto-fixed in this phase) ────────────────
        critique = critique_plan(plan, model, url)
        if critique.strip().upper() != "OK":
            print(f"    [critic] {_snippet(critique, 200)}")
        else:
            print(f"    [critic] OK")

        section_titles = [s["title"] for s in plan]

        # ── 3. Intro (sees all titles) ───────────────────────────────────────
        print(f"    [intro]")
        intro = generate_intro(theme, text_type, text_brief, section_titles, model, url)

        # ── 4. Sections with running act memory ──────────────────────────────
        # Per-section bookkeeping kept in parallel arrays so we can regenerate
        # the shortest sections later if total word count falls short.
        section_contents: list[str] = []
        section_summaries: list[str] = []
        completed_act_summaries: dict[str, str] = {}
        current_act_idx = -1
        current_act_pairs: list[tuple[str, str]] = []   # (title, summary) of completed sections in current act
        prev_section_tail = intro[-600:] if len(intro) > 600 else intro

        N = len(plan)

        for i, section in enumerate(plan):
            sec_act_idx = section["act_index"]
            sec_act_name = section["act_name"]

            # crossed into a new act — summarise the just-finished one
            if i > 0 and sec_act_idx != current_act_idx:
                finished_name = ACT_NAMES[current_act_idx]
                act_summary = summarise_act(
                    finished_name, theme,
                    [s for _, s in current_act_pairs],
                    model, url,
                )
                completed_act_summaries[finished_name] = act_summary
                print(f"    [act ✓] {finished_name}: {_snippet(act_summary, 140)}")
                current_act_pairs = []

            current_act_idx = sec_act_idx

            sp_count = len(section.get("subpoints", []))
            print(f"    [section {i+1}/{N} | {sec_act_name}] {section['title'][:55]}  ({sp_count} subpoints)")

            prev_title = plan[i - 1]["title"] if i > 0 else ""
            next_title = plan[i + 1]["title"] if i < N - 1 else ""

            content = build_section(
                theme, section, text_type, model, url,
                text_brief=text_brief,
                prev_section_title=prev_title,
                next_section_title=next_title,
                initial_prev_tail=prev_section_tail,
                completed_act_summaries=completed_act_summaries,
                current_act_sections=list(current_act_pairs),
                position_info_fn=lambda j, K, _i=i, _N=N: f"passage {j+1} of {K} in section {_i+1} of {_N}",
            )

            summary = summarise_section(theme, section["title"], content, model, url)
            section_contents.append(content)
            section_summaries.append(summary)
            current_act_pairs.append((section["title"], summary))

            wc = word_count(content)
            print(f"        done: {wc}w   [sum] {_snippet(summary, 120)}")

            prev_section_tail = content[-600:] if len(content) > 600 else content

        # final act summary
        if current_act_idx >= 0 and current_act_pairs:
            finished_name = ACT_NAMES[current_act_idx]
            completed_act_summaries[finished_name] = summarise_act(
                finished_name, theme,
                [s for _, s in current_act_pairs],
                model, url,
            )
            print(f"    [act ✓] {finished_name}: {_snippet(completed_act_summaries[finished_name], 140)}")

        # ── 5. Threads + Conclusion ──────────────────────────────────────────
        print(f"    [threads]")
        threads = synthesise_threads(theme, text_brief, section_summaries, completed_act_summaries, model, url)
        print(f"        {_snippet(threads, 200)}")

        print(f"    [conclusion]")
        conclusion = generate_conclusion(theme, text_type, text_brief, threads, section_summaries, model, url)

        # ── 6. Length check — regenerate shortest sections (replaces extend) ─
        total_wc = (
            word_count(intro)
            + sum(word_count(c) for c in section_contents)
            + word_count(conclusion)
        )

        regen_attempts = 0
        while total_wc < min_words and regen_attempts < 2:
            shortfall = min_words - total_wc
            # find two shortest sections
            ranked = sorted(range(N), key=lambda k: word_count(section_contents[k]))[:2]
            print(f"    [regen] short by {shortfall}w — regenerating sections {[k+1 for k in ranked]}")
            for idx in ranked:
                section = plan[idx]
                old_n = len(section.get("subpoints", []))
                target_n = max(old_n + 2, old_n * 2)
                print(f"        sec {idx+1} ({old_n} → {target_n} subpoints)")

                other_titles = [s["title"] for k, s in enumerate(plan) if k != idx]
                prior = [(plan[k]["title"], plan[k].get("subpoints", [])) for k in range(N) if k != idx]
                new_subpoints = _generate_section_subpoints(
                    theme, text_type, text_brief,
                    section_title=section["title"],
                    act_name=section["act_name"],
                    other_titles=other_titles,
                    prior_subpoints=prior,
                    n=target_n,
                    model=model, url=url,
                )
                if new_subpoints:
                    section["subpoints"] = new_subpoints

                prev_title = plan[idx - 1]["title"] if idx > 0 else ""
                next_title = plan[idx + 1]["title"] if idx < N - 1 else ""
                prev_tail_for_regen = (
                    section_contents[idx - 1][-600:] if idx > 0 else (intro[-600:] if len(intro) > 600 else intro)
                )

                # act memory: everything except the section we're regenerating
                current_act_sections_for_regen = [
                    (plan[k]["title"], section_summaries[k])
                    for k in range(idx)
                    if plan[k]["act_index"] == section["act_index"]
                ]

                new_content = build_section(
                    theme, section, text_type, model, url,
                    text_brief=text_brief,
                    prev_section_title=prev_title,
                    next_section_title=next_title,
                    initial_prev_tail=prev_tail_for_regen,
                    completed_act_summaries=completed_act_summaries,
                    current_act_sections=current_act_sections_for_regen,
                    position_info_fn=lambda j, K, _i=idx, _N=N: f"passage {j+1} of {K} in section {_i+1} of {_N}",
                )
                section_contents[idx] = new_content
                section_summaries[idx] = summarise_section(theme, section["title"], new_content, model, url)
                print(f"            new wc: {word_count(new_content)}w")

            total_wc = (
                word_count(intro)
                + sum(word_count(c) for c in section_contents)
                + word_count(conclusion)
            )
            regen_attempts += 1

        # ── 7. Assemble and write ────────────────────────────────────────────
        parts = [f"# {theme}\n\n{intro}"]
        for i, section in enumerate(plan):
            section_text = f"## {section['title']}\n\n{section_contents[i]}"
            if transitions and i < N - 1:
                next_first_sp = ""
                if plan[i + 1].get("subpoints"):
                    next_first_sp = plan[i + 1]["subpoints"][0]
                trans = generate_transition(
                    theme,
                    section["title"],
                    plan[i + 1]["title"],
                    prev_tail=section_contents[i][-600:],
                    next_first_subpoint=next_first_sp,
                    model=model, url=url,
                )
                section_text += f"\n\n{trans}"
            parts.append(section_text)
        parts.append(f"## Conclusion\n\n{conclusion}")
        full_text = "\n\n".join(parts)
        total_wc = word_count(full_text)

        def _sanitize(s: str, limit: int = 80) -> str:
            s = re.sub(r"[^\w\s-]", "", s)[:limit].strip().replace(" ", "_")
            return s or "untitled"

        model_dir  = _sanitize(model, 60)
        topic_dir  = _sanitize(topic, 60)
        theme_part = _sanitize(theme, 80)
        out_dir = Path(output_dir) / model_dir / topic_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        filepath = str(out_dir / f"{model_dir}_{text_id:04d}_{theme_part}.txt")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(full_text)

        save_done(conn, text_id, total_wc, filepath)
        status = "OK" if total_wc >= min_words else "SHORT"
        print(f"    [{status}] {total_wc} words >> {filepath}")
        return True

    except Exception as e:
        import traceback
        print(f"    [error] {e}")
        traceback.print_exc()
        update_status(conn, text_id, "failed")
        return False
