"""Check the paper's prose against how human-written ML papers read.

    python paper/check_style.py            # report for paper/main.tex
    python paper/check_style.py --quiet    # the table only

Two kinds of check:

1. Rates, compared with the range measured on eight well-known papers written before chat assistants existed
   (DDPM, ROME, Prompt-to-Prompt, Video Diffusion Models, Do ViTs See Like CNNs, ImageNetV2, classifier-free guidance,
   Lottery Ticket; first 7,000 words of each, 17 Dec 2026). A rate outside the range is a habit no human paper in
   the sample has.
2. Sentences that match patterns readers and detectors associate with machine-written text: "X, not Y" contrasts,
   a colon followed by a punchline, runs of short flat sentences, the vocabulary lists of Kobak et al. (Science
   Advances 2025) and Wikipedia's "Signs of AI writing", stock openers and closers.

A flagged sentence is a prompt to look at it, not a rule: human papers use most of these now and then. What they
do not do is use one of them in every paragraph.

ICML 2027 format reminders it also checks: section titles with content words capitalised, an abstract of one
paragraph and at most six sentences.
"""
from __future__ import annotations

import io
import re
import statistics as st
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parent / "main.tex"

# measure: (low, high) over the eight reference papers
HUMAN = {
    "sentence length, mean": (15.8, 21.5), "sentence length, median": (12, 19.5), "sentence length, sd": (9.0, 13.9),
    "% sentences of 10 words or fewer": (21, 44), "% sentences of 30 words or more": (8, 26),
    "commas per sentence": (0.91, 2.61), "colons per 1000 words": (3.1, 10.1), "semicolons per 1000 words": (0.0, 6.7),
    "'we' per 1000 words": (10.5, 15.3), "', not' per 1000 words": (0.0, 0.2), "'rather than' per 1000 words": (0.0, 0.3),
    "'however' per 1000 words": (0.3, 2.0), "hedges per 1000 words": (1.4, 5.0),
}
VOCAB = ("delve delves delving pivotal intricate intricacies showcase showcases showcasing underscore underscores "
         "underscoring tapestry testament meticulous meticulously seamless seamlessly paramount multifaceted holistic "
         "realm landscape leverage leverages leveraging foster fosters fostering groundbreaking transformative harness "
         "harnessing elucidate unveil unveils garner boasts vibrant commendable unwavering notably crucially "
         "furthermore moreover additionally comprehensive").split()
STOCK = [r"it is worth noting", r"it is important to note", r"plays? a (crucial|key|vital|pivotal) role", r"in summary,",
         r"in conclusion,", r"overall,", r"a testament to", r"sheds? light on", r"paves? the way", r"stands? as",
         r"serves? as", r"not only", r"honest", r"\bsimply\b", r"\bvery\b(?! (fast|slowly|slow))", r"\bextremely\b",
         r"\bessentially\b", r"which is the point", r"the key (insight|takeaway)"]
HEDGES = r"\b(may|might|could|suggests?|appears?|seems?|likely|roughly|approximately|perhaps|possibly|we believe)\b"
ABBR = r"(?:e\.g|i\.e|et al|Fig|Figs|Eq|Eqs|Sec|Tab|vs|cf|resp|approx)\."
SMALL = {"a", "an", "the", "and", "or", "of", "in", "on", "to", "for", "with", "at", "by", "from", "versus", "is", "as"}


def detex(src: str) -> tuple[str, list[str], str]:
    """Main-body prose (abstract to \\appendix) as paragraphs, the section titles, and the abstract."""
    src = src.replace("\r\n", "\n")
    body = src[src.index("\\begin{abstract}"): src.index("\\appendix")]
    body = re.sub(r"(?<!\\)%.*", "", body)
    titles = re.findall(r"\\section\*?\{([^{}]*)\}", body)
    body = re.sub(r"\\begin\{(figure\*?|table\*?|equation\*?|align\*?)\}.*?\\end\{\1\}", " ", body, flags=re.S)
    body = re.sub(r"\\bibliographystyle\{[^}]*\}|\\bibliography\{[^}]*\}", "", body)
    t = re.sub(r"\\(citep|citet|cite)\{[^}]*\}", "(CITE)", body)
    t = re.sub(r"(Section|Figure|Table|Appendix)~\\ref\{[^}]*\}", r"\1 N", t)
    t = re.sub(r"\\(ref|label)\{[^}]*\}", "", t)
    t = re.sub(r"\$[^$]*\$", "MATH", t)
    t = re.sub(r"(?m)^\\(textbf|paragraph)\{[^{}]*\}\s*", "", t)          # run-in paragraph heads
    t = re.sub(r"\\(textbf|emph|textit|texttt|text|small|paragraph)\{([^{}]*)\}", r"\2", t)
    t = re.sub(r"\\(section|subsection)\*?\{([^{}]*)\}", "\n\n", t)
    t = re.sub(r"\\item", " ", t)
    t = re.sub(r"\\(begin|end)\{itemize\}(\\setlength\\itemsep\{[^}]*\})?", " ", t)
    t = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?", "\n\n", t)
    t = t.replace("``", "\u201c").replace("''", "\u201d").replace("---", "\u2014").replace("--", "\u2013")
    t = t.replace("~", " ").replace("\\%", "%").replace("\\,", " ").replace("\\ ", " ").replace("{,}", ",")
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t).replace("{", "").replace("}", "")
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", t)]
    paras = [p for p in paras if len(p.split()) >= 4]
    return "\n".join(paras), titles, paras[0] if paras else ""


def sentences(text: str) -> list[str]:
    t = re.sub(ABBR, lambda m: m.group(0).replace(".", "\u2024"), text)
    t = re.sub(r"(\d)\.(\d)", "\\1\u2024\\2", t)
    parts = re.split(r"(?<=[.!?])[\"\u201d)]?\s+(?=[A-Z\u201c(\[])", t)
    return [p.strip().replace("\u2024", ".") for p in parts if len(p.split()) >= 2]


def rates(text: str) -> dict[str, float]:
    words = len(text.split())
    sents = [s for p in text.split("\n") for s in sentences(p)]
    # lengths over prose sentences only (at least 80% plain words), as for the reference papers: their PDF text
    # carries equations and table rows that would otherwise count as sentences
    prose = lambda s: sum(bool(re.fullmatch(r"[A-Za-z][A-Za-z\-']*[.,;:)]?", w)) for w in s.split()) >= 0.8 * len(s.split())
    n = [len(s.split()) for s in sents if 3 <= len(s.split()) <= 90 and prose(s)]
    low = text.lower()
    k = lambda pat: round(1000 * len(re.findall(pat, low)) / words, 1)
    return {
        "sentence length, mean": round(st.mean(n), 1), "sentence length, median": st.median(n),
        "sentence length, sd": round(st.pstdev(n), 1),
        "% sentences of 10 words or fewer": round(100 * sum(x <= 10 for x in n) / len(n)),
        "% sentences of 30 words or more": round(100 * sum(x >= 30 for x in n) / len(n)),
        "commas per sentence": round(text.count(",") / len(sents), 2),
        "colons per 1000 words": k(r":(?=\s)"), "semicolons per 1000 words": k(r";"),
        "'we' per 1000 words": k(r"\bwe\b"), "', not' per 1000 words": k(r", not \b"),
        "'rather than' per 1000 words": k(r"\brather than\b"), "'however' per 1000 words": k(r"\bhowever\b"),
        "hedges per 1000 words": k(HEDGES),
    }


def flags(text: str) -> list[tuple[str, str]]:
    out = []
    for para in text.split("\n"):
        sents = sentences(para)
        if len(sents) == 1 and len(para.split()) > 12:
            out.append(("one-sentence paragraph", para[:110]))
        run = 0
        for s in sents:
            low, nw = s.lower(), len(s.split())
            run = run + 1 if nw <= 10 else 0
            if run == 3:
                out.append(("3 short sentences in a row", s))
            if nw <= 4:
                out.append(("very short sentence", s))
            if re.search(r", not \b|\bnot (just|only|merely|simply) [^.;]{1,60}\bbut\b|\brather than\b", low):
                out.append(("contrast (X, not Y / rather than)", s))
            if re.search(r":\s+[a-z\u201c]", s) and not re.match(r"^[^:]{0,25}:", s):
                out.append(("colon before a clause", s))
            if "\u2014" in s:
                out.append(("em dash", s))
            for w in VOCAB:
                if re.search(rf"\b{w}\b", low):
                    out.append((f"flagged word '{w}'", s))
            for pat in STOCK:
                if re.search(pat, low):
                    out.append((f"stock phrase /{pat}/", s))
            if re.search(r", (highlighting|underscoring|emphasi[sz]ing|ensuring|reflecting|showcasing|enabling|making it)\b", low):
                out.append(("trailing -ing clause", s))
    return out


def main() -> None:
    quiet = "--quiet" in sys.argv
    text, titles, abstract = detex(io.open(TEX, encoding="utf-8").read())
    r = rates(text)
    print(f"{len(text.split())} words of main-body prose\n")
    print(f"{'measure':<36}{'paper':>8}   human papers")
    outside = 0
    for key, (lo, hi) in HUMAN.items():
        ok = lo <= r[key] <= hi
        outside += not ok
        print(f"{key:<36}{r[key]:>8}   {lo}-{hi}{'' if ok else '   <-- outside'}")
    fl = flags(text)
    kinds: dict[str, int] = {}
    for kind, _ in fl:
        kinds[kind] = kinds.get(kind, 0) + 1
    print(f"\n{outside} rates outside the human range; {len(fl)} flagged sentences")
    for kind, c in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"  {c:3d}  {kind}")
    fmt = []
    for t in titles:
        bad = [w for i, w in enumerate(re.findall(r"[A-Za-z][A-Za-z\-']*", t)) if w[0].islower() and (i == 0 or w not in SMALL)]
        if bad:
            fmt.append(f"section title not in title case: {t!r} ({', '.join(bad)})")
    na = len(sentences(abstract))
    if na > 6:
        fmt.append(f"abstract has {na} sentences (ICML: one paragraph, ideally 4-6)")
    for f in fmt:
        print("format:", f)
    if not quiet:
        print()
        for kind, s in fl:
            print(f"[{kind}] {s[:230]}")


if __name__ == "__main__":
    main()
