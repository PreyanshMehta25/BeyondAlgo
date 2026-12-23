
from __future__ import annotations

import re
import sys

from beyondalgo.config import PROJECT_ROOT

PAPER = PROJECT_ROOT / "paper"
STANDARD = set("""
section subsection textbf emph cite ref label input begin end centering caption setlength tabcolsep footnotesize
toprule midrule bottomrule multicolumn cmidrule includegraphics textwidth item ldots texttt mathrm sqrt frac tfrac
bar hat sigma theta Theta mathcal arg max min left right Phi gamma ell le in Bigl Bigr bigl bigr dots node draw
tiny scriptsize textit IEEEauthorblockN IEEEauthorblockA maketitle title author bibliographystyle bibliography
documentclass usepackage usetikzlibrary IEEEoverridecommandlockouts small multirow cdot times dagger binom Delta Large clearpage onecolumn setcounter thesection vspace rho pm alpha tau
quad qquad mid text widehat noindent url Comment Else EndFor EndIf For If State affiliation appendix
corref cortext ead eqref ge gets journal linenumbers mathbb mathbf sep top
approx beta big lceil rceil thetable thefigure arabic renewcommand columnwidth
""".split())


def main() -> int:
    global PAPER
    if len(sys.argv) > 1:
        PAPER = PROJECT_ROOT / sys.argv[1]
    numbers = "".join(p.read_text(encoding="utf-8") for p in sorted(PAPER.glob("numbers*.tex")))
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", numbers))
    files = sorted((PAPER / "sections").glob("*.tex")) + [PAPER / "main.tex"]
    if (PAPER / "supplement.tex").exists():
        files.append(PAPER / "supplement.tex")
    texts = {f.name: f.read_text(encoding="utf-8") for f in files}
    problems = []

    used = set()
    for t in texts.values():
        used |= set(re.findall(r"(?<!\\)\\([A-Za-z]+)", t))  
    undefined = sorted(used - defined - STANDARD)
    if undefined:
        problems.append(f"undefined commands: {undefined}")

    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cites = set()
    for t in texts.values():
        for group in re.findall(r"\\cite\{([^}]*)\}", t):
            cites |= {c.strip() for c in group.split(",")}
    if cites - keys:
        problems.append(f"citations without bib entry: {sorted(cites - keys)}")
    if keys - cites:
        problems.append(f"bib entries never cited: {sorted(keys - cites)}")

    labels, refs = set(), set()
    for t in texts.values():
        labels |= set(re.findall(r"\\label\{([^}]*)\}", t))
        refs |= set(re.findall(r"\\ref\{([^}]*)\}", t))
    if refs - labels:
        problems.append(f"undefined references: {sorted(refs - labels)}")
    if labels - refs:
        print(f"note: labels never referenced: {sorted(labels - refs)}")

    for t in texts.values():
        for inp in re.findall(r"\\input\{(tables/[^}]*)\}", t):
            if not (PAPER / f"{inp}.tex").exists():
                problems.append(f"missing table file {inp}.tex")
        for fig in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", t):
            if not (PAPER / fig).exists():
                problems.append(f"missing figure {fig}")

    allowed = {"0.10", "0.05", "0.15", "0.95", "0.5", "1.0", "3.5", "0.2", "2.0", "7.9.2", "0.8.24", "3.13", "4.7",
               "7.16", "1.00", "1.000", "4.25",
               "0.99", "1.96", "2.2", "2.3",
               "0.075", "0.025", "0.04", "0.01"}  
    for name, t in texts.items():
        body = re.sub(r"%.*", "", t)
        body = re.sub(r"\d+\.\d+\\(textwidth|linewidth|columnwidth)", "", body)  
        for num in re.findall(r"(?<![\w.\\{])(\d+\.\d+)(?![\w.])", body):
            if num not in allowed:
                problems.append(f"{name}: hard-coded number {num} (should be a generated macro?)")

    if (PAPER / "reference_verification.json").exists():
        import json
        ver = json.loads((PAPER / "reference_verification.json").read_text())
        bad = [r["key"] for r in ver if not r["verified"]]
        if bad:
            problems.append(f"unverified references: {bad}")
        if {r["key"] for r in ver} != keys:
            problems.append("reference_verification.json is out of date with references.bib")

    print("\n".join(problems) if problems else "manuscript static checks passed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
