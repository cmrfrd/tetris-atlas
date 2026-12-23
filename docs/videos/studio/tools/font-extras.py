"""Cut the glyphs the web subsets lack from the full STIX Two fonts, and declare them.

    uv run --with fonttools --with brotli python3 tools/font-extras.py

The fontsource files the studio loads hold the Latin subset only, so superscript digits (2²⁰⁰), the
subscript in log₂, ℕ, arrows and logic signs were drawn in whatever face the browser fell back to,
visibly different from STIX. This writes two small WOFF2 files under src/components/base/assets/fonts/ (superscripts,
subscripts and letterlike symbols from STIX Two Text; arrows, operators and shapes from STIX Two
Math, the same design) and src/components/base/fonts-extra.css, which adds them as extra faces of both families
the scenes use ("STIX Two Text" and "Inconsolata"). Each face's unicode-range leaves out every
character the loaded subset already has, so no glyph drawn before changes. The fonts are under the
SIL Open Font License; the source files are the ones macOS ships.
"""
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

STUDIO = Path(__file__).resolve().parents[1]
OUT = STUDIO / "src/components/base/assets/fonts"
SYSTEM = Path("/System/Library/Fonts/Supplemental")
FONTSOURCE = STUDIO / "node_modules/@fontsource"
LOADED = {"STIX Two Text": FONTSOURCE / "stix-two-text/files/stix-two-text-latin-400-normal.woff2",
          "Inconsolata": FONTSOURCE / "inconsolata/files/inconsolata-latin-400-normal.woff2"}
# Each extra file: its source and the Unicode blocks it serves.
EXTRAS = {
    "stix-text-extra": (SYSTEM / "STIXTwoText.ttf", [(0x2070, 0x209F), (0x2100, 0x214F)]),
    "stix-math-extra": (SYSTEM / "STIXTwoMath.otf", [(0x2190, 0x21FF), (0x2200, 0x22FF), (0x25A0, 0x25FF)]),
}


def ranges(points):
    """Code points as a CSS unicode-range: runs of consecutive points joined."""
    runs, points = [], sorted(points)
    for p in points:
        if runs and p == runs[-1][1] + 1:
            runs[-1][1] = p
        else:
            runs.append([p, p])
    return ", ".join(f"U+{a:04X}" if a == b else f"U+{a:04X}-{b:04X}" for a, b in runs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    loaded = {family: set(TTFont(path).getBestCmap()) for family, path in LOADED.items()}
    rules = ["/* Written by tools/font-extras.py: glyphs the Latin web subsets lack, from the full STIX Two fonts. */"]
    for name, (source, blocks) in EXTRAS.items():
        have = set(TTFont(source).getBestCmap())
        wanted = {p for a, b in blocks for p in range(a, b + 1)} & have
        options = subset.Options()
        options.flavor = "woff2"
        options.layout_features = ["*"]
        font = TTFont(source)
        sub = subset.Subsetter(options)
        sub.populate(unicodes=wanted)
        sub.subset(font)
        font.flavor = "woff2"
        font.save(OUT / f"{name}.woff2")
        for family, present in loaded.items():
            rules.append(f"@font-face {{\n  font-family: '{family}';\n  font-style: normal;\n  font-weight: 400;\n"
                         f"  src: url(./assets/fonts/{name}.woff2) format('woff2');\n  unicode-range: {ranges(wanted - present)};\n}}")
        print(f"{name}.woff2: {len(wanted)} glyphs, {(OUT / f'{name}.woff2').stat().st_size} bytes")
    (STUDIO / "src/components/base/fonts-extra.css").write_text("\n".join(rules) + "\n")


if __name__ == "__main__":
    main()
