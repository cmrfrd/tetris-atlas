"""Build gallery.html: every scene of every video on one page.

Each film (src/films/<film>/) is shown whole and by chapter, as far as it has
been kept, then the slides. Every clip shows its last frame until it plays,
and the page is written with relative links, so it opens straight from disk.

    python3 tools/gallery.py

What each slide is for is read from src/films/tetris-slides/slides.json, and the conventions the
slides share from gallery/assets/slide-conventions.html.
"""
from html import escape
from pathlib import Path
import json
import os
import subprocess

TOOLS = Path(__file__).resolve().parent
STUDIO = TOOLS.parent
HERE = STUDIO.parent  # docs/videos: the page is written here and its links start here
OUT = HERE.parents[1] / "artifacts/output/videos"
CLIPS = OUT / "studio"
NOTES = json.loads((STUDIO / "src/films/tetris-slides/slides.json").read_text())
# The proposed motifs: [title, what it is and where it would go], in the order shown.
MOTIFS = json.loads((STUDIO / "src/films/tetris-slides/motifs/catalog.json").read_text())

SLIDES = [
    ("Opening, dividing and closing", ["title", "chapter", "number", "end"]),
    ("The subject", ["subject", "compare", "pause", "recap"]),
    ("Explaining", ["tree", "statement", "code", "chart", "sets", "flow"]),
    ("The argument and the whole picture", ["rate", "corridor", "graph"]),
]
# The films, in the order the page shows them.
FILMS = ["seven-bag", "parity", "markov-state", "census-bounds", "board-set", "uniform"]


def run(*command):
    subprocess.run(command, check=True)


def probe(path):
    return json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_format", "-show_chapters", "-of", "json", str(path)]))


def seconds(path):
    return float(probe(path)["format"]["duration"])


def clock(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def link(path):
    return escape(os.path.relpath(path, HERE))


def figure(video, poster, title, note):
    return (f'  <figure><video src="{link(video)}" poster="{link(poster)}" preload="none" tabindex="0" aria-label="{escape(title)}"></video>\n'
            f'    <figcaption><b>{escape(title)}</b>{escape(note)}</figcaption></figure>\n')


def main():
    parts = []

    # Each film, as far as its chapters have been kept.
    rebuilt_films = []
    for name in FILMS:
        source = STUDIO / "src/films" / name / "script.json"
        if not source.exists():
            continue
        script = json.loads(source.read_text())
        rebuilt = CLIPS / name
        done = [c for c in script["chapters"] if (rebuilt / "chapters" / f"{c['number']:02d}.mp4").exists()]
        if not done:
            continue
        rebuilt_films.append((name, script["film"]))
        joined = rebuilt / f"{name}.mp4"
        whole = "all" if len(done) == len(script["chapters"]) else f"{len(done)} of"
        parts.append(f'<h2 id="{name}">{escape(script["film"])}</h2>\n'
                     f'<p>{whole.capitalize()} {len(script["chapters"])} chapters, timed to the scratch voice. '
                     'The first player is those chapters joined, with chapter marks and subtitles.</p>\n<div class="frames">\n')
        if joined.exists():
            parts.append(figure(joined, rebuilt / "chapters/01.png", "The whole film" if whole == "all" else "Joined so far", clock(seconds(joined))))
        for c in done:
            clip = rebuilt / "chapters" / f"{c['number']:02d}.mp4"
            parts.append(figure(clip, clip.with_suffix(".png"), f"{c['number']:02d}  {c['title']}", f"{clock(seconds(clip))} long"))
        parts.append('</div>\n')

    # The slides in the new style.
    count = sum(len(names) for _, names in SLIDES)
    parts.append('<h2 id="slides">Slides in the house style</h2>\n'
                 f'<p>{count} short animations in the soft and outlined look, made with the animation tool at 1920 by 1080 '
                 'and 60 frames a second. The still shown for each is its last frame.</p>\n')
    for group, names in SLIDES:
        parts.append(f'<h3>{escape(group)}</h3>\n<div class="frames">\n')
        for name in names:
            clip = CLIPS / "slides" / f"{name}.mp4"
            parts.append(figure(clip, clip.with_suffix(".png"), name.capitalize(), f"{seconds(clip):.0f} seconds. {NOTES[name]}"))
        parts.append('</div>\n')
    sequence = CLIPS / "sequence.mp4"
    parts.append('<h3>A longer sequence</h3>\n<div class="frames">\n'
                 + figure(sequence, sequence.with_suffix(".png"), "Sequence", f"{seconds(sequence):.0f} seconds. {NOTES['sequence']}")
                 + '</div>\n')
    parts.append((STUDIO / "gallery/assets/slide-conventions.html").read_text())

    # Proposed motifs: examples only, from the second pass of the style research. No film uses them yet.
    parts.append('<h2 id="motifs">Proposed motifs</h2>\n'
                 '<p>Examples only, for choosing: each takes a motif seen in recent Polylog and Morphocular videos and sets it in a '
                 'scene from our films, with the films\' own data. No film uses them yet. The note under each says where it would go.</p>\n'
                 '<div class="frames">\n')
    for name, (title, note) in MOTIFS.items():
        clip = CLIPS / "motifs" / f"{name}.mp4"
        parts.append(figure(clip, clip.with_suffix(".png"), title, f"{seconds(clip):.0f} seconds. {note}"))
    parts.append('</div>\n')

    fonts = link(STUDIO / "node_modules/@fontsource")
    page = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Every scene</title>
<style>
  @font-face {{ font-family: "STIX Two Text"; src: url("{fonts}/stix-two-text/files/stix-two-text-latin-400-normal.woff2"); }}
  @font-face {{ font-family: "STIX Two Text"; font-style: italic; src: url("{fonts}/stix-two-text/files/stix-two-text-latin-400-italic.woff2"); }}
  html {{ background: #D8ECF7; color: #2B2B48; font: 400 19px/1.55 "STIX Two Text", serif; scroll-behavior: smooth; }}
  body {{ margin: 0 auto; padding: 48px 24px 96px; max-width: 1560px; }}
  h1 {{ font-size: 40px; font-weight: 400; margin: 0 0 8px; }}
  h2 {{ font-size: 27px; font-weight: 400; margin: 72px 0 8px; }}
  h3 {{ font-size: 21px; font-weight: 400; font-style: italic; margin: 36px 0 0; }}
  p {{ max-width: 72ch; margin: 0 0 14px; }}
  nav {{ display: flex; flex-wrap: wrap; gap: 8px 28px; margin: 20px 0 0; font-size: 21px; }}
  video {{ display: block; width: 100%; height: auto; border: 4px solid #2B2B48; border-radius: 8px; box-sizing: border-box; cursor: pointer; background: #2B2B48; }}
  .frames {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 24px 16px; margin-top: 16px; }}
  figure {{ margin: 0; }}
  figcaption {{ margin-top: 8px; font-size: 16px; color: #55557A; }}
  figcaption b {{ font-weight: 400; font-size: 19px; display: block; color: #2B2B48; }}
  table {{ border-collapse: collapse; margin: 8px 0 0; }}
  th, td {{ text-align: left; vertical-align: top; padding: 6px 24px 6px 0; border-bottom: 2px solid #2B2B4833; }}
  th {{ font-weight: 400; font-style: italic; }}
  li {{ max-width: 72ch; }}
  a {{ color: inherit; }}
  a:focus-visible, video:focus-visible {{ outline: 4px solid #2B2B48; outline-offset: 4px; border-radius: 8px; }}
  @media (max-width: 1200px) {{ .frames {{ grid-template-columns: repeat(3, 1fr); }} }}
  @media (max-width: 800px) {{ .frames {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<h1>Every scene</h1>
<p>All the video made so far, on one page, in the house style. Point at a clip and press play; nothing loads until you do.</p>
<nav>{"".join(f'<a href="#{name}">{escape(title)}</a>' for name, title in rebuilt_films)}<a href="#slides">Slides</a><a href="#motifs">Proposed motifs</a></nav>
{"".join(parts)}<script>
  // Editor links are available when Bun serves this page from the studio.
  if (location.pathname === '/' && /^https?:$/.test(location.protocol)) {{
    const editorLink = (label, href) => {{
      const link = document.createElement('a');
      link.textContent = label;
      link.href = href;
      return link;
    }};
    document.querySelector('nav').prepend(editorLink('Open studio editor', '/editor'));
    for (const video of document.querySelectorAll('figure video')) {{
      const chapter = new URL(video.src).pathname.match(/\\/studio\\/([\\w-]+)\\/chapters\\/(\\d+)\\.mp4$/);
      if (chapter) {{
        const [, film, number] = chapter;
        video.closest('figure').querySelector('figcaption').append(' · ',
          editorLink('Edit chapter', '/src/films/' + film + '/' + film + '-' + number));
      }}
    }}
  }}
  // The stills are shown clean. The player's controls appear when a clip is
  // pointed at, focused or playing; a click or the space bar starts and stops it.
  for (const video of document.querySelectorAll('video')) {{
    const idle = () => {{ if (video.paused && !video.matches(':hover') && document.activeElement !== video) video.controls = false; }};
    const toggle = () => (video.paused ? video.play() : video.pause());
    video.addEventListener('pointerenter', () => {{ video.controls = true; }});
    video.addEventListener('pointerleave', idle);
    video.addEventListener('focus', () => {{ video.controls = true; }});
    video.addEventListener('blur', idle);
    video.addEventListener('pause', idle);
    video.addEventListener('click', event => {{ if (!video.controls) {{ event.preventDefault(); toggle(); }} }});
    video.addEventListener('keydown', event => {{ if (event.key === ' ' && !video.controls) {{ event.preventDefault(); toggle(); }} }});
  }}
</script>
</body>
</html>
'''
    (HERE / "gallery.html").write_text(page)
    print(HERE / "gallery.html", f"{len(rebuilt_films)} films, {count} slides")


if __name__ == "__main__":
    main()
