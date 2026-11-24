"""Build the ECE 661 poster from the official template (ECE661_Poster_Template.pptx).

One layout spec -> (a) poster.pptx written INTO the template (template slide, theme and Duke Pratt logo card kept;
the template's example shapes replaced), (b) poster.pdf drawn with matplotlib using Liberation Sans, which is
metric-compatible with the template's Arial, from the same coordinates (so line breaks match).
All numbers come from the report (report/main.tex, supplement); figures are report/figures/*.pdf rendered at 600 dpi.
Run: ~/miniforge3/envs/poster/bin/python build_poster.py
"""
import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

HERE = Path(__file__).resolve().parent
TPL = HERE / "ECE661_Poster_Template.pptx"
A = HERE / "assets"
SW, SH = 10.0, 5.625

# template palette and type scale (template: title 14 pt, headers 9 pt, body 6 pt, captions 3 pt, refs 4 pt, Arial)
BLACK, BODY, MUTED, NAVY, TINT = "000000", "344854", "677B8C", "001A57", "EEF1F5"
FONT = "Arial"
LS = 1.17          # line spacing factor (exact, written to the pptx)
COLS = [0.30, 3.61, 6.97]
CW = 2.75
TOP, BOTTOM = 0.86, 5.47

_t2p = TextToPath()
_props = {}


def prop(size, bold=False, italic=False):
    k = (size, bold, italic)
    if k not in _props:
        _props[k] = FontProperties(family="Liberation Sans", size=size, weight="bold" if bold else "normal",
                                   style="italic" if italic else "normal")
    return _props[k]


def tw(s, size, bold=False, italic=False):
    """text width in inches (Liberation Sans == Arial metrics)"""
    if not s:
        return 0.0
    w, _, _ = _t2p.get_text_width_height_descent(s.replace(" ", " "), prop(size, bold, italic), ismath=False)
    return w / 72.0


# ---------------- text model: paragraph = list of runs (text, style) ----------------
def R(text, **st):
    return (text, st)


def wrap(runs, size, width):
    """greedy word wrap across styled runs -> list of lines, each a list of (text, style, x_offset_in)."""
    tokens = []  # (word_with_trailing_space, style)
    for text, st in runs:
        parts = text.split(" ")
        for i, p in enumerate(parts):
            tokens.append((p + (" " if i < len(parts) - 1 else ""), st))
    lines, cur, x = [], [], 0.0
    for word, st in tokens:
        if word == "":
            continue
        sz = st.get("size", size)
        wfull = tw(word, sz, st.get("bold", False), st.get("italic", False))
        wtrim = tw(word.rstrip(" "), sz, st.get("bold", False), st.get("italic", False))
        if cur and x + wtrim > width + 1e-6:
            lines.append(cur)
            cur, x = [], 0.0
        cur.append((word, st, x))
        x += wfull
    if cur:
        lines.append(cur)
    return lines


# ---------------- layout blocks ----------------
class Block:
    gap_after = 0.06


class Text(Block):
    def __init__(self, paras, size=6.0, color=BODY, bullets=False, align="l", space_after=1.5, gap_after=0.06,
                 bold=False):
        self.paras = [p if isinstance(p, list) else [R(p)] for p in paras]
        self.size, self.color, self.bullets, self.align = size, color, bullets, align
        self.space_after, self.gap_after, self.bold = space_after, gap_after, bold
        self.marL = 0.085 if bullets else 0.0

    def lines(self, w):
        out = []
        for p in self.paras:
            out.append(wrap([(t, {"bold": self.bold, **s}) for t, s in p], self.size, w - self.marL))
        return out

    def height(self, w):
        lh = self.size * LS / 72
        n = sum(len(l) for l in self.lines(w))
        return n * lh + (len(self.paras) - 1) * self.space_after / 72


class Header(Text):
    def __init__(self, text, desc=None):
        paras = [[R(text, size=9.0, color=BLACK, bold=True)]]
        if desc:
            paras.append([R(desc, size=5.2, color=MUTED, italic=True)])
        super().__init__(paras, size=9.0, color=BLACK, space_after=0.5, gap_after=0.05)

    def height(self, w):
        h = 9.0 * LS / 72
        if len(self.paras) > 1:
            h += 0.5 / 72 + len(wrap(self.paras[1], 5.2, w)) * 5.2 * LS / 72
        return h


class Img(Block):
    def __init__(self, path, caption=None, width_frac=1.0, gap_after=0.07):
        self.path, self.caption, self.wf, self.gap_after = path, caption, width_frac, gap_after
        im = Image.open(path)
        self.aspect = im.size[1] / im.size[0]
        self.cap = Text([self.caption], size=4.0, color=BODY, align="c") if caption else None

    def height(self, w):
        h = w * self.wf * self.aspect
        if self.cap:
            h += 0.03 + self.cap.height(w)
        return h


class Stats(Block):
    def __init__(self, items, gap_after=0.07):
        self.items, self.gap_after = items, gap_after
        self.h = 0.40

    def height(self, w):
        return self.h


SECTION_GAP = 0.11


# ---------------- poster content ----------------
def content():
    c1 = [
        Header("Introduction & motivation"),
        Text([[R("mmWave radar works in smoke and darkness but is coarse and cluttered. Strong radar-to-LiDAR "
                 "methods fine-tune "),
               R("near-billion-parameter diffusion models", bold=True),
               R(", too heavy for on-board use. "),
               R("Can a lightweight radar-conditioned latent diffusion model approach them at a fraction of the cost, "
                 "and what does diffusion add over a matched regressor?", italic=True)]]),
        Img(A / "fig_overview.png", "Radar input, our one-step 3-D points and the LiDAR reference (validation)."),
        "gap",
        Header("Contributions"),
        Text([[R("Lightweight reconstruction. ", bold=True),
               R("3.3 M parameters, one DDIM step; meets a pre-registered margin of a 925 M SD2-initialised model "
                 "with 281× fewer parameters and 3.9× lower latency.")],
              [R("Controlled comparison. ", bold=True),
               R("Five models under one protocol: observed-region metrics, measured TPU latency, "
                 "sequence-cluster CIs, test split used once.")],
              [R("What diffusion adds. ", bold=True),
               R("No established Chamfer gain over regression, but lower range error and an error-ranking "
                 "sample spread (3 seeds each).")]], bullets=True, space_after=1.5),
        "gap",
        Header("Supervise only what the LiDAR saw"),
        Img(A / "fig_labels.png", None, width_frac=1.0, gap_after=0.04),
        Text([[R("65 % of the target is never observable. We train and score only observed pixels and also report "
                 "the unverifiable prediction fraction and unmasked metrics.")]]),
    ]
    c2 = [
        Header("Method", "Tiny-S: 3.3 M parameters, one DDIM step"),
        Img(A / "fig_pipeline2.png", None, width_frac=0.96, gap_after=0.05),
        Text([[R("Radar encoder (0.50 M): ", bold=True),
               R("Conv3D over the full power/Doppler cube and a learned range collapse give a 2-D feature "
                 "pyramid, once per frame.")],
              [R("Latent space: ", bold=True),
               R("a frozen LiDAR autoencoder (2.36 M) maps the 128×512 range image to a 4×16×64 latent.")],
              [R("Tiny U-Net (1.61 M): ", bold=True),
               R("predicts the clean latent x0 (cosine schedule, FiLM time embedding); radar features enter through "
                 "zero-initialised 1×1 convolutions; trailing-timestep DDIM with one step.")],
              [R("Losses on observed pixels: ", bold=True),
               R("latent MSE + BCE + Tversky + range Huber + surface normal + truncated Chamfer; EMA weights.")],
              [R("Uncertainty: ", bold=True),
               R("per-pixel spread over K = 8 noise draws. Regression-S is the same network with z ≡ 0 and fixed t.")]],
             bullets=True, space_after=1.8),
        "gap",
        Header("Approaching the large model", "Pre-registered criterion A, test split (7 368 frames, used once)"),
        Stats([("1.033", "OR-Chamfer ratio vs SD2\n[0.992, 1.061], pass ≤ 1.15"),
               ("281×", "fewer parameters\n3.3 M vs 925 M"),
               ("3.9×", "lower TPU latency\n14.9 vs 58.6 ms")]),
        Img(A / "fig_pareto.png", "Test OR-Chamfer (Tiny-S 0.299 m vs SD2 0.289 m: close to, not better than) vs "
                                  "measured TPU latency and calculated GMAC; bars span three seeds."),
    ]
    c3 = [
        Header("What does diffusion add?", "Claim C: Tiny-S − Regression-S, 3 + 3 seeds, test"),
        Img(A / "fig_claimc.png", None, gap_after=0.04),
        Text([[R("Boundary range MAE −0.060 m [−0.085, −0.034]", bold=True),
               R(", lower in all 24 sequence × seed pairs (not boundary-specific).")],
              [R("Chamfer / HD95: no established difference", bold=True), R(" (p = 0.83, 0.87).")],
              [R("Sample spread ranks errors", bold=True),
               R(": ρ = 0.425 [0.385, 0.457], AUSE ratio 0.489 (calibration not tested).")]],
             bullets=True, space_after=1.5),
        Img(A / "fig_qualitative.png", "Validation frames, top-down. Dark blue: observed region; orange: never "
                                       "observed (unverifiable).", width_frac=0.8),
        "gap",
        Header("Ablations & discussion", "Post-test runs: validation only, not pre-registered"),
        Text([[R("More steps hurt: ", bold=True),
               R("OR-CD +0.016 m with 5 steps (test), +0.021 / +0.043 m with DDIM-50 / DDPM-1000.")],
              [R("Parameterisation, schedule: ", bold=True),
               R("ε-prediction is worse than x0 at one step (+0.043 m); linear schedule: no resolved "
                 "difference at one step, less degradation with more steps.")],
              [R("Radar is used: ", bold=True),
               R("zero / shuffled radar raises OR-CD from 0.28–0.30 m to 1.02–4.15 / 1.32–1.38 m.")],
              [R("Temporal (optional requirement): ", bold=True),
               R("3 pose-aligned frames: OR-CD −0.013 [−0.017, −0.010] m vs one frame.")]],
             bullets=True, space_after=1.5),
        "gap",
        Header("Conclusion"),
        Text([[R("A 3.3 M-parameter one-step model approaches a 925 M reference on LiDAR-observed geometry; "
                 "diffusion adds lower range error and usable uncertainty, not Chamfer. Unmasked, SD2 is still far "
                 "better: penalising unverified surfaces is next.")]]),
    ]
    return [c1, c2, c3]


REFS = [
    ("Rombach et al., Latent Diffusion Models. ", "CVPR 2022."),
    ("Song, Meng, Ermon, Denoising Diffusion Implicit Models. ", "ICLR 2021."),
    ("He et al., Lotus: diffusion-based dense prediction. ", "ICLR 2025."),
    ("Zhang, Rao, Agrawala, ControlNet. ", "ICCV 2023."),
    ("Kramer et al., ColoRadar dataset. ", "IJRR 2022."),
]


def references_block():
    runs = [R("References. ", color=BLACK, bold=True)]
    for i, (t, v) in enumerate(REFS):
        runs += [R(f"[{i + 1}] {t}", color=BLACK), R(v + "  ", color=MUTED)]
    return [Text([runs], size=4.0, color=BLACK, space_after=0)]


# ---------------- layout ----------------
def layout():
    cols = content()
    cols[1] += references_block()
    placed = []  # (block, x, y, w, h)
    heights = []
    for ci, col in enumerate(cols):
        x, y = COLS[ci], TOP
        for b in col:
            if b == "gap":
                y += SECTION_GAP - 0.06
                continue
            h = b.height(CW)
            placed.append((b, x, y, CW, h))
            y += h + b.gap_after
        heights.append(y)
    return placed, heights


TITLE = "Lightweight Radar-Conditioned Latent Diffusion for LiDAR-like Reconstruction from Cascaded mmWave Radar"
AUTHORS = [[R("Yiwei Tang", color=BLACK, bold=True), R("  (NetID: yt250)", color=BLACK)],
           [R("ECE 661 Final Project · Project 7", color=MUTED)]]


def header_blocks():
    t = Text([[R(TITLE, color=BLACK, bold=True)]], size=13.0, color=BLACK, space_after=0)
    a = Text(AUTHORS, size=5.0, color=BLACK, space_after=1.0)
    return [(t, 0.29, 0.17, 5.05, t.height(5.05)), (a, 5.55, 0.20, 2.85, a.height(2.85))]


# ---------------- PDF renderer ----------------
def hexc(h):
    return "#" + h


def draw_text(ax, b, x, y, w):
    lh = b.size * LS / 72
    yy = y
    for pi, lines in enumerate(b.lines(w)):
        for li, line in enumerate(lines):
            sz_line = max(st.get("size", b.size) for _, st, _ in line)
            lhl = sz_line * LS / 72
            base = yy + 0.86 * sz_line / 72 + (lhl - sz_line * 1.15 / 72) / 2
            lw = sum(tw(t.rstrip(" ") if i == len(line) - 1 else t, st.get("size", b.size), st.get("bold", False),
                        st.get("italic", False)) for i, (t, st, _) in enumerate(line))
            x0 = x + b.marL + ((w - b.marL - lw) / 2 if b.align == "c" else 0)
            if b.bullets and li == 0:
                ax.text(x, base, "•", fontsize=b.size, color=hexc(b.color), family="Liberation Sans", va="baseline")
            for t, st, off in line:
                ax.text(x0 + off, base, t, fontsize=st.get("size", b.size), color=hexc(st.get("color", b.color)),
                        family="Liberation Sans", weight="bold" if st.get("bold") else "normal",
                        style="italic" if st.get("italic") else "normal", va="baseline")
            yy += lhl
        yy += b.space_after / 72


def render_pdf(placed, out):
    fig = plt.figure(figsize=(SW, SH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, SW), ax.set_ylim(SH, 0), ax.axis("off")
    # logo card (as in the template group: white rounded card + Duke Pratt logo)
    lx, ly, lw, lh = 8.58, 0.12, 1.06, 0.64
    ax.add_patch(FancyBboxPatch((lx, ly), lw, lh, boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec="#DDDDDD",
                                lw=0.3, zorder=1))
    logo = Image.open(A / "duke_logo.png")
    lr = logo.size[1] / logo.size[0]
    iw = lw * 0.80
    ih = iw * lr
    if ih > lh * 0.82:
        ih = lh * 0.82
        iw = ih / lr
    ax.imshow(logo, extent=(lx + (lw - iw) / 2, lx + (lw + iw) / 2, ly + (lh + ih) / 2, ly + (lh - ih) / 2), zorder=2)
    for b, x, y, w, h in placed:
        if isinstance(b, Img):
            iw = w * b.wf
            ih = iw * b.aspect
            ax.imshow(Image.open(b.path), extent=(x + (w - iw) / 2, x + (w + iw) / 2, y + ih, y), zorder=2,
                      interpolation="lanczos")
            if b.cap:
                draw_text(ax, b.cap, x, y + ih + 0.03, w)
        elif isinstance(b, Stats):
            n = len(b.items)
            gw = 0.06
            bw = (w - gw * (n - 1)) / n
            for i, (big, small) in enumerate(b.items):
                bx = x + i * (bw + gw)
                ax.add_patch(FancyBboxPatch((bx, y), bw, b.h, boxstyle="round,pad=0,rounding_size=0.04",
                                            fc=hexc(TINT), ec="none", zorder=1))
                ax.text(bx + bw / 2, y + 0.165, big, fontsize=12, weight="bold", color=hexc(NAVY), ha="center",
                        va="baseline", family="Liberation Sans")
                for k, s in enumerate(small.split("\n")):
                    ax.text(bx + bw / 2, y + 0.245 + k * 0.068, s, fontsize=4.2, color=hexc(BODY), ha="center",
                            va="baseline", family="Liberation Sans")
        else:
            draw_text(ax, b, x, y, w)
    fig.savefig(out, dpi=300)
    fig.savefig(str(out).replace(".pdf", ".png"), dpi=220)
    plt.close(fig)


# ---------------- PPTX writer ----------------
def _set_insets_zero(tf):
    bp = tf._txBody.find(qn("a:bodyPr"))
    for k in ("lIns", "tIns", "rIns", "bIns"):
        bp.set(k, "0")


def _para_fmt(p, b, size):
    p.line_spacing = Pt(size * LS)
    p.space_after = Pt(b.space_after)
    p.space_before = Pt(0)
    p.alignment = PP_ALIGN.CENTER if b.align == "c" else PP_ALIGN.LEFT
    pPr = p._p.get_or_add_pPr()
    if b.bullets:
        pPr.set("marL", str(int(Inches(b.marL))))
        pPr.set("indent", str(-int(Inches(b.marL))))
        for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont"):
            for e in pPr.findall(qn(tag)):
                pPr.remove(e)
        buFont = pPr.makeelement(qn("a:buFont"), {"typeface": FONT})
        buChar = pPr.makeelement(qn("a:buChar"), {"char": "•"})
        pPr.append(buFont), pPr.append(buChar)
    else:
        pPr.set("marL", "0"), pPr.set("indent", "0")
        if pPr.find(qn("a:buNone")) is None:
            pPr.append(pPr.makeelement(qn("a:buNone"), {}))


def add_text(slide, b, x, y, w, h, name):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h + 0.02))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.TOP
    _set_insets_zero(tf)
    for pi, runs in enumerate(b.paras):
        p = tf.paragraphs[0] if pi == 0 else tf.add_paragraph()
        size = max(st.get("size", b.size) for _, st in runs)
        _para_fmt(p, b, size)
        for text, st in runs:
            r = p.add_run()
            r.text = text
            f = r.font
            f.name = FONT
            f.size = Pt(st.get("size", b.size))
            f.bold = bool(st.get("bold", b.bold))
            f.italic = bool(st.get("italic", False))
            f.color.rgb = RGBColor.from_string(st.get("color", b.color))
    return tb


def build_pptx(placed, hdr, out):
    prs = Presentation(TPL)
    s = prs.slides[0]
    keep = {"Google Shape;88;p16"}  # Duke Pratt logo card
    for sh in list(s.shapes):
        if sh.name not in keep:
            sh._element.getparent().remove(sh._element)
    # drop template example pictures' relationships are left to PowerPoint's cleanup? -> remove orphan rels now
    used = set()
    for el in s._element.iter():
        for k, v in el.attrib.items():
            if k.endswith("}embed") or k.endswith("}link"):
                used.add(v)
    for rId, rel in list(s.part.rels.items()):
        if rel.reltype.endswith("/image") and rId not in used:
            s.part.drop_rel(rId)
    k = 0
    for b, x, y, w, h in hdr:
        add_text(s, b, x, y, w, h, f"Header {k}")
        k += 1
    for i, (b, x, y, w, h) in enumerate(placed):
        if isinstance(b, Img):
            iw = w * b.wf
            ih = iw * b.aspect
            pic = s.shapes.add_picture(str(b.path), Inches(x + (w - iw) / 2), Inches(y), Inches(iw), Inches(ih))
            pic.name = f"Figure {b.path.stem}"
            pic._element.nvPicPr.cNvPr.set("descr", b.caption or b.path.stem)
            if b.cap:
                add_text(s, b.cap, x, y + ih + 0.03, w, b.cap.height(w), f"Caption {b.path.stem}")
        elif isinstance(b, Stats):
            n = len(b.items)
            gw = 0.06
            bw = (w - gw * (n - 1)) / n
            for j, (big, small) in enumerate(b.items):
                bx = x + j * (bw + gw)
                card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(y), Inches(bw), Inches(b.h))
                card.name = f"Stat card {j}"
                card.adjustments[0] = 0.10
                card.fill.solid(), setattr(card.fill.fore_color, "rgb", RGBColor.from_string(TINT))
                card.line.fill.background()
                card.shadow.inherit = False
                tf = card.text_frame
                tf.word_wrap = True
                _set_insets_zero(tf)
                tf.vertical_anchor = MSO_ANCHOR.MIDDLE
                p = tf.paragraphs[0]
                p.alignment = PP_ALIGN.CENTER
                r = p.add_run()
                r.text = big
                r.font.name, r.font.size, r.font.bold = FONT, Pt(12), True
                r.font.color.rgb = RGBColor.from_string(NAVY)
                for line in small.split("\n"):
                    q = tf.add_paragraph()
                    q.alignment = PP_ALIGN.CENTER
                    q.line_spacing = Pt(4.2 * 1.15)
                    rr = q.add_run()
                    rr.text = line
                    rr.font.name, rr.font.size = FONT, Pt(4.2)
                    rr.font.color.rgb = RGBColor.from_string(BODY)
        else:
            add_text(s, b, x, y, w, h, f"Text {i}")
    # notes: blank the template's notes text
    prs.save(out)


def main():
    placed, heights = layout()
    hdr = header_blocks()
    print("column bottoms (in):", [round(v, 3) for v in heights], "limit", BOTTOM)
    render_pdf(hdr + placed, HERE / "ECE661_Poster.pdf")
    build_pptx(placed, hdr, HERE / "ECE661_Poster.pptx")


if __name__ == "__main__":
    main()
