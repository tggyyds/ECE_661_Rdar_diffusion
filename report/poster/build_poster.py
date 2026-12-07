"""Build the ECE 661 poster from the official template (ECE661_Poster_Template.pptx).

One layout spec -> (a) ECE661_Poster.pptx written INTO the template (template slide, theme and Duke Pratt logo card
kept; the template's example shapes replaced), (b) ECE661_Poster.pdf drawn with matplotlib using Liberation Sans,
metric-compatible with the template's Arial, from the same coordinates (so line breaks match).
All numbers come from the report (report/main.tex, supplement); figures are report/figures/*.pdf rendered at 600 dpi.
Run: ~/miniforge3/envs/poster/bin/python build_poster.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

HERE = Path(__file__).resolve().parent
TPL = HERE / "ECE661_Poster_Template.pptx"
A = HERE / "assets"
SW, SH = 10.0, 5.625

# palette: template slate text + Duke navy (from the template's logo) as the single accent
BLACK, BODY, MUTED, NAVY, TINT, LINE = "000000", "344854", "677B8C", "001A57", "EDF1F7", "C9D2DE"
FONT = "Arial"
LS = 1.17  # exact line spacing factor (written to the pptx)
COLS = [0.30, 3.61, 6.97]
CW = 2.75
TOP, BOTTOM = 0.90, 5.47
SECTION_GAP = 0.12
BADGE = 0.15  # section number badge diameter (in)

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


def R(text, **st):
    return (text, st)


def wrap(runs, size, width):
    """greedy word wrap across styled runs -> lines of (text, style, x_offset_in)"""
    tokens = []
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


# ---------------- blocks ----------------
class Block:
    gap_after = 0.06


class Text(Block):
    def __init__(self, paras, size=6.0, color=BODY, bullets=False, align="l", space_after=1.5, gap_after=0.06,
                 bold=False, bg=None, pad=0.0):
        self.paras = [p if isinstance(p, list) else [R(p)] for p in paras]
        self.size, self.color, self.bullets, self.align = size, color, bullets, align
        self.space_after, self.gap_after, self.bold, self.bg, self.pad = space_after, gap_after, bold, bg, pad
        self.marL = 0.085 if bullets else 0.0

    def lines(self, w):
        return [wrap([(t, {"bold": self.bold, **s}) for t, s in p], self.size, w - self.marL) for p in self.paras]

    def text_height(self, w):
        tot = 0.0
        for lines in self.lines(w):
            for line in lines:
                tot += max(st.get("size", self.size) for _, st, _ in line) * LS / 72
        return tot + (len(self.paras) - 1) * self.space_after / 72

    def height(self, w):
        return self.text_height(w - 2 * self.pad) + 2 * self.pad


class Header(Block):
    """numbered section header: navy badge + bold navy title, optional muted italic descriptor"""
    gap_after = 0.05

    def __init__(self, num, text, desc=None):
        self.num, self.text, self.desc = num, text, desc
        self.title = Text([[R(text, size=9.0, color=NAVY, bold=True)]], size=9.0, space_after=0)
        self.descb = Text([[R(desc, size=5.2, color=MUTED, italic=True)]], size=5.2, space_after=0) if desc else None
        self.ind = BADGE + 0.06

    def height(self, w):
        h = self.title.height(w - self.ind)
        if self.descb:
            h += 0.01 + self.descb.height(w - self.ind)
        return h


class Img(Block):
    def __init__(self, path, caption=None, width_frac=1.0, gap_after=0.07):
        self.path, self.caption, self.wf, self.gap_after = path, caption, width_frac, gap_after
        im = Image.open(path)
        self.aspect = im.size[1] / im.size[0]
        self.cap = Text([caption], size=4.0, color=MUTED, align="c") if caption else None

    def height(self, w):
        h = w * self.wf * self.aspect
        if self.cap:
            h += 0.03 + self.cap.height(w)
        return h


class Table(Block):
    def __init__(self, header, rows, widths, highlight=None, gap_after=0.07, size=4.6, rh=0.083):
        self.header, self.rows, self.widths, self.hl = header, rows, widths, highlight
        self.gap_after, self.size, self.rh = gap_after, size, rh

    def height(self, w):
        return self.rh * (len(self.rows) + 1)


# ---------------- content ----------------
def content():
    c1 = [
        Header(1, "Introduction & motivation"),
        Text([[R("mmWave radar sees through smoke and darkness, but its point clouds are coarse and full of "),
               R("multipath ghosts, clutter and noise", bold=True),
               R("; LiDAR scans are clean. Strong diffusion models fine-tune "),
               R("near-billion-parameter networks", bold=True),
               R(", too heavy for a robot. "),
               R("Can a tiny latent diffusion model enhance radar nearly as well, and what does diffusion add over regression?",
                 italic=True, color=NAVY)]]),
        Img(A / "fig_overview.png", "Radar input, our enhanced point cloud (one step) and the clean LiDAR reference (validation)."),
        "gap",
        Header(2, "Contributions"),
        Text([[R("Multi-range encoding: ", bold=True, color=NAVY),
               R("preserve 16 range slices, then learn how to combine them into radar maps.")],
              [R("Lightweight: ", bold=True, color=NAVY),
               R("a 3.3 M one-step model meets a pre-registered margin of a 925 M model.")],
              [R("Diffusion vs regression: ", bold=True, color=NAVY),
               R("lower range error and useful uncertainty, no established Chamfer gain.")]], bullets=True, space_after=1.2),
        "gap",
        Header(3, "Enhancement results", "Top-down, validation; per-frame OR-Chamfer in each panel"),
        Img(A / "fig_qualitative.png", "Dark blue: LiDAR-observed (scored); orange: never observed (unverifiable).",
            width_frac=0.96),
    ]
    c2 = [
        Header(4, "Method", "Tiny-S: 3.3 M parameters, one DDIM step"),
        Img(A / "fig_pipeline2.png", None, gap_after=0.06),
        Text([[R("Multi-range radar map encoding: ", bold=True, color=NAVY),
               R("Conv3D preserves 16 range slices; learned collapse forms a 3-scale elevation–azimuth map.")],
              [R("Denoise once: ", bold=True, color=NAVY),
               R("tiny U-Net predicts the clean LiDAR-autoencoder latent; zero-init radar injection.")],
              [R("Uncertainty: ", bold=True, color=NAVY),
               R("spread over 8 noise draws. Regression-S: same network, no noise.")]],
             bullets=True, space_after=1.2, gap_after=0.05),
        Img(A / "fig_labels.png", "Only LiDAR-observed pixels are supervised and scored.", width_frac=0.78),
        "gap",
        Header(5, "Approaching the large model", "Pre-registered criterion A · test split, 7 368 frames, used once"),
        Img(A / "fig_pareto.png", "Test OR-Chamfer vs TPU latency and calculated GMAC; Tiny-L latency supplied separately.", width_frac=0.95,
            gap_after=0.05),
        Table(["Model", "Params", "OR-CD ↓", "OR-F ↑", "Latency"],
              [["Raw radar points (CFAR)", "–", "0.999", "0.206", "–"],
               ["Regression-S", "3.29 M", "0.297", "0.669", "14.1 ms"],
               ["Tiny-S, 1 step (ours)", "3.29 M", "0.299", "0.673", "14.9 ms"],
               ["Tiny-S, 5 steps", "3.29 M", "0.314", "0.651", "47.5 ms"],
               ["Tiny-L, 1 step", "27.0 M", "0.284", "0.692", "20.0 ms"],
               ["SD2-Radar-Large", "925.5 M", "0.289", "0.695", "58.6 ms"]],
              widths=[0.38, 0.15, 0.155, 0.155, 0.16], highlight=2, rh=0.074),
    ]
    c3 = [
        Header(6, "What does diffusion add?", "Test comparison: Tiny-S versus Regression-S"),
        Img(A / "fig_claimc.png", None, gap_after=0.04),
        Text([[R("Range error −0.060 m", bold=True, color=NAVY),
               R(" [−0.085, −0.034] at boundaries (equal gain image-wide); "
                 "no established Chamfer / HD95 difference.")],
              [R("Spread ranks errors: ", bold=True, color=NAVY),
               R("ρ = 0.425 [0.385, 0.457]; calibration not tested.")]],
             bullets=True, space_after=1.2),
        "gap",
        Header(7, "Ablations", "Change one input or sampling choice to see what matters"),
        Text([[R("Sampling: ", bold=True, color=NAVY), R("more DDIM steps and ε-prediction test how the denoising recipe affects quality; both fare worse here.")],
              [R("Temporal: ", bold=True, color=NAVY), R("adding two aligned past radar frames improves OR-CD by 0.013 m; host alignment adds 543 ms.")]],
             size=5.5, space_after=0.8, gap_after=0.03),
        Img(A / "supp_pt03_eps_lin.png", "Validation-only sampler ablation: more steps and ε-prediction do not improve the deployed x₀ model.", width_frac=0.63, gap_after=0.03),
        Img(A / "ddim1_vs_ddim5_strip.png", "Validation example: radar · LiDAR · DDIM-1 · DDIM-5. Five steps do not improve this reconstruction.", width_frac=0.90, gap_after=0.02),
        "gap",
        Header(8, "Conclusion"),
        Text([[R("A 3.3 M one-step model approaches a 925 M reference on observed geometry; ", bold=True, color=NAVY),
               R("diffusion adds range accuracy and uncertainty; no established Chamfer gain.")]], bg=TINT, pad=0.06, gap_after=0.0),
    ]
    refs = [R("References. ", color=BLACK, bold=True)]
    for i, (t, v) in enumerate(REFS):
        refs += [R(f"[{i + 1}] {t}", color=BLACK), R(v + "  ", color=MUTED)]
    c1.append("gap")
    c1.append(Text([refs], size=4.0, color=BLACK, space_after=0))
    return [c1, c2, c3]


REFS = [
    ("Rombach et al., Latent Diffusion Models. ", "CVPR 2022."),
    ("Song, Meng, Ermon, Denoising Diffusion Implicit Models. ", "ICLR 2021."),
    ("He et al., Lotus: diffusion-based dense prediction. ", "ICLR 2025."),
    ("Zhang, Rao, Agrawala, ControlNet. ", "ICCV 2023."),
    ("Kramer et al., ColoRadar dataset. ", "IJRR 2022."),
]


def layout():
    placed, bottoms = [], []
    for ci, col in enumerate(content()):
        x, y = COLS[ci], TOP
        for b in col:
            if b == "gap":
                y += SECTION_GAP - 0.06
                continue
            h = b.height(CW)
            placed.append((b, x, y, CW, h))
            y += h + b.gap_after
        bottoms.append(y)
    return placed, bottoms


TITLE = "Lightweight Radar-Conditioned Latent Diffusion for mmWave Radar Point Cloud Enhancement"
STATS = [("281×", "fewer parameters", "than the 925 M SD2 model"),
         ("3.9×", "lower TPU latency", "14.9 vs 58.6 ms, 1 step"),
         ("1.033", "Chamfer ratio vs SD2", "[0.992, 1.061] · pass ≤ 1.15")]
STAT_BOX = (5.62, 0.16, 2.78, 0.56)  # x, y, w, h of the three header cards


def header_blocks():
    t = Text([[R(TITLE, color=NAVY, bold=True)]], size=13.0, color=NAVY, space_after=0)
    th = t.height(5.1)
    a = Text([[R("Yiwei Tang", color=BLACK, bold=True), R("  (NetID: yt250)   ·   ECE 661 Final Project, Group 46   ·"
                                                            "   Duke University", color=MUTED)]],
             size=5.6, color=BLACK, space_after=0)
    repo_url = "https://github.com/tggyyds/ECE_661_Rdar_diffusion"
    link = Text([[R("Code and project files: github.com/tggyyds/ECE_661_Rdar_diffusion",
                    color=NAVY, url=repo_url)]], size=4.8, color=NAVY, space_after=0)
    ay = 0.14 + th + 0.06
    ly = ay + a.height(5.1) + 0.015
    return [(t, 0.29, 0.14, 5.1, th), (a, 0.30, ay, 5.1, a.height(5.1)),
            (link, 0.30, ly, 5.1, link.height(5.1))]


def stat_cards():
    x, y, w, h = STAT_BOX
    gw = 0.07
    bw = (w - 2 * gw) / 3
    return [(x + i * (bw + gw), y, bw, h, s) for i, s in enumerate(STATS)]


# ---------------- PDF renderer ----------------
def hexc(h):
    return "#" + h


def draw_text(ax, b, x, y, w):
    if getattr(b, "bg", None):
        ax.add_patch(FancyBboxPatch((x, y), w, b.height(w), boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=hexc(b.bg), ec="none", zorder=1))
        x, y, w = x + b.pad, y + b.pad, w - 2 * b.pad
    yy = y
    for lines in b.lines(w):
        for li, line in enumerate(lines):
            sz = max(st.get("size", b.size) for _, st, _ in line)
            lh = sz * LS / 72
            base = yy + 0.86 * sz / 72 + (lh - sz * 1.15 / 72) / 2
            lw = sum(tw(t.rstrip(" ") if i == len(line) - 1 else t, st.get("size", b.size), st.get("bold", False),
                        st.get("italic", False)) for i, (t, st, _) in enumerate(line))
            x0 = x + b.marL + ((w - b.marL - lw) / 2 if b.align == "c" else 0)
            if b.bullets and li == 0:
                ax.text(x, base, "•", fontsize=b.size, color=hexc(NAVY), family="Liberation Sans", va="baseline",
                        zorder=3)
            for t, st, off in line:
                ax.text(x0 + off, base, t, fontsize=st.get("size", b.size), color=hexc(st.get("color", b.color)),
                        family="Liberation Sans", weight="bold" if st.get("bold") else "normal",
                        style="italic" if st.get("italic") else "normal", va="baseline", zorder=3,
                        url=st.get("url"))
            yy += lh
        yy += b.space_after / 72


def draw_header(ax, b, x, y, w):
    cy = y + 9.0 * LS / 72 / 2
    ax.add_patch(Circle((x + BADGE / 2, cy), BADGE / 2, fc=hexc(NAVY), ec="none", zorder=2))
    ax.text(x + BADGE / 2, cy + 0.003, str(b.num), fontsize=6.2, weight="bold", color="white", ha="center",
            va="center", family="Liberation Sans", zorder=3)
    draw_text(ax, b.title, x + b.ind, y, w - b.ind)
    if b.descb:
        draw_text(ax, b.descb, x + b.ind, y + b.title.height(w - b.ind) + 0.01, w - b.ind)


def draw_table(ax, b, x, y, w):
    xs = [x]
    for f in b.widths:
        xs.append(xs[-1] + f * w)
    for r, row in enumerate([b.header] + b.rows):
        ry = y + r * b.rh
        if r == 0:
            ax.add_patch(Rectangle((x, ry), w, b.rh, fc=hexc(NAVY), ec="none", zorder=1))
        elif r - 1 == b.hl:
            ax.add_patch(Rectangle((x, ry), w, b.rh, fc=hexc(TINT), ec="none", zorder=1))
        for c, cell in enumerate(row):
            bold = r == 0 or r - 1 == b.hl
            col = "white" if r == 0 else (NAVY if r - 1 == b.hl else BODY)
            if c == 0:
                ax.text(xs[c] + 0.04, ry + b.rh * 0.68, cell, fontsize=b.size, color=hexc(col) if col != "white"
                        else "white", weight="bold" if bold else "normal", family="Liberation Sans", zorder=3)
            else:
                ax.text((xs[c] + xs[c + 1]) / 2, ry + b.rh * 0.68, cell, fontsize=b.size, ha="center",
                        color=hexc(col) if col != "white" else "white", weight="bold" if bold else "normal",
                        family="Liberation Sans", zorder=3)
    ax.plot([x, x + w], [y + b.rh * (len(b.rows) + 1)] * 2, color=hexc(LINE), lw=0.5, zorder=2)


def render_pdf(hdr, placed, out):
    fig = plt.figure(figsize=(SW, SH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, SW), ax.set_ylim(SH, 0), ax.axis("off")
    # template logo card (white rounded card, soft shadow, Duke Pratt logo) at the template's position
    lx, ly, lw, lh = 8.58, 0.12, 1.06, 0.64
    ax.add_patch(FancyBboxPatch((lx + 0.012, ly + 0.018), lw, lh, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#00000022", ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((lx, ly), lw, lh, boxstyle="round,pad=0,rounding_size=0.08", fc="white",
                                ec="none", zorder=1))
    logo = Image.open(A / "duke_logo.png")
    lr = logo.size[1] / logo.size[0]
    ih = lh * 0.80
    iw = ih / lr
    ax.imshow(logo, extent=(lx + (lw - iw) / 2, lx + (lw + iw) / 2, ly + (lh + ih) / 2, ly + (lh - ih) / 2), zorder=2)
    for b, x, y, w, h in hdr:
        draw_text(ax, b, x, y, w)
    for bx, by, bw, bh, (big, l1, l2) in stat_cards():
        ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.05", fc=hexc(TINT),
                                    ec="none", zorder=1))
        ax.text(bx + bw / 2, by + 0.25, big, fontsize=14, weight="bold", color=hexc(NAVY), ha="center",
                va="baseline", family="Liberation Sans", zorder=3)
        ax.text(bx + bw / 2, by + 0.37, l1, fontsize=5.2, weight="bold", color=hexc(BODY), ha="center",
                va="baseline", family="Liberation Sans", zorder=3)
        ax.text(bx + bw / 2, by + 0.46, l2, fontsize=4.2, color=hexc(MUTED), ha="center", va="baseline",
                family="Liberation Sans", zorder=3)
    for b, x, y, w, h in placed:
        if isinstance(b, Img):
            iw = w * b.wf
            ih = iw * b.aspect
            ax.imshow(Image.open(b.path), extent=(x + (w - iw) / 2, x + (w + iw) / 2, y + ih, y), zorder=2,
                      interpolation="lanczos")
            if b.cap:
                draw_text(ax, b.cap, x, y + ih + 0.03, w)
        elif isinstance(b, Header):
            draw_header(ax, b, x, y, w)
        elif isinstance(b, Table):
            draw_table(ax, b, x, y, w)
        else:
            draw_text(ax, b, x, y, w)
    fig.savefig(out, dpi=300)
    fig.savefig(str(out).replace(".pdf", ".png"), dpi=300)
    plt.close(fig)


# ---------------- PPTX writer ----------------
def _insets(tf, v=0.0):
    bp = tf._txBody.find(qn("a:bodyPr"))
    for k in ("lIns", "tIns", "rIns", "bIns"):
        bp.set(k, str(int(Inches(v))))


def _para_fmt(p, b, size):
    p.line_spacing = Pt(size * LS)
    p.space_after = Pt(b.space_after)
    p.space_before = Pt(0)
    p.alignment = PP_ALIGN.CENTER if b.align == "c" else PP_ALIGN.LEFT
    pPr = p._p.get_or_add_pPr()
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont", "a:buClr"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    if b.bullets:
        pPr.set("marL", str(int(Inches(b.marL))))
        pPr.set("indent", str(-int(Inches(b.marL))))
        clr = pPr.makeelement(qn("a:buClr"), {})
        clr.append(clr.makeelement(qn("a:srgbClr"), {"val": NAVY}))
        pPr.append(clr)
        pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": FONT}))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
    else:
        pPr.set("marL", "0"), pPr.set("indent", "0")
        pPr.append(pPr.makeelement(qn("a:buNone"), {}))


def _run(p, text, size, color, bold=False, italic=False, url=None):
    r = p.add_run()
    r.text = text
    f = r.font
    f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold, italic
    f.color.rgb = RGBColor.from_string(color)
    if url:
        r.hyperlink.address = url
    return r


def add_text(slide, b, x, y, w, h, name):
    if getattr(b, "bg", None):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        card.name = name + " box"
        card.adjustments[0] = 0.05 / min(w, h)
        card.fill.solid()
        card.fill.fore_color.rgb = RGBColor.from_string(b.bg)
        card.line.fill.background()
        card.shadow.inherit = False
        x, y, w, h = x + b.pad, y + b.pad, w - 2 * b.pad, h - 2 * b.pad
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h + 0.02))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.TOP
    _insets(tf)
    for pi, runs in enumerate(b.paras):
        p = tf.paragraphs[0] if pi == 0 else tf.add_paragraph()
        _para_fmt(p, b, max(st.get("size", b.size) for _, st in runs))
        for text, st in runs:
            _run(p, text, st.get("size", b.size), st.get("color", b.color), bool(st.get("bold", b.bold)),
                 bool(st.get("italic", False)), st.get("url"))
    return tb


def add_header(slide, b, x, y, w, name):
    cy = y + 9.0 * LS / 72 / 2
    dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(cy - BADGE / 2), Inches(BADGE), Inches(BADGE))
    dot.name = name + " badge"
    dot.fill.solid()
    dot.fill.fore_color.rgb = RGBColor.from_string(NAVY)
    dot.line.fill.background()
    dot.shadow.inherit = False
    tf = dot.text_frame
    _insets(tf)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _run(p, str(b.num), 6.2, "FFFFFF", bold=True)
    add_text(slide, b.title, x + b.ind, y, w - b.ind, b.title.height(w - b.ind), name)
    if b.descb:
        add_text(slide, b.descb, x + b.ind, y + b.title.height(w - b.ind) + 0.01, w - b.ind,
                 b.descb.height(w - b.ind), name + " descriptor")


def add_table(slide, b, x, y, w, name):
    shp = slide.shapes.add_table(len(b.rows) + 1, len(b.header), Inches(x), Inches(y), Inches(w),
                                 Inches(b.rh * (len(b.rows) + 1)))
    shp.name = name
    tbl = shp.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "0"), tblPr.set("bandRow", "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = tblPr.makeelement(qn("a:tableStyleId"), {})
        tblPr.append(sid)
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # "No Style, No Grid"
    for c, f in enumerate(b.widths):
        tbl.columns[c].width = Inches(f * w)
    for r, row in enumerate([b.header] + b.rows):
        tbl.rows[r].height = Inches(b.rh)
        for c, cell_text in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.04 if c == 0 else 0.01)
            cell.margin_top = cell.margin_bottom = Inches(0)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if r == 0:
                cell.fill.solid(), setattr(cell.fill.fore_color, "rgb", RGBColor.from_string(NAVY))
            elif r - 1 == b.hl:
                cell.fill.solid(), setattr(cell.fill.fore_color, "rgb", RGBColor.from_string(TINT))
            else:
                cell.fill.background()
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            bold = r == 0 or r - 1 == b.hl
            col = "FFFFFF" if r == 0 else (NAVY if r - 1 == b.hl else BODY)
            _run(p, cell_text, b.size, col, bold=bold)


def build_pptx(hdr, placed, out):
    prs = Presentation(TPL)
    s = prs.slides[0]
    for sh in list(s.shapes):
        if sh.name != "Google Shape;88;p16":  # keep only the template's Duke Pratt logo card
            sh._element.getparent().remove(sh._element)
    used = {v for el in s._element.iter() for k, v in el.attrib.items() if k.endswith("}embed") or k.endswith("}link")}
    for rId, rel in list(s.part.rels.items()):
        if rel.reltype.endswith("/image") and rId not in used:
            s.part.drop_rel(rId)
    for i, (b, x, y, w, h) in enumerate(hdr):
        add_text(s, b, x, y, w, h, f"Title block {i}")
    for i, (bx, by, bw, bh, (big, l1, l2)) in enumerate(stat_cards()):
        card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(by), Inches(bw), Inches(bh))
        card.name = f"Key number {i + 1}"
        card.adjustments[0] = 0.05 / min(bw, bh)
        card.fill.solid()
        card.fill.fore_color.rgb = RGBColor.from_string(TINT)
        card.line.fill.background()
        card.shadow.inherit = False
        tf = card.text_frame
        tf.word_wrap = True
        _insets(tf)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for j, (t, sz, col, bold) in enumerate(((big, 14, NAVY, True), (l1, 5.2, BODY, True), (l2, 4.2, MUTED, False))):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            p.line_spacing = Pt(sz * 1.12)
            _run(p, t, sz, col, bold=bold)
    for i, (b, x, y, w, h) in enumerate(placed):
        if isinstance(b, Img):
            iw = w * b.wf
            ih = iw * b.aspect
            pic = s.shapes.add_picture(str(b.path), Inches(x + (w - iw) / 2), Inches(y), Inches(iw), Inches(ih))
            pic.name = f"Figure {b.path.stem}"
            pic._element.nvPicPr.cNvPr.set("descr", b.caption or b.path.stem.replace("_", " "))
            if b.cap:
                add_text(s, b.cap, x, y + ih + 0.03, w, b.cap.height(w), f"Caption {b.path.stem}")
        elif isinstance(b, Header):
            add_header(s, b, x, y, w, f"Section {b.num}")
        elif isinstance(b, Table):
            add_table(s, b, x, y, w, "Main results table")
        else:
            add_text(s, b, x, y, w, h, f"Text {i}")
    prs.save(out)


def main():
    placed, bottoms = layout()
    hdr = header_blocks()
    print("column bottoms (in):", [round(v, 3) for v in bottoms], "limit", BOTTOM, "| title block ends",
          round(hdr[-1][2] + hdr[-1][4], 3))
    render_pdf(hdr, placed, HERE / "ECE661_Poster.pdf")
    build_pptx(hdr, placed, HERE / "ECE661_Poster.pptx")


if __name__ == "__main__":
    main()
