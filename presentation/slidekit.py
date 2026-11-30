"""Tiny helper to draw Beamer-Madrid-style slides with PyMuPDF, matching rl_project_presentation.pdf
(page 362.83 x 272.13 pt, title bar, three-part footer, blue blocks, red alert blocks).
Used to add the QASPER experiment slides to the existing (compiled) presentation without its LaTeX source."""
import os
import pymupdf

W, H = 362.83, 272.13
BAR = (0.2, 0.2, 0.7)
FOOT = [((0.1, 0.1, 0.35), 0.0, 120.94), ((0.15, 0.15, 0.525), 120.94, 241.89), ((0.2, 0.2, 0.7), 241.89, W)]
BLOCK_HEAD, BLOCK_BODY = (0.15, 0.15, 0.525), (0.915, 0.915, 0.9525)
ALERT_HEAD, ALERT_BODY = (0.75, 0.0, 0.0), (0.975, 0.9, 0.9)
MPL_TTF = "/nfs_home/users/goel/.conda/envs/infalign-vllm/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf"
FONT = os.path.join(MPL_TTF, "DejaVuSans.ttf")
FONT_B = os.path.join(MPL_TTF, "DejaVuSans-Bold.ttf")
ARCH = pymupdf.Archive(MPL_TTF)
CSS = """
@font-face {font-family: dv; src: url(DejaVuSans.ttf);}
@font-face {font-family: dv; src: url(DejaVuSans-Bold.ttf); font-weight: bold;}
@font-face {font-family: dv; src: url(DejaVuSans-Oblique.ttf); font-style: italic;}
* {font-family: dv; }
body {font-size: 9.2pt; color: #000; line-height: 1.25;}
p {margin: 0 0 3pt 0;}
ul {margin: 0 0 0 0; padding-left: 11pt;}
li {margin: 0 0 3.2pt 0;}
table {border-collapse: collapse;}
th {font-weight: normal; white-space: nowrap; border-top: 0.8pt solid #000; border-bottom: 0.5pt solid #000; padding: 1.2pt 5pt;}
td {padding: 1.0pt 5pt;}
tr.last td {border-bottom: 0.8pt solid #000;}
.r {text-align: right;} .c {text-align: center;}
.red {color: #c00000;} .blue {color: #2a2ab3;} .small {font-size: 7.6pt; color: #333;} .tiny {font-size: 6.8pt; color: #333;}
"""
FOOT_TXT = ["Anshuman Pathak, Ashish Peddi (BITS Pilani, Pilani Campus)",
            "Blending Best-of-N and Worst-of-N Rewards in InfAlign", "CS F317, Fall 2026–27"]


def footer(page, num, total):
    for col, x0, x1 in FOOT:
        page.draw_rect(pymupdf.Rect(x0, 263.5, x1, H), color=None, fill=col)
    page.insert_text((3.0, 269.4), FOOT_TXT[0], fontsize=5.6, fontname="dv", fontfile=FONT, color=(1, 1, 1))
    page.insert_text((128.0, 269.4), FOOT_TXT[1], fontsize=5.6, fontname="dv", fontfile=FONT, color=(1, 1, 1))
    page.insert_text((263.1, 269.4), FOOT_TXT[2], fontsize=5.6, fontname="dv", fontfile=FONT, color=(1, 1, 1))
    page_number(page, num, total)


def page_number(page, num, total):
    s = f"{num} / {total}"
    tl = pymupdf.Font(fontfile=FONT).text_length(s, fontsize=5.6)
    page.insert_text((W - 5.0 - tl, 269.6), s, fontsize=5.6, fontname="dv", fontfile=FONT, color=(1, 1, 1))


def make_template(src_pdf, src_page=23):
    """A copy of an original content slide with its title, body and page number removed (bars, footer text and
    navigation symbols kept exactly as compiled by Beamer)."""
    t = pymupdf.open()
    t.insert_pdf(pymupdf.open(src_pdf), from_page=src_page, to_page=src_page)
    pg = t[0]
    pg.add_redact_annot(pymupdf.Rect(0, 28.5, W, 255.5), fill=(1, 1, 1))
    pg.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_REMOVE, graphics=1)   # line art fully inside the body only
    pg.add_redact_annot(pymupdf.Rect(2, 2, W - 2, 26.5), fill=BAR)
    pg.add_redact_annot(pymupdf.Rect(325, 263.8, W, H), fill=FOOT[2][0])
    pg.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=0)
    return t


def new_slide(doc, template, title, num, total, at=None):
    pno = len(doc) if at is None else at
    doc.insert_pdf(template, from_page=0, to_page=0, start_at=pno)
    page = doc[pno]
    page.insert_text((8.5, 19.6), title, fontsize=13.0, fontname="dv", fontfile=FONT, color=(1, 1, 1))
    page_number(page, num, total)
    return page


def html(page, rect, body, scale_ok=True):
    """Write HTML into rect; returns the unused height (negative = did not fit)."""
    r = pymupdf.Rect(rect)
    spare, scale = page.insert_htmlbox(r, body, css=CSS, archive=ARCH, scale_low=0.8 if scale_ok else 1)
    return spare, scale


def block(page, y0, y1, head, body, alert=False, x0=6.91, x1=355.93):
    hc, bc = (ALERT_HEAD, ALERT_BODY) if alert else (BLOCK_HEAD, BLOCK_BODY)
    page.draw_rect(pymupdf.Rect(x0 + 2.5, y0 + 2.5, x1 + 2.5, y1 + 2.5), color=None, fill=(0, 0, 0), fill_opacity=0.18)
    page.draw_rect(pymupdf.Rect(x0, y0, x1, y0 + 14.5), color=None, fill=hc)
    page.draw_rect(pymupdf.Rect(x0, y0 + 14.5, x1, y1), color=None, fill=bc)
    page.insert_text((x0 + 4.0, y0 + 10.6), head, fontsize=10.0, fontname="dv", fontfile=FONT, color=(1, 1, 1))
    return html(page, (x0 + 4.0, y0 + 17.0, x1 - 4.0, y1 - 1.5), body)


def renumber(page, num, total):
    """Remove the baked-in 'n / 43' page number of an original slide and write the new one."""
    page.add_redact_annot(pymupdf.Rect(325, 263.8, W, H), fill=FOOT[2][0])
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=0)
    page_number(page, num, total)
