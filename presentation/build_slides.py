"""Add the QASPER real-model experiment to the compiled presentation (no LaTeX source available).

New slides are drawn on a cleaned copy of an original slide (same title bar, footer and navigation), inserted at
the end of the Results section, and every page number is rewritten as 'n / total'. Slides whose content the
experiment changes (talk-in-one-slide, limitations, future work, summary) are replaced by updated versions.
Content is defined in slides_content.py.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pymupdf
import slidekit as K
import slides_content as SC

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "rl_project_presentation_original.pdf")
OUT = os.path.join(HERE, "rl_project_presentation_updated.pdf")


def main():
    orig = pymupdf.open(SRC)
    tmpl = K.make_template(SRC, 23)
    n_orig = len(orig)
    # plan: list of ("orig", page_index) or ("new", builder)
    plan = []
    for i in range(n_orig):
        if i in SC.REPLACE:                       # replaced original slide (0-based index)
            plan.append(("new", SC.REPLACE[i]))
        else:
            plan.append(("orig", i))
        if i == SC.INSERT_AFTER:                  # new section after this original page
            plan += [("new", b) for b in SC.NEW_SLIDES]
    total = len(plan)
    out = pymupdf.open()
    for k, (kind, x) in enumerate(plan):
        num = k + 1
        if kind == "orig":
            out.insert_pdf(orig, from_page=x, to_page=x)
            K.renumber(out[len(out) - 1], num, total)
        else:
            title, draw = x
            page = K.new_slide(out, tmpl, title, num, total)
            draw(page)
    out.set_metadata(orig.metadata)
    out.subset_fonts()
    out.save(OUT, garbage=4, deflate=True, deflate_fonts=True, use_objstms=1)
    print("wrote", OUT, "pages", total)


if __name__ == "__main__":
    main()
