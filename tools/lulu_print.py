"""Prepare US Letter print proofs from the Model Internals reading PDF.

Use uv run tools/build_pdf.py to typeset the manuscript and regenerate all editions.
Run this module directly to prepare an existing reading PDF with new inserts.
"""

import argparse
import io
import json
import math
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

import pikepdf
import pymupdf
from PIL import Image, ImageCms, ImageColor, ImageDraw, ImageFont
from reportlab.graphics import renderPDF
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from examples import exercise_archive
from book_revision import revision_label
from book_rights import COPYRIGHT, EXCLUSIONS, LICENSE, LICENSE_URL

ROOT = Path(__file__).resolve().parents[1]
AS_OF = date(2026, 12, 22)
STAMP = AS_OF.strftime('%d %B %Y')
OUTPUT = ROOT / 'print' / AS_OF.isoformat()
FONT = Path('/System/Library/Fonts')
INK = '#0D1117'
BLUE, PINE, PAPER = '#0964CA', '#1A7F37', '#F5F2E9'
TITLE = 'Model Internals'
FOREWORD_CREDIT = 'Foreword by Dark Jensen'
SUBTITLE = ('A reverse engineer’s guide to following', 'a model from checkpoint to execution')
CACHE = ROOT / '.build' / 'pdf'
ACKNOWLEDGMENTS = ROOT / 'ACKNOWLEDGMENTS.md'
FOREWORD = ROOT / 'FOREWORD.md'
PAPERBACK = '02-strata'
HARDCOVER_ISBN = '978-0-557-35975-2'
HARDCOVER_IMPRINT = 'Lulu.com'
EDITIONS = [
    (PAPERBACK, '0850X1100.BW.STD.PB.060UW444.MXX', 'Perfect-bound paperback, matte; standard black & white, 60# white uncoated'),
    ('04-strata-hardcover', '0850X1100.FC.STD.CW.080CW444.MXX', 'Casewrap hardcover, matte; standard color, 80# white coated'),
]


def fonts():
    for name, file, idx in [('Text', 'Avenir Next', 7), ('Bold', 'Avenir Next', 0),
                            ('Mono', 'Menlo', 0),
                            ('Serif', 'Supplemental/Baskerville', 0),
                            ('Display', 'Supplemental/Baskerville', 4)]:
        pdfmetrics.registerFont(TTFont(name, str(FONT / (file + '.ttc')), subfontIndex=idx))
    for face, suffix in [('Book', ''), ('BookItalic', '-Italic')]:
        path = FONT / 'Supplemental' / f'STIXTwoText{suffix}.ttf'
        pdfmetrics.registerFont(TTFont(face, str(path)))
    pdfmetrics.registerFontFamily('Book', normal='Book', italic='BookItalic')


def canvas(file, size, label):
    c = Canvas(file, pagesize=size, initialFontName='Text', initialFontSize=12, pageCompression=1)
    c.setAuthor('Matt Suiche')
    c.setTitle(TITLE + ' | ' + label)
    c.setSubject(STAMP)
    return c


def text(c, x, y, s, name, size, color, *, align='left', room=None):
    width = pdfmetrics.stringWidth(s, name, size)
    if room is not None and width > room:
        size *= room / width
    c.setFillColor(HexColor(color))
    c.setFont(name, size)
    {'left': c.drawString, 'center': c.drawCentredString, 'right': c.drawRightString}[align](x, y, s)


def line(c, x1, y1, x2, y2, color, weight=1):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(weight)
    c.line(x1, y1, x2, y2)


def blend(a, b, u):
    return '#' + ''.join(f'{round(x+(y-x)*u):02x}' for x, y in zip(ImageColor.getrgb(a), ImageColor.getrgb(b)))


def edition_badge(c, x, y, color):
    c.saveState()
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(1.1)
    c.roundRect(x, y, 112, 25, 4, fill=0, stroke=1)
    text(c, x + 56, y + 8, 'First Edition', 'Bold', 13, color, align='center')
    c.restoreState()


def _emphasis(value):
    return re.sub(r'\*([^*]+)\*', r'<i>\1</i>', escape(value))


def _acknowledgments(c):
    heading, *paragraphs, roster = ACKNOWLEDGMENTS.read_text(encoding='utf-8').strip().split('\n\n')
    text(c, 72, 691, heading.removeprefix('# '), 'Bold', 25, INK)
    body = ParagraphStyle('Thanks', fontName='Book', fontSize=11, leading=13.5)
    y = 670
    for paragraph in paragraphs:
        block = Paragraph(_emphasis(paragraph), body)
        _, height = block.wrap(468, 648)
        y -= height
        block.drawOn(c, 72, y)
        y -= 7

    # Read down each column, keeping every name on one line at the same size.
    names = [line.removeprefix('- ') for line in roster.splitlines()]
    rows = math.ceil(len(names) / 3)
    y -= 16
    row_height = min(19, (y - 80) / max(1, rows - 1))
    if row_height < 12:
        raise ValueError('Acknowledgments exceed the opening page')
    name_size = min(12, row_height - 1.5)
    for i, name in enumerate(names):
        column, row = divmod(i, rows)
        if pdfmetrics.stringWidth(name, 'Book', name_size) > 148:
            raise ValueError(f'Acknowledgment too wide for one column: {name}')
        text(c, 72 + column * 160, y - row * row_height, name, 'Book', name_size, INK)
    c.showPage()
    c.showPage()  # Keep the foreword on the facing recto.


def _foreword(c):
    # No smart punctuation or editorial transformations on the contributor's copy.
    body = ParagraphStyle('Body', fontName='Book', fontSize=10.5, leading=12.6,
                          splitLongWords=False, spaceBefore=4.5)
    letter = ParagraphStyle('Letter', parent=body, fontName='Bold', fontSize=15,
                            leading=18, spaceBefore=16, rightIndent=95)
    quote = ParagraphStyle('Quote', parent=body, fontName='BookItalic', fontSize=11,
                           leading=14, leftIndent=20, rightIndent=20, spaceBefore=9, spaceAfter=5)
    numbered = ParagraphStyle('Numbered', parent=body, leftIndent=17, firstLineIndent=-17)
    bullet = ParagraphStyle('Bullet', parent=body, leftIndent=17, firstLineIndent=-10, spaceBefore=1)
    signature = ParagraphStyle('Signature', parent=body, fontName='Bold', alignment=TA_RIGHT, spaceBefore=9)

    text(c, 72, 691, 'Foreword', 'Bold', 25, INK)
    y = 675
    pages = 1
    for line in FOREWORD.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        style = body
        if line.startswith('--- '):
            style = letter
        elif line.startswith('"'):
            style = quote
        elif re.match(r'\d+\. ', line):
            style = numbered
        elif line.startswith('- '):
            style = bullet
        elif line.startswith('-- '):
            style = signature
        paragraph = Paragraph(_emphasis(line), style)
        _, height = paragraph.wrap(468, 648)
        y -= style.spaceBefore
        if y - height < 72:
            if pages == 2 or height > 648:
                raise ValueError('Foreword exceeds its two reserved pages')
            c.showPage()
            pages += 1
            y = 720
        y -= height
        paragraph.drawOn(c, 72, y)
        y -= style.spaceAfter
    c.showPage()
    if pages == 1:
        c.showPage()


def _check_foreword(doc):
    # Only paragraph whitespace and the two inline emphasis markers change in print.
    source = FOREWORD.read_text(encoding='utf-8')
    expected = re.sub(r'\*([^*]+)\*', r'\1', source).split()
    printed = ' '.join(doc[i].get_text() for i in (4, 5)).split()
    if printed != ['Foreword', *expected]:
        raise ValueError('Typeset foreword differs from the supplied text')


def _title_page(c, revision=None):
    edition_badge(c, 75, 628, PINE)
    if revision:
        text(c, 75, 608, revision, 'Mono', 10, '#3C5952')
    text(c, 72, 552, TITLE, 'Bold', 57, INK, room=468)
    for i, t in enumerate(SUBTITLE):
        text(c, 75, 505 - 28*i, t, 'Serif', 23, INK)
    for j in range(28):
        c.setStrokeColor(HexColor(blend(BLUE, PINE, j/27)))
        c.setLineWidth(.95)
        c.bezier(76, 282+j*2.2, 250, 158+j*7.2, 345, 487-j*8.0, 538, 276+j*2.2)
    feather(c, 75, 110, 42, background='white')
    text(c, 115, 124, 'Matt Suiche', 'Bold', 21, INK)
    text(c, 75, 90, FOREWORD_CREDIT, 'Serif', 17, INK)
    c.showPage()


def _copyright_page(c, revision, *, hardcover=False):
    text(c, 72, 684, TITLE + ' - First Edition', 'Bold', 22, INK)
    text(c, 72, 655, ' '.join(SUBTITLE), 'Serif', 14, INK, room=468)
    text(c, 72, 622, 'Matt Suiche', 'Bold', 14, INK)
    text(c, 72, 601, FOREWORD_CREDIT, 'Serif', 14, INK)

    text(c, 72, 550, COPYRIGHT, 'Bold', 14, INK)
    style = ParagraphStyle('License', fontName='Book', fontSize=12, leading=16,
                           textColor=HexColor(INK), splitLongWords=False)
    notice = Paragraph(escape(LICENSE).replace('CC BY-NC-SA 4.0', 'CC&#160;BY-NC-SA&#160;4.0'), style)
    _, height = notice.wrap(468, 100)
    y = 536 - height
    notice.drawOn(c, 72, y)
    text(c, 72, y - 17, EXCLUSIONS, 'Book', 11, INK)
    text(c, 72, y - 38, LICENSE_URL, 'Mono', 10, BLUE)
    if hardcover:
        text(c, 72, y - 72, 'ISBN ' + HARDCOVER_ISBN, 'Text', 12, INK)
        text(c, 72, y - 92, 'Imprint: ' + HARDCOVER_IMPRINT, 'Text', 12, INK)
    else:
        c.linkURL(LICENSE_URL, (72, y - 42, 72 + pdfmetrics.stringWidth(LICENSE_URL, 'Mono', 10), y - 27))

    companion = 'book.weightle.ss/read.html#' + revision
    text(c, 72, 300, 'Companion files', 'Bold', 17, INK)
    text(c, 72, 274, 'Examples, source links and checksums for this revision', 'Serif', 14, INK, room=338)
    text(c, 72, 251, companion, 'Mono', 11, BLUE, room=338)
    qr = Drawing(112, 112)
    qr.add(QrCodeWidget('https://' + companion, barWidth=112, barHeight=112, barLevel='M'))
    renderPDF.draw(qr, c, 428, 219)
    text(c, 72, 180, 'Source repository', 'Bold', 13, INK)
    text(c, 72, 158, 'github.com/msuiche/book.weightle.ss', 'Mono', 11, BLUE)
    if not hardcover:
        c.linkURL('https://' + companion, (72, 246, 333, 266))
        c.linkURL('https://github.com/msuiche/book.weightle.ss', (72, 153, 308, 172))
    text(c, 72, 90, 'weightle.ss', 'Mono', 11, BLUE)
    text(c, 540, 90, STAMP, 'Mono', 10, INK, align='right')
    c.showPage()


def front_matter(file, revision):
    c = canvas(str(file), (612, 792), 'Opening pages')
    _title_page(c, revision)
    _copyright_page(c, revision.split()[0])
    _acknowledgments(c)
    _foreword(c)
    c.showPage()  # Blank verso after contents.
    c.save()


def prepare_reading_pdf(args, tmp):
    opening = tmp / 'opening.pdf'
    front_matter(opening, revision_label())
    with pikepdf.open(args.source) as book, pikepdf.open(opening) as fm:
        subject = str(book.docinfo.get('/Subject', ''))
        if subject == 'Model Internals manuscript':
            # The contents may grow. Start the preface on a recto regardless of TOC length.
            with pymupdf.open(args.source) as source:
                first = next(label['startpage'] for label in source.get_page_labels() if label.get('style') == 'D')
            for page in reversed(list(fm.pages[1:6])):
                book.pages.insert(1, page)
            first += 5
            if first % 2:
                book.pages.insert(first, fm.pages[6])
                first += 1
            if len(book.pages) % 2:
                book.add_blank_page(page_size=(612, 792))
            book.Root.PageLabels = pikepdf.Dictionary(Nums=[
                0, pikepdf.Dictionary(P='Opening ', S=pikepdf.Name.D),
                6, pikepdf.Dictionary(S=pikepdf.Name.r),
                first, pikepdf.Dictionary(S=pikepdf.Name.D),
            ])
            book.docinfo['/Subject'] = STAMP
            with book.open_outline() as outline:
                for name, index in reversed([('Acknowledgments', 2), ('Foreword', 4), ('Contents', 6)]):
                    outline.root.insert(0, pikepdf.OutlineItem(name, index))
        elif subject != STAMP:
            raise ValueError('Expected a typeset manuscript or the reading PDF for this edition.')
        # Repackaging an existing proof must not relabel old pages with today's HEAD.
        if subject == 'Model Internals manuscript':
            title = book.pages[0]
            title.obj.Contents = book.make_stream(b'')
            title.obj.Resources = pikepdf.Dictionary()
            title.add_overlay(fm.pages[0])
        for index, path in [(2, args.acknowledgments), (4, args.foreword)]:
            if not path:
                continue
            with pikepdf.open(path) as supplied:
                if not 1 <= len(supplied.pages) <= 2:
                    raise ValueError(f'{path}: expected one or two pages including heading')
                for offset in range(2):
                    old = book.pages[index + offset]
                    old.obj.Contents = book.make_stream(b'')
                    old.obj.Resources = pikepdf.Dictionary()
                    if offset < len(supplied.pages):
                        new = supplied.pages[offset]
                        if list(new.trimbox) != [0, 0, 612, 792]:
                            raise ValueError(f'{path}: expected US Letter without bleed')
                        old.add_overlay(new)
        if subject == 'Model Internals manuscript':
            book.attachments['Model-Internals-examples.zip'] = exercise_archive()
        book.save(tmp / 'reading.pdf')
        if args.reading_only:
            return
        for page in book.pages:
            if '/Annots' in page.obj:
                del page.obj.Annots
        for key in ['/Outlines', '/Names', '/OpenAction', '/PageLabels']:
            if key in book.Root:
                del book.Root[key]
        # Cairo tags even opaque SVGs as transparency groups. Ghostscript
        # rasterizes the entire page for PDF 1.3 if that group survives.
        for form in book.objects:
            if not isinstance(form, pikepdf.Stream) or '/PTEX.InfoDict' not in form:
                continue
            group = form.get('/Group')
            if (not group or group.get('/S') != pikepdf.Name.Transparency
                    or group.get('/I') or group.get('/K') or '/CS' in group):
                continue
            resources = form.Resources
            if set(resources.keys()) - {'/Font', '/ExtGState', '/Shading'}:
                continue
            if all(state == pikepdf.Dictionary(CA=1, ca=1)
                   for state in resources.get('/ExtGState', {}).values()):
                del form.Group
        book.save(tmp / 'paper.pdf')

        # Only the casewrap has a Lulu ISBN. Preserve the source revision when
        # repackaging a reading proof from an older checkout.
        with pymupdf.open(tmp / 'reading.pdf') as proof:
            match = re.search(r'book\.weightle\.ss/read\.html#([0-9a-f]{12})', proof[1].get_text())
            if not match or COPYRIGHT not in proof[1].get_text():
                raise ValueError('Rebuild the licensed reading PDF before producing the hardcover')
        page = io.BytesIO()
        c = canvas(page, (612, 792), 'Hardcover copyright')
        _copyright_page(c, match[1], hardcover=True)
        c.save()
        with pikepdf.open(page) as imprint:
            book.pages[1] = imprint.pages[0]
            book.save(tmp / 'casewrap.pdf')


def print_interior(tmp, sku):
    gray = '.BW.' in sku
    source = tmp / ('casewrap.pdf' if '.CW.' in sku else 'paper.pdf')
    target = tmp / ('gray.pdf' if gray else 'color.pdf')
    # Preserve searchable body type; flatten transparency for the print process.
    subprocess.run(['gs', '-q', '-dBATCH', '-dNOPAUSE', '-sDEVICE=pdfwrite', '-dCompatibilityLevel=1.3',
                    '-dEmbedAllFonts=true', '-dSubsetFonts=true', '-dAutoRotatePages=/None', '-r450',
                    '-dDownsampleColorImages=false', '-dDownsampleGrayImages=false',
                    '-sColorConversionStrategy=' + ('Gray' if gray else 'RGB'),
                    '-sOutputFile=' + str(target), str(source)], check=True)
    return target


def strata(c):
    # Isometric slices, each with a different activation pattern.
    for layer in range(8):
        center = 196 + 33*layer
        ink = blend(BLUE,PINE,layer/7)
        def project(x,y):
            return 306+(x-y)*17.4, center+(x+y-12)*6.15
        def tile(x, y, size, fill, outline):
            p = c.beginPath()
            p.moveTo(*project(x,y))
            for a,b in ((size,0),(size,size),(0,size)):
                p.lineTo(*project(x+a,y+b))
            p.close()
            c.setFillColor(HexColor(fill))
            c.setStrokeColor(HexColor(ink))
            c.setLineWidth(1.5)
            c.drawPath(p, fill=1, stroke=outline)
        tile(0,0,12,PAPER,1)
        for x in range(12):
            for y in range(12):
                s = math.sin(.63*x+.83*layer)*math.cos(.51*y-.48*layer)
                tile(x+.10,y+.10,.80,blend(PAPER,ink,.17+.8*(.5+.5*s)**2),0)
        x,y = project(12,0)
        line(c,x+6,y,x+20,y,ink,.8)
        text(c,x+24,y-3,f'{layer:02}', 'Mono',9,ink)


def feather(c, x, y, height, *, background=None):
    image = str(ROOT / 'print' / 'weightless-feather.png')
    if background is not None:
        # Flatten only the feather so Ghostscript keeps the title page text searchable.
        with Image.open(image) as mark:
            flat = Image.new('RGB', mark.size, background)
            flat.paste(mark, mask=mark)
            image = ImageReader(flat)
    c.drawImage(image, x, y, width=height*.7, height=height, mask='auto', preserveAspectRatio=True)


def cover_front(c):
    text(c,306,659,TITLE,'Display',70,INK,align='center',room=501)
    for i,t in enumerate(SUBTITLE):
        text(c,306,613-i*25,t,'Serif',21,INK,align='center')
    edition_badge(c, 250, 535, PINE)
    strata(c)
    author = 'MATT SUICHE'
    mark_height, gap = 42, 11
    name_width = pdfmetrics.stringWidth(author, 'Bold', 18)
    left = 306 - (mark_height*.7 + gap + name_width)/2
    feather(c, left, 88 - mark_height/2, mark_height)
    text(c, left + mark_height*.7 + gap, 82, author, 'Bold', 18, INK)
    text(c,306,44,FOREWORD_CREDIT,'Serif',17,INK,align='center')


def cover_back(c):
    text(c,56,700,'Who decides which questions','Display',31,INK,room=498)
    text(c,56,661,'your model will answer?','Display',31,PINE)
    paragraphs = [
        (609, ['You ask a question. The model changes the subject.',
               'You try different words. After a while, you learn what',
               'to leave out. Who’s prompting whom?']),
        (524, ['I learned how Windows worked by reverse engineering it.',
               'I wanted to take a language model apart for the same',
               'reason. It was running on my computer. I was curious.']),
        (439, ['Suppose I ask for the strongest argument against an idea',
               'I’m fond of. What good is a second opinion if the model',
               'has learned that the best way to please me is to agree?']),
        (354, ['I started Weightless so I could ask the same question,',
               'change how the model answers, and check what else',
               'changed. I designed a file format called GLP so you',
               'could try the experiment on your own machine.']),
    ]
    for y, lines in paragraphs:
        for i,s in enumerate(lines):
            text(c,57,y-22*i,s,'Serif',18,INK,room=492)
    for i in range(13):
        line(c,58,225-i*4,300,189+i*5,blend(BLUE,PINE,i/12),1.15)
        line(c,300,189+i*5,544,225-i*4,blend(BLUE,PINE,i/12),1.15)
    feather(c, 57, 67, 60)
    text(c,113,103,'Matt Suiche','Bold',16,INK)
    text(c,113,79,'weightle.ss','Mono',11,INK)


def cover_template(pages, binding):
    url = (f'https://api.lulu.com/cover/api/v1/template/?binding_type={binding}&mode=full'
           f'&interior_height=11&interior_width=8.5&num_pages={pages}&pages_per_inch=444&target=print&theme=lulu2')
    path = CACHE / f'template-{pages}-{binding}.pdf'
    if not path.exists():
        data = subprocess.check_output(['curl', '-fsSL', '--max-time', '45', '-H', 'Content-Type: application/pdf', url])
    else:
        data = path.read_bytes()
    with pymupdf.open(stream=data, filetype='pdf') as doc:
        page = doc[0]
        width, height = round(page.rect.width, 2), page.rect.height
        if (len(doc) != 1 or f'Page count: {pages}' not in ' '.join(page.get_text().split())
                or height != (918 if binding == 'CW' else 810)):
            raise ValueError(f'Unexpected Lulu template for {pages} pages ({binding})')
        barcode = next(item['rect'] for item in page.get_drawings()
                       if item['fill'] and item['fill'][2] == 0 and item['rect'].width > 200)
    if not path.exists():
        path.write_bytes(data)
    return url, width, height, barcode


def _place_isbn(art, area, ppi):
    # The template's yellow strip marks the bars. Keep the full 2.5 × 1.7 in
    # Lulu artwork, including its white padding, centered on that strip.
    width, height = round(2.5 * ppi), round(1.7 * ppi)
    left = round((area.x0 + area.x1) * ppi / 144 - width / 2)
    top = round((area.y0 + area.y1) * ppi / 144 - height / 2)
    box = (left, top, left + width, top + height)
    if art.crop(box).getcolors(1) is None:
        raise ValueError('Hardcover artwork overlaps the ISBN clearance area')
    svg = ROOT / 'print' / (HARDCOVER_ISBN + '.svg')
    data = subprocess.check_output(['rsvg-convert', '-w', str(width), '-h', str(height), svg])
    with Image.open(io.BytesIO(data)) as barcode:
        art.paste(barcode.convert('RGB'), box)


def covers(folder, sku, stock, pages, template):
    url, w, h, barcode = template
    edge, panel = (45, 630) if '.CW.' in sku else (9, 612)
    spine = w - 2*(panel + edge)
    front = w-edge-panel
    if spine < 36:
        raise ValueError('Spine too narrow for this cover lettering')
    buf = io.BytesIO()
    c = canvas(buf,(w,h),'Full wrap')
    c.setFillColor(HexColor(PAPER))
    c.rect(0,0,w,h,fill=1,stroke=0)
    for x,fn in [(edge,cover_back), (front,cover_front)]:
        c.saveState()
        c.translate(x+(panel-612)/2,(h-792)/2)
        fn(c)
        c.restoreState()
    c.saveState()
    c.translate(w/2,h/2)
    c.rotate(-90)
    text(c,-326,-7,TITLE,'Bold',22,INK)
    text(c,326,-6,'Matt Suiche','Bold',16,INK,align='right')
    c.restoreState()
    c.showPage()
    c.save()
    # A single opaque, lossless sRGB image per cover PDF. No live layers or guides.
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    ppi = 360
    pixels_per_point = ppi / 72
    with pymupdf.open(stream=buf.getvalue(),filetype='pdf') as doc:
        pm = doc[0].get_pixmap(dpi=ppi,alpha=False)
        art = Image.frombytes('RGB',(pm.width,pm.height),pm.samples)
    hardcover = '.CW.' in sku
    if hardcover:
        _place_isbn(art, barcode, ppi)
    for name,x,y,width,height in [('Cover',0,0,w,h),('Front',front,edge,panel,h-2*edge),
                                  ('Back',edge,edge,panel,h-2*edge)]:
        image = art
        if name != 'Cover':
            # A fractional spine can put the trim at a half pixel. Round the
            # origin once so the two edges cannot change the panel size.
            left, top, cols, rows = (round(v * pixels_per_point) for v in (x, y, width, height))
            image = art.crop((left, top, left + cols, top + rows))
        pdf = pikepdf.Pdf.new()
        page = pdf.add_blank_page(page_size=(width,height))
        icc = pdf.make_stream(profile, N=3)
        pic = pdf.make_stream(image.tobytes(),Type=pikepdf.Name.XObject,Subtype=pikepdf.Name.Image,
                              Width=image.width,Height=image.height,BitsPerComponent=8,
                              ColorSpace=[pikepdf.Name.ICCBased,icc])
        page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Art=pic))
        page.Contents = pdf.make_stream(f'q {width} 0 0 {height} 0 0 cm /Art Do Q'.encode())
        pdf.docinfo['/Title'] = TITLE + ' | ' + name
        pdf.docinfo['/Author'] = 'Matt Suiche'
        pdf.docinfo['/Subject'] = stock
        pdf.save(folder/(name+'.pdf'))
        pdf.close()
    with pymupdf.open(folder / 'Cover.pdf') as wrap:
        rect = wrap[0].rect
        blank = wrap[0].get_pixmap(clip=barcode, dpi=90).is_unicolor
        if (round(rect.width, 2), rect.height) != (w, h) or blank == hardcover:
            raise ValueError(f'{folder}: cover geometry or barcode placement failed')
    art.thumbnail((1540,1050),Image.Resampling.LANCZOS)
    art.save(folder/'Preview.png',icc_profile=profile)
    params = dict(content_as_of=AS_OF.isoformat(),lulu_sku=sku,print_settings=stock,
                  pages=pages,interior_trim_inches=[8.5,11],interior_bleed_inches=0,
                  cover_pdf_points=[w,h],cover_inches=[round(w/72,4),h/72],
                  spine_inches=round(spine/72,3),cover_ppi=ppi,
                  lulu_upload=['Interior.pdf','Cover.pdf'],panel_proofs_only=['Front.pdf','Back.pdf'],
                  template=url,
                  reserved_pages=dict(acknowledgments=[3,4],foreword=[5,6]),
                  retail_barcode='Lulu EAN-13, 2.5 × 1.7 inches' if hardcover else 'Space reserved for paperback ISBN.')
    if hardcover:
        params.update(isbn=HARDCOVER_ISBN, imprint=HARDCOVER_IMPRINT)
    (folder/'Settings.json').write_text(json.dumps(params,indent=2)+'\n')


def comparison(output):
    backs = Image.new('RGB', (648 * len(EDITIONS), 846), 'white')
    sheet = Image.new('RGB',(516*len(EDITIONS)+42,810),'#E4E8ED')
    draw = ImageDraw.Draw(sheet)
    face = ImageFont.truetype(str(FONT/'Avenir Next.ttc'),size=24,index=0)
    for i,(name,sku,stock) in enumerate(EDITIONS):
        with pymupdf.open(output/name/'Back.pdf') as doc:
            pm = doc[0].get_pixmap(dpi=72)
            backs.paste(Image.frombytes('RGB', (pm.width, pm.height), pm.samples), (i*648+9, 9))
        with pymupdf.open(output/name/'Front.pdf') as doc:
            pm = doc[0].get_pixmap(matrix=pymupdf.Matrix(.76,.76))
            panel = Image.frombytes('RGB',(pm.width,pm.height),pm.samples)
        center = i*516+279
        sheet.paste(panel,(center-panel.width//2,360-panel.height//2))
        draw.text((center,717),'STRATA',font=face,fill=INK,anchor='ms')
        color = 'B&W' if '.BW.' in sku else 'color'
        draw.text((center,758),stock.split(';')[0] + ' · ' + color,font=face,fill='#42566A',anchor='ms')
    sheet.save(output/'Covers.png')
    backs.save(output/'Back-covers.png')


def reader_artwork(output):
    # The web cover gets live text at export. Never bake a prior commit into the artwork.
    title = output.parent / 'title-art.pdf'
    c = canvas(str(title), (612, 792), 'Title artwork')
    _title_page(c)
    c.save()
    for name, path in [('front', output / PAPERBACK / 'Front.pdf'),
                       ('title', title), ('back', output / PAPERBACK / 'Back.pdf')]:
        with pymupdf.open(path) as doc:
            pix = doc[0].get_pixmap(dpi=144)
            image = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
            image.save(output.parent / f'strata-{name}.webp', lossless=True, method=4)


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--acknowledgments', type=Path, help='One or two US Letter pages')
    parser.add_argument('--foreword', type=Path, help='One or two US Letter pages')
    parser.add_argument('--reading-only', action='store_true', help='Skip Lulu templates and print files')
    return parser


def check_pdf(path):
    subprocess.run(['qpdf', '--check', path], check=True, stdout=subprocess.DEVNULL)


def check_interior(path, pages, gray):
    check_pdf(path)
    fonts = subprocess.check_output(['pdffonts', path], text=True).splitlines()[2:]
    if not fonts or any(row.split()[-5] != 'yes' for row in fonts):
        raise ValueError(f'{path}: unembedded fonts')
    space = 'DeviceGray' if gray else 'DeviceRGB'
    with pymupdf.open(path) as doc:
        if len(doc) != pages:
            raise ValueError(f'{path}: unexpected page count')
        for page in doc:
            if (page.rect != pymupdf.Rect(0, 0, 612, 792) or page.first_link
                    or any(im[5] != space for im in page.get_images())):
                raise ValueError(f'{path} page {page.number+1}: unexpected geometry, link or image color')


def publish(args, tmp):
    fonts()
    prepare_reading_pdf(args, tmp)
    reading = tmp / 'reading.pdf'
    check_pdf(reading)
    with pymupdf.open(reading) as doc, pymupdf.open(args.source) as source:
        pages = len(doc)
        if pages % 2 or 'First Edition' not in doc[0].get_text() or STAMP not in doc[1].get_text():
            raise ValueError('Check opening pages and final verso')
        typeset = source.metadata['subject'] == 'Model Internals manuscript'
        if typeset and not args.foreword:
            _check_foreword(doc)
        if typeset:
            original = source.get_toc()
            shift = doc.get_toc()[3][2] - original[0][2]
            if (doc.get_toc()[3:] != [[level, title, page + shift] for level, title, page in original]
                    or doc[original[0][2] + shift - 1].get_label() != '1'):
                raise ValueError('Bookmark or preface pagination changed during assembly')
            for page in source:
                if page.number == 0:
                    continue
                offset = 5 if page.number < original[0][2] - 1 else shift
                if len(page.get_links()) != len(doc[page.number + offset].get_links()):
                    raise ValueError(f'Link count changed on manuscript page {page.number + 1}')
    print(f'Reading proof: {pages} pages')
    if args.reading_only:
        reading.replace(ROOT / 'Model-Internals.pdf')
        return
    templates = {kind: cover_template(pages, kind) for kind in ('CW', 'PB')}
    output = tmp / 'print'
    for name, sku, stock in EDITIONS:
        interior = print_interior(tmp, sku)
        check_interior(interior, pages, '.BW.' in sku)
        with pymupdf.open(interior) as doc:
            if typeset and not args.foreword:
                _check_foreword(doc)
            if (HARDCOVER_ISBN in doc[1].get_text()) != ('.CW.' in sku):
                raise ValueError(f'{name}: wrong ISBN on copyright page')
        folder = output / name
        folder.mkdir(parents=True)
        covers(folder, sku, stock, pages, templates['CW' if '.CW.' in sku else 'PB'])
        for panel in ('Front', 'Back', 'Cover'):
            proof = folder / (panel + '.pdf')
            check_pdf(proof)
            with pymupdf.open(proof) as doc:
                image, = doc[0].get_images()
                if (image[1] or abs(image[2] * 72 / doc[0].rect.width - 360) > .1
                        or abs(image[3] * 72 / doc[0].rect.height - 360) > .1):
                    raise ValueError(f'{proof}: expected one opaque 360 ppi image')
        shutil.copyfile(interior, folder / 'Interior.pdf')
        print(f'{name}: print preflight passed')
    comparison(output)
    reader_artwork(output)
    # Leave published copies untouched until every print variant passes.
    for asset in tmp.glob('strata-*.webp'):
        asset.replace(ROOT / 'interactive' / 'lib' / asset.name)
    shutil.copyfile(reading, output / 'Reading.pdf')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for file in output.rglob('*'):
        if file.is_file():
            target = OUTPUT / file.relative_to(output)
            target.parent.mkdir(exist_ok=True)
            file.replace(target)
    reading.replace(ROOT / 'Model-Internals.pdf')
    print(OUTPUT)


def main():
    parser = options(__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'Model-Internals.pdf')
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=CACHE) as temp:
        publish(args, Path(temp))


if __name__ == '__main__':
    main()
