from pathlib import Path
import json
import pypdfium2 as pdfium
import pdfplumber
from PIL import Image,ImageOps,ImageDraw

root=Path(__file__).resolve().parent.parent
source=root/'build'/'batcher_presentation.pdf'
doc=pdfium.PdfDocument(str(source))
pngs=[]
for i,page in enumerate(doc):
    image=page.render(scale=2.2).to_pil()
    out=root/'qa'/f'slide-{i+1:02d}.png';image.save(out);pngs.append(out)
report=[]
with pdfplumber.open(source) as pdf:
    for i,page in enumerate(pdf.pages):
        chars=[c for c in page.chars if c['text'].strip()]
        outside=[c['text'] for c in chars if c['x0'] < -1 or c['x1'] > float(page.width)+1 or c['top'] < -1 or c['bottom'] > float(page.height)+1]
        text=page.extract_text() or ''
        report.append({'page':i+1,'outside':outside,'text':text})
(root/'qa'/'inspection.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
for start in range(0,len(pngs),9):
    sheet=Image.new('RGB',(900,735),'#D6D6D6')
    for j,file in enumerate(pngs[start:start+9]):
        im=Image.open(file).convert('RGB');im.thumbnail((290,217))
        x=(j%3)*300+5;y=(j//3)*245+20
        sheet.paste(im,(x,y));ImageDraw.Draw(sheet).text((x,y-16),str(start+j+1),fill='black')
    sheet.save(root/'qa'/f'montage-{start//9+1}.png')
print('Pages:',len(doc))
print('Out-of-page text:',[(r['page'],r['outside']) for r in report if r['outside']])
for r in report:print(r['page'],' | '.join(r['text'].splitlines()[2:4]))
