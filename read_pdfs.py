import glob
from pypdf import PdfReader
for f in glob.glob('/Users/sayandipdhara/Desktop/lifted_product_deform/literature/*.pdf'):
    print(f'--- {f} ---')
    try:
        text = PdfReader(f).pages[0].extract_text()
        print(text[:1500].replace('\n', ' '))
    except Exception as e:
        print(e)
