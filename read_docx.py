from zipfile import ZipFile
from xml.etree import ElementTree as ET
path = 'Case - Study - Forecasting.docx'
with ZipFile(path) as z:
    xml = z.read('word/document.xml')
root = ET.fromstring(xml)
ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
texts = [node.text or '' for node in root.iterfind('.//w:t', ns)]
print(''.join(texts))
