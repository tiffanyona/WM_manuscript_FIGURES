"""SVG helpers."""
import copy
import xml.etree.ElementTree as ET

SVG = 'http://www.w3.org/2000/svg'
XLINK = 'http://www.w3.org/1999/xlink'


def inline_use_elements(path):
    """Replace every <use> (matplotlib markers) by a copy of the element it references,
    so single panels can be copied into another SVG without losing their markers."""
    for prefix, uri in [('', SVG), ('xlink', XLINK), ('svg', SVG)]:
        ET.register_namespace(prefix, uri)
    tree = ET.parse(path)
    root = tree.getroot()
    by_id = {e.get('id'): e for e in root.iter() if e.get('id')}
    n = 0
    for parent in list(root.iter()):
        for i, child in enumerate(list(parent)):
            if child.tag != f'{{{SVG}}}use':
                continue
            ref = by_id.get((child.get(f'{{{XLINK}}}href') or child.get('href') or '').lstrip('#'))
            if ref is None:
                continue
            new = copy.deepcopy(ref)
            new.attrib.pop('id', None)
            x, y = float(child.get('x', 0)), float(child.get('y', 0))
            new.set('transform', f'translate({x:g} {y:g})')
            style = ';'.join(s for s in [new.get('style', ''), child.get('style', '')] if s)
            if style:
                new.set('style', style)
            for k in ('clip-path',):
                if child.get(k):
                    new.set(k, child.get(k))
            parent[i] = new
            n += 1
    tree.write(path, encoding='utf-8', xml_declaration=True)
    return n
