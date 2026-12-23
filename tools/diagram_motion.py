"""Render only the geometry of numbered reading steps, never inline source SVG markup."""
from html import escape
from xml.etree import ElementTree as ET

SHAPES = {'path': ('d',), 'rect': ('x', 'y', 'width', 'height', 'rx'), 'circle': ('cx', 'cy', 'r')}


def overlay(path):
    root = ET.parse(path).getroot()
    phases = [int(node.attrib['data-step']) for node in root.iter() if 'data-step' in node.attrib]
    if not phases:
        return ''
    if sorted(set(phases)) != list(range(len(set(phases)))):
        raise ValueError(f'Reading steps must be consecutive from zero in {path}')
    # Animate once in under five seconds, including the final fade.
    beat = min(700, 4200 // (max(phases) + 2))
    svg = ET.Element('svg', {'class': 'trace', 'viewBox': root.attrib['viewBox'],
                             'aria-hidden': 'true', 'style': f'--beat:{beat}ms'})

    def collect(node, transform=''):
        transform = (transform + ' ' + node.get('transform', '')).strip()
        if 'data-step' in node.attrib:
            kind = node.tag.split('}')[-1]
            attrs = {k: node.attrib[k] for k in SHAPES[kind] if k in node.attrib}
            if transform:
                attrs['transform'] = transform
            attrs['style'] = f'--step:{int(node.attrib["data-step"])}'
            if kind == 'path':
                attrs['pathLength'] = '100'
            elif kind == 'circle':
                attrs['r'] = str(float(attrs['r']) + 5)
            ET.SubElement(svg, kind, attrs)
        for child in node:
            collect(child, transform)

    collect(root)
    return ET.tostring(svg, encoding='unicode')


def templates(files):
    return ''.join(f'<template id="trace-{escape(path.name)}">{art}</template>'
                   for path in files if (art := overlay(path)))


STYLE = '''<style>
.diagram { display:block; position:relative; }
.diagram > img { display:block; width:100%; }
.diagram .trace { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; display:none; }
@media screen and (prefers-reduced-motion:no-preference) {
  .diagram:not(.manual) .trace, .diagram.manual:is(:hover,:focus) .trace { display:block; }
  .trace > * {
    opacity:0; fill:#0969da; fill-opacity:.11; stroke:#0969da; stroke-width:3;
    animation:trace-focus calc(1.55 * var(--beat)) ease-in-out calc(90ms + var(--step) * var(--beat));
  }
  .trace > path {
    fill:none; stroke:#168562; stroke-width:6; stroke-linecap:round; stroke-dasharray:23 101;
    animation:trace-flow calc(1.04 * var(--beat)) linear calc(90ms + (var(--step) + .32) * var(--beat));
  }
  .trace > circle { stroke-width:3.5; fill:none; }
  [data-paper="night"] .trace { filter:invert(1) hue-rotate(180deg); }
  .diagram.manual:focus-visible { outline:2px solid #0969da; outline-offset:3px; }
}
@keyframes trace-focus { 0%,100% { opacity:0 } 25%,60% { opacity:1 } }
@keyframes trace-flow {
  0% { opacity:0; stroke-dashoffset:23 }
  15%,85% { opacity:1 }
  100% { opacity:0; stroke-dashoffset:-100 }
}
</style>'''
