"""Render four pages with Quarto's Pandoc. Only the checked staging tree is published."""
import argparse
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
from string import Template
import subprocess
import tempfile
import tomllib
from urllib.parse import urlsplit
from urllib.request import urlopen
import zipfile

from studies import ROOT, STUDIES, study, require
from figures import profile, illustration
from tide import tide

INTENDED_USE = 'MANTRA is a research tool and has not been validated for clinical, diagnostic, or regulatory use.'
WARNING = 'MANTRA is still under development. Installation is not recommended.'
RELEASE_FILES = ('mantra-darwin-arm64', 'mantra-darwin-x64', 'mantra-linux-x64', 'mantra-linux-arm64',
                 'mantra-win32-x64.exe', 'mantra-win32-arm64.exe', 'SHA256SUMS', 'manifest.json',
                 'manifest.json.sig')

HERE = Path(__file__).resolve().parent
PAGES = {
    'index': ('Home', 'Population modeling and simulation for pharmacokinetics and pharmacodynamics.'),
    'installation': ('Installation', 'Download MANTRA or build the command line program from source.'),
    'getting-started': ('Getting started', 'Fit a one-compartment model to synthetic concentrations after an oral dose.'),
    'examples': ('Examples', 'Run three MANTRA studies of repeated dosing, indirect response and count data.'),
}
CHAPTERS = {
    'repeat': ('Absorption and elimination', 'structural-models.html#sec-structural-models-3'),
    'response': ('Multiple endpoints', 'observation-models.html#sec-observation-models-5'),
    'counts': ('Discrete responses', 'observation-models.html#sec-observation-models-4'),
}
ASSETS = ('site.js', 'site.css', 'mantra.png', 'inter-latin-wght-normal.woff2', 'OFL-Inter.txt')
BOOK = 'https://book.mantra.tools/'
PATHS = {
    'arrow': 'M3 12h17m-7-7 7 7-7 7',
    'external': 'M5 19 19 5M6 5h13v13',
    'up': 'M12 21V3m-7 7 7-7 7 7',
    'download': 'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
    'menu': 'M2 6h20M2 12h20M2 18h20',
    'book': 'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
}
ICONS = {k: f'<svg aria-hidden="true" viewBox="0 0 24 24" width="20" height="20" fill="none" '
            f'stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7">'
            f'<path d="{v}"/></svg>' for k, v in PATHS.items()}


def command(text):
    marked = re.sub(r'(^mantra \S+|--[\w-]+)', r'<span>\1</span>', escape(text))
    return f'<pre class="command"><code>{marked}</code></pre>'


def files(key):
    base = f'downloads/{key}'
    label = 'Oral dose study' if key == 'oral' else 'Study files'
    fetch = f'curl -fsSLO https://mantra.tools/{base}/model.json -O https://mantra.tools/{base}/events.json'
    return f"""
    <div class="files">
      <div class="file-links">
        <a download class="button" href="{base}.zip">{ICONS['download']} {label} <small>ZIP</small></a>
        <a href="{base}/model.json" download>model.json</a>
        <a href="{base}/events.json" download>events.json</a>
      </div>
      <details class="pull">
        <summary>Get both files with curl</summary>
        <p>Run in an empty directory. In Windows PowerShell use <code>curl.exe</code> in place of <code>curl</code>.</p>
        {command(fetch)}
      </details>
    </div>"""


def components(cli, downloads):
    version = subprocess.check_output([cli, '--version'], text=True).strip()
    workspace = tomllib.loads((ROOT/'Cargo.toml').read_text())['workspace']
    require(version == 'mantra '+workspace['package']['version'], 'incorrect CLI version')
    parts = dict(ICONS, version=version)
    for key in STUDIES:
        cmd, output = study(key, cli, downloads)
        parts[key+'-command'] = command(cmd)
        parts[key+'-files'] = files(key)
        if key == 'oral':
            parts['profile'] = profile(output)
            pop = output['population_evaluation']
            fields = ['objective_name', 'total_subjects', 'evaluated_subjects', 'failed_subjects']
            excerpt = {'converged': output['converged'],
                       'population_evaluation': {k: pop[k] for k in fields}}
            parts['result'] = '<pre><code>'+escape(json.dumps(excerpt, indent=2))+'</code></pre>'
            continue
        label, path = CHAPTERS[key]
        parts[key+'-figure'] = illustration(key, output)
        parts[key+'-links'] = f"""<div class="resources">
           <a href="downloads/{key}/README.txt">Study references</a>
           <div><a href="{BOOK}{path}">{label} {ICONS['external']}</a>
           <small>Draft awaiting human review</small></div></div>"""
    return parts


def page(file):
    return './' if file == 'index' else file+'.html'


def render(out, key, parts):
    label, description = PAGES[key]
    qmd = (HERE/'pages'/f'{key}.qmd').read_text()
    # Keep the site independent of a Quarto theme and external script bundles.
    content = subprocess.check_output(
        ['quarto', 'pandoc', '-f', 'markdown-smart', '-t', 'html', '--wrap=none',
         '--syntax-highlighting=none'], input=qmd, text=True)
    content = re.sub(r'<p>(\{\{[\w-]+\}\})</p>', r'\1', content)
    body = re.sub(r'\{\{([\w-]+)\}\}', lambda m: parts[m[1]], content)
    if key != 'index':
        body = (f'<div class="banner">{parts["field"]}<div class="wrap"><h1>{label}</h1></div></div>'
                f'<article class="prose">{parts["warning"]}{body}</article>')
    nav = []
    for name, (title, _) in PAGES.items():
        current = ' aria-current="page"' if name == key else ''
        nav.append(f'<a href="{page(name)}"{current}>{title}</a>')
    template = Template((HERE/'layout.html').read_text())
    output = template.substitute(
        page=key, title='MANTRA · Population modeling and simulation' if key == 'index' else label+' · MANTRA',
        description=description, body=body,
        footer_notice='' if key == 'index' else parts['notice'], nav='\n'.join(nav),
        path='' if key == 'index' else page(key), **ICONS)
    (out/f'{key}.html').write_text(output)


class Links(HTMLParser):
    def __init__(self, data, *, local=True):
        super().__init__()
        self.targets, self.ids, self.text = set(), set(), []
        self.local = local
        self.feed(data)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a:
            require(not self.local or a['id'] not in self.ids, 'duplicate id '+a['id'])
            self.ids.add(a['id'])
        if tag in ('a', 'img', 'link') or (tag == 'script' and 'src' in a):
            self.targets.add(a.get('href', a.get('src')))

    def handle_data(self, text):
        self.text.append(text)


def check_downloads(out, pages):
    for key in STUDIES:
        base = f'downloads/{key}'
        files = out/base
        with zipfile.ZipFile(out/(base+'.zip')) as archive:
            require(set(archive.namelist()) == {'events.json', 'model.json', 'LICENSE', 'NOTICE',
                                               'README.txt'}, base)
            for name in ('model.json', 'events.json', 'README.txt'):
                require(archive.read(name) == (files/name).read_bytes(), base+'/'+name)
        targets = {base+'.zip', base+'/model.json', base+'/events.json'}
        pull = f'curl -fsSLO https://mantra.tools/{base}/model.json -O https://mantra.tools/{base}/events.json'
        run = next(line for line in (files/'README.txt').read_text().splitlines()
                   if line.startswith('mantra '))
        for name in (['index.html', 'getting-started.html'] if key == 'oral' else ['examples.html']):
            require(targets <= pages[name].targets, 'Missing downloads on '+name)
            visible = ''.join(pages[name].text)
            require(pull in visible and run in visible, 'Missing commands for '+base)


def check(out, online):
    pages = {}
    for name in PAGES:
        html = (out/(name+'.html')).read_text()
        require(not any(s in html for s in ('{{', '/Users/', '/private/', 'mantra-opnca.github.io', 'jprybylski/mantra')), name)
        require(html.count(INTENDED_USE) == 1, 'Check intended use on '+name)
        require(html.count(WARNING) == 1, 'Check the development warning on '+name)
        # The warning stands above every installation link, command and heading.
        content = html[html.index('<main'):]
        before = content[:content.index(WARNING)]
        require(not re.search(r'installation\.html|getting-started\.html|releases/|cargo |<h2', before),
                'Put the development warning above installation guidance on '+name)
        if name == 'installation':
            require(all(f in html for f in RELEASE_FILES), 'Name every release file')
        parsed = Links(html)
        prose = ' '.join(parsed.text)
        stale = re.search(r"\b(currently|previously|soon|today|formerly|eventually|used to be|will be|coming soon|at present|for now|its)\b", prose, re.I)
        require(not stale, f'Check wording in {name}: {stale}')
        require('MANTRA' in prose and BOOK in parsed.targets, name)
        pages[name+'.html'] = parsed
    check_downloads(out, pages)
    books = {}
    for name, parsed in pages.items():
        for target in sorted(parsed.targets):
            u = urlsplit(target)
            if u.netloc:
                require(u.scheme == 'https', target)
                if online and target.startswith(BOOK):
                    if u.path not in books:
                        with urlopen(BOOK.rstrip('/')+u.path, timeout=25) as response:
                            if u.path.endswith('.pdf'):
                                require(response.read(5) == b'%PDF-', target)
                                books[u.path] = set()
                            else:
                                data = response.read().decode()
                                if u.path[1:] in [v[1].split('#')[0] for v in CHAPTERS.values()] + ['introduction.html']:
                                    require('Awaiting human review' in data, 'Update review label for '+target)
                                books[u.path] = Links(data, local=False).ids
                    require(not u.fragment or u.fragment in books[u.path], target)
                continue
            path = u.path or name
            if path == './':
                path = 'index.html'
            require((out/path).is_file(), target)
            require(not u.fragment or u.fragment in pages[path].ids, target)
    print(f'Checked {len(pages)} pages, local links, downloads and wording. {len(books)} live book links checked.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mantra', default='mantra', help='CLI executable or path')
    parser.add_argument('--online', action='store_true', help='Check public book anchors and review labels')
    args = parser.parse_args()
    cli = shutil.which(args.mantra)
    require(cli, 'Install mantra or specify --mantra PATH')
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        out = Path(tmp)/'public'
        (out/'assets').mkdir(parents=True)
        (out/'downloads').mkdir()
        for file in ASSETS:
            shutil.copyfile(HERE/'assets'/file, out/'assets'/file)
        art = tide()
        (out/'assets/tide.svg').write_text(art)
        parts = components(str(Path(cli).resolve()), out/'downloads')
        parts['notice'] = f'<p class="intended-use">{INTENDED_USE}</p>'
        parts['warning'] = f'<p class="warning" role="note"><strong>{WARNING}</strong></p>'
        parts['field'] = '<div class="field" aria-hidden="true">'+art+'</div>'
        for key in PAGES:
            render(out, key, parts)
        check(out, args.online)
        # Swap complete builds only. Leave the serving tree alone on a failed check.
        if (HERE/'_site').exists():
            (HERE/'_site').rename(Path(tmp)/'previous')
        out.rename(HERE/'_site')


if __name__ == '__main__':
    main()
