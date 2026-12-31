"""Run the published commands in clean directories, using the model library's checks."""
from collections import Counter
import json
from math import exp, isclose
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'examples/tools'))
import examples as library

# Only these synthetic studies and workflows may contribute files to the public site.
STUDIES = {
    'oral': ('one-compartment-oral', 'fit'),
    'repeat': ('oral-lag-repeated-dosing', 'simulate'),
    'response': ('indirect-response-type-1', 'simulate'),
    'counts': ('seizure-counts', 'diagnostics'),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def archive(folder, path, meta, command):
    note = [meta['title'], '', 'Run this command in the folder with both synthetic study files.', command, '',
            'From MANTRA examples/models/' + meta['slug'],
            'The model and event data are distributed under the Apache License, Version 2.0.', '']
    if meta['slug'] == 'one-compartment-oral':
        note.extend(['The fit starts at CL = 3 L/h, V = 25 L and Ka = 0.8 per hour.', ''])
    if meta['slug'] == 'seizure-counts':
        # The two count-model references are in the example README in addition to the IPP credit.
        readme = (library.MODELS/meta['slug']/'README.md').read_text()
        note.append(readme.split('## References\n')[1].split('\n## ', 1)[0].strip())
    else:
        for item in meta['references']:
            note.extend([item['citation'], item['role'], ''])
    files = {'README.txt': '\n'.join(note).encode()}
    for p in [folder/'model.json', folder/'events.json', ROOT/'LICENSE', ROOT/'NOTICE']:
        files[p.name] = p.read_bytes()
    with zipfile.ZipFile(path, 'w') as out:
        for name, data in files.items():
            out.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)


def study(key, cli, destination):
    slug, task = STUDIES[key]
    src = library.MODELS / slug
    meta = tomllib.loads((src/'example.toml').read_text())
    require(meta['data']['kind'] == 'synthetic' and
            meta['data']['license'] == 'Same terms as the repository (see LICENSE)'
            and meta['maturity'] == 'runnable' and meta['references'], slug)
    workflow = next(w for w in meta['workflows'] if w['name'] == task)
    args = [s.format(model='model.json', events='events.json', out=task+'.json')
            for s in workflow['args']]
    command = 'mantra ' + ' '.join(args)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in ('events.json', 'model.json'):
            shutil.copyfile(src/name, folder/name)
        for p, value in workflow.get('start', {}).items():
            subprocess.run([cli, 'model', 'set-parameter', 'model.json', p, f'--value={value}'],
                           cwd=folder, check=True, stdout=subprocess.DEVNULL)
        archive(folder, destination / (key+'.zip'), meta, command)
        # Exercise the actual archive a reader downloads.
        work = folder/'run'
        with zipfile.ZipFile(destination / (key+'.zip')) as z:
            z.extractall(work)
        (destination/key).mkdir()
        for name in ('events.json', 'model.json', 'README.txt'):
            shutil.copyfile(work/name, destination/key/name)
        subprocess.run([cli, *args], cwd=work, check=True)
        result = load(work / (task+'.json'))
        expected = load(src/'expected'/(task+'.json'))
        errors = library.compare(expected, library.summarize(workflow, result),
                                 workflow['rtol'], workflow['atol'])
        require(not errors, f'{slug}: {errors[:3]}')
        events = load(work/'events.json')
        if key == 'oral':
            require(workflow['start'] == {'CL': 3, 'V': 25, 'Ka': .8}, 'starting values')
            verify_oral(result, events)
        else:
            rows = result['residuals' if key == 'counts' else 'records']
            require(len(rows) == {'repeat': 608, 'response': 480, 'counts': 120}[key],
                    'result count for '+slug)
            verify_design(key, events)
            require(not result.get('failures') and not result.get('failed_replicates'), slug)
        for name in ('events.json', 'model.json'):
            require((work/name).read_bytes() == (destination/key/name).read_bytes(), name)
        if key == 'oral':
            # The page points the reader at the credited works for the fitted objective.
            credits = subprocess.check_output([cli, 'references', 'LaplaceContinuous'], text=True)
            require('https://doi.org/' in credits, 'method credits for LaplaceContinuous')
        print(f'Checked {slug}: {command}')
        return command, result


def verify_design(key, events):
    units = events['units']
    doses = [r for r in events['records'] if r['kind'] == 'dose']
    samples = [r for r in events['records'] if r['kind'] == 'observation']
    require(units['time'] == ('d' if key == 'counts' else 'h'), key)
    require(units['amount'] == ('ug' if key == 'response' else 'mg'), key)
    if key == 'response':
        require(Counter(r['amount'] for r in doses) == {10000: 8, 100000: 8, 1000000: 8}
                and all(r['administration'] == 'iv' for r in doses), 'IV dose groups')
    elif key == 'repeat':
        require(units['concentration'] == 'mg/L', 'concentration units')
        people = {r['subject'] for r in samples}
        require(len(people) == 16, 'repeated-dose cohort')
        for person in people:
            schedule = [(r['time'], r['amount']) for r in doses if r['subject'] == person]
            require(schedule == [(t, 200) for t in range(0, 73, 12)], 'dose times')
            for r in doses:
                if r['subject'] == person and r['time'] > 0:
                    require(any(s['time'] == r['time'] and s['subject'] == person
                                and s['order'] < r['order'] for s in samples), 'predose order')
    elif key == 'counts':
        require({r['amount'] for r in doses} == {100, 300}
                and all(r['time'] > 14 and r['subject'] != 's01' for r in doses)
                and [r['time'] for r in samples if r['subject']=='s01'] == [7,14,21,28,35],
                'weekly counts')


def verify_oral(fit, events):
    pop = fit['population_evaluation']
    require(fit['converged'] and pop['status'] == 'converged' and
            pop['objective_name'] == 'LaplaceContinuous' and
            pop['total_subjects'] == pop['evaluated_subjects'] == 24 and
            pop['failed_subjects'] == 0 and fit['uncertainty']['qualification']['qualified'], 'oral fit')
    require(events['units'] == dict(amount='mg', concentration='mg/L', time='h'), 'units')
    require(Counter(r['kind'] for r in events['records']) ==
            dict(dose=24, observation=154, censored_observation=14), 'event states')
    for r in events['records']:
        if r['kind'] == 'dose':
            require((r['amount'], r['time'], r['administration']) ==
                    (100, 0, 'extravascular'), 'oral dose')
        if r['kind'] == 'censored_observation':
            require(r['lloq'] == .1, 'quantification limit')
    params = {p['id']: p for p in fit['model']['parameters']}
    require(params['CL']['unit']['symbol'] == 'L/h' and
            f"{params['CL']['value']:.2f}" == '3.95', 'clearance')
    subjects = fit['diagnostics']['subjects']
    require(len(subjects) == 24 and subjects[0]['subject'] == 's01', 'subject count')
    cl = next(x['value'] for x in subjects[0]['individual_parameters'] if x['name'] == 'CL_i')
    require(round(cl, 2) == 2.99, 'individual clearance')


def profiles(fit):
    """Sample the library's closed form. Cross-check it at every reported IPRED."""
    diagnostics = fit['diagnostics']
    for person in diagnostics['subjects']:
        subject = person['subject']
        p = {v['name']: v['value'] for v in person['individual_parameters']}
        v, ka = p['V_i'], p['Ka_i']
        k = p['CL_i']/v

        def prediction(t):
            return 100*ka/(v*(ka-k)) * (exp(-k*t)-exp(-ka*t))

        rows = [r for r in diagnostics['residuals'] if r['subject'] == subject]
        require([r['time'] for r in rows] == [.5, 1, 2, 4, 8, 12, 24], subject)
        for row in rows:
            require(isclose(prediction(row['time']), row['ipred'], rel_tol=1e-8),
                    f'Individual prediction for {subject}')
        yield subject, rows, [prediction(i/8) for i in range(193)]
