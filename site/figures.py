"""Standalone SVG figures from the checked CLI reports, with textual alternatives."""
from math import ceil
from studies import profiles, require


def profile(fit):
    plots, options = [], []
    for i, (subject, rows, curve) in enumerate(profiles(fit)):
        options.append(f'<option value="{i}">{subject.upper()}</option>')
        top = ceil(max(curve + [r['observation'] or 0 for r in rows]))
        def x(t):
            return 28 + 522*t/24
        def y(c):
            return 222 - 206*c/top
        svg = []
        for j in range(top+1):
            svg.append(f'<path class="grid" d="M28 {y(j)}H550"/>'
                       f'<text x="14" y="{y(j)+5}" text-anchor="end">{j}</text>')
        for hour in range(0, 25, 4):
            svg.append(f'<text x="{x(hour)}" y="247">{hour}</text>')
        xy = ' '.join(f'{x(j/8):.1f},{y(c):.2f}' for j, c in enumerate(curve))
        svg.append(f'<polyline class="fit" points="{xy}"/>')
        data = []
        for r in rows:
            t = r['time']
            if r['record_state'] == 'censored':
                value = '&lt;0.10'
                svg.append(f'<path class="obs" d="M{x(t)-6} {y(.1)-4}h12l-6 10Z"/>')
            else:
                value = "{:.2f}".format(r['observation'])
                svg.append(f'<circle class="obs" cx="{x(t)}" cy="{y(r["observation"])}" r="5.7"/>')
            data.append(f'<tr><td>{t:g}</td><td>{value}</td><td>{r["ipred"]:.2f}</td></tr>')
        below = any(r['record_state'] == 'censored' for r in rows)
        note = '<span class="limit">Below limit (0.1 mg/L)</span>' if below else ''
        hidden = 'hidden' if i else ''
        plots.append(f"""
        <div class="profile" {hidden}>
          <svg viewBox="0 0 568 257" role="img" aria-label="Fitted concentrations and synthetic samples for {subject} over 24 hours. Values follow in the table.">
            {''.join(svg)}
          </svg>
          <div class="xlabel">Time after dose (h)</div>
          <div class="legend"><span class="observed">Observed</span><span class="fitted">Individual fit</span>{note}</div>
          <details><summary>Sample values for {subject.upper()}</summary>
          <table><thead><tr><th>Time (h)</th><th>Observed (mg/L)</th><th>Fit (mg/L)</th></tr></thead>
          <tbody>{''.join(data)}</tbody></table></details>
        </div>""")
    return f"""
    <figure class="chart">
      <div class="chart-head"><span>Concentration (mg/L)</span>
      <label hidden>Participant <select>{''.join(options)}</select></label></div>
      {''.join(plots)}
    </figure>"""


def illustration(key, report):
    rows = [r for r in report.get('records', report.get('residuals'))
            if r['subject'] == 's01' and not r.get('replicate')]
    if key == 'repeat':
        rows = [r for r in rows if r['time'] in range(12, 73, 12)]
        title, unit = 'Predose concentration (mg/L)', 'h'
        require([round(rows[i]['prediction'], 2) for i in (0, -1)] == [2.94, 6.49],
                'repeated doses')
    elif key == 'response':
        rows = [r for r in rows if r['endpoint'] == 'RESPONSE']
        title, unit = 'Predicted response (arbitrary units)', 'h'
        require(min(rows, key=lambda r: r['prediction'])['time'] == 8, 'response')
    else:
        title, unit = 'Observed seizures per week', 'd'
        require(rows[0]['observation'] == 3 and round(rows[0]['ipred'], 2) == 3.61
                and round(rows[0]['pred'], 1) == 10.5, 'counts')
    values = [(r['time'], r.get('prediction', r.get('observation'))) for r in rows]
    high = ceil(max(c for _, c in values))
    def x(t):
        return 36 + 598*(t-values[0][0])/(values[-1][0]-values[0][0])
    def y(c):
        return 158 - 138*c/high
    svg = [f'<path class="grid" d="M36 {y(c)}H634"/><text x="12" y="{y(c)+5}">{c:g}</text>'
           for c in (0, high/2, high)]
    if key == 'response':
        xy = ' '.join(f'{x(t):.1f},{y(c):.1f}' for t, c in values)
        svg.append(f'<polyline class="guide" points="{xy}"/>')
    for t,c in values:
        if key != 'response':
            svg.append(f'<path class="stem" d="M{x(t)} 158V{y(c)}"/>')
        if key != 'response' or t in (0, 8, 18, 24, 36, 48, 72):
            svg.append(f'<text x="{x(t)}" y="183">{t:g}</text>')
        svg.append(f'<circle class="obs" cx="{x(t)}" cy="{y(c)}" r="5"/>')
    alt = ', '.join(f'{t:g} {unit}: {c:.2f}' for t, c in values)
    return f"""<figure class="mini"><figcaption>{title} · S01</figcaption>
        <svg role="img" aria-label="{alt}" viewBox="0 0 666 196">{''.join(svg)}</svg>
        <div class="xlabel">Time ({unit})</div></figure>"""
