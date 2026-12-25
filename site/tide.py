"""Draw the decorative Tide field. No study coordinates are used in this artwork."""
from math import exp
from random import Random


def tide():
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 564" preserveAspectRatio="none">
    <defs>
      <radialGradient id="ocean">
        <stop stop-color="#1c888e" stop-opacity=".31"/>
        <stop offset="1" stop-color="#124259" stop-opacity="0"/>
      </radialGradient>
      <radialGradient id="bloom">
        <stop stop-color="#fff3cd" stop-opacity=".62"/>
        <stop offset=".17" stop-color="#ffc977" stop-opacity=".34"/>
        <stop offset=".52" stop-color="#ffbb68" stop-opacity=".12"/>
        <stop offset="1" stop-color="#ffa656" stop-opacity="0"/>
      </radialGradient>
      <radialGradient id="reflection">
        <stop stop-color="#fffce0"/>
        <stop offset=".24" stop-color="#ffe5a2" stop-opacity=".98"/>
        <stop offset=".53" stop-color="#ffc56e" stop-opacity=".8"/>
        <stop offset=".8" stop-color="#ffbb63" stop-opacity=".26"/>
        <stop offset="1" stop-color="#ffc26b" stop-opacity="0"/>
      </radialGradient>
      <radialGradient id="pearl">
        <stop stop-color="#fff9da"/>
        <stop offset=".20" stop-color="#ffda97" stop-opacity=".75"/>
        <stop offset=".50" stop-color="#ffbb60" stop-opacity=".3"/>
        <stop offset="1" stop-color="#ffc87b" stop-opacity="0"/>
      </radialGradient>
      <linearGradient id="sea" gradientUnits="userSpaceOnUse" x1="0" x2="1440">
        <stop stop-color="#66b5c9" stop-opacity=".32"/>
        <stop offset=".22" stop-color="#55b7d0" stop-opacity=".14"/>
        <stop offset=".51" stop-color="#5bbdc3" stop-opacity=".66"/>
        <stop offset=".70" stop-color="#a4fbe7"/>
        <stop offset=".86" stop-color="#7cdacc" stop-opacity=".81"/>
        <stop offset="1" stop-color="#509ec8" stop-opacity=".73"/>
      </linearGradient>
      <linearGradient id="deep" gradientUnits="userSpaceOnUse" x1="350" x2="1440">
        <stop stop-color="#19688c" stop-opacity=".05"/>
        <stop offset=".5" stop-color="#3b9ccb"/>
        <stop offset="1" stop-color="#82e2d3" stop-opacity=".78"/>
      </linearGradient>
      <filter id="fog" x="-25%" y="-100%" width="150%" height="300%">
        <feGaussianBlur stdDeviation="9"/>
      </filter>
    </defs>
    <ellipse fill="url(#ocean)" cx="1090" cy="310" rx="615" ry="390"/>''']
    rng = Random(310)
    for _ in range(630):
        x, y = rng.uniform(500, 1440), rng.uniform(0, 564)
        r = .25 + rng.random()**4 * 1.04
        opacity = min(1, (x-500)/370, y/90) * rng.uniform(.09, .58)
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="#abefeb" opacity="{opacity:.2f}"/>')

    def crest(u):
        return (f'M-10 {416+205*u:.1f} C300 {461+254*u:.1f} 515 {621-195*u:.1f} '
                f'790 {347+88*u:.1f} S1080 {1+460*u:.1f} 1450 {211+106*u:.1f}')

    parts.append('<g fill="none" stroke-linecap="round">')
    for j in range(38):
        u = j/37
        d = (f'M330 615 C740 {612-120*u:.1f} 813 {35+265*u:.1f} 1130 {227+208*u:.1f}'
             f'S1390 {342-198*u:.1f} 1530 {245-116*u:.1f}')
        parts.append(f'<path d="{d}" stroke="url(#deep)" opacity="{.18+.21*u:.2f}" stroke-width=".85"/>')
    parts.append(f'<path d="{crest(.23)}" stroke="url(#sea)" stroke-width="20" filter="url(#fog)" opacity=".25"/>')
    for j in range(74):
        u = j/73
        a = .2 + .67 * exp_falloff(u, .23, .13) + .14*exp_falloff(u, .77, .25)
        parts.append(f'<path d="{crest(u)}" stroke="url(#sea)" opacity="{a:.2f}" stroke-width="{.68+a*.52:.2f}"/>')
    for j in range(29):
        u = j/28
        d = (f'M200 {600+96*u:.1f} C806 {413+322*u:.1f} 834 {250-132*u:.1f} '
             f'1160 {373+105*u:.1f} S1460 {389-215*u:.1f} 1640 180')
        parts.append(f'<path d="{d}" stroke="url(#deep)" opacity="{.46-.35*u:.2f}" stroke-width=".95"/>')
    # Reuse the surface coordinates. The moving reflection is clipped to the
    # individual lines, with the most light on the lane under the point.
    lanes = []
    for j in range(41):
        distance = j - 17
        opacity = exp_falloff(distance, 1.5, 12)
        width = 1.25 + 1.0*exp_falloff(distance, 0, 7)
        lanes.append(f'<path d="{crest(j/73)}" opacity="{opacity:.3f}" stroke-width="{width:.2f}"/>')
    path = crest(17/73)
    parts.append(f'<path id="track" d="{path}" stroke="url(#sea)" stroke-width="2"/>')
    parts.append(f'''</g>
    <mask id="lit-surface" maskUnits="userSpaceOnUse" x="0" y="0" width="1440" height="564">
      <g fill="none" stroke="white">{''.join(lanes)}</g>
    </mask>
    <style>
      .bead {{offset-path:path('{path}'); offset-distance:74%;offset-rotate:auto;offset-anchor:0 0}}
    </style>
    <g class="bead">
      <ellipse rx="232" ry="124" fill="url(#bloom)"/>
    </g>
    <g mask="url(#lit-surface)">
      <g class="bead">
        <ellipse rx="265" ry="137" fill="url(#reflection)"/>
        <ellipse cx="-76" cy="16" rx="236" ry="83" fill="url(#reflection)" opacity=".42"/>
      </g>
    </g>
    <g class="bead">
      <ellipse rx="92" ry="10" fill="url(#bloom)"/>
      <circle r="48" fill="url(#pearl)"/>
      <circle r="10" fill="#ffcf79"/>
      <circle r="7" fill="#fffceb"/>
    </g>
    </svg>''')
    return ''.join(parts)


def exp_falloff(x, center, width):
    return exp(-((x-center)/width)**2)
