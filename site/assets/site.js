// Inline SVG gets a fresh timeline on navigation. Restart it on back/forward cache restores too.
window.addEventListener('pageshow', event => {
  if (event.persisted) {
    for (const animation of document.querySelector('.field').getAnimations({subtree: true})) {
      animation.currentTime = 0;
      animation.play();
    }
  }
});

const root = document.documentElement;
const theme = document.querySelector('.theme');
const os = matchMedia('(prefers-color-scheme: dark)');
const paths = {
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 1v2m0 18v2M1 12h2m18 0h2M4 4l1.5 1.5m13 13L20 20M4 20l1.5-1.5m13-13L20 4"/>',
  moon: '<path d="M21 14.2A9.4 9.4 0 0 1 9.8 3 9.4 9.4 0 1 0 21 14.2Z"/>',
  copy: '<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M15 5V4a1 1 0 0 0-1-1H5a2 2 0 0 0-2 2v9a1 1 0 0 0 1 1h1"/>',
  done: '<path d="m4 12 5 5L20 6"/>',
};
function icon(key) {
  return '<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" fill="none">' + paths[key] + '</svg>';
}
function updateTheme() {
  const current = root.dataset.theme || (os.matches ? 'dark' : 'light');
  const next = current === 'light' ? 'dark' : 'light';
  theme.innerHTML = icon(next === 'dark' ? 'moon' : 'sun');
  theme.title = 'Switch to ' + next + ' mode';
  theme.setAttribute('aria-label', theme.title);
  theme.onclick = () => {
    root.dataset.theme = next;
    try { localStorage.setItem('mantra-theme', next); } catch {}
    updateTheme();
  };
}
updateTheme();
theme.hidden = false;
os.addEventListener('change', updateTheme);

const menu = document.querySelector('.menu');
const nav = document.querySelector('#nav');
menu.hidden = false;
function toggle(open) {
  nav.classList.toggle('open', open);
  menu.setAttribute('aria-expanded', String(open));
  menu.setAttribute('aria-label', open ? 'Close navigation' : 'Open navigation');
}
menu.onclick = () => toggle(!nav.classList.contains('open'));
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && nav.classList.contains('open')) {
    toggle(false);
    menu.focus();
  }
});
document.addEventListener('click', e => {
  if (!e.target.closest('header')) toggle(false);
});
document.addEventListener('focusin', e => {
  if (!e.target.closest('header')) toggle(false);
});

for (const chart of document.querySelectorAll('.chart')) {
  const select = chart.querySelector('select');
  const profiles = chart.querySelectorAll('.profile');
  const refresh = () => {
    const expanded = chart.querySelector('.profile:not([hidden]) details').open;
    profiles.forEach((profile, i) => {
      profile.hidden = i !== select.selectedIndex;
      profile.querySelector('details').open = expanded;
    });
  };
  select.addEventListener('change', refresh);
  select.parentNode.hidden = false;
  refresh();
}

// Resolve the same relative file links in a loopback preview and on Pages.
for (const code of document.querySelectorAll('.pull pre code')) {
  code.textContent = code.textContent.replaceAll('https://mantra.tools/', new URL('./', document.baseURI).href);
}

for (const code of document.querySelectorAll('pre.command code, pre.sh code, pre.powershell code')) {
  const pre = code.parentElement;
  pre.classList.add('command');
  const button = document.createElement('button');
  button.className = 'icon copy';
  button.innerHTML = icon('copy');
  button.title = 'Copy command';
  button.setAttribute('aria-label', button.title);
  const status = document.createElement('span');
  status.className = 'feedback';
  status.setAttribute('role', 'status');
  let timer;
  button.onclick = async () => {
    clearTimeout(timer);
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.innerHTML = icon('done');
      status.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = 'Selected for manual copy';
    }
    timer = setTimeout(() => {
      status.textContent = '';
      button.innerHTML = icon('copy');
    }, 2100);
  };
  pre.append(button, status);
}
