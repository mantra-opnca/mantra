# MANTRA website

Every page carries the development warning above any installation guidance, and the build fails without it. The four pages for [mantra.tools](https://mantra.tools/) introduce the command line program. The [book](https://book.mantra.tools/) publishes independently. See [issue 310](https://github.com/mantra-opnca/mantra/issues/310) for the scope.

## Local build

Use Python 3.12, Quarto (tested with 1.10.18) and a MANTRA CLI from the same source revision. The build uses the Python standard library and Quarto's Pandoc. No R package, private submodules, browser dependencies or frontend package manager are required.

From the repository root, with an existing CLI:

```sh
python3 site/build.py --mantra target/release/mantra
python3 -m http.server 4310 --bind 127.0.0.1 --directory site/_site
```

Open <http://127.0.0.1:4310/>. Rebuild and reload after edits. The CLI may also be installed on PATH. In that case omit `--mantra`. To build the CLI without installing it, use `cargo build --release --locked -p mantra-cli`.

Add `--online` to check the public book chapters, section anchors, draft labels, review index and PDF. The default build works offline with the tools installed. If the system Python on macOS lacks a CA bundle, use a Python installation with a trust store or set `SSL_CERT_FILE=/etc/ssl/cert.pem` for the online check.

## Editing and evidence

- Edit prose in `pages/*.qmd`. The HTML template, local Inter font, CSS, and progressive enhancement script are independent of book navigation. The logo matches the MANTRA organization artwork. The Inter license is in `assets/OFL-Inter.txt`.
- The build takes commands, inputs, references and regression tolerances from four explicit workflows in [the model library](../examples/README.md). Each ZIP is unpacked and run in a fresh directory. The individual JSON downloads come from that same archive. Full run reports stay in the temporary directory.
- The oral example applies the starting values declared in the fit workflow with `mantra model set-parameter`. The plot samples the [one-compartment absorption equation](../examples/models/one-compartment-oral/README.md) at the fitted individual parameters and checks the predictions against every reported IPRED. Triangles identify censored values at the reporting limit. The other plots use the results of the [repeated dose](../examples/models/oral-lag-repeated-dosing/README.md), [indirect response](../examples/models/indirect-response-type-1/README.md) and [count](../examples/models/seizure-counts/README.md) workflows.
- These checks establish example reproducibility. Scientific validation is documented separately in [the evidence index](../validation/README.md). Changes to reference results belong in the model library after scientific review.
- The field in `tide.py` is decorative. Each page has an inline SVG so the light moves on navigation even if the browser caches the cover artwork. Reduced motion displays the settled reflection.

## Publishing boundary

Only `site/_site/` is a Pages artifact. The build stages an explicit list of assets, the rendered pages and the study files. A failed check leaves the preceding build intact. Keep generated files out of Git.

[`.github/workflows/site.yml`](../.github/workflows/site.yml) builds the CLI from the checked-out revision and then the site with `--online`, on pull requests and on pushes to `main` that touch the site, the examples or the code. Only a run on `main` uploads and deploys the artifact, so a failed build leaves the published site in place. Only the deploy job holds Pages permissions. No submodule is fetched.

Settings the workflow cannot make, once for the repository:

1. Under **Settings, Pages**, set the source to **GitHub Actions** and the custom domain to `mantra.tools`. A `CNAME` file has no effect with this source. The book keeps its own domain.
2. At the DNS host, point the apex `mantra.tools` at GitHub Pages: `A` records 185.199.108.153, 185.199.109.153, 185.199.110.153 and 185.199.111.153, and `AAAA` records 2606:50c0:8000::153, 2606:50c0:8001::153, 2606:50c0:8002::153 and 2606:50c0:8003::153. Add `www` as a `CNAME` for `mantra-opnca.github.io` if wanted. Keep the records unproxied until the certificate is issued.
3. Enable **Enforce HTTPS** once the certificate is issued.

After the first release and deployment, check signed out: the repository and `releases/latest` URLs, each file name on the installation page, the `SHA256SUMS` commands, the macOS Gatekeeper steps with a browser download, `mantra --version`, the quick start and the book links. The online check covers book links only.
