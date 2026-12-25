# MANTRA website

The four pages for [mantra.tools](https://mantra.tools/) introduce the command line program. The [book](https://book.mantra.tools/) publishes independently. See [issue 310](https://github.com/jprybylski/mantra/issues/310) for the scope.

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

For a GitHub Actions deployment, run the locked CLI build and the site build with `--online` from a clean checkout. The public launch copy targets `mantra-opnca/mantra` and `releases/latest`. Before publishing, check those URLs without a GitHub session and verify the filenames, architecture labels and unpacking instructions against the actual release assets. The online book check excludes those launch URLs. Limit publication to the verified default-branch artifact and grant Pages deployment permissions only to the deploy job. Configure the apex domain separately from the book. No workflow or deployment credentials are included here.
