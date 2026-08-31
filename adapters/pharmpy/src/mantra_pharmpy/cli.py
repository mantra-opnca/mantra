from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adapter import export_envelope, import_envelope


def main() -> None:
    parser = argparse.ArgumentParser(prog="mantra-pharmpy")
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export-envelope")
    export.add_argument("model", type=Path)
    export.add_argument("output", type=Path)
    import_parser = subparsers.add_parser("import-envelope")
    import_parser.add_argument("envelope", type=Path)
    import_parser.add_argument("model_output", type=Path)
    import_parser.add_argument("certificate_output", type=Path)
    args = parser.parse_args()

    if args.command == "export-envelope":
        package = json.loads(args.model.read_text())
        args.output.write_text(json.dumps(export_envelope(package), indent=2) + "\n")
    else:
        envelope = json.loads(args.envelope.read_text())
        package, certificate = import_envelope(envelope)
        args.model_output.write_text(json.dumps(package, indent=2) + "\n")
        args.certificate_output.write_text(json.dumps(certificate, indent=2) + "\n")


if __name__ == "__main__":
    main()

