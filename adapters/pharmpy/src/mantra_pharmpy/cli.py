from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adapter import (
    compute_prediction_fingerprint,
    export_envelope,
    from_pharmpy,
    import_envelope,
    to_pharmpy,
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="mantra-pharmpy")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # export-envelope
    export_env = subparsers.add_parser("export-envelope")
    export_env.add_argument("model", type=Path)
    export_env.add_argument("output", type=Path)

    # import-envelope
    import_env = subparsers.add_parser("import-envelope")
    import_env.add_argument("envelope", type=Path)
    import_env.add_argument("model_output", type=Path)
    import_env.add_argument("certificate_output", type=Path)

    # export-model
    export_mod = subparsers.add_parser("export-model")
    export_mod.add_argument("model", type=Path, help="MANTRA model JSON file")
    export_mod.add_argument("output", type=Path, help="Target PharmPy model output file (e.g. .mod)")
    export_mod.add_argument("--certificate", type=Path, default=None, help="Optional certificate output JSON")
    export_mod.add_argument(
        "--held-request",
        type=Path,
        default=None,
        help="Optional companion mantra.held-parameter-request/v1alpha1 document (issue #199): "
        "held scalar parameters are mapped to PharmPy Parameter(fix=True)",
    )

    # import-model
    import_mod = subparsers.add_parser("import-model")
    import_mod.add_argument("model", type=Path, help="PharmPy model file (e.g. .mod)")
    import_mod.add_argument("output", type=Path, help="Target MANTRA model JSON file")
    import_mod.add_argument("--certificate", type=Path, default=None, help="Optional certificate output JSON")
    import_mod.add_argument(
        "--held-request-output",
        type=Path,
        default=None,
        help="Optional output path for a companion mantra.held-parameter-request/v1alpha1 "
        "document (issue #199), written only when the source PharmPy model has a fixed "
        "parameter; defaults to <output> with a .held-request.json suffix",
    )

    # fingerprint
    fp_parser = subparsers.add_parser("fingerprint")
    fp_parser.add_argument("model", type=Path, help="MANTRA model JSON file")
    fp_parser.add_argument("--dose", type=float, default=100.0, help="Administered dose amount")
    fp_parser.add_argument(
        "--times",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0],
        help="Observation times",
    )

    args = parser.parse_args()

    if args.command == "export-envelope":
        package = json.loads(args.model.read_text())
        args.output.write_bytes((json.dumps(export_envelope(package), indent=2) + "\n").encode())

    elif args.command == "import-envelope":
        envelope = json.loads(args.envelope.read_text())
        package, certificate = import_envelope(envelope)
        args.model_output.write_bytes((json.dumps(package, indent=2) + "\n").encode())
        args.certificate_output.write_bytes((json.dumps(certificate, indent=2) + "\n").encode())

    elif args.command == "export-model":
        import pharmpy.modeling as pm

        package = json.loads(args.model.read_text())
        held_request = (
            json.loads(args.held_request.read_text()) if args.held_request else None
        )
        model, cert = to_pharmpy(package, held_request=held_request)
        pm.write_model(model, args.output)
        if args.certificate:
            args.certificate.write_bytes((json.dumps(cert, indent=2) + "\n").encode())

    elif args.command == "import-model":
        import pharmpy.modeling as pm

        model = pm.read_model(args.model)
        package, cert = from_pharmpy(model)
        args.output.write_bytes((json.dumps(package, indent=2) + "\n").encode())
        if args.certificate:
            args.certificate.write_bytes((json.dumps(cert, indent=2) + "\n").encode())
        # Issue #199: a fixed PharmPy parameter has no representation in the MANTRA package
        # itself (holding is a sidecar analysis-request artifact) — write the companion document
        # `from_pharmpy` derived, so the hold isn't silently dropped on import.
        held_request = cert.get("held_parameter_request")
        if held_request is not None:
            held_output = args.held_request_output or args.output.with_suffix(
                ".held-request.json"
            )
            held_output.write_bytes((json.dumps(held_request, indent=2) + "\n").encode())

    elif args.command == "fingerprint":
        package = json.loads(args.model.read_text())
        model, _ = to_pharmpy(package)
        fp = compute_prediction_fingerprint(model, times=args.times, dose=args.dose)
        print(json.dumps(fp, indent=2))


if __name__ == "__main__":
    main()
