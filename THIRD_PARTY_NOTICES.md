# Third-party notices

## ucum-units (MIT)

MANTRA depends on the `ucum-units` crate (MIT) for UCUM unit parsing, dimensions and scale.
The crate is used only behind `mantra_types::units::UnitEngine`.

`ucum-units` builds its atom and prefix tables at build time from `ucum-essence.xml`:

> The Unified Code for Units of Measure (UCUM) is copyright (c) 1999-2024, Regenstrief
> Institute, Inc. and the UCUM Organization. All rights reserved. Licensed under the UCUM
> License, Version 1.1 (<https://unitsofmeasure.org/license>). Distributed "AS IS" without
> warranties or conditions of any kind.

This product is not affiliated with, sponsored by, or endorsed by the Regenstrief Institute or
the UCUM Organization. Whether compiled tables derived from the UCUM essence file are a derivative
work under that licence has not been reviewed by counsel; that review is open before public binary
distribution (issue #71).
