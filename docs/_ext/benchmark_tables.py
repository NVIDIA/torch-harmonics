# SPDX-FileCopyrightText: Copyright (c) 2026 The torch-harmonics Authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Tables of the reference benchmark results, read from ``benchmarks/reference_results.csv`` at build time.

The ``benchmark-results`` directive renders the rows of one or more operations as a table: the
configuration encoded in each benchmark name split into short columns (grid, batch, channels,
cutoff, dtype, variant), followed by the forward and backward time on every architecture that
has the row. A benchmark name this module cannot parse is a build warning, so a new naming
scheme fails the strict docs build instead of rendering a garbled row.

Usage, in MyST::

    ```{benchmark-results}
    ---
    operations: sht
    device: cuda
    ---
    ```

``operations`` takes a comma-separated list of ``sht``, ``isht``, ``disco``, ``disco_prod``,
``attn`` and ``nattn``; with more than one, the table gets an operation column. ``grids``
optionally keeps the rows on the given grids, by their token in the benchmark name (``1deg``,
``hdeg``, ``h1deg``, ``hpx128``, ...). ``device`` is ``cuda`` (the default) or ``cpu``.
"""

import csv
import os
import re
from collections import defaultdict

from docutils import nodes
from docutils.parsers.rst import Directive, directives
from sphinx.util import logging

logger = logging.getLogger(__name__)

#: name prefix -> (operation key, label)
_OPERATIONS = {
    "sht_fwd_bwd_": ("sht", "SHT"),
    "isht_fwd_bwd_": ("isht", "Inverse SHT"),
    "disco_s2_opt_": ("disco", "DISCO"),
    "disco_s2_prod_": ("disco_prod", "DISCO (production)"),
    "attn_s2_global_": ("attn", "Global attention"),
    "nattn_s2_opt_": ("nattn", "Neighborhood attention"),
}

_GRIDS = {
    "1deg": "1°",
    "hdeg": "0.5°",
    "qdeg": "0.25°",
    "qhdeg": "0.25° → 0.5°",
    "h1deg": "0.5° → 1°",
    "1hdeg": "1° → 0.5°",
    "hpx128": "HEALPix 128",
    "hpx256": "HEALPix 256",
}

_DTYPES = {"float32": "fp32", "float64": "fp64", "float16": "fp16", "fp16": "fp16", "bfloat16": "bf16"}

#: the variant suffixes, outermost first, with their label
_SUFFIXES = (("compiled", "compiled"), ("fused", "fused"), ("fft", "FFT"), ("hankel", "Hankel"))

#: the order of the architecture columns; anything else follows alphabetically
_ARCH_ORDER = ("H100", "GB200", "GB300")

#: the columns a row may fill, in display order, with their header
_COLUMNS = (
    ("operation", "Operation"),
    ("layer", "Layer"),
    ("grid", "Grid"),
    ("batch", "Batch"),
    ("channels", "Channels"),
    ("groups", "Groups"),
    ("heads", "Heads"),
    ("cutoff", "Cutoff"),
    ("dtype", "dtype"),
    ("variant", "Variant"),
)


def _short_arch(arch):
    """``NVIDIA H100 80GB HBM3`` -> ``H100``; CPU names lose only their vendor."""
    if arch.startswith("NVIDIA "):
        return arch[len("NVIDIA ") :].split()[0]
    return arch.replace("Intel ", "")


def _arch_key(arch):
    return (_ARCH_ORDER.index(arch), "") if arch in _ARCH_ORDER else (len(_ARCH_ORDER), arch)


def parse_name(name):
    """
    The configuration a benchmark name encodes, as a dict of display strings, or None if it does not parse.

    The keys are those of ``_COLUMNS`` plus ``op`` (the operation key), ``device`` and ``base``, the
    name without its variant suffixes, which orders the rows.
    """
    rest = name
    variant = []
    for suffix, label in _SUFFIXES:
        if rest.endswith("_" + suffix):
            rest = rest[: -len(suffix) - 1]
            variant.append(label)
    variant.reverse()

    m = re.fullmatch(r"(.*)_(float32|float64|float16|fp16|bfloat16)_(cuda|cpu)", rest)
    if m is None:
        return None
    body, dtype, device = m.groups()

    for prefix, (op, label) in _OPERATIONS.items():
        if body.startswith(prefix):
            break
    else:
        return None
    tokens = body[len(prefix) :].split("_")

    row = {"op": op, "operation": label, "device": device, "dtype": _DTYPES[dtype], "variant": " · ".join(variant) or "eager", "base": rest}
    if op == "disco_prod":
        # the layer name runs up to the grid or, without one, the batch token
        i = next((i for i, t in enumerate(tokens) if t in _GRIDS or re.fullmatch(r"b\d+", t)), None)
        if not i:
            return None
        row["layer"] = " ".join(tokens[:i])
        tokens = tokens[i:]

    out_ch = iterations = None
    for t in tokens:
        if t in _GRIDS:
            row["grid"] = _GRIDS[t]
            row["grid_key"] = t
        elif t == "iter3":
            iterations = "3 iterations"
        elif m := re.fullmatch(r"([bcogh])(\d+)", t):
            key = {"b": "batch", "c": "channels", "g": "groups", "h": "heads"}.get(m[1])
            if m[1] == "o":
                out_ch = m[2]
            else:
                row[key] = m[2]
        elif m := re.fullmatch(r"tc(\d+)", t):
            row["cutoff"] = f"0.{m[1][1:]}"
        else:
            return None
    if iterations is not None:
        # the Jacobi iterations of the HEALPix analysis, kept with the grid rather than in a column of their own
        row["grid"] = f"{row.get('grid', '?')}, {iterations}"
    if out_ch is not None:
        row["channels"] = f"{row.get('channels', '?')} → {out_ch}"
    return row


def _fmt(value):
    """Milliseconds, to about three significant digits; a dash where there is no value."""
    if value in ("", None):
        return "–"
    v = float(value)
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    if v >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def _entry(text, classes=(), morecols=0, morerows=0):
    entry = nodes.entry(classes=list(classes))
    if morecols:
        entry["morecols"] = morecols
    if morerows:
        entry["morerows"] = morerows
    entry += nodes.paragraph(text=text)
    return entry


class BenchmarkResults(Directive):
    has_content = False
    option_spec = {
        "operations": directives.unchanged_required,
        "grids": directives.unchanged,
        "device": lambda arg: directives.choice(arg, ("cuda", "cpu")),
    }

    def run(self):
        env = self.state.document.settings.env
        path = os.path.normpath(os.path.join(env.app.confdir, env.config.benchmark_results_csv))
        env.note_dependency(path)

        operations = [op.strip() for op in self.options.get("operations", "").split(",") if op.strip()]
        known = {op for op, _ in _OPERATIONS.values()}
        if not operations or set(operations) - known:
            raise self.error(f"benchmark-results: :operations: takes a comma-separated list of {', '.join(sorted(known))}")
        device = self.options.get("device", "cuda")
        grids = [g.strip() for g in self.options.get("grids", "").split(",") if g.strip()]
        if set(grids) - set(_GRIDS):
            raise self.error(f"benchmark-results: :grids: takes a comma-separated list of {', '.join(_GRIDS)}")

        with open(path, newline="") as f:
            records = list(csv.DictReader(f))

        # one row per benchmark name, one pair of columns per architecture
        rows, times, archs, order = {}, defaultdict(dict), set(), {}
        for line, rec in enumerate(records):
            parsed = parse_name(rec["name"])
            if parsed is None:
                logger.warning(f"benchmark-results: cannot parse the benchmark name {rec['name']!r} in {path}", location=(env.docname, self.lineno))
                continue
            if parsed["op"] not in operations or parsed["device"] != device:
                continue
            if grids and parsed.get("grid_key") not in grids:
                continue
            arch = _short_arch(rec["architecture"])
            rows[rec["name"]] = parsed
            times[rec["name"]][arch] = (rec["fwd_ms"], rec["bwd_ms"])
            archs.add(arch)
            order.setdefault(parsed["base"], line)
        if not rows:
            logger.warning(f"benchmark-results: no rows for {', '.join(operations)} on {device} in {path}", location=(env.docname, self.lineno))
            return []

        archs = sorted(archs, key=_arch_key)
        # the operation and the grid get a column only where the table holds more than one;
        # otherwise the heading above the table names them
        columns = [
            (key, header) for key, header in _COLUMNS if (key != "operation" or len(operations) > 1) and (key != "grid" or len(grids) != 1) and any(key in r for r in rows.values())
        ]
        variant_rank = {v: i for i, v in enumerate(["eager", "fused", "FFT", "FFT · fused", "Hankel", "Hankel · fused"])}

        def sort_key(name):
            r = rows[name]
            compiled = r["variant"].endswith("compiled")
            plain = r["variant"].removesuffix(" · compiled").removesuffix("compiled") or "eager"
            return (operations.index(r["op"]), order[r["base"]], compiled, variant_rank.get(plain, len(variant_rank)), name)

        table = nodes.table(classes=["benchmark-results"])
        tgroup = nodes.tgroup(cols=len(columns) + 2 * len(archs))
        table += tgroup
        for _ in range(len(columns) + 2 * len(archs)):
            tgroup += nodes.colspec(colwidth=1)

        thead = nodes.thead()
        tgroup += thead
        top, sub = nodes.row(), nodes.row()
        for _, header in columns:
            top += _entry(header, morerows=1)
        for arch in archs:
            top += _entry(arch, classes=["bm-arch"], morecols=1)
            sub += _entry("fwd ms", classes=["bm-num"])
            sub += _entry("bwd ms", classes=["bm-num"])
        thead += top
        thead += sub

        tbody = nodes.tbody()
        tgroup += tbody
        for name in sorted(rows, key=sort_key):
            r = rows[name]
            row = nodes.row()
            for key, _ in columns:
                row += _entry(r.get(key, ""))
            for arch in archs:
                fwd, bwd = times[name].get(arch, ("", ""))
                row += _entry(_fmt(fwd), classes=["bm-num"])
                row += _entry(_fmt(bwd), classes=["bm-num"])
            tbody += row
        return [table]


def setup(app):
    app.add_config_value("benchmark_results_csv", os.path.join("..", "benchmarks", "reference_results.csv"), "env")
    app.add_directive("benchmark-results", BenchmarkResults)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
