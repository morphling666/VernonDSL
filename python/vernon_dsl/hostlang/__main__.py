"""`python -m vernon_dsl.hostlang compile SOURCE... [--entry NAME ...] [...]`: writes a Host object, header, and
reflection; without `--entry`, of every `@host` function and class the listed modules define, in one table.

`python -m vernon_dsl.hostlang check SOURCE... [--entry NAME ...] [--deny-warnings]`: runs type, ownership, effect,
reflection, and lint checks without invoking LLVM.

`python -m vernon_dsl.hostlang include-dir` prints the directory of `vernon_host/reflect.h`, for build systems.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..diagnostics import CompileError


def _run_check(arguments: argparse.Namespace) -> int:
    from .check import check_host

    try:
        report = check_host(arguments.source, arguments.entry)
    except (CompileError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    for warning in report.warnings:
        print(warning.format(), file=sys.stderr)
    if not arguments.quiet:
        fn_count = sum(len(program.exports) for program in report.programs)
        cls_count = sum(len(program.classes) for program in report.programs)
        warn_suffix = f", {len(report.warnings)} warning(s)" if report.warnings else ""
        print(
            f"ok: {len(report.programs)} module(s), {fn_count} export(s), "
            f"{cls_count} class(es){warn_suffix} in {report.elapsed_ms:.1f} ms"
        )
    if arguments.deny_warnings and report.warnings:
        return 1
    return 0


def check_main(argv: list[str] | None = None) -> int:
    """Entry point for `vernon-host-check`."""

    parser = argparse.ArgumentParser(
        prog="vernon-host-check",
        description="Type, ownership, effect, reflection, and lint check for HostLang modules.",
    )
    parser.add_argument("source", type=Path, nargs="+")
    parser.add_argument(
        "--entry", action="append", help="a @host entry of the one source; repeatable; omit for the modules"
    )
    parser.add_argument("--deny-warnings", action="store_true", help="exit nonzero when lint warnings are emitted")
    parser.add_argument("--quiet", "-q", action="store_true", help="suppress the summary line on success")
    return _run_check(parser.parse_args(argv))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vernon_dsl.hostlang")
    commands = parser.add_subparsers(dest="command", required=True)
    compile_command = commands.add_parser("compile", help="compile a Host module or @host entries ahead of time")
    compile_command.add_argument("source", type=Path, nargs="+")
    compile_command.add_argument(
        "--entry", action="append", help="a @host entry of the one source; repeatable; omit for the modules"
    )
    compile_command.add_argument("--output-dir", type=Path, required=True)
    compile_command.add_argument("--name", help="artifact base name; defaults to the first source file stem")
    compile_command.add_argument("--target", help="LLVM target triple; defaults to this machine")
    compile_command.add_argument("--prefix", default="vernon_host_", help="C symbol prefix of exported entries")
    compile_command.add_argument("--type-prefix", help="prefix of generated C type names")
    compile_command.add_argument("--types-header", help="header that declares every c_type Struct and handle")
    compile_command.add_argument("--cpu", default="")
    compile_command.add_argument("--features", default="")
    compile_command.add_argument("--emit-ir", action="store_true", help="also write the unoptimized LLVM IR")

    check_command = commands.add_parser(
        "check", help="fast type, ownership, effect, reflection, and lint check without LLVM"
    )
    check_command.add_argument("source", type=Path, nargs="+")
    check_command.add_argument(
        "--entry", action="append", help="a @host entry of the one source; repeatable; omit for the modules"
    )
    check_command.add_argument(
        "--deny-warnings", action="store_true", help="exit nonzero when lint warnings are emitted"
    )
    check_command.add_argument("--quiet", "-q", action="store_true", help="suppress the summary line on success")

    commands.add_parser("include-dir", help="print the directory holding vernon_host/reflect.h")
    arguments = parser.parse_args(argv)

    if arguments.command == "include-dir":
        from .reflect import include_dir

        print(include_dir())
        return 0

    if arguments.command == "check":
        return _run_check(arguments)

    from .aot import compile_host

    try:
        artifacts = compile_host(
            arguments.source,
            arguments.entry,
            target=arguments.target,
            prefix=arguments.prefix,
            type_prefix=arguments.type_prefix,
            types_header=arguments.types_header,
            cpu=arguments.cpu,
            features=arguments.features,
        )
    except (CompileError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    name = arguments.name or arguments.source[0].stem
    paths = artifacts.write(arguments.output_dir, name)
    if arguments.emit_ir:
        (arguments.output_dir / f"{name}.ll").write_text(artifacts.ir, encoding="utf-8", newline="\n")
    for path in paths.values():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
