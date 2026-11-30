"""Command line interface: python -m scenario_compiler <command> --help"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from . import completion, metrics
from .llm_server import LLMServer, ollama_chat
from .orchestrator import Orchestrator
from .protocol import DEFAULT_HOST, DEFAULT_PORT, LLMClient, wait_for_server
from .schema_tree import SchemaIndex
from .xsd_parser import parse_xsd_to_ordered_dict

DEFAULT_MODEL = "llama3.1:latest"


def _read(path):
    return Path(path).read_text(encoding="utf-8")


def _orchestrator(args, client, log_file):
    return Orchestrator(args.xsd, client, log_file, max_invalid=args.max_invalid, max_retries=args.max_retries)


def cmd_serve(args):
    chat = ollama_chat(args.model, args.temperature)
    LLMServer(_read(args.scenario), chat, args.log, args.host, args.port).serve_forever()


def cmd_generate(args):
    scenario = _read(args.scenario) if args.scenario else None
    with LLMClient(args.host, args.port) as client:
        _orchestrator(args, client, args.log).generate(args.out, scenario)


def cmd_complete(args):
    xml = _read(args.xml)
    chat = completion.ollama_chat(args.model, args.temperature)
    result = completion.complete(_read(args.scenario), xml, chat, args.strategy)
    Path(args.out).write_text(result, encoding="utf-8")
    if args.diff:
        print(completion.unified_diff(xml, result, args.xml, args.out))


def cmd_run(args):
    """Both layers for one scenario: <out>.incomplete.xosc, <out> and <out>.log."""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    incomplete = out.with_name(out.stem + ".incomplete.xosc")
    log_file = args.log or str(out.with_name(out.stem + ".log"))
    Path(log_file).unlink(missing_ok=True)
    scenario = _read(args.scenario)

    command = [sys.executable, "-m", "scenario_compiler", "serve", "--scenario", args.scenario]
    command += ["--model", args.model, "--host", args.host, "--port", str(args.port)]
    if args.temperature is not None:
        command += ["--temperature", str(args.temperature)]
    server = subprocess.Popen(command)
    try:
        if not wait_for_server(args.host, args.port):
            raise RuntimeError("LLM server did not start")
        with LLMClient(args.host, args.port) as client:
            _orchestrator(args, client, log_file).generate(incomplete, scenario)
    finally:
        server.terminate()
        server.wait(timeout=30)

    if args.skip_completion:
        return
    chat = completion.ollama_chat(args.completion_model or args.model, args.temperature)
    out.write_text(completion.complete(scenario, _read(incomplete), chat, args.strategy), encoding="utf-8")
    logging.info("completed XML written to %s", out)


def cmd_metrics(args):
    paths = []
    for item in map(Path, args.paths):
        paths += sorted(p for p in item.rglob("*") if p.suffix in (".xosc", ".xml")) if item.is_dir() else [item]
    rows, average = metrics.summarize(paths, args.xsd)
    print(metrics.format_table(rows, average, with_schema=args.xsd is not None))


def cmd_tree(args):
    index = SchemaIndex(parse_xsd_to_ordered_dict(args.xsd), args.max_depth)
    if args.json:
        index.to_json(args.json)
        return
    node = index.find(args.element) if args.element else index.tree
    if node is None:
        sys.exit(f"{args.element} is not an element of {args.xsd}")
    print(node.render())


def _add_server_args(parser):
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)


def _add_model_args(parser):
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name")
    parser.add_argument("--temperature", type=float, default=None)


def _add_orchestrator_args(parser):
    parser.add_argument("--xsd", required=True, help="OpenSCENARIO XSD, e.g. schemas/OpenSCENARIO_1_3_1.xsd")
    parser.add_argument(
        "--max-invalid", type=int, default=3, help="wrong-type answers before a best guess is requested"
    )
    parser.add_argument("--max-retries", type=int, default=10, help="re-asks before a safe default is used")


def build_parser():
    parser = argparse.ArgumentParser(prog="scenario_compiler", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="start the LLM server for one scenario")
    p.add_argument("--scenario", required=True)
    p.add_argument("--log", help="append LLM answers to this file")
    _add_model_args(p)
    _add_server_args(p)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("generate", help="Text-to-Code: write the incomplete XML (needs a running server)")
    _add_orchestrator_args(p)
    p.add_argument("--out", required=True)
    p.add_argument("--scenario", help="only copied into the interaction log")
    p.add_argument("--log", help="interaction log")
    _add_server_args(p)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("complete", help="Code Completion: replace UNKNOWN values")
    p.add_argument("--scenario", required=True)
    p.add_argument("--xml", required=True, help="incomplete XML from 'generate'")
    p.add_argument("--out", required=True)
    p.add_argument("--strategy", choices=completion.STRATEGIES, default="fill")
    p.add_argument("--diff", action="store_true", help="print a unified diff of the changes")
    _add_model_args(p)
    p.set_defaults(func=cmd_complete)

    p = sub.add_parser("run", help="full pipeline for one scenario")
    _add_orchestrator_args(p)
    p.add_argument("--scenario", required=True)
    p.add_argument("--out", required=True, help="final .xosc; intermediate files are written next to it")
    p.add_argument("--log")
    p.add_argument("--strategy", choices=completion.STRATEGIES, default="fill")
    p.add_argument("--completion-model", help="defaults to --model")
    p.add_argument("--skip-completion", action="store_true")
    _add_model_args(p)
    _add_server_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("metrics", help="tag, value, UNKNOWN and out-of-schema counts")
    p.add_argument("paths", nargs="+", help="XML files or folders")
    p.add_argument("--xsd", help="needed for the out-of-schema count")
    p.set_defaults(func=cmd_metrics)

    p = sub.add_parser("tree", help="print the schema tree built from an XSD")
    p.add_argument("--xsd", required=True)
    p.add_argument("--element", help="print only the subtree of this element")
    p.add_argument("--max-depth", type=int, default=75)
    p.add_argument("--json", help="write the whole tree to this JSON file instead")
    p.set_defaults(func=cmd_tree)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args.func(args)
