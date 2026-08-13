"""Generate a grounded architecture diagram for AgentSync + mem0-wao.

Requires Python 3.10+ and the current OpenAI Python SDK::

    python -m pip install --upgrade openai
    $env:OPENAI_API_KEY = "..."
    python diagram.py

The script uses the Responses API with ``gpt-5.6`` to analyze the two source
bundles, then uses the Image API with the pinned
``gpt-image-2-2026-04-21`` snapshot to render a PNG.  The supplied reference
images are used only as visual-style references.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterable, Sequence


TEXT_MODEL = "gpt-5.6"
IMAGE_MODEL = "gpt-image-2-2026-04-21"
DEFAULT_OUTPUT = "platform-architecture.png"
DEFAULT_ANALYSIS_OUTPUT = "platform-architecture.analysis.json"
DEFAULT_REFERENCE_DIR = Path(
    r"C:\Users\Papa\Documents\wao-dynamic-diagram\examples-reference-diagrams"
)
DEFAULT_REFERENCES = (
    "ChatGPT.png",
    "copy-HO8X5k6bMAA5EIn.jpg",
    "photo_2026-08-12-copy3.jpg",
    "photo_2026-08-copy.jpg",
)

FILE_BLOCK_RE = re.compile(
    r"(?ms)^={10,}\s*\nFILE:\s*(?P<path>[^\r\n]+)\s*\n={10,}\s*\n"
)

# The exports contain entire repositories.  This ranking keeps the architecture,
# API, deployment, auth, storage, and integration surfaces while avoiding a very
# expensive request dominated by lock files, assets, and repetitive tests.
PATH_PRIORITIES = (
    (120, ("readme", "design", "architecture", "implementation-plan", "deployment-plan")),
    (100, ("package.json", "pyproject.toml", "app.json", "procfile", "dockerfile", ".env")),
    (85, ("route", "service", "schema", "migration", "config", "auth", "relay", "memory")),
    (70, ("server", "api", "database", "store", "websocket", "worker", "heroku")),
    (45, ("type", "model", "client", "component", "index", "main")),
)
LOW_VALUE_PATH_PARTS = (
    "node_modules/",
    ".git/",
    "dist/",
    "build/",
    "coverage/",
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "__pycache__/",
    ".min.js",
)

CHUNK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "source_scope": {"type": "string"},
        "components": {"type": "array", "items": {"type": "string"}},
        "flows": {"type": "array", "items": {"type": "string"}},
        "data_and_state": {"type": "array", "items": {"type": "string"}},
        "security_and_tenancy": {"type": "array", "items": {"type": "string"}},
        "deployment_and_operations": {"type": "array", "items": {"type": "string"}},
        "implementation_status": {"type": "array", "items": {"type": "string"}},
        "uncertainties": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "source_scope",
        "components",
        "flows",
        "data_and_state",
        "security_and_tenancy",
        "deployment_and_operations",
        "implementation_status",
        "uncertainties",
    ],
    "additionalProperties": False,
}

DIAGRAM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "subtitle": {"type": "string"},
        "architecture_summary": {"type": "string"},
        "layout": {"type": "string"},
        "nodes": {"type": "array", "items": {"type": "string"}},
        "connections": {"type": "array", "items": {"type": "string"}},
        "boundaries_and_callouts": {"type": "array", "items": {"type": "string"}},
        "visual_prompt": {"type": "string"},
    },
    "required": [
        "title",
        "subtitle",
        "architecture_summary",
        "layout",
        "nodes",
        "connections",
        "boundaries_and_callouts",
        "visual_prompt",
    ],
    "additionalProperties": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze AgentSync and mem0-wao and generate a landscape architecture diagram."
    )
    parser.add_argument("--agentsync", type=Path, default=Path("agentsync.txt"))
    parser.add_argument("--mem0-wao", type=Path, default=Path("mem0-wao.txt"))
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument(
        "--analysis-output", type=Path, default=Path(DEFAULT_ANALYSIS_OUTPUT)
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=DEFAULT_REFERENCE_DIR,
        help="Directory containing the four supplied reference diagrams.",
    )
    parser.add_argument(
        "--no-references",
        action="store_true",
        help="Generate from the visual prompt without uploading reference images.",
    )
    parser.add_argument(
        "--max-source-chars",
        type=int,
        default=900_000,
        help="Maximum architecture-relevant characters retained from each repository export.",
    )
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=220_000,
        help="Maximum characters in each Responses API analysis request.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and report planned request counts without calling the API.",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Render from --analysis-output without repeating source analysis.",
    )
    return parser.parse_args()


def _path_score(path: str, content: str) -> int:
    normalized = path.replace("\\", "/").lower()
    if any(part in normalized for part in LOW_VALUE_PATH_PARTS):
        return -10_000

    score = 0
    for weight, terms in PATH_PRIORITIES:
        if any(term in normalized for term in terms):
            score = max(score, weight)
    # Favor the deployed service itself over bundled upstream examples and
    # integration documentation that happen to contain generic README names.
    if normalized.startswith("server/"):
        score += 55
    elif normalized.startswith(("integrations/", "examples/", "docs/")):
        score -= 50
    if (
        normalized.count("/") > 0
        and normalized.endswith("readme.md")
        and not normalized.startswith("server/")
    ):
        score -= 60
    if normalized.startswith(("test/", "tests/")):
        score -= 40
    if normalized.endswith((".md", ".json", ".toml", ".yaml", ".yml")):
        score += 15
    if normalized.endswith((".png", ".jpg", ".jpeg", ".gif", ".svg", ".map")):
        score -= 500

    sample = content[:20_000].lower()
    for term in (
        "agentsync",
        "mem0",
        "waoinstance",
        "tenant",
        "namespace",
        "websocket",
        "postgres",
        "pgvector",
        "memory_service",
        "/v1/wao",
    ):
        if term in sample:
            score += 6
    return score


def _virtual_files(text: str) -> list[tuple[str, str]]:
    matches = list(FILE_BLOCK_RE.finditer(text))
    if not matches:
        return [("raw-export.txt", text)]
    files: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        files.append((match.group("path").strip(), text[start:end].strip()))
    return files


def build_architecture_digest(path: Path, max_chars: int) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    files = _virtual_files(text)
    manifest = "\n".join(file_path for file_path, _ in files)
    manifest = manifest[:40_000]

    ranked = sorted(
        files,
        key=lambda item: (_path_score(item[0], item[1]), len(item[1])),
        reverse=True,
    )
    sections: list[str] = [
        f"SOURCE BUNDLE: {path.name}",
        f"VIRTUAL FILE COUNT: {len(files)}",
        "FILE MANIFEST (may be truncated):\n" + manifest,
    ]
    used = sum(len(section) for section in sections)
    per_file_cap = 55_000
    for file_path, content in ranked:
        if used >= max_chars:
            break
        score = _path_score(file_path, content)
        if score < 0:
            continue
        allowance = min(per_file_cap, max_chars - used)
        excerpt = content[:allowance]
        section = f"\n--- FILE: {file_path} (priority {score}) ---\n{excerpt}"
        sections.append(section)
        used += len(section)
    return "\n".join(sections)


def chunk_text(text: str, limit: int) -> list[str]:
    if limit < 20_000:
        raise ValueError("--chunk-chars must be at least 20000")
    chunks: list[str] = []
    cursor = 0
    while cursor < len(text):
        end = min(cursor + limit, len(text))
        if end < len(text):
            boundary = text.rfind("\n--- FILE:", cursor + limit // 2, end)
            if boundary > cursor:
                end = boundary
        chunks.append(text[cursor:end])
        cursor = end
    return chunks


def structured_response(
    client: Any,
    *,
    schema_name: str,
    schema: dict[str, Any],
    instructions: str,
    user_input: str,
) -> dict[str, Any]:
    response = client.responses.create(
        model=TEXT_MODEL,
        instructions=instructions,
        input=user_input,
        reasoning={"effort": "medium"},
        text={
            "format": {
                "type": "json_schema",
                "name": schema_name,
                "strict": True,
                "schema": schema,
            }
        },
        store=False,
    )
    if not response.output_text:
        raise RuntimeError(f"{TEXT_MODEL} returned no text for {schema_name}")
    return json.loads(response.output_text)


def analyze_sources(client: Any, source_chunks: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
    instructions = """
You are a senior software architect extracting evidence for a platform diagram.
Analyze only the supplied repository-export excerpt. Capture concrete runtime
components, APIs, trust boundaries, data stores, protocols, deployment topology,
and end-to-end flows. Preserve exact product and service names. Explicitly label
features as implemented/current, planned/proposed, or uncertain when the source
does so. Do not invent integrations. Keep each list concise and diagram-relevant.
""".strip()
    results: list[dict[str, Any]] = []
    total = len(source_chunks)
    for index, (source_name, chunk) in enumerate(source_chunks, start=1):
        print(f"[{index}/{total}] Analyzing {source_name} with {TEXT_MODEL}...", flush=True)
        result = structured_response(
            client,
            schema_name="architecture_evidence",
            schema=CHUNK_SCHEMA,
            instructions=instructions,
            user_input=f"SOURCE: {source_name}\n\n{chunk}",
        )
        results.append(result)
    return results


def plan_diagram(client: Any, evidence: Sequence[dict[str, Any]]) -> dict[str, Any]:
    instructions = """
You are the lead architect for a combined AgentSync and mem0-wao web platform.
Reconcile the evidence into one accurate, presentation-ready architecture diagram
brief. AgentSync should be shown as the control/authorization and messaging plane;
mem0-wao should be shown as the memory data plane only when supported by evidence.
Do not turn proposed integration into implemented behavior. Prefer 8-10 nodes and
no more than 12 labeled connections so the generated diagram remains legible.

The visual_prompt must be self-contained and demand: a 3:2 landscape professional
systems architecture infographic; deep navy/near-black background; subtle blue
radial glow and faint grid; rounded glassy cards with thin neon cyan, electric
blue, violet, emerald, and amber outlines; simple luminous line icons; crisp white
sans-serif headings; short secondary labels; clean orthogonal arrows; clearly
marked trust/system boundaries; generous spacing; no logos, screenshots, people,
or decorative prose. Specify every label exactly and ask for correct spelling.
""".strip()
    return structured_response(
        client,
        schema_name="platform_diagram_brief",
        schema=DIAGRAM_SCHEMA,
        instructions=instructions,
        user_input="ARCHITECTURE EVIDENCE:\n" + json.dumps(evidence, indent=2),
    )


def _reference_paths(reference_dir: Path) -> list[Path]:
    return [reference_dir / name for name in DEFAULT_REFERENCES]


def _decode_first_image(result: Any) -> bytes:
    if not getattr(result, "data", None) or not result.data[0].b64_json:
        raise RuntimeError(f"{IMAGE_MODEL} returned no image data")
    return base64.b64decode(result.data[0].b64_json)


def generate_image(
    client: Any,
    diagram_brief: dict[str, Any],
    output_path: Path,
    references: Sequence[Path],
) -> None:
    prompt = (
        diagram_brief["visual_prompt"]
        + "\n\nGround-truth diagram specification:\n"
        + json.dumps(diagram_brief, indent=2)
        + "\n\nThe input images, if present, are style references only. Create a wholly new "
        "architecture diagram; do not reproduce their subject matter, wording, or layout verbatim."
    )

    if references:
        print(f"Rendering with {IMAGE_MODEL} and {len(references)} style references...", flush=True)
        with ExitStack() as stack:
            image_files = [stack.enter_context(path.open("rb")) for path in references]
            result = client.images.edit(
                model=IMAGE_MODEL,
                image=image_files,
                prompt=prompt,
                size="1536x1024",
                quality="high",
                output_format="png",
            )
    else:
        print(f"Rendering with {IMAGE_MODEL}...", flush=True)
        result = client.images.generate(
            model=IMAGE_MODEL,
            prompt=prompt,
            size="1536x1024",
            quality="high",
            output_format="png",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(_decode_first_image(result))


def require_paths(paths: Iterable[Path], label: str) -> None:
    missing = [str(path.resolve()) for path in paths if not path.is_file()]
    if missing:
        joined = "\n  - ".join(missing)
        raise FileNotFoundError(f"Missing {label}:\n  - {joined}")


def main() -> int:
    args = parse_args()
    sources = [args.agentsync, args.mem0_wao]
    references = [] if args.no_references else _reference_paths(args.reference_dir)
    try:
        require_paths(references, "reference image(s)")

        if args.render_only:
            require_paths([args.analysis_output], "saved analysis file")
            if not os.environ.get("OPENAI_API_KEY"):
                raise RuntimeError("Set OPENAI_API_KEY before running this script.")
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "The OpenAI Python SDK is required. Run: python -m pip install --upgrade openai"
                ) from exc
            diagram_brief = json.loads(args.analysis_output.read_text(encoding="utf-8"))
            generate_image(OpenAI(), diagram_brief, args.output, references)
            print(f"Saved diagram:  {args.output.resolve()}")
            return 0

        require_paths(sources, "source file(s)")

        source_chunks: list[tuple[str, str]] = []
        for source in sources:
            digest = build_architecture_digest(source, args.max_source_chars)
            chunks = chunk_text(digest, args.chunk_chars)
            source_chunks.extend(
                (f"{source.name} chunk {index}/{len(chunks)}", chunk)
                for index, chunk in enumerate(chunks, start=1)
            )

        print(
            f"Prepared {len(source_chunks)} analysis request(s) from "
            f"{', '.join(path.name for path in sources)}."
        )
        if args.dry_run:
            print(f"Image request: {IMAGE_MODEL}; references: {len(references)}")
            return 0
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY before running this script.")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The OpenAI Python SDK is required. Run: python -m pip install --upgrade openai"
            ) from exc

        client = OpenAI()
        evidence = analyze_sources(client, source_chunks)
        print(f"Consolidating architecture with {TEXT_MODEL}...", flush=True)
        diagram_brief = plan_diagram(client, evidence)

        args.analysis_output.parent.mkdir(parents=True, exist_ok=True)
        args.analysis_output.write_text(
            json.dumps(diagram_brief, indent=2) + "\n", encoding="utf-8"
        )
        generate_image(client, diagram_brief, args.output, references)
        print(f"Saved analysis: {args.analysis_output.resolve()}")
        print(f"Saved diagram:  {args.output.resolve()}")
        return 0
    except (FileNotFoundError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
