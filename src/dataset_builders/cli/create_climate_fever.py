import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Tuple

import click

from dataset_builders.config import TEMP_FOLDER


@dataclass(frozen=True)
class ClimateFeverPaths:
    corpus: Path
    queries: Path
    qrels_by_split: Dict[str, Path]


def _iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in {path} at line {line_num}: {e}") from e


def _iter_qrels(path: Path) -> Iterator[dict]:
    """
    Yield qrels records as dicts with keys: query-id, corpus-id, score.

    Supports:
    - JSONL: {"query-id","corpus-id","score"}
    - TSV: header must include query-id, corpus-id, score
    """
    if path.suffix.lower() == ".tsv":
        with path.open("r", encoding="utf-8") as f:
            header = f.readline().strip().split("\t")
            header_idx = {name: i for i, name in enumerate(header)}
            missing = {"query-id", "corpus-id", "score"} - set(header_idx.keys())
            if missing:
                raise click.ClickException(
                    f"TSV qrels header in {path} missing columns: {sorted(missing)}"
                )

            for line_num, line in enumerate(f, start=2):
                line = line.rstrip("\n")
                if not line:
                    continue
                parts = line.split("\t")
                try:
                    qid = parts[header_idx["query-id"]]
                    cid = parts[header_idx["corpus-id"]]
                    score = parts[header_idx["score"]]
                except Exception as e:
                    raise click.ClickException(
                        f"Invalid TSV row in {path} at line {line_num}: {e}"
                    ) from e
                yield {"query-id": qid, "corpus-id": cid, "score": int(score)}
        return

    yield from _iter_jsonl(path)


def _write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _parse_csv_ints(value: str) -> List[int]:
    values: List[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(int(part.replace("_", "")))
        except ValueError as e:
            raise click.BadParameter(f"Invalid integer '{part}' in list '{value}'") from e
    values = sorted(set(values))
    if not values:
        raise click.BadParameter("At least one size must be provided")
    if any(v <= 0 for v in values):
        raise click.BadParameter("All sizes must be positive integers")
    return values


def _resolve_climate_fever_paths(input_dir: Path, splits: List[str]) -> ClimateFeverPaths:
    corpus = input_dir / "corpus.jsonl"
    queries = input_dir / "queries.jsonl"
    if not corpus.exists():
        raise click.ClickException(f"Missing required file: {corpus}")
    if not queries.exists():
        raise click.ClickException(f"Missing required file: {queries}")

    qrels_by_split: Dict[str, Path] = {}
    for split in splits:
        candidates = [
            input_dir / "qrels" / f"{split}.jsonl",
            input_dir / "qrels" / f"{split}.tsv",
            input_dir / f"qrels_{split}.jsonl",
            input_dir / f"qrels_{split}.tsv",
            input_dir / f"qrels-{split}.jsonl",
            input_dir / f"qrels-{split}.tsv",
        ]
        found = next((p for p in candidates if p.exists()), None)
        if found is None:
            raise click.ClickException(
                f"Could not find qrels for split '{split}'. Tried: "
                + ", ".join(str(p) for p in candidates)
            )
        qrels_by_split[split] = found

    return ClimateFeverPaths(corpus=corpus, queries=queries, qrels_by_split=qrels_by_split)


def _reservoir_sample(
    items: Iterable[str], k: int, rng: random.Random
) -> Tuple[List[str], int]:
    """
    Reservoir-samples up to k items from a stream without holding the full stream in memory.

    Returns:
        (sampled_items, total_items_seen)
    """
    reservoir: List[str] = []
    seen = 0
    for item in items:
        seen += 1
        if k <= 0:
            continue
        if len(reservoir) < k:
            reservoir.append(item)
            continue
        j = rng.randrange(seen)
        if j < k:
            reservoir[j] = item
    return reservoir, seen


@click.command()
@click.argument("upload_id", type=str)
@click.option(
    "--input-dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    required=True,
    help="Directory containing corpus.jsonl, queries.jsonl, and qrels files.",
)
@click.option(
    "--splits",
    type=str,
    default="test",
    show_default=True,
    help="Comma-separated split names (e.g., 'test').",
)
@click.option(
    "--sizes",
    type=str,
    default="10000,100000,1000000",
    show_default=True,
    help="Comma-separated target total corpus sizes (including relevant docs).",
)
@click.option("--seed", type=int, default=42, show_default=True)
def create_climate_fever(upload_id: str, input_dir: Path, splits: str, sizes: str, seed: int):
    """
    Create Climate-Fever corpus variants locally by sampling non-relevant documents.

    Properties:
    - Global non-relevant sampling: one shared non-relevant pool across splits.
    - Nested supersets: larger sizes strictly include smaller sizes by using a fixed prefix of the sampled set.

    Expected input files (JSONL):
    - corpus.jsonl: {"_id": str, "title": str, "text": str}
    - queries.jsonl: {"_id": str, "text": str}
    - qrels per split (one of):
        - qrels/<split>.jsonl
        - qrels/<split>.tsv
        - qrels_<split>.jsonl
        - qrels_<split>.tsv
        - qrels-<split>.jsonl
        - qrels-<split>.tsv
      with records: {"query-id": str, "corpus-id": str, "score": int} (TSV requires a header row)
    """
    split_list = [s.strip() for s in splits.split(",") if s.strip()]
    if not split_list:
        raise click.BadParameter("At least one split must be provided")
    target_sizes = _parse_csv_ints(sizes)

    paths = _resolve_climate_fever_paths(input_dir, split_list)
    out_root = Path(TEMP_FOLDER) / upload_id / "climate_fever_local"
    click.echo(f"Output directory: {out_root}")

    # Load qrels per split and compute relevant doc ids.
    qrels_by_split: Dict[str, Dict[str, Dict[str, int]]] = {}
    relevant_ids_by_split: Dict[str, set[str]] = {}
    relevant_union: set[str] = set()
    for split in split_list:
        qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
        relevant_ids: set[str] = set()
        for rec in _iter_qrels(paths.qrels_by_split[split]):
            qid = rec.get("query-id")
            cid = rec.get("corpus-id")
            score = rec.get("score")
            if qid is None or cid is None or score is None:
                raise click.ClickException(
                    f"Invalid qrels record in {paths.qrels_by_split[split]}: {rec}"
                )
            score_int = int(score)
            if score_int <= 0:
                continue
            qrels[str(qid)][str(cid)] = score_int
            relevant_ids.add(str(cid))
        qrels_by_split[split] = qrels
        relevant_ids_by_split[split] = relevant_ids
        relevant_union |= relevant_ids
        click.echo(
            f"Loaded qrels for split '{split}': {len(qrels):,} queries, {len(relevant_ids):,} relevant docs"
        )

    # Load queries once (then filter per split).
    all_queries: Dict[str, str] = {}
    for rec in _iter_jsonl(paths.queries):
        qid = rec.get("_id")
        text = rec.get("text")
        if qid is None or text is None:
            raise click.ClickException(f"Invalid query record in {paths.queries}: {rec}")
        all_queries[str(qid)] = str(text)
    click.echo(f"Loaded {len(all_queries):,} total queries")

    # Determine how many non-relevant docs we need to sample to satisfy the largest target size across all splits.
    max_target = max(target_sizes)
    max_needed_nonrelevant = 0
    for split in split_list:
        relevant_count = len(relevant_ids_by_split[split])
        need = max(0, max_target - relevant_count)
        max_needed_nonrelevant = max(max_needed_nonrelevant, need)
    click.echo(f"Max non-relevant docs needed (across splits): {max_needed_nonrelevant:,}")

    # Stream corpus: keep all relevant docs (union across splits), reservoir-sample non-relevant docs.
    relevant_docs: Dict[str, dict] = {}

    def iter_nonrelevant_ids() -> Iterator[str]:
        for rec in _iter_jsonl(paths.corpus):
            cid = rec.get("_id")
            if cid is None:
                raise click.ClickException(f"Invalid corpus record in {paths.corpus}: {rec}")
            cid = str(cid)
            if cid in relevant_union:
                relevant_docs[cid] = {
                    "_id": cid,
                    "title": str(rec.get("title", "")),
                    "headings": str(rec.get("headings", "")),
                    "text": str(rec.get("text", "")),
                }
                continue
            yield cid

    rng_reservoir = random.Random(seed)
    nonrelevant_sample, nonrelevant_seen = _reservoir_sample(
        iter_nonrelevant_ids(), max_needed_nonrelevant, rng_reservoir
    )
    click.echo(
        f"Streamed {nonrelevant_seen:,} non-relevant docs; sampled {len(nonrelevant_sample):,}"
    )
    click.echo(f"Collected {len(relevant_docs):,} relevant docs (union across splits)")

    sampled_nonrelevant_ids = set(nonrelevant_sample)

    # Write per-split outputs.
    for split in split_list:
        split_dir = out_root / split

        qrels = qrels_by_split[split]
        split_queries = {qid: all_queries[qid] for qid in qrels.keys() if qid in all_queries}
        missing_qids = set(qrels.keys()) - set(split_queries.keys())
        if missing_qids:
            click.echo(
                f"Warning: {len(missing_qids):,} qids in qrels not found in queries.jsonl for split '{split}'",
                err=True,
            )

        # Save filtered queries.
        queries_path = split_dir / "queries.jsonl"
        _write_jsonl(
            queries_path, ({"_id": qid, "text": text} for qid, text in split_queries.items())
        )
        click.echo(f"Wrote queries: {queries_path}")

        # Save qrels (scores only, score>0).
        qrels_path = split_dir / "qrels.jsonl"
        _write_jsonl(
            qrels_path,
            (
                {"query-id": qid, "corpus-id": cid, "score": score}
                for qid, docs in qrels.items()
                for cid, score in docs.items()
            ),
        )
        click.echo(f"Wrote qrels: {qrels_path}")

        relevant_ids = sorted(relevant_ids_by_split[split])
        missing_docids = [cid for cid in relevant_ids if cid not in relevant_docs]
        if missing_docids:
            click.echo(
                f"Warning: {len(missing_docids):,} relevant doc ids not found in corpus.jsonl for split '{split}'",
                err=True,
            )

        for target in target_sizes:
            if target < len(relevant_ids):
                click.echo(
                    f"Warning: requested {target:,} total docs for split '{split}', "
                    f"but there are {len(relevant_ids):,} relevant docs; output will exceed the target.",
                    err=True,
                )

        def to_out_doc(rec: dict) -> dict:
            cid = rec.get("_id")
            if cid is None:
                raise click.ClickException(f"Invalid corpus record in {paths.corpus}: {rec}")
            return {
                "_id": str(cid),
                "title": str(rec.get("title", "")),
                "headings": str(rec.get("headings", "")),
                "text": str(rec.get("text", "")),
            }

        needed_by_target: dict[int, int] = {
            target: max(0, target - len(relevant_ids)) for target in target_sizes
        }
        max_needed_for_split = max(needed_by_target.values(), default=0)

        core_path = split_dir / "corpus_core.jsonl"
        corpus_paths = {target: split_dir / f"corpus_{target}.jsonl" for target in target_sizes}

        split_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        try:
            files["core"] = core_path.open("w", encoding="utf-8")
            for target, path in corpus_paths.items():
                files[target] = path.open("w", encoding="utf-8")

            def write_doc(f, doc: dict) -> None:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")

            # Write relevant docs first.
            relevant_written = 0
            for cid in relevant_ids:
                doc = relevant_docs.get(cid)
                if doc is None:
                    continue
                relevant_written += 1
                write_doc(files["core"], doc)
                for target in target_sizes:
                    write_doc(files[target], doc)
            click.echo(f"Wrote corpus_core: {core_path} ({relevant_written:,} docs)")

            # Stream corpus again and append sampled non-relevant docs.
            nonrel_appended = 0
            for rec in _iter_jsonl(paths.corpus):
                if nonrel_appended >= max_needed_for_split:
                    break
                cid = rec.get("_id")
                if cid is None:
                    continue
                cid = str(cid)
                if cid in relevant_union:
                    continue
                if cid not in sampled_nonrelevant_ids:
                    continue

                nonrel_appended += 1
                doc = to_out_doc(rec)
                for target in target_sizes:
                    if nonrel_appended <= needed_by_target[target]:
                        write_doc(files[target], doc)

            for target in target_sizes:
                wrote_total = relevant_written + min(nonrel_appended, needed_by_target[target])
                click.echo(f"Wrote corpus_{target}: {corpus_paths[target]} ({wrote_total:,} docs)")
        finally:
            for f in files.values():
                try:
                    f.close()
                except Exception:
                    pass

    click.echo("Done")
