"""Monta a base de análise: os JSONs do experimento achatados em tabelas Parquet ligadas por chave.

Só lê. Entrada: as pastas descompactadas em ``data/`` (dataset, mutantes, suítes, avaliação) e
``manifests/``. Saída: ``data/analysis/*.parquet`` e ``data/analysis/build_report.json``. As tabelas e
as chaves estão descritas em ``analysis/README.md``.

Toda tabela é conferida contra o que já existe antes de ser gravada (o script para com erro se algo
não bate): a suíte remontada tem o mesmo hash gravado na avaliação, os alvos batem 1:1 com o
``results.csv`` de cada conjunto, as contagens de detecção batem com ``data/metrics/per_problem.csv``
e os operadores reconstruídos batem com ``manifests/mutation_report.json``.

Uso (na raiz do repositório):
    docker compose run --rm -v ./analysis:/app/analysis:ro app python analysis/build_tables.py
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

# Ao lado deste script (rodar como `python analysis/build_tables.py` põe a pasta no sys.path).
from mutant_operators import reconstruct_problem

from evaluation import config as ev_config
from evaluation.sources import suite_for, suite_tree
from mutation.sites import find_sites

SETS = ev_config.SETS
SCENARIOS = ev_config.SCENARIOS
LLM_MODELS = ("gpt", "gemini", "claude")


class CheckFailed(Exception):
    pass


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _lines(text: str) -> int:
    return text.count("\n") + (0 if text.endswith("\n") or not text else 1)


# ------------------------------------------------------------------------------------- problems


def build_problems(root: Path, problem_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = root / "data/dataset/problems"
    revision = _load(root / "manifests/dataset_revision.json")
    changed = {c["problem_id"]: c["origin"] for c in revision["changed"]}
    kept = {k["problem_id"] for k in revision.get("kept", [])}
    problems, was = [], []
    for pid in problem_ids:
        folder = dataset / pid
        meta = _load(folder / "metadata.json")
        val = _load(folder / "validacao.json")
        tests = _load(folder / "testes.json")
        ac = (folder / "AC_ref.cpp").read_text(encoding="utf-8")
        statement = (folder / "enunciado.md").read_text(encoding="utf-8")
        n_mutants = len(list((root / "data/mutants/problems" / pid).glob("Mutant_*.cpp")))
        problems.append(
            {
                "problem_id": pid,
                "name": meta["name"],
                "cf_contest_id": meta["cf_contest_id"],
                "cf_index": meta["cf_index"],
                "rating": meta["cf_rating"],
                "tags": "|".join(meta["cf_tags"]),
                "n_tags": len(meta["cf_tags"]),
                "macrocategoria": meta["macrocategoria"],
                "time_limit_s": meta["time_limit_seconds"],
                "memory_limit_bytes": meta["memory_limit_bytes"],
                "dataset_split_origem": meta["dataset_split_origem"],
                "is_description_translated": meta["is_description_translated"],
                "num_wa_brutos_disponiveis": meta["num_wa_brutos_disponiveis"],
                "n_wa": meta["num_wa_validados"],
                "n_mutants": n_mutants,
                "n_public_tests": len(tests["public_tests"]),
                "n_private_tests": len(tests["private_tests"]),
                "n_generated_tests": len(tests["generated_tests"]),
                "ac_lines": _lines(ac),
                "ac_bytes": len(ac.encode("utf-8")),
                "ac_mutation_sites": len(find_sites(ac)),
                "ac_max_cpu_time_s": val["ac_ref"]["max_cpu_time_s"],
                "ac_max_memory_bytes": val["ac_ref"]["max_memory_bytes"],
                "ac_standard": val["ac_ref"]["standard_used"],
                "statement_chars": len(statement),
                "statement_changed_rev2": pid in changed,
                "statement_change_origin": changed.get(pid),
                "statement_reviewed_kept": pid in kept,
            }
        )
        for wa in val["wa"]:
            source = (folder / wa["file"]).read_text(encoding="utf-8")
            deciding = wa.get("deciding_test") or {}
            was.append(
                {
                    "problem_id": pid,
                    "target": Path(wa["file"]).stem,
                    "official_verdict": wa["verdict"],
                    "official_tests_run": wa["tests_run"],
                    "deciding_group": deciding.get("group"),
                    "deciding_index": deciding.get("index"),
                    "stable": wa["stable"],
                    "standard_used": wa["standard_used"],
                    "max_cpu_time_s": wa["max_cpu_time_s"],
                    "max_memory_bytes": wa["max_memory_bytes"],
                    "source_index": wa["source_index"],
                    "lines": _lines(source),
                    "bytes": len(source.encode("utf-8")),
                }
            )
    return pd.DataFrame(problems), pd.DataFrame(was)


# --------------------------------------------------------------------------------------- mutants


def build_mutants(root: Path, problem_ids: list[str]) -> pd.DataFrame:
    rows = []
    for pid in problem_ids:
        rows += reconstruct_problem(
            root / "data/dataset/problems", root / "data/mutants/problems", pid
        )
    df = pd.DataFrame(rows)
    report = _load(root / "manifests/mutation_report.json")
    _check(bool(df["matched"].all()), f"{int((~df['matched']).sum())} mutantes sem operador")
    ops = collections.Counter(o for s in df["operators"] for o in s.split("+"))
    _check(
        dict(ops) == report["operator_distribution"],
        f"operadores {dict(ops)} != relatório {report['operator_distribution']}",
    )
    orders = {str(k): int(v) for k, v in df["order"].value_counts().items()}
    _check(orders == report["order_distribution"], f"ordens {orders} != relatório")
    df["order"] = df["order"].astype("int64")
    return df


# ------------------------------------------------------------------------------------- attempts


def _llm_attempt_row(model, tree, pid, scenario, kind, number, data, summary) -> dict:
    usage = data.get("usage") or {}
    parse = data.get("parse") or {}
    finish = data.get("finish") or {}
    tests = parse.get("tests") or []
    return {
        "model": model,
        "tree": tree,
        "problem_id": pid,
        "scenario": scenario,
        "kind": kind,  # attempt | barred
        "attempt": number,
        "barred_reason": data.get("reason") if kind == "barred" else None,
        "requested_at": data.get("requested_at"),
        "template": "llm",
        "phase": None,
        "seed": None,
        "temperature": None,
        "hardware_label": None,
        "latency_s": data.get("latency_s"),
        "input_tokens": usage.get("input_tokens"),
        "cached_input_tokens": usage.get("cached_input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "reasoning_tokens": usage.get("reasoning_tokens"),
        "cost_usd": data.get("cost_usd"),
        "http_status": data.get("http_status"),
        "finish_status": finish.get("status"),
        "parse_ok": parse.get("ok"),
        "parse_failure": parse.get("failure"),
        "n_tests_returned": len(tests),
        "abbreviated_tests": parse.get("abbreviated_tests"),
        "conflicting_outputs": parse.get("conflicting_outputs"),
        "duplicate_inputs": parse.get("duplicate_inputs"),
        "empty_tests": parse.get("empty_tests"),
        "example_copies": parse.get("example_copies"),
        "edge_cases_analysis": parse.get("edge_cases_analysis"),
        "failure": (summary or {}).get("failure"),
        "detail": (summary or {}).get("detail"),
        "execution_outcome": None,
        "public_tests_passed": None,
        "inputs_kept": None,
        "inputs_discarded": None,
    }


def _slm_attempt_row(tree, pid, scenario, number, gen, exe, summary) -> dict:
    ollama = gen.get("ollama") or {}
    parse = gen.get("parse") or {}
    failure = gen.get("model_failure") or {}
    inputs = (exe or {}).get("inputs") or []
    public = (exe or {}).get("public_tests") or {}
    total_ns = ollama.get("total_duration_ns")
    return {
        "model": "slm",
        "tree": tree,
        "problem_id": pid,
        "scenario": scenario,
        "kind": "attempt",
        "attempt": number,
        "barred_reason": None,
        "requested_at": gen.get("requested_at"),
        "template": gen.get("template"),
        "phase": gen.get("phase"),
        "seed": gen.get("seed"),
        "temperature": gen.get("temperature"),
        "hardware_label": gen.get("hardware_label"),
        "latency_s": total_ns / 1e9 if total_ns is not None else None,
        "input_tokens": ollama.get("prompt_eval_count"),
        "cached_input_tokens": None,
        "output_tokens": ollama.get("eval_count"),
        "reasoning_tokens": None,
        "cost_usd": None,
        "http_status": None,
        "finish_status": ollama.get("done_reason"),
        "parse_ok": parse.get("ok"),
        "parse_failure": parse.get("error") or failure.get("reason"),
        "n_tests_returned": len(parse.get("inputs") or parse.get("tests") or []),
        "abbreviated_tests": parse.get("abbreviated_tests"),
        "conflicting_outputs": None,
        "duplicate_inputs": parse.get("duplicate_inputs"),
        "empty_tests": parse.get("empty_tests"),
        "example_copies": None,
        "edge_cases_analysis": parse.get("edge_cases_analysis"),
        "failure": (summary or {}).get("failure"),
        "detail": (summary or {}).get("detail"),
        "execution_outcome": (exe or {}).get("outcome"),
        "public_tests_passed": public.get("passed"),
        "inputs_kept": sum(1 for i in inputs if i.get("kept")) if exe else None,
        "inputs_discarded": sum(1 for i in inputs if not i.get("kept")) if exe else None,
    }


def build_attempts(root: Path, problem_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Todas as tentativas de geração das suítes em vigor, e um resumo de cada suíte."""
    attempts, suites = [], []
    for model in ("slm", *LLM_MODELS):
        for pid in problem_ids:
            for scenario in SCENARIOS:
                tree = suite_tree(root, model, pid, scenario)
                folder = root / "data" / tree / "problems" / pid / scenario
                suite = _load(folder / "suite.json")
                summaries = {a["attempt"]: a for a in suite.get("attempts", [])}
                if model == "slm":
                    for gen_path in sorted(folder.glob("attempt_*.generation.json")):
                        number = int(gen_path.name.split("_")[1].split(".")[0])
                        exe_path = folder / f"attempt_{number}.execution.json"
                        exe = _load(exe_path) if exe_path.is_file() else None
                        attempts.append(
                            _slm_attempt_row(
                                tree,
                                pid,
                                scenario,
                                number,
                                _load(gen_path),
                                exe,
                                summaries.get(number),
                            )
                        )
                else:
                    for path in sorted(folder.glob("attempt_*.json")):
                        number = int(path.stem.split("_")[1])
                        attempts.append(
                            _llm_attempt_row(
                                model,
                                tree,
                                pid,
                                scenario,
                                "attempt",
                                number,
                                _load(path),
                                summaries.get(number),
                            )
                        )
                    barred = root / "data" / tree / "barred" / pid / scenario
                    for path in sorted(barred.glob("*.json")) if barred.is_dir() else []:
                        attempts.append(
                            _llm_attempt_row(
                                model,
                                tree,
                                pid,
                                scenario,
                                "barred",
                                int(path.stem),
                                _load(path),
                                None,
                            )
                        )
                manual = suite.get("manual_close") or {}
                suites.append(
                    {
                        "model": model,
                        "tree": tree,
                        "problem_id": pid,
                        "scenario": scenario,
                        "suite_status": suite["status"],
                        "model_name": suite.get("model"),
                        "accepted_attempt": suite.get("accepted_attempt"),
                        "accepted_phase": suite.get("accepted_phase"),
                        "suite_size_generated": suite.get("suite_size"),
                        "duplicate_inputs_dropped": suite.get("duplicate_inputs"),
                        "discarded_inputs": len(suite.get("discarded_inputs") or []),
                        "manual_close_reason": manual.get("reason"),
                    }
                )
    return pd.DataFrame(attempts), pd.DataFrame(suites)


# ------------------------------------------------------- combinations, tests and targets (avaliação)


def _sha256(*blobs: bytes) -> str:
    digest = hashlib.sha256()
    for blob in blobs:
        digest.update(blob)
    return digest.hexdigest()


def build_evaluation(root: Path, problem_ids: list[str], official: dict[str, set[str]]):
    combos, tests, targets = [], [], []
    for set_name in SETS:
        for pid in problem_ids:
            for scenario in SCENARIOS:
                path = root / "data/evaluation" / set_name / "problems" / pid / f"{scenario}.json"
                ev = _load(path)
                suite = suite_for(root, set_name, pid, scenario)
                key = f"{set_name} {pid} {scenario}"
                _check(
                    suite.source.suite_sha256 == ev["suite_source"]["suite_sha256"],
                    f"{key}: suíte remontada com hash diferente do gravado na avaliação",
                )
                ac_tests = ev["ac"]["tests"] if ev["ac"] else []
                _check(len(suite.tests) == len(ac_tests) == ev["suite_size"], f"{key}: tamanhos")

                first = (
                    collections.Counter()
                )  # (índice, oráculo, tipo) -> alvos detectados primeiro
                n_det = collections.Counter()
                for t in ev["targets"]:
                    for oracle in ("declared", "corrected"):
                        det = t[oracle]
                        if det["detected"]:
                            first[(det["test_index"], oracle, t["kind"])] += 1
                            n_det[(oracle, t["kind"])] += 1
                    targets.append(
                        {
                            "set": set_name,
                            "scenario": scenario,
                            "problem_id": pid,
                            "target": t["target"],
                            "kind": t["kind"],
                            "compiled": t["compiled"],
                            "tests_run": t["tests_run"],
                            "n_unstable_tests": len(t["unstable_tests"]),
                            "declared_detected": t["declared"]["detected"],
                            "declared_test_index": t["declared"]["test_index"],
                            "declared_verdict": t["declared"]["verdict"],
                            "corrected_detected": t["corrected"]["detected"],
                            "corrected_test_index": t["corrected"]["test_index"],
                            "corrected_verdict": t["corrected"]["verdict"],
                        }
                    )

                verdicts = collections.Counter(t["verdict"] for t in ac_tests)
                for test, ac in zip(suite.tests, ac_tests, strict=True):
                    i = ac["index"]
                    tests.append(
                        {
                            "set": set_name,
                            "scenario": scenario,
                            "problem_id": pid,
                            "test_index": i,
                            "input": test.input,
                            "expected_output": test.output,
                            "ac_output": ac["actual_output"],
                            "ac_verdict": ac["verdict"],
                            "ac_error_kind": ac["error_kind"],
                            "ac_unstable": ac["unstable"],
                            "ac_cpu_time_s": ac["cpu_time_s"],
                            "ac_peak_memory_bytes": ac["peak_memory_bytes"],
                            "oracle_correct": ac["verdict"] == "passed",
                            "input_bytes": len(test.input.encode("utf-8")),
                            "input_lines": _lines(test.input),
                            "expected_bytes": len(test.output.encode("utf-8")),
                            "input_in_public_tests": test.input.strip() in official[pid]["public"],
                            "input_in_official_tests": test.input.strip() in official[pid]["any"],
                            "first_detects_wa_declared": first[(i, "declared", "wa")],
                            "first_detects_mutant_declared": first[(i, "declared", "mutant")],
                            "first_detects_wa_corrected": first[(i, "corrected", "wa")],
                            "first_detects_mutant_corrected": first[(i, "corrected", "mutant")],
                        }
                    )

                src = ev["suite_source"]
                combos.append(
                    {
                        "set": set_name,
                        "scenario": scenario,
                        "problem_id": pid,
                        "model": ev["model"],
                        "suite_tree": src["tree"],
                        "suite_status": src["status"],
                        "suite_attempt": src["attempt"],
                        "has_suite": ev["has_suite"],
                        "no_suite_reason": ev["no_suite_reason"],
                        "suite_size": ev["suite_size"],
                        "ac_approved": ev["ac"]["approved"] if ev["ac"] else None,
                        "ac_standard": ev["ac"]["standard_used"] if ev["ac"] else None,
                        "ac_tests_passed": verdicts.get("passed", 0),
                        "ac_tests_wrong_output": verdicts.get("wrong_output", 0),
                        "ac_tests_runtime_error": verdicts.get("runtime_error", 0),
                        "ac_tests_unstable": sum(1 for t in ac_tests if t["unstable"]),
                        "corrected_oracle_tests": ev["corrected_oracle_tests"],
                        "corrected_oracle_excluded": ev["corrected_oracle_excluded"],
                        "wa_detected_declared": n_det[("declared", "wa")],
                        "wa_detected_corrected": n_det[("corrected", "wa")],
                        "mutants_detected_declared": n_det[("declared", "mutant")],
                        "mutants_detected_corrected": n_det[("corrected", "mutant")],
                        "elapsed_s": ev["elapsed_s"],
                    }
                )
    return pd.DataFrame(combos), pd.DataFrame(tests), pd.DataFrame(targets)


def _official_inputs(root: Path, problem_ids: list[str]) -> dict[str, dict[str, set[str]]]:
    """As entradas dos testes oficiais: só os exemplos do enunciado, e todos os grupos."""
    out = {}
    for pid in problem_ids:
        t = _load(root / "data/dataset/problems" / pid / "testes.json")
        groups = ("public_tests", "private_tests", "generated_tests")
        out[pid] = {
            "public": {x["input"].strip() for x in t["public_tests"]},
            "any": {x["input"].strip() for g in groups for x in t[g]},
        }
    return out


# ----------------------------------------------------------------------------------- conferências


def cross_check(root: Path, combos: pd.DataFrame, targets: pd.DataFrame) -> dict:
    """Confere a base contra o results.csv de cada conjunto e contra data/metrics/per_problem.csv."""
    checks = {}
    bool_cols = ("compiled", "declared_detected", "corrected_detected")
    for set_name in SETS:
        with open(root / "data/evaluation" / set_name / "results.csv", encoding="utf-8") as f:
            # uma linha com alvo vazio por combinação sem suíte; os alvos são as demais
            rows = [r for r in csv.DictReader(f) if r["target"]]
        ours = targets[targets["set"] == set_name]
        _check(len(rows) == len(ours), f"{set_name}: {len(rows)} linhas no results.csv")
        index = {(r["problem_id"], r["scenario"], r["target"]): r for r in rows}
        for t in ours.itertuples(index=False):
            r = index[(t.problem_id, t.scenario, t.target)]
            for col in bool_cols:
                _check(
                    (r[col] == "true") == bool(getattr(t, col)),
                    f"{set_name} {t.problem_id} {t.scenario} {t.target}: {col}",
                )
        checks[f"results_csv_{set_name}"] = len(rows)

    per_problem = pd.read_csv(root / "data/metrics/per_problem.csv")
    merged = per_problem.merge(
        combos, left_on=["set", "scenario", "problem"], right_on=["set", "scenario", "problem_id"]
    )
    _check(len(merged) == len(per_problem), "per_problem.csv não casa 1:1 com as combinações")
    pairs = {
        "wa_declared": "wa_detected_declared",
        "wa_corrected": "wa_detected_corrected",
        "mutants_declared": "mutants_detected_declared",
        "mutants_corrected": "mutants_detected_corrected",
    }
    with_suite = merged[merged["has_suite_y"]]
    for metric_col, ours in pairs.items():
        diff = with_suite[with_suite[metric_col] != with_suite[ours]]
        _check(diff.empty, f"per_problem.{metric_col} difere em {len(diff)} combinações")
    checks["per_problem_csv"] = len(per_problem)
    return checks


# ------------------------------------------------------------------------------------------ main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("."), help="raiz do repositório")
    parser.add_argument("--output", type=Path, default=Path("data/analysis"))
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.output if args.output.is_absolute() else root / args.output

    problem_ids = sorted(p.name for p in (root / "data/dataset/problems").iterdir() if p.is_dir())
    _check(len(problem_ids) == 200, f"{len(problem_ids)} problemas em data/dataset/problems")

    print("problemas e WAs...", flush=True)
    problems, was = build_problems(root, problem_ids)
    print("mutantes (reconstrução dos operadores)...", flush=True)
    mutants = build_mutants(root, problem_ids)
    print("tentativas de geração...", flush=True)
    attempts, suites = build_attempts(root, problem_ids)
    print("avaliação (combinações, testes, alvos)...", flush=True)
    combos, tests, targets = build_evaluation(
        root, problem_ids, _official_inputs(root, problem_ids)
    )
    print("conferências...", flush=True)
    checks = cross_check(root, combos, targets)

    tables = {
        "problems": problems,
        "wa": was,
        "mutants": mutants,
        "suites": suites,
        "attempts": attempts,
        "combinations": combos,
        "tests": tests,
        "targets": targets,
    }
    out.mkdir(parents=True, exist_ok=True)
    report = {"tables": {}, "checks": checks}
    for name, df in tables.items():
        path = out / f"{name}.parquet"
        df.to_parquet(path, index=False)
        report["tables"][name] = {"rows": len(df), "columns": list(df.columns)}
        print(f"  {path.relative_to(root)}: {len(df)} linhas", flush=True)
    (out / "build_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("ok: todas as conferências passaram")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckFailed as error:
        print(f"ERRO de conferência: {error}", file=sys.stderr)
        sys.exit(1)
