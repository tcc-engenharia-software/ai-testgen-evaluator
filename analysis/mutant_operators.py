"""Reconstrução do operador de cada mutante (o generation.json nunca foi empacotado).

A geração de mutantes é determinística: os candidatos de 1ª ordem saem de ``find_sites`` e
``first_order_candidates`` do módulo ``mutation``, e os de 2ª e 3ª ordem são combinações dos de 1ª
ordem aceitos (``higher_order.combine``). Aqui o mesmo fluxo é refeito sobre o ``AC_ref.cpp`` e cada
``Mutant_N.cpp`` é casado pelo texto exato com um candidato. Nada é aproximado: um mutante que não
case com nenhum candidato fica com ``order`` nulo e ``matched`` falso, e o total por operador é
conferido contra o ``operator_distribution`` de ``manifests/mutation_report.json``.
"""

from __future__ import annotations

import json
from itertools import combinations, pairwise
from pathlib import Path

from mutation.candidates import first_order_candidates
from mutation.higher_order import combine
from mutation.operators import apply
from mutation.sites import find_sites

MAX_ORDER = 3


def _line_of(source_bytes: bytes, byte: int) -> int:
    return source_bytes.count(b"\n", 0, byte) + 1


def _change(source: str, site, operator, variant) -> dict:
    """Uma mudança de 1ª ordem descrita: operador, variante, local, trecho original e o novo."""
    raw = source.encode("utf-8")
    mutated = apply(source, site, operator, variant).encode("utf-8")
    new_end = site.end_byte + (len(mutated) - len(raw))
    return {
        "operator": operator.value,
        "variant": variant,
        "site_kind": site.kind.value,
        "node_type": site.node_type,
        "parent_operator": site.parent_operator,
        "line": _line_of(raw, site.start_byte),
        "original": raw[site.start_byte : site.end_byte].decode("utf-8"),
        "replacement": mutated[site.start_byte : new_end].decode("utf-8"),
    }


def _mutant_files(folder: Path) -> list[tuple[int, Path]]:
    found = []
    for path in folder.glob("Mutant_*.cpp"):
        found.append((int(path.stem.split("_")[1]), path))
    return sorted(found)


def reconstruct_problem(dataset_dir: Path, mutants_dir: Path, problem_id: str) -> list[dict]:
    """Uma linha por mutante do problema, com as mudanças que o produzem (lista vazia: não casou)."""
    source = (dataset_dir / problem_id / "AC_ref.cpp").read_text(encoding="utf-8")
    sites = find_sites(source)
    by_text: dict[str, object] = {}
    for candidate in first_order_candidates(problem_id, source, sites):
        by_text.setdefault(candidate.source, candidate)  # o 1º da sequência, como na geração

    files = _mutant_files(mutants_dir / problem_id)
    texts = {n: path.read_text(encoding="utf-8") for n, path in files}
    found: dict[int, tuple[int, list]] = {}  # n -> (ordem, partes de 1ª ordem)
    for n, text in texts.items():
        if text in by_text:
            found[n] = (1, [by_text[text]])

    # Ordem superior: combinações dos de 1ª ordem aceitos, na ordem em que foram aceitos.
    accepted = [found[n][1][0] for n in sorted(found)]
    pending = {text: n for n, text in texts.items() if n not in found}
    for order in range(2, MAX_ORDER + 1):
        if not pending:
            break
        for parts in combinations(accepted, order):
            sites_of = [p.sites[0] for p in parts]
            spans = sorted((s.start_byte, s.end_byte) for s in sites_of)
            if any(a[1] > b[0] for a, b in pairwise(spans)):
                continue
            text = combine(source, parts)
            if text is not None and text in pending:
                found[pending.pop(text)] = (order, list(parts))
                if not pending:
                    break

    rows = []
    for n, _ in files:
        order, parts = found.get(n, (None, []))
        changes = [_change(source, p.sites[0], *p.operators[0]) for p in parts]
        operators = [c["operator"] for c in changes]
        rows.append(
            {
                "problem_id": problem_id,
                "target": f"Mutant_{n}",
                "matched": order is not None,
                "order": order,
                "operators": "+".join(operators) if operators else None,
                "operator_first": operators[0] if operators else None,
                "changes": json.dumps(changes, ensure_ascii=False),
                "lines": ",".join(str(c["line"]) for c in changes) if changes else None,
                "diff": " ; ".join(f"{c['original']} -> {c['replacement']}" for c in changes)
                or None,
            }
        )
    return rows
