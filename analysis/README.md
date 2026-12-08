# Base de análise exploratória

Esta pasta junta os JSONs do experimento (dataset, mutantes, suítes, tentativas de geração e
avaliação) em **8 tabelas Parquet**, ligadas por chave, para explorar os resultados com pandas,
DuckDB ou qualquer ferramenta que leia Parquet.

Ela fica **fora do pipeline**: não é módulo de `src/`, não entra no `python -m cli check`, e os
números do TCC continuam saindo de `python -m metrics compute`. Se um achado daqui virar resultado
no texto, a métrica correspondente passa para o módulo `metrics`.

## Como gerar

Pré-requisito: as pastas descompactadas em `data/` (`dataset/`, `mutants/`, `suites/`,
`evaluation/` e `metrics/`), como descrito no README de cada módulo. Na raiz do repositório:

```bash
docker compose run --rm -v ./analysis:/app/analysis:ro app python analysis/build_tables.py
```

O `-v ./analysis:/app/analysis:ro` deixa o container ler esta pasta, que não está montada por
padrão. A saída vai para `data/analysis/` (ignorada pelo Git): uma tabela `.parquet` por arquivo
e um `build_report.json` com o número de linhas e as colunas de cada tabela. Para gerar de novo,
basta rodar o mesmo comando, que sobrescreve tudo.

O script **só grava se todas as conferências passarem**. Se alguma falhar, ele para com
`ERRO de conferência: ...` e código 1. As conferências são:

- a suíte remontada de cada uma das 3.000 combinações tem o mesmo SHA-256 gravado na avaliação;
- os alvos batem 1:1 com o `results.csv` de cada conjunto (compilou, detectado nos dois oráculos);
- as contagens de detecção por combinação batem com `data/metrics/per_problem.csv`;
- os operadores reconstruídos dos mutantes batem com o total por operador e por ordem de
  `manifests/mutation_report.json`.

## O notebook

`exploracao.ipynb` percorre a análise por eixos, cada um com um gráfico e a tabela dos números:

0. preparação;
1. panorama, com conferência do TDF e do MS contra `data/metrics/metrics.csv`;
2. detecção por modelo e cenário nos dois oráculos;
3. complementaridade entre os modelos;
4. operadores de mutação;
5. dificuldade (rating e macrocategoria);
6. qualidade do oráculo;
7. eficiência dos testes;
8. custo e esforço;
9. WAs que escapam;
10. análise de casos de borda escrita pelo modelo;
11. próximas perguntas.

Ele só lê os Parquet de `data/analysis/` e não executa código C++, então roda fora do container,
num ambiente Python à parte (fora da pasta do repositório). No terminal do WSL, uma vez:

```bash
python3 -m venv ~/.venvs/tcc-analise
~/.venvs/tcc-analise/bin/pip install -r analysis/requirements.txt
```

Para abrir, escolha uma das opções:

- **Jupyter no navegador:** `~/.venvs/tcc-analise/bin/jupyter lab analysis/exploracao.ipynb` e
  abra o endereço `http://localhost:8888/...` que ele imprimir.
- **VS Code:** abra `analysis/exploracao.ipynb` e escolha `~/.venvs/tcc-analise/bin/python`
  como kernel.

Rode as células em ordem: "Run All" executa tudo em menos de um minuto. A primeira célula de código
procura `data/analysis/` subindo a partir da pasta atual, então o notebook funciona aberto de
`analysis/` ou da raiz. O arquivo é versionado **sem saídas**, porque elas carregariam números dos
dados. Antes de commitar, use "Clear All Outputs".

## As tabelas

| Tabela | Linhas | Uma linha por | Chave |
|---|---|---|---|
| `problems` | 200 | problema | `problem_id` |
| `wa` | 20.000 | solução errada (WA) do dataset | `problem_id`, `target` |
| `mutants` | 20.000 | mutante | `problem_id`, `target` |
| `suites` | 2.400 | suíte final de cada modelo (4 × 200 × 3) | `model`, `problem_id`, `scenario` |
| `attempts` | 4.013 | tentativa de geração (inclui as respostas barradas) | `model`, `problem_id`, `scenario`, `kind`, `attempt` |
| `combinations` | 3.000 | conjunto × cenário × problema avaliado | `set`, `scenario`, `problem_id` |
| `tests` | 29.385 | teste de uma suíte avaliada | `set`, `scenario`, `problem_id`, `test_index` |
| `targets` | 588.800 | alvo (WA ou mutante) contra uma suíte | `set`, `scenario`, `problem_id`, `target` |

Os **conjuntos** (`set`) são `slm`, `gpt`, `gemini`, `claude` e `slm-attempt1` (a 1ª tentativa do
SLM, avaliada à parte). Os **cenários** (`scenario`) são `black_box` (caixa-preta: só o enunciado),
`white_box` (caixa-branca: só o código) e `hybrid` (híbrido: os dois).

Como as tabelas se ligam:

```
problems ─┬─ wa, mutants ──────────────── (problem_id, target) ── targets
          └─ combinations ─┬─ tests ─────  (set, scenario, problem_id[, test_index])
                           └─ targets
suites, attempts ── (model, problem_id, scenario) ── combinations.model
```

`combinations.model` é o modelo que gerou a suíte (`slm-attempt1` tem `model = slm`). Para ligar
`attempts` a `slm-attempt1`, filtre `attempt == 1`.

### `problems`

Metadados do problema: `name`, `cf_contest_id`, `cf_index`, `rating`, `tags` (separadas por `|`),
`n_tags`, `macrocategoria`, `time_limit_s`, `memory_limit_bytes`, `dataset_split_origem`,
`is_description_translated`. Contagens: `num_wa_brutos_disponiveis`, `n_wa`, `n_mutants`,
`n_public_tests` (os exemplos do enunciado), `n_private_tests`, `n_generated_tests`. Da solução
de referência (AC): `ac_lines`, `ac_bytes`, `ac_mutation_sites` (quantos pontos do código
aceitam algum operador de mutação), `ac_max_cpu_time_s`, `ac_max_memory_bytes` e `ac_standard`.
Do enunciado: `statement_chars`, `statement_changed_rev2` (corrigido na revisão 2),
`statement_change_origin` e `statement_reviewed_kept` (revisado e mantido).

### `wa`

Como cada WA falha nos testes oficiais: `official_verdict`, `official_tests_run` e o teste que
decidiu (`deciding_group`, `deciding_index`). Também traz `stable`, `standard_used`,
`max_cpu_time_s`, `max_memory_bytes`, `source_index` (posição no dataset original), `lines` e
`bytes`.

### `mutants`

O operador de cada mutante, **reconstruído**. O registro da geração (`generation.json`) nunca foi
empacotado, mas a geração é determinística: `mutant_operators.py` refaz os candidatos sobre o
`AC_ref.cpp` com o código do próprio módulo `mutation` e casa cada `Mutant_N.cpp` pelo texto
exato. Os 20.000 casaram.

- `order` é a ordem do mutante (1, 2 ou 3 mudanças).
- `operators` lista os operadores, como `ROR` ou `ROR+UOI` (ROR, AOR, LCR, ABS e UOI).
- `operator_first` é o operador da primeira mudança.
- `lines` diz em que linhas do AC estão as mudanças.
- `diff` resume cada mudança como `original -> novo`.
- `changes` traz o detalhe em JSON: variante, tipo de local, operador da expressão-mãe.

### `suites` e `attempts`

`suites` resume a suíte final de cada modelo: `suite_status`, `accepted_attempt`, `accepted_phase`,
tamanho gerado, entradas duplicadas descartadas e o motivo de fechamento manual. Só entram as
suítes **em vigor**. Para o SLM, isso inclui as 392 combinações da revisão 1 que não foram
refeitas (`tree = suites/slm-rev1`).

`attempts` tem uma linha por chamada ao modelo nas suítes em vigor. `kind` é `attempt` ou
`barred` (resposta sem raciocínio, pedida de novo; `barred_reason`). Colunas:

- tempo e uso: `latency_s` (no SLM, a duração total informada pelo Ollama), `input_tokens`,
  `cached_input_tokens`, `output_tokens`, `reasoning_tokens` (só LLMs) e `cost_usd` (só LLMs);
- resposta: `finish_status`, `parse_ok`, `parse_failure`, `n_tests_returned`, contagens de
  problemas no parse (`abbreviated_tests`, `duplicate_inputs`, `empty_tests`, `example_copies`,
  `conflicting_outputs`) e `edge_cases_analysis`, o texto em que o modelo descreve os casos de
  borda;
- só no SLM: `template` (`solution` ou `prediction`), `phase`, `seed`, `temperature`,
  `hardware_label` e a execução da solução gerada (`execution_outcome`, `public_tests_passed`,
  `inputs_kept`, `inputs_discarded`);
- `failure` e `detail` vêm do resumo da tentativa no `suite.json`.

### `combinations`

Uma linha por suíte avaliada:

- `has_suite` e `no_suite_reason`: as combinações sem suíte (3 `discarded_manual` do Claude e
  53 `attempt_without_tests` do `slm-attempt1`) têm `has_suite = false` e nenhum teste ou alvo;
- origem: `suite_tree`, `suite_status`, `suite_attempt`, `suite_size`;
- o AC contra a suíte: `ac_approved`, `ac_tests_passed`, `ac_tests_wrong_output` (oráculo
  errado), `ac_tests_runtime_error` (entrada inválida), `ac_tests_unstable`,
  `corrected_oracle_tests` e `corrected_oracle_excluded`;
- detecções nos dois oráculos: `wa_detected_declared|corrected` e
  `mutants_detected_declared|corrected`, de 0 a 100 cada;
- `elapsed_s`: tempo de parede da execução da combinação.

### `tests`

Cada teste com:

- `input`, `expected_output` (o esperado declarado pelo modelo) e `ac_output` (o que o AC
  imprimiu);
- `ac_verdict` (`passed`, `wrong_output` ou `runtime_error`), `ac_error_kind`, `ac_unstable`,
  `ac_cpu_time_s` e `ac_peak_memory_bytes`;
- `oracle_correct`: o AC passou, ou seja, o esperado declarado estava certo;
- tamanhos: `input_bytes`, `input_lines` e `expected_bytes`;
- `input_in_public_tests` (a entrada é igual a um exemplo do enunciado) e
  `input_in_official_tests` (igual a qualquer teste oficial), comparando sem os espaços das
  pontas;
- `first_detects_{wa|mutant}_{declared|corrected}`: quantos alvos este teste foi **o primeiro** a
  detectar.

### `targets`

Cada alvo contra uma suíte: `kind` (`wa` ou `mutant`), `compiled`, `tests_run`,
`n_unstable_tests` e, para cada oráculo (`declared` e `corrected`), `*_detected`, `*_test_index`
(o teste que detectou) e `*_verdict` (`wrong_output`, `RE`, `TLE` ou `MLE`).

## Cuidados na leitura

- **A execução dos alvos para no primeiro teste que falha.** `targets.*_test_index` é o
  *primeiro* teste que detectou o alvo, não o único. Por isso `tests.first_detects_*` mede a
  ordem dos testes e não "quantos alvos este teste detectaria sozinho". Essa matriz teste × alvo
  completa não existe nos dados.
- **Dois oráculos.** `declared` usa a saída esperada que o modelo declarou. `corrected` troca
  essa saída pela do AC e exclui os testes em que o AC dá erro de execução. As métricas com `*`
  (TDF\*, MS\*) usam o `corrected`.
- **`test_index` começa em 0** e é o índice dentro da suíte, igual nas duas tabelas.
- **`slm-attempt1`** é a 1ª tentativa do SLM, mesmo a rejeitada na geração. Ela não é uma suíte
  final, e as comparações entre modelos usam os outros quatro conjuntos.

## Exemplos

```python
import pandas as pd

D = "data/analysis/"
problems = pd.read_parquet(D + "problems.parquet")
targets = pd.read_parquet(D + "targets.parquet")
mutants = pd.read_parquet(D + "mutants.parquet")
tests = pd.read_parquet(D + "tests.parquet")

# Taxa de detecção de mutantes por operador, modelo e cenário (oráculo corrigido)
m = targets[targets.kind == "mutant"].merge(mutants, on=["problem_id", "target"])
m.groupby(["operator_first", "set", "scenario"]).corrected_detected.mean().unstack("set")

# Oráculo correto por faixa de rating (os ratings vão de 1000 a 1600)
t = tests.merge(problems[["problem_id", "rating"]], on="problem_id")
t["faixa"] = pd.cut(t.rating, [0, 1100, 1300, 1500, 1600])
t.groupby(["set", "faixa"], observed=True).oracle_correct.mean().unstack("faixa")
```

Para usar SQL em vez de pandas, o DuckDB lê os arquivos direto:
`SELECT * FROM 'data/analysis/targets.parquet'`.
