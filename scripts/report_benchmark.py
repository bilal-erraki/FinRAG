import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "finrag-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import Settings
from src.evaluation.benchmark import ARCHITECTURES, cost, load_benchmark


LABELS = {"vector": "Vectoriel", "hybrid": "Hybride original", "hybrid_en": "Hybride traduit",
          "advanced": "Avancé original", "advanced_en": "Avancé traduit"}
METRIC_LABELS = {"context_precision": "Context Precision", "context_recall": "Context Recall",
                 "faithfulness": "Faithfulness", "answer_relevancy": "Answer Relevancy"}
COLORS = ("#24537A", "#38A086", "#D27A34", "#7D63AD")


def read_report(path, digest):
    if not path.is_file():
        return {}
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["configuration"]["dataset_sha256"] != digest:
        raise ValueError(f"Rapport lié à un autre benchmark : {path.name}")
    return report


def comparison_rows(ret, gen, ragas, count_answerable, count_unanswerable):
    for name in ARCHITECTURES:
        retrieval = ret.get("configurations", {}).get(name, {}).get("summary", {})
        generation = gen.get("configurations", {}).get(name, {}).get("summary", {})
        metrics = ragas.get("configurations", {}).get(name, {}).get("summary", {}).get("metrics", {})
        verdicts = generation.get("reviewed_verdicts", {})
        attempted = generation.get("evaluated", 0)
        delivered = generation.get("delivered", 0)
        answered_count = generation.get("answerable_evaluated", 0)
        citation_count = generation.get("citations_total", 0)
        numeric_count = generation.get("numeric_evaluable", 0)
        ret_times = retrieval.get("latency_seconds", {}).get("total", {})
        fresh = generation.get("total_warm_fresh_seconds", {})
        reused = generation.get("total_warm_reused_seconds", {})
        cold = generation.get("total_cold_translation_fresh_seconds", {})
        count = retrieval.get("answerable_evaluated", 0)
        priced = gen.get("configuration", {}).get("gemini_model") == "gemini-3.5-flash-lite"
        yield {
            "architecture": name, "retrieval_cases": retrieval.get("tested", 0), "retrieval_answerable_cases": count,
            "hit_1": retrieval.get("hit_rate", {}).get("1"), "hit_3": retrieval.get("hit_rate", {}).get("3"),
            "hit_5": retrieval.get("hit_rate", {}).get("5"), "mrr_5": retrieval.get("mrr_5"),
            "all_proofs_5": retrieval.get("all_proofs_5"),
            "candidate_all_proofs_rate": retrieval.get("candidate_all_proofs", 0) / count if count else None,
            "retrieval_median_seconds": ret_times.get("median"), "retrieval_p95_seconds": ret_times.get("p95"),
            "generation_evaluated": attempted, "answerable_evaluated": generation.get("answerable_evaluated", 0),
            "unanswerable_evaluated": generation.get("unanswerable_evaluated", 0),
            "correct": verdicts.get("correct", 0), "accuracy_planned_40": verdicts.get("correct", 0) / count_answerable if attempted else None,
            "incorrect_accepted": verdicts.get("incorrect_accepted", 0), "unjustified_refusal": verdicts.get("unjustified_refusal", 0),
            "incorrect_rate_among_delivered": verdicts.get("incorrect_accepted", 0) / delivered if delivered else None,
            "unjustified_refusal_rate_evaluable": verdicts.get("unjustified_refusal", 0) / answered_count if answered_count else None,
            "correct_refusals": verdicts.get("correct_refusal", 0),
            "correct_refusal_rate_planned_10": verdicts.get("correct_refusal", 0) / count_unanswerable if attempted else None,
            "invalid_citations": verdicts.get("invalid_citations", 0), "api_errors": generation.get("api_errors", 0),
            "invalid_citation_rate_evaluable": verdicts.get("invalid_citations", 0) / attempted if attempted else None,
            "citation_relevance": generation.get("citations_relevant", 0) / citation_count if citation_count else None,
            "numeric_accuracy": generation.get("numeric_correct", 0) / numeric_count if numeric_count else None,
            "new_calls": generation.get("generation_live", 0), "reused": generation.get("generation_reused", 0),
            "fresh_total_median_seconds": fresh.get("median"), "fresh_total_p95_seconds": fresh.get("p95"),
            "reused_total_median_seconds": reused.get("median"), "reused_total_p95_seconds": reused.get("p95"),
            "cold_translation_total_median_seconds": cold.get("median"), "cold_translation_total_p95_seconds": cold.get("p95"),
            "consumed_tokens": generation.get("new_tokens", {}).get("total_token_count"),
            "estimated_observed_generation_usd": cost(generation.get("new_tokens", {}), flash_lite=priced),
            "estimated_unreused_generation_usd": cost(generation.get("unreused_equivalent_tokens", {}), flash_lite=priced),
            **{metric: metrics.get(metric, {}).get("mean") for metric in METRIC_LABELS},
            **{metric + "_n": metrics.get(metric, {}).get("scored", 0) for metric in METRIC_LABELS},
            **{metric + "_paired": metrics.get(metric, {}).get("paired_mean") for metric in METRIC_LABELS},
        }


def value(number, decimals=3):
    return "—" if number is None else f"{number:.{decimals}f}".replace(".", ",")


def percent(number):
    return "—" if number is None else f"{number:.1%}".replace(".", ",").replace("%", " %")


def format_count(count, denominator):
    return f"{count}/{denominator}" if denominator else "—"


def save_figure(fig, dest):
    fig.savefig(dest, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def charts(rows, output):
    matplotlib.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    labels = [LABELS[row["architecture"]] for row in rows]
    x = np.arange(len(labels))
    width = .21
    fig, ax = plt.subplots(figsize=(9.0, 4.2), layout="constrained")
    for j, (field, label) in enumerate((('hit_5', 'Au moins une preuve'), ('all_proofs_5', 'Toutes les preuves'),
                                       ('accuracy_planned_40', 'Réponses correctes / 40'))):
        heights = [np.nan if row[field] is None else 100 * row[field] for row in rows]
        bars = ax.bar(x + (j - 1) * width, heights, width=width, color=COLORS[j], label=label)
        ax.bar_label(bars, labels=["" if not np.isfinite(v) else f"{v:.1f}".replace(".", ",") for v in heights],
                     padding=3, fontsize=8)
    ax.set(title="FinRAG · Couverture documentaire et exactitude", ylabel="Part des 40 questions répondables (%)",
           xticks=x, xticklabels=labels, ylim=(0, 115))
    ax.grid(axis="y", alpha=.18)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=9)
    save_figure(fig, output / "benchmark_quality.png")

    fig, axes = plt.subplots(ncols=2, figsize=(10.4, 4.2), layout="constrained")
    for ax, prefix, title in ((axes[0], "retrieval", "Recherche, traduction en cache"),
                              (axes[1], "fresh_total", "Total avec nouvelle génération")):
        for j, (suffix, name) in enumerate((("median_seconds", "Médiane"), ("p95_seconds", "P95"))):
            heights = [row[f"{prefix}_{suffix}"] or np.nan for row in rows]
            ax.plot(x, heights, "o-" if j == 0 else "s--", label=name, color=COLORS[j], linewidth=1.8)
        ax.set(title=title, ylabel="Secondes (échelle log)", yscale="log", xticks=x, xticklabels=labels)
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", which="both", alpha=.18)
        ax.legend(frameon=False)
    save_figure(fig, output / "benchmark_latency.png")

    if any(row[name] is not None for row in rows for name in METRIC_LABELS):
        fig, ax = plt.subplots(figsize=(10.2, 4.4), layout="constrained")
        small_width = .17
        for j, (field, name) in enumerate(METRIC_LABELS.items()):
            heights = [np.nan if row[field] is None else row[field] for row in rows]
            bars = ax.bar(x + (j - 1.5) * small_width, heights, width=small_width, color=COLORS[j], label=name)
            text = ["" if row[field] is None else f"n={row[field + '_n']}" for row in rows]
            ax.bar_label(bars, labels=text, padding=2, fontsize=8)
        ax.set(title="FinRAG · RAGAS, moyenne et couverture", ylabel="Score moyen", ylim=(0, 1.17),
               xticks=x, xticklabels=labels)
        ax.legend(loc="upper center", ncol=4, frameon=False, fontsize=9)
        ax.grid(axis="y", alpha=.18)
        save_figure(fig, output / "benchmark_ragas.png")


def write_markdown(ret, gen, ragas, rows, output, recommend, rationale):
    corrected = sum(run.get("review", run["evaluation"])["verdict"] != run["evaluation"]["verdict"]
                    for item in gen.get("configurations", {}).values() for run in item["runs"])
    lines = ["# FinRAG · Évaluation expérimentale", "", f"Benchmark figé `{ret['configuration']['dataset_sha256']}`.",
             "Les références reposent sur les PDF officiels et les identifiants des passages Qdrant. Les anciens cas servent au développement.", "",
             "## Recherche et réponses", "",
             "| Architecture | Hit@5 | MRR@5 | Toutes les preuves @5 | Correctes / 40 | Incorrectes | Refus injustifiés | Refus hors corpus / 10 | Citations invalides | Pertinence des citations |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {LABELS[row['architecture']]} | {percent(row['hit_5'])} | {value(row['mrr_5'])} | {percent(row['all_proofs_5'])} | "
                     f"{format_count(row['correct'], 40 if row['generation_evaluated'] else 0)} | {row['incorrect_accepted']} | {row['unjustified_refusal']} | "
                     f"{format_count(row['correct_refusals'], 10 if row['generation_evaluated'] else 0)} | {row['invalid_citations']} | {percent(row['citation_relevance'])} |")
    lines += ["", "Hit Rate et MRR portent sur la première preuve annotée. La couverture complète exige une source par fait requis, "
              "donc plusieurs passages lorsque aucun passage ne contient toutes les données. Les annotations ne sont pas exhaustives sur les 870 passages. Recall@5 documentaire est laissé vide.",
              f"L’exactitude combine les montants et unités attendus avec les preuves citées. La revue des sources a corrigé {corrected} verdicts. "
              "Les vérifications complémentaires sont enregistrées à part dans le JSON. "
              "Les erreurs de fournisseur ne sont pas des refus. Les dénominateurs 40 et 10 représentent le plan d’expérience.",
              "", "| Architecture | Questions avec sortie évaluée / 50 | Répondables évaluées / 40 | Hors corpus évaluées / 10 | Exactitude numérique parmi les réponses livrées | Erreurs API finales |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {LABELS[row['architecture']]} | {row['generation_evaluated']}/50 | {row['answerable_evaluated']}/40 | "
                     f"{row['unanswerable_evaluated']}/10 | {percent(row['numeric_accuracy'])} | {row['api_errors']} |")
    lines += ["", "![Couverture et exactitude](benchmark_quality.png)", "", "## Latence et consommation", "",
              "| Architecture | Recherche méd. / P95 (s) | Total nouvelle génération méd. / P95 (s) | Total avec réutilisation méd. / P95 (s) | Appels nouveaux / réutilisés | Tokens déclarés | Coût estimé USD |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {LABELS[row['architecture']]} | {value(row['retrieval_median_seconds'])} / {value(row['retrieval_p95_seconds'])} | "
                     f"{value(row['fresh_total_median_seconds'])} / {value(row['fresh_total_p95_seconds'])} | "
                     f"{value(row['reused_total_median_seconds'])} / {value(row['reused_total_p95_seconds'])} | "
                     f"{row['new_calls']} / {row['reused']} | {row['consumed_tokens'] or '—'} | {value(row['estimated_observed_generation_usd'], 4)} |")
    lines += ["", "| Composant par architecture | Vectorielle | BM25 | RRF | Reranking | Traduction en cache | Gemini, appels nouveaux |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in ARCHITECTURES:
        rt = ret.get("configurations", {}).get(name, {}).get("summary", {}).get("latency_seconds", {})
        gt = gen.get("configurations", {}).get(name, {}).get("summary", {}).get("generation_seconds", {})
        components = [rt.get(key, {}) for key in ("vector", "bm25", "rrf", "reranking", "translation")] + [gt]
        cells = [f"{value(c['median'] * 1000, 1)} / {value(c['p95'] * 1000, 1)}" if c.get("median") is not None else "—"
                 for c in components]
        lines.append(f"| {LABELS[name]} | " + " | ".join(cells) + " |")
    translation = ret.get("translation", {})
    times = translation.get("without_cache_seconds", {})
    judge = ragas.get("judge_usage", {})
    accounted = [row["estimated_observed_generation_usd"] for row in rows if row["estimated_observed_generation_usd"] is not None]
    phases = [*accounted, translation.get("estimated_cost_usd"), judge.get("estimated_cost_usd")]
    total_estimate = sum(amount for amount in phases if amount is not None) if any(amount is not None for amount in phases) else None
    lines += ["", f"Traduction froide des questions françaises · {times.get('n', 0)} appels mesurés, médiane {value(times.get('median'))} s, "
              f"P95 {value(times.get('p95'))} s et surcoût partagé de {value(translation.get('estimated_cost_usd'), 5)} USD. Les questions anglaises sont transmises directement à BM25.",
              "Les temps par composant sont donnés en millisecondes sous la forme médiane / P95. Le P95 utilise une interpolation linéaire.",
              "Les totaux chauds additionnent le retrieval mesuré et la génération ou la réutilisation observée. Le CSV contient aussi les totaux avec le coût temporel de la traduction froide "
              "et l’estimation sans réutilisation des générations. Les délais d’appel incluent les attentes et reprises temporaires de quota observées. "
              f"Le coût cumulé enregistré est estimé à {value(total_estimate, 4)} USD, hors appels de mise au point. Les prix indiquent un tarif de référence et peuvent différer de la facturation.",
              "", "![Latences comparées](benchmark_latency.png)", "", "## RAGAS", "",
              "| Architecture | Context Precision | Context Recall | Faithfulness | Answer Relevancy |", "| --- | ---: | ---: | ---: | ---: |"]
    for row in rows:
        metrics = " | ".join(f"{value(row[key])} ({row[key + '_n']})" for key in METRIC_LABELS)
        lines.append(f"| {LABELS[row['architecture']]} | {metrics} |")
    lines.extend(["", "Les parenthèses indiquent les nombres de scores disponibles. Le sous-ensemble de huit cas a été figé avant les essais, avec un cas par catégorie et langue. "
                  "Context Precision note le classement des passages pertinents et Context Recall estime la couverture des faits de la réponse de référence. "
                  "Ces deux métriques sont calculables sur six références répondables au maximum. Faithfulness vérifie que les affirmations des réponses livrées sont étayées par le contexte. "
                  "Answer Relevancy mesure la proximité avec la question posée.",
                  "Les refus, erreurs et scores manquants sont identifiés dans le JSON. Les moyennes sur les seuls cas communs aux cinq configurations sont enregistrées sous `paired_mean`.",
                  f"Le juge est `{ragas.get('configuration', {}).get('judge_model', 'indisponible')}` via RAGAS 0.4.4, avec température 0 et une limite de 1 536 tokens. "
                  "Answer Relevancy utilise une question générée par réponse et des embeddings E5 locaux avec le préfixe `query: `. "
                  f"Le modèle partagé avec le générateur peut favoriser des formulations ou des jugements similaires. Le coût estimé du juge est de {value(judge.get('estimated_cost_usd'), 4)} USD. "
                  "L’exactitude des nombres et la vérification des sources complètent ces scores.", ""])
    if (output / "benchmark_ragas.png").is_file():
        lines.extend(["![Scores RAGAS et couverture](benchmark_ragas.png)", ""])
    lines.extend(["## Catégories et langues", "", "Les cellules indiquent Hit@5 / correctes / refus justifiés. Pour les cas hors corpus, Hit@5 est sans objet.",
                  "", "| Groupe | " + " | ".join(LABELS[name] for name in ARCHITECTURES) + " |", "| --- | --- | --- | --- | --- | --- |"])
    for axis, categories in (("category", ("extraction", "comparison", "calculation", "unanswerable")), ("language", ("fr", "en"))):
        for group in categories:
            items = []
            for arch in ARCHITECTURES:
                rg = ret.get("configurations", {}).get(arch, {}).get(f"by_{axis}", {}).get(group, {})
                gg = gen.get("configurations", {}).get(arch, {}).get(f"by_{axis}", {}).get(group, {})
                statuses = gg.get("reviewed_verdicts", {})
                items.append(f"{percent(rg.get('hit_rate', {}).get('5'))} / {statuses.get('correct', 0)} / {statuses.get('correct_refusal', 0)}")
            lines.append(f"| {group} | " + " | ".join(items) + " |")
    lines.extend(["", "## Recommandation", "", f"**{LABELS[recommend]}**. {rationale}" if recommend else
                  "La recommandation est formulée après examen des mesures, de leur couverture et des coûts.", "",
                  "Le corpus couvre trois entreprises et un exercice. Les résultats par catégorie portent sur 10 à 20 questions. "
                  "Les temps de recherche dépendent du matériel et le coût marginal d’une traduction à froid est partagé entre les deux variantes traduites.", "",
                  "[Commandes de reproduction](../../README.md#étape-5--évaluation-expérimentale-et-ragas) · "
                  "[Détail du retrieval](benchmark_retrieval.json) · [Détail de la génération](benchmark_generation.json) · "
                  "[Scores RAGAS](ragas_evaluation.json) · [CSV comparatif](final_comparison.csv)", ""])
    (output / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Produit le tableau, les graphiques et le rapport du benchmark.")
    parser.add_argument("--recommend", choices=ARCHITECTURES)
    parser.add_argument("--rationale", default="")
    args = parser.parse_args()
    cases, digest = load_benchmark()
    output = Settings.from_env().processed_dir
    ret, gen, ragas = (read_report(output / name, digest) for name in
                      ("benchmark_retrieval.json", "benchmark_generation.json", "ragas_evaluation.json"))
    if not ret:
        raise SystemExit("Le rapport de retrieval manque.")
    n = sum(case["answerable"] for case in cases)
    rows = list(comparison_rows(ret, gen, ragas, n, len(cases) - n))
    with (output / "final_comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    charts(rows, output)
    write_markdown(ret, gen, ragas, rows, output, args.recommend, args.rationale)


if __name__ == "__main__":
    main()
