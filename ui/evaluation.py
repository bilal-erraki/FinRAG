from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.metrics import PROCESSED, PUBLIC_SUMMARY, REPORT_FILES, read_aggregates
from ui.style import banner


CSV = "final_comparison.csv"
LABELS = {"vector": "Baseline", "hybrid": "Hybrid", "hybrid_en": "Hybrid + traduction",
          "advanced": "Advanced", "advanced_en": "Advanced + traduction"}
METRICS = {"context_precision": "Context Precision", "context_recall": "Context Recall",
           "faithfulness": "Faithfulness", "answer_relevancy": "Answer Relevancy"}
QUALITY = {"hit_5": "Hit@5", "all_proofs_5": "Preuves complètes @5", "accuracy_planned_40": "Réponses correctes"}
GROUPS = {"Toutes": (), "Langue": ("by_language", {"fr": "Français", "en": "Anglais"}),
          "Catégorie": ("by_category", {"extraction": "Extraction", "comparison": "Comparaison",
                                         "calculation": "Calcul", "unanswerable": "Hors corpus"})}
COLORS = ["#1d486d", "#2b8b7b", "#ad6843", "#756197", "#477f9b"]


def number(value: float | None, decimals: int = 3, factor: float = 1) -> str:
    return "—" if pd.isna(value) else f"{value * factor:.{decimals}f}".replace(".", ",")


@st.cache_data
def load_results(directory: Path, version: tuple) -> tuple[pd.DataFrame, dict]:
    # Les dates et tailles invalident le cache lors d’une nouvelle exportation locale.
    frame = pd.read_csv(directory / CSV).set_index("architecture").loc[list(LABELS)]
    return frame, read_aggregates(directory)


def file_version(path: Path) -> tuple[int, int] | None:
    if path.is_file():
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    return None


def table(frame, columns: dict) -> None:
    st.dataframe(frame, hide_index=True, width="stretch", column_config=columns)


def chart(frame, y: str, legend: str, *, percentage: bool = False, normalized: bool = False) -> None:
    fig = px.bar(frame, x="Architecture", y=y, color=legend, barmode="group",
                 color_discrete_sequence=COLORS, category_orders={"Architecture": list(LABELS.values())},
                 hover_data=["Cas notés"] if "Cas notés" in frame else None)
    fig.update_layout(height=390, bargap=.26, margin=dict(l=6, r=4, t=55, b=12),
                      legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0, title=None),
                      xaxis_title=None, yaxis_title=y)
    if percentage or normalized:
        fig.update_yaxes(range=[0, 1.04], tickformat=".0%" if percentage else ".1f")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "scrollZoom": False})


def quality(frame: pd.DataFrame, details: dict) -> None:
    controls = st.columns(2)
    scope = controls[0].selectbox("Comparer par", GROUPS)
    selection = GROUPS[scope]
    all_rows = []
    if selection:
        axis, options = selection
        group = controls[1].selectbox(scope, options, format_func=options.get)
        for code, label in LABELS.items():
            row = details["architectures"][code][axis][group]
            verdicts = row["verdicts"]
            answerable = row["answerable"]
            all_rows.append({"Architecture": label, "Hit@5": row["hit_5"], "MRR@5": row["mrr_5"],
                             "Preuves complètes @5": row["all_proofs_5"],
                             "Réponses correctes": verdicts.get("correct", 0) / answerable if answerable else None,
                             "Refus corrects": verdicts.get("correct_refusal", 0),
                             "Refus injustifiés": verdicts.get("unjustified_refusal", 0),
                             "Réponses incorrectes acceptées": verdicts.get("incorrect_accepted", 0),
                             "Citations invalides": verdicts.get("invalid_citations", 0)})
        st.caption(f"{row['answerable']} questions répondables et {row['unanswerable']} questions hors corpus par architecture.")
    else:
        columns = {**QUALITY, "mrr_5": "MRR@5", "correct_refusals": "Refus corrects", "unjustified_refusal": "Refus injustifiés",
                   "incorrect_accepted": "Réponses incorrectes acceptées", "invalid_citations": "Citations invalides",
                   "citation_relevance": "Pertinence des citations"}
        all_rows = frame[list(columns)].rename(columns=columns).assign(Architecture=list(LABELS.values())).to_dict("records")
    data = pd.DataFrame(all_rows)
    if data["Hit@5"].notna().any():
        chart(data.melt(id_vars="Architecture", value_vars=list(QUALITY.values()), var_name="Mesure", value_name="Taux"),
              "Taux", "Mesure", percentage=True)
    else:
        chart(data.assign(Mesure="Refus corrects"), "Refus corrects", "Mesure")
    percentages = {name: st.column_config.NumberColumn(format="percent") for name in (*QUALITY.values(), "Pertinence des citations")}
    ordered = ["Architecture", "Hit@5", "MRR@5", "Preuves complètes @5", "Réponses correctes", "Refus corrects",
               "Refus injustifiés", "Réponses incorrectes acceptées", "Citations invalides", "Pertinence des citations"]
    table(data[[key for key in ordered if key in data]], percentages | {"MRR@5": st.column_config.NumberColumn(format="%.3f")})
    st.caption("Hit@5 repère au moins une preuve. La couverture complète exige tous les faits annotés. L’exactitude inclut les montants, les unités et les citations.")


def judge(details: dict) -> None:
    all_rows = []
    for code, label in LABELS.items():
        for key, name in METRICS.items():
            cell = details["architectures"][code]["ragas"][key]
            all_rows.append({"Architecture": label, "Indicateur": name, "Score moyen": cell["mean"],
                             "Cas notés": cell["scored"], "Cas évaluables": cell["eligible"],
                             "Moyenne sur cas communs": cell["paired_mean"], "Cas communs": cell["paired_n"]})
    data = pd.DataFrame(all_rows)
    chart(data, "Score moyen", "Indicateur", normalized=True)
    table(data, {name: st.column_config.NumberColumn(format="%.3f") for name in ("Score moyen", "Moyenne sur cas communs")})
    st.caption(f"RAGAS {details['ragas_version']} · {details['ragas_judge']} · {details['ragas_sample_size']} questions choisies avant l’expérience.")
    st.info("Les scores de contexte utilisent les références répondables. Les scores de réponse portent sur les réponses livrées. Gemini génère et juge, ce qui peut favoriser des formulations similaires.")


def latency(frame: pd.DataFrame, details: dict) -> None:
    scenarios = {"retrieval": "Recherche, cache chaud", "fresh_total": "Total, nouvelle génération",
                 "reused_total": "Total, génération réutilisée", "cold_translation_total": "Total, traduction à froid et nouvelle génération"}
    scenario = st.selectbox("Scénario de latence", scenarios, format_func=scenarios.get)
    duration_rows = frame[[f"{scenario}_median_seconds", f"{scenario}_p95_seconds"]].copy()
    duration_rows.columns = ["Médiane", "P95"]
    duration_rows["Architecture"] = list(LABELS.values())
    chart(duration_rows.melt(id_vars="Architecture", var_name="Statistique", value_name="Secondes"), "Secondes", "Statistique")
    table(duration_rows[["Architecture", "Médiane", "P95"]],
          {stat: st.column_config.NumberColumn(format="%.3f s") for stat in ("Médiane", "P95")})

    cold = details["translation"]["without_cache_seconds"]
    columns = st.columns(2)
    columns[0].metric("Traduction à froid · médiane", f"{number(cold['median'])} s", border=True,
                      help=f"P95 {number(cold['p95'])} s sur {cold['n']} appels enregistrés.")
    for index, code in enumerate(("hybrid_en", "advanced_en")):
        cached = details["architectures"][code]["french_translation_cached"]
        if cached:
            columns[1].caption(f"{LABELS[code]} · traduction en cache, médiane {number(cached['median'], 1, 1000)} ms, P95 {number(cached['p95'], 1, 1000)} ms.")
    st.caption("La traduction à froid a été mesurée une fois par question française. Les nouvelles générations et les sorties réutilisées sont des observations distinctes.")

    names = {"new_calls": "Appels nouveaux", "reused": "Sorties réutilisées", "consumed_tokens": "Tokens",
             "estimated_observed_generation_usd": "Génération estimée (USD)",
             "estimated_unreused_generation_usd": "Estimation sans réutilisation (USD)"}
    costs = frame[list(names)].rename(columns=names).assign(Architecture=list(LABELS.values()))
    table(costs[["Architecture", *names.values()]],
          {label: st.column_config.NumberColumn(format="%.4f") for label in tuple(names.values())[-2:]})
    translation_cost = details["translation"]["estimated_cost_usd"]
    judge_cost = details["ragas_usage"]["estimated_cost_usd"]
    total = frame["estimated_observed_generation_usd"].sum(min_count=1) + translation_cost + judge_cost
    st.caption(f"Coût total estimé {number(total, 4)} USD, dont {number(translation_cost, 4)} USD pour la traduction et {number(judge_cost, 4)} USD pour le juge RAGAS.")


def render() -> None:
    banner("Évaluation des architectures", "Cinq configurations comparées sur un jeu figé de 50 questions en français et en anglais.")
    try:
        version = tuple(file_version(PROCESSED / name) for name in (CSV, PUBLIC_SUMMARY, *REPORT_FILES))
        frame, details = load_results(PROCESSED, version)
    except (OSError, ValueError, KeyError, TypeError):
        st.error("Les résultats expérimentaux sont absents ou illisibles. Restaurez le CSV et les agrégats de l’étape 5.")
        return

    row = frame.loc["hybrid_en"]
    baseline = frame.loc["vector"]
    columns = st.columns(4)
    delta = row.hit_5 - baseline.hit_5
    columns[0].metric("Hit@5", f"{number(row.hit_5, 0, 100)} %", f"{delta * 100:+.1f} pts".replace(".", ","), border=True)
    columns[1].metric("Réponses correctes", f"{number(row.correct, 0)}/{number(row.answerable_evaluated, 0)}", border=True)
    columns[2].metric("Preuves complètes", f"{number(row.all_proofs_5, 0, 100)} %", border=True)
    columns[3].metric("Recherche en cache", f"{number(row.retrieval_median_seconds, 0, 1000)} ms", border=True)
    st.caption("Hybrid + traduction est la configuration recommandée sur ce benchmark. L’écart en points est calculé face au Baseline.")

    sections = {"Qualité et citations": lambda: quality(frame, details), "RAGAS": lambda: judge(details),
                "Latence et coûts": lambda: latency(frame, details)}
    section = st.segmented_control("Indicateurs", sections, default="Qualité et citations", label_visibility="collapsed")
    sections[section or "Qualité et citations"]()
    with st.expander("Périmètre et limites"):
        st.write("Le benchmark couvre trois rapports et un seul exercice. Certaines questions partagent leurs preuves. Les références documentaires ne sont pas exhaustives pour les 870 passages.")
        st.write("RAGAS utilise un sous-ensemble stratifié de huit questions. Les deux scores de réponse ne reposent que sur deux cas communs aux cinq configurations.")
        st.write("Les latences sont celles de l’environnement CPU de l’expérience. Les coûts, estimés à partir des tokens déclarés, peuvent différer de la facturation.")
        st.caption(f"SHA-256 du benchmark · {details['dataset_sha256']}")
    st.download_button("Télécharger le CSV comparatif", (PROCESSED / CSV).read_bytes(), CSV, "text/csv", icon=":material/download:")


if __name__ == "__main__":
    render()
