#!/usr/bin/env python3
"""Compare measured domain adaptation results and generate an HTML report."""

import argparse
import base64
import html
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from da.data import DOMAINS
from verify_results import expected_jobs

FEW = ("scratch", "full_ft", "partial_ft", "full_ft_aug")
ZERO = ("source_only", "source_aug", "adabn", "multi_full")
BUDGETS = (0, 1, 5, 10, 50)
NAMES = {
    "source_only": "Без адаптации",
    "scratch": "С нуля",
    "full_ft": "Полная донастройка",
    "partial_ft": "Последний блок",
    "full_ft_aug": "Донастройка + аугментация",
    "source_aug": "Аугментация source",
    "adabn": "AdaBN",
    "multi_full": "Несколько source",
}
COLORS = {
    "source_only": "#64748b",
    "scratch": "#777777",
    "full_ft": "#2878b5",
    "partial_ft": "#e17c24",
    "full_ft_aug": "#27966b",
    "source_aug": "#9866bb",
    "adabn": "#d99b2b",
    "multi_full": "#4c956c",
}
CASE = ["source", "target", "seed"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.2,
    }
)


def load_records(root):
    return [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "jobs").glob("*.json"))
    ]


def comparison_rows(cfg, records):
    """Expand shared scratch/multi-source evaluations onto their actual directed comparisons."""
    lookup = {
        (r["group"], r["method"], r["source"], r["target"], r["k"], r["seed"]): r for r in records
    }
    rows = []
    coverage = []
    for group in cfg["groups"]:
        for source in DOMAINS[group]:
            for target in DOMAINS[group]:
                if source == target:
                    continue
                for seed in cfg["seeds"]:
                    baseline = lookup.get((group, "source_only", source, target, 0, seed))
                    for k in BUDGETS:
                        for method in (
                            tuple(
                                m
                                for m in ZERO
                                if m == "source_only" or m in cfg.get("zero_methods", ZERO)
                            )
                            if k == 0
                            else FEW
                        ):
                            origin = (
                                "none"
                                if method == "scratch"
                                else "multi"
                                if method == "multi_full"
                                else source
                            )
                            record = lookup.get((group, method, origin, target, k, seed))
                            common = {
                                "group": group,
                                "source": source,
                                "target": target,
                                "seed": seed,
                                "k": k,
                                "method": method,
                            }
                            coverage.append(
                                {**common, "state": "completed" if record else "missing"}
                            )
                            if record is None:
                                continue
                            row = {
                                **common,
                                "acc": record["acc"],
                                "loss": record["loss"],
                                "train_acc": record.get("train_acc", np.nan),
                                "train_loss": record.get("train_loss", np.nan),
                                "trainable_params": record.get("trainable_params", 0),
                                "n_source": record.get("n_source", 0),
                                "n_labeled": record.get("n_labeled", 0),
                                "n_unlabeled": record.get("n_unlabeled", 0),
                            }
                            row["gap"] = row["train_acc"] - row["acc"]
                            row["gain"] = row["acc"] - baseline["acc"] if baseline else np.nan
                            rows.append(row)
    columns = [
        "group",
        *CASE,
        "k",
        "method",
        "acc",
        "loss",
        "train_acc",
        "train_loss",
        "trainable_params",
        "n_source",
        "n_labeled",
        "n_unlabeled",
        "gap",
        "gain",
    ]
    return pd.DataFrame(rows, columns=columns), pd.DataFrame(coverage)


def common_cases(frame, methods):
    sets = [set(map(tuple, frame[frame.method == method][CASE].to_numpy())) for method in methods]
    shared = set.intersection(*sets) if sets else set()
    if not shared:
        return set()
    seeds = {seed for _, _, seed in shared}
    paired = set.intersection(
        *({(source, target) for source, target, r in shared if r == seed} for seed in seeds)
    )
    return {(source, target, seed) for source, target in paired for seed in seeds}


def select_cases(frame, cases):
    return frame[[tuple(values) in cases for values in frame[CASE].to_numpy()]].copy()


def paired_interval(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return np.nan, np.nan
    margin = t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return float(values.mean() - margin), float(values.mean() + margin)


def summarize(frame, cfg):
    scores = []
    winners = []
    for group in cfg["groups"]:
        for k in BUDGETS:
            methods = (
                tuple(m for m in ZERO if m == "source_only" or m in cfg.get("zero_methods", ZERO))
                if k == 0
                else FEW
            )
            part = frame[(frame.group == group) & (frame.k == k)]
            cases = common_cases(part, methods)
            if not cases:
                winners.append(
                    {
                        "group": group,
                        "k": k,
                        "winner": None,
                        "n_cases": 0,
                        "n_seeds": 0,
                        "interpretation": "Недостаточно сопоставимых результатов",
                    }
                )
                continue
            paired = select_cases(part, cases)
            # First average directed pairs inside each seed. Reused scratch results do not create independent repetitions.
            by_seed = (
                paired.groupby(["seed", "method"])
                .acc.mean()
                .unstack()
                .reindex(columns=methods)
                .dropna()
            )
            ranking = by_seed.mean().sort_values(ascending=False, kind="stable")
            best, second = ranking.index[:2]
            delta = by_seed[best] - by_seed[second]
            low, high = paired_interval(delta)
            ties = [
                m
                for m in ranking.index
                if np.isclose(ranking[m], ranking.iloc[0], rtol=0, atol=1e-12)
            ]
            winner = " / ".join(ties)
            reason = "Наибольшая наблюдаемая средняя точность"
            if len(ties) > 1:
                reason = "Одинаковая наблюдаемая средняя точность"
            elif len(by_seed) < 2:
                reason += "; один seed, устойчивость не оценена"
            elif low <= 0 <= high:
                reason += "; 95% парный интервал против второго метода включает ноль"
            else:
                reason += (
                    "; 95% описательный парный интервал против второго метода не включает ноль"
                )
            winners.append(
                {
                    "group": group,
                    "k": k,
                    "winner": winner,
                    "runner_up": second,
                    "accuracy_pct": float(ranking.iloc[0] * 100),
                    "advantage_pp": float(delta.mean() * 100),
                    "paired_ci95_low_pp": low * 100,
                    "paired_ci95_high_pp": high * 100,
                    "n_cases": len(cases),
                    "n_seeds": len(by_seed),
                    "n_pairs": len({(a, b) for a, b, _ in cases}),
                    "interpretation": reason,
                }
            )
            for method in methods:
                sub = paired[paired.method == method]
                seed_values = by_seed[method]
                scores.append(
                    {
                        "group": group,
                        "k": k,
                        "method": method,
                        "accuracy_pct": float(seed_values.mean() * 100),
                        "sd_pp": float(seed_values.std(ddof=1) * 100),
                        "n_seeds": len(seed_values),
                        "n_cases": len(cases),
                        "train_accuracy_pct": float(sub.train_acc.mean() * 100),
                        "train_test_gap_pp": float(sub.gap.mean() * 100),
                        "train_loss": float(sub.train_loss.mean()),
                        "test_loss": float(sub.loss.mean()),
                        "gain_over_source_pp": float(sub.gain.mean() * 100),
                        "trainable_params": float(sub.trainable_params.mean()),
                    }
                )
    return pd.DataFrame(scores), pd.DataFrame(winners)


def explain(row, scores):
    group, k = row["group"], row["k"]
    winner = row.get("winner")
    if not isinstance(winner, str):
        return "Этот бюджет ещё не имеет общего набора завершённых сравнений для всех обязательных методов."
    if " / " in winner:
        return "Измеренные средние совпали: единственного победителя нет."
    part = scores[(scores.group == group) & (scores.k == k)].set_index("method")
    if k == 0:
        gain = part.loc[winner, "gain_over_source_pp"]
        mechanism = {
            "source_only": "Проверенные методы без меток не превзошли исходную модель по средней точности.",
            "source_aug": "Преобразования исходных изображений расширяют вариации во время обучения.",
            "adabn": "AdaBN меняет только статистики BatchNorm по неразмеченному target train.",
            "multi_full": "Модель видит несколько исходных доменов; target исключён из её обучения.",
        }[winner]
        return (
            mechanism
            + f" Измеренный прирост относительно source-only: {gain:+.2f} п.п. Это сравнение относится к проверенному протоколу; больший объём multi-source также влияет на результат."
        )
    full = part.loc["full_ft"]
    current = part.loc[winner]
    if winner == "partial_ft":
        text = f"Обучается в среднем {current.trainable_params:,.0f} параметров вместо {full.trainable_params:,.0f} при полной донастройке. Заморозка ранних блоков ограничивает изменение исходных признаков."
    elif winner == "full_ft_aug":
        text = "Сильная аугментация меняет представление одних и тех же размеченных изображений, не увеличивая бюджет уникальных меток."
    elif winner == "full_ft":
        gain = current.accuracy_pct - part.loc["scratch", "accuracy_pct"]
        text = f"Разрешено изменение всех блоков. Превосходство над обучением с нуля: {gain:+.2f} п.п.; положительная разница согласуется с пользой исходных признаков в данном протоколе."
    else:
        text = "При заданных числе шагов и learning rate исходное предобучение не дало лучшей средней точности. Это совместимо с отрицательным переносом; влияние инициализации нельзя отделить от выбранных параметров оптимизации одним этим сравнением."
    if np.isfinite(current.train_test_gap_pp):
        text += f" Чистая train accuracy: {current.train_accuracy_pct:.2f}%, test: {current.accuracy_pct:.2f}%, разрыв: {current.train_test_gap_pp:.2f} п.п."
    if winner in ("partial_ft", "full_ft_aug") and np.isfinite(full.train_test_gap_pp):
        text += f" У Full FT разрыв {full.train_test_gap_pp:.2f} п.п."
    return (
        text
        + " Это наблюдения, согласующиеся с возможным объяснением, а не доказательство причинного механизма."
    )


def save_figure(fig, path, note):
    if note:
        fig.text(0.5, 0.008, note, ha="center", color="#b32626", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_curves(frame, group, path, note):
    available = []
    for k in BUDGETS[1:]:
        cases = common_cases(frame[(frame.group == group) & (frame.k == k)], FEW)
        if cases:
            available.append((k, cases))
    if not available:
        return False
    cases = set.intersection(*(case for _, case in available))
    if not cases:
        return False
    sub = select_cases(frame[frame.group == group], cases)
    fig, ax = plt.subplots(figsize=(8, 4.7))
    for method in FEW:
        points = []
        if method != "scratch":
            base = sub[(sub.k == 0) & (sub.method == "source_only")].groupby("seed").acc.mean()
            if len(base):
                points.append((0, base.mean(), base.std()))
        for k, _ in available:
            seed = sub[(sub.k == k) & (sub.method == method)].groupby("seed").acc.mean()
            points.append((k, seed.mean(), seed.std()))
        ax.errorbar(
            [v[0] for v in points],
            [v[1] * 100 for v in points],
            yerr=[0 if pd.isna(v[2]) else v[2] * 100 for v in points],
            marker="o",
            capsize=3,
            label=NAMES[method],
            color=COLORS[method],
        )
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks(BUDGETS, [str(k) for k in BUDGETS])
    ax.set_ylim(0, 103)
    ax.set_xlabel("Размеченных target изображений на класс")
    ax.set_ylabel("Точность на независимом target test, %")
    ax.legend(fontsize=8)
    ax.set_title(f"{group.upper()} | одинаковые пары и seeds: {len(cases)} сравнений")
    save_figure(fig, path, note)
    return True


def main(root):
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    records = load_records(root)
    frame, coverage = comparison_rows(cfg, records)
    scores, winners = summarize(frame, cfg)
    pair_winners = []
    for group in cfg["groups"]:
        for source in DOMAINS[group]:
            for target in DOMAINS[group]:
                if source == target:
                    continue
                subset = frame[
                    (frame.group == group) & (frame.source == source) & (frame.target == target)
                ]
                _, per_pair = summarize(subset, {**cfg, "groups": [group]})
                per_pair["source"] = source
                per_pair["target"] = target
                pair_winners.extend(per_pair.to_dict("records"))
    pair_winners = pd.DataFrame(pair_winners)
    pair_winners.to_csv(root / "winners_by_pair.csv", index=False)
    frame.to_csv(root / "method_comparisons.csv", index=False)
    coverage.to_csv(root / "requirements_coverage.csv", index=False)
    scores.to_csv(root / "scores_by_budget.csv", index=False)
    winners.to_csv(root / "winners_by_budget.csv", index=False)
    verification = (
        json.loads((root / "verification.json").read_text())
        if (root / "verification.json").exists()
        else {}
    )
    complete = bool(
        len(coverage)
        and (coverage.state == "completed").all()
        and len(set(cfg["seeds"])) >= cfg.get("minimum_analysis_seeds", 5)
        and verification.get("passed")
    )
    missing = int((coverage.state != "completed").sum())
    state = {
        "requirements_completed": complete,
        "completed_jobs": len(records),
        "configured_jobs": len(expected_jobs(cfg)),
        "missing_required_comparisons": missing,
        "seeds_planned": cfg["seeds"],
        "required_budgets": BUDGETS,
        "artifact_verification_passed": verification.get("passed", False),
        "analysis_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "minimum_seeds_for_this_scope": cfg.get("minimum_analysis_seeds", 5),
    }
    (root / "requirements.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    note = "" if complete else "ПРОМЕЖУТОЧНЫЕ РЕЗУЛЬТАТЫ — ПОЛНЫЙ ПРОТОКОЛ ЕЩЁ НЕ ЗАВЕРШЁН"
    parts = [
        '<!doctype html><html lang="ru"><meta charset="utf-8"><title>Результаты адаптации домена</title><style>body{font:16px/1.6 system-ui;max-width:1150px;margin:32px auto;padding:0 24px;color:#17233b}table{border-collapse:collapse;font-size:13px;width:100%;margin:16px 0}td,th{padding:7px;border:1px solid #dce3ed;text-align:left}th{background:#edf3fa}img{max-width:100%}section{margin:28px 0}.note{padding:16px;background:#fff3dc;border-left:4px solid #ce8b20}code{background:#eef2f6}</style><h1>Матрицы, точность от бюджета и сравнение методов</h1>'
    ]
    if cfg.get("zero_methods") == ["source_aug", "multi_full"]:
        parts.append(
            '<p class="note">Протокол этого запуска: '
            + html.escape(", ".join(g.upper() for g in cfg["groups"]))
            + "; все 12 направлений, бюджеты 0/1/5/10/50, seeds "
            + html.escape(str(cfg["seeds"]))
            + ". Без целевых меток сравниваются аугментация одного источника и обучение на нескольких источниках. При одном повторе SD и доверительные интервалы не определены.</p>"
        )
    if not complete:
        parts[0] = parts[0].replace(
            '<meta charset="utf-8">',
            '<meta charset="utf-8"><meta http-equiv="refresh" content="60">',
        )
        automatic = root / "automatic_run.json"
        if automatic.exists():
            live = json.loads(automatic.read_text(encoding="utf-8"))
            parts.append(
                "<p>Автоматический расчёт: <b>"
                + html.escape(str(live.get("state", "running")))
                + "</b>. Отчёт обновляется по новым измерениям примерно раз в пять минут; страница перечитывается автоматически. Выполнять команды не требуется.</p>"
            )
            log = root / "execution.log"
            if log.exists():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 65536))
                    tail = stream.read().decode("utf-8", errors="replace")
                messages = [
                    line
                    for line in tail.splitlines()
                    if line.startswith(("Training baseline:", "Source training "))
                    or "__" in line
                    and ": " in line
                ]
                if messages:
                    parts.append("<pre>" + html.escape("\n".join(messages[-2:])) + "</pre>")
    parts.append(
        f'<p class="note">'
        + (
            "Обязательные сравнения завершены и артефакты проверены."
            if complete
            else "Промежуточные измерения. Незавершённые сравнения не считаются итоговым результатом."
        )
        + f" Записей обучения/оценки: {len(records)}/{len(expected_jobs(cfg))}. Отсутствующих обязательных сопоставлений: {missing}. Запланированные seeds: {html.escape(str(cfg['seeds']))}.</p>"
    )
    parts.append(
        "<p>Используются настоящие benchmark-данные. При k=0 донастройка без обновлений совпадает с source-only; scratch без целевых меток не определён. AdaBN использует неразмеченный target train, а не target test. Целевая validation не участвует в выборе checkpoint. Бюджет k означает k уникальных меток каждого класса (10k для Digits, 7k для PACS).</p>"
    )
    folder = root / "plots" / "requirements"
    folder.mkdir(parents=True, exist_ok=True)

    def image(path, caption):
        if path.exists():
            parts.append(
                '<figure><img src="data:image/png;base64,'
                + base64.b64encode(path.read_bytes()).decode()
                + '"><figcaption>'
                + html.escape(caption)
                + "</figcaption></figure>"
            )

    for group in cfg["groups"]:
        parts.append(f"<section><h2>{group.upper()}</h2>")
        base = pd.DataFrame(
            [r for r in records if r["group"] == group and r["method"] == "source_only"]
        )
        if not base.empty:
            domains = DOMAINS[group]
            matrix = (
                base.pivot_table(index="source", columns="target", values="acc").reindex(
                    index=domains, columns=domains
                )
                * 100
            )
            matrix.to_csv(root / f"final_accuracy_matrix_{group}.csv")
            drop = pd.DataFrame(
                np.diag(matrix)[:, None] - matrix.to_numpy(), index=domains, columns=domains
            )
            drop.to_csv(root / f"final_source_drop_{group}.csv")
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
            for ax, table, title in [
                (axes[0], matrix, "Точность, %"),
                (axes[1], drop, "Падение от source test, п.п."),
            ]:
                scale = max(1, float(np.nanmax(np.abs(table.to_numpy()))))
                settings = (
                    {"cmap": "Blues", "vmin": 0, "vmax": 100}
                    if table is matrix
                    else {"cmap": "RdBu_r", "vmin": -scale, "vmax": scale}
                )
                im = ax.imshow(np.ma.masked_invalid(table), **settings)
                fig.colorbar(im, ax=ax, shrink=0.8)
                ax.grid(False)
                ax.set_xticks(range(len(domains)), domains, rotation=35, ha="right")
                ax.set_yticks(range(len(domains)), domains)
                ax.set_xlabel("Целевой домен")
                ax.set_ylabel("Исходный домен")
                ax.set_title(title)
                for i in range(len(domains)):
                    for j in range(len(domains)):
                        if pd.notna(table.iloc[i, j]):
                            value = table.iloc[i, j]
                            color = im.cmap(im.norm(value))
                            luminance = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
                            ax.text(
                                j,
                                i,
                                f"{value:.1f}",
                                ha="center",
                                va="center",
                                fontsize=9,
                                color="white" if luminance < 0.45 else "#17233b",
                            )
            path = folder / f"{group}_matrix.png"
            save_figure(fig, path, note)
            image(
                path,
                "Диагональ — supervised-модель на собственном тесте. Отрицательное падение означает рост точности.",
            )
        path = folder / f"{group}_curves.png"
        if plot_curves(frame, group, path, note):
            image(
                path,
                "Кривые используют одинаковые завершённые пары и seeds на всех показанных бюджетах. Error bars — SD между seeds; при одном seed разброс не оценён.",
            )
        for source in DOMAINS[group]:
            for target in DOMAINS[group]:
                if source == target:
                    continue
                part = frame[(frame.source == source) & (frame.target == target)]
                path = folder / f"{group}_{source}_to_{target}.png"
                if plot_curves(part, group, path, note):
                    image(path, f"{source} → {target}: точность от числа меток")
                    table = pair_winners[
                        (pair_winners.group == group)
                        & (pair_winners.source == source)
                        & (pair_winners.target == target)
                    ].copy()
                    table["winner"] = table.winner.map(
                        lambda value: (
                            "Нет полного сравнения"
                            if not isinstance(value, str)
                            else " / ".join(NAMES.get(m, m) for m in value.split(" / "))
                        )
                    )
                    columns = [
                        c
                        for c in (
                            "k",
                            "winner",
                            "accuracy_pct",
                            "advantage_pp",
                            "paired_ci95_low_pp",
                            "paired_ci95_high_pp",
                            "n_seeds",
                        )
                        if c in table
                    ]
                    parts.append(table[columns].round(3).to_html(index=False, na_rep="N/A"))
        if len(scores):
            sub = scores[(scores.group == group) & (scores.k == 0)]
            if not sub.empty:
                fig, ax = plt.subplots(figsize=(8, 4.6))
                ax.bar(
                    [NAMES[m] for m in sub.method],
                    sub.accuracy_pct,
                    yerr=sub.sd_pp.fillna(0),
                    capsize=3,
                    color=[COLORS[m] for m in sub.method],
                )
                ax.set_ylim(0, 103)
                ax.set_ylabel("Средняя target accuracy, %")
                ax.set_title("Без размеченных целевых данных")
                ax.tick_params(axis="x", rotation=15)
                path = folder / f"{group}_zero.png"
                save_figure(fig, path, note)
                image(
                    path,
                    "Все методы сравниваются на общем наборе пар и seeds. Multi-source не использует целевой домен при обучении.",
                )
        sub = winners[winners.group == group].copy()
        for _, row in sub.iterrows():
            k = int(row.k)
            parts.append(f"<h3>{k} меток на класс</h3>")
            winner = row.get("winner")
            label = (
                "Недостаточно данных"
                if not isinstance(winner, str)
                else " / ".join(NAMES.get(m, m) for m in winner.split(" / "))
            )
            parts.append(
                "<p><b>"
                + html.escape(label)
                + "</b>. "
                + html.escape(str(row["interpretation"]))
                + ".</p>"
            )
            if row.n_cases:
                planned = len(DOMAINS[group]) * (len(DOMAINS[group]) - 1) * len(cfg["seeds"])
                parts.append(
                    f"<p>Сопоставимых source–target–seed случаев: {int(row.n_cases)} из {planned}; независимых seed: {int(row.n_seeds)}. Исключено незавершённых случаев: {planned - int(row.n_cases)}.</p>"
                )
            parts.append("<p>" + html.escape(explain(row, scores)) + "</p>")
        if len(scores):
            table = scores[scores.group == group].copy()
            table["method"] = table.method.map(NAMES)
            parts.append(table.round(3).to_html(index=False, na_rep="N/A"))
        parts.append("</section>")
    parts.append(
        "<p>Победитель означает наибольшую наблюдаемую среднюю точность в заранее заданном протоколе. Сначала пары усредняются внутри seed, затем между seed. Парные 95% t-интервалы описательные, без коррекции множественных сравнений. Ближайший соперник выбран по этим же данным, поэтому интервал не даёт обычной 95% гарантии при выборе победителя. Пересечение нуля не позволяет уверенно различить методы. Разброс относится к повторным запускам на заданных доменах, а не к новым доменам. Таблицы разных бюджетов могут иметь разное покрытие во время расчёта; эффект увеличения бюджета следует читать по кривым с общим набором случаев. Тестовые результаты не используются для выбора числа шагов или гиперпараметров.</p>"
    )
    parts.append(
        '<p>Данные: <a href="winners_by_budget.csv">победители по бюджетам</a>, <a href="scores_by_budget.csv">точность и разброс</a>, <a href="winners_by_pair.csv">победители для каждой пары доменов</a>, <a href="requirements_coverage.csv">полнота сравнений</a>, <a href="requirements.json">статус обязательного результата</a>.</p></html>'
    )
    temporary = root / "analysis.tmp.html"
    temporary.write_text("".join(parts), encoding="utf-8")
    temporary.replace(root / "analysis.html")
    print(json.dumps(state, ensure_ascii=False))
    print(root / "analysis.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    main(parser.parse_args().results)
