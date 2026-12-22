from pathlib import Path
from urllib.parse import urlencode


def render(folder: Path, summary):
    names = ["Норма", "Возраст +5 лет", "Сдвиг классов", "Оба сдвига", "Оба сдвига и сбой"]
    rows = []
    for (key, m), title in zip(summary.items(), names, strict=True):
        cells = ""
        for value, color in zip([m["selection_rate"]["female"], m["selection_rate"]["male"],
                                 m["demographic_parity_gap"], m["f1"]],
                                ["#147d77", "#35599e", "#c43a20" if m["demographic_parity_gap"] >= .25 else "#58687a",
                                 "#c43a20" if m["f1"] < .65 else "#58687a"]):
            cells += f'<td>{value:.1%}<div style="background:{color};width:{value:.2%}"></div></td>'
        rows.append(f'<tr><td><a href="{key}.html">{title}</a> · {m["rows"]}</td>'
                    f'<td>{m["mean_age"]:.2f}</td><td>{m["positive_target_share"]:.1%}</td>{cells}</tr>')
    links = ""
    for label, expr in [("F1", "ml_model_f1"), ("Доли по группам", "ml_selection_rate"),
                        ("Разрыв", "ml_demographic_parity_gap"), ("Дрифт", "ml_drift_p_value")]:
        query = urlencode({"g0.expr": expr, "g0.tab": 0, "g0.range_input": "5m"})
        links += f'<a href="http://127.0.0.1:9091/query?{query}">{label}</a> &nbsp; '
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Credit-g · ДЗ 4</title>
<style>body{{max-width:1120px;margin:6vh auto;padding:0 3%;font:17px/1.5 Segoe UI,sans-serif;color:#142e47}}
a{{color:#105f94}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:14px 10px;border-bottom:1px solid #d5e0e9}}
th{{background:#eef4f7}}td:nth-last-child(-n+4){{width:13%}}div{{height:9px;margin-top:6px;border-radius:4px}}
small{{color:#196861;font-weight:bold}}</style>
<small>ДЗ 4 &nbsp; / &nbsp; OPENML 31 &nbsp; / &nbsp; CATBOOST</small>
<h1>Credit-g · Как меняются прогнозы модели</h1>
<p>Нажмите на сценарий, чтобы открыть отчёт Evidently. Вкладка Metrics показывает распределения, Tests — результаты проверок.</p>
<table><tr><th>Сценарий · n</th><th>Ср. возраст</th><th>Класс good</th><th>Прогноз good<br>female</th><th>Прогноз good<br>male</th><th>Разрыв</th><th>F1 good</th></tr>
{''.join(rows)}</table>
<p>Разрыв — модуль разности долей положительных прогнозов. Красным выделены разрыв ≥ 25 п. п. и F1 ниже 0,65.</p>
<p>Группы получены из personal_status. В последней строке смоделирована ошибка после CatBoost, которая заменяет прогнозы группы female на bad. Сравните с предыдущей строкой на тех же заявках.</p>
<h2>Prometheus · во время работы demo</h2>{links}<a href="http://127.0.0.1:9091/alerts">Алерты</a> &nbsp;
<a href="http://127.0.0.1:8001/metrics">Экспортёр</a></html>"""
    (folder / "index.html").write_text(html, encoding="utf-8")
