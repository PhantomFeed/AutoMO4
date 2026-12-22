import json
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request

from exporter import MonitorServer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
PROM = "http://127.0.0.1:9091"
API = "http://127.0.0.1:8001"
http = build_opener(ProxyHandler({}))


def fetch(url, method="GET"):
    with http.open(Request(url, method=method), timeout=3) as response:
        return json.load(response)


def switch(name):
    m = fetch(API + "/scenario/" + name, "POST")
    print(f'{name}   F1 = {m["f1"]:.3f}   Разрыв = {m["demographic_parity_gap"]:.1%}')


def verify():
    evidence = []
    for name in ("normal", "incident", "normal"):
        switch(name)
        expected = {"ModelF1Low", "ParityGapHigh", "DataDrift:age", "DataDrift:class"} if name == "incident" else set()
        deadline = time.monotonic() + 55
        while time.monotonic() < deadline:
            metrics = fetch(PROM + "/api/v1/query?query=ml_model_f1")["data"]["result"]
            alerts = fetch(PROM + "/api/v1/alerts")["data"]["alerts"]
            firing = {a["labels"]["alertname"] + (":" + a["labels"]["column"] if "column" in a["labels"] else "")
                      for a in alerts if a["state"] == "firing"}
            if (metrics and abs(float(metrics[0]["value"][1]) - fetch(API + "/scenario")["f1"]) < 1e-8
                    and firing == expected and len(alerts) == len(expected)):
                print("FIRING", sorted(firing))
                evidence.append(dict(scenario=name, f1=metrics[0], alerts=alerts))
                break
            time.sleep(1)
        else:
            raise RuntimeError(f"Нет ожидаемых алертов для {name}: {alerts}")
    (OUT / "prometheus-demo.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print("OK: норма, 4 активных алерта, восстановление")


def menu(summary):
    webbrowser.open((OUT / "index.html").as_uri())
    webbrowser.open(PROM + "/alerts")
    while True:
        print("""
  ДЗ 4 · Мониторинг credit-g

  Сценарии
    1. Нормальные данные
    2. Сдвиг возраста на +5 лет
    3. Изменение долей классов
    4. Оба сдвига одновременно
    5. Оба сдвига и имитация дискриминации

  Инструменты
    6. Отчёты и графики
    7. Алерты Prometheus
    8. Экспортёр метрик
    9. Автоматическая проверка алертов

    0. Остановить сервисы и выйти
""")
        choice = input("  Выберите пункт (0–9) > ").strip()
        if choice == "0":
            return
        if choice in list("12345"):
            name = list(summary)[int(choice)-1]
            switch(name)
            print("Подождите 10–15 секунд для обновления алертов.")
            webbrowser.open((OUT / (name + ".html")).as_uri())
        elif choice == "9":
            verify()
        elif choice in ("6", "7", "8"):
            webbrowser.open({"6": (OUT / "index.html").as_uri(), "7": PROM + "/alerts",
                             "8": API + "/metrics"}[choice])


def main():
    binary = next((p for base in (ROOT, ROOT.parent / "dz4")
                   for p in (base / ".tools").glob("prometheus*/prometheus.exe")), None) or shutil.which("prometheus")
    if not binary:
        raise FileNotFoundError("Установите Prometheus в .tools или PATH")
    with socket.socket() as test:
        test.bind(("127.0.0.1", 9091))
    if "--cached" in sys.argv and (OUT / "summary.json").exists():
        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    else:
        print("Обучаю CatBoost и формирую пять отчётов Evidently...")
        from monitor import evaluate, prepare_batches
        summary = evaluate(*prepare_batches())
    with MonitorServer(("127.0.0.1", 8001), summary) as server, (ROOT / "prometheus.log").open("w") as log:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        proc = subprocess.Popen([binary, "--config.file=prometheus.yml", "--storage.tsdb.path=prometheus-data",
                                 "--web.listen-address=127.0.0.1:9091"], cwd=ROOT, stdout=log, stderr=log)
        try:
            for _ in range(90):
                if proc.poll() is not None:
                    raise RuntimeError("Prometheus остановлен. См. prometheus.log")
                try:
                    if fetch(PROM + "/api/v1/query?query=up")["data"]["result"]:
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Prometheus не готов")
            if "--check" in sys.argv:
                verify()
            else:
                menu(summary)
        finally:
            server.shutdown()
            if proc.poll() is None:
                proc.terminate()
            proc.wait()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
