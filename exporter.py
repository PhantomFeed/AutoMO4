import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, generate_latest

TARGET = "class"


class MonitorServer(HTTPServer):
    def __init__(self, address, summary):
        super().__init__(address, MonitorHandler)
        self.summary = summary
        self.registry = CollectorRegistry()
        self.f1 = Gauge("ml_model_f1", "Positive-class F1 from Evidently", registry=self.registry)
        self.rates = Gauge("ml_selection_rate", "Share predicted good", ["sex"], registry=self.registry)
        self.parity = Gauge(
            "ml_demographic_parity_gap", "Absolute gap in positive decisions by sex",
            registry=self.registry,
        )
        self.drift = Gauge(
            "ml_drift_p_value", "Evidently drift test p-value", ["column"],
            registry=self.registry,
        )
        self.set_scenario("normal")

    def set_scenario(self, name):
        self.scenario = name
        metrics = self.summary[name]
        for group, rate in metrics["selection_rate"].items():
            self.rates.labels(group).set(rate)
        self.f1.set(metrics["f1"])
        self.parity.set(metrics["demographic_parity_gap"])
        self.drift.labels("age").set(metrics["age_ks_p"])
        self.drift.labels(TARGET).set(metrics["target_chi_square_p"])


class MonitorHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def reply_scenario(self):
        name = self.server.scenario
        body = json.dumps({"scenario": name, **self.server.summary[name]}).encode()
        self.reply(body, "application/json")

    def do_GET(self):
        if self.path == "/metrics":
            self.reply(generate_latest(self.server.registry), CONTENT_TYPE_LATEST)
        elif self.path == "/scenario":
            self.reply_scenario()
        else:
            self.send_error(404)

    def do_POST(self):
        prefix = "/scenario/"
        name = self.path.removeprefix(prefix)
        if not self.path.startswith(prefix) or name not in self.server.summary:
            self.send_error(404)
            return
        self.server.set_scenario(name)
        self.reply_scenario()
