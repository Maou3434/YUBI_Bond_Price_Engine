"""In-process HTTP integration tests for the zero-dependency Web UI workbench."""

import json
import threading
import urllib.request

from bond_engine.web import make_server


def test_web_ui_endpoints_and_invariants():
    server = make_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    try:
        # 1. GET / returns HTML workbench and GET /favicon.ico returns 200
        with opener.open(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "YUBI // FI-ENGINE" in html

        with opener.open(f"{base}/favicon.ico") as resp:
            assert resp.status == 200
            assert "svg" in resp.read().decode("utf-8")

        # 2. GET /api/portfolio returns 10 bonds, curve nodes, and primary issuance
        with opener.open(f"{base}/api/portfolio") as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert len(data["bonds"]) == 10
            assert len(data["curve"]) == 10
            assert data["primary_issuance"]["total_allocated"] <= data["primary_issuance"]["supply"]

        # 3. POST /api/price reprices a bond and preserves clean/dirty parity
        first_spec = dict(data["bonds"][0]["spec"])
        first_spec["market_ytm"] = 0.065
        req = urllib.request.Request(
            f"{base}/api/price",
            data=json.dumps(first_spec).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req) as resp:
            assert resp.status == 200
            priced = json.loads(resp.read().decode("utf-8"))
            assert abs(priced["dirty_price"] - (priced["clean_price"] + priced["accrued_interest"])) < 1e-5
            assert len(priced["cash_flows"]) > 0

        # 4. POST /api/clear handles supply shocks and negative demand elasticity
        req_clr = urllib.request.Request(
            f"{base}/api/clear",
            data=json.dumps({"supply": 625.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_clr) as resp:
            assert resp.status == 200
            clr = json.loads(resp.read().decode("utf-8"))
            assert clr["total_allocated"] <= 625.0 + 1e-6
            assert clr["point_elasticity_at_clear"] <= 0.0
            assert len(clr["demand_curve"]) > 10
            assert all("bid_quantity" in a and "fill_pct" in a for a in clr["allocations"])
    finally:
        server.shutdown()
        server.server_close()
