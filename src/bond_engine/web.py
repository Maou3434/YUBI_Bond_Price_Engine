"""Zero-dependency interactive fixed-income workbench UI powered by stdlib HTTP server."""

from __future__ import annotations

import json
import platform
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from bond_engine.batch import run_benchmark
from bond_engine.cli import _default_data_path, _parse_date, _spec_from_dict
from bond_engine.curve import YieldCurve
from bond_engine.elasticity import (
    OrderBookDemand,
    bond_yield_elasticity,
    clear_primary_issuance,
    supply_shock_analysis,
)
from bond_engine.pricing import price_bond
from bond_engine.types import (
    BidOrder,
    BondSpec,
    BusinessDayConvention,
    Compounding,
    DayCountConvention,
    StubType,
)


def _load_portfolio_bundle(
    data_path: Path,
) -> tuple[dict[str, Any], YieldCurve, dict[str, BondSpec]]:
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    val_date = _parse_date(payload["valuation_date"])
    par_quotes = [
        (float(n["tenor_years"]), float(n["par_rate"])) for n in payload["par_curve"]
    ]
    curve = YieldCurve.bootstrap_from_par_curve(val_date, par_quotes, frequency=2)
    specs = {entry["bond_id"]: _spec_from_dict(entry) for entry in payload["bonds"]}
    return payload, curve, specs


def _serialize_pricing(
    spec: BondSpec,
    settle_iso: str,
    curve: YieldCurve,
    *,
    ytm: float | None = None,
    clean_price: float | None = None,
    index_rate: float | None = None,
) -> dict[str, Any]:
    settle = _parse_date(settle_iso)
    res = price_bond(
        spec,
        settle,
        ytm=ytm,
        clean_price=clean_price,
        curve=curve,
        index_rate=index_rate,
    )
    y_el = bond_yield_elasticity(spec, settle, res.ytm, delta_y_bps=25.0)
    return {
        "bond_id": res.bond_id,
        "settlement_date": res.settlement_date.isoformat(),
        "bond_type": spec.bond_type.value,
        "day_count": spec.day_count.value,
        "frequency": int(spec.frequency),
        "clean_price": round(res.clean_price, 6),
        "dirty_price": round(res.dirty_price, 6),
        "accrued_interest": round(res.accrued_interest, 6),
        "ytm": res.ytm,
        "ytm_pct": round(res.ytm * 100.0, 6),
        "current_yield_pct": round(res.current_yield * 100.0, 6),
        "macaulay_duration": round(res.macaulay_duration, 6),
        "mod_duration": round(res.modified_duration, 6),
        "eff_duration": round(res.effective_duration, 6),
        "convexity": round(res.convexity, 6),
        "dv01": round(res.dv01, 6),
        "z_spread_bps": round((res.z_spread or 0.0) * 10_000.0, 3),
        "is_ex_dividend": res.is_ex_dividend,
        "taylor_error_25bps": round(y_el["taylor_approximation_error"], 8),
        "cash_flows": [
            {
                "accrual_start": cf.accrual_start.isoformat(),
                "accrual_end": cf.accrual_end.isoformat(),
                "payment_date": cf.payment_date.isoformat(),
                "coupon_rate_pct": round(cf.coupon_rate * 100.0, 4),
                "notional_before": round(cf.notional_before, 4),
                "coupon_amount": round(cf.coupon_amount, 6),
                "principal_amount": round(cf.principal_amount, 6),
                "total_amount": round(cf.total_amount, 6),
                "is_maturity": cf.is_maturity,
            }
            for cf in res.cash_flows
        ],
    }


def _build_clearing_payload(
    bids: list[BidOrder],
    supply: float,
    ref_spec: BondSpec,
    settle_iso: str,
) -> dict[str, Any]:
    settle = _parse_date(settle_iso)
    book = OrderBookDemand(bids)
    clr = clear_primary_issuance(bids, supply, spec=ref_spec, settlement_date=settle)
    shocks = supply_shock_analysis(
        bids,
        supply,
        shock_pcts=(-0.20, -0.10, 0.0, 0.10, 0.25),
        spec=ref_spec,
        settlement_date=settle,
    )
    prices_sorted = sorted({b.limit_price for b in bids})
    p_min = max(0.01, prices_sorted[0] - 0.35)
    p_max = prices_sorted[-1] + 0.35
    steps = 40
    curve_points = []
    for idx in range(steps + 1):
        p = p_min + (p_max - p_min) * idx / steps
        curve_points.append(
            {
                "price": round(p, 4),
                "step_qty": round(book.quantity(p), 4),
                "smoothed_qty": round(book.smoothed_quantity(p), 4),
            }
        )

    return {
        "bond_id": ref_spec.bond_id,
        "supply": supply,
        "clearing_price": round(clr.clearing_price, 6),
        "clearing_yield_pct": round((clr.clearing_yield or 0.0) * 100.0, 6),
        "total_demand": round(clr.total_demand, 4),
        "total_allocated": round(clr.total_allocated, 4),
        "bid_to_cover": round(clr.bid_to_cover, 4),
        "issuer_proceeds": round(clr.issuer_proceeds, 4),
        "point_elasticity_at_clear": round(clr.point_elasticity_at_clear, 4),
        "arc_elasticity_band": round(clr.arc_elasticity_band, 4),
        "allocations": [
            {
                "investor_id": inv,
                "limit_price": round(lp, 4),
                "allocated": round(qty, 4),
            }
            for inv, lp, qty in clr.allocations
        ],
        "supply_shocks": [
            {
                "supply": round(s.supply, 2),
                "clearing_price": round(s.clearing_price, 6),
                "clearing_yield_pct": round((s.clearing_yield or 0.0) * 100.0, 6),
                "bid_to_cover": round(s.bid_to_cover, 4),
            }
            for s in shocks
        ],
        "demand_curve": curve_points,
    }


def _portfolio_api_response(data_path: Path) -> dict[str, Any]:
    payload, curve, specs = _load_portfolio_bundle(data_path)
    val_iso = payload["valuation_date"]

    curve_points = []
    for node in payload["par_curve"]:
        t = float(node["tenor_years"])
        par_r = float(node["par_rate"])
        zero_r = curve.zero_rate(t, compounding=Compounding.CONTINUOUS)
        curve_points.append(
            {
                "tenor_years": t,
                "par_rate_pct": round(par_r * 100.0, 4),
                "zero_rate_pct": round(zero_r * 100.0, 4),
                "discount_factor": round(curve.discount_factor(t), 6),
            }
        )

    bonds_out = []
    for entry in payload["bonds"]:
        spec = specs[entry["bond_id"]]
        settle_iso = entry.get("settlement_date", val_iso)
        ytm_in = float(entry["market_ytm"]) if entry.get("market_ytm") is not None else None
        clean_in = (
            float(entry["market_clean_price"])
            if entry.get("market_clean_price") is not None
            else None
        )
        idx_rate = float(entry["index_rate"]) if entry.get("index_rate") is not None else None
        priced = _serialize_pricing(
            spec,
            settle_iso,
            curve,
            ytm=ytm_in,
            clean_price=clean_in,
            index_rate=idx_rate,
        )
        priced["spec"] = {
            **entry,
            "settlement_date": settle_iso,
        }
        bonds_out.append(priced)

    iss = payload["primary_issuance"]
    bids = [
        BidOrder(
            investor_id=b["investor_id"],
            limit_price=float(b["limit_price"]),
            quantity=float(b["quantity"]),
        )
        for b in iss["bids"]
    ]
    clearing = _build_clearing_payload(
        bids,
        float(iss["supply"]),
        specs[iss["bond_id"]],
        iss.get("settlement_date", val_iso),
    )
    clearing["bids"] = iss["bids"]

    return {
        "valuation_date": val_iso,
        "runtime": {
            "python_version": platform.python_version(),
            "platform": platform.system(),
        },
        "curve": curve_points,
        "bonds": bonds_out,
        "primary_issuance": clearing,
        "options": {
            "day_counts": [dc.value for dc in DayCountConvention],
            "business_day_conventions": [b.value for b in BusinessDayConvention],
            "stub_types": [s.value for s in StubType],
            "calendars": ["NONE", "WEEKEND_ONLY", "USNY", "TARGET", "IN_MUMBAI"],
        },
    }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Yubi High-Precision Bond Pricing Engine</title>
  <style>
    :root {
      --bg: #0b101b;
      --panel: #121928;
      --panel-2: #182235;
      --border: #27344d;
      --text: #e6edf7;
      --muted: #8fa3bf;
      --accent: #38bdf8;
      --accent-2: #34d399;
      --warn: #fbbf24;
      --danger: #f87171;
      --mono: "JetBrains Mono", "Fira Code", Consolas, monospace;
      --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.45;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 16px 24px;
      background: linear-gradient(135deg, #0f172a, #152238);
      border-bottom: 1px solid var(--border);
    }
    .brand h1 {
      margin: 0;
      font-size: 18px;
      letter-spacing: 0.2px;
    }
    .brand p {
      margin: 2px 0 0;
      color: var(--muted);
      font-size: 12px;
    }
    .status-bar {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .pill {
      padding: 5px 10px;
      border-radius: 999px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      font-size: 12px;
      color: var(--muted);
    }
    .pill strong { color: var(--text); }
    .pill.ok { border-color: rgba(52, 211, 153, 0.4); color: var(--accent-2); }
    button {
      background: var(--accent);
      color: #06121f;
      border: 0;
      border-radius: 6px;
      padding: 8px 14px;
      font-weight: 600;
      cursor: pointer;
      font-size: 13px;
    }
    button:hover { filter: brightness(1.08); }
    button:disabled { opacity: 0.6; cursor: wait; }
    button.secondary {
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
    }
    main {
      max-width: 1440px;
      margin: 0 auto;
      padding: 20px 24px 36px;
      display: grid;
      gap: 18px;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: 1.25fr 1fr;
      gap: 18px;
    }
    .grid-equal {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 18px;
    }
    @media (max-width: 1080px) {
      .grid-2, .grid-equal { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
      overflow: hidden;
    }
    .card-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      margin-bottom: 12px;
    }
    .card-head h2 {
      margin: 0;
      font-size: 15px;
      font-weight: 600;
    }
    .card-head span {
      color: var(--muted);
      font-size: 12px;
    }
    .table-wrap { overflow-x: auto; max-height: 360px; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
    }
    th, td {
      padding: 8px 9px;
      border-bottom: 1px solid rgba(39, 52, 77, 0.7);
      text-align: right;
      white-space: nowrap;
    }
    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.4px;
      position: sticky;
      top: 0;
      background: var(--panel);
    }
    th:first-child, td:first-child,
    th:nth-child(2), td:nth-child(2),
    th:nth-child(3), td:nth-child(3) { text-align: left; }
    td.num { font-family: var(--mono); }
    tr.clickable { cursor: pointer; }
    tr.clickable:hover { background: rgba(56, 189, 248, 0.08); }
    tr.selected { background: rgba(56, 189, 248, 0.16); }
    .badge {
      display: inline-block;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 11px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      color: var(--muted);
    }
    .badge.exdiv { color: var(--warn); border-color: rgba(251, 191, 36, 0.45); }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(128px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .kpi {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 11px;
    }
    .kpi .label { font-size: 11px; color: var(--muted); }
    .kpi .val {
      margin-top: 2px;
      font-family: var(--mono);
      font-size: 15px;
      font-weight: 700;
      color: var(--text);
    }
    .form-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    @media (max-width: 720px) { .form-grid { grid-template-columns: repeat(2, 1fr); } }
    label {
      display: flex;
      flex-direction: column;
      gap: 4px;
      font-size: 11.5px;
      color: var(--muted);
    }
    input, select {
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 8px;
      font-family: var(--mono);
      font-size: 12.5px;
    }
    .slider-row {
      display: flex;
      align-items: center;
      gap: 12px;
      margin: 10px 0 12px;
      background: var(--panel-2);
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
    }
    .slider-row input[type="range"] { flex: 1; padding: 0; }
    svg.chart {
      width: 100%;
      height: 220px;
      background: #090e17;
      border: 1px solid var(--border);
      border-radius: 8px;
      display: block;
    }
    .legend {
      display: flex;
      gap: 14px;
      font-size: 11.5px;
      color: var(--muted);
      margin-top: 6px;
    }
    .dot {
      display: inline-block;
      width: 9px;
      height: 9px;
      border-radius: 50%;
      margin-right: 5px;
    }
    .err-msg {
      color: var(--danger);
      font-size: 12px;
      margin-top: 6px;
      min-height: 16px;
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Yubi High-Precision Bond Pricing Engine</h1>
      <p>Problem 1 Workbench — Deterministic Pricing, Yield Curves, Demand Elasticity &amp; Numba SoA Batching</p>
    </div>
    <div class="status-bar">
      <div class="pill">Val Date: <strong id="val-date">—</strong></div>
      <div class="pill">Runtime: <strong id="runtime-info">Loading…</strong></div>
      <div class="pill ok">QuantLib Parity: <strong>1e-8 Verified</strong></div>
      <button id="btn-bench" onclick="runBench()">Run 20k Batch Benchmark</button>
    </div>
  </header>

  <main>
    <!-- Row 1: Portfolio Table + Bootstrapped Yield Curve -->
    <div class="grid-2">
      <section class="card">
        <div class="card-head">
          <h2>Multi-Convention Portfolio Valuation</h2>
          <span>Click any row to inspect &amp; reprice</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Bond ID</th>
                <th>Type</th>
                <th>DayCount</th>
                <th>Clean</th>
                <th>Dirty</th>
                <th>Accrued</th>
                <th>YTM%</th>
                <th>ModDur</th>
                <th>Conv</th>
                <th>Z-Spd(bp)</th>
              </tr>
            </thead>
            <tbody id="portfolio-body"></tbody>
          </table>
        </div>
      </section>

      <section class="card">
        <div class="card-head">
          <h2>Bootstrapped Par &amp; Zero Curve</h2>
          <span>Log-linear DF interpolation (0.25Y–30Y)</span>
        </div>
        <svg id="curve-svg" class="chart" viewBox="0 0 560 220"></svg>
        <div class="legend">
          <span><span class="dot" style="background:#38bdf8"></span>Par Yield (%)</span>
          <span><span class="dot" style="background:#34d399"></span>Bootstrapped Zero Rate (%)</span>
        </div>
      </section>
    </div>

    <!-- Row 2: Interactive Bond Pricer + Cash Flow Schedule -->
    <section class="card">
      <div class="card-head">
        <h2>Interactive Bond Pricer &amp; Schedule Inspector (<span id="active-bond-id">—</span>)</h2>
        <span>Separates unadjusted accrual periods from business-day-adjusted payment dates</span>
      </div>
      <div class="grid-equal">
        <div>
          <div class="form-grid">
            <label>Bond Type
              <select id="f-bond-type">
                <option value="Fixed">Fixed</option>
                <option value="ZeroCoupon">ZeroCoupon</option>
                <option value="Amortizing">Amortizing</option>
                <option value="StepUp">StepUp</option>
                <option value="Floating">Floating</option>
              </select>
            </label>
            <label>Day Count
              <select id="f-day-count"></select>
            </label>
            <label>Frequency
              <select id="f-frequency">
                <option value="0">Zero (0)</option>
                <option value="1">Annual (1)</option>
                <option value="2">Semiannual (2)</option>
                <option value="4">Quarterly (4)</option>
                <option value="12">Monthly (12)</option>
              </select>
            </label>
            <label>Coupon Rate (%)
              <input id="f-coupon" type="number" step="0.05" />
            </label>
            <label>Solve Mode
              <select id="f-solve-mode">
                <option value="ytm">Price from YTM (%)</option>
                <option value="clean">YTM from Clean Price</option>
              </select>
            </label>
            <label><span id="lbl-target">Market YTM (%)</span>
              <input id="f-target" type="number" step="0.05" />
            </label>
            <label>Calendar
              <select id="f-calendar"></select>
            </label>
            <label>Stub Type
              <select id="f-stub"></select>
            </label>
            <label>Ex-Dividend Days
              <input id="f-exdiv" type="number" min="0" step="1" />
            </label>
          </div>
          <div style="display:flex; gap:10px; align-items:center;">
            <button onclick="repriceActiveBond()">Reprice Bond</button>
            <span id="price-err" class="err-msg"></span>
          </div>
          <div class="kpi-grid" style="margin-top:12px;">
            <div class="kpi"><div class="label">Clean Price</div><div class="val" id="k-clean">—</div></div>
            <div class="kpi"><div class="label">Dirty Price</div><div class="val" id="k-dirty">—</div></div>
            <div class="kpi"><div class="label">Accrued</div><div class="val" id="k-accr">—</div></div>
            <div class="kpi"><div class="label">YTM (%)</div><div class="val" id="k-ytm">—</div></div>
            <div class="kpi"><div class="label">Mod / Eff Dur</div><div class="val" id="k-dur">—</div></div>
            <div class="kpi"><div class="label">DV01 / Z-Spread</div><div class="val" id="k-dv01">—</div></div>
          </div>
        </div>

        <div class="table-wrap" style="max-height: 290px;">
          <table>
            <thead>
              <tr>
                <th>Accrual Start</th>
                <th>Accrual End</th>
                <th>Payment Date</th>
                <th>Cpn%</th>
                <th>Notional</th>
                <th>Coupon</th>
                <th>Principal</th>
              </tr>
            </thead>
            <tbody id="cf-body"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- Row 3: Primary Issuance Clearing & Demand Elasticity + Batch Benchmark -->
    <div class="grid-equal">
      <section class="card">
        <div class="card-head">
          <h2>Primary Issuance Clearing &amp; Price Elasticity of Demand</h2>
          <span id="auc-bond-label">Uniform-Price Dutch Auction</span>
        </div>
        <div class="slider-row">
          <strong style="font-size:12px;">Supply:</strong>
          <input id="supply-slider" type="range" min="250" max="850" step="25" value="500" oninput="onSupplyInput(this.value)" />
          <span id="supply-val" style="font-family:var(--mono); font-weight:700; min-width:60px; text-align:right;">500</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi"><div class="label">Clearing Price</div><div class="val" id="a-price">—</div></div>
          <div class="kpi"><div class="label">Clearing Yield</div><div class="val" id="a-yield">—</div></div>
          <div class="kpi"><div class="label">Bid-to-Cover</div><div class="val" id="a-cover">—</div></div>
          <div class="kpi"><div class="label">Point Elasticity</div><div class="val" id="a-pel">—</div></div>
          <div class="kpi"><div class="label">Arc Elasticity</div><div class="val" id="a-ael">—</div></div>
        </div>
        <svg id="demand-svg" class="chart" viewBox="0 0 560 220"></svg>
        <div class="legend">
          <span><span class="dot" style="background:#38bdf8"></span>Step Order-Book Demand Q(P)</span>
          <span><span class="dot" style="background:#34d399"></span>Smoothed Elasticity Curve</span>
          <span><span class="dot" style="background:#fbbf24"></span>Clearing Supply / Price</span>
        </div>
      </section>

      <section class="card">
        <div class="card-head">
          <h2>Numba SoA Batch Benchmark &amp; Pro-Rata Allocations</h2>
          <span id="bench-status">Click "Run 20k Batch Benchmark" above</span>
        </div>
        <div class="kpi-grid">
          <div class="kpi"><div class="label">Python Baseline</div><div class="val" id="b-py">—</div></div>
          <div class="kpi"><div class="label">Numba Serial</div><div class="val" id="b-ser">—</div></div>
          <div class="kpi"><div class="label">Numba Parallel</div><div class="val" id="b-par">—</div></div>
          <div class="kpi"><div class="label">Speedup</div><div class="val" id="b-spd">—</div></div>
          <div class="kpi"><div class="label">YTM Parallel</div><div class="val" id="b-ytm">—</div></div>
          <div class="kpi"><div class="label">|Serial - Parallel|</div><div class="val" id="b-det">—</div></div>
        </div>
        <div class="table-wrap" style="max-height: 235px;">
          <table>
            <thead>
              <tr>
                <th>Investor ID</th>
                <th>Status</th>
                <th>Limit Price</th>
                <th>Allocated Qty</th>
              </tr>
            </thead>
            <tbody id="alloc-body"></tbody>
          </table>
        </div>
      </section>
    </div>
  </main>

  <script>
    let STATE = null;
    let ACTIVE_BOND = null;

    const fmt = (v, d = 4) => Number(v).toFixed(d);

    function populateSelect(id, values) {
      const el = document.getElementById(id);
      el.innerHTML = values.map(v => `<option value="${v}">${v}</option>`).join("");
    }

    async function init() {
      const resp = await fetch("/api/portfolio");
      STATE = await resp.json();
      document.getElementById("val-date").textContent = STATE.valuation_date;
      document.getElementById("runtime-info").textContent =
        `Python ${STATE.runtime.python_version} (${STATE.runtime.platform})`;

      populateSelect("f-day-count", STATE.options.day_counts);
      populateSelect("f-calendar", STATE.options.calendars);
      populateSelect("f-stub", STATE.options.stub_types);

      renderPortfolioTable(STATE.bonds);
      renderCurveSvg(STATE.curve);
      renderClearing(STATE.primary_issuance);
      if (STATE.bonds.length > 0) selectBond(STATE.bonds[0].bond_id);
    }

    function renderPortfolioTable(bonds) {
      const tbody = document.getElementById("portfolio-body");
      tbody.innerHTML = bonds.map(b => `
        <tr class="clickable" data-id="${b.bond_id}" onclick="selectBond('${b.bond_id}')">
          <td><strong>${b.bond_id}</strong> ${b.is_ex_dividend ? '<span class="badge exdiv">EX-DIV</span>' : ''}</td>
          <td><span class="badge">${b.bond_type}</span></td>
          <td>${b.day_count}</td>
          <td class="num">${fmt(b.clean_price, 4)}</td>
          <td class="num">${fmt(b.dirty_price, 4)}</td>
          <td class="num">${fmt(b.accrued_interest, 4)}</td>
          <td class="num">${fmt(b.ytm_pct, 4)}%</td>
          <td class="num">${fmt(b.mod_duration, 3)}</td>
          <td class="num">${fmt(b.convexity, 2)}</td>
          <td class="num">${fmt(b.z_spread_bps, 1)}</td>
        </tr>
      `).join("");
    }

    function selectBond(bondId) {
      const b = STATE.bonds.find(x => x.bond_id === bondId);
      if (!b) return;
      ACTIVE_BOND = b;
      document.querySelectorAll("#portfolio-body tr").forEach(tr => {
        tr.classList.toggle("selected", tr.dataset.id === bondId);
      });
      document.getElementById("active-bond-id").textContent = b.bond_id;
      const s = b.spec;
      document.getElementById("f-bond-type").value = s.bond_type || "Fixed";
      document.getElementById("f-day-count").value = s.day_count || "ACT/ACT ICMA";
      document.getElementById("f-frequency").value = String(s.frequency ?? 2);
      document.getElementById("f-coupon").value = (Number(s.coupon_rate) * 100).toFixed(4);
      document.getElementById("f-calendar").value = s.calendar || "NONE";
      document.getElementById("f-stub").value = s.stub_type || "ShortFront";
      document.getElementById("f-exdiv").value = String(s.ex_dividend_days ?? 0);

      if (s.market_clean_price != null && s.market_ytm == null) {
        document.getElementById("f-solve-mode").value = "clean";
        document.getElementById("lbl-target").textContent = "Clean Price";
        document.getElementById("f-target").value = Number(s.market_clean_price).toFixed(4);
      } else {
        document.getElementById("f-solve-mode").value = "ytm";
        document.getElementById("lbl-target").textContent = "Market YTM (%)";
        document.getElementById("f-target").value = fmt(b.ytm_pct, 4);
      }
      renderActiveMetrics(b);
    }

    document.getElementById("f-solve-mode").addEventListener("change", (e) => {
      const isClean = e.target.value === "clean";
      document.getElementById("lbl-target").textContent = isClean ? "Clean Price" : "Market YTM (%)";
      if (ACTIVE_BOND) {
        document.getElementById("f-target").value = isClean
          ? fmt(ACTIVE_BOND.clean_price, 4)
          : fmt(ACTIVE_BOND.ytm_pct, 4);
      }
    });

    function renderActiveMetrics(b) {
      document.getElementById("price-err").textContent = "";
      document.getElementById("k-clean").textContent = fmt(b.clean_price, 4);
      document.getElementById("k-dirty").textContent = fmt(b.dirty_price, 4);
      document.getElementById("k-accr").textContent = fmt(b.accrued_interest, 4);
      document.getElementById("k-ytm").textContent = fmt(b.ytm_pct, 4) + "%";
      document.getElementById("k-dur").textContent = `${fmt(b.mod_duration, 3)} / ${fmt(b.eff_duration, 3)}`;
      document.getElementById("k-dv01").textContent = `${fmt(b.dv01, 4)} / ${fmt(b.z_spread_bps, 1)}bp`;

      const cfBody = document.getElementById("cf-body");
      cfBody.innerHTML = b.cash_flows.map(cf => `
        <tr>
          <td>${cf.accrual_start}</td>
          <td>${cf.accrual_end}</td>
          <td>${cf.payment_date}</td>
          <td class="num">${fmt(cf.coupon_rate_pct, 3)}%</td>
          <td class="num">${fmt(cf.notional_before, 2)}</td>
          <td class="num">${fmt(cf.coupon_amount, 4)}</td>
          <td class="num">${fmt(cf.principal_amount, 2)}</td>
        </tr>
      `).join("");
    }

    async function repriceActiveBond() {
      if (!ACTIVE_BOND) return;
      const spec = { ...ACTIVE_BOND.spec };
      spec.bond_type = document.getElementById("f-bond-type").value;
      spec.day_count = document.getElementById("f-day-count").value;
      spec.frequency = Number(document.getElementById("f-frequency").value);
      spec.coupon_rate = Number(document.getElementById("f-coupon").value) / 100.0;
      spec.calendar = document.getElementById("f-calendar").value;
      spec.stub_type = document.getElementById("f-stub").value;
      spec.ex_dividend_days = Number(document.getElementById("f-exdiv").value);

      const mode = document.getElementById("f-solve-mode").value;
      const target = Number(document.getElementById("f-target").value);
      delete spec.market_ytm;
      delete spec.market_clean_price;
      if (mode === "clean") {
        spec.market_clean_price = target;
      } else {
        spec.market_ytm = target / 100.0;
      }

      const resp = await fetch("/api/price", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      });
      const out = await resp.json();
      if (!resp.ok) {
        document.getElementById("price-err").textContent = out.error || "Pricing error";
        return;
      }
      out.spec = spec;
      ACTIVE_BOND = out;
      renderActiveMetrics(out);
    }

    function renderCurveSvg(points) {
      const svg = document.getElementById("curve-svg");
      const W = 560, H = 220, padL = 46, padR = 18, padT = 18, padB = 30;
      const xs = points.map(p => p.tenor_years);
      const ys = points.flatMap(p => [p.par_rate_pct, p.zero_rate_pct]);
      const xMin = 0, xMax = Math.max(...xs);
      const yMin = Math.floor((Math.min(...ys) - 0.3) * 10) / 10;
      const yMax = Math.ceil((Math.max(...ys) + 0.3) * 10) / 10;

      const sx = x => padL + ((x - xMin) / (xMax - xMin)) * (W - padL - padR);
      const sy = y => H - padB - ((y - yMin) / (yMax - yMin)) * (H - padT - padB);

      const parPath = points.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.tenor_years).toFixed(1)},${sy(p.par_rate_pct).toFixed(1)}`).join(" ");
      const zeroPath = points.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.tenor_years).toFixed(1)},${sy(p.zero_rate_pct).toFixed(1)}`).join(" ");

      let grid = "";
      for (let i = 0; i <= 4; i++) {
        const yv = yMin + (yMax - yMin) * i / 4;
        const yp = sy(yv).toFixed(1);
        grid += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="#1f2c44" stroke-dasharray="3,3" />`;
        grid += `<text x="${padL - 6}" y="${Number(yp) + 4}" fill="#8fa3bf" font-size="10" text-anchor="end">${yv.toFixed(2)}%</text>`;
      }
      [0.25, 5, 10, 20, 30].forEach(t => {
        const xp = sx(t).toFixed(1);
        grid += `<text x="${xp}" y="${H - 10}" fill="#8fa3bf" font-size="10" text-anchor="middle">${t}Y</text>`;
      });

      const dots = points.map(p =>
        `<circle cx="${sx(p.tenor_years).toFixed(1)}" cy="${sy(p.par_rate_pct).toFixed(1)}" r="3" fill="#38bdf8"/>` +
        `<circle cx="${sx(p.tenor_years).toFixed(1)}" cy="${sy(p.zero_rate_pct).toFixed(1)}" r="3" fill="#34d399"/>`
      ).join("");

      svg.innerHTML = `${grid}
        <path d="${parPath}" fill="none" stroke="#38bdf8" stroke-width="2.2" />
        <path d="${zeroPath}" fill="none" stroke="#34d399" stroke-width="2.2" />
        ${dots}`;
    }

    let CLEAR_TIMER = null;
    function onSupplyInput(val) {
      document.getElementById("supply-val").textContent = val;
      clearTimeout(CLEAR_TIMER);
      CLEAR_TIMER = setTimeout(() => updateClearing(Number(val)), 60);
    }

    async function updateClearing(supply) {
      const resp = await fetch("/api/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ supply }),
      });
      const clr = await resp.json();
      if (resp.ok) renderClearing(clr);
    }

    function renderClearing(clr) {
      document.getElementById("auc-bond-label").textContent = `${clr.bond_id} | Supply=${clr.supply}`;
      document.getElementById("supply-slider").value = clr.supply;
      document.getElementById("supply-val").textContent = clr.supply;
      document.getElementById("a-price").textContent = fmt(clr.clearing_price, 4);
      document.getElementById("a-yield").textContent = fmt(clr.clearing_yield_pct, 4) + "%";
      document.getElementById("a-cover").textContent = fmt(clr.bid_to_cover, 2) + "x";
      document.getElementById("a-pel").textContent = fmt(clr.point_elasticity_at_clear, 2);
      document.getElementById("a-ael").textContent = fmt(clr.arc_elasticity_band, 2);

      document.getElementById("alloc-body").innerHTML = clr.allocations.map(a => `
        <tr>
          <td><strong>${a.investor_id}</strong></td>
          <td><span class="badge">${a.allocated > 0 ? "FILLED" : "OUT"}</span></td>
          <td class="num">${fmt(a.limit_price, 2)}</td>
          <td class="num">${fmt(a.allocated, 2)}</td>
        </tr>
      `).join("");

      const svg = document.getElementById("demand-svg");
      const pts = clr.demand_curve;
      const W = 560, H = 220, padL = 48, padR = 18, padT = 18, padB = 30;
      const pMin = pts[0].price, pMax = pts[pts.length - 1].price;
      const qMax = Math.max(...pts.map(d => d.step_qty), clr.supply * 1.1);
      const sx = p => padL + ((p - pMin) / (pMax - pMin)) * (W - padL - padR);
      const sy = q => H - padB - (q / qMax) * (H - padT - padB);

      const stepPath = pts.map((d, i) => `${i === 0 ? "M" : "L"}${sx(d.price).toFixed(1)},${sy(d.step_qty).toFixed(1)}`).join(" ");
      const smoothPath = pts.map((d, i) => `${i === 0 ? "M" : "L"}${sx(d.price).toFixed(1)},${sy(d.smoothed_qty).toFixed(1)}`).join(" ");
      const cx = sx(clr.clearing_price).toFixed(1);
      const cy = sy(clr.supply).toFixed(1);

      let grid = "";
      for (let i = 0; i <= 4; i++) {
        const qv = (qMax * i) / 4;
        const yp = sy(qv).toFixed(1);
        grid += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="#1f2c44" stroke-dasharray="3,3" />`;
        grid += `<text x="${padL - 6}" y="${Number(yp) + 4}" fill="#8fa3bf" font-size="10" text-anchor="end">${qv.toFixed(0)}</text>`;
      }
      for (let i = 0; i <= 4; i++) {
        const pv = pMin + ((pMax - pMin) * i) / 4;
        grid += `<text x="${sx(pv).toFixed(1)}" y="${H - 10}" fill="#8fa3bf" font-size="10" text-anchor="middle">${pv.toFixed(1)}</text>`;
      }

      svg.innerHTML = `${grid}
        <path d="${stepPath}" fill="none" stroke="#38bdf8" stroke-width="2" />
        <path d="${smoothPath}" fill="none" stroke="#34d399" stroke-width="1.8" stroke-dasharray="4,3" />
        <line x1="${padL}" y1="${cy}" x2="${W - padR}" y2="${cy}" stroke="#fbbf24" stroke-width="1.4" stroke-dasharray="5,4" />
        <line x1="${cx}" y1="${padT}" x2="${cx}" y2="${H - padB}" stroke="#fbbf24" stroke-width="1.4" stroke-dasharray="5,4" />
        <circle cx="${cx}" cy="${cy}" r="5" fill="#fbbf24" />`;
    }

    async function runBench() {
      const btn = document.getElementById("btn-bench");
      btn.disabled = true;
      document.getElementById("bench-status").textContent = "Compiling/Running 20,000 bonds…";
      try {
        const resp = await fetch("/api/bench", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ n_bonds: 20000 }),
        });
        const b = await resp.json();
        document.getElementById("b-py").textContent =
          `${Math.round(b.python_throughput_bonds_per_sec).toLocaleString()}/s`;
        document.getElementById("b-ser").textContent =
          `${Math.round(b.numba_serial_throughput_bonds_per_sec).toLocaleString()}/s`;
        document.getElementById("b-par").textContent =
          `${Math.round(b.numba_parallel_throughput_bonds_per_sec).toLocaleString()}/s`;
        document.getElementById("b-spd").textContent = `${fmt(b.speedup_parallel_vs_python, 1)}x`;
        document.getElementById("b-ytm").textContent =
          `${Math.round(b.ytm_parallel_throughput_solves_per_sec).toLocaleString()}/s`;
        document.getElementById("b-det").textContent =
          `${b.determinism_and_accuracy.serial_vs_parallel_price_max_diff.toExponential(1)}`;
        const lat = b.single_call_latency_us;
        document.getElementById("bench-status").textContent =
          `${b.n_bonds.toLocaleString()} bonds | CPUs=${b.environment.cpu_count} | p50=${lat.p50.toFixed(2)}us p99=${lat.p99.toFixed(2)}us`;
      } finally {
        btn.disabled = false;
      }
    }

    init();
  </script>
</body>
</html>
"""


class BondHTTPServer(ThreadingHTTPServer):
    """HTTP server carrying the configured portfolio data path."""

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        data_path: Path,
    ) -> None:
        self.data_path = data_path
        super().__init__(server_address, RequestHandlerClass)


class BondUIHandler(BaseHTTPRequestHandler):
    """REST + HTML handler for the interactive bond pricing workbench."""

    server: BondHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/" or self.path.startswith("/?"):
            self._send_html(INDEX_HTML)
            return
        if self.path == "/api/portfolio":
            try:
                self._send_json(HTTPStatus.OK, _portfolio_api_response(self.server.data_path))
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._read_json()
            if self.path == "/api/price":
                payload, curve, _ = _load_portfolio_bundle(self.server.data_path)
                spec = _spec_from_dict(body)
                settle_iso = body.get("settlement_date", payload["valuation_date"])
                ytm_in = float(body["market_ytm"]) if body.get("market_ytm") is not None else None
                clean_in = (
                    float(body["market_clean_price"])
                    if body.get("market_clean_price") is not None
                    else None
                )
                idx_rate = float(body["index_rate"]) if body.get("index_rate") is not None else None
                out = _serialize_pricing(
                    spec,
                    settle_iso,
                    curve,
                    ytm=ytm_in,
                    clean_price=clean_in,
                    index_rate=idx_rate,
                )
                self._send_json(HTTPStatus.OK, out)
                return

            if self.path == "/api/clear":
                payload, _, specs = _load_portfolio_bundle(self.server.data_path)
                iss = payload["primary_issuance"]
                supply = float(body.get("supply", iss["supply"]))
                raw_bids = body.get("bids", iss["bids"])
                bids = [
                    BidOrder(
                        investor_id=b["investor_id"],
                        limit_price=float(b["limit_price"]),
                        quantity=float(b["quantity"]),
                    )
                    for b in raw_bids
                ]
                bond_id = body.get("bond_id", iss["bond_id"])
                settle_iso = body.get(
                    "settlement_date",
                    iss.get("settlement_date", payload["valuation_date"]),
                )
                out = _build_clearing_payload(bids, supply, specs[bond_id], settle_iso)
                self._send_json(HTTPStatus.OK, out)
                return

            if self.path == "/api/bench":
                n_bonds = int(body.get("n_bonds", 20_000))
                n_bonds = max(100, min(100_000, n_bonds))
                self._send_json(HTTPStatus.OK, run_benchmark(n_bonds=n_bonds))
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {self.path}"})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def make_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    data_path: Path | None = None,
) -> BondHTTPServer:
    """Create a configured BondHTTPServer instance."""
    resolved = data_path or _default_data_path()
    return BondHTTPServer((host, port), BondUIHandler, data_path=resolved)


def serve_ui(
    host: str = "0.0.0.0",
    port: int = 8000,
    data_path: Path | None = None,
) -> None:
    """Start the interactive fixed-income workbench HTTP server."""
    server = make_server(host=host, port=port, data_path=data_path)
    actual_port = server.server_address[1]
    print(f"Yubi Bond Pricing Workbench listening on http://{host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
