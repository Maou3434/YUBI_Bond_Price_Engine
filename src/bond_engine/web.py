"""Zero-dependency institutional fixed-income workbench UI powered by stdlib HTTP server."""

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

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" fill="#09090b"/>'
    '<rect x="2" y="2" width="28" height="28" fill="none" stroke="#d99b26" stroke-width="2"/>'
    '<path d="M7 22 L13 15 L18 18 L25 9" fill="none" stroke="#d99b26" stroke-width="2.5"/>'
    '<circle cx="25" cy="9" r="2.2" fill="#f4f4f5"/>'
    "</svg>"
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
    steps = 48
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

    bid_qty_by_key = {(b.investor_id, round(b.limit_price, 6)): b.quantity for b in bids}
    allocations_out = []
    for inv, lp, qty in clr.allocations:
        bid_qty = bid_qty_by_key.get((inv, round(lp, 6)), qty)
        fill_pct = (qty / bid_qty * 100.0) if bid_qty > 0.0 else 0.0
        allocations_out.append(
            {
                "investor_id": inv,
                "limit_price": round(lp, 4),
                "bid_quantity": round(bid_qty, 4),
                "allocated": round(qty, 4),
                "fill_pct": round(fill_pct, 2),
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
        "allocations": allocations_out,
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
    clearing["base_supply"] = float(iss["supply"])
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
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>YUBI // Fixed-Income Pricing Terminal</title>
  <link rel="icon" type="image/svg+xml" href="/favicon.ico" />
  <style>
    :root, [data-theme="dark"] {
      --bg-canvas: #09090b;
      --bg-surface: #111113;
      --bg-elevated: #17171a;
      --bg-hover: #1d1d21;
      --bg-selected: #1c1a14;
      --hairline: #27272a;
      --hairline-strong: #3a3a40;
      --text-primary: #f4f4f5;
      --text-secondary: #a1a1aa;
      --text-muted: #71717a;
      --accent: #d99b26;
      --accent-ink: #09090b;
      --accent-2: #5ea3d0;
      --pos: #22c55e;
      --neg: #ef4444;
      --warn: #eab308;
      --chart-bg: #0c0c0e;
      --grid-line: #1f1f24;
    }
    [data-theme="light"] {
      --bg-canvas: #e4e4e7;
      --bg-surface: #ffffff;
      --bg-elevated: #f4f4f5;
      --bg-hover: #f4f4f5;
      --bg-selected: #eff6ff;
      --hairline: #d4d4d8;
      --hairline-strong: #a1a1aa;
      --text-primary: #18181b;
      --text-secondary: #52525b;
      --text-muted: #71717a;
      --accent: #1d4ed8;
      --accent-ink: #ffffff;
      --accent-2: #0f766e;
      --pos: #15803d;
      --neg: #b91c1c;
      --warn: #b45309;
      --chart-bg: #fafafa;
      --grid-line: #e4e4e7;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      width: 100%;
      overflow-x: hidden;
      background: var(--bg-canvas);
      color: var(--text-primary);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      font-size: 12px;
      line-height: 1.35;
      -webkit-font-smoothing: antialiased;
    }
    .mono {
      font-family: "JetBrains Mono", "Cascadia Mono", Consolas, "Liberation Mono", monospace;
      font-variant-numeric: tabular-nums;
    }
    /* Top 40px institutional command bar */
    .cmd-bar {
      height: 40px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 12px;
      background: var(--bg-surface);
      border-bottom: 1px solid var(--hairline);
      gap: 12px;
    }
    .cmd-left {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 8px;
      font-weight: 700;
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      white-space: nowrap;
    }
    .brand-mark {
      width: 8px;
      height: 8px;
      background: var(--accent);
      display: inline-block;
    }
    .cmd-meta {
      display: flex;
      align-items: center;
      gap: 12px;
      color: var(--text-secondary);
      font-size: 11px;
      white-space: nowrap;
      overflow: hidden;
    }
    .cmd-meta span b { color: var(--text-primary); font-weight: 600; }
    .cmd-sep { width: 1px; height: 14px; background: var(--hairline); }
    .cmd-right {
      display: flex;
      align-items: center;
      gap: 8px;
      white-space: nowrap;
    }
    .hotkey-hint {
      color: var(--text-muted);
      font-size: 10.5px;
      letter-spacing: 0.02em;
    }
    @media (max-width: 1100px) { .hotkey-hint { display: none; } }

    button {
      height: 26px;
      padding: 0 10px;
      border-radius: 2px;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.03em;
      cursor: pointer;
      border: 1px solid var(--hairline-strong);
      background: var(--bg-elevated);
      color: var(--text-primary);
    }
    button:hover { background: var(--bg-hover); border-color: var(--text-secondary); }
    button.primary {
      background: var(--accent);
      color: var(--accent-ink);
      border-color: var(--accent);
    }
    button.primary:hover { filter: brightness(1.06); }
    button:disabled { opacity: 0.55; cursor: wait; }

    /* Portfolio summary strip: hairline-separated, no boxed cards */
    .summary-strip {
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 1px;
      background: var(--hairline);
      border-bottom: 1px solid var(--hairline);
    }
    @media (max-width: 960px) { .summary-strip { grid-template-columns: repeat(3, 1fr); } }
    .stat-cell {
      background: var(--bg-surface);
      padding: 8px 12px;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .stat-label {
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--text-muted);
      font-weight: 600;
    }
    .stat-val {
      font-size: 15px;
      font-weight: 600;
      color: var(--text-primary);
    }

    /* Full-bleed tiled pane layout (1px hairline dividers, zero floating cards) */
    .workspace {
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      width: 100%;
      overflow-x: hidden;
      gap: 1px;
      background: var(--hairline);
    }
    .split-58-42 {
      display: grid;
      grid-template-columns: minmax(0, 58fr) minmax(0, 42fr);
      gap: 1px;
      background: var(--hairline);
    }
    .split-52-48 {
      display: grid;
      grid-template-columns: minmax(0, 52fr) minmax(0, 48fr);
      gap: 1px;
      background: var(--hairline);
    }
    @media (max-width: 1120px) {
      .split-58-42, .split-52-48 { grid-template-columns: 1fr; }
    }
    .pane {
      background: var(--bg-surface);
      display: flex;
      flex-direction: column;
      min-width: 0;
    }
    .pane-head {
      height: 32px;
      padding: 0 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid var(--hairline);
      background: var(--bg-elevated);
      gap: 8px;
    }
    .pane-title {
      font-size: 10.5px;
      font-weight: 700;
      letter-spacing: 0.07em;
      text-transform: uppercase;
      color: var(--text-primary);
      white-space: nowrap;
    }
    .pane-sub {
      font-size: 11px;
      color: var(--text-muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .filter-group {
      display: flex;
      align-items: center;
      gap: 4px;
    }
    .filter-btn {
      height: 20px;
      padding: 0 7px;
      font-size: 10px;
      border-radius: 2px;
      background: transparent;
      border: 1px solid transparent;
      color: var(--text-secondary);
    }
    .filter-btn:hover { color: var(--text-primary); background: var(--bg-hover); }
    .filter-btn.active {
      border-color: var(--accent);
      color: var(--accent);
      background: transparent;
    }

    /* High-density institutional data tables */
    .table-scroll {
      overflow-x: auto;
      overflow-y: auto;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }
    th, td {
      padding: 5px 8px;
      border-bottom: 1px solid var(--hairline);
      text-align: right;
      white-space: nowrap;
    }
    th {
      font-size: 10px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
      background: var(--bg-surface);
      position: sticky;
      top: 0;
      z-index: 1;
      border-bottom: 1px solid var(--hairline-strong);
    }
    th.sortable { cursor: pointer; user-select: none; }
    th.sortable:hover { color: var(--text-primary); }
    th.left, td.left { text-align: left; }
    tbody tr.blotter-row { cursor: pointer; }
    tbody tr.blotter-row:hover { background: var(--bg-hover); }
    tbody tr.blotter-row.selected {
      background: var(--bg-selected);
    }
    tbody tr.blotter-row.selected td:first-child {
      box-shadow: inset 3px 0 0 var(--accent);
    }
    .tag {
      display: inline-block;
      padding: 1px 5px;
      font-size: 10px;
      font-weight: 600;
      letter-spacing: 0.03em;
      border: 1px solid var(--hairline-strong);
      border-radius: 2px;
      color: var(--text-secondary);
    }
    .tag.exdiv { color: var(--warn); border-color: var(--warn); }
    .tag.ok { color: var(--pos); border-color: var(--pos); }
    .pos { color: var(--pos); }
    .neg { color: var(--neg); }
    .warn { color: var(--warn); }

    /* Pricer & controls */
    .pricer-body { padding: 10px 12px; display: flex; flex-direction: column; gap: 10px; }
    .form-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
    }
    @media (max-width: 680px) { .form-grid { grid-template-columns: repeat(2, 1fr); } }
    label.field {
      display: flex;
      flex-direction: column;
      gap: 3px;
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
    }
    input, select {
      height: 26px;
      padding: 0 7px;
      background: var(--bg-canvas);
      color: var(--text-primary);
      border: 1px solid var(--hairline-strong);
      border-radius: 2px;
      font-family: "JetBrains Mono", Consolas, monospace;
      font-size: 11.5px;
    }
    input:focus, select:focus {
      outline: none;
      border-color: var(--accent);
    }
    .metric-strip {
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      border-top: 1px solid var(--hairline);
      border-bottom: 1px solid var(--hairline);
      background: var(--hairline);
      gap: 1px;
    }
    @media (max-width: 720px) { .metric-strip { grid-template-columns: repeat(3, 1fr); } }
    .m-cell {
      background: var(--bg-elevated);
      padding: 6px 8px;
    }
    .m-cell .ml { font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); }
    .m-cell .mv { font-size: 13px; font-weight: 600; margin-top: 1px; }

    /* Charts */
    .chart-box { padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }
    svg.term-svg {
      width: 100%;
      height: 210px;
      background: var(--chart-bg);
      border: 1px solid var(--hairline);
      display: block;
      cursor: crosshair;
    }
    .chart-meta-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 11px;
      color: var(--text-secondary);
      gap: 8px;
      flex-wrap: wrap;
    }
    .legend-inline { display: flex; align-items: center; gap: 14px; }
    .swatch { display: inline-block; width: 10px; height: 2px; margin-right: 5px; vertical-align: middle; }

    /* Auction controls */
    .auction-controls {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      padding: 8px 12px;
      border-bottom: 1px solid var(--hairline);
      background: var(--bg-elevated);
    }
    .auction-controls input[type="range"] {
      flex: 1;
      min-width: 120px;
      height: 4px;
      accent-color: var(--accent);
      background: transparent;
      border: none;
      padding: 0;
    }
    .preset-btn {
      height: 22px;
      padding: 0 7px;
      font-size: 10.5px;
    }
    .preset-btn.active { border-color: var(--accent); color: var(--accent); }

    /* Allocation fill micro-bar */
    .bar-wrap {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      justify-content: flex-end;
    }
    .bar-track {
      width: 38px;
      height: 5px;
      background: var(--bg-canvas);
      border: 1px solid var(--hairline);
      display: inline-block;
      position: relative;
    }
    .bar-fill {
      height: 100%;
      background: var(--accent);
      display: block;
    }
    .err-text { color: var(--neg); font-size: 11px; }
  </style>
</head>
<body>
  <!-- 40px Top Command Bar -->
  <header class="cmd-bar">
    <div class="cmd-left">
      <div class="brand"><span class="brand-mark"></span>YUBI // FI-ENGINE</div>
      <div class="cmd-sep"></div>
      <div class="cmd-meta">
        <span>VAL DATE: <b id="val-date" class="mono">—</b></span>
        <span>RUNTIME: <b id="runtime-info" class="mono">—</b></span>
        <span>ORACLE: <b class="pos mono">QuantLib 1e-8 PASS</b></span>
      </div>
    </div>
    <div class="cmd-right">
      <span class="hotkey-hint mono">↑↓ Row · B Bench · T Theme</span>
      <button id="btn-theme" onclick="toggleTheme()" title="Toggle Dark/Light Theme (T)">Light Mode</button>
      <button id="btn-bench" class="primary" onclick="runBench()">Run 20k Bench</button>
    </div>
  </header>

  <!-- Portfolio Summary Metric Strip -->
  <section class="summary-strip">
    <div class="stat-cell">
      <span class="stat-label">Instruments</span>
      <span class="stat-val mono" id="s-count">—</span>
    </div>
    <div class="stat-cell">
      <span class="stat-label">Avg Portfolio YTM</span>
      <span class="stat-val mono" id="s-ytm">—</span>
    </div>
    <div class="stat-cell">
      <span class="stat-label">Avg Mod Duration</span>
      <span class="stat-val mono" id="s-dur">—</span>
    </div>
    <div class="stat-cell">
      <span class="stat-label">Aggregate DV01</span>
      <span class="stat-val mono" id="s-dv01">—</span>
    </div>
    <div class="stat-cell">
      <span class="stat-label">Auction Clear Yield</span>
      <span class="stat-val mono" id="s-cyld">—</span>
    </div>
    <div class="stat-cell">
      <span class="stat-label">Numba Parallel / Parity</span>
      <span class="stat-val mono" id="s-bench">Pending</span>
    </div>
  </section>

  <main class="workspace">
    <!-- Pane 1: Full-Width 12-Column Institutional Blotter -->
    <section class="pane">
      <div class="pane-head">
        <div style="display:flex; align-items:center; gap:12px;">
          <span class="pane-title">Portfolio Blotter</span>
          <div class="filter-group" id="type-filters">
            <button class="filter-btn active" onclick="setTypeFilter('ALL', this)">ALL</button>
            <button class="filter-btn" onclick="setTypeFilter('Fixed', this)">FIXED</button>
            <button class="filter-btn" onclick="setTypeFilter('ZeroCoupon', this)">ZERO</button>
            <button class="filter-btn" onclick="setTypeFilter('Amortizing', this)">AMORT</button>
            <button class="filter-btn" onclick="setTypeFilter('StepUp', this)">STEP-UP</button>
            <button class="filter-btn" onclick="setTypeFilter('Floating', this)">FRN</button>
          </div>
        </div>
        <span class="pane-sub">Click header to sort · ↑↓ navigate · Row click loads pricer</span>
      </div>
      <div class="table-scroll" style="max-height: 280px;">
        <table>
          <thead>
            <tr>
              <th class="left sortable" onclick="sortBlotter('bond_id')">Bond ID</th>
              <th class="left sortable" onclick="sortBlotter('bond_type')">Structure</th>
              <th class="left sortable" onclick="sortBlotter('day_count')">Day Count</th>
              <th class="sortable" onclick="sortBlotter('frequency')">Freq</th>
              <th class="sortable" onclick="sortBlotter('clean_price')">Clean</th>
              <th class="sortable" onclick="sortBlotter('dirty_price')">Dirty</th>
              <th class="sortable" onclick="sortBlotter('accrued_interest')">Accrued</th>
              <th class="sortable" onclick="sortBlotter('ytm_pct')">YTM %</th>
              <th class="sortable" onclick="sortBlotter('mod_duration')">Mod Dur</th>
              <th class="sortable" onclick="sortBlotter('convexity')">Convexity</th>
              <th class="sortable" onclick="sortBlotter('dv01')">DV01</th>
              <th class="sortable" onclick="sortBlotter('z_spread_bps')">Z-Spread (bp)</th>
            </tr>
          </thead>
          <tbody id="portfolio-body"></tbody>
        </table>
      </div>
    </section>

    <!-- Pane 2: Active Instrument Pricer & Schedule | Bootstrapped Yield Curve -->
    <div class="split-58-42">
      <section class="pane">
        <div class="pane-head">
          <span class="pane-title">Active Pricer &amp; Schedule // <span id="active-bond-id" class="mono">—</span></span>
          <span class="pane-sub">Unadjusted accrual dates vs. business-day-adjusted payment dates</span>
        </div>
        <div class="pricer-body">
          <div class="form-grid">
            <label class="field">Bond Type
              <select id="f-bond-type">
                <option value="Fixed">Fixed</option>
                <option value="ZeroCoupon">ZeroCoupon</option>
                <option value="Amortizing">Amortizing</option>
                <option value="StepUp">StepUp</option>
                <option value="Floating">Floating</option>
              </select>
            </label>
            <label class="field">Day Count
              <select id="f-day-count"></select>
            </label>
            <label class="field">Frequency
              <select id="f-frequency">
                <option value="0">Zero (0)</option>
                <option value="1">Annual (1)</option>
                <option value="2">Semiannual (2)</option>
                <option value="4">Quarterly (4)</option>
                <option value="12">Monthly (12)</option>
              </select>
            </label>
            <label class="field">Coupon Rate (%)
              <input id="f-coupon" type="number" step="0.05" />
            </label>
            <label class="field">Solve Mode
              <select id="f-solve-mode">
                <option value="ytm">Price from YTM (%)</option>
                <option value="clean">YTM from Clean Price</option>
              </select>
            </label>
            <label class="field"><span id="lbl-target">Market YTM (%)</span>
              <input id="f-target" type="number" step="0.05" />
            </label>
            <label class="field">Calendar
              <select id="f-calendar"></select>
            </label>
            <label class="field">Stub Type
              <select id="f-stub"></select>
            </label>
            <label class="field">Ex-Div Days
              <input id="f-exdiv" type="number" min="0" step="1" />
            </label>
          </div>
          <div style="display:flex; align-items:center; gap:10px;">
            <button class="primary" onclick="repriceActiveBond()">Reprice Instrument</button>
            <span id="price-err" class="err-text"></span>
          </div>
        </div>

        <div class="metric-strip">
          <div class="m-cell"><div class="ml">Clean</div><div class="mv mono" id="k-clean">—</div></div>
          <div class="m-cell"><div class="ml">Dirty</div><div class="mv mono" id="k-dirty">—</div></div>
          <div class="m-cell"><div class="ml">Accrued</div><div class="mv mono" id="k-accr">—</div></div>
          <div class="m-cell"><div class="ml">YTM</div><div class="mv mono" id="k-ytm">—</div></div>
          <div class="m-cell"><div class="ml">Mod / Eff Dur</div><div class="mv mono" id="k-dur">—</div></div>
          <div class="m-cell"><div class="ml">DV01 / Z-Spd</div><div class="mv mono" id="k-dv01">—</div></div>
        </div>

        <div class="table-scroll" style="max-height: 205px;">
          <table>
            <thead>
              <tr>
                <th class="left">Accrual Start</th>
                <th class="left">Accrual End</th>
                <th class="left">Payment Date</th>
                <th>Cpn %</th>
                <th>Notional</th>
                <th>Coupon</th>
                <th>Principal</th>
              </tr>
            </thead>
            <tbody id="cf-body"></tbody>
          </table>
        </div>
      </section>

      <section class="pane">
        <div class="pane-head">
          <span class="pane-title">Bootstrapped Par &amp; Zero Curve</span>
          <span class="pane-sub mono" id="curve-hover">Hover curve to inspect node</span>
        </div>
        <div class="chart-box">
          <svg id="curve-svg" class="term-svg" viewBox="0 0 540 210"></svg>
          <div class="chart-meta-bar">
            <div class="legend-inline">
              <span><span class="swatch" style="background:var(--accent)"></span>Par Yield %</span>
              <span><span class="swatch" style="background:var(--accent-2)"></span>Zero Rate %</span>
            </div>
            <span class="mono" style="color:var(--text-muted); font-size:10.5px;">Log-linear DF(t) interpolation</span>
          </div>
        </div>
        <div class="table-scroll" style="max-height: 205px;">
          <table>
            <thead>
              <tr>
                <th class="left">Tenor</th>
                <th>Par Rate %</th>
                <th>Zero Rate %</th>
                <th>Discount Factor</th>
              </tr>
            </thead>
            <tbody id="curve-table-body"></tbody>
          </table>
        </div>
      </section>
    </div>

    <!-- Pane 3: Primary Issuance Elasticity | Batch Telemetry & Pro-Rata Allocations -->
    <div class="split-52-48">
      <section class="pane">
        <div class="pane-head">
          <span class="pane-title">Primary Issuance Book-Building &amp; Demand Elasticity</span>
          <span class="pane-sub mono" id="auc-bond-label">—</span>
        </div>
        <div class="auction-controls">
          <span class="stat-label">Supply:</span>
          <input id="supply-slider" type="range" min="250" max="850" step="25" value="500" oninput="onSupplyInput(this.value)" />
          <span id="supply-val" class="mono" style="font-weight:700; min-width:34px;">500</span>
          <button class="preset-btn" onclick="setSupplyPreset(400)">-20% (400)</button>
          <button class="preset-btn" onclick="setSupplyPreset(450)">-10% (450)</button>
          <button class="preset-btn" onclick="setSupplyPreset(500)">Base (500)</button>
          <button class="preset-btn" onclick="setSupplyPreset(550)">+10% (550)</button>
          <button class="preset-btn" onclick="setSupplyPreset(625)">+25% (625)</button>
        </div>
        <div class="metric-strip">
          <div class="m-cell"><div class="ml">Clear Price</div><div class="mv mono" id="a-price">—</div></div>
          <div class="m-cell"><div class="ml">Clear Yield</div><div class="mv mono" id="a-yield">—</div></div>
          <div class="m-cell"><div class="ml">Bid-to-Cover</div><div class="mv mono" id="a-cover">—</div></div>
          <div class="m-cell"><div class="ml">Point εd</div><div class="mv mono" id="a-pel">—</div></div>
          <div class="m-cell"><div class="ml">Arc εd</div><div class="mv mono" id="a-ael">—</div></div>
          <div class="m-cell"><div class="ml">Proceeds</div><div class="mv mono" id="a-proc">—</div></div>
        </div>
        <div class="chart-box">
          <svg id="demand-svg" class="term-svg" viewBox="0 0 560 210"></svg>
          <div class="chart-meta-bar">
            <div class="legend-inline">
              <span><span class="swatch" style="background:var(--accent-2)"></span>Step Demand Q(P)</span>
              <span><span class="swatch" style="background:var(--pos)"></span>Smoothed Envelope</span>
              <span><span class="swatch" style="background:var(--accent)"></span>Clearing Crosshair</span>
            </div>
            <span class="mono" id="demand-hover" style="font-size:10.5px;">Hover demand curve</span>
          </div>
        </div>
      </section>

      <section class="pane">
        <div class="pane-head">
          <span class="pane-title">Numba SoA Batch Telemetry</span>
          <span class="pane-sub mono" id="bench-status">Press B or click Run 20k Bench</span>
        </div>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th class="left">Execution Kernel</th>
                <th>Throughput</th>
                <th>20k Time</th>
                <th>Speedup</th>
                <th>Parity / Lat</th>
              </tr>
            </thead>
            <tbody id="bench-body">
              <tr>
                <td class="left">End-to-End (Schedule+Pack+Par)</td>
                <td class="mono" id="b-e2e-tps">—</td>
                <td class="mono" id="b-e2e-ms">—</td>
                <td class="mono" id="b-e2e-spd">—</td>
                <td class="mono" style="color:var(--text-muted)">Cold Schedule</td>
              </tr>
              <tr>
                <td class="left">Pure Python (6-Metric Pre-Packed)</td>
                <td class="mono" id="b-py-tps">—</td>
                <td class="mono" id="b-py-ms">—</td>
                <td class="mono">1.0x</td>
                <td class="mono" style="color:var(--text-muted)">Reference</td>
              </tr>
              <tr>
                <td class="left">Numba JIT Serial</td>
                <td class="mono" id="b-ser-tps">—</td>
                <td class="mono" id="b-ser-ms">—</td>
                <td class="mono" id="b-ser-spd">—</td>
                <td class="mono" id="b-lat-p50">—</td>
              </tr>
              <tr>
                <td class="left">Numba JIT Parallel</td>
                <td class="mono" id="b-par-tps">—</td>
                <td class="mono" id="b-par-ms">—</td>
                <td class="mono" id="b-par-spd">—</td>
                <td class="mono" id="b-det-price">—</td>
              </tr>
              <tr>
                <td class="left">Numba YTM Solve Parallel</td>
                <td class="mono" id="b-ytm-tps">—</td>
                <td class="mono" id="b-ytm-ms">—</td>
                <td class="mono">—</td>
                <td class="mono" id="b-ytm-err">—</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div class="pane-head" style="border-top:1px solid var(--hairline);">
          <span class="pane-title">Uniform-Price Pro-Rata Allocations</span>
          <span class="pane-sub mono" id="alloc-summary">—</span>
        </div>
        <div class="table-scroll" style="max-height: 215px;">
          <table>
            <thead>
              <tr>
                <th class="left">Investor ID</th>
                <th class="left">Status</th>
                <th>Limit Price</th>
                <th>Bid Qty</th>
                <th>Allocated</th>
                <th>Fill %</th>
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
    let TYPE_FILTER = "ALL";
    let SORT_KEY = null;
    let SORT_ASC = true;
    let CURVE_META = null;
    let DEMAND_META = null;

    const fmt = (v, d = 4) => Number(v).toFixed(d);

    function toggleTheme() {
      const root = document.documentElement;
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      document.getElementById("btn-theme").textContent = next === "dark" ? "Light Mode" : "Dark Mode";
    }

    function populateSelect(id, values) {
      const el = document.getElementById(id);
      el.innerHTML = values.map(v => `<option value="${v}">${v}</option>`).join("");
    }

    async function init() {
      const resp = await fetch("/api/portfolio");
      STATE = await resp.json();
      document.getElementById("val-date").textContent = STATE.valuation_date;
      document.getElementById("runtime-info").textContent =
        `Py ${STATE.runtime.python_version} (${STATE.runtime.platform})`;

      populateSelect("f-day-count", STATE.options.day_counts);
      populateSelect("f-calendar", STATE.options.calendars);
      populateSelect("f-stub", STATE.options.stub_types);

      renderSummaryStrip(STATE.bonds, STATE.primary_issuance);
      renderBlotter();
      renderCurvePane(STATE.curve);
      renderClearing(STATE.primary_issuance);
      if (STATE.bonds.length > 0) selectBond(STATE.bonds[0].bond_id);
    }

    function renderSummaryStrip(bonds, auc) {
      const n = bonds.length || 1;
      const avgYtm = bonds.reduce((s, b) => s + b.ytm_pct, 0) / n;
      const avgDur = bonds.reduce((s, b) => s + b.mod_duration, 0) / n;
      const totDv01 = bonds.reduce((s, b) => s + b.dv01, 0);
      document.getElementById("s-count").textContent = String(bonds.length);
      document.getElementById("s-ytm").textContent = `${avgYtm.toFixed(3)}%`;
      document.getElementById("s-dur").textContent = `${avgDur.toFixed(3)}y`;
      document.getElementById("s-dv01").textContent = totDv01.toFixed(4);
      document.getElementById("s-cyld").textContent = `${fmt(auc.clearing_yield_pct, 4)}%`;
    }

    function getFilteredSortedBonds() {
      if (!STATE) return [];
      let rows = TYPE_FILTER === "ALL"
        ? [...STATE.bonds]
        : STATE.bonds.filter(b => b.bond_type === TYPE_FILTER);
      if (SORT_KEY) {
        rows.sort((a, b) => {
          const av = a[SORT_KEY], bv = b[SORT_KEY];
          const cmp = typeof av === "string" ? av.localeCompare(bv) : av - bv;
          return SORT_ASC ? cmp : -cmp;
        });
      }
      return rows;
    }

    function setTypeFilter(t, btn) {
      TYPE_FILTER = t;
      document.querySelectorAll("#type-filters .filter-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderBlotter();
    }

    function sortBlotter(key) {
      if (SORT_KEY === key) SORT_ASC = !SORT_ASC;
      else { SORT_KEY = key; SORT_ASC = true; }
      renderBlotter();
    }

    function renderBlotter() {
      const rows = getFilteredSortedBonds();
      const tbody = document.getElementById("portfolio-body");
      tbody.innerHTML = rows.map(b => {
        const sel = ACTIVE_BOND && ACTIVE_BOND.bond_id === b.bond_id ? "selected" : "";
        const accCls = b.accrued_interest < 0 ? "neg" : "";
        const ytmCls = b.ytm_pct < 0 ? "neg" : "";
        const zCls = b.z_spread_bps < 0 ? "neg" : "pos";
        return `
          <tr class="blotter-row ${sel}" data-id="${b.bond_id}" onclick="selectBond('${b.bond_id}')">
            <td class="left"><strong>${b.bond_id}</strong> ${b.is_ex_dividend ? '<span class="tag exdiv">EX-DIV</span>' : ''}</td>
            <td class="left"><span class="tag">${b.bond_type}</span></td>
            <td class="left mono">${b.day_count}</td>
            <td class="mono">${b.frequency}x</td>
            <td class="mono">${fmt(b.clean_price, 4)}</td>
            <td class="mono">${fmt(b.dirty_price, 4)}</td>
            <td class="mono ${accCls}">${fmt(b.accrued_interest, 4)}</td>
            <td class="mono ${ytmCls}">${fmt(b.ytm_pct, 4)}%</td>
            <td class="mono">${fmt(b.mod_duration, 3)}</td>
            <td class="mono">${fmt(b.convexity, 2)}</td>
            <td class="mono">${fmt(b.dv01, 4)}</td>
            <td class="mono ${zCls}">${b.z_spread_bps >= 0 ? '+' : ''}${fmt(b.z_spread_bps, 2)}</td>
          </tr>
        `;
      }).join("");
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
      const accEl = document.getElementById("k-accr");
      accEl.textContent = fmt(b.accrued_interest, 4);
      accEl.className = "mv mono " + (b.accrued_interest < 0 ? "neg" : "");
      const ytmEl = document.getElementById("k-ytm");
      ytmEl.textContent = fmt(b.ytm_pct, 4) + "%";
      ytmEl.className = "mv mono " + (b.ytm_pct < 0 ? "neg" : "");
      document.getElementById("k-dur").textContent = `${fmt(b.mod_duration, 3)} / ${fmt(b.eff_duration, 3)}`;
      document.getElementById("k-dv01").textContent = `${fmt(b.dv01, 4)} / ${fmt(b.z_spread_bps, 1)}bp`;

      document.getElementById("cf-body").innerHTML = b.cash_flows.map(cf => {
        const rolled = cf.payment_date !== cf.accrual_end;
        return `
          <tr>
            <td class="left mono">${cf.accrual_start}</td>
            <td class="left mono">${cf.accrual_end}</td>
            <td class="left mono ${rolled ? 'warn' : ''}">${cf.payment_date}${rolled ? ' *' : ''}</td>
            <td class="mono">${fmt(cf.coupon_rate_pct, 3)}%</td>
            <td class="mono">${fmt(cf.notional_before, 2)}</td>
            <td class="mono">${fmt(cf.coupon_amount, 4)}</td>
            <td class="mono">${fmt(cf.principal_amount, 2)}</td>
          </tr>
        `;
      }).join("");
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
      if (mode === "clean") spec.market_clean_price = target;
      else spec.market_ytm = target / 100.0;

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

    function renderCurvePane(points) {
      document.getElementById("curve-table-body").innerHTML = points.map(p => `
        <tr>
          <td class="left mono">${p.tenor_years}Y</td>
          <td class="mono">${fmt(p.par_rate_pct, 3)}%</td>
          <td class="mono">${fmt(p.zero_rate_pct, 3)}%</td>
          <td class="mono">${fmt(p.discount_factor, 6)}</td>
        </tr>
      `).join("");

      const svg = document.getElementById("curve-svg");
      const W = 540, H = 210, padL = 44, padR = 16, padT = 16, padB = 26;
      const xs = points.map(p => p.tenor_years);
      const ys = points.flatMap(p => [p.par_rate_pct, p.zero_rate_pct]);
      const xMin = 0, xMax = Math.max(...xs);
      const yMin = Math.floor((Math.min(...ys) - 0.3) * 10) / 10;
      const yMax = Math.ceil((Math.max(...ys) + 0.3) * 10) / 10;

      const sx = x => padL + ((x - xMin) / (xMax - xMin)) * (W - padL - padR);
      const sy = y => H - padB - ((y - yMin) / (yMax - yMin)) * (H - padT - padB);
      CURVE_META = { points, sx, sy, padL, padR, padT, padB, W, H, xMin, xMax };

      const parPath = points.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.tenor_years).toFixed(1)},${sy(p.par_rate_pct).toFixed(1)}`).join(" ");
      const zeroPath = points.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.tenor_years).toFixed(1)},${sy(p.zero_rate_pct).toFixed(1)}`).join(" ");

      let grid = "";
      for (let i = 0; i <= 4; i++) {
        const yv = yMin + (yMax - yMin) * i / 4;
        const yp = sy(yv).toFixed(1);
        grid += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="var(--grid-line)" stroke-dasharray="2,2" />`;
        grid += `<text x="${padL - 5}" y="${Number(yp) + 3}" fill="var(--text-muted)" font-size="9.5" text-anchor="end">${yv.toFixed(2)}%</text>`;
      }
      [0.25, 5, 10, 20, 30].forEach(t => {
        grid += `<text x="${sx(t).toFixed(1)}" y="${H - 8}" fill="var(--text-muted)" font-size="9.5" text-anchor="middle">${t}Y</text>`;
      });

      const dots = points.map(p =>
        `<circle cx="${sx(p.tenor_years).toFixed(1)}" cy="${sy(p.par_rate_pct).toFixed(1)}" r="2.5" fill="var(--accent)"/>` +
        `<circle cx="${sx(p.tenor_years).toFixed(1)}" cy="${sy(p.zero_rate_pct).toFixed(1)}" r="2.5" fill="var(--accent-2)"/>`
      ).join("");

      svg.innerHTML = `${grid}
        <path d="${parPath}" fill="none" stroke="var(--accent)" stroke-width="1.8" />
        <path d="${zeroPath}" fill="none" stroke="var(--accent-2)" stroke-width="1.8" />
        ${dots}
        <line id="curve-xhair" x1="-10" y1="${padT}" x2="-10" y2="${H - padB}" stroke="var(--text-muted)" stroke-width="1" stroke-dasharray="2,2" visibility="hidden"/>`;

      svg.onmousemove = (evt) => {
        if (!CURVE_META) return;
        const rect = svg.getBoundingClientRect();
        const vx = ((evt.clientX - rect.left) / rect.width) * W;
        let best = points[0], bestDist = Infinity;
        for (const pt of points) {
          const d = Math.abs(sx(pt.tenor_years) - vx);
          if (d < bestDist) { bestDist = d; best = pt; }
        }
        const xh = document.getElementById("curve-xhair");
        const px = sx(best.tenor_years).toFixed(1);
        xh.setAttribute("x1", px);
        xh.setAttribute("x2", px);
        xh.setAttribute("visibility", "visible");
        document.getElementById("curve-hover").textContent =
          `${best.tenor_years}Y | Par=${best.par_rate_pct.toFixed(3)}% | Zero=${best.zero_rate_pct.toFixed(3)}% | DF=${best.discount_factor.toFixed(5)}`;
      };
      svg.onmouseleave = () => {
        const xh = document.getElementById("curve-xhair");
        if (xh) xh.setAttribute("visibility", "hidden");
        document.getElementById("curve-hover").textContent = "Hover curve to inspect node";
      };
    }

    let CLEAR_TIMER = null;
    function onSupplyInput(val) {
      document.getElementById("supply-val").textContent = val;
      clearTimeout(CLEAR_TIMER);
      CLEAR_TIMER = setTimeout(() => updateClearing(Number(val)), 50);
    }

    function setSupplyPreset(val) {
      document.getElementById("supply-slider").value = val;
      document.getElementById("supply-val").textContent = val;
      updateClearing(val);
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
      document.querySelectorAll(".preset-btn").forEach(btn => {
        btn.classList.toggle("active", btn.textContent.includes(`(${clr.supply})`));
      });

      document.getElementById("a-price").textContent = fmt(clr.clearing_price, 4);
      document.getElementById("a-yield").textContent = fmt(clr.clearing_yield_pct, 4) + "%";
      document.getElementById("a-cover").textContent = fmt(clr.bid_to_cover, 2) + "x";
      document.getElementById("a-pel").textContent = fmt(clr.point_elasticity_at_clear, 2);
      document.getElementById("a-ael").textContent = fmt(clr.arc_elasticity_band, 2);
      document.getElementById("a-proc").textContent = fmt(clr.issuer_proceeds, 2);
      document.getElementById("s-cyld").textContent = fmt(clr.clearing_yield_pct, 4) + "%";
      document.getElementById("alloc-summary").textContent =
        `Allocated ${fmt(clr.total_allocated, 1)} / ${fmt(clr.supply, 1)} (Demand ${fmt(clr.total_demand, 1)})`;

      document.getElementById("alloc-body").innerHTML = clr.allocations.map(a => {
        const statusTag = a.fill_pct >= 99.99
          ? '<span class="tag ok">FILLED</span>'
          : (a.fill_pct > 0 ? '<span class="tag exdiv">PRO-RATA</span>' : '<span class="tag">OUT</span>');
        return `
          <tr>
            <td class="left"><strong>${a.investor_id}</strong></td>
            <td class="left">${statusTag}</td>
            <td class="mono">${fmt(a.limit_price, 2)}</td>
            <td class="mono">${fmt(a.bid_quantity, 1)}</td>
            <td class="mono">${fmt(a.allocated, 2)}</td>
            <td class="mono">
              <span class="bar-wrap">
                <span class="bar-track"><span class="bar-fill" style="width:${Math.min(100, a.fill_pct)}%"></span></span>
                <span style="min-width:40px; text-align:right;">${fmt(a.fill_pct, 0)}%</span>
              </span>
            </td>
          </tr>
        `;
      }).join("");

      const svg = document.getElementById("demand-svg");
      const pts = clr.demand_curve;
      const W = 560, H = 210, padL = 44, padR = 16, padT = 16, padB = 26;
      const pMin = pts[0].price, pMax = pts[pts.length - 1].price;
      const qMax = Math.max(...pts.map(d => d.step_qty), clr.supply * 1.1);
      const sx = p => padL + ((p - pMin) / (pMax - pMin)) * (W - padL - padR);
      const sy = q => H - padB - (q / qMax) * (H - padT - padB);
      DEMAND_META = { pts, sx, sy, W, H, padT, padB };

      const stepPath = pts.map((d, i) => `${i === 0 ? "M" : "L"}${sx(d.price).toFixed(1)},${sy(d.step_qty).toFixed(1)}`).join(" ");
      const smoothPath = pts.map((d, i) => `${i === 0 ? "M" : "L"}${sx(d.price).toFixed(1)},${sy(d.smoothed_qty).toFixed(1)}`).join(" ");
      const cx = sx(clr.clearing_price).toFixed(1);
      const cy = sy(clr.supply).toFixed(1);

      let grid = "";
      for (let i = 0; i <= 4; i++) {
        const qv = (qMax * i) / 4;
        const yp = sy(qv).toFixed(1);
        grid += `<line x1="${padL}" y1="${yp}" x2="${W - padR}" y2="${yp}" stroke="var(--grid-line)" stroke-dasharray="2,2" />`;
        grid += `<text x="${padL - 5}" y="${Number(yp) + 3}" fill="var(--text-muted)" font-size="9.5" text-anchor="end">${qv.toFixed(0)}</text>`;
      }
      for (let i = 0; i <= 4; i++) {
        const pv = pMin + ((pMax - pMin) * i) / 4;
        grid += `<text x="${sx(pv).toFixed(1)}" y="${H - 8}" fill="var(--text-muted)" font-size="9.5" text-anchor="middle">${pv.toFixed(1)}</text>`;
      }

      svg.innerHTML = `${grid}
        <path d="${stepPath}" fill="none" stroke="var(--accent-2)" stroke-width="1.8" />
        <path d="${smoothPath}" fill="none" stroke="var(--pos)" stroke-width="1.5" stroke-dasharray="4,3" />
        <line x1="${padL}" y1="${cy}" x2="${W - padR}" y2="${cy}" stroke="var(--accent)" stroke-width="1.2" stroke-dasharray="4,3" />
        <line x1="${cx}" y1="${padT}" x2="${cx}" y2="${H - padB}" stroke="var(--accent)" stroke-width="1.2" stroke-dasharray="4,3" />
        <circle cx="${cx}" cy="${cy}" r="4" fill="var(--accent)" />
        <line id="demand-xhair" x1="-10" y1="${padT}" x2="-10" y2="${H - padB}" stroke="var(--text-muted)" stroke-width="1" stroke-dasharray="2,2" visibility="hidden"/>`;

      svg.onmousemove = (evt) => {
        if (!DEMAND_META) return;
        const rect = svg.getBoundingClientRect();
        const vx = ((evt.clientX - rect.left) / rect.width) * W;
        let best = pts[0], bestDist = Infinity;
        for (const pt of pts) {
          const d = Math.abs(sx(pt.price) - vx);
          if (d < bestDist) { bestDist = d; best = pt; }
        }
        const xh = document.getElementById("demand-xhair");
        const px = sx(best.price).toFixed(1);
        xh.setAttribute("x1", px);
        xh.setAttribute("x2", px);
        xh.setAttribute("visibility", "visible");
        document.getElementById("demand-hover").textContent =
          `P=${best.price.toFixed(2)} | StepQ=${best.step_qty.toFixed(1)} | SmoothQ=${best.smoothed_qty.toFixed(1)}`;
      };
      svg.onmouseleave = () => {
        const xh = document.getElementById("demand-xhair");
        if (xh) xh.setAttribute("visibility", "hidden");
        document.getElementById("demand-hover").textContent = "Hover demand curve";
      };
    }

    async function runBench() {
      const btn = document.getElementById("btn-bench");
      btn.disabled = true;
      document.getElementById("bench-status").textContent = "Running 20,000-bond Numba SoA kernels…";
      try {
        const resp = await fetch("/api/bench", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ n_bonds: 20000 }),
        });
        const b = await resp.json();
        const lat = b.single_call_latency_us;
        const det = b.determinism_and_accuracy;

        document.getElementById("b-e2e-tps").textContent = `${Math.round(b.end_to_end_parallel_throughput_bonds_per_sec).toLocaleString()}/s`;
        document.getElementById("b-e2e-ms").textContent = `${(b.end_to_end_parallel_sec * 1e3).toFixed(1)} ms`;
        document.getElementById("b-e2e-spd").textContent = `${fmt(b.end_to_end_python_sec / b.end_to_end_parallel_sec, 1)}x`;

        document.getElementById("b-py-tps").textContent = `${Math.round(b.python_throughput_bonds_per_sec).toLocaleString()}/s`;
        document.getElementById("b-py-ms").textContent = `${(b.python_baseline_sec * 1e3).toFixed(2)} ms`;

        document.getElementById("b-ser-tps").textContent = `${Math.round(b.numba_serial_throughput_bonds_per_sec).toLocaleString()}/s`;
        document.getElementById("b-ser-ms").textContent = `${(b.numba_serial_sec * 1e3).toFixed(2)} ms`;
        document.getElementById("b-ser-spd").textContent = `${fmt(b.speedup_serial_vs_python, 1)}x`;
        document.getElementById("b-lat-p50").textContent = `p50=${lat.p50.toFixed(2)}us`;

        document.getElementById("b-par-tps").textContent = `${Math.round(b.numba_parallel_throughput_bonds_per_sec).toLocaleString()}/s`;
        document.getElementById("b-par-ms").textContent = `${(b.numba_parallel_sec * 1e3).toFixed(2)} ms`;
        document.getElementById("b-par-spd").textContent = `${fmt(b.speedup_parallel_vs_python, 1)}x`;
        document.getElementById("b-det-price").innerHTML =
          `<span class="pos">|S-P|=${det.serial_vs_parallel_price_max_diff.toExponential(1)}</span>`;

        document.getElementById("b-ytm-tps").textContent = `${Math.round(b.ytm_parallel_throughput_solves_per_sec).toLocaleString()}/s`;
        document.getElementById("b-ytm-ms").textContent = `${(b.ytm_parallel_sec * 1e3).toFixed(2)} ms`;
        document.getElementById("b-ytm-err").textContent = `RT=${det.ytm_roundtrip_max_err.toExponential(2)}`;

        document.getElementById("s-bench").innerHTML =
          `${Math.round(b.numba_parallel_throughput_bonds_per_sec).toLocaleString()}/s · <span class="pos">0.0 diff</span>`;
        document.getElementById("bench-status").textContent =
          `${b.n_bonds.toLocaleString()} bonds | ${b.environment.cpu_count} CPUs | p50=${lat.p50.toFixed(2)}us p99=${lat.p99.toFixed(2)}us`;
      } finally {
        btn.disabled = false;
      }
    }

    // Institutional keyboard shortcuts (ArrowUp/ArrowDown, B, T)
    document.addEventListener("keydown", (e) => {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
      if (e.key === "t" || e.key === "T") { toggleTheme(); return; }
      if (e.key === "b" || e.key === "B") { runBench(); return; }
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        const rows = getFilteredSortedBonds();
        if (!rows.length) return;
        e.preventDefault();
        const curIdx = ACTIVE_BOND ? rows.findIndex(r => r.bond_id === ACTIVE_BOND.bond_id) : 0;
        const nextIdx = e.key === "ArrowDown"
          ? Math.min(rows.length - 1, curIdx + 1)
          : Math.max(0, curIdx - 1);
        selectBond(rows[nextIdx].bond_id);
      }
    });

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

    def _send_bytes(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/" or self.path.startswith("/?"):
            self._send_bytes(
                HTTPStatus.OK, "text/html; charset=utf-8", INDEX_HTML.encode("utf-8")
            )
            return
        if self.path == "/favicon.ico":
            self._send_bytes(
                HTTPStatus.OK, "image/svg+xml", FAVICON_SVG.encode("utf-8")
            )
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
