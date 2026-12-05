"""Command-line interface for end-to-end sample evaluation, portfolio pricing, and benchmarking."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any

from bond_engine.batch import run_benchmark
from bond_engine.curve import YieldCurve
from bond_engine.elasticity import (
    bond_yield_elasticity,
    clear_primary_issuance,
    supply_shock_analysis,
)
from bond_engine.pricing import price_bond
from bond_engine.types import (
    BidOrder,
    BondSpec,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StubType,
)


def _parse_date(val: str) -> date:
    return date.fromisoformat(val)


def _spec_from_dict(item: dict[str, Any]) -> BondSpec:
    amort = tuple(
        (_parse_date(d), float(frac))
        for d, frac in item.get("amortization_schedule", [])
    )
    step_up = tuple(
        (_parse_date(d), float(rate))
        for d, rate in item.get("step_up_schedule", [])
    )
    return BondSpec(
        bond_id=item["bond_id"],
        issue_date=_parse_date(item["issue_date"]),
        maturity_date=_parse_date(item["maturity_date"]),
        coupon_rate=float(item["coupon_rate"]),
        face_value=float(item.get("face_value", 100.0)),
        frequency=Frequency(int(item.get("frequency", 2))),
        day_count=DayCountConvention(item.get("day_count", "ACT/ACT ICMA")),
        business_day_convention=BusinessDayConvention(
            item.get("business_day_convention", "Following")
        ),
        calendar=item.get("calendar", "NONE"),
        end_of_month=bool(item.get("end_of_month", False)),
        stub_type=StubType(item.get("stub_type", "ShortFront")),
        ex_dividend_days=int(item.get("ex_dividend_days", 0)),
        bond_type=BondType(item.get("bond_type", "Fixed")),
        amortization_schedule=amort,
        step_up_schedule=step_up,
        spread=float(item.get("spread", 0.0)),
        floor_rate=(
            float(item["floor_rate"]) if item.get("floor_rate") is not None else None
        ),
        cap_rate=float(item["cap_rate"]) if item.get("cap_rate") is not None else None,
        dated_date=(
            _parse_date(item["dated_date"]) if item.get("dated_date") else None
        ),
    )


def evaluate_portfolio_file(input_path: Path) -> dict[str, Any]:
    """Load a portfolio JSON file and run pricing, risk, Z-spread, and elasticity evaluation."""
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    val_date = _parse_date(payload["valuation_date"])

    par_quotes = [
        (float(node["tenor_years"]), float(node["par_rate"]))
        for node in payload["par_curve"]
    ]
    curve = YieldCurve.bootstrap_from_par_curve(val_date, par_quotes, frequency=2)

    priced_bonds: list[dict[str, Any]] = []
    spec_by_id: dict[str, BondSpec] = {}
    for entry in payload["bonds"]:
        spec = _spec_from_dict(entry)
        spec_by_id[spec.bond_id] = spec
        settle = _parse_date(entry.get("settlement_date", payload["valuation_date"]))
        ytm_in = float(entry["market_ytm"]) if entry.get("market_ytm") is not None else None
        clean_in = (
            float(entry["market_clean_price"])
            if entry.get("market_clean_price") is not None
            else None
        )
        idx_rate = float(entry["index_rate"]) if entry.get("index_rate") is not None else None

        res = price_bond(
            spec,
            settle,
            ytm=ytm_in,
            clean_price=clean_in,
            curve=curve,
            index_rate=idx_rate,
        )
        y_el = bond_yield_elasticity(spec, settle, res.ytm, delta_y_bps=25.0)
        priced_bonds.append(
            {
                "bond_id": res.bond_id,
                "bond_type": spec.bond_type.value,
                "day_count": spec.day_count.value,
                "clean_price": round(res.clean_price, 6),
                "dirty_price": round(res.dirty_price, 6),
                "accrued_interest": round(res.accrued_interest, 6),
                "ytm_pct": round(res.ytm * 100.0, 6),
                "mod_duration": round(res.modified_duration, 6),
                "eff_duration": round(res.effective_duration, 6),
                "convexity": round(res.convexity, 6),
                "dv01": round(res.dv01, 6),
                "z_spread_bps": round((res.z_spread or 0.0) * 10_000.0, 3),
                "is_ex_dividend": res.is_ex_dividend,
                "taylor_error_25bps": round(y_el["taylor_approximation_error"], 8),
            }
        )

    auction_summary: dict[str, Any] | None = None
    if "primary_issuance" in payload:
        iss = payload["primary_issuance"]
        ref_spec = spec_by_id[iss["bond_id"]]
        iss_settle = _parse_date(iss.get("settlement_date", payload["valuation_date"]))
        supply = float(iss["supply"])
        bids = [
            BidOrder(
                investor_id=b["investor_id"],
                limit_price=float(b["limit_price"]),
                quantity=float(b["quantity"]),
            )
            for b in iss["bids"]
        ]
        base_clear = clear_primary_issuance(bids, supply, spec=ref_spec, settlement_date=iss_settle)
        shocks = supply_shock_analysis(
            bids,
            supply,
            shock_pcts=(-0.20, -0.10, 0.0, 0.10, 0.25),
            spec=ref_spec,
            settlement_date=iss_settle,
        )
        auction_summary = {
            "bond_id": ref_spec.bond_id,
            "base_supply": supply,
            "clearing_price": round(base_clear.clearing_price, 6),
            "clearing_yield_pct": round((base_clear.clearing_yield or 0.0) * 100.0, 6),
            "total_demand": base_clear.total_demand,
            "total_allocated": base_clear.total_allocated,
            "bid_to_cover": round(base_clear.bid_to_cover, 4),
            "point_elasticity_at_clear": round(base_clear.point_elasticity_at_clear, 4),
            "arc_elasticity_band": round(base_clear.arc_elasticity_band, 4),
            "supply_shocks": [
                {
                    "supply": round(s.supply, 2),
                    "clearing_price": round(s.clearing_price, 6),
                    "clearing_yield_pct": round((s.clearing_yield or 0.0) * 100.0, 6),
                    "bid_to_cover": round(s.bid_to_cover, 4),
                }
                for s in shocks
            ],
        }

    return {
        "valuation_date": val_date.isoformat(),
        "bonds": priced_bonds,
        "primary_issuance_clearing": auction_summary,
    }


def _default_data_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "sample_portfolio.json"


def _print_report(portfolio_out: dict[str, Any], bench_out: dict[str, Any] | None) -> None:
    print("=" * 88)
    print(f"YUBI HIGH-PRECISION BOND PRICING ENGINE  |  Valuation Date: {portfolio_out['valuation_date']}")
    print("=" * 88)
    header = (
        f"{'Bond ID':<18} {'Type':<10} {'DayCount':<13} {'Clean':>9} "
        f"{'Dirty':>9} {'Accr':>8} {'YTM%':>8} {'ModDur':>7} {'ZSpd(bp)':>9}"
    )
    print(header)
    print("-" * 88)
    for b in portfolio_out["bonds"]:
        print(
            f"{b['bond_id']:<18} {b['bond_type']:<10} {b['day_count']:<13} "
            f"{b['clean_price']:>9.4f} {b['dirty_price']:>9.4f} {b['accrued_interest']:>8.4f} "
            f"{b['ytm_pct']:>8.4f} {b['mod_duration']:>7.4f} {b['z_spread_bps']:>9.2f}"
        )

    auc = portfolio_out.get("primary_issuance_clearing")
    if auc is not None:
        print("\n--- Primary Issuance Book-Building & Price Elasticity of Demand ---")
        print(
            f"Bond: {auc['bond_id']} | Supply: {auc['base_supply']:.1f} | "
            f"Total Demand: {auc['total_demand']:.1f} | Bid-to-Cover: {auc['bid_to_cover']:.2f}x"
        )
        print(
            f"Clearing Price: {auc['clearing_price']:.4f} | "
            f"Clearing Yield: {auc['clearing_yield_pct']:.4f}% | "
            f"Point Elasticity: {auc['point_elasticity_at_clear']:.3f} | "
            f"Arc Elasticity: {auc['arc_elasticity_band']:.3f}"
        )
        print("Supply Shock Sensitivity:")
        for s in auc["supply_shocks"]:
            print(
                f"  Supply={s['supply']:>8.1f} -> ClearPrice={s['clearing_price']:.4f}, "
                f"ClearYield={s['clearing_yield_pct']:.4f}%, Cover={s['bid_to_cover']:.2f}x"
            )

    if bench_out is not None:
        print("\n--- High-Throughput Deterministic Batch Benchmark (Median-of-5) ---")
        env = bench_out["environment"]
        det = bench_out["determinism_and_accuracy"]
        lat = bench_out["single_call_latency_us"]
        print(
            f"Env: Python {env['python_version']} | NumPy {env['numpy_version']} | "
            f"Numba {env['numba_version']} (threads={env['numba_threads']}, layer={env['numba_threading_layer']}) | "
            f"CPUs={env['cpu_count']} | Bonds={bench_out['n_bonds']:,} "
            f"(max {bench_out['max_cash_flows_per_bond']} CFs/bond | trials={bench_out['trials']})"
        )
        print(
            f"End-to-End (Pack+Par): {bench_out['end_to_end_parallel_throughput_bonds_per_sec']:>10,.0f} bonds/s "
            f"(pack={bench_out['pack_schedule_sec']*1e3:.2f} ms + kernel={bench_out['numba_parallel_sec']*1e3:.2f} ms)"
        )
        print(
            f"Python 6-Metric Base : {bench_out['python_throughput_bonds_per_sec']:>10,.0f} bonds/s "
            f"({bench_out['python_baseline_sec']*1e3:.2f} ms)"
        )
        print(
            f"Numba JIT Serial     : {bench_out['numba_serial_throughput_bonds_per_sec']:>10,.0f} bonds/s "
            f"({bench_out['numba_serial_sec']*1e3:.2f} ms | {bench_out['speedup_serial_vs_python']:.1f}x)"
        )
        print(
            f"Numba JIT Parallel   : {bench_out['numba_parallel_throughput_bonds_per_sec']:>10,.0f} bonds/s "
            f"({bench_out['numba_parallel_sec']*1e3:.2f} ms | {bench_out['speedup_parallel_vs_python']:.1f}x | "
            f"{bench_out['amortized_batch_us_per_bond_parallel']:.3f} us/bond)"
        )
        print(
            f"YTM Solve Parallel   : {bench_out['ytm_parallel_throughput_solves_per_sec']:>10,.0f} solves/s "
            f"({bench_out['ytm_parallel_sec']*1e3:.2f} ms)"
        )
        print(
            f"Single-Call Latency  : p50={lat['p50']:.2f} us | p95={lat['p95']:.2f} us | p99={lat['p99']:.2f} us"
        )
        print(
            f"Parity & Accuracy    : |Ser-Par|={det['serial_vs_parallel_price_max_diff']:.1e} | "
            f"|Py6-JIT|={det['python_vs_jit_max_diff']:.2e} | "
            f"YTM RoundTrip MaxErr={det['ytm_roundtrip_max_err']:.2e}"
        )
    print("=" * 88)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bond-engine",
        description="Yubi High-Precision Bond Pricing Engine CLI",
    )
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Run full sample portfolio valuation, elasticity & benchmark")
    p_run.add_argument("--input", type=Path, default=_default_data_path())
    p_run.add_argument("--n-bonds", type=int, default=20_000)
    p_run.add_argument("--json-out", type=Path, default=None)

    p_price = sub.add_parser("price", help="Price an arbitrary portfolio JSON file")
    p_price.add_argument("--input", type=Path, required=True)
    p_price.add_argument("--json-out", type=Path, default=None)

    p_bench = sub.add_parser("bench", help="Run deterministic batch throughput & latency benchmark")
    p_bench.add_argument("--n-bonds", type=int, default=20_000)
    p_bench.add_argument("--json-out", type=Path, default=None)

    p_serve = sub.add_parser("serve", help="Start interactive fixed-income Web UI workbench")
    p_serve.add_argument("--host", type=str, default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--input", type=Path, default=_default_data_path())

    args = parser.parse_args(argv)
    cmd = args.command or "run"

    if cmd == "run":
        input_path = getattr(args, "input", _default_data_path())
        n_bonds = getattr(args, "n_bonds", 20_000)
        json_out = getattr(args, "json_out", None)
        port_out = evaluate_portfolio_file(input_path)
        bench_out = run_benchmark(n_bonds=n_bonds)
        _print_report(port_out, bench_out)
        if json_out is not None:
            json_out.write_text(
                json.dumps({"portfolio": port_out, "benchmark": bench_out}, indent=2),
                encoding="utf-8",
            )
        return 0

    if cmd == "price":
        port_out = evaluate_portfolio_file(args.input)
        _print_report(port_out, None)
        if args.json_out is not None:
            args.json_out.write_text(json.dumps(port_out, indent=2), encoding="utf-8")
        return 0

    if cmd == "bench":
        bench_out = run_benchmark(n_bonds=args.n_bonds)
        print(json.dumps(bench_out, indent=2))
        if args.json_out is not None:
            args.json_out.write_text(json.dumps(bench_out, indent=2), encoding="utf-8")
        return 0

    if cmd == "serve":
        from bond_engine.web import serve_ui

        serve_ui(host=args.host, port=args.port, data_path=args.input)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
