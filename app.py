from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Literal, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from numpy.typing import NDArray
from numpy_financial import irr as npf_irr
from scipy.stats import qmc, truncnorm, spearmanr

# ==== Session defaults & helpers ====
DEFAULT_PARAMS = {
    "capex": {"min": 514_000_000.0, "mode": 605_000_000.0, "max": 756_000_000.0},
    "growth": {"mean": 0.036, "sd": 0.015},
    "ipp": {"min": 15.0, "mode": 18.0, "max": 22.0},
    "opex": {"mean": 13.2, "sd": 0.66},
    "opening_mppa": 30.0,
    "base_non_ipp": 5.0,
    "tax_rate": 0.25,
    "deval_p": 0.005,
    "deval_mag": 0.15,
    "hurdle": 0.12,
    "discount": 0.10,
    "horizon": 15,
    "runs": 50_000,
    "seed": 42,
    "method": "mc",
}

def ensure_session_defaults():
    # Initialize once
    if "started_at" not in st.session_state:
        st.session_state["started_at"] = time.time()
    if "params" not in st.session_state:
        # copy to avoid accidental mutation of the template
        st.session_state["params"] = {k: (v.copy() if isinstance(v, dict) else v) for k, v in DEFAULT_PARAMS.items()}

def get_param(name, default=None):
    ensure_session_defaults()
    return st.session_state["params"].get(name, default)
# ==== End helpers ====

# -------------------- Defaults --------------------
DEFAULTS = {
    "capex": {"min": 514e6, "mode": 605e6, "max": 756e6},
    "growth": {"mean": 0.036, "sd": 0.015},
    "ipp": {"min": 2.0, "mode": 5.0, "max": 7.5},
    "opex": {"mean": 13.20, "sd": 0.05 * 13.20},
    "opening_mppa": 30.0,
    "base_non_ipp": 0.0,
    "tax_rate": 0.25,
    "deval_p": 0.005,
    "deval_mag": 0.15,
    "hurdle": 0.12,
    "discount": 0.10,
    "horizon": 15,
    "runs": 50_000,
    "seed": 42,
}

SCENARIOS_DIR = Path("scenarios")
SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Airport MC Dashboard", layout="wide")

# -------------------- Utils --------------------


def temp_seed(seed: int):
    class _C:
        def __enter__(self):
            self.state = np.random.get_state()
            np.random.seed(seed)
        def __exit__(self, exc_type, exc, tb):
            np.random.set_state(self.state)
    return _C()


def percentiles(x: NDArray[np.floating], qs=(0.1, 0.5, 0.9)) -> Tuple[float, float, float]:
    clean = x[np.isfinite(x)]
    if clean.size == 0:
        return (np.nan, np.nan, np.nan)
    q = np.quantile(clean, qs)
    return float(q[0]), float(q[1]), float(q[2])


# -------------------- Sampling --------------------


def inv_cdf_triangular(u: NDArray[np.floating], a: float, c: float, b: float) -> NDArray[np.floating]:
    peak = (c - a) / (b - a)
    left = u < peak
    out = np.empty_like(u)
    out[left] = a + np.sqrt(u[left] * (b - a) * (c - a))
    out[~left] = b - np.sqrt((1 - u[~left]) * (b - a) * (b - c))
    return out


def sample_triangular(n: int, a: float, c: float, b: float, method: Literal["mc", "lhs"], seed: int) -> NDArray[np.floating]:
    with temp_seed(seed):
        if method == "lhs":
            u = qmc.LatinHypercube(1, seed=seed).random(n).reshape(n)
        else:
            u = np.random.random(n)
    return inv_cdf_triangular(u, a, c, b)


def sample_truncnorm(
    n: int,
    mean: float,
    sd: float,
    lower: float,
    upper: float,
    method: Literal["mc", "lhs"],
    seed: int,
    d: int = 1,
) -> NDArray[np.floating]:
    a = (lower - mean) / sd
    b = (upper - mean) / sd
    dist = truncnorm(a=a, b=b, loc=mean, scale=sd)
    with temp_seed(seed):
        if method == "lhs":
            u = qmc.LatinHypercube(d=d, seed=seed).random(n)
            return dist.ppf(u) if d > 1 else dist.ppf(u.reshape(n))
        else:
            return dist.rvs(size=(n, d)) if d > 1 else dist.rvs(size=n)


def sample_black_swan(n: int, d: int, p: float, method: Literal["mc", "lhs"], seed: int) -> NDArray[np.floating]:
    with temp_seed(seed):
        if method == "lhs":
            u = qmc.LatinHypercube(d=d, seed=seed).random(n)
            return (u < p).astype(float)
        else:
            return (np.random.random((n, d)) < p).astype(float)


# -------------------- Financials --------------------


def npv(discount: float, cash_flows: NDArray[np.floating]) -> NDArray[np.floating]:
    t = np.arange(cash_flows.shape[1], dtype=float)
    df = 1.0 / ((1.0 + discount) ** t)
    return (cash_flows * df).sum(axis=1)


def irr(cash_flows: NDArray[np.floating]) -> NDArray[np.floating]:
    n = cash_flows.shape[0]
    out = np.full(n, np.nan)
    signs = np.signbit(cash_flows)
    valid = signs.any(axis=1) & (~signs).any(axis=1)
    for i in np.where(valid)[0]:
        try:
            r = npf_irr(cash_flows[i])
            out[i] = r if np.isfinite(r) else np.nan
        except Exception:
            out[i] = np.nan
    return out


# -------------------- Simulation --------------------


def simulate(params: dict) -> Dict[str, NDArray[np.floating]]:
    n_runs = int(params["runs"]) ; horizon = int(params["horizon"]) ; seed = int(params["seed"]) ; method = params["method"]
    # Draws
    capex = sample_triangular(n_runs, params["capex"]["min"], params["capex"]["mode"], params["capex"]["max"], method, seed)
    ipp = sample_triangular(n_runs, params["ipp"]["min"], params["ipp"]["mode"], params["ipp"]["max"], method, seed + 1)
    growth = sample_truncnorm(n_runs, params["growth"]["mean"], params["growth"]["sd"], 0.0, np.inf, method, seed + 2, d=horizon)
    opex_pp = sample_truncnorm(n_runs, params["opex"]["mean"], params["opex"]["sd"], 0.0, np.inf, method, seed + 3, d=horizon)
    deval = sample_black_swan(n_runs, horizon, params["deval_p"], method, seed + 4)

    opening = params["opening_mppa"] * 1e6
    growth_factors = 1.0 + np.clip(growth, 0.0, None)
    pax = opening * np.cumprod(growth_factors, axis=1)

    revenue = pax * (params["base_non_ipp"] + ipp[:, None])
    opex = pax * np.clip(opex_pp, 0.0, None)

    ebitda = revenue - opex
    depreciation = capex / horizon
    dep = np.repeat(depreciation[:, None], horizon, axis=1)
    pbt = ebitda - dep
    taxes = np.clip(pbt, 0.0, None) * params["tax_rate"]
    fcf_pre = pbt - taxes + dep
    fcf = np.where(deval > 0.5, fcf_pre * (1 - params["deval_mag"]), fcf_pre)

    cash = np.concatenate([(-capex)[:, None], fcf], axis=1)
    irr_vals = irr(cash)
    npv_vals = npv(params["discount"], cash)

    return {
        "irr": irr_vals,
        "npv": npv_vals,
        "capex": capex,
        "ipp": ipp,
        "growth": growth,
        "opex_pp": opex_pp,
        "deval": deval,
        "cash": cash,
        "pax": pax,
        "revenue": revenue,
        "ebitda": ebitda,
        "fcf": fcf,
    }


# -------------------- Plotting --------------------


def fig_irr_hist_kde(irr_vals: NDArray[np.floating], p10: float, p50: float, p90: float, hurdle: float) -> go.Figure:
    clean = irr_vals[np.isfinite(irr_vals)]
    fig = go.Figure()
    fig.add_histogram(x=clean, nbinsx=60, histnorm="probability density", name="IRR", opacity=0.55)
    for x, label in [(p10, "P10"), (p50, "P50"), (p90, "P90"), (hurdle, "Hurdle")]:
        fig.add_vline(x=x, line_dash="dash" if label != "Hurdle" else "dot", line_color="red" if label == "Hurdle" else "black",
                      annotation_text=label, annotation_position="top")
    fig.update_layout(title="IRR Distribution", xaxis_title="IRR", yaxis_title="Density")
    return fig


def fig_irr_cdf(irr_vals: NDArray[np.floating]) -> go.Figure:
    clean = irr_vals[np.isfinite(irr_vals)]
    xs = np.sort(clean)
    ys = np.arange(1, xs.size + 1) / xs.size if xs.size else np.array([])
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines"))
    fig.update_layout(title="IRR Empirical CDF", xaxis_title="IRR", yaxis_title="Probability")
    return fig


def fig_npv_hist(npv_vals: NDArray[np.floating]) -> go.Figure:
    clean = npv_vals[np.isfinite(npv_vals)]
    fig = go.Figure(go.Histogram(x=clean, nbinsx=60))
    fig.update_layout(title="NPV Distribution", xaxis_title="NPV", yaxis_title="Count")
    return fig


# -------------------- UI --------------------


def main():
    ensure_session_defaults()
    st.title("Airport Monte Carlo Simulation Dashboard")
    st.caption("Triangular Capex & IPP; truncated-normal growth/opex; binary devaluation haircut.")

    # Sidebar global
    with st.sidebar:
        st.header("Global Settings")
        runs = st.number_input("Number of runs", min_value=100, max_value=200_000, value=get_param("runs"), step=100)
        horizon = st.slider("Horizon (years)", 10, 25, value=get_param("horizon"), step=1)
        method = st.radio("Sampling", options=["mc", "lhs"], index=0, horizontal=True)
        seed = st.number_input("Random seed", min_value=0, value=get_param("seed"), step=1)
        discount = st.number_input("Discount rate (NPV)", min_value=0.0, max_value=1.0, value=get_param("discount"), step=0.01, format="%.2f")
        hurdle = st.number_input("Hurdle IRR", min_value=0.0, max_value=1.0, value=get_param("hurdle"), step=0.01, format="%.2f")

    tabs = st.tabs(["Assumptions", "Results", "Sensitivity & Stress", "Methods & Audit"])

    # Assumptions
    with tabs[0]:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Capex (Triangular)")
            st.caption("Triangular reflects asymmetric overrun risk.")
            cap_min = st.number_input("Capex min (€)", value=float(get_param("capex")["min"]))
            cap_mode = st.number_input("Capex mode (€)", value=float(get_param("capex")["mode"]))
            cap_max = st.number_input("Capex max (€)", value=float(get_param("capex")["max"]))
            
            st.subheader("IPP uplift per pax (Triangular)")
            st.caption("Asymmetric upside from commercial initiatives.")
            ipp_min = st.number_input("IPP min (€)", value=float(get_param("ipp")["min"]))
            ipp_mode = st.number_input("IPP mode (€)", value=float(get_param("ipp")["mode"]))
            ipp_max = st.number_input("IPP max (€)", value=float(get_param("ipp")["max"]))
        with c2:
            st.subheader("Passenger growth (Truncated Normal)")
            g_mean = st.number_input("Growth mean", value=float(get_param("growth")["mean"]), step=0.001, format="%.3f")
            g_sd = st.number_input("Growth stdev", value=float(get_param("growth")["sd"]), step=0.001, format="%.3f")
            
            st.subheader("Opex per pax (Truncated Normal)")
            o_mean = st.number_input("Opex mean (€)", value=float(get_param("opex")["mean"]))
            o_sd = st.number_input("Opex stdev (€)", value=float(get_param("opex")["sd"]))
        with c3:
            st.subheader("Business & Shocks")
            opening = st.slider("Opening passengers (mppa)", 0.0, 100.0, get_param("opening_mppa"), 0.5)
            base_non_ipp = st.number_input("Base non-IPP per pax (€)", value=float(get_param("base_non_ipp")))
            tax_rate = st.number_input("Tax rate", min_value=0.0, max_value=1.0, value=float(get_param("tax_rate")), step=0.01)
            deval_p = st.number_input("Devaluation probability", min_value=0.0, max_value=1.0, value=float(get_param("deval_p")), step=0.001)
            deval_mag = st.number_input("Devaluation magnitude", min_value=0.0, max_value=1.0, value=float(get_param("deval_mag")), step=0.01)

        c4, c5, c6, c7 = st.columns(4)
        with c4:
            run_clicked = st.button("Run Simulation", type="primary")
            # Debug info
            st.caption(f"Button state: {st.session_state.get('run_now', 'Not set')}")
        with c5:
            if st.button("Reset to Defaults"):
                st.rerun()
        with c6:
            if st.button("Save Scenario"):
                fname = SCENARIOS_DIR / f"scenario_{int(time.time())}.json"
                payload = {
                    "capex": {"min": cap_min, "mode": cap_mode, "max": cap_max},
                    "growth": {"mean": g_mean, "sd": g_sd},
                    "ipp": {"min": ipp_min, "mode": ipp_mode, "max": ipp_max},
                    "opex": {"mean": o_mean, "sd": o_sd},
                    "opening_mppa": opening,
                    "base_non_ipp": base_non_ipp,
                    "tax_rate": tax_rate,
                    "deval_p": deval_p,
                    "deval_mag": deval_mag,
                    "hurdle": hurdle,
                    "discount": discount,
                    "horizon": horizon,
                    "runs": runs,
                    "seed": seed,
                    "method": method,
                }
                fname.write_text(json.dumps(payload, indent=2))
                st.success(f"Saved {fname}")
        with c7:
            uploaded = st.file_uploader("Load Scenario", type=["json"])
            if uploaded is not None:
                loaded = json.loads(uploaded.read().decode("utf-8"))
                st.session_state["scenario"] = loaded
                st.rerun()

        # Manual simulation trigger
        if st.button("Force Run Simulation", key="force_run"):
            st.session_state["run_now"] = True
            st.rerun()

        scenario = st.session_state.get("scenario")
        if scenario:
            cap_min = scenario["capex"]["min"]; cap_mode = scenario["capex"]["mode"]; cap_max = scenario["capex"]["max"]
            g_mean = scenario["growth"]["mean"]; g_sd = scenario["growth"]["sd"]
            ipp_min = scenario["ipp"]["min"]; ipp_mode = scenario["ipp"]["mode"]; ipp_max = scenario["ipp"]["max"]
            o_mean = scenario["opex"]["mean"]; o_sd = scenario["opex"]["sd"]
            opening = scenario["opening_mppa"]; base_non_ipp = scenario["base_non_ipp"]; tax_rate = scenario["tax_rate"]
            deval_p = scenario["deval_p"]; deval_mag = scenario["deval_mag"]
            st.info("Scenario loaded. Adjust values if needed, then Run Simulation.")
            runs = scenario.get("runs", runs); horizon = scenario.get("horizon", horizon)
            seed = scenario.get("seed", seed); method = scenario.get("method", method)

        params = {
            "capex": {"min": cap_min, "mode": cap_mode, "max": cap_max},
            "growth": {"mean": g_mean, "sd": g_sd},
            "ipp": {"min": ipp_min, "mode": ipp_mode, "max": ipp_max},
            "opex": {"mean": o_mean, "sd": o_sd},
            "opening_mppa": opening,
            "base_non_ipp": base_non_ipp,
            "tax_rate": tax_rate,
            "deval_p": deval_p,
            "deval_mag": deval_mag,
            "hurdle": hurdle,
            "discount": discount,
            "horizon": int(horizon),
            "runs": int(runs),
            "seed": int(seed),
            "method": method,
        }
        st.session_state["params"] = params
        if run_clicked:
            st.session_state["run_now"] = True
            st.rerun()

    data = None
    st.write(f"Debug: run_now = {st.session_state.get('run_now', 'Not set')}")
    if st.session_state.get("run_now", False):
        with st.spinner("Running simulation..."):
            started = time.time()
            data = simulate(st.session_state["params"])  # type: ignore[arg-type]
            st.session_state["runtime_s"] = time.time() - started
            st.session_state["excluded_runs"] = int(np.isnan(data["irr"]).sum())
        st.session_state["run_now"] = False
        st.success("Simulation completed!")
    else:
        st.info("Click 'Run Simulation' to start the Monte Carlo analysis.")

    # Results
    with tabs[1]:
        if data is None:
            st.info("Run the simulation to view results.")
        else:
            irr_vals = data["irr"] ; npv_vals = data["npv"]
            p10, p50, p90 = percentiles(irr_vals)
            npv_p10, npv_p50, npv_p90 = percentiles(npv_vals)

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("P10 IRR", f"{p10:.2%}")
                # ---- SAFE METRICS BLOCK ----
                irr_vals = np.asarray(irr_vals if 'irr_vals' in locals() else [])

                if irr_vals.size == 0 or np.all(np.isnan(irr_vals)):
                    st.metric("Mean IRR", "—")
                else:
                    mean_irr = float(np.nanmean(irr_vals))
                    st.metric("Mean IRR", f"{mean_irr:.2%}")
                # ---- END SAFE METRICS BLOCK ----
            with c2:
                st.metric("P50 IRR", f"{p50:.2%}")
                st.metric("Prob(IRR < 0%)", f"{np.mean(irr_vals < 0):.1%}")
            with c3:
                st.metric("P90 IRR", f"{p90:.2%}")
                # ---- SAFE METRICS BLOCK ----
                hurdle = float(get_param("hurdle", 0.12))
                prob_below = float(np.mean(irr_vals < hurdle)) if np.isfinite(hurdle) else np.nan
                st.metric("Prob(IRR < hurdle)", "—" if not np.isfinite(prob_below) else f"{prob_below:.1%}")
                # ---- END SAFE METRICS BLOCK ----
            with c4:
                st.metric("P50 NPV", f"{npv_p50:,.0f}")
                st.metric("Mean NPV", f"{np.nanmean(npv_vals):,.0f}")

            fig1 = fig_irr_hist_kde(irr_vals, p10, p50, p90, get_param("hurdle", 0.12))
            fig2 = fig_irr_cdf(irr_vals)
            fig3 = fig_npv_hist(npv_vals)
            st.plotly_chart(fig1, use_container_width=True)
            st.plotly_chart(fig2, use_container_width=True)
            st.plotly_chart(fig3, use_container_width=True)

            # Download CSV
            n_runs, horizon = data["growth"].shape
            df = pd.DataFrame({
                "irr": irr_vals,
                "npv": npv_vals,
                "capex": data["capex"],
                "ipp": data["ipp"],
                "mean_growth": data["growth"].mean(axis=1),
                "mean_opex": data["opex_pp"].mean(axis=1),
                "deval_freq": data["deval"].mean(axis=1),
            })
            for t in range(horizon):
                df[f"growth_y{t+1}"] = data["growth"][:, t]
            st.download_button("Download CSV (runs)", df.to_csv(index=False).encode("utf-8"), file_name="simulation_runs.csv", mime="text/csv")

    # Sensitivity & Stress
    with tabs[2]:
        if data is None:
            st.info("Run the simulation to view sensitivity.")
        else:
            irr_vals = data["irr"]
            valid = np.isfinite(irr_vals)
            pairs = []
            def rho(x: np.ndarray) -> float:
                xs = x[valid]
                if xs.ndim == 2:
                    xs = xs.mean(axis=1)
                r, _ = spearmanr(xs, irr_vals[valid])
                return float(r) if np.isfinite(r) else 0.0
            pairs.append(("Capex", rho(data["capex"])))
            pairs.append(("IPP uplift per pax", rho(data["ipp"])))
            pairs.append(("Passenger growth (avg)", rho(data["growth"])))
            pairs.append(("Opex per pax (avg)", rho(data["opex_pp"])))
            pairs.append(("Devaluation frequency", rho(data["deval"].mean(axis=1))))
            pairs.sort(key=lambda kv: abs(kv[1]), reverse=True)
            names = [n for n, _ in pairs][::-1]
            vals = [v for _, v in pairs][::-1]
            fig = go.Figure(go.Bar(x=vals, y=names, orientation="h"))
            fig.update_layout(title="IRR Sensitivity (Spearman rank)")
            st.plotly_chart(fig, use_container_width=True)

    # Methods & Audit
    with tabs[3]:
        st.markdown("- Triangular: Capex, IPP uplift (asymmetric risk).\n- Truncated normal: growth, opex (clipped at 0).\n- Black swan: annual devaluation haircut 0.5% × −15% by default.")
        # On first render started_at is set in ensure_session_defaults()
        runtime_seconds = time.time() - st.session_state["started_at"]
        st.metric("Runtime (s)", f"{runtime_seconds:.2f}")
        if "runtime_s" in st.session_state:
            st.write(f"Seed: {get_param('seed', 42)}; Runtime: {st.session_state['runtime_s']:.2f}s; Excluded IRR runs: {st.session_state.get('excluded_runs', 0)}")
        if st.button("Download methods report") and data is not None:
            irr_vals = data["irr"]; npv_vals = data["npv"]
            p10, p50, p90 = percentiles(irr_vals)
            n10, n50, n90 = percentiles(npv_vals)
            report = [
                "# REPORT — Airport Monte Carlo Simulation",
                "## Settings",
                json.dumps(st.session_state["params"], indent=2),
                "## KPIs",
                f"- IRR: P10 {p10:.2%}, P50 {p50:.2%}, P90 {p90:.2%}, mean {np.nanmean(irr_vals):.2%}",
                f"- NPV: P10 {n10:,.0f}, P50 {n50:,.0f}, P90 {n90:,.0f}, mean {np.nanmean(npv_vals):,.0f}",
                f"- Excluded IRR runs: {int(np.isnan(irr_vals).sum())}",
            ]
            st.download_button("Save REPORT.md", "\n".join(report).encode("utf-8"), file_name="REPORT.md", mime="text/markdown")


if __name__ == "__main__":
    main()