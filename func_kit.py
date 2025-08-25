import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import calc_kit as erk
from scipy.optimize import minimize
import streamlit as st
import seaborn as sns


def _as_returns_df(sim_output, n_scenarios: int) -> pd.DataFrame:
    if isinstance(sim_output, pd.DataFrame):
        df = sim_output.copy()
    else:
        df = pd.DataFrame(sim_output, columns=[f"path_{i+1}" for i in range(n_scenarios)])


    if (df.iloc[0].abs() < 1e-14).all():
        df = df.iloc[1:].reset_index(drop=True)

    return df


def _terminal_wealth(returns_df: pd.DataFrame) -> pd.Series:
    return (1.0 + returns_df).prod(axis=0)


def _stats_table(strategies: dict[str, pd.DataFrame], floor_eval: float = 1.0) -> pd.DataFrame:
    rows = {"mean": {}, "std": {}, "p_breach": {}, "e_short": {}}
    for name, r in strategies.items():
        tw = _terminal_wealth(r)
        m = float(tw.mean())
        s = float(tw.std(ddof=0))
        rows["mean"][name] = m
        rows["std"][name] = s
        if s < 1e-12: 
            rows["p_breach"][name] = np.nan
            rows["e_short"][name] = np.nan
        else:
            breach = tw < floor_eval
            rows["p_breach"][name] = float(breach.mean())
            rows["e_short"][name] = (
                float(((floor_eval - tw[breach]) / floor_eval).mean()) if breach.any() else 0.0
            )
    return pd.DataFrame(rows).T


def display_gbm():
    st.title("GBM Monte Carlo Simulator")
    st.markdown(
        """
        This tool simulates stock price paths using the **Geometric Brownian Motion (GBM)** model.  
        
        GBM is defined by the stochastic differential equation:

        $$
        dS_t = \mu S_t dt + \sigma S_t dW_t
        $$

        - $S_t$ = stock price at time *t*  
        - $\mu$ = expected return (drift)  
        - $\sigma$ = volatility (standard deviation of returns)  
        - $dW_t$ = Wiener process (random shock)  

        The model assumes that log-returns are normally distributed and that prices follow a **random walk with drift**.
        """
    )
    
    n_scenarios = st.sidebar.slider("Number of Scenarios", 1, 200, 20, 1, key="gbm_n_scenarios")
    mu = st.sidebar.slider("Drift", -0.20, 0.30, 0.08, 0.01, key="gbm_mu")
    sigma = st.sidebar.slider("Volatility", 0.05, 1.0, 0.20, 0.01, key="gbm_sigma")
    S0 = st.sidebar.number_input("Initial Price (S0)", 1, 1000, 100, key="gbm_S0")
    steps = st.sidebar.slider("Steps", 10, 1000, 252, 10, key="gbm_steps")
    T = st.sidebar.slider("Years", 0.1, 10.0, 1.0, 0.1, key="gbm_T")

    
    prices = erk.gbm(n_scenarios=n_scenarios, mu=mu, sigma=sigma, steps_per_year=steps, s_0=S0, prices=True)

    
    fig, ax = plt.subplots(figsize=(12, 5))
    prices.plot(ax=ax, legend=False, alpha=0.6, linewidth=1)
    ax.axhline(S0, ls="--", color="black")
    ax.set_title(f"GBM - μ={mu:.2%}, σ={sigma:.2%}, {n_scenarios} paths, T={T}y")
    ax.set_xlabel("Steps")
    ax.set_ylabel("Price")

    st.pyplot(fig)

def display_cir():
    st.title("CIR Interest Rate & ZC Bond Simulator")

    n_scenarios = st.sidebar.slider("Number of Scenarios", 1, 200, 20, key="cir_scenarios")
    n_years = st.sidebar.slider("Years", 1, 50, 10, key="cir_years")
    a = st.sidebar.slider("Mean Reversion Speed (a)", 0.0, 0.5, 0.05, 0.01, key="cir_a")
    b = st.sidebar.slider("Long-term Mean Rate (b)", 0.0, 0.2, 0.03, 0.01, key="cir_b")
    sigma = st.sidebar.slider("Volatility", 0.0, 0.2, 0.05, 0.01, key="cir_sigma")

    rates, bond_prices = erk.cir(n_years=n_years, n_scenarios=n_scenarios,
                             a=a, b=b, sigma=sigma)

    st.subheader("Simulated Short Rates")
    fig, ax = plt.subplots(figsize=(10,5))
    rates.plot(ax=ax, legend=False, alpha=0.7)
    ax.set_ylabel("Rate")
    st.pyplot(fig)

    st.subheader("Zero-Coupon Bond Prices")
    fig, ax = plt.subplots(figsize=(10,5))
    bond_prices.plot(ax=ax, legend=False, alpha=0.7)
    ax.set_ylabel("Price")
    st.pyplot(fig)

    st.markdown("""
    ### Explanation  
    The **Cox-Ingersoll-Ross (CIR) model** is a mean-reverting short rate model:  

    - `a` = speed of mean reversion (higher → faster pull to long-term mean)  
    - `b` = long-term average interest rate  
    - volatility of interest rate changes  
    - Includes a root r term to prevent negative rates.  

    Using the CIR formula, we can also compute **zero-coupon bond prices**:  
    - As interest rates ris bond prices fall.  
    - As interest rates fall bond prices rise.  
    - At maturity bond prices converge to 1.  
    """)

def display_duration_matching():
    st.title("Bond Duration & Liability Hedging Demo")

    ytm = st.sidebar.slider("Yield to Maturity (annual)", 0.00, 0.15, 0.05, 0.005, key="dur_ytm")
    coupons_per_year = st.sidebar.select_slider("Coupons per year", options=[1, 2, 4, 12], value=1, key="dur_cpy")
    coupon_short = st.sidebar.slider("Short-bond coupon (annual %)", 0.00, 0.10, 0.05, 0.005, key="dur_cpn_s")
    coupon_long  = st.sidebar.slider("Long-bond coupon (annual %)",  0.00, 0.10, 0.05, 0.005, key="dur_cpn_l")
    short_mty = st.sidebar.slider("Short bond maturity (years)", 2, 10, 5, 1, key="dur_mty_s")
    long_mty  = st.sidebar.slider("Long bond maturity (years)", 12, 40, 20, 1, key="dur_mty_l")
    liab_mty  = st.sidebar.slider("Liability maturity (years)", 1, 40, 10, 1, key="dur_mty_t")

   
    short_bond_cf = erk.bond_cash_flows(maturity=short_mty, principal=100,
                                        coupon_rate=coupon_short, coupons_per_year=coupons_per_year)
    long_bond_cf  = erk.bond_cash_flows(maturity=long_mty,  principal=100,
                                        coupon_rate=coupon_long,  coupons_per_year=coupons_per_year)
    
    liab_cf       = erk.bond_cash_flows(maturity=liab_mty,   principal=100,
                                        coupon_rate=0.0,     coupons_per_year=coupons_per_year)

    
    per_period = ytm / coupons_per_year
    d_short = erk.macaulay_duration(short_bond_cf, per_period)
    d_long  = erk.macaulay_duration(long_bond_cf,  per_period)
    d_liab  = erk.macaulay_duration(liab_cf,       per_period)

    
    w_short = float(erk.match_durations(liab_cf, short_bond_cf, long_bond_cf, per_period))
    w_long  = 1.0 - w_short
    
    w_short_clip = float(np.clip(w_short, 0.0, 1.0))
    w_long_clip  = 1.0 - w_short_clip

    st.markdown(
        f"""
        **Macaulay Duration (yrs)**  
        • Short bond: `{d_short:.2f}' Long bond: `{d_long:.2f}` Liability: `{d_liab:.2f}`  
        **Duration-matching weights (short/long):** `{w_short:.2%}` / `{w_long:.2%}`
        {"*(Clipped to)*  " + f"`{w_short_clip:.2%}` , `{w_long_clip:.2%}`" if (w_short!=w_short_clip) else ""}
        """
    )

   
    y_grid = np.linspace(max(0.0001, ytm-0.05), ytm+0.05, 60)

    def px_liab(y):
        return erk.bond_price(maturity=liab_mty, principal=100, coupon_rate=0.0,
                              coupons_per_year=coupons_per_year, discount_rate=y)

    def px_short(y):
        return erk.bond_price(maturity=short_mty, principal=100, coupon_rate=coupon_short,
                              coupons_per_year=coupons_per_year, discount_rate=y)

    def px_long(y):
        return erk.bond_price(maturity=long_mty, principal=100, coupon_rate=coupon_long,
                              coupons_per_year=coupons_per_year, discount_rate=y)

    liab_prices  = np.array([px_liab(y)  for y in y_grid])
    short_prices = np.array([px_short(y) for y in y_grid])
    long_prices  = np.array([px_long(y)  for y in y_grid])

    port_prices  = w_short_clip*short_prices + w_long_clip*long_prices
    funding_ratio = port_prices / liab_prices

   
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(y_grid, short_prices/liab_prices, label="All short bond", alpha=0.8)
    ax.plot(y_grid, long_prices/liab_prices,  label="All long bond",  alpha=0.8)
    ax.plot(y_grid, funding_ratio,            label="Duration-matched mix", lw=2.5)
    ax.axhline(1.0, color="black", ls="--", lw=1)
    ax.set_xlabel("Yield to Maturity (annual)")
    ax.set_ylabel("Funding Ratio (Assets / Liability)")
    ax.set_title("Duration Matching vs Interest-Rate Risk")
    ax.legend(frameon=False)
    st.pyplot(fig)

    st.caption(
        "Duration is the cash-flow-weighted average time to payment. "
        "Matching the liabilitys duration makes the asset value move with the liability when yields shift, "
        "stabilising the funding ratio. Weights are clipped to [0,1] only for illustrative plotting."
    )



def _to_df(ret_array, n_scenarios):
    df = pd.DataFrame(ret_array, columns=[f"path_{i+1}" for i in range(n_scenarios)])
    return df.iloc[1:].reset_index(drop=True)

def _terminal_wealth(r_df: pd.DataFrame) -> pd.Series:
    return (1 + r_df).prod(axis=0)

def _stats_table(returns_dict: dict[str, pd.DataFrame], floor_eval: float = 1.0) -> pd.DataFrame:
    rows = {"mean": {}, "std": {}, "p_breach": {}, "e_short": {}}
    for name, r in returns_dict.items():
        tw = _terminal_wealth(r)
        rows["mean"][name] = float(tw.mean())
        rows["std"][name]  = float(tw.std(ddof=0))
        if rows["std"][name] < 1e-12:   
            rows["p_breach"][name] = np.nan
            rows["e_short"][name]  = np.nan
        else:
            breach = tw < floor_eval
            rows["p_breach"][name] = float(breach.mean())
            rows["e_short"][name]  = float(((floor_eval - tw[breach]) / floor_eval).mean()) if breach.any() else 0.0
    return pd.DataFrame(rows).T


def display_portfolio_comparison():
    st.title("Portfolio Comparison - PSP / LHP / CPPI")

    with st.sidebar:
        st.subheader("Simulation parameters")
        years = st.slider("Years", 1, 50, 10, step=1, key="cmp_years")
        steps_per_year = st.slider("Steps per year", 1, 252, 12, step=1, key="cmp_steps")
        n_scenarios = st.slider("Number of scenarios", 50, 5000, 1000, step=50, key="cmp_scen")
        seed = st.number_input("Seed (optional; -1 = random)", -1, 10_000, -1, key="cmp_seed")

        st.subheader("Asset model")
        mu_eq  = st.slider("Equity drift", -0.10, 0.20, 0.07, 0.005, key="cmp_mu_eq")
        sig_eq = st.slider("Equity vol", 0.05, 0.60, 0.18, 0.01, key="cmp_sig_eq")
        rf_ann = st.slider("ZC/Cash annual rate", 0.00, 0.10, 0.03, 0.005, key="cmp_rf")

        st.subheader("Blend & CPPI")
        w_eq = st.slider("70/30 mix - equity weight", 0.0, 1.0, 0.70, 0.05, key="cmp_w_eq")
        floor_frac = st.slider("CPPI floor (fraction of start)", 0.50, 1.00, 0.75, 0.05, key="cmp_floor")
        m_base = st.slider("CPPI multiplier (base)", 0.5, 10.0, 3.0, 0.5, key="cmp_m_base")
        m_low  = st.slider("CPPI multiplier (low)", 0.5, 10.0, 1.0, 0.5, key="cmp_m_low")
        m_high = st.slider("CPPI multiplier (high)", 0.5, 10.0, 5.0, 0.5, key="cmp_m_high")


    if seed >= 0:
        np.random.seed(seed)

    eq_out = erk.gbm(n_years=years, n_scenarios=n_scenarios, mu=mu_eq,
                     sigma=sig_eq, steps_per_year=steps_per_year, s_0=100.0, prices=False)
    r_eq = _as_returns_df(eq_out, n_scenarios)

    zc_out = erk.gbm(n_years=years, n_scenarios=n_scenarios, mu=rf_ann,
                     sigma=0.0, steps_per_year=steps_per_year, s_0=1.0, prices=False)
    r_zc = _as_returns_df(zc_out, n_scenarios)

    r_7030 = w_eq * r_eq + (1.0 - w_eq) * r_zc

    def _cppi_returns(m_val: float) -> pd.DataFrame:
        res = erk.run_cppi(risky_r=r_eq, safe_r=r_zc, m=m_val,
                           start=1.0, floor=floor_frac, riskfree_rate=rf_ann, drawdown=None)
        wealth = res["Wealth"]
        ret = wealth.pct_change().iloc[1:] 
        ret.index = r_eq.index[:len(ret)]
        return ret

    r_floor_base = _cppi_returns(m_base)
    r_floor_low  = _cppi_returns(m_low)
    r_floor_high = _cppi_returns(m_high)

    strategies = {
        "ZC": r_zc,
        "Eq": r_eq,
        "70/30": r_7030,
        f"Floor{int(floor_frac*100)}": r_floor_base,
        f"Floor{int(floor_frac*100)}m{int(m_low)}": r_floor_low,
        f"Floor{int(floor_frac*100)}m{int(m_high)}": r_floor_high,
    }

    st.subheader("Summary statistics (terminal wealth)")
    stats = _stats_table(strategies, floor_eval=1.0).round(4)
    st.dataframe(stats, use_container_width=True)

    with st.expander("Plot options", expanded=False):
        style = st.selectbox("Style", ["KDE", "ECDF", "Histogram"], index=0, key="cmp_plot_style")
        logx = st.checkbox("Log x-axis", value=False, key="cmp_plot_logx")
        show_meds = st.checkbox("Show median lines", value=True, key="cmp_plot_med")

    st.subheader("Terminal wealth distributions")
    fig = fig_terminal_distributions(
        strategies,
        style=style.lower(),
        log_x=logx,
        show_medians=show_meds,
    )
    st.pyplot(fig, use_container_width=True)

    st.markdown(
        """
- **ZC**: deterministic “cash-like” return at the selected annual rate.  
- **Eq**: equity returns from your `gbm` simulator.  
- **70/30**: period-by-period blend of Eq and ZC at the chosen weight.  
- **Floor (CPPI)**: your `run_cppi` dynamic allocator that seeks to keep wealth above a floor.

**Table**
- `mean`, `std` computed across scenarios of **terminal wealth**.  
- `p_breach`: probability terminal wealth < 1.0 (capital shortfall).  
- `e_short`: average fractional shortfall, conditional on a breach.
        """
    )


def fig_terminal_distributions(strategies: dict[str, pd.DataFrame],
                               zc_name: str = "ZC",
                               style: str = "kde",          # "kde" | "ecdf" | "hist"
                               log_x: bool = False,
                               show_medians: bool = True) -> plt.Figure:
    parts = []
    for name, r in strategies.items():
        tw = (1 + r).prod(axis=0)
        parts.append(pd.DataFrame({"Terminal Wealth": tw.values, "Strategy": name}))
    df = pd.concat(parts, ignore_index=True)

    sns.set_theme(style="whitegrid")
    order = list(strategies.keys())
    palette = sns.color_palette("Set2", n_colors=len(order))
    cmap = dict(zip(order, palette))

    fig, ax = plt.subplots(figsize=(12, 6))

    for name in order:
        sub = df[df["Strategy"] == name]["Terminal Wealth"]
        color = cmap[name]

        if sub.std(ddof=0) < 1e-12:
            ax.axvline(float(sub.iloc[0]), color=color, lw=2.5, label=name)
            continue

        if style == "ecdf":
            sns.ecdfplot(sub, ax=ax, label=name, color=color, lw=2)
        elif style == "hist":
            sns.histplot(sub, ax=ax, stat="density", bins=40,
                         element="step", fill=False, color=color, label=name)
        else: 
            sns.kdeplot(sub, ax=ax, label=name, color=color, lw=2,
                        fill=True, alpha=0.25, bw_adjust=0.8, clip=(0, None))

        if show_medians:
            ax.axvline(sub.median(), color=color, ls="--", lw=1)

    ax.set_xlabel("Terminal Wealth")
    ax.set_ylabel("Density" if style != "ecdf" else "Cumulative probability")
    ax.set_title("Distribution of Terminal Wealth Across Strategies")
    if log_x:
        ax.set_xscale("log")
    ax.legend(frameon=False, ncol=3, bbox_to_anchor=(1.02, 1.02), loc="upper left")
    fig.tight_layout()
    return fig