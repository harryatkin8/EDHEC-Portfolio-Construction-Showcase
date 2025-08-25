import streamlit as st
from func_kit import display_gbm, display_cir, display_duration_matching, display_portfolio_comparison


st.set_page_config(page_title="Portfolio Lab", layout="wide")

PAGES = {
    "GBM Monte Carlo": display_gbm,
    "CIR & Zero-Coupon Bonds": display_cir,
    "Duration Matching (Bonds vs Liability)": display_duration_matching,
    "Portfolio Comparison (PSP/LHP/CPPI)": display_portfolio_comparison,
}

with st.sidebar:
    st.title("Portfolio Lab")
    choice = st.radio("Choose a module:", list(PAGES.keys()))
    st.divider()
    st.caption("Tip: use the sliders on the left for parameters.")

# render the selected page
PAGES[choice]()