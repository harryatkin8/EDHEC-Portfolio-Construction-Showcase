# Portfolio Lab (Python + Streamlit)

An interactive finance toolkit app built with **Python** and **Streamlit**.  
This quick project was created to **showcase few of the many models and techniques I learned in EDHEC’s *Introduction to Portfolio Construction and Analysis with Python* course on Coursera**.  

The app isn’t meant to be a production tool — it’s a compact demonstration of concepts like stochastic simulations, bond pricing, duration matching, and portfolio risk management — all tied together in a clean, interactive GUI.

---

## Features
- **GBM Monte Carlo**: simulate risky asset paths with adjustable drift/volatility.
- **CIR Model & ZC Bonds**: short-rate dynamics and zero-coupon bond pricing.
- **Bond Duration & Liability Hedging**: duration matching of assets to liabilities.
- **Portfolio Comparison**: compare strategies (PSP/LHP, CPPI, blends) with stats and distributions.

---

## Quick start
```bash
pip install -r requirements.txt
python -m streamlit run app.py
