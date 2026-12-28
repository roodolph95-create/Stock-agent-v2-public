# Stock Agent V2 — iPhone dashboard

A responsive Streamlit web dashboard for the signals-only US stock day-trading scanner.

## Run locally
1. Install Python 3.10 or newer.
2. Open Terminal in this folder.
3. Run `pip install -r requirements.txt`
4. Run `streamlit run app.py`
5. Open the displayed network URL on your iPhone while both devices are on the same Wi-Fi network.

## Host it for access away from home
Deploy this folder to a trusted Streamlit-compatible hosting service. The app is not published or hosted automatically by creating these files. Keep any private credentials out of the source code.

## Important
- Rule-based prototype, not a trained AI prediction model.
- Yahoo Finance data may be delayed or incomplete.
- No brokerage integration and no order execution.
- It does not monitor actual P&L or enforce the daily loss threshold.
- Test with paper trading and validate data and strategy before considering live use.
