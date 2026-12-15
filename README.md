# Bet Bundesliga 🇩🇪

Statistical predictions and betting analysis for the Bundesliga (Germany's *1. Bundesliga*).

Part of the **Betting Oracle** suite — built with the same architecture as the other league predictors.

The repo ships two faces:

1. **Static React site** (`web/`) — the production site, deployed to Cloudflare Pages. Fully static: a nightly GitHub Action freezes predictions and page payloads into `web/public/data`; no backend, no Streamlit at request time.
2. **Streamlit app** (`predictions.py` + `pages/`) — the original interactive app, kept for development and ad-hoc analysis.

---

## Quick Start (Streamlit app)

```bash
git clone https://github.com/gmalbert/bundesliga.git
cd bundesliga
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt

# Configure API keys
copy .env.example .env         # Windows
# cp .env.example .env         # macOS / Linux
# Edit .env and add your keys

# Fetch data
python fetch_historical_csvs.py    # 11 seasons of Bundesliga results
python fetch_upcoming_fixtures.py  # upcoming fixtures

# Run the app (model trains automatically on first load)
streamlit run predictions.py
```

## Static site pipeline

```bash
python scripts/precompute_predictions.py   # freeze upcoming_predictions.csv (offline)
python scripts/export_static_site.py       # semantic JSON per page -> web/public/data
python scripts/verify_static_site.py       # contract gate — must pass before deploy

cd web
npm ci && npm run build                    # local production build (dist/)
npm run preview                            # serve the built site on :4181
```

All three steps run nightly in `.github/workflows/nightly.yml` (Python 3.12), which also
refreshes data, retrains models, and commits the updated bundles. The `pitch-oracle-core`
pin in `requirements.txt` provides the shared risk / goal-market / bet-value contracts.

---

## Environment Variables

Create a `.env` file in the project root (never commit this):

```
FOOTBALL_DATA_KEY=your_football_data_org_key
ODDS_API_KEY=your_the_odds_api_key
```

Get your keys:
- [football-data.org](https://www.football-data.org/) — fixtures and results
- [The Odds API](https://the-odds-api.com/) — free tier, sport key: `soccer_germany_bundesliga`

---

## Project Structure

```
bundesliga/
├── predictions.py              # Streamlit app entry point
├── utils.py                    # Shared helpers: data, features, model, display
├── config.py                   # Static-site manifest (league identity + theme)
├── footer.py                   # Betting Oracle footer
├── themes.py                   # CSS theme (Bundesliga red)
├── team_name_mapping.py        # Normalize team names across data sources
│
├── pages/                      # Streamlit app pages
│   ├── predictions_tab.py      # 🎯 Upcoming match predictions
│   ├── fixtures.py             # 🗓️ Fixtures, standings
│   ├── statistics.py           # 📊 xG rankings, form, H2H
│   ├── team_deep_dive.py       # 🔬 Per-team deep dive
│   ├── markets.py              # 📈 Bookmaker odds and implied probs
│   ├── best_bets.py            # 💰 Model-vs-market value plays
│   ├── performance.py          # 📈 Backtest / model performance
│   └── raw_data.py             # 📁 Historical data browser
│
├── scripts/
│   ├── precompute_predictions.py  # Freeze predictions for the static site
│   ├── export_static_site.py      # Build web/public/data JSON payloads
│   ├── verify_static_site.py      # Bundle contract gate
│   └── export_best_bets.py        # Sports Picks Grid artifact
│
├── web/                        # Static React site (Cloudflare Pages, root dir)
│   ├── src/                    # Pages: Overview, Predictions, Standings,
│   │                           #   Team Deep Dive, Statistics, Model Lab, Raw Data
│   └── public/data/            # Committed nightly bundle (never hand-edited)
│
├── models/                     # Trained artifacts (regenerated nightly)
├── data_files/                 # CSVs + raw/ source artifacts
├── automation/                 # Prediction logging + nightly helpers
├── .github/workflows/
│   ├── nightly.yml             # Data → train → precompute → export → verify → commit
│   └── keep-alive.yml
├── wrangler.toml               # Cloudflare Pages project config
└── requirements.txt
```

---

## How the Model Works

1. **Data** — 11 seasons of Bundesliga results from [football-data.co.uk](https://www.football-data.co.uk/) (`D1.csv` files, seasons `1516` → current)
2. **Features** — Rolling averages computed per team (shifted to prevent leakage): goals, win rates, momentum, rest days, bookmaker implied probabilities
3. **Model** — Soft-voting ensemble: XGBoost (weight 2) + Random Forest (1.5) + Gradient Boosting (1) + Logistic Regression (0.5)
4. **Expected goals** — Poisson team strengths over the combined history drive `ExpectedHomeGoals` / `ExpectedAwayGoals`, which feed the goal markets (Over/Under 2.5, BTTS, most likely score)
5. **Risk** — Shannon entropy of the probability distribution, banded by the shared `pitch-oracle-core` risk contract; high entropy = high risk
6. **Bets** — Only outcomes clearing the core value thresholds (edge ≥ 3%, EV ≥ 3% vs no-vig market) earn a `Bet` recommendation

The model trains automatically on first load. Delete `models/ensemble_model.pkl` to retrain.

---

## Static Site Routes

| Route | Description |
|---|---|
| `/` | Overview — upcoming fixtures, dataset coverage, refresh status |
| `/predictions` | Upcoming matches with probabilities, risk, weather, goal markets, bet guidance |
| `/standings` | Current league table (newest season) |
| `/team-deep-dive` | Per-team form, scoring, and historical performance |
| `/statistics` | League summary and most productive teams |
| `/model-lab` | Model evaluation history (graceful placeholder when unavailable) |
| `/raw-data` | Source file and cache inspection |

---

## Bundesliga Notes

- Competition code: `D1` · Season: August–May, with a winter break
- Promoted clubs are added to `team_name_mapping.py` and the stadium-coordinate map as they arrive
- Weather: Open-Meteo forecasts for home stadiums within a ~15-day horizon; later fixtures show "Available closer to kickoff"
- Odds: The Odds API 1X2 prices, averaged across bookmakers per fixture

See [`docs/`](docs/) for roadmap and audit documents.