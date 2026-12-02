# Fuel Inventory Dashboard

**Analysis of Fuel Inventory Patterns and Stock Levels in Gasoline Stations Using Data Mining**

An interactive Streamlit dashboard that uses classification (Random Forest) and clustering (K-Means) to study fuel stock levels and help station managers decide when and how much to order.

## Files

| File | What it does |
| --- | --- |
| `app.py` | The Streamlit dashboard (this is the main file) |
| `rules.py` | Business rules: stock status (Low / Normal / Overstock), data cleaning, recommendations |
| `generate_data.py` | Makes fake sample data (the app also does this by itself) |
| `requirements.txt` | List of Python packages to install |
| `run_app.bat` | Windows one-click start (installs packages and runs the app) |
| `data/fuel_inventory.csv` | Sample (fake) data |
| `README.md` | This guide |

Keep `app.py`, `rules.py`, `generate_data.py`, and `requirements.txt` in the **same folder**. Name the main file exactly `app.py` (not `app (2).py`).

## What the dashboard does

- **Overview:** stock status pie chart, Sales vs. Ending Stock, cluster profiles, and ending stock over time.
- **Data Mining Results:** Random Forest (Accuracy, Precision, Recall, F1-Score, Confusion Matrix, important factors) and K-Means (cluster table, Silhouette Score, Elbow Method).
- **Recommendations:** advice for ordering and restocking, predicted stock status for the next day, and a CSV download.
- **Filters (left panel):** Station, Fuel Type, Date Range, and number of clusters.

The Random Forest uses today's record to predict the stock status of the **next** record (Low, Normal, or Overstock).

## Quick start (Windows)

Double-click `run_app.bat`. The first time needs internet to install the packages.

## How to run (step by step)

1. Install Python 3.9 or newer.
2. Open Command Prompt in the project folder.
3. Install the packages:

   ```
   python -m pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```
   python -m streamlit run app.py
   ```

## Put it online (GitHub to Streamlit Community Cloud)

1. Create a GitHub repository.
2. Upload ALL files to the **main folder** of the repository (including the `data` folder). `requirements.txt` must be there.
3. Go to https://share.streamlit.io and sign in with GitHub.
4. Click **Create app**, choose your repository and branch, set the main file path to `app.py`, and click **Deploy**.
5. If you change a file later, upload it to GitHub again. Then click Manage app > Reboot app.

## Use your own data

Upload a CSV file in the left panel. It must have these columns:

`Date, Station, FuelType, BeginningStock, Deliveries, Sales, EndingStock, ReorderLevel`

- Dates should look like `2026-01-31`.
- Stock and sales are in liters.
- Each Station and FuelType should have one row per day, so the next-day prediction works well.
- Hide or code real station names if the owners ask you to.

To use your data all the time, replace `data/fuel_inventory.csv` with your file (same name and columns).

## Change the stock rules

Open `rules.py`:

- **Low:** ending stock is below the reorder level.
- **Overstock:** ending stock is more than 3 times the reorder level (change `OVERSTOCK_MULTIPLIER`).
- **Normal:** everything else.

## Common problems

| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError: plotly` (or another package) | Run `python -m pip install -r requirements.txt`. On Streamlit Cloud, check that `requirements.txt` is in the main folder of the repository, then Manage app > Reboot app. |
| `The file 'rules.py' was not found` | Put `rules.py` in the same folder as `app.py`. |
| `Your file is missing these columns` | Rename your CSV columns to match the list in "Use your own data". |
| `streamlit` is not recognized | Use `python -m streamlit run app.py` instead. |
| Streamlit Cloud still uses an old `app (2).py` | Delete the old file on GitHub, then set the main file path to `app.py` in the app settings. |

## Note

The sample data is fake. Replace it with real, approved station records before your defense.
