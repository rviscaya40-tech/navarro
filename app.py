import os

import streamlit as st

st.set_page_config(page_title="Fuel Inventory Dashboard", layout="wide")

# ---------- 0. CHECK PACKAGES AND FILES ----------
# Show a clear message (instead of a confusing crash) if something is missing.
try:
    import numpy  # noqa: F401
    import pandas as pd
    import plotly.express as px
    import sklearn  # noqa: F401
    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score, silhouette_score)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    from generate_data import make_sample_data
    from rules import (CLUSTER_FEATURES, MODEL_FEATURES, check_columns,
                       make_recommendations, prepare_data)
except ModuleNotFoundError as e:
    if e.name in ("rules", "generate_data"):
        st.error(
            f"The file '{e.name}.py' was not found.\n\n"
            "Fix: put app.py, rules.py, generate_data.py, and requirements.txt "
            "in the same folder (the main folder of your GitHub repository)."
        )
    else:
        st.error(
            f"The package '{e.name}' is not installed.\n\n"
            "Fix: run  python -m pip install -r requirements.txt\n\n"
            "On Streamlit Cloud: make sure requirements.txt is in your GitHub repository, "
            "then click Manage app > Reboot app."
        )
    st.stop()

st.title("FUEL INVENTORY DASHBOARD")
st.caption("Analysis of Fuel Inventory Patterns and Stock Levels in Gasoline Stations Using Data Mining")

DEFAULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fuel_inventory.csv")


@st.cache_data
def load_sample():
    """Use data/fuel_inventory.csv if it exists. If not, make sample data."""
    if os.path.exists(DEFAULT_FILE):
        try:
            return pd.read_csv(DEFAULT_FILE)
        except Exception:
            pass
    return make_sample_data()


# ---------- 1. LOAD DATA ----------
uploaded = st.sidebar.file_uploader("Upload your CSV file", type="csv")
if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded)
    except Exception:
        st.error("The CSV file could not be read. Please check the file and try again.")
        st.stop()
else:
    raw = load_sample()
    st.sidebar.info("Showing sample (fake) data. Upload your CSV to use real data.")

missing = check_columns(raw)
if missing:
    st.error(
        f"Your file is missing these columns: {', '.join(missing)}\n\n"
        "Needed columns: Date, Station, FuelType, BeginningStock, Deliveries, Sales, EndingStock, ReorderLevel"
    )
    st.stop()

df = prepare_data(raw)
if df.empty:
    st.error("No valid rows were found. Check that Date and the stock columns have correct values.")
    st.stop()

# ---------- 2. FILTERS ----------
st.sidebar.header("Filters")
station_options = sorted(df["Station"].unique())
fuel_options = sorted(df["FuelType"].unique())
stations = st.sidebar.multiselect("Station", station_options, station_options)
fuels = st.sidebar.multiselect("Fuel Type", fuel_options, fuel_options)
date_range = st.sidebar.date_input("Date Range", (df["Date"].min().date(), df["Date"].max().date()))
k = st.sidebar.slider("Number of clusters (K)", 2, 6, 3)

data = df[df["Station"].isin(stations) & df["FuelType"].isin(fuels)].copy()
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    data = data[(data["Date"] >= start) & (data["Date"] <= end)]

if data.empty:
    st.warning("No data for the selected filters. Please change the filters.")
    st.stop()

# ---------- 3. SUMMARY CARDS ----------
c1, c2, c3 = st.columns(3)
c1.metric("Total Records", f"{len(data):,}")
c2.metric("Low-Stock Records", f"{int((data['StockStatus'] == 'Low').sum()):,}")
c3.metric("Average Ending Stock (L)", f"{data['EndingStock'].mean():,.0f}")

# ---------- 4. CLUSTERING (K-Means) ----------
scaled = None
if len(data) >= max(k, 7):
    scaled = StandardScaler().fit_transform(data[CLUSTER_FEATURES])
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(scaled)
    data["Cluster"] = ["Cluster " + str(x) for x in labels]
else:
    data["Cluster"] = "Cluster 0"
    st.warning("Not enough records to make clusters. Please widen the filters.")

profile = data.groupby("Cluster")[CLUSTER_FEATURES].mean().round(0).reset_index()
profile.insert(1, "Records", data.groupby("Cluster").size().values)

# ---------- 5. CLASSIFICATION (Random Forest) ----------
# The model uses today's record to predict the stock status of the NEXT record.
train = data.dropna(subset=["NextStatus"])
model = None
if train["NextStatus"].nunique() > 1 and len(train) >= 30:
    X_train, X_test, y_train, y_test = train_test_split(
        train[MODEL_FEATURES], train["NextStatus"], test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
    pred = model.predict(X_test)

# ---------- 6. TABS ----------
tab1, tab2, tab3 = st.tabs(["Overview", "Data Mining Results", "Recommendations"])

with tab1:
    left, mid, right = st.columns(3)
    with left:
        st.subheader("Stock Status")
        st.plotly_chart(px.pie(data, names="StockStatus"))
    with mid:
        st.subheader("Sales vs. Ending Stock")
        st.plotly_chart(px.scatter(data, x="Sales", y="EndingStock", color="StockStatus"))
    with right:
        st.subheader("Cluster Profiles")
        st.plotly_chart(px.bar(profile, x="Cluster", y=CLUSTER_FEATURES, barmode="group"))

    st.subheader("Ending Stock Over Time")
    trend = data.groupby(["Date", "FuelType"])["EndingStock"].sum().reset_index()
    st.plotly_chart(px.line(trend, x="Date", y="EndingStock", color="FuelType"))

with tab2:
    st.subheader("Classification: Random Forest (predicts the next stock status)")
    if model is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{accuracy_score(y_test, pred):.2%}")
        m2.metric("Precision", f"{precision_score(y_test, pred, average='weighted', zero_division=0):.2%}")
        m3.metric("Recall", f"{recall_score(y_test, pred, average='weighted', zero_division=0):.2%}")
        m4.metric("F1-Score", f"{f1_score(y_test, pred, average='weighted', zero_division=0):.2%}")

        cm_labels = sorted(set(y_test) | set(pred))
        cm = pd.DataFrame(confusion_matrix(y_test, pred, labels=cm_labels), index=cm_labels, columns=cm_labels)
        st.write("Confusion Matrix (rows = actual, columns = predicted)")
        st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues"))

        importance = pd.DataFrame({"Factor": MODEL_FEATURES, "Importance": model.feature_importances_})
        st.write("Which factors matter most?")
        st.plotly_chart(px.bar(importance.sort_values("Importance", ascending=False), x="Factor", y="Importance"))
    else:
        st.info("Not enough variety or records to train the model. Try different filters.")

    st.subheader("Clustering: K-Means")
    st.dataframe(profile)
    if scaled is not None:
        sil = silhouette_score(scaled, labels, sample_size=min(2000, len(data)), random_state=42)
        st.metric("Silhouette Score (higher is better, max 1)", f"{sil:.2f}")
        ks = list(range(2, 7))
        inertias = [KMeans(n_clusters=i, n_init=10, random_state=42).fit(scaled).inertia_ for i in ks]
        elbow = pd.DataFrame({"K": ks, "Inertia": inertias})
        st.write("Elbow Method (look for the bend to choose K)")
        st.plotly_chart(px.line(elbow, x="K", y="Inertia", markers=True))

with tab3:
    st.subheader("Recommendations")
    for level, message in make_recommendations(data):
        getattr(st, level)(message)

    if model is not None:
        st.subheader("Predicted stock status for the next day")
        latest = data.sort_values("Date").groupby(["Station", "FuelType"]).tail(1).copy()
        latest["PredictedNextStatus"] = model.predict(latest[MODEL_FEATURES])
        st.dataframe(latest[["Station", "FuelType", "Date", "EndingStock", "ReorderLevel", "PredictedNextStatus"]])
        for _, row in latest[latest["PredictedNextStatus"] == "Low"].iterrows():
            st.error(f"{row['Station']} - {row['FuelType']} may run low. Plan a delivery soon.")

    st.download_button("Download data with results (CSV)", data.to_csv(index=False), "fuel_report.csv")
