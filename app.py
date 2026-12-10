import io
import os
import uuid
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, session, send_file, flash

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "pivotpro-dev-secret-key")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
SAMPLE_DATA_PATH = os.path.join(BASE_DIR, "sample_sales.csv")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def get_active_data_path():
    custom_path = session.get("data_path")
    if custom_path and os.path.exists(custom_path):
        return custom_path
    return SAMPLE_DATA_PATH


def load_dataframe(path):
    if path.endswith(".xlsx") or path.endswith(".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    # Clean column names
    df.columns = [str(c).strip() for c in df.columns]

    # Derive Month column if a date column exists and Month is not already present
    if "Month" not in df.columns:
        for col in df.columns:
            if "date" in col.lower():
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().sum() > 0:
                    df["Month"] = parsed.dt.strftime("%Y-%m")
                    break
    return df


def detect_columns(df):
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = [
        c for c in df.columns
        if c not in numeric_cols and "date" not in c.lower()
    ]
    if not categorical_cols:
        categorical_cols = [c for c in df.columns if c not in numeric_cols]
    return categorical_cols, numeric_cols


def compute_kpis(df, numeric_cols):
    kpis = []
    rev_col = next((c for c in numeric_cols if "rev" in c.lower() or "sales" in c.lower()), None)
    prof_col = next((c for c in numeric_cols if "prof" in c.lower()), None)
    unit_col = next((c for c in numeric_cols if "unit" in c.lower() or "qty" in c.lower() or "quant" in c.lower()), None)

    if rev_col:
        total_rev = float(df[rev_col].sum())
        kpis.append({"label": f"Total {rev_col}", "value": f"${total_rev:,.2f}"})
    elif numeric_cols:
        col0 = numeric_cols[0]
        kpis.append({"label": f"Total {col0}", "value": f"{df[col0].sum():,.2f}"})

    if prof_col:
        total_prof = float(df[prof_col].sum())
        kpis.append({"label": f"Total {prof_col}", "value": f"${total_prof:,.2f}"})

    if rev_col and prof_col:
        total_rev = float(df[rev_col].sum())
        total_prof = float(df[prof_col].sum())
        margin = (total_prof / total_rev * 100) if total_rev else 0.0
        kpis.append({"label": "Profit Margin", "value": f"{margin:.1f}%"})

    if unit_col:
        total_units = int(df[unit_col].sum())
        kpis.append({"label": f"Total {unit_col}", "value": f"{total_units:,}"})

    kpis.append({"label": "Total Records", "value": f"{len(df):,}"})
    return kpis


def generate_ai_insights(pivot_no_margins, row_dim, col_dim, metric, agg_func):
    insights = []
    if pivot_no_margins.empty:
        return ["No data matches the selected filter criteria."]

    agg_label = {"sum": "Total", "mean": "Average", "count": "Count of"}.get(agg_func, agg_func)

    # Collapse columns if cross-tabbed to get row totals
    if isinstance(pivot_no_margins, pd.DataFrame):
        row_series = pivot_no_margins.sum(axis=1) if agg_func == "sum" else pivot_no_margins.mean(axis=1)
    else:
        row_series = pivot_no_margins

    row_series = row_series.dropna().sort_values(ascending=False)
    if row_series.empty:
        return ["Insufficient numeric data to generate insights."]

    top_name = row_series.index[0]
    top_val = float(row_series.iloc[0])
    bottom_name = row_series.index[-1]
    bottom_val = float(row_series.iloc[-1])
    grand_total = float(row_series.sum())

    if agg_func == "sum" and grand_total > 0:
        top_share = (top_val / grand_total) * 100
        bottom_share = (bottom_val / grand_total) * 100
        insights.append(
            f"Top Performer: '{top_name}' leads {row_dim} with {metric} of {top_val:,.2f} ({top_share:.1f}% of total)."
        )
        if len(row_series) > 1:
            insights.append(
                f"Lowest Segment: '{bottom_name}' contributes {bottom_val:,.2f} ({bottom_share:.1f}% share), indicating room for targeted promotion."
            )
        if len(row_series) >= 3:
            top2_share = (float(row_series.iloc[:2].sum()) / grand_total) * 100
            insights.append(
                f"Concentration: The top 2 {row_dim} segments account for {top2_share:.1f}% of overall {metric}."
            )
    else:
        insights.append(
            f"Highest {agg_label}: '{top_name}' ranks #1 in {row_dim} at {top_val:,.2f} for {metric}."
        )
        if len(row_series) > 1:
            insights.append(
                f"Lowest {agg_label}: '{bottom_name}' sits at {bottom_val:,.2f} for {metric}."
            )

    if col_dim and col_dim != "None" and isinstance(pivot_no_margins, pd.DataFrame) and pivot_no_margins.shape[1] > 1:
        stacked = pivot_no_margins.stack()
        if not stacked.empty:
            best_pair = stacked.idxmax()
            best_pair_val = float(stacked.max())
            insights.append(
                f"Strongest Cross-Segment: {row_dim} '{best_pair[0]}' in {col_dim} '{best_pair[1]}' recorded the peak value ({best_pair_val:,.2f})."
            )

    return insights


def build_pivot_and_chart(df, row_dim, col_dim, metric, agg_func, filter_col, filter_val):
    filtered_df = df.copy()
    if filter_col and filter_col != "None" and filter_val and filter_val != "All":
        filtered_df = filtered_df[filtered_df[filter_col].astype(str) == str(filter_val)]

    if filtered_df.empty:
        return pd.DataFrame(), pd.DataFrame(), {"labels": [], "datasets": []}

    columns_arg = col_dim if (col_dim and col_dim != "None" and col_dim != row_dim) else None

    pivot_raw = pd.pivot_table(
        filtered_df,
        index=row_dim,
        columns=columns_arg,
        values=metric,
        aggfunc=agg_func,
        fill_value=0
    )

    pivot_with_totals = pd.pivot_table(
        filtered_df,
        index=row_dim,
        columns=columns_arg,
        values=metric,
        aggfunc=agg_func,
        fill_value=0,
        margins=True,
        margins_name="Total"
    )

    # Prepare Chart.js payload
    if isinstance(pivot_raw, pd.Series):
        pivot_raw = pivot_raw.to_frame(name=metric)

    labels = [str(idx) for idx in pivot_raw.index.tolist()]
    palette = [
        "#4f46e5", "#0ea5e9", "#10b981", "#f59e0b",
        "#ef4444", "#8b5cf6", "#ec4899", "#14b8a6"
    ]
    datasets = []
    for i, col in enumerate(pivot_raw.columns):
        color = palette[i % len(palette)]
        datasets.append({
            "label": str(col),
            "data": [round(float(v), 2) for v in pivot_raw[col].tolist()],
            "backgroundColor": palette if len(pivot_raw.columns) == 1 else color,
            "borderColor": color,
            "borderWidth": 2
        })

    chart_data = {"labels": labels, "datasets": datasets}
    return pivot_raw, pivot_with_totals, chart_data


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        action = request.form.get("action")
        if action == "upload":
            file = request.files.get("file")
            if not file or file.filename == "":
                flash("Please choose a CSV or Excel (.xlsx) file to upload.", "error")
                return redirect(url_for("index"))
            ext = os.path.splitext(file.filename)[1].lower()
            if ext not in [".csv", ".xlsx", ".xls"]:
                flash("Unsupported file type. Please upload a .csv or .xlsx file.", "error")
                return redirect(url_for("index"))
            save_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
            file.save(save_path)
            try:
                test_df = load_dataframe(save_path)
                _, num_cols = detect_columns(test_df)
                if not num_cols:
                    os.remove(save_path)
                    flash("Uploaded file has no numeric columns to aggregate.", "error")
                    return redirect(url_for("index"))
                session["data_path"] = save_path
                session["data_name"] = file.filename
                flash(f"Loaded '{file.filename}' successfully ({len(test_df)} rows).", "success")
            except Exception as exc:
                if os.path.exists(save_path):
                    os.remove(save_path)
                flash(f"Could not read file: {exc}", "error")
            return redirect(url_for("index"))

        elif action == "load_sample":
            session.pop("data_path", None)
            session.pop("data_name", None)
            flash("Loaded built-in sample retail dataset.", "success")
            return redirect(url_for("index"))

    data_path = get_active_data_path()
    data_name = session.get("data_name", "sample_sales.csv (Built-in)")
    df = load_dataframe(data_path)
    categorical_cols, numeric_cols = detect_columns(df)

    default_row = "Category" if "Category" in categorical_cols else categorical_cols[0]
    default_metric = "Revenue" if "Revenue" in numeric_cols else numeric_cols[0]

    row_dim = request.args.get("row_dim", default_row)
    if row_dim not in df.columns:
        row_dim = default_row

    col_dim = request.args.get("col_dim", "None")
    if col_dim != "None" and col_dim not in df.columns:
        col_dim = "None"

    metric = request.args.get("metric", default_metric)
    if metric not in numeric_cols:
        metric = default_metric

    agg_func = request.args.get("agg_func", "sum")
    if agg_func not in ["sum", "mean", "count"]:
        agg_func = "sum"

    filter_col = request.args.get("filter_col", "None")
    if filter_col != "None" and filter_col not in categorical_cols:
        filter_col = "None"

    filter_options = ["All"]
    if filter_col != "None":
        filter_options += sorted(df[filter_col].dropna().astype(str).unique().tolist())

    filter_val = request.args.get("filter_val", "All")
    if filter_val not in filter_options:
        filter_val = "All"

    chart_type = request.args.get("chart_type", "bar")
    if chart_type not in ["bar", "pie", "line"]:
        chart_type = "bar"

    pivot_raw, pivot_with_totals, chart_data = build_pivot_and_chart(
        df, row_dim, col_dim, metric, agg_func, filter_col, filter_val
    )

    filtered_df = df if (filter_col == "None" or filter_val == "All") else df[df[filter_col].astype(str) == str(filter_val)]
    kpis = compute_kpis(filtered_df, numeric_cols)
    insights = generate_ai_insights(pivot_raw, row_dim, col_dim, metric, agg_func)

    # Format table for HTML rendering
    table_columns = [str(c) for c in pivot_with_totals.columns.tolist()] if not pivot_with_totals.empty else []
    table_rows = []
    if not pivot_with_totals.empty:
        for idx, row in pivot_with_totals.iterrows():
            table_rows.append({
                "label": str(idx),
                "is_total": str(idx) == "Total",
                "cells": [f"{float(v):,.2f}" for v in row.tolist()]
            })

    return render_template(
        "index.html",
        data_name=data_name,
        categorical_cols=categorical_cols,
        numeric_cols=numeric_cols,
        row_dim=row_dim,
        col_dim=col_dim,
        metric=metric,
        agg_func=agg_func,
        filter_col=filter_col,
        filter_val=filter_val,
        filter_options=filter_options,
        chart_type=chart_type,
        kpis=kpis,
        insights=insights,
        table_columns=table_columns,
        table_rows=table_rows,
        chart_data=chart_data
    )


@app.route("/download_pivot")
def download_pivot():
    df = load_dataframe(get_active_data_path())
    categorical_cols, numeric_cols = detect_columns(df)

    row_dim = request.args.get("row_dim", categorical_cols[0])
    col_dim = request.args.get("col_dim", "None")
    metric = request.args.get("metric", numeric_cols[0])
    agg_func = request.args.get("agg_func", "sum")
    filter_col = request.args.get("filter_col", "None")
    filter_val = request.args.get("filter_val", "All")

    _, pivot_with_totals, _ = build_pivot_and_chart(
        df, row_dim, col_dim, metric, agg_func, filter_col, filter_val
    )

    csv_buffer = io.StringIO()
    pivot_with_totals.to_csv(csv_buffer)
    mem = io.BytesIO(csv_buffer.getvalue().encode("utf-8"))
    mem.seek(0)
    return send_file(
        mem,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"pivot_{row_dim}_{metric}.csv"
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
