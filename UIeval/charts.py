"""Small Plotly builders shared by the live tabs and tests."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from UIeval.data import downsample, smoothing, x_values

COLORS = ["#58d9c6", "#8aaeff", "#e9b76e", "#db91c2", "#9fda8f", "#c1a2ff", "#f18d8d", "#78c9ea"]


def layout(figure, *, y_title, x_title, revision, log=False, height=360):
    figure.update_layout(template="plotly_dark", height=height, margin=dict(l=12, r=12, t=20, b=12),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font=dict(family="Arial, sans-serif", size=13, color="#dce7f5"),
                         xaxis_title=x_title, yaxis_title=y_title, uirevision=revision,
                         legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified")
    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(gridcolor="rgba(170,190,220,.12)", type="log" if log else "linear")
    return figure


def metric_chart(frame, columns, *, axis, window, revision, limit=None, median=False, log=False,
                 raw=False, labels=None, y_title="Value"):
    # Include enough earlier rows to calculate the first visible rolling value.
    if limit is not None:
        frame = frame.tail(limit + window - 1)
    x, x_title = x_values(frame, axis)
    plot = pd.DataFrame({"x": x}, index=frame.index)
    for column in columns:
        samples = pd.to_numeric(frame[column], errors="coerce")
        samples = samples.replace([float("inf"), float("-inf")], float("nan"))
        plot[column] = smoothing(samples, window, median=median).where(samples.notna())
        if raw and window > 1:
            plot[f"raw_{column}"] = samples
    plot = plot.tail(limit) if limit is not None else downsample(plot)
    figure = go.Figure()
    for index, column in enumerate(columns):
        values = plot[column].where(plot[column] > 0) if log else plot[column]
        label = column.replace("grad_", "").replace("_", " ")
        if labels and column in labels:
            label = labels[column]
        elif len(columns) == 1:
            label = f"{window}-pass {'median' if median else 'mean'}"
        color = COLORS[index % len(COLORS)]
        raw_column = f"raw_{column}"
        if raw_column in plot:
            samples = plot[raw_column].where(plot[raw_column] > 0) if log else plot[raw_column]
            figure.add_trace(go.Scattergl(x=plot.x, y=samples, name=label, mode="lines",
                                         legendgroup=column, showlegend=False, hoverinfo="skip",
                                         opacity=.28, line=dict(color=color, width=1)))
        style = "lines+markers" if len(plot) == 1 else "lines"
        figure.add_trace(go.Scattergl(x=plot.x, y=values, name=label, mode=style, legendgroup=column,
                                     line=dict(color=color, width=2)))
    return layout(figure, y_title=y_title, x_title=x_title, revision=revision, log=log)


def epoch_chart(scores, revision):
    figure = go.Figure()
    for index, (column, label) in enumerate((("train_loss", "Training mean"),
                                            ("reconstruction_probe", "Reconstruction probe"),
                                            ("validation", "Validation"), ("val_loss", "Validation"))):
        if column in scores:
            figure.add_trace(go.Scatter(x=scores.epoch, y=scores[column], mode="lines+markers", name=label,
                                       line=dict(color=COLORS[index], width=2), marker=dict(size=7)))
    return layout(figure, y_title="Expression loss", x_title="Completed epoch", revision=revision, height=300)


def comparison_chart(runs, *, metric, window, axis, revision, limit=None):
    figure = go.Figure()
    x_title = axis
    for index, (name, frame) in enumerate(runs):
        if frame.empty or metric not in frame:
            continue
        if limit is not None:
            frame = frame.tail(limit + window - 1)
        x, x_title = x_values(frame, axis)
        values = smoothing(frame[metric], window)
        plot = pd.DataFrame({"x": x, "value": values})
        plot = plot.tail(limit) if limit is not None else downsample(plot)
        figure.add_trace(go.Scattergl(x=plot.x, y=plot.value, name=name, mode="lines",
                                     line=dict(color=COLORS[index % len(COLORS)], width=2)))
    return layout(figure, y_title=metric.replace("_", " "), x_title=x_title, revision=revision)
