"""Bounded Plotly charts from analytical evidence and finite observations."""
import json
import math
import html
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_float_dtype
from app.tools.statistics import select_analysis_column, summarize_numerical
from app.tools.relationships import detect_iqr_outliers
from app.schemas.statistics import CategoricalSummary
from app.schemas.aggregation import AggregationReport
from app.schemas.relationships import CorrelationSummary
from app.schemas.visualization import ChartArtifact

class VisualizationError(ValueError):
    pass

def _validate(value, cls):
    if type(value) is not cls:
        raise VisualizationError(f'Expected {cls.__name__}')
    return cls.model_validate(value)

def _number(v):
    if type(v) is int and abs(v)>2**53-1:
        raise VisualizationError('Integer exceeds browser safe precision')
    return v

def _label(v):
    if len(v)>500:
        raise VisualizationError('Chart label too long')
    return html.escape(v) if v else '(empty string)'

def _finish(kind, columns, trace, title, rows, plotted, excluded, notes=(), x_type=None):
    fig=go.Figure(trace)
    fig.update_layout(template='plotly_white', title=title)
    if x_type: fig.update_xaxes(type=x_type)
    payload=pio.to_json(fig, validate=True, pretty=False, remove_uids=True)
    return ChartArtifact(kind=kind, columns=columns, source_rows=rows, plotted_items=plotted, excluded_rows=excluded, notes=notes, figure_json=payload)

def _limit(n, limit):
    if type(limit) is not int or not 1<=limit<=10000 or n>limit:
        raise VisualizationError('Chart size limit exceeded or invalid')

def category_bar(report, *, max_points=1000):
    r=_validate(report,CategoricalSummary)
    _limit(len(r.frequencies),max_points)
    if not r.frequencies: raise VisualizationError('No categories')
    labels=[_label(x.value) for x in r.frequencies]
    if len(set(labels))!=len(labels): raise VisualizationError('Ambiguous display labels')
    return _finish('bar',(r.column,),go.Bar(x=labels,y=[_number(x.count) for x in r.frequencies]),'Frequency: '+_label(r.column),r.row_count,len(labels),r.missing_count+r.omitted_observation_count,('Counts of displayed categories; omitted categories not shown.',),'category')

def aggregation_chart(report, *, metric='total', max_points=1000):
    r=_validate(report,AggregationReport)
    if type(metric) is not str or metric not in ('total','mean','row_count','valid_count','growth_percentage'):
        raise VisualizationError('Unsupported metric')
    if r.frequency=='category' and metric=='growth_percentage': raise VisualizationError('Category growth undefined')
    _limit(len(r.rows),max_points)
    if not r.rows: raise VisualizationError('No groups')
    y=[_number(getattr(x,metric)) for x in r.rows]
    if all(v is None for v in y): raise VisualizationError('No available metric')
    x=[_label(a.key) for a in r.rows]
    if len(set(x))!=len(x): raise VisualizationError('Ambiguous display labels')
    kind='bar' if r.frequency=='category' else 'line'
    if kind=='line':
        freq={'day':'D','month':'M','year':'Y'}[r.frequency]
        periods=[pd.Period(a.key,freq=freq) for a in r.rows]
        xx,yy=[],[]
        for i,p in enumerate(periods):
            if i and p.ordinal-periods[i-1].ordinal>1:
                xx.append(str(periods[i-1]+1)); yy.append(None)
            xx.append(str(p)); yy.append(y[i])
        _limit(len(xx),max_points)
        trace=go.Scatter(x=xx,y=yy,mode='lines+markers',connectgaps=False)
    else: trace=go.Bar(x=x,y=y)
    return _finish(kind,(r.group_column,r.measure_column),trace,_label(r.measure_column)+' — '+metric,r.row_count,len(trace.x),r.excluded_key_count,('Excluded rows count missing keys only; metric nulls are not zero.',),'date' if kind=='line' else 'category')

def _obs(df,column,max_points):
    s=select_analysis_column(df,column)
    _limit(len(s),max_points)
    if is_bool_dtype(s.dtype) or not (is_integer_dtype(s.dtype) or is_float_dtype(s.dtype)) or getattr(s.dtype,'itemsize',8)>8:
        raise VisualizationError('Real numeric dtype required')
    integer=is_integer_dtype(s.dtype)
    return [None if m else int(v) if integer else float(v) if math.isfinite(float(v)) else None for v,m in zip(s,s.isna())]

def histogram(df,column,*,bins=20,max_points=10000):
    if type(bins) is not int or not 1<=bins<=100: raise VisualizationError('Invalid bin count')
    obs=_obs(df,column,max_points)
    values=[_number(v) for v in obs if v is not None]
    if not values: raise VisualizationError('No finite observations')
    return _finish('histogram',(column,),go.Histogram(x=values,nbinsx=bins),'Distribution: '+_label(column),len(obs),len(values),len(obs)-len(values),('Plotly chooses actual bin boundaries.',))

def scatter(df,left,right,*,max_points=10000):
    if left==right: raise VisualizationError('Distinct columns required')
    a,b=_obs(df,left,max_points),_obs(df,right,max_points)
    pairs=[(_number(x),_number(y)) for x,y in zip(a,b) if x is not None and y is not None]
    if not pairs: raise VisualizationError('No finite pairs')
    x,y=zip(*pairs)
    return _finish('scatter',(left,right),go.Scatter(x=list(x),y=list(y),mode='markers'),'Relationship: '+_label(left)+' / '+_label(right),len(a),len(pairs),len(a)-len(pairs))

def box(df,column,*,max_points=10000):
    obs=_obs(df,column,max_points)
    r=summarize_numerical(df,column)
    o=detect_iqr_outliers(df,column)
    if o.status!='available' or any(v is None for v in (r.q1,r.median,r.q3)):
        raise VisualizationError('Box evidence unavailable')
    outside=set(o.positions)
    inside=[_number(v) for i,v in enumerate(obs) if v is not None and i not in outside]
    if not inside: raise VisualizationError('No inlier observations')
    values=[_number(v) for v in obs if v is not None]
    trace=go.Box(q1=[_number(r.q1)],median=[_number(r.median)],q3=[_number(r.q3)],lowerfence=[min(inside)],upperfence=[max(inside)],y=[values],boxpoints='outliers',name=_label(column))
    return _finish('box',(column,),trace,'Distribution: '+_label(column),len(obs),len(values),len(obs)-len(values),('Whiskers use observed inliers; quartiles use verified linear interpolation.',))

def correlation_heatmap(reports):
    if type(reports) is not tuple or not reports or len(reports)>435: raise VisualizationError('Expected bounded correlation tuple')
    rs=tuple(_validate(r,CorrelationSummary) for r in reports)
    names=tuple(sorted({c for r in rs for c in (r.left,r.right)}))
    if len(names)>30 or len({r.row_count for r in rs})!=1: raise VisualizationError('Inconsistent correlation evidence')
    pairs={}
    for r in rs:
        key=tuple(sorted((r.left,r.right)))
        if key in pairs: raise VisualizationError('Duplicate correlation pair')
        pairs[key]=r.coefficient
    z=[[pairs.get(tuple(sorted((a,b)))) if a!=b else None for b in names] for a in names]
    labels=[_label(c) for c in names]
    return _finish('heatmap',names,go.Heatmap(x=labels,y=labels,z=z,zmin=-1,zmax=1,colorscale='RdBu',hoverongaps=False),'Pearson correlation',rs[0].row_count,len(names)**2,None,('Diagonal and unavailable or unrequested pairs are blank; paired counts vary.',))
