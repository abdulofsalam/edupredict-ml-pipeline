"""EduPredict v2 UI. Inference uses the original fitted scikit-learn pipeline."""
import json
from html import escape
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
from schema import ROOT

st.set_page_config(page_title='EduPredict | Learning lab', page_icon='🎓', layout='wide')
st.markdown('''<style>
.stApp {background:#f8f7f3;color:#24223b}
.block-container {max-width:1260px;padding-top:2.8rem;padding-bottom:3rem}
[data-testid="stSidebar"] {background:#eeebf5;border-right:1px solid #ded8eb}
.hero {background:radial-gradient(ellipse at 95% 0%,#6847b8 0%,transparent 57%),#25203e;color:#fff;border-radius:24px;padding:30px 36px;margin-bottom:12px;position:relative;overflow:hidden}
.hero .kicker {font-size:11px;font-weight:700;letter-spacing:2.4px;color:#e1ccff}
.hero h1 {font-size:clamp(28px,4vw,49px);line-height:1.12;color:white;margin:12px 0;padding:0;letter-spacing:-1.7px}
.hero p {color:#e1dcec;max-width:630px;margin:8px 0 18px;line-height:1.6}
.hero .pill {display:inline-block;border:1px solid #ffffff45;padding:6px 12px;margin:3px 5px 3px 0;border-radius:30px;font-size:11px;color:#f1e9ff}
[data-testid="stMetric"] {background:#fff;border:1px solid #e5e1ed;border-radius:17px;padding:16px 20px;box-shadow:0 4px 14px #30264f07}
[data-testid="stMetricValue"] {color:#352769;font-weight:750}
[data-testid="stTabs"] button {font-weight:650}
[data-testid="stForm"] {background:#fff;border:1px solid #e5e1ed;border-radius:18px;padding:20px}
.score-box {background:#25203e;color:#f8f5ff;border-radius:18px;padding:25px;margin-top:8px;min-height:200px}
.score-box .eyebrow {font-size:11px;letter-spacing:1.6px;color:#d6c1ff;font-weight:750}
.score-box .value {font-size:66px;font-weight:750;letter-spacing:-3px;line-height:1.2;color:#f1d794;margin:12px 0}
.score-box p {color:#e1dcec;font-size:14px}
[data-testid="stPlotlyChart"] {background:#fff;border:1px solid #e5e1ed;border-radius:17px;padding:8px}
</style>
<div class="hero"><div class="kicker">EDUPREDICT / PROJECT 02</div><h1>Learning patterns.<br>Smarter predictions.</h1><p>Explore student performance, estimate examination scores and inspect the evidence behind a trained regression pipeline.</p><span class="pill">SCIKIT-LEARN</span><span class="pill">5-FOLD CV</span><span class="pill">HELD-OUT TEST</span></div>''', unsafe_allow_html=True)

st.sidebar.markdown('## EduPredict\n**Learning lab**')
st.sidebar.caption('02 / Supervised regression')
demo=st.sidebar.checkbox('Software test fixture (not for submission)',False)
base=ROOT/'demo' if demo else ROOT
p=base/'artifacts'/'pipeline.joblib'
if not p.exists():
    st.warning('Train the model first: python train.py' + (' --demo' if demo else '')); st.stop()
@st.cache_resource
def load_model(path, modified): return joblib.load(path)
model=load_model(p,p.stat().st_mtime_ns)
r=json.loads((base/'artifacts'/'report.json').read_text(encoding='utf-8'))
b=json.loads((base/'web'/'model.json').read_text(encoding='utf-8'))
if r['demo']: st.warning('SYNTHETIC SOFTWARE TEST FIXTURE — not project evidence.')
st.sidebar.divider()
st.sidebar.markdown('**Selected model**')
st.sidebar.write(r['best_model'])
st.sidebar.caption(f"{r['train_rows']:,} training / {r['test_rows']:,} testing records")
st.sidebar.markdown('**Workflow**\n\n01 · Prepare inputs\n\n02 · Predict score\n\n03 · Inspect evaluation\n\n04 · Explore data')
st.sidebar.caption('Educational estimate only. Not for grading, admissions or individual decisions.')
st.caption(f"MODEL READY · {r['best_model']} · {r['train_rows']:,} training / {r['test_rows']:,} testing · 5-fold CV")
for col,(k,v,helptext) in zip(st.columns(4),[('Test MAE',r['metrics']['mae'],'Average absolute error; lower is better.'),('Test RMSE',r['metrics']['rmse'],'Root mean squared error; lower is better.'),('Test R²',r['metrics']['r2'],'Coefficient of determination; higher is better.'),('CV RMSE',r['cv_rmse'],'Mean validation RMSE across five folds; lower is better.')]):
    col.metric(k,f'{v:.3f}',help=helptext)
a,e,d=st.tabs(['01 · Score predictor','02 · Model evaluation','03 · Dataset insights'])

def chart(fig):
    fig.update_layout(template='plotly_white',paper_bgcolor='#ffffff',plot_bgcolor='#ffffff',font=dict(color='#302941',family='Arial'),margin=dict(l=35,r=25,t=55,b=35),colorway=['#6545c3','#c48b32','#347d78'])
    fig.update_xaxes(gridcolor='#eeebf4');fig.update_yaxes(gridcolor='#eeebf4')
    st.plotly_chart(fig,use_container_width=True)

with a:
    st.subheader('Build a student profile')
    st.caption('Enter the academic and learning-context factors below. Values follow observed training ranges.')
    left,right=st.columns([2,1])
    with left:
        with st.form('profile'):
            row={}
            for kind,heading in [('number','Academic habits'),('category','Learning environment')]:
                st.markdown(f'**{heading}**')
                cols=st.columns(2)
                fields=[f for f in b['fields'] if (f['kind']=='number')==(kind=='number')]
                for i,f in enumerate(fields):
                    with cols[i%2]:
                        name=f['name']; label=name.replace('_',' ')
                        if f['kind']=='number':
                            if f['min']==f['max']: row[name]=f['default'];st.caption(f'{label}: {row[name]} (constant)')
                            else: row[name]=st.number_input(f"{label} ({f['unit']})",min_value=float(f['min']),max_value=float(f['max']),value=float(f['default']),step=0.5)
                        else: row[name]=st.selectbox(label,f['options'],index=f['options'].index(f['default']))
            go=st.form_submit_button('Predict exam score',type='primary',use_container_width=True)
    with right:
        score=f"{model.predict(pd.DataFrame([row]))[0]:.1f}" if go else '—'
        note='Estimated score on the original dataset scale.' if go else 'Complete your profile and select Predict exam score.'
        st.markdown(f'<div class="score-box"><div class="eyebrow">MODEL OUTPUT</div><div class="value">{score}</div><p>{note}</p><p>Selected model: {escape(r["best_model"])}</p></div>',unsafe_allow_html=True)
        st.caption('Not a guaranteed grade. No clipping is applied.')
with e:
    st.subheader('Model selection & evaluation')
    st.caption('Model selection uses training-fold validation RMSE only; final metrics use the held-out test set.')
    cand=pd.DataFrame(r['candidates']);summary=cand.groupby('model',as_index=False)['cv_rmse'].min().sort_values('cv_rmse')
    c1,c2=st.columns(2)
    with c1: chart(px.bar(summary,x='model',y='cv_rmse',color='model',title='Best CV RMSE by model',color_discrete_sequence=['#6545c3','#c48b32','#347d78']))
    with c2:
        points=pd.DataFrame(r['test_points']);fig=px.scatter(points,x='actual',y='predicted',opacity=.5,title='Actual vs predicted',color_discrete_sequence=['#6545c3']);lo=points.min().min();hi=points.max().max();fig.add_shape(type='line',x0=lo,y0=lo,x1=hi,y1=hi,line_dash='dash',line_color='#888');chart(fig)
    st.markdown('**All hyperparameter candidates**');st.dataframe(cand,use_container_width=True,hide_index=True)
    with st.expander('Complete held-out metrics'):st.json(r['metrics'])
with d:
    st.subheader('Training data exploration')
    st.caption('Charts below describe the training partition, not the held-out test data.')
    h=r['eda']['histogram'];hd=pd.DataFrame({'score':[(a+b)/2 for a,b in zip(h['edges'],h['edges'][1:])],'count':h['counts']})
    co=pd.DataFrame(list(r['eda']['correlations'].items()),columns=['feature','correlation'])
    c1,c2=st.columns(2)
    with c1:chart(px.bar(hd,x='score',y='count',title='Exam score distribution',color_discrete_sequence=['#6545c3']))
    with c2:chart(px.bar(co,x='correlation',y='feature',orientation='h',range_x=[-1,1],title='Correlation with exam score',color_discrete_sequence=['#6545c3']))
    chart(px.bar(pd.DataFrame(r['eda']['motivation']),x='level',y='mean',hover_data=['count'],title='Mean score by motivation',color_discrete_sequence=['#347d78']))
    with st.expander('Descriptive statistics'):st.dataframe(pd.DataFrame(r['eda']['summary']))
    with st.expander('Data quality'):st.json(r['quality'])
    st.caption(f"Target range: {r['eda']['target_range']}. Dataset source: Kaggle Student Performance Factors.")
st.divider();st.caption('EDUPREDICT · University ML project · Educational use only')
