"""Artificial data exclusively for checking software, not model quality claims."""
import numpy as np
import pandas as pd
from schema import OPTIONS

def fixture(n=250):
    r=np.random.default_rng(42)
    x=pd.DataFrame({'Hours_Studied':r.integers(2,40,n),'Attendance':r.integers(60,101,n),'Sleep_Hours':r.integers(4,11,n),'Previous_Scores':r.integers(50,101,n),'Tutoring_Sessions':r.integers(0,6,n),'Physical_Activity':r.integers(0,7,n)})
    for k,v in OPTIONS.items(): x[k]=r.choice(v,n)
    x['Exam_Score']=35+.28*x.Hours_Studied+.20*x.Attendance+.12*x.Previous_Scores+2*(x.Motivation_Level=='High')+r.normal(0,2,n)
    x.loc[0,'Teacher_Quality']=None; x.loc[1,'Sleep_Hours']=np.nan
    return x
