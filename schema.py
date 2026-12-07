"""Dataset contract shared by training, tests and the local interface."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
NUM = ['Hours_Studied','Attendance','Sleep_Hours','Previous_Scores','Tutoring_Sessions','Physical_Activity']
CAT = ['Parental_Involvement','Access_to_Resources','Extracurricular_Activities','Motivation_Level','Internet_Access','Teacher_Quality','School_Type','Peer_Influence','Parental_Education_Level','Distance_from_Home']
FEATURES = NUM + CAT
TARGET = 'Exam_Score'
EXCLUDED = ['Gender','Family_Income','Learning_Disabilities']
UNITS = {'Hours_Studied':'hours/week','Attendance':'%','Sleep_Hours':'hours/night','Previous_Scores':'score','Tutoring_Sessions':'sessions/month','Physical_Activity':'hours/week'}
OPTIONS = {'Parental_Involvement':['Low','Medium','High'],'Access_to_Resources':['Low','Medium','High'],'Extracurricular_Activities':['Yes','No'],'Motivation_Level':['Low','Medium','High'],'Internet_Access':['Yes','No'],'Teacher_Quality':['Low','Medium','High'],'School_Type':['Public','Private'],'Peer_Influence':['Negative','Neutral','Positive'],'Parental_Education_Level':['High School','College','Postgraduate'],'Distance_from_Home':['Near','Moderate','Far']}
