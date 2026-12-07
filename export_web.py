"""Export fitted preprocessing and all supported regression estimators to JSON."""
from schema import NUM,CAT,UNITS
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

def tree_dict(est):
    t=est.tree_
    return {'left':t.children_left.tolist(),'right':t.children_right.tolist(),'feature':t.feature.tolist(),'threshold':t.threshold.tolist(),'value':t.value[:,0,0].tolist()}

def export_model(pipeline,X):
    pre=pipeline.named_steps['preprocess']; n=pre.named_transformers_['numeric']; c=pre.named_transformers_['categorical']; enc=c.named_steps['encode']; sc=n.named_steps['scale']
    fields=[]
    for i,k in enumerate(NUM):
        fields.append({'name':k,'kind':'number','min':float(X[k].min()),'max':float(X[k].max()),'default':float(n.named_steps['impute'].statistics_[i]),'unit':UNITS[k]})
    for i,k in enumerate(CAT):
        fields.append({'name':k,'kind':'category','options':enc.categories_[i].tolist(),'default':str(c.named_steps['impute'].statistics_[i])})
    model=pipeline.named_steps['model']
    if isinstance(model,LinearRegression): m={'kind':'linear','coef':model.coef_.tolist(),'intercept':float(model.intercept_)}
    elif isinstance(model,RandomForestRegressor): m={'kind':'forest','trees':[tree_dict(t) for t in model.estimators_]}
    elif isinstance(model,GradientBoostingRegressor): m={'kind':'boost','trees':[tree_dict(t) for t in model.estimators_.ravel()],'rate':float(model.learning_rate),'initial':float(model.init_.constant_.ravel()[0])}
    else: raise TypeError(type(model))
    return {'version':1,'fields':fields,'numeric':{'names':NUM,'median':n.named_steps['impute'].statistics_.tolist(),'mean':sc.mean_.tolist(),'scale':sc.scale_.tolist()},'categorical':{'names':CAT,'mode':c.named_steps['impute'].statistics_.tolist(),'categories':[v.tolist() for v in enc.categories_],'drop':[int(v) if v is not None else None for v in enc.drop_idx_]},'model':m}
