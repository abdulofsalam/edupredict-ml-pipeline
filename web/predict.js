/* Execute the exact exported scikit-learn preprocessing and estimator. */
function predict(bundle, row) {
  const n=bundle.numeric,c=bundle.categorical,m=bundle.model;
  const x=n.names.map((k,i)=>{const v=row[k]; const a=(v===null||v===undefined||v===''||!Number.isFinite(Number(v)))?n.median[i]:Number(v);return (a-n.mean[i])/n.scale[i];});
  c.names.forEach((k,i)=>{const v=row[k]===null||row[k]===undefined||row[k]===''?c.mode[i]:row[k]; c.categories[i].forEach((cat,j)=>{if(j!==c.drop[i])x.push(v===cat?1:0);});});
  if(m.kind==='linear')return m.intercept+m.coef.reduce((sum,v,i)=>sum+v*x[i],0);
  const tree=t=>{let j=0;while(t.left[j]!==-1){j=Math.fround(x[t.feature[j]])<=t.threshold[j]?t.left[j]:t.right[j];}return t.value[j];};
  const total=m.trees.reduce((s,t)=>s+tree(t),0);
  if(m.kind==='forest')return total/m.trees.length;
  if(m.kind==='boost')return m.initial+m.rate*total;
  throw Error('Unsupported model');
}
if(typeof module!=='undefined')module.exports={predict};
