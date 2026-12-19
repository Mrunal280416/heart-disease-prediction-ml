import pandas as pd, numpy as np, joblib, os
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# Demo dataset fallback if heart.csv not present; replace with Cleveland heart.csv for final report
if os.path.exists('heart.csv'):
    df=pd.read_csv('heart.csv'); X=df.drop(columns=[df.columns[-1]]); y=(df.iloc[:,-1]>0).astype(int)
else:
    data=load_breast_cancer(as_frame=True); X=data.data; y=data.target
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
scaler=StandardScaler(); X_train_s=scaler.fit_transform(X_train); X_test_s=scaler.transform(X_test)
models={'Logistic Regression':LogisticRegression(max_iter=1000),'Random Forest':RandomForestClassifier(n_estimators=300,random_state=42)}
best=None
for name,model in models.items():
    model.fit(X_train_s,y_train); pred=model.predict(X_test_s); acc=accuracy_score(y_test,pred)
    print(name,'Accuracy:',round(acc*100,2),'%'); print(confusion_matrix(y_test,pred)); print(classification_report(y_test,pred))
    if best is None or acc>best[1]: best=(model,acc,name)
joblib.dump({'model':best[0],'scaler':scaler,'features':list(X.columns)},'model.pkl')
print('Best model:',best[2],round(best[1]*100,2),'% saved to model.pkl')

# SHAP explainability (optional)
try:
    import shap
    explainer = shap.Explainer(best[0], X_train_s)
    shap_values = explainer(X_test_s)
    shap.summary_plot(shap_values, X_test, feature_names=list(X.columns), show=False)
    import matplotlib.pyplot as plt
    plt.tight_layout(); plt.savefig('shap_summary.png', dpi=150)
    print('SHAP summary saved to shap_summary.png')
except Exception as e:
    print('SHAP skipped:', e)
