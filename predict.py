import joblib, pandas as pd
bundle=joblib.load('model.pkl')
print('Features:',bundle['features'])
print('Edit sample values in predict.py for a patient record.')
sample={f:0 for f in bundle['features']}
X=pd.DataFrame([sample])[bundle['features']]
pred=bundle['model'].predict(bundle['scaler'].transform(X))[0]
print('Prediction:',int(pred))
