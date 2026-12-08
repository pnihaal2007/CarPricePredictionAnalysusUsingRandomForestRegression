import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 

data=pd.read_csv("preprocessed_cars.csv")

x=data.drop('Price',axis=1).values
y=data['Price'].values

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
ct=ColumnTransformer(
    transformers=[('encoder',OneHotEncoder(handle_unknown='ignore'),[0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])],
    remainder='passthrough'
)
from sklearn.model_selection import train_test_split
xtrain,xtest,ytrain,ytest=train_test_split(x,y,random_state=5,test_size=0.2)
xtrain=ct.fit_transform(xtrain)
xtest=ct.transform(xtest)
from sklearn.ensemble import RandomForestRegressor

rf=RandomForestRegressor()
rf.fit(xtrain,ytrain)
ypred=np.array(rf.predict(xtest))
ypred=ypred.reshape(-1,1)
ytest=np.array(ytest)
ytest=ytest.reshape(-1,1)

res=np.concatenate((ypred,ytest),axis=1)

print(res)

import matplotlib.pyplot as plt

plt.scatter(range(len(ytest)), ytest, color='blue', label='Actual')
plt.plot(range(len(ypred)), ypred, color='red', label='Predicted')

plt.xlabel('Test Data Points')
plt.ylabel('Car Price')
plt.title('Actual vs Predicted Car Prices')
plt.legend()
plt.show()