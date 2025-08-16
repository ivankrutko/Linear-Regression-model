import numpy as np
import pandas as pd
import datetime
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error 
import math 


set=[2250,2500,5000,29000,120000,275000,1180000,3100000,7500000,24000000,42000000,220000000,410000000]
setOfLogarithms=[]
rls=[1971,1972,1974,1978,1982,1985,1989,1993,1997,1999,2000,2002,2003]
for i in set:
    setOfLogarithms.append(math.log(i,10))
print(setOfLogarithms)
dataframe = pd.DataFrame({'release': rls,
                          'transistors':setOfLogarithms})

#Training data 
X_ts=dataframe.loc[:, ["release"]] #feature
y_ts=dataframe.loc[:, ["transistors"]] #target
print(X_ts)
print(X_ts.shape)
print(y_ts)
print(y_ts.shape)

#Train the model 
model_ts=LinearRegression()
model_ts.fit(X_ts,y_ts)
print(model_ts.intercept_)
print(model_ts.coef_)

#Generate a series of predicted values
ynew = model_ts.predict(X_ts)
print(ynew)
def mymodel(t):
    return model_ts.intercept_+model_ts.coef_*(t)
print("Predicted value of transistors in 2015 is "+str(10**mymodel(2015)))

#Find RMS error
print("RMS error is "+str(mean_squared_error(y_ts, ynew)))
print("В періоді двух років кількість транзисторів збільшується в "+str((10**mymodel(2017))/(10**mymodel(2015)))+" разів. Згідно нашої моделі.")

#Plot the data points
plt.scatter(X_ts,y_ts)

#Plot the regression line
plt.plot(X_ts,ynew,color='red', label='Regression line')

#Add labels and a legend
plt.xlabel('Дата релізу')
plt.ylabel('Lg(N)')
plt.show() 




