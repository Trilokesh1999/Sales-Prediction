#importimg the dependencies 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn import metrics


#importing the dataset

dataset=pd.read_csv(r'C:\Users\Trilogesh\Desktop\Sales Prediction\big_mart_data.csv')

#analysing the dataset

print(dataset.shape)
print(dataset.head())
print(dataset.tail())
print(dataset.info())
print(dataset.isnull().sum())
print('Mean value of Item_Weight: ',dataset['Item_Weight'].mean())


#There are missing values in dataset So need to fill it up


#filling up the missing values of Item_Weights with mean value of the column
dataset['Item_Weight'].fillna(dataset['Item_Weight'].mean(),inplace=True) 

print(dataset.isnull().sum())


#filling up the missing values of outlet_size with mode in respect to Outlet_Type column 

mode_of_outlet_size=dataset.pivot_table(values='Outlet_Size',columns='Outlet_Type',aggfunc=lambda x:x.mode()[0])
print(mode_of_outlet_size)

mode_map=mode_of_outlet_size.squeeze()
print(mode_map)

dataset['Outlet_Size']=dataset['Outlet_Size'].fillna(dataset['Outlet_Type'].map(mode_map))
print(dataset.head())

print(dataset.isnull().sum())


print(dataset.describe())


#ploting the data for understanding 

sns.set()

plt.figure(figsize=(6,6))
sns.distplot(dataset['Item_Weight'])
plt.show()


plt.figure(figsize=(6,6))
sns.distplot(dataset['Item_Visibility'])
plt.show()


plt.figure(figsize=(30,6))
sns.countplot(x='Item_Type',data=dataset)
plt.show()

#Some data are same but name are different that need to be channged 
print(dataset['Item_Fat_Content'].value_counts())

dataset.replace({'Item_Fat_Content':{'low fat':'Low Fat','LF':'Low Fat','reg':'Regulat'}},inplace=True)

print(dataset['Item_Fat_Content'].value_counts())


#Encoding the categorical values 

encoder= LabelEncoder()

dataset['Item_Identifier']=encoder.fit_transform(dataset['Item_Identifier'])
dataset['Item_Fat_Content']=encoder.fit_transform(dataset['Item_Fat_Content'])
dataset['Item_Type']=encoder.fit_transform(dataset['Item_Type'])
dataset['Outlet_Identifier']=encoder.fit_transform(dataset['Outlet_Identifier'])
dataset['Outlet_Size']=encoder.fit_transform(dataset['Outlet_Size'])
dataset['Outlet_Location_Type']=encoder.fit_transform(dataset['Outlet_Location_Type'])
dataset['Outlet_Type']=encoder.fit_transform(dataset['Outlet_Type'])


print(dataset.head())


#splitting the data into target and features variable

x=dataset.drop(columns='Item_Outlet_Sales',axis=1)
y=dataset['Item_Outlet_Sales']

print(x)
print(y)


#spliting the data in training data and test data

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=2)

print(x.shape,x_train.shape,x_test.shape)


#Training the model 

model=XGBRegressor()

model.fit(x_train,y_train)



#Evaluating the Model prediction for training data

x_train_prediction=model.predict(x_train)
r2_train=metrics.r2_score(y_train,x_train_prediction)
print('R square value of training data ',r2_train)


#Evaluatiing the model prediction for test data

x_test_prediction=model.predict(x_test)
r2_test=metrics.r2_score(y_test,x_test_prediction)
print('R square value of test data',r2_test)