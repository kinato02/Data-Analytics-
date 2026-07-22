import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

df=pd.read_csv('data/titanic.csv')

print(df.info())
print(df.describe(include='all'))

df['Age']=df['Age'].fillna(df['Age'].median())
df['Embarked']=df['Embarked'].fillna(df['Embarked'].mode()[0])

plt.figure()
sns.histplot(df['Age'],kde=True)
plt.savefig('reports/visualizations/age_distribution.png')
plt.close()

plt.figure()
sns.boxplot(x=df['Fare'])
plt.savefig('reports/visualizations/fare_outliers.png')
plt.close()

plt.figure()
sns.heatmap(df.corr(numeric_only=True),annot=True,cmap='coolwarm')
plt.savefig('reports/visualizations/correlation_heatmap.png')
plt.close()

z=abs(stats.zscore(df['Fare']))
outliers=df[z>3]

with open('reports/EDA_Report.txt','w') as f:
    f.write('EDA Report\n')
    f.write(f'Rows: {len(df)}\n')
    f.write(f'Outliers: {len(outliers)}\n')
print('EDA Complete')
