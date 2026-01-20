import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

### Dosya oku

df = pd.read_csv('data_clean.csv')

### Bağımsız değişkenleri ve hedef değişkeni oluştur
X = df.drop('fiyat', axis = 1)
y = df['fiyat']


### Kategorik ve nümerik sütunları ayır
categorical_cols = ['ilce', 'mahalle', 'oda_sayisi', 'bulundugu_kat']
numerical_cols = ['metrekare']


### Dönüştürücüleri uygula
preprocessor = ColumnTransformer([('num', StandardScaler(), numerical_cols),
                                  ('cat', OneHotEncoder(handle_unknown='ignore'),categorical_cols)])



### Train test verisetlerini oluştur
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state = 80)


### Pipeline tanımla

pipeline = Pipeline([('preprocessor', preprocessor),
                     ('regressor', RandomForestRegressor())])

### Modeli eğit

pipeline.fit(X_train,y_train)

### Tahmin ediciyi oluştur

y_pred = pipeline.predict(X_test)

### Model Değerlendirme
mse = mean_squared_error(y_test,y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test,y_pred)
r2 = r2_score(y_test, y_pred)


print('--------'*10)
print(f'mse : {mse}')
print(f'rmse : {rmse}')
print(f'mae : {mae}')
print(f'r2 : {r2}')

### Tahmin Yap

ev = [{'ilce' : 'Şehitkamil',
       'mahalle' : 'İbrahimli',
       'oda_sayisi' : '4+1',
       'bulundugu_kat' : '6.Kat',
       'metrekare' : 300}]
ev1 = pd.DataFrame(ev)

print(pipeline.predict(ev1))