#importamos metricas de Regressión
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
#importar de sklearn los modelos de regressión
# Modelos lineales
from sklearn.linear_model import LinearRegression, Lasso, Ridge

# Árboles y bosques
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Vecinos más cercanos
from sklearn.neighbors import KNeighborsRegressor
df = pd.read_csv('/content/precios_casa.csv')
# Cargar los datos desde el archivo CSV (asegúrate de que el archivo esté en la misma carpeta)
import pandas as pd
df = pd.read_csv('precios_casa.csv')
#DEFINIR X , DEFINIR Y (PRICE)
X = df.drop(['Price',], axis=1)
y = df['Price']
# Ahora puedes dividir tus datos en conjuntos de entrenamiento y prueba (recomendado)
# Aunque tu código anterior sugiere que quizás ya lo hayas hecho,
# es un paso crucial antes de ajustar el modelo.
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) # Ajusta test_size y random_state según sea necesario
# Definir modelos que hemos importado
modelos = {
    'LinearRegression': LinearRegression(),
    'Lasso': Lasso(),
    'Ridge': Ridge(),
    'DecisionTree': DecisionTreeRegressor(),
    'RandomForest': RandomForestRegressor(),
    'KNN': KNeighborsRegressor()
}
#  Entrenar y evaluar modelos
resultados = {}

for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    resultados[nombre] = {
        'modelo': modelo,
        'MSE': mse,
        'MAE': mae,
        'R2': r2
    }

#  Seleccionar el mejor modelo (mayor R²)
mejor_modelo_nombre = max(resultados, key=lambda k: resultados[k]['R2'])
mejor_modelo = resultados[mejor_modelo_nombre]['modelo']


print(f"✅ Mejor modelo: {mejor_modelo_nombre}")
print(f"R²: {resultados[mejor_modelo_nombre]['R2']:.4f}")

# Guardar el mejor modelo entrenado
import joblib
joblib.dump(mejor_modelo, "mejor_modelo.pkl")
import joblib
joblib.dump(mejor_modelo, "mejor_modelo.pkl")