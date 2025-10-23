import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# 1. Cargar la data
try:
    # Si la columna 'Unnamed: 0' existe, la quitamos al cargar el CSV
    data = pd.read_csv('SaratogaHouses.csv').drop(columns=['Unnamed: 0'], errors='ignore')
    print("Datos cargados correctamente.")
    print(f"Número total de casas (filas) cargadas: {len(data)}") 
    print("Primeras 5 filas para vista previa:")
    print(data.head())
except FileNotFoundError:
    print("Error: Asegúrate de que el archivo 'SaratogaHouses.csv' esté en el mismo directorio.")
    exit() # Salir si no se puede cargar el archivo

# 2. Preprocesamiento de datos

# Definir la variable objetivo (y) y las características (X)
X = data.drop('price', axis=1)
y = data['price']

# Columnas numéricas (se escalarán con StandardScaler)
numeric_features = ['lotSize', 'age', 'landValue', 'livingArea', 'pctCollege', 'bedrooms', 'fireplaces', 'bathrooms', 'rooms']
# Columnas categóricas (se codificarán con OneHotEncoder)
categorical_features = ['fuel', 'heating', 'sewer', 'waterfront', 'newConstruction', 'centralAir']

# Creamos el preprocesador
preprocessor = ColumnTransformer(
    transformers=[
        # Aplicamos escalado a las características numéricas
        ('num', StandardScaler(), numeric_features),
        # Aplicamos One-Hot Encoding a las características categóricas
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ],
    remainder='drop' # Quita cualquier otra columna que no hayamos listado
)

# Dividir la data en conjuntos de entrenamiento y prueba (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ajustar (aprender) y transformar los datos de entrenamiento
X_train_processed = preprocessor.fit_transform(X_train)
# Solo transformar los datos de prueba (usando los parámetros aprendidos del entrenamiento)
X_test_processed = preprocessor.transform(X_test)

# Obtener la dimensión de entrada para el modelo de Keras
input_dim = X_train_processed.shape[1]
print(f"\nDimensión de entrada de la Red Neuronal (número de características): {input_dim}")

# 3. Definir el Modelo de Red Neuronal (Modelo de Regresión)
model = Sequential([
    # Capa de entrada/oculta 1
    Dense(128, input_dim=input_dim, activation='relu', name='hidden_layer_1'),
    # Capa oculta 2
    Dense(64, activation='relu', name='hidden_layer_2'),
    # Capa oculta 3
    Dense(32, activation='relu', name='hidden_layer_3'),
    # Capa de salida: 1 neurona con activación 'linear' para problemas de regresión
    Dense(1, activation='linear', name='output_layer')
])

# 4. Compilar el Modelo
# Optimizador 'adam', función de pérdida 'mse' (Error Cuadrático Medio) para regresión
model.compile(optimizer='adam', loss='mse', metrics=['mae']) 
print("\nModelo compilado con éxito.")
model.summary()

# 5. Entrenar el Modelo
print("\nIniciando entrenamiento...")
history = model.fit(
    X_train_processed,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2, # Usar 20% del entrenamiento para validación
    verbose=0 # No mostrar la barra de progreso
)
print("Entrenamiento finalizado.")

# 6. Evaluar el Modelo
loss, mae = model.evaluate(X_test_processed, y_test, verbose=0)
print(f"\n--- Evaluación en el Conjunto de Prueba ---")
print(f"Loss (MSE - Error Cuadrático Medio): {loss:,.2f}")
print(f"MAE (Error Absoluto Medio): {mae:,.2f} USD") # El MAE es más interpretable que el MSE

# 7. Hacer una Predicción (Ejemplo)
ejemplo_casa = pd.DataFrame({
    'lotSize': [0.5], 'age': [10], 'landValue': [50000], 'livingArea': [2000], 
    'pctCollege': [70.0], 'bedrooms': [4], 'fireplaces': [2], 'bathrooms': [3], 
    'rooms': [8], 'fuel': ['gas'], 'heating': ['hot air'], 
    'sewer': ['public/commercial'], 'waterfront': ['No'], 
    'newConstruction': ['No'], 'centralAir': ['Yes']
})

# ❗ Importante: Preprocesar la nueva entrada usando el mismo preprocesador ajustado
ejemplo_casa_processed = preprocessor.transform(ejemplo_casa)

prediccion = model.predict(ejemplo_casa_processed, verbose=0)
print(f"\nPredicción para la casa de ejemplo:")
print(f"Características de la casa:\n{ejemplo_casa.iloc[0].to_dict()}")
print(f"Precio estimado: ${prediccion[0][0]:,.2f}")
