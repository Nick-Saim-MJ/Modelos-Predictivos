# Predicción de Precios de Viviendas - Saratoga Houses

Este proyecto implementa una red neuronal para predecir precios de viviendas utilizando el dataset **SaratogaHouses**. El modelo está construido con **TensorFlow/Keras** e incluye preprocesamiento de datos con **scikit-learn**.

## 📁 Archivos del Proyecto

| Archivo | Descripción |
|---------|-------------|
| `red.py` | Script base del modelo de red neuronal |
| `redv2.py` - `redv6.py` | Versiones iterativas del modelo con mejoras |
| `NN_Model_model.keras` | Modelo de red neuronal entrenado y guardado |
| `NN_Model_preprocessor.joblib` | Preprocesador ajustado (escaladores y codificadores) |
| `SaratogaHouses.csv` | Dataset de viviendas en Saratoga |

## 🚀 Características del Modelo

### Arquitectura de la Red Neuronal
- **Capa de entrada**: 128 neuronas con activación ReLU
- **Capa oculta 2**: 64 neuronas con activación ReLU
- **Capa oculta 3**: 32 neuronas con activación ReLU
- **Capa de salida**: 1 neurona con activación lineal (regresión)

### Preprocesamiento
- **Características numéricas** (escalado con StandardScaler):
  - `lotSize`, `age`, `landValue`, `livingArea`, `pctCollege`, `bedrooms`, `fireplaces`, `bathrooms`, `rooms`
  
- **Características categóricas** (One-Hot Encoding):
  - `fuel`, `heating`, `sewer`, `waterfront`, `newConstruction`, `centralAir`

### Configuración de Entrenamiento
- **Optimizador**: Adam
- **Función de pérdida**: MSE (Error Cuadrático Medio)
- **Métrica**: MAE (Error Absoluto Medio)
- **Epochs**: 100
- **Batch size**: 32
- **Validación**: 20% del conjunto de entrenamiento

## 📋 Requisitos

```bash
pip install pandas numpy tensorflow scikit-learn joblib
```

## 🔧 Uso

### Ejecutar el script principal
```bash
python red.py
```

### Cargar modelo preentrenado
```python
import tensorflow as tf
import joblib
import pandas as pd

# Cargar modelo y preprocesador
model = tf.keras.models.load_model('NN_Model_model.keras')
preprocessor = joblib.load('NN_Model_preprocessor.joblib')

# Preparar datos de ejemplo
ejemplo_casa = pd.DataFrame({
    'lotSize': [0.5], 'age': [10], 'landValue': [50000], 'livingArea': [2000],
    'pctCollege': [70.0], 'bedrooms': [4], 'fireplaces': [2], 'bathrooms': [3],
    'rooms': [8], 'fuel': ['gas'], 'heating': ['hot air'],
    'sewer': ['public/commercial'], 'waterfront': ['No'],
    'newConstruction': ['No'], 'centralAir': ['Yes']
})

# Preprocesar y predecir
ejemplo_processed = preprocessor.transform(ejemplo_casa)
prediccion = model.predict(ejemplo_processed, verbose=0)
print(f"Precio estimado: ${prediccion[0][0]:,.2f}")
```

## 📊 Dataset

El dataset **SaratogaHouses** contiene información de viviendas con las siguientes columnas:

- **Variables numéricas**: tamaño del lote, antigüedad, valor del terreno, área habitable, porcentaje de población universitaria, habitaciones, chimeneas, baños, total de cuartos
- **Variables categóricas**: tipo de combustible, calefacción, alcantarillado, frente al agua, construcción nueva, aire central
- **Variable objetivo**: `price` (precio de la vivienda)

## 📈 Métricas de Evaluación

El modelo se evalúa utilizando:
- **MSE (Mean Squared Error)**: Penaliza errores grandes
- **MAE (Mean Absolute Error)**: Interpretable en dólares USD

## 🔄 Versiones

Las diferentes versiones (`redv2.py` a `redv6.py`) representan iteraciones del modelo con posibles mejoras en:
- Arquitectura de la red
- Hiperparámetros
- Preprocesamiento
- Técnicas de regularización

## 👨‍💻 Autor

Proyecto de machine learning para predicción de precios de viviendas.

## 📄 Licencia

Este proyecto es de uso educativo y experimental.
