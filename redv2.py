import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score
import os
import joblib # Necesario para guardar/cargar el preprocesador

# Constantes para la Predicción en Tiempo Real
NUMERIC_FEATURES_DEMO = ['lotSize', 'age', 'livingArea', 'landValue', 'pctCollege']
CATEGORICAL_FEATURES_DEMO = ['fuel', 'heating', 'sewer', 'waterfront', 'centralAir']
FUEL_OPTIONS = ['oil', 'gas', 'electric']
HEATING_OPTIONS = ['hot air', 'hot water/steam', 'electric']
SEWER_OPTIONS = ['public/commercial', 'septic', 'none']
WATERFRONT_OPTIONS = ['No', 'Yes'] # Usaremos Checkbutton para binario
CENTRALAIR_OPTIONS = ['No', 'Yes'] # Usaremos Checkbutton para binario
NEWCONSTRUCTION_DEFAULT = 'No' # Fijo para simplificar el demo
BEDROOMS_DEFAULT = 3
FIREPLACES_DEFAULT = 1
BATHROOMS_DEFAULT = 2
ROOMS_DEFAULT = 7


# ----------------------------------------------------------------------
# I. Mejoras en la Lógica (DataAnalyzer Class) 💾
# ----------------------------------------------------------------------

class DataAnalyzer:
    """Clase que maneja la lógica de análisis (preprocesamiento, entrenamiento y evaluación)."""
    
    def __init__(self):
        self.data = None
        self.analysis_performed = False
        self.preprocessor = None
        self.model = None

    def load_data_from_file(self, filepath):
        """Carga datos desde un archivo CSV y realiza la limpieza inicial."""
        try:
            # Cargar el CSV y quitar la columna 'Unnamed: 0' si existe
            df = pd.read_csv(filepath).drop(columns=['Unnamed: 0'], errors='ignore')
            
            # Validación mínima: asegurar que la columna 'price' existe para el target
            if 'price' not in df.columns:
                messagebox.showerror("Error de Data", 
                                     "El archivo debe contener la columna 'price'.")
                return False
            
            self.data = df
            self.analysis_performed = False
            return True
            
        except FileNotFoundError:
            return False
        except Exception as e:
            messagebox.showerror("Error de Carga", f"No se pudo cargar el archivo: {e}")
            return False

    def get_preprocessor(self):
        """Define y devuelve el ColumnTransformer (preprocesador)."""
        # Columnas numéricas (todas)
        numeric_features = ['lotSize', 'age', 'landValue', 'livingArea', 'pctCollege', 
                            'bedrooms', 'fireplaces', 'bathrooms', 'rooms']
        # Columnas categóricas (todas)
        categorical_features = ['fuel', 'heating', 'sewer', 'waterfront', 
                                'newConstruction', 'centralAir']

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numeric_features),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
            ],
            remainder='drop' 
        )
        return preprocessor

    def analyze_and_train_model(self, epochs, mae_threshold):
        """
        Ejecuta el preprocesamiento, entrena la Red Neuronal y evalúa.
        Acepta 'epochs' y 'mae_threshold' como argumentos.
        """
        if self.data is None:
            raise ValueError("No hay datos cargados para el análisis.")
            
        # 1. Definir X y y
        X = self.data.drop('price', axis=1)
        y = self.data['price']

        # 2. Dividir datos
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # 3. Preprocesar datos
        self.preprocessor = self.get_preprocessor()
        X_train_processed = self.preprocessor.fit_transform(X_train)
        X_test_processed = self.preprocessor.transform(X_test)
        
        input_dim = X_train_processed.shape[1]

        # 4. Definir y Compilar el Modelo
        self.model = Sequential([
            # Se usa Input() en la primera capa para evitar el UserWarning de Keras
            Input(shape=(input_dim,)), 
            Dense(128, activation='relu', name='hidden_layer_1'),
            Dense(64, activation='relu', name='hidden_layer_2'),
            Dense(32, activation='relu', name='hidden_layer_3'),
            Dense(1, activation='linear', name='output_layer')
        ])
        self.model.compile(optimizer='adam', loss='mse', metrics=['mae']) 

        # 5. Entrenar el Modelo
        self.model.fit(
            X_train_processed,
            y_train,
            epochs=epochs, # Usar el valor dinámico
            batch_size=32,
            validation_split=0.2, 
            verbose=0
        )

        # 6. Evaluar el Modelo
        loss, mae = self.model.evaluate(X_test_processed, y_test, verbose=0)
        
        # 7. Calcular Métrica R²
        y_pred = self.model.predict(X_test_processed, verbose=0)
        r2 = r2_score(y_test, y_pred) # Coeficiente de Determinación
        
        # 8. Generar Calificación y Reporte
        is_good = mae < mae_threshold # Usar el umbral dinámico
        
        reporte = f"--- REPORTE DETALLADO DEL MODELO DE RED NEURONAL ---\n\n"
        
        reporte += f"CONFIGURACIÓN DEL ENTRENAMIENTO:\n"
        reporte += f"  - Épocas utilizadas: {epochs}\n"
        reporte += f"  - Umbral MAE (Calificación): ${mae_threshold:,.2f} USD\n"
        reporte += f"---------------------------------------------------\n\n"
        
        reporte += f"MÉTRICAS DE EVALUACIÓN (Conjunto de Prueba):\n"
        reporte += f"  - Loss (MSE): {loss:,.2f}\n"
        reporte += f"  - MAE (Error Absoluto Medio): {mae:,.2f} USD\n"
        reporte += f"  - R² (Coeficiente de Determinación): {r2:.4f}\n" # Incluimos R²
        reporte += f"---------------------------------------------------\n\n"
        
        reporte += f"RESULTADO DE CALIFICACIÓN: {'BUENA' if is_good else 'MALA'} (R²: {r2:.4f})\n\n"
        
        reporte += f"EXPLICACIÓN DETALLADA:\n"
        reporte += f"El modelo fue evaluado en {len(X_test)} registros.\n"
        reporte += f"El MAE indica un error promedio de ${mae:,.2f}.\n"
        reporte += f"El R² de {r2:.4f} significa que el modelo explica el {r2*100:.2f}% de la varianza del precio.\n"
        
        if is_good:
            recomendacion = "RECOMENDACIÓN: El modelo es robusto. Proceda a guardarlo y utilícelo para predicciones."
        else:
            recomendacion = "RECOMENDACIÓN: El error es alto. Intente optimizar hiperparámetros o revisar la data."
            
        reporte += f"\n\n{recomendacion}"
        
        self.analysis_performed = True
        
        return {
            "is_good": is_good,
            "reporte": reporte,
            "mae": mae,
            "r2": r2
        }

    def save_model(self, filepath_base):
        """Guarda el modelo de Keras (HDF5) y el preprocesador (joblib)."""
        if self.model is None or self.preprocessor is None:
            raise ValueError("El modelo o preprocesador no ha sido entrenado/cargado.")
        
        # Guardar el modelo de Keras
        model_path = f"{filepath_base}_model.keras"
        self.model.save(model_path)
        
        # Guardar el preprocesador de Scikit-learn
        preprocessor_path = f"{filepath_base}_preprocessor.joblib"
        joblib.dump(self.preprocessor, preprocessor_path)
        
        return model_path, preprocessor_path

    def load_model(self, filepath_base):
        """Carga el modelo de Keras y el preprocesador."""
        model_path = f"{filepath_base}_model.keras"
        preprocessor_path = f"{filepath_base}_preprocessor.joblib"
        
        if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
            raise FileNotFoundError("No se encontraron los archivos del modelo o preprocesador en la ruta.")
            
        # Cargar el modelo
        self.model = tf.keras.models.load_model(model_path)
        # Cargar el preprocesador
        self.preprocessor = joblib.load(preprocessor_path)
        self.analysis_performed = True
        
        return True

    def predict_new_data(self, features):
        """Realiza una predicción con features en formato diccionario."""
        if not self.analysis_performed or self.model is None or self.preprocessor is None:
            raise ValueError("El modelo debe ser entrenado o cargado primero.")
            
        # 1. Convertir el diccionario de features a DataFrame (requerido por ColumnTransformer)
        new_data_df = pd.DataFrame([features])
        
        # 2. Transformar los datos con el preprocesador entrenado
        # Las columnas deben estar en el mismo orden que se usaron para entrenar
        column_order = ['lotSize', 'age', 'landValue', 'livingArea', 'pctCollege', 'bedrooms', 
                        'fireplaces', 'bathrooms', 'rooms', 'fuel', 'heating', 'sewer', 
                        'waterfront', 'newConstruction', 'centralAir']
        
        new_data_df = new_data_df[column_order]
        
        processed_features = self.preprocessor.transform(new_data_df)
        
        # 3. Realizar la predicción
        prediction = self.model.predict(processed_features, verbose=0)
        
        return prediction[0][0]


# ----------------------------------------------------------------------
# II. Mejoras en la Interfaz Gráfica (App Class) 💡
# ----------------------------------------------------------------------

class App(tk.Tk):
    """Clase principal de la aplicación de escritorio."""
    
    def __init__(self, data_analyzer):
        super().__init__()
        self.data_analyzer = data_analyzer
        
        self.title("Análisis de Precios de Vivienda (TensorFlow/Keras)")
        self.geometry("850x850") # Aumentar tamaño para nuevos paneles
        
        # Configurar estilo moderno (ttk)
        self.style = ttk.Style(self)
        self.style.theme_use('clam') # Un tema más moderno
        self.style.configure('TFrame', background='#e8e8e8')
        self.style.configure('Green.TLabel', background='#4CAF50', foreground='white', font=('Helvetica', 16, 'bold'))
        self.style.configure('Red.TLabel', background='#F44336', foreground='white', font=('Helvetica', 16, 'bold'))
        self.style.configure('TButton', font=('Helvetica', 10, 'bold'))
        self.style.configure('Title.TLabel', font=('Helvetica', 12, 'bold'), background='#e8e8e8')
        
        # Variables de control
        self.data_status_var = tk.StringVar(value="Data Actual: Ninguna cargada.")
        self.epochs_var = tk.StringVar(value="100")
        self.mae_threshold_var = tk.StringVar(value="50000")
        self.prediction_result_var = tk.StringVar(value="Esperando predicción...")
        
        # Variables de entrada para la predicción
        self.pred_vars = {
            'lotSize': tk.StringVar(value="0.5"), 'age': tk.StringVar(value="10"), 
            'livingArea': tk.StringVar(value="2000"), 'landValue': tk.StringVar(value="50000"),
            'pctCollege': tk.StringVar(value="70.0"), 
            'fuel': tk.StringVar(value=FUEL_OPTIONS[1]), 'heating': tk.StringVar(value=HEATING_OPTIONS[0]),
            'sewer': tk.StringVar(value=SEWER_OPTIONS[0]), 
            'waterfront': tk.BooleanVar(value=False), # False = No
            'centralAir': tk.BooleanVar(value=True), # True = Yes
            'newConstruction': tk.StringVar(value=NEWCONSTRUCTION_DEFAULT), # Fijo para demo
            'bedrooms': tk.StringVar(value=str(BEDROOMS_DEFAULT)), 
            'fireplaces': tk.StringVar(value=str(FIREPLACES_DEFAULT)), 
            'bathrooms': tk.StringVar(value=str(BATHROOMS_DEFAULT)), 
            'rooms': tk.StringVar(value=str(ROOMS_DEFAULT))
        }
        
        self._create_widgets()
        self._initial_load()

    def _create_widgets(self):
        """Crea y posiciona todos los widgets en la ventana."""
        
        main_frame = ttk.Frame(self, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # ------------------------------------------------------------------
        # A. Sección de Control y Persistencia (Superior)
        # ------------------------------------------------------------------
        control_frame = ttk.Frame(main_frame, padding="5", relief=tk.RIDGE)
        control_frame.pack(side=tk.TOP, fill=tk.X, pady=5)
        
        # Botones de Carga/Análisis/Persistencia
        action_frame = ttk.Frame(control_frame)
        action_frame.pack(side=tk.LEFT, padx=10)
        
        ttk.Label(action_frame, textvariable=self.data_status_var, font=('Helvetica', 10)).pack(side=tk.TOP, anchor=tk.W)
        
        btn_load = ttk.Button(action_frame, text="➕ Cargar Data", command=self._load_data, style='TButton')
        btn_load.pack(side=tk.LEFT, padx=5, pady=5)
        
        btn_analyze = ttk.Button(action_frame, text="📊 Entrenar RN y Evaluar", command=self._run_analysis, style='TButton')
        btn_analyze.pack(side=tk.LEFT, padx=5, pady=5)
        
        btn_save = ttk.Button(action_frame, text="💾 Guardar Modelo", command=self._save_model_gui, style='TButton')
        btn_save.pack(side=tk.LEFT, padx=5, pady=5)
        
        btn_load_model = ttk.Button(action_frame, text="📤 Cargar Modelo Pre-entrenado", command=self._load_model_gui, style='TButton')
        btn_load_model.pack(side=tk.LEFT, padx=5, pady=5)

        # Panel de Hiperparámetros y Umbral
        param_frame = ttk.Frame(control_frame, relief=tk.SUNKEN, padding="5")
        param_frame.pack(side=tk.RIGHT, padx=10, fill=tk.Y)
        
        ttk.Label(param_frame, text="Configuración:", style='Title.TLabel').grid(row=0, columnspan=2, pady=(0, 5))
        
        ttk.Label(param_frame, text="Épocas:").grid(row=1, column=0, sticky=tk.W, padx=5)
        ttk.Entry(param_frame, textvariable=self.epochs_var, width=10).grid(row=1, column=1, padx=5)
        
        ttk.Label(param_frame, text="Umbral MAE ($):").grid(row=2, column=0, sticky=tk.W, padx=5)
        ttk.Entry(param_frame, textvariable=self.mae_threshold_var, width=10).grid(row=2, column=1, padx=5)

        # --- Separador ---
        ttk.Separator(main_frame, orient='horizontal').pack(fill='x', pady=5)
        
        # ------------------------------------------------------------------
        # Área de Resultados/Detalles (Medio)
        # ------------------------------------------------------------------
        results_area_frame = ttk.Frame(main_frame)
        results_area_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        qualification_frame = ttk.Frame(results_area_frame)
        qualification_frame.pack(side=tk.TOP, fill=tk.X, pady=5)
        
        ttk.Label(qualification_frame, text="Calificación del Modelo (MAE < Umbral):", style='Title.TLabel').pack(side=tk.LEFT)
        
        self.qualification_label = ttk.Label(qualification_frame, text="SIN ANÁLISIS", 
                                             font=('Helvetica', 16, 'bold'), 
                                             background='gray', foreground='white', padding=5)
        self.qualification_label.pack(side=tk.LEFT, padx=15)
        
        ttk.Label(results_area_frame, text="Reporte Detallado (Entrenamiento y Evaluación):", style='Title.TLabel').pack(side=tk.TOP, anchor=tk.W, pady=(5, 2))
        
        self.report_text = scrolledtext.ScrolledText(results_area_frame, wrap=tk.WORD, 
                                                     font=('Consolas', 10), height=15,
                                                     padx=5, pady=5, bd=1, relief=tk.SUNKEN)
        self.report_text.pack(side=tk.TOP, fill=tk.X, pady=(0, 10))

        # --- Separador ---
        ttk.Separator(main_frame, orient='horizontal').pack(fill='x', pady=5)

        # ------------------------------------------------------------------
        # B. Sección de Predicción en Tiempo Real (Nueva) ✨
        # ------------------------------------------------------------------
        prediction_frame = ttk.LabelFrame(main_frame, text="✨ Predicción en Tiempo Real (Ingrese Características de Casa Nueva)", padding="10")
        prediction_frame.pack(side=tk.BOTTOM, fill=tk.X)

        input_frame = ttk.Frame(prediction_frame)
        input_frame.pack(fill=tk.X, pady=5)

        # Campos de Entrada (Grid Layout)
        ttk.Label(input_frame, text="Numéricas:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Label(input_frame, text="lotSize:").grid(row=1, column=0, sticky=tk.W)
        ttk.Entry(input_frame, textvariable=self.pred_vars['lotSize'], width=10).grid(row=1, column=1, padx=5)
        
        ttk.Label(input_frame, text="age:").grid(row=2, column=0, sticky=tk.W)
        ttk.Entry(input_frame, textvariable=self.pred_vars['age'], width=10).grid(row=2, column=1, padx=5)
        
        ttk.Label(input_frame, text="livingArea:").grid(row=3, column=0, sticky=tk.W)
        ttk.Entry(input_frame, textvariable=self.pred_vars['livingArea'], width=10).grid(row=3, column=1, padx=5)
        
        ttk.Label(input_frame, text="landValue:").grid(row=4, column=0, sticky=tk.W)
        ttk.Entry(input_frame, textvariable=self.pred_vars['landValue'], width=10).grid(row=4, column=1, padx=5)

        # Columna 2: Más numéricas y ComboBox (Categóricas)
        ttk.Label(input_frame, text="Categorías:").grid(row=0, column=2, sticky=tk.W, pady=5, padx=(20, 0))
        
        ttk.Label(input_frame, text="pctCollege:").grid(row=1, column=2, sticky=tk.W, padx=(20, 0))
        ttk.Entry(input_frame, textvariable=self.pred_vars['pctCollege'], width=10).grid(row=1, column=3, padx=5)

        ttk.Label(input_frame, text="fuel:").grid(row=2, column=2, sticky=tk.W, padx=(20, 0))
        ttk.Combobox(input_frame, textvariable=self.pred_vars['fuel'], values=FUEL_OPTIONS, state="readonly", width=15).grid(row=2, column=3, padx=5)
        
        ttk.Label(input_frame, text="heating:").grid(row=3, column=2, sticky=tk.W, padx=(20, 0))
        ttk.Combobox(input_frame, textvariable=self.pred_vars['heating'], values=HEATING_OPTIONS, state="readonly", width=15).grid(row=3, column=3, padx=5)

        # Columna 3: Más categóricas y fijos (simplificados)
        ttk.Label(input_frame, text="Binarias/Fijas:").grid(row=0, column=4, sticky=tk.W, pady=5, padx=(20, 0))
        
        ttk.Label(input_frame, text="sewer:").grid(row=1, column=4, sticky=tk.W, padx=(20, 0))
        ttk.Combobox(input_frame, textvariable=self.pred_vars['sewer'], values=SEWER_OPTIONS, state="readonly", width=15).grid(row=1, column=5, padx=5)

        ttk.Checkbutton(input_frame, text="waterfront (Sí/No)", variable=self.pred_vars['waterfront'], 
                        onvalue=True, offvalue=False).grid(row=2, column=4, columnspan=2, sticky=tk.W, padx=(20, 0))
                        
        ttk.Checkbutton(input_frame, text="centralAir (Sí/No)", variable=self.pred_vars['centralAir'], 
                        onvalue=True, offvalue=False).grid(row=3, column=4, columnspan=2, sticky=tk.W, padx=(20, 0))
                        
        # Etiqueta para las variables fijas (para que el usuario sepa que son necesarias)
        ttk.Label(input_frame, text=f"Fijas (Req. por RN): Rooms={ROOMS_DEFAULT}, Beds={BEDROOMS_DEFAULT}, Baths={BATHROOMS_DEFAULT}, Fireplaces={FIREPLACES_DEFAULT}, NewConst={NEWCONSTRUCTION_DEFAULT}", 
                  font=('Helvetica', 8)).grid(row=4, column=0, columnspan=6, sticky=tk.W, pady=5)


        # Resultado y Botón de Predicción
        predict_btn_frame = ttk.Frame(prediction_frame)
        predict_btn_frame.pack(fill=tk.X, pady=10)
        
        btn_predict = ttk.Button(predict_btn_frame, text="💲 Predecir Precio", command=self._predict_price_gui, 
                                 style='TButton', width=20)
        btn_predict.pack(side=tk.LEFT, padx=10)
        
        self.prediction_label = ttk.Label(predict_btn_frame, textvariable=self.prediction_result_var, 
                                          font=('Helvetica', 14, 'bold'), 
                                          foreground='#007BFF', padding=5, relief=tk.SUNKEN)
        self.prediction_label.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)


    # --- Métodos de Acción de la GUI ---
    
    def _initial_load(self):
        """Intenta cargar el archivo por defecto 'SaratogaHouses.csv' al iniciar."""
        default_file = 'SaratogaHouses.csv'
        if os.path.exists(default_file):
             if self.data_analyzer.load_data_from_file(default_file):
                num_records = len(self.data_analyzer.data)
                self.data_status_var.set(f"Data Actual: {default_file} ({num_records} registros)")
                self.report_text.delete(1.0, tk.END)
                self.report_text.insert(tk.END, f"✅ Archivo '{default_file}' cargado automáticamente. Listo para entrenar la RN.")
        else:
            self.report_text.delete(1.0, tk.END)
            self.report_text.insert(tk.END, f"*** ARCHIVO NO ENCONTRADO ***\n\nEl archivo '{default_file}' no está en el directorio actual.")

    def _load_data(self):
        """Maneja la carga de datos desde un archivo seleccionado."""
        filepath = filedialog.askopenfilename(
            defaultextension=".csv",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")]
        )
        
        if filepath:
            filename = os.path.basename(filepath)
            
            if self.data_analyzer.load_data_from_file(filepath):
                num_records = len(self.data_analyzer.data)
                self.data_status_var.set(f"Data Actual: {filename} ({num_records} registros)")
                self.report_text.delete(1.0, tk.END)
                self.report_text.insert(tk.END, f"✅ Archivo '{filename}' cargado con éxito. Listo para entrenar la RN.")
                self.qualification_label.config(text="SIN ANÁLISIS", background='gray', foreground='white')

    def _run_analysis(self):
        """Ejecuta el análisis y entrenamiento real del modelo, leyendo hiperparámetros."""
        
        if self.data_analyzer.data is None:
            messagebox.showerror("Error", "Debe cargar un archivo de datos antes de realizar el análisis.")
            return

        try:
            epochs = int(self.epochs_var.get())
            mae_threshold = float(self.mae_threshold_var.get())
        except ValueError:
            messagebox.showerror("Error de Configuración", "Las Épocas y el Umbral MAE deben ser valores numéricos válidos.")
            return

        self.report_text.delete(1.0, tk.END)
        self.report_text.insert(tk.END, f"⏳ Iniciando entrenamiento (Épocas: {epochs})... Esto puede tardar unos segundos.\n\n")
        self.update_idletasks()
        
        try:
            results = self.data_analyzer.analyze_and_train_model(epochs, mae_threshold)
        except Exception as e:
            messagebox.showerror("Error de Ejecución", f"Ocurrió un error grave durante el entrenamiento: {e}")
            self.report_text.insert(tk.END, f"\n❌ ERROR: {e}")
            return
            
        # Actualizar Reporte y Calificación
        self.report_text.delete(1.0, tk.END)
        self.report_text.insert(tk.END, results["reporte"])
        
        if results["is_good"]:
            self.qualification_label.config(text=f"✅ BUENA (R²: {results['r2']:.4f})", 
                                           background='#4CAF50', foreground='white')
        else:
            self.qualification_label.config(text=f"❌ MALA (R²: {results['r2']:.4f})", 
                                           background='#F44336', foreground='white')
        
        messagebox.showinfo("Análisis Completo", f"Entrenamiento finalizado. MAE: ${results['mae']:,.2f} USD.")

    def _save_model_gui(self):
        """Maneja el guardado del modelo desde la GUI."""
        if not self.data_analyzer.analysis_performed:
            messagebox.showerror("Error", "Debe entrenar un modelo primero.")
            return

        filepath_base = filedialog.asksaveasfilename(
            defaultextension=".keras",
            filetypes=[("Archivos de Modelo", "*.keras")],
            initialfile="NN_Model"
        )
        
        if filepath_base:
            # Asegurar que no termine en .keras para la base de nombres
            if filepath_base.endswith(".keras"):
                 filepath_base = filepath_base[:-6] 
                 
            try:
                model_path, preprocessor_path = self.data_analyzer.save_model(filepath_base)
                messagebox.showinfo("Guardado Exitoso", 
                                    f"Modelo guardado en:\n{model_path}\nPreprocesador en:\n{preprocessor_path}")
            except Exception as e:
                messagebox.showerror("Error al Guardar", f"No se pudo guardar el modelo/preprocesador: {e}")

    def _load_model_gui(self):
        """Maneja la carga del modelo desde la GUI."""
        filepath_base = filedialog.askopenfilename(
            defaultextension=".keras",
            filetypes=[("Archivos de Modelo Keras", "*.keras")]
        )
        
        if filepath_base:
            # Eliminar el sufijo "_model.keras" o ".keras" para obtener la base
            if filepath_base.endswith("_model.keras"):
                filepath_base = filepath_base[:-11]
            elif filepath_base.endswith(".keras"):
                filepath_base = filepath_base[:-6]

            try:
                self.data_analyzer.load_model(filepath_base)
                self.qualification_label.config(text="MODELO CARGADO", background='#007BFF', foreground='white')
                self.report_text.delete(1.0, tk.END)
                self.report_text.insert(tk.END, f"✅ Modelo y Preprocesador cargados con éxito desde la base: {filepath_base}. Listo para predicción.")
                messagebox.showinfo("Carga Exitosa", "Modelo y Preprocesador listos para usar.")
            except Exception as e:
                messagebox.showerror("Error al Cargar", f"No se pudo cargar el modelo o el preprocesador: {e}")

    def _predict_price_gui(self):
        """Recoge los datos de entrada de la GUI y llama al método de predicción."""
        if not self.data_analyzer.analysis_performed:
            messagebox.showerror("Error", "Entrene o cargue un modelo primero para poder predecir.")
            self.prediction_result_var.set("ERROR: Modelo no disponible.")
            return

        try:
            # 1. Recoger features de la GUI y convertir tipos
            features = {
                'lotSize': float(self.pred_vars['lotSize'].get()), 
                'age': int(self.pred_vars['age'].get()), 
                'livingArea': int(self.pred_vars['livingArea'].get()),
                'landValue': float(self.pred_vars['landValue'].get()),
                'pctCollege': float(self.pred_vars['pctCollege'].get()),
                
                # Fijas y simplificadas (No se piden Entrys para todas en el prompt)
                'bedrooms': BEDROOMS_DEFAULT,
                'fireplaces': FIREPLACES_DEFAULT,
                'bathrooms': BATHROOMS_DEFAULT,
                'rooms': ROOMS_DEFAULT,
                'newConstruction': NEWCONSTRUCTION_DEFAULT,
                
                # Categóricas (ComboBox y Checkbutton)
                'fuel': self.pred_vars['fuel'].get(), 
                'heating': self.pred_vars['heating'].get(),
                'sewer': self.pred_vars['sewer'].get(),
                'waterfront': 'Yes' if self.pred_vars['waterfront'].get() else 'No',
                'centralAir': 'Yes' if self.pred_vars['centralAir'].get() else 'No'
            }
            
            # 2. Realizar la predicción
            predicted_price = self.data_analyzer.predict_new_data(features)
            
            # 3. Mostrar el resultado
            self.prediction_result_var.set(f"Precio Estimado: ${predicted_price:,.2f} USD")
            self.report_text.insert(tk.END, f"\n\n--- Predicción en Tiempo Real ---\nPredicción: ${predicted_price:,.2f} USD")

        except ValueError as e:
            messagebox.showerror("Error de Entrada", f"Asegúrese de que todos los campos numéricos sean válidos. Error: {e}")
            self.prediction_result_var.set("ERROR: Revisar entradas.")
        except Exception as e:
            messagebox.showerror("Error de Predicción", f"Error inesperado al predecir: {e}")
            self.prediction_result_var.set("ERROR de predicción.")


# ----------------------------------------------------------------------
# 3. Ejecución Principal
# ----------------------------------------------------------------------

if __name__ == "__main__":
    # Inicializar la lógica de análisis
    analyzer = DataAnalyzer()
    
    # Crear e iniciar la aplicación GUI
    app = App(analyzer)
    app.mainloop()