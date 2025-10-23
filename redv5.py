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
import joblib 
import matplotlib # CORRECCIÓN: Importación del módulo base
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg 
import threading # Necesario para proceso de entrenamiento no bloqueante

# Matplotlib backend para que funcione bien con Tkinter
matplotlib.use('TkAgg')

# Constantes y Valores por Defecto
NUMERIC_FEATURES_DEMO = ['lotSize', 'age', 'livingArea', 'landValue', 'pctCollege']
CATEGORICAL_FEATURES_DEMO = ['fuel', 'heating', 'sewer', 'waterfront', 'centralAir']
FUEL_OPTIONS = ['oil', 'gas', 'electric']
HEATING_OPTIONS = ['hot air', 'hot water/steam', 'electric']
SEWER_OPTIONS = ['public/commercial', 'septic', 'none']
WATERFRONT_OPTIONS = ['No', 'Yes'] 
CENTRALAIR_OPTIONS = ['No', 'Yes'] 
# Estos son valores por defecto que se usarán si no se cambian en la GUI
NEWCONSTRUCTION_DEFAULT = 'No' 
BEDROOMS_DEFAULT = 3
FIREPLACES_DEFAULT = 1
BATHROOMS_DEFAULT = 2
ROOMS_DEFAULT = 7


# ----------------------------------------------------------------------
# A. Componentes para la Visualización en Tiempo Real 📈
# ----------------------------------------------------------------------

class TfKerasCallback(tf.keras.callbacks.Callback):
    """Callback personalizado para capturar métricas y enviarlas a la GUI."""
    def __init__(self, app_root, plotter, report_text):
        super().__init__()
        self.app_root = app_root # Referencia a la ventana principal de Tkinter
        self.plotter = plotter
        self.report_text = report_text
        self.epoch_count = 0
        
    def on_train_begin(self, logs=None):
        self.plotter.reset()
        self.epoch_count = 0
        # Programar la actualización en el hilo de la GUI
        self.app_root.after(0, lambda: self._update_gui_text("📢 ENTRENAMIENTO INICIADO...\n"))

    def on_epoch_end(self, epoch, logs=None):
        val_loss = logs.get('val_loss')
        val_mae = logs.get('val_mae')
        
        self.epoch_count += 1
        report_line = f" Época {self.epoch_count:03d} | Val_Loss: {val_loss:,.2f} | Val_MAE: {val_mae:,.2f} USD\n"
        
        # Programar la actualización en el hilo de la GUI para evitar bloqueo
        self.app_root.after(0, lambda: self._update_gui_live(self.epoch_count, val_mae, report_line))

    def _update_gui_text(self, text):
        """Actualiza el ScrolledText de manera segura."""
        self.report_text.insert(tk.END, text)
        self.report_text.yview(tk.END)

    def _update_gui_live(self, epoch, val_mae, report_line):
        """Actualiza el texto y el gráfico de manera segura."""
        self.report_text.insert(tk.END, report_line)
        self.report_text.yview(tk.END) 
        self.plotter.update_data(epoch, val_mae)
        

class GraphPlotter:
    """Clase que maneja la lógica de dibujo del gráfico MAE de validación."""
    def __init__(self, canvas_frame):
        self.canvas_frame = canvas_frame
        self.epochs = []
        self.val_maes = []
        
        # Configuración de la figura para que sea responsiva
        self.fig, self.ax = plt.subplots(figsize=(7, 4))
        self.fig.patch.set_facecolor('#f7f7f7') 
        self.ax.set_facecolor('#ffffff') 
        self.ax.grid(True, linestyle='--', alpha=0.7)
        self.line, = self.ax.plot([], [], 'r-o', label='MAE de Validación', markersize=3)
        self.ax.set_title('Progreso del MAE de Validación (En Vivo)', fontsize=10)
        self.ax.set_xlabel('Época', fontsize=8)
        self.ax.set_ylabel('MAE de Validación ($)', fontsize=8)
        self.ax.tick_params(axis='both', which='major', labelsize=7)
        self.ax.legend(loc='upper right', fontsize=8)
        
        # Configurar el widget para expandirse
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.canvas_frame)
        self.widget = self.canvas.get_tk_widget()
        self.widget.pack(fill=tk.BOTH, expand=True)

    def reset(self):
        """Reinicia los datos y el gráfico para un nuevo entrenamiento."""
        self.epochs = []
        self.val_maes = []
        self.ax.clear()
        self.ax.set_title('Progreso del MAE de Validación (En Vivo)', fontsize=10)
        self.ax.set_xlabel('Época', fontsize=8)
        self.ax.set_ylabel('MAE de Validación ($)', fontsize=8)
        self.ax.grid(True, linestyle='--', alpha=0.7)
        self.line, = self.ax.plot([], [], 'r-o', label='MAE de Validación', markersize=3)
        self.ax.tick_params(axis='both', which='major', labelsize=7)
        self.ax.legend(loc='upper right', fontsize=8)

    def update_data(self, epoch, val_mae):
        """Añade un nuevo punto de datos y redibuja el gráfico."""
        self.epochs.append(epoch)
        self.val_maes.append(val_mae)

        self.line.set_data(self.epochs, self.val_maes)

        self.ax.relim()
        self.ax.autoscale_view()
        
        # Usamos draw_idle para que sea más eficiente en Tkinter
        self.canvas.draw_idle()


# ----------------------------------------------------------------------
# I. Lógica (DataAnalyzer Class) 💾
# ----------------------------------------------------------------------

class DataAnalyzer:
    """Clase que maneja la lógica de análisis (preprocesamiento, entrenamiento y evaluación)."""
    
    def __init__(self):
        self.data = None
        self.analysis_performed = False
        self.preprocessor = None
        self.model = None
        self.data_size = 0

    def load_data_from_file(self, filepath):
        """Carga datos desde un archivo CSV y realiza la limpieza inicial."""
        try:
            df = pd.read_csv(filepath).drop(columns=['Unnamed: 0'], errors='ignore')
            
            if 'price' not in df.columns:
                messagebox.showerror("Error de Data", 
                                     "El archivo debe contener la columna 'price'.")
                return False
            
            self.data = df.dropna() # Se usa dropna() para un manejo simple de nulos
            self.analysis_performed = False
            self.data_size = len(self.data)
            
            if self.data_size == 0:
                 messagebox.showerror("Error de Data", 
                                     "El archivo cargado no contiene registros válidos después de la limpieza.")
                 return False
                 
            return True
            
        except FileNotFoundError:
            return False
        except Exception as e:
            messagebox.showerror("Error de Carga", f"No se pudo cargar el archivo: {e}")
            return False

    def get_preprocessor(self):
        numeric_features = ['lotSize', 'age', 'landValue', 'livingArea', 'pctCollege', 
                            'bedrooms', 'fireplaces', 'bathrooms', 'rooms']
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

    def analyze_and_train_model(self, epochs, mae_threshold, callback, status_callback): 
        """
        Ejecuta el preprocesamiento, entrena la Red Neuronal y evalúa.
        status_callback es una función de la GUI para manejar los resultados finales.
        """
        try:
            if self.data is None:
                raise ValueError("No hay datos cargados para el análisis.")
                
            # Uso de TODA la data cargada para X e Y
            X_full = self.data.drop('price', axis=1)
            y_full = self.data['price']

            # 1. Dividir datos (80% Entrenamiento/Validación y 20% Prueba para la evaluación final)
            X_train_val, X_test, y_train_val, y_test = train_test_split(X_full, y_full, test_size=0.2, random_state=42)

            # 2. Preprocesar datos
            self.preprocessor = self.get_preprocessor()
            X_train_val_processed = self.preprocessor.fit_transform(X_train_val)
            X_test_processed = self.preprocessor.transform(X_test)
            
            input_dim = X_train_val_processed.shape[1]

            # 3. Definir y Compilar el Modelo
            self.model = Sequential([
                Input(shape=(input_dim,)), 
                Dense(128, activation='relu', name='hidden_layer_1'),
                Dense(64, activation='relu', name='hidden_layer_2'),
                Dense(32, activation='relu', name='hidden_layer_3'),
                Dense(1, activation='linear', name='output_layer')
            ])
            self.model.compile(optimizer='adam', loss='mse', metrics=['mae']) 

            # 4. Entrenar el Modelo (Training happens in the separate thread)
            self.model.fit(
                X_train_val_processed,
                y_train_val,
                epochs=epochs,
                batch_size=32,
                validation_split=0.25, # Usar 25% de X_train_val (20% del total) para validación
                verbose=0,
                callbacks=[callback] 
            )

            # 5. Evaluar el Modelo
            loss, mae = self.model.evaluate(X_test_processed, y_test, verbose=0)
            y_pred = self.model.predict(X_test_processed, verbose=0)
            r2 = r2_score(y_test, y_pred) 
            
            is_good = mae < mae_threshold 
            
            reporte = f"--- REPORTE DETALLADO DEL MODELO DE RED NEURONAL ---\n\n"
            reporte += f"DATA UTILIZADA: {self.data_size} registros totales (80% Entrenamiento/Validación)\n\n"
            reporte += f"CONFIGURACIÓN DEL ENTRENAMIENTO:\n"
            reporte += f"  - Épocas utilizadas: {epochs}\n"
            reporte += f"  - Umbral MAE (Calificación): ${mae_threshold:,.2f} USD\n"
            reporte += f"---------------------------------------------------\n\n"
            
            reporte += f"MÉTRICAS DE EVALUACIÓN (Conjunto de Prueba):\n"
            reporte += f"  - Loss (MSE): {loss:,.2f}\n"
            reporte += f"  - MAE (Error Absoluto Medio): {mae:,.2f} USD\n"
            reporte += f"  - R² (Coeficiente de Determinación): {r2:.4f}\n" 
            reporte += f"---------------------------------------------------\n\n"
            
            reporte += f"RESULTADO DE CALIFICACIÓN: {'BUENA' if is_good else 'MALA'} (R²: {r2:.4f})\n\n"
            
            if is_good:
                recomendacion = "RECOMENDACIÓN: El modelo es robusto. Proceda a guardarlo y utilícelo para predicciones."
            else:
                recomendacion = "RECOMENDACIÓN: El error es alto. Intente optimizar hiperparámetros o revisar la data."
                
            reporte += f"\n\n{recomendacion}"
            
            self.analysis_performed = True
            
            results = {
                "is_good": is_good,
                "reporte": reporte,
                "mae": mae,
                "r2": r2
            }
            # Llamar al callback de la GUI para manejar los resultados finales
            status_callback(results)

        except Exception as e:
            # Llamar al callback de la GUI para manejar errores
            status_callback({"error": f"Ocurrió un error grave durante el entrenamiento: {e}"})

    def save_model(self, filepath_base):
        """Guarda el modelo de Keras (HDF5) y el preprocesador (joblib)."""
        if self.model is None or self.preprocessor is None:
            raise ValueError("El modelo o preprocesador no ha sido entrenado/cargado.")
        
        model_path = f"{filepath_base}_model.keras"
        self.model.save(model_path)
        
        preprocessor_path = f"{filepath_base}_preprocessor.joblib"
        joblib.dump(self.preprocessor, preprocessor_path)
        
        return model_path, preprocessor_path

    def load_model(self, filepath_base):
        """Carga el modelo de Keras y el preprocesador."""
        model_path = f"{filepath_base}_model.keras"
        preprocessor_path = f"{filepath_base}_preprocessor.joblib"
        
        if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
            raise FileNotFoundError("No se encontraron los archivos del modelo o preprocesador en la ruta.")
            
        self.model = tf.keras.models.load_model(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        self.analysis_performed = True
        
        return True

    def predict_new_data(self, features):
        """Realiza una predicción con features en formato diccionario."""
        if not self.analysis_performed or self.model is None or self.preprocessor is None:
            raise ValueError("El modelo debe ser entrenado o cargado primero.")
            
        new_data_df = pd.DataFrame([features])
        
        # El orden de las columnas debe coincidir con el preprocesador
        column_order = ['lotSize', 'age', 'landValue', 'livingArea', 'pctCollege', 'bedrooms', 
                        'fireplaces', 'bathrooms', 'rooms', 'fuel', 'heating', 'sewer', 
                        'waterfront', 'newConstruction', 'centralAir']
        
        new_data_df = new_data_df[column_order]
        
        processed_features = self.preprocessor.transform(new_data_df)
        
        prediction = self.model.predict(processed_features, verbose=0)
        
        return prediction[0][0]


# ----------------------------------------------------------------------
# II. Interfaz Gráfica (App Class) 🎨
# ----------------------------------------------------------------------

class App(tk.Tk):
    """Clase principal de la aplicación de escritorio."""
    
    def __init__(self, data_analyzer):
        super().__init__()
        self.data_analyzer = data_analyzer
        
        self.title("Análisis de Precios de Vivienda (TensorFlow/Keras)")
        self.geometry("850x700") 
        self.resizable(True, True) 
        
        self.style = ttk.Style(self)
        self.style.theme_use('clam') 
        self.style.configure('TFrame', background='#f7f7f7')
        self.style.configure('TLabel', background='#f7f7f7')
        self.style.configure('Title.TLabel', font=('Helvetica', 12, 'bold'), foreground='#333333', background='#e8e8e8')
        self.style.configure('Big.TLabel', font=('Helvetica', 16, 'bold'))
        self.style.configure('Green.TLabel', background='#4CAF50', foreground='white', font=('Helvetica', 16, 'bold'))
        self.style.configure('Red.TLabel', background='#F44336', foreground='white', font=('Helvetica', 16, 'bold'))
        self.style.configure('Blue.TLabel', background='#007BFF', foreground='white', font=('Helvetica', 16, 'bold'))
        self.style.configure('TButton', font=('Helvetica', 10, 'bold'), foreground='#333333', background='#cccccc')
        self.style.map('TButton', background=[('active', '#bbbbbb')])
        
        # Variables de control
        self.data_status_var = tk.StringVar(value="Data Actual: Ninguna cargada.")
        self.epochs_var = tk.StringVar(value="100")
        self.mae_threshold_var = tk.StringVar(value="50000")
        self.prediction_result_var = tk.StringVar(value="Esperando predicción...")
        
        # Variables para la PREDICCIÓN EN VIVO
        self.pred_vars = {
            'lotSize': tk.StringVar(value="0.5"), 'age': tk.StringVar(value="10"), 
            'livingArea': tk.StringVar(value="2000"), 'landValue': tk.StringVar(value="50000"),
            'pctCollege': tk.StringVar(value="70.0"), 
            
            # Variables categóricas y de conteo con valores por defecto
            'fuel': tk.StringVar(value=FUEL_OPTIONS[1]), 'heating': tk.StringVar(value=HEATING_OPTIONS[0]),
            'sewer': tk.StringVar(value=SEWER_OPTIONS[0]), 
            
            # Booleanos
            'waterfront': tk.BooleanVar(value=False), 
            'centralAir': tk.BooleanVar(value=True), 
            
            # Conteo y Construcción
            'newConstruction': tk.StringVar(value=NEWCONSTRUCTION_DEFAULT), # Usaremos StringVar para el Checkbox Yes/No
            'bedrooms': tk.StringVar(value=str(BEDROOMS_DEFAULT)), 
            'fireplaces': tk.StringVar(value=str(FIREPLACES_DEFAULT)), 
            'bathrooms': tk.StringVar(value=str(BATHROOMS_DEFAULT)), 
            'rooms': tk.StringVar(value=str(ROOMS_DEFAULT))
        }
        
        self.plotter = None
        self.graph_frame = None
        self.is_training = False # Bandera para evitar múltiples entrenamientos
        
        self._create_widgets()
        self._initial_load()

    def _create_widgets(self):
        """Crea y posiciona todos los widgets en la ventana."""
        
        main_frame = ttk.Frame(self, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # ------------------------------------------------------------------
        # Notebook (Pestañas)
        # ------------------------------------------------------------------
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(pady=10, padx=10, expand=True, fill="both")
        
        tab_control = ttk.Frame(self.notebook, padding="10")
        tab_report = ttk.Frame(self.notebook, padding="10")
        tab_graph = ttk.Frame(self.notebook, padding="10") 
        tab_predict = ttk.Frame(self.notebook, padding="10")

        self.notebook.add(tab_control, text='🛠️ Control y Entrenamiento')
        self.notebook.add(tab_graph, text='📉 Gráfico en Vivo') 
        self.notebook.add(tab_report, text='📊 Reporte y Evaluación')
        self.notebook.add(tab_predict, text='✨ Predicción en Vivo')

        # ------------------------------------------------------------------
        # PESTAÑA 1: Control y Entrenamiento
        # ------------------------------------------------------------------
        
        control_frame = ttk.LabelFrame(tab_control, text="Carga de Datos y Acciones", padding="10")
        control_frame.pack(side=tk.TOP, fill=tk.X, pady=10)
        
        status_label = ttk.Label(control_frame, textvariable=self.data_status_var, 
                                 font=('Helvetica', 10, 'italic'), foreground='#007BFF')
        status_label.pack(side=tk.TOP, anchor=tk.W, pady=(0, 5))
        
        action_frame = ttk.Frame(control_frame)
        action_frame.pack(side=tk.TOP, pady=5)
        
        btn_load = ttk.Button(action_frame, text="➕ Cargar Data CSV", command=self._load_data, style='TButton')
        btn_load.pack(side=tk.LEFT, padx=5, pady=5)
        
        self.btn_analyze = ttk.Button(action_frame, text="🚀 Entrenar RN y Evaluar", command=self._run_analysis_threaded, style='TButton')
        self.btn_analyze.pack(side=tk.LEFT, padx=5, pady=5)
        
        btn_save = ttk.Button(action_frame, text="💾 Guardar Modelo", command=self._save_model_gui, style='TButton')
        btn_save.pack(side=tk.LEFT, padx=5, pady=5)
        
        btn_load_model = ttk.Button(action_frame, text="📤 Cargar Modelo Pre-entrenado", command=self._load_model_gui, style='TButton')
        btn_load_model.pack(side=tk.LEFT, padx=5, pady=5)

        param_frame = ttk.LabelFrame(tab_control, text="Configuración del Entrenamiento", padding="10")
        param_frame.pack(side=tk.TOP, fill=tk.X, pady=10)
        
        ttk.Label(param_frame, text="Épocas (Epochs):").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        ttk.Entry(param_frame, textvariable=self.epochs_var, width=15).grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(param_frame, text="Umbral MAE ($):").grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        ttk.Entry(param_frame, textvariable=self.mae_threshold_var, width=15).grid(row=1, column=1, padx=5, pady=5)
        
        ttk.Label(param_frame, text="(Para calificación Buena/Mala)").grid(row=1, column=2, sticky=tk.W, padx=5, pady=5)
        
        # ------------------------------------------------------------------
        # PESTAÑA 2: Gráfico en Vivo (Responsivo)
        # ------------------------------------------------------------------
        
        self.graph_frame = ttk.Frame(tab_graph, padding="10")
        self.graph_frame.pack(fill=tk.BOTH, expand=True) 
        
        self.plotter = GraphPlotter(self.graph_frame)

        # ------------------------------------------------------------------
        # PESTAÑA 3: Reporte y Evaluación
        # ------------------------------------------------------------------
        
        qualification_frame = ttk.Frame(tab_report, padding="10")
        qualification_frame.pack(side=tk.TOP, fill=tk.X, pady=5)
        
        ttk.Label(qualification_frame, text="Calificación del Modelo (MAE < Umbral):", style='Title.TLabel').pack(side=tk.LEFT)
        
        self.qualification_label = ttk.Label(qualification_frame, text="SIN ANÁLISIS", 
                                             style='Blue.TLabel', padding=8)
        self.qualification_label.pack(side=tk.LEFT, padx=15)
        
        ttk.Label(tab_report, text="Reporte Detallado (Incluye Progreso Época por Época):", style='Title.TLabel').pack(side=tk.TOP, anchor=tk.W, pady=(10, 2))
        
        self.report_text = scrolledtext.ScrolledText(tab_report, wrap=tk.WORD, 
                                                     font=('Consolas', 10), height=30,
                                                     padx=10, pady=10, bd=1, relief=tk.SUNKEN)
        self.report_text.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(0, 10)) 
        
        # ------------------------------------------------------------------
        # PESTAÑA 4: Predicción en Tiempo Real (WIDGETS COMPLETOS)
        # ------------------------------------------------------------------
        
        prediction_frame = ttk.Frame(tab_predict, padding="10")
        prediction_frame.pack(fill=tk.BOTH, expand=True)

        input_frame = ttk.LabelFrame(prediction_frame, text="Características de la Propiedad", padding="10")
        input_frame.pack(fill=tk.X, pady=10, padx=10)
        
        # --- Grid Layout para las entradas ---
        
        # Inputs Numéricos/Continuos (Columna 0 y 1)
        input_map = {
            'lotSize': ("Tamaño del Terreno (Acres):", 0, 'Numérico'),
            'age': ("Antigüedad de la Casa (Años):", 1, 'Entero'),
            'livingArea': ("Área Habitable (SqFt):", 2, 'Entero'),
            'landValue': ("Valor del Terreno ($):", 3, 'Numérico'),
            'pctCollege': ("% Univ. (0-100):", 4, 'Numérico'),
            'bedrooms': ("Dormitorios:", 5, 'Entero'),
            'fireplaces': ("Chimeneas:", 6, 'Entero'),
            'bathrooms': ("Baños:", 7, 'Entero'),
            'rooms': ("Total de Habitaciones:", 8, 'Entero'),
        }

        for key, (label_text, row, type_text) in input_map.items():
            ttk.Label(input_frame, text=label_text).grid(row=row, column=0, sticky=tk.W, padx=5, pady=2)
            ttk.Entry(input_frame, textvariable=self.pred_vars[key], width=15).grid(row=row, column=1, padx=5, pady=2)
            ttk.Label(input_frame, text=f"({type_text})", foreground='gray').grid(row=row, column=2, sticky=tk.W, padx=5, pady=2)

        # Separador para Categóricos (Columna 3 y 4)
        ttk.Separator(input_frame, orient='vertical').grid(row=0, column=3, rowspan=9, sticky="ns", padx=10)
        
        # Inputs Categóricos (Dropdowns y Checkbuttons)
        
        # Combobox: Fuel
        ttk.Label(input_frame, text="1. Combustible (Fuel):").grid(row=0, column=4, sticky=tk.W, padx=5, pady=2)
        fuel_combo = ttk.Combobox(input_frame, textvariable=self.pred_vars['fuel'], values=FUEL_OPTIONS, state="readonly", width=13)
        fuel_combo.grid(row=0, column=5, padx=5, pady=2)

        # Combobox: Heating
        ttk.Label(input_frame, text="2. Calefacción (Heating):").grid(row=1, column=4, sticky=tk.W, padx=5, pady=2)
        heating_combo = ttk.Combobox(input_frame, textvariable=self.pred_vars['heating'], values=HEATING_OPTIONS, state="readonly", width=13)
        heating_combo.grid(row=1, column=5, padx=5, pady=2)

        # Combobox: Sewer
        ttk.Label(input_frame, text="3. Alcantarillado (Sewer):").grid(row=2, column=4, sticky=tk.W, padx=5, pady=2)
        sewer_combo = ttk.Combobox(input_frame, textvariable=self.pred_vars['sewer'], values=SEWER_OPTIONS, state="readonly", width=13)
        sewer_combo.grid(row=2, column=5, padx=5, pady=2)
        
        # Checkbuttons (Booleans)
        
        # Waterfront
        ttk.Label(input_frame, text="4. Frente al Agua:").grid(row=4, column=4, sticky=tk.W, padx=5, pady=2)
        ttk.Checkbutton(input_frame, text="Sí", variable=self.pred_vars['waterfront']).grid(row=4, column=5, sticky=tk.W, padx=5, pady=2)

        # Central Air
        ttk.Label(input_frame, text="5. Aire Central:").grid(row=5, column=4, sticky=tk.W, padx=5, pady=2)
        ttk.Checkbutton(input_frame, text="Sí", variable=self.pred_vars['centralAir']).grid(row=5, column=5, sticky=tk.W, padx=5, pady=2)
        
        # New Construction (Usando Checkbutton con Yes/No en StringVar)
        ttk.Label(input_frame, text="6. Nueva Construcción:").grid(row=6, column=4, sticky=tk.W, padx=5, pady=2)
        ttk.Checkbutton(input_frame, text="Sí", variable=self.pred_vars['newConstruction'], onvalue='Yes', offvalue='No').grid(row=6, column=5, sticky=tk.W, padx=5, pady=2)


        # Resultado y Botón de Predicción 
        predict_output_frame = ttk.LabelFrame(prediction_frame, text="Resultado de la Predicción", padding="10")
        predict_output_frame.pack(fill=tk.X, pady=20)
        
        btn_predict = ttk.Button(predict_output_frame, text="💲 CALCULAR PRECIO ESTIMADO", command=self._predict_price_gui, 
                                 style='TButton', width=30)
        btn_predict.pack(side=tk.TOP, pady=10)
        
        self.prediction_label = ttk.Label(predict_output_frame, textvariable=self.prediction_result_var, 
                                         style='Big.TLabel', 
                                         foreground='#28A745', padding=10, relief=tk.FLAT)
        self.prediction_label.pack(side=tk.TOP, fill=tk.X, expand=True, pady=(5, 0))


    # --- Métodos de Acción de la GUI ---
    
    def _run_analysis_threaded(self):
        """Inicia el entrenamiento en un hilo separado (no bloqueante)."""
        if self.is_training:
            messagebox.showinfo("Entrenamiento en Curso", "Ya hay un proceso de entrenamiento activo. Espere a que termine.")
            return
            
        if self.data_analyzer.data is None:
            messagebox.showerror("Error", "Debe cargar un archivo de datos antes de realizar el análisis.")
            return

        try:
            epochs = int(self.epochs_var.get())
            mae_threshold = float(self.mae_threshold_var.get())
        except ValueError:
            messagebox.showerror("Error de Configuración", "Las Épocas y el Umbral MAE deben ser valores numéricos válidos.")
            return
            
        # 1. Preparar la GUI y deshabilitar el botón
        self.is_training = True
        self.btn_analyze.config(state=tk.DISABLED)
        self.report_text.delete(1.0, tk.END)
        self.report_text.insert(tk.END, f"⏳ Iniciando entrenamiento (Épocas: {epochs})... La GUI no se congelará.\n")
        self.notebook.select(1) # Cambiar a la pestaña de gráfico
        self.update_idletasks()
        
        # 2. Inicializar el Callback
        keras_callback = TfKerasCallback(self, self.plotter, self.report_text)
        
        # 3. Iniciar el entrenamiento en un hilo
        training_thread = threading.Thread(
            target=self.data_analyzer.analyze_and_train_model,
            args=(epochs, mae_threshold, keras_callback, self._handle_training_completion) # Se pasa la función de manejo
        )
        training_thread.start()

    def _handle_training_completion(self, results):
        """Maneja los resultados o errores del entrenamiento una vez que el hilo ha terminado."""
        
        # Programar la actualización en el hilo principal de la GUI
        self.after(0, lambda: self._process_final_results(results))

    def _process_final_results(self, results):
        """Procesa y muestra los resultados finales en la GUI."""
        
        # Habilitar el botón de nuevo
        self.is_training = False
        self.btn_analyze.config(state=tk.NORMAL)
        
        if "error" in results:
            self.report_text.insert(tk.END, f"\n\n❌ ERROR EN EL ENTRENAMIENTO:\n{results['error']}")
            messagebox.showerror("Error de Ejecución", results['error'])
            self.qualification_label.config(text="ERROR", style='Red.TLabel')
            return

        # Actualizar Reporte y Calificación
        self.report_text.insert(tk.END, "\n\n✅ ENTRENAMIENTO FINALIZADO.\n")
        self.report_text.insert(tk.END, results["reporte"])
        
        if results["is_good"]:
            self.qualification_label.config(text=f"✅ BUENA (R²: {results['r2']:.4f})", 
                                             style='Green.TLabel')
        else:
            self.qualification_label.config(text=f"❌ MALA (R²: {results['r2']:.4f})", 
                                             style='Red.TLabel')
        
        messagebox.showinfo("Análisis Completo", f"Entrenamiento finalizado. MAE: ${results['mae']:,.2f} USD.")

    def _initial_load(self):
        default_file = 'SaratogaHouses.csv'
        if os.path.exists(default_file):
             if self.data_analyzer.load_data_from_file(default_file):
                 num_records = len(self.data_analyzer.data)
                 self.data_status_var.set(f"Data Actual: {default_file} ({num_records} registros - ¡Toda la data!)")
                 self.report_text.delete(1.0, tk.END)
                 self.report_text.insert(tk.END, f"✅ Archivo '{default_file}' cargado automáticamente. Listo para entrenar la RN.")
        else:
            self.report_text.delete(1.0, tk.END)
            self.report_text.insert(tk.END, f"*** ARCHIVO NO ENCONTRADO ***\n\nEl archivo '{default_file}' no está en el directorio actual. Use '➕ Cargar Data CSV'.")

    def _load_data(self):
        filepath = filedialog.askopenfilename(
            defaultextension=".csv",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")]
        )
        
        if filepath:
            filename = os.path.basename(filepath)
            
            if self.data_analyzer.load_data_from_file(filepath):
                num_records = len(self.data_analyzer.data)
                self.data_status_var.set(f"Data Actual: {filename} ({num_records} registros - ¡Toda la data!)")
                self.report_text.delete(1.0, tk.END)
                self.report_text.insert(tk.END, f"✅ Archivo '{filename}' cargado con éxito. Listo para entrenar la RN.")
                self.qualification_label.config(text="SIN ANÁLISIS", style='Blue.TLabel')

    def _save_model_gui(self):
        if not self.data_analyzer.analysis_performed:
            messagebox.showerror("Error", "Debe entrenar un modelo primero.")
            return

        filepath_base = filedialog.asksaveasfilename(
            defaultextension=".keras",
            filetypes=[("Archivos de Modelo", "*.keras")],
            initialfile="NN_Model"
        )
        
        if filepath_base:
            if filepath_base.endswith(".keras"):
                 filepath_base = filepath_base[:-6] 
                 
            try:
                model_path, preprocessor_path = self.data_analyzer.save_model(filepath_base)
                messagebox.showinfo("Guardado Exitoso", 
                                     f"Modelo guardado en:\n{model_path}\nPreprocesador en:\n{preprocessor_path}")
            except Exception as e:
                messagebox.showerror("Error al Guardar", f"No se pudo guardar el modelo/preprocesador: {e}")

    def _load_model_gui(self):
        filepath_base = filedialog.askopenfilename(
            defaultextension=".keras",
            filetypes=[("Archivos de Modelo Keras", "*.keras")]
        )
        
        if filepath_base:
            if filepath_base.endswith("_model.keras"):
                filepath_base = filepath_base[:-11]
            elif filepath_base.endswith(".keras"):
                filepath_base = filepath_base[:-6]

            try:
                self.data_analyzer.load_model(filepath_base)
                self.qualification_label.config(text="MODELO CARGADO", style='Blue.TLabel')
                self.report_text.delete(1.0, tk.END)
                self.report_text.insert(tk.END, f"✅ Modelo y Preprocesador cargados con éxito desde la base: {filepath_base}. Listo para predicción.")
                messagebox.showinfo("Carga Exitosa", "Modelo y Preprocesador listos para usar.")
            except Exception as e:
                messagebox.showerror("Error al Cargar", f"No se pudo cargar el modelo o el preprocesador: {e}")

    def _predict_price_gui(self):
        if not self.data_analyzer.analysis_performed:
            messagebox.showerror("Error", "Entrene o cargue un modelo primero para poder predecir.")
            self.prediction_result_var.set("ERROR: Modelo no disponible.")
            return

        try:
            # Recolección de características desde las variables de la GUI
            features = {
                'lotSize': float(self.pred_vars['lotSize'].get()), 
                'age': int(self.pred_vars['age'].get()), 
                'livingArea': int(self.pred_vars['livingArea'].get()),
                'landValue': float(self.pred_vars['landValue'].get()),
                'pctCollege': float(self.pred_vars['pctCollege'].get()),
                
                'bedrooms': int(self.pred_vars['bedrooms'].get()),
                'fireplaces': int(self.pred_vars['fireplaces'].get()),
                'bathrooms': int(self.pred_vars['bathrooms'].get()),
                'rooms': int(self.pred_vars['rooms'].get()),
                'newConstruction': self.pred_vars['newConstruction'].get(),
                
                'fuel': self.pred_vars['fuel'].get(), 
                'heating': self.pred_vars['heating'].get(),
                'sewer': self.pred_vars['sewer'].get(),
                
                # Checkbuttons BooleanVar -> String ('Yes'/'No')
                'waterfront': 'Yes' if self.pred_vars['waterfront'].get() else 'No',
                'centralAir': 'Yes' if self.pred_vars['centralAir'].get() else 'No'
            }
            
            predicted_price = self.data_analyzer.predict_new_data(features)
            
            self.prediction_result_var.set(f"Precio Estimado: ${predicted_price:,.2f} USD")
            self.report_text.insert(tk.END, f"\n\n--- Predicción en Tiempo Real ---\nPredicción: ${predicted_price:,.2f} USD")

        except ValueError as e:
            messagebox.showerror("Error de Entrada", f"Asegúrese de que todos los campos numéricos sean válidos (ej. 'age', 'lotSize'). Error: {e}")
            self.prediction_result_var.set("ERROR: Revisar entradas.")
        except Exception as e:
            messagebox.showerror("Error de Predicción", f"Error inesperado al predecir: {e}")
            self.prediction_result_var.set("ERROR de predicción.")


# ----------------------------------------------------------------------
# 3. Ejecución Principal
# ----------------------------------------------------------------------

if __name__ == "__main__":
    analyzer = DataAnalyzer()
    
    # Crear e iniciar la aplicación GUI
    app = App(analyzer)
    app.mainloop()