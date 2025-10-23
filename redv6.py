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
import matplotlib 
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg 
import threading 

# Matplotlib backend para que funcione bien con Tkinter
matplotlib.use('TkAgg')

# Constante de la variable objetivo (se definirá en la GUI)
TARGET_COLUMN = 'Precio' # Nombre por defecto

# ----------------------------------------------------------------------
# A. Componentes para la Visualización en Tiempo Real 📈 (Rehabilitados)
# ----------------------------------------------------------------------

class TfKerasCallback(tf.keras.callbacks.Callback):
    """Callback personalizado para capturar métricas y enviarlas a la GUI."""
    def __init__(self, app_root, plotter, report_text):
        super().__init__()
        self.app_root = app_root 
        self.plotter = plotter
        self.report_text = report_text
        self.epoch_count = 0
        
    def on_train_begin(self, logs=None):
        self.plotter.reset()
        self.epoch_count = 0
        self.app_root.after(0, lambda: self._update_gui_text("📢 ENTRENAMIENTO INICIADO...\n"))

    def on_epoch_end(self, epoch, logs=None):
        val_loss = logs.get('val_loss')
        val_mae = logs.get('val_mae')
        
        self.epoch_count += 1
        report_line = f" Época {self.epoch_count:03d} | Val_Loss: {val_loss:,.2f} | Val_MAE: {val_mae:,.2f} USD\n"
        
        self.app_root.after(0, lambda: self._update_gui_live(self.epoch_count, val_mae, report_line))

    def _update_gui_text(self, text):
        self.report_text.insert(tk.END, text)
        self.report_text.yview(tk.END)

    def _update_gui_live(self, epoch, val_mae, report_line):
        self.report_text.insert(tk.END, report_line)
        self.report_text.yview(tk.END) 
        self.plotter.update_data(epoch, val_mae)
        

class GraphPlotter:
    """Clase que maneja la lógica de dibujo del gráfico MAE de validación."""
    def __init__(self, canvas_frame):
        self.canvas_frame = canvas_frame
        self.epochs = []
        self.val_maes = []
        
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
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.canvas_frame)
        self.widget = self.canvas.get_tk_widget()
        self.widget.pack(fill=tk.BOTH, expand=True)

    def reset(self):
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
        self.epochs.append(epoch)
        self.val_maes.append(val_mae)

        self.line.set_data(self.epochs, self.val_maes)

        self.ax.relim()
        self.ax.autoscale_view()
        self.canvas.draw_idle()


# ----------------------------------------------------------------------
# I. Lógica (DataAnalyzer Class) - Ahora es flexible y entrenable 💾
# ----------------------------------------------------------------------

class DataAnalyzer:
    """Clase que maneja la lógica de análisis, entrenamiento y predicción."""
    
    def __init__(self):
        self.data = None
        self.analysis_performed = False
        self.preprocessor = None
        self.model = None
        self.data_size = 0
        self.numeric_features = []
        self.categorical_features = []
        self.target_column = TARGET_COLUMN # Se inicializa con el valor por defecto

    def load_data_from_file(self, filepath, target_col_name):
        """Carga datos desde un archivo CSV y realiza la limpieza inicial."""
        self.target_column = target_col_name
        try:
            df = pd.read_csv(filepath)
            
            if self.target_column not in df.columns:
                messagebox.showerror("Error de Data", 
                                     f"El archivo debe contener la columna objetivo '{self.target_column}'.")
                return False
            
            self.data = df.dropna()
            self.analysis_performed = False
            self.data_size = len(self.data)
            
            if self.data_size == 0:
                 messagebox.showerror("Error de Data", 
                                     "El archivo cargado no contiene registros válidos después de la limpieza.")
                 return False
            
            # *** Lógica de Inferencia de Características ***
            self._infer_features()
                 
            return True
            
        except FileNotFoundError:
            return False
        except Exception as e:
            messagebox.showerror("Error de Carga", f"No se pudo cargar el archivo: {e}")
            return False

    def _infer_features(self):
        """Clasifica dinámicamente las columnas en numéricas y categóricas."""
        # Se asegura de no incluir la columna objetivo en las features
        X = self.data.drop(self.target_column, axis=1, errors='ignore')
        
        # Identificar tipos (floats e ints como numéricas)
        numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
        
        # Identificar tipos (object y category como categóricas)
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        self.numeric_features = numeric_cols
        self.categorical_features = categorical_cols

    def get_preprocessor(self):
        """Crea el preprocesador usando las características inferidas."""
        
        numeric_features = self.numeric_features
        categorical_features = self.categorical_features

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numeric_features),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
            ],
            remainder='drop' 
        )
        return preprocessor

    def analyze_and_train_model(self, epochs, mae_threshold, callback, status_callback): 
        """Ejecuta el preprocesamiento, entrena la Red Neuronal y evalúa."""
        try:
            if self.data is None:
                raise ValueError("No hay datos cargados para el análisis.")
                
            X_full = self.data.drop(self.target_column, axis=1)
            y_full = self.data[self.target_column]

            X_train_val, X_test, y_train_val, y_test = train_test_split(X_full, y_full, test_size=0.2, random_state=42)

            self.preprocessor = self.get_preprocessor()
            X_train_val_processed = self.preprocessor.fit_transform(X_train_val)
            X_test_processed = self.preprocessor.transform(X_test)
            
            input_dim = X_train_val_processed.shape[1]

            # Definir y Compilar el Modelo
            self.model = Sequential([
                Input(shape=(input_dim,)), 
                Dense(128, activation='relu', name='hidden_layer_1'),
                Dense(64, activation='relu', name='hidden_layer_2'),
                Dense(32, activation='relu', name='hidden_layer_3'),
                Dense(1, activation='linear', name='output_layer')
            ])
            self.model.compile(optimizer='adam', loss='mse', metrics=['mae']) 

            # Entrenar el Modelo
            self.model.fit(
                X_train_val_processed,
                y_train_val,
                epochs=epochs,
                batch_size=32,
                validation_split=0.25, 
                verbose=0,
                callbacks=[callback] 
            )

            # Evaluar el Modelo
            loss, mae = self.model.evaluate(X_test_processed, y_test, verbose=0)
            y_pred = self.model.predict(X_test_processed, verbose=0)
            r2 = r2_score(y_test, y_pred) 
            
            is_good = mae < mae_threshold 
            
            # ... (Generación del reporte se mantiene igual) ...
            reporte = f"--- REPORTE DETALLADO DEL MODELO DE RED NEURONAL ---\n\n"
            reporte += f"VARIABLE OBJETIVO: {self.target_column}\n"
            reporte += f"DATA UTILIZADA: {self.data_size} registros totales (80% Entrenamiento/Validación)\n"
            reporte += f"CARACTERÍSTICAS NUMÉRICAS ({len(self.numeric_features)}): {', '.join(self.numeric_features)}\n"
            reporte += f"CARACTERÍSTICAS CATEGÓRICAS ({len(self.categorical_features)}): {', '.join(self.categorical_features)}\n\n"
            
            reporte += f"MÉTRICAS DE EVALUACIÓN (Conjunto de Prueba):\n"
            reporte += f"  - Loss (MSE): {loss:,.2f}\n"
            reporte += f"  - MAE (Error Absoluto Medio): {mae:,.2f} USD\n"
            reporte += f"  - R² (Coeficiente de Determinación): {r2:.4f}\n" 
            
            self.analysis_performed = True
            
            results = {
                "is_good": is_good,
                "reporte": reporte,
                "mae": mae,
                "r2": r2
            }
            status_callback(results)

        except Exception as e:
            status_callback({"error": f"Ocurrió un error grave durante el entrenamiento: {e}"})

    def save_model(self, filepath_base):
        """Guarda el modelo y el preprocesador. Incluye las características en el preprocesador."""
        if self.model is None or self.preprocessor is None:
            raise ValueError("El modelo o preprocesador no ha sido entrenado/cargado.")
        
        preprocessor_data = {
            'preprocessor': self.preprocessor,
            'numeric_features': self.numeric_features,
            'categorical_features': self.categorical_features,
            'target_column': self.target_column # Guardamos el nombre de la columna objetivo
        }
        
        model_path = f"{filepath_base}_model.keras"
        self.model.save(model_path)
        
        preprocessor_path = f"{filepath_base}_preprocessor.joblib"
        joblib.dump(preprocessor_data, preprocessor_path) 
        
        return model_path, preprocessor_path

    def load_model(self, filepath_base):
        """Carga el modelo y el preprocesador con sus características."""
        model_path = f"{filepath_base}_model.keras"
        preprocessor_path = f"{filepath_base}_preprocessor.joblib"
        
        if not os.path.exists(model_path) or not os.path.exists(preprocessor_path):
            raise FileNotFoundError("No se encontraron los archivos del modelo o preprocesador en la ruta.")
            
        self.model = tf.keras.models.load_model(model_path)
        
        preprocessor_data = joblib.load(preprocessor_path) 
        self.preprocessor = preprocessor_data['preprocessor']
        self.numeric_features = preprocessor_data['numeric_features']
        self.categorical_features = preprocessor_data['categorical_features']
        self.target_column = preprocessor_data.get('target_column', TARGET_COLUMN) # Carga el nombre del target
        
        self.analysis_performed = True
        
        return True

    def predict_new_data(self, features):
        """Realiza una predicción con features en formato diccionario."""
        if not self.analysis_performed or self.model is None or self.preprocessor is None:
            raise ValueError("El modelo debe ser entrenado o cargado primero.")
            
        all_features = self.numeric_features + self.categorical_features
        
        # Se rellena el diccionario con 0 o "" si falta alguna característica
        df_data = {col: [features.get(col, 0) if col in self.numeric_features else features.get(col, '')] 
                   for col in all_features}
        
        new_data_df = pd.DataFrame(df_data)
        
        # Ordenar las columnas según la definición del preprocesador
        new_data_df = new_data_df[all_features]
        
        processed_features = self.preprocessor.transform(new_data_df)
        
        prediction = self.model.predict(processed_features, verbose=0)
        
        return prediction[0][0]


# ----------------------------------------------------------------------
# II. Interfaz Gráfica (App Class) - MODIFICADA para flexibilidad y control
# ----------------------------------------------------------------------

class App(tk.Tk):
    
    def __init__(self, data_analyzer):
        super().__init__()
        self.data_analyzer = data_analyzer
        
        self.title("Análisis de Regresión con Red Neuronal Flexible")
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
        self.mae_threshold_var = tk.StringVar(value="5000") 
        self.prediction_result_var = tk.StringVar(value="Esperando predicción...")
        
        # NUEVA VARIABLE: Nombre de la columna objetivo
        self.target_column_var = tk.StringVar(value="Precio") 
        
        self.pred_vars = {} 
        self.plotter = None
        self.graph_frame = None
        self.is_training = False 
        
        self._create_widgets()
        self._initial_load()

    def _create_widgets(self):
        """Crea y posiciona todos los widgets en la ventana."""
        
        main_frame = ttk.Frame(self, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(pady=10, padx=10, expand=True, fill="both")
        
        self.tab_control = ttk.Frame(self.notebook, padding="10")
        self.tab_report = ttk.Frame(self.notebook, padding="10")
        self.tab_graph = ttk.Frame(self.notebook, padding="10") 
        self.tab_predict = ttk.Frame(self.notebook, padding="10")

        self.notebook.add(self.tab_control, text='🛠️ Control y Entrenamiento')
        self.notebook.add(self.tab_graph, text='📉 Gráfico en Vivo') 
        self.notebook.add(self.tab_report, text='📊 Reporte y Evaluación')
        self.notebook.add(self.tab_predict, text='✨ Predicción en Vivo')

        # PESTAÑA 1: Control y Entrenamiento
        control_frame = ttk.LabelFrame(self.tab_control, text="Carga de Datos y Acciones", padding="10")
        control_frame.pack(side=tk.TOP, fill=tk.X, pady=10)
        
        status_label = ttk.Label(control_frame, textvariable=self.data_status_var, 
                                 font=('Helvetica', 10, 'italic'), foreground='#007BFF')
        status_label.pack(side=tk.TOP, anchor=tk.W, pady=(0, 5))
        
        action_frame = ttk.Frame(control_frame)
        action_frame.pack(side=tk.TOP, pady=5)
        
        btn_load = ttk.Button(action_frame, text="➕ Cargar Data CSV", command=self._load_data_gui, style='TButton')
        btn_load.pack(side=tk.LEFT, padx=5, pady=5)
        
        self.btn_analyze = ttk.Button(action_frame, text="🚀 Entrenar RN y Evaluar", command=self._run_analysis_threaded, style='TButton')
        self.btn_analyze.pack(side=tk.LEFT, padx=5, pady=5)
        
        btn_save = ttk.Button(action_frame, text="💾 Guardar Modelo", command=self._save_model_gui, style='TButton')
        btn_save.pack(side=tk.LEFT, padx=5, pady=5)
        
        btn_load_model = ttk.Button(action_frame, text="📤 Cargar Modelo Pre-entrenado", command=self._load_model_gui, style='TButton')
        btn_load_model.pack(side=tk.LEFT, padx=5, pady=5)

        param_frame = ttk.LabelFrame(self.tab_control, text="Configuración del Entrenamiento", padding="10")
        param_frame.pack(side=tk.TOP, fill=tk.X, pady=10)
        
        ttk.Label(param_frame, text="Columna a Predecir (Target):").grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        ttk.Entry(param_frame, textvariable=self.target_column_var, width=15).grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(param_frame, text="Épocas (Epochs):").grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        ttk.Entry(param_frame, textvariable=self.epochs_var, width=15).grid(row=1, column=1, padx=5, pady=5)
        
        ttk.Label(param_frame, text="Umbral MAE ($):").grid(row=2, column=0, sticky=tk.W, padx=5, pady=5)
        ttk.Entry(param_frame, textvariable=self.mae_threshold_var, width=15).grid(row=2, column=1, padx=5, pady=5)
        ttk.Label(param_frame, text="(Para calificación Buena/Mala)").grid(row=2, column=2, sticky=tk.W, padx=5, pady=5)
        
        # PESTAÑA 2: Gráfico
        self.graph_frame = ttk.Frame(self.tab_graph, padding="10")
        self.graph_frame.pack(fill=tk.BOTH, expand=True) 
        self.plotter = GraphPlotter(self.graph_frame)

        # PESTAÑA 3: Reporte
        qualification_frame = ttk.Frame(self.tab_report, padding="10")
        qualification_frame.pack(side=tk.TOP, fill=tk.X, pady=5)
        ttk.Label(qualification_frame, text="Calificación del Modelo (MAE < Umbral):", style='Title.TLabel').pack(side=tk.LEFT)
        self.qualification_label = ttk.Label(qualification_frame, text="SIN ANÁLISIS", style='Blue.TLabel', padding=8)
        self.qualification_label.pack(side=tk.LEFT, padx=15)
        ttk.Label(self.tab_report, text="Reporte Detallado:", style='Title.TLabel').pack(side=tk.TOP, anchor=tk.W, pady=(10, 2))
        self.report_text = scrolledtext.ScrolledText(self.tab_report, wrap=tk.WORD, font=('Consolas', 10), height=30, padx=10, pady=10, bd=1, relief=tk.SUNKEN)
        self.report_text.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(0, 10)) 
        
        # PESTAÑA 4: Predicción - Canvas y Frame
        self.prediction_canvas = tk.Canvas(self.tab_predict)
        self.prediction_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.prediction_scroll = ttk.Scrollbar(self.tab_predict, orient="vertical", command=self.prediction_canvas.yview)
        self.prediction_scroll.pack(side=tk.RIGHT, fill='y')

        self.prediction_canvas.configure(yscrollcommand=self.prediction_scroll.set)
        self.prediction_canvas.bind('<Configure>', lambda e: self.prediction_canvas.configure(scrollregion = self.prediction_canvas.bbox("all")))

        self.prediction_frame = ttk.Frame(self.prediction_canvas, padding="10")
        self.prediction_canvas.create_window((0, 0), window=self.prediction_frame, anchor="nw")
        
        # Enlazar para el ajuste de ancho (SOLUCIÓN AL ERROR)
        self.prediction_frame.bind("<Configure>", lambda e: self.prediction_canvas.configure(
            scrollregion=self.prediction_canvas.bbox("all"),
            width=self.prediction_canvas.winfo_width()
        ))
        
        self.initial_prediction_label = ttk.Label(self.prediction_frame, text="Cargue data y entrene un modelo para generar los campos de entrada.", 
                                                 font=('Helvetica', 12, 'italic'))
        self.initial_prediction_label.pack(pady=50, padx=10)


    def _create_prediction_widgets(self):
        """Crea los widgets de predicción dinámicamente según las features del modelo o data cargada."""
        
        for widget in self.prediction_frame.winfo_children():
            widget.destroy()
        
        if not self.data_analyzer.analysis_performed and self.data_analyzer.data is None:
            self.initial_prediction_label.pack(pady=50, padx=10)
            return

        numeric_features = self.data_analyzer.numeric_features
        categorical_features = self.data_analyzer.categorical_features

        input_frame = ttk.LabelFrame(self.prediction_frame, text="Características de la Propiedad", padding="10")
        input_frame.pack(fill=tk.X, pady=10, padx=10)
        
        self.pred_vars = {} 
        row = 0
        
        # 1. Inputs Numéricos
        ttk.Label(input_frame, text="--- VARIABLES NUMÉRICAS ---", font=('Helvetica', 10, 'bold')).grid(row=row, column=0, columnspan=3, sticky=tk.W, pady=(10, 5))
        row += 1
        
        for feature in numeric_features:
            self.pred_vars[feature] = tk.StringVar(value="0.0") 
            
            ttk.Label(input_frame, text=f"{feature}:").grid(row=row, column=0, sticky=tk.W, padx=5, pady=2)
            ttk.Entry(input_frame, textvariable=self.pred_vars[feature], width=15).grid(row=row, column=1, padx=5, pady=2)
            ttk.Label(input_frame, text="(Numérico)", foreground='gray').grid(row=row, column=2, sticky=tk.W, padx=5, pady=2)
            row += 1

        # 2. Inputs Categóricos
        ttk.Label(input_frame, text="--- VARIABLES CATEGÓRICAS ---", font=('Helvetica', 10, 'bold')).grid(row=row, column=0, columnspan=3, sticky=tk.W, pady=(10, 5))
        row += 1
        
        for feature in categorical_features:
            self.pred_vars[feature] = tk.StringVar(value="") 

            # Si el modelo está entrenado/cargado, usamos sus categorías (OHE)
            if self.data_analyzer.analysis_performed:
                 # Esta es la lógica para extraer categorías del preprocesador cargado
                 cat_transformer = self.data_analyzer.preprocessor.named_transformers_['cat']
                 
                 # Necesitamos encontrar el índice de la característica en la lista de features categóricas
                 try:
                    feature_index = self.data_analyzer.categorical_features.index(feature)
                    categories = cat_transformer.categories_[feature_index]
                    options = categories.tolist()
                 except Exception:
                    options = ["Categoría 1", "Categoría 2"] # Fallback
            else:
                 # Si solo cargamos la data, usamos los valores únicos del DF
                 options = self.data_analyzer.data[feature].unique().tolist() if self.data_analyzer.data is not None else ["Categoría 1", "Categoría 2"]
            
            if options:
                self.pred_vars[feature].set(options[0]) 
            
            ttk.Label(input_frame, text=f"{feature}:").grid(row=row, column=0, sticky=tk.W, padx=5, pady=2)
            
            combo = ttk.Combobox(input_frame, textvariable=self.pred_vars[feature], 
                                 values=options, state="readonly", width=20)
            combo.grid(row=row, column=1, padx=5, pady=2)
            row += 1
            
        # 3. Resultado y Botón de Predicción 
        predict_output_frame = ttk.LabelFrame(self.prediction_frame, text="Resultado de la Predicción", padding="10")
        predict_output_frame.pack(fill=tk.X, pady=20)
        
        btn_predict = ttk.Button(predict_output_frame, text="💲 CALCULAR PRECIO ESTIMADO", command=self._predict_price_gui, 
                                 style='TButton', width=30)
        btn_predict.pack(side=tk.TOP, pady=10)
        
        self.prediction_label = ttk.Label(predict_output_frame, textvariable=self.prediction_result_var, 
                                         style='Big.TLabel', 
                                         foreground='#28A745', padding=10, relief=tk.FLAT)
        self.prediction_label.pack(side=tk.TOP, fill=tk.X, expand=True, pady=(5, 0))

        self.prediction_frame.update_idletasks()
        self.prediction_canvas.config(scrollregion=self.prediction_canvas.bbox("all"))

    # --- Métodos de Acción de la GUI ---
    
    def _initial_load(self):
        self.report_text.delete(1.0, tk.END)
        self.report_text.insert(tk.END, f"*** MODO FLEXIBLE DE ENTRENAMIENTO ***\n\nEl sistema puede entrenar con cualquier data CSV.\n\n1. Use '➕ Cargar Data CSV' y defina el nombre de la columna objetivo (ej. 'Precio').\n2. Use '🚀 Entrenar RN y Evaluar'.")
        self.qualification_label.config(text="SIN DATA", style='Blue.TLabel')

    def _load_data_gui(self):
        filepath = filedialog.askopenfilename(
            defaultextension=".csv",
            filetypes=[("Archivos CSV", "*.csv"), ("Todos los archivos", "*.*")]
        )
        
        if filepath:
            filename = os.path.basename(filepath)
            target_col = self.target_column_var.get()
            
            if not target_col:
                messagebox.showerror("Error", "Debe especificar el nombre de la columna a predecir.")
                return

            if self.data_analyzer.load_data_from_file(filepath, target_col):
                num_records = len(self.data_analyzer.data)
                self.data_status_var.set(f"Data Actual: {filename} ({num_records} registros)")
                
                self.report_text.delete(1.0, tk.END)
                self.report_text.insert(tk.END, f"✅ Archivo '{filename}' cargado con éxito. Columna objetivo: '{target_col}'\n")
                self.report_text.insert(tk.END, f"Se identificaron {len(self.data_analyzer.numeric_features)} características numéricas y {len(self.data_analyzer.categorical_features)} categóricas.\n")
                self.report_text.insert(tk.END, f"\n¡Listo para entrenar la RN con esta nueva estructura!")
                self.qualification_label.config(text="DATA CARGADA", style='Blue.TLabel')
                
                # Actualizar los widgets de predicción solo con la estructura
                self._create_prediction_widgets()

    def _run_analysis_threaded(self):
        """Inicia el entrenamiento en un hilo separado (no bloqueante)."""
        if self.is_training:
            messagebox.showinfo("Entrenamiento en Curso", "Ya hay un proceso de entrenamiento activo.")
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
            
        self.is_training = True
        self.btn_analyze.config(state=tk.DISABLED)
        self.report_text.delete(1.0, tk.END)
        self.report_text.insert(tk.END, f"⏳ Iniciando entrenamiento (Épocas: {epochs})... La GUI no se congelará.\n")
        self.notebook.select(1)
        self.update_idletasks()
        
        keras_callback = TfKerasCallback(self, self.plotter, self.report_text)
        
        training_thread = threading.Thread(
            target=self.data_analyzer.analyze_and_train_model,
            args=(epochs, mae_threshold, keras_callback, self._handle_training_completion)
        )
        training_thread.start()

    def _handle_training_completion(self, results):
        self.after(0, lambda: self._process_final_results(results))

    def _process_final_results(self, results):
        self.is_training = False
        self.btn_analyze.config(state=tk.NORMAL)
        
        if "error" in results:
            self.report_text.insert(tk.END, f"\n\n❌ ERROR EN EL ENTRENAMIENTO:\n{results['error']}")
            messagebox.showerror("Error de Ejecución", results['error'])
            self.qualification_label.config(text="ERROR", style='Red.TLabel')
            return

        reporte = results["reporte"]
        
        if results["is_good"]:
            qualification_text = f"✅ BUENA (R²: {results['r2']:.4f})"
            style = 'Green.TLabel'
            recomendacion = "RECOMENDACIÓN: El modelo es robusto. Proceda a guardarlo y utilícelo para predicciones."
        else:
            qualification_text = f"❌ MALA (R²: {results['r2']:.4f})"
            style = 'Red.TLabel'
            recomendacion = "RECOMENDACIÓN: El error es alto. Intente optimizar hiperparámetros o revisar la data."
            
        final_report = f"\n\n✅ ENTRENAMIENTO FINALIZADO.\n\n"
        final_report += reporte
        final_report += f"RESULTADO DE CALIFICACIÓN: {qualification_text}\n\n"
        final_report += recomendacion
        
        self.report_text.insert(tk.END, final_report)
        self.qualification_label.config(text=qualification_text, style=style)
        
        messagebox.showinfo("Análisis Completo", f"Entrenamiento finalizado. MAE: ${results['mae']:,.2f} USD.")
        
        # Una vez finalizado el entrenamiento, recrear los widgets con la estructura final del modelo
        self._create_prediction_widgets()

    def _save_model_gui(self):
        if not self.data_analyzer.analysis_performed:
            messagebox.showerror("Error", "Debe entrenar un modelo primero.")
            return

        filepath_base = filedialog.asksaveasfilename(
            defaultextension=".keras",
            filetypes=[("Archivos de Modelo", "*.keras")],
            initialfile="NN_Regresion_Model"
        )
        
        if filepath_base:
            if filepath_base.endswith(".keras"):
                 filepath_base = filepath_base[:-6] 
                 
            try:
                model_path, preprocessor_path = self.data_analyzer.save_model(filepath_base)
                messagebox.showinfo("Guardado Exitoso", 
                                     f"Modelo y Preprocesador (con estructura de features) guardados.")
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
                self.report_text.insert(tk.END, f"✅ Modelo y Preprocesador cargados con éxito. Listo para predicción.\n")
                self.report_text.insert(tk.END, f"Variable Objetivo entrenada: {self.data_analyzer.target_column}")
                messagebox.showinfo("Carga Exitosa", "Modelo y Preprocesador listos para usar.")
                
                self._create_prediction_widgets()
                
            except Exception as e:
                messagebox.showerror("Error al Cargar", f"No se pudo cargar el modelo o el preprocesador: {e}")


    def _predict_price_gui(self):
        if not self.data_analyzer.analysis_performed:
            messagebox.showerror("Error", "Entrene o cargue un modelo primero para poder predecir.")
            self.prediction_result_var.set("ERROR: Modelo no disponible.")
            return

        try:
            features = {k: v.get() for k, v in self.pred_vars.items()}
            
            for f in self.data_analyzer.numeric_features:
                try:
                    features[f] = float(features[f])
                except ValueError:
                    raise ValueError(f"La característica numérica '{f}' no es un número válido.")
            
            predicted_price = self.data_analyzer.predict_new_data(features)
            
            self.prediction_result_var.set(f"Precio Estimado: ${predicted_price:,.2f} USD")
            self.report_text.insert(tk.END, f"\n\n--- Predicción en Tiempo Real ---\nPredicción: ${predicted_price:,.2f} USD")

        except ValueError as e:
            messagebox.showerror("Error de Entrada", f"Revise las entradas numéricas. Error: {e}")
            self.prediction_result_var.set("ERROR: Revisar entradas.")
        except Exception as e:
            messagebox.showerror("Error de Predicción", f"Error inesperado al predecir: {e}")
            self.prediction_result_var.set("ERROR de predicción.")


# ----------------------------------------------------------------------
# 3. Ejecución Principal
# ----------------------------------------------------------------------

if __name__ == "__main__":
    analyzer = DataAnalyzer()
    
    app = App(analyzer)
    app.mainloop()