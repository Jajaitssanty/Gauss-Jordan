import os
import tkinter as tk
from tkinter import scrolledtext, messagebox, ttk
import numpy as np
from fractions import Fraction

try:
    from PIL import Image, ImageTk
    
except ImportError:
    Image = None
    ImageTk = None


ANCHO_VENTANA = 960
ALTO_VENTANA = 840
DENOMINADOR_PRECISION = 1000
EPSILON = 1e-10

# Colores estilo IUE
COLOR_PRIMARIO = "#EA6310"      
COLOR_SECUNDARIO = "#f0c33a"    
COLOR_EXITO = "#196b24"
COLOR_PELIGRO = "#c52828"
COLOR_ADVERTENCIA = "#f59e0b"
COLOR_FONDO_CLARO = "#fff7e2"
COLOR_FONDO_PANEL = "#fff7e2"
COLOR_FONDO_ENTRADA = "#ffffff"
COLOR_TEXTO_OSCURO = "#2b2930"
COLOR_BORDE = "#d0a845"

# Ejemplos predefinidos
EJEMPLOS = {
    "Sistema 3x3 (Solución única)": "1 1 1 2\n2 -1 4 10\n1 3 -2 -8",
    "Sistema 2x2 (Solución única)": "2 3 8\n1 -1 1",
    "Sistema inconsistente": "1 2 3\n2 4 7",
    "Infinitas soluciones": "1 2 3\n2 4 6",
    "Sistema 4x4": "2 1 -1 8 -10\n-3 -1 2 -11 -11\n-2 1 2 -3 4\n1 0 -1 2 -3"
}

def convertir_a_fracciones(matriz):
    filas_formateadas = []
    
    for fila in matriz:
        elementos_fila = []
        for valor in fila:
            fraccion = Fraction(valor).limit_denominator(DENOMINADOR_PRECISION)
            elementos_fila.append(f"{str(fraccion):>10}")
        
        fila_texto = "│ " + "  ".join(elementos_fila) + " │"
        filas_formateadas.append(fila_texto)
    
    return "\n".join(filas_formateadas)


def gauss_jordan_paso_a_paso(matriz_aumentada, callback_paso=None):
    AB = matriz_aumentada.copy()
    n_filas, n_columnas = AB.shape
    n_variables = n_columnas - 1
    
    fila_pivote_actual = 0
    
    for columna in range(n_variables):
        if fila_pivote_actual >= n_filas:
            break
            
        # Paso 1: Búsqueda del mejor pivote (pivoteo parcial)
        indice_max_pivote = np.argmax(np.abs(AB[fila_pivote_actual:, columna])) + fila_pivote_actual
        
        if np.abs(AB[indice_max_pivote, columna]) < EPSILON:
            # Columna con ceros, pasar a la siguiente
            continue
        
        # Paso 2: Intercambiar filas si es necesario
        if indice_max_pivote != fila_pivote_actual:
            AB[[fila_pivote_actual, indice_max_pivote]] = AB[[indice_max_pivote, fila_pivote_actual]]
            if callback_paso:
                callback_paso(f"🔄 Intercambio: Fila {fila_pivote_actual+1} ↔ Fila {indice_max_pivote+1}", AB.copy())
        
        # Paso 3: Normalizar el pivote a 1
        factor_normalizacion = AB[fila_pivote_actual, columna]
        AB[fila_pivote_actual] = AB[fila_pivote_actual] / factor_normalizacion
        
        # Paso 4: Eliminación (hacer ceros arriba y abajo del pivote)
        for fila in range(n_filas):
            if fila != fila_pivote_actual:
                factor_eliminacion = AB[fila, columna]
                AB[fila] = AB[fila] - factor_eliminacion * AB[fila_pivote_actual]
        
        if callback_paso:
            callback_paso(
                f"✓ Pivote normalizado en posición ({fila_pivote_actual+1}, {columna+1})",
                AB.copy()
            )
        
        fila_pivote_actual += 1
    
    return AB


def analizar_solucion(matriz_reducida):
    A = matriz_reducida[:, :-1]
    b = matriz_reducida[:, -1:] 
    
    rango_A = np.linalg.matrix_rank(A)
    rango_Ab = np.linalg.matrix_rank(matriz_reducida)
    n_variables = A.shape[1]
    
    if rango_A < rango_Ab:
        contradiccion=""
        for fila in matriz_reducida:
            coeficientes=fila[:-1]
            termino = fila[-1]
            if np.all(np.abs(coeficientes) < EPSILON) and np.abs(termino) > EPSILON:
                valor = Fraction(termino).limit_denominator(DENOMINADOR_PRECISION)
                contradiccion = f"0 = {valor}"
                break
        return {
            'tipo': 'inconsistente',
            'mensaje': '❌ SISTEMA INCONSISTENTE (Sin solución)',
            'detalle': f'Existe una contradicción en las ecuaciones({contradiccion})'
        }
    elif rango_A < n_variables:
        # Detectar columnas pivote correctamente
        columnas_pivote = []
        fila_de_pivote = {}

        for i, fila in enumerate(matriz_reducida):
            for j in range(n_variables):
                if abs(fila[j] - 1) < EPSILON:
                    es_pivote = all(
                        abs(matriz_reducida[k, j]) < EPSILON
                        for k in range(len(matriz_reducida)) if k != i
                    )
                    if es_pivote and j not in columnas_pivote:
                        columnas_pivote.append(j)
                        fila_de_pivote[j] = i
                        break

        columnas_libres = [j for j in range(n_variables) if j not in columnas_pivote]
        nombres_params = ['t', 's', 'r', 'u', 'v']
        params = {col: nombres_params[i] for i, col in enumerate(columnas_libres)}

        parametrizacion = []

        for j in range(n_variables):
            if j in columnas_libres:
                param = params[j]
                parametrizacion.append(f"  x{j+1} = {param}  (variable libre)")
            else:
                i_fila = fila_de_pivote[j]
                fila = matriz_reducida[i_fila]
                termino_ind = Fraction(fila[-1]).limit_denominator(DENOMINADOR_PRECISION)
                expr = f"{termino_ind}"

                for col_libre in columnas_libres:
                    coef = Fraction(fila[col_libre]).limit_denominator(DENOMINADOR_PRECISION)
                    if abs(float(coef)) > EPSILON:
                        param = params[col_libre]
                        coef_neg = -coef
                        if coef_neg == 1:
                            expr += f" + {param}"
                        elif coef_neg == -1:
                            expr += f" - {param}"
                        elif coef_neg > 0:
                            expr += f" + {coef_neg}{param}"
                        else:
                            expr += f" - {abs(coef_neg)}{param}"

                parametrizacion.append(f"  x{j+1} = {expr}")

        return {
            'tipo': 'infinitas',
            'mensaje': '∞ SISTEMA COMPATIBLE INDETERMINADO',
            'detalle': 'El sistema tiene ecuaciones redundantes.',
            'parametrizacion': parametrizacion
        }
    
    else:
        # Extraer soluciones
        soluciones = {}
        for i in range(n_variables):
            valor = Fraction(matriz_reducida[i, -1]).limit_denominator(DENOMINADOR_PRECISION)
            soluciones[f'x{i+1}'] = valor
        
        return {
            'tipo': 'unica',
            'mensaje': '✓ SOLUCIÓN ÚNICA ENCONTRADA',
            'detalle': 'El sistema tiene exactamente una solución',
            'soluciones': soluciones
        }

class AplicacionGaussJordan:
    def __init__(self, ventana_principal):
        self.ventana = ventana_principal
        self.ventana.title("Resolución de Sistemas de Ecuaciones Lineales - Método Gauss-Jordan")
        self.ventana.geometry(f"{ANCHO_VENTANA}x{ALTO_VENTANA}")
        self.ventana.configure(bg=COLOR_FONDO_CLARO)
        
        self.pasos_resolucion = []
        self.crear_interfaz()
    
    def cargar_logo(self):
        posibles_nombres = [
            "escudo_universidad.png",
            "escudo_universidad.jpg",
            "escudo_universidad.jpeg"
        ]

        for nombre in posibles_nombres:
            ruta_logo = os.path.join(os.path.dirname(__file__), nombre)
            if not os.path.exists(ruta_logo):
                continue

            try:
                if Image and ImageTk:
                    imagen_pil = Image.open(ruta_logo)
                    ancho, alto = imagen_pil.size
                    if ancho > 90 or alto > 90:
                        proporcion = min(90 / ancho, 90 / alto)
                        nuevo_ancho = max(1, int(ancho * proporcion))
                        nuevo_alto = max(1, int(alto * proporcion))
                        imagen_pil = imagen_pil.resize((nuevo_ancho, nuevo_alto), Image.LANCZOS)
                    return ImageTk.PhotoImage(imagen_pil)

                if nombre.lower().endswith(".png"):
                    imagen = tk.PhotoImage(file=ruta_logo)
                    if imagen.width() > 60 or imagen.height() > 60:
                        factor = max(imagen.width() // 50, imagen.height() // 50, 1)
                        imagen = imagen.subsample(factor, factor)
                    return imagen
            except Exception:
                continue

        return None
    
    def crear_interfaz(self):
        estilo = ttk.Style()
        estilo.configure(
            "Custom.TCombobox",
            fieldbackground=COLOR_FONDO_ENTRADA,
            background=COLOR_FONDO_ENTRADA,
            foreground=COLOR_TEXTO_OSCURO,
            padding=5
        )

        # Encabezado con logo y título
        marco_encabezado = tk.Frame(self.ventana, bg=COLOR_PRIMARIO, height=100)
        marco_encabezado.pack(fill=tk.X)

        marco_logo = tk.Frame(marco_encabezado, bg=COLOR_PRIMARIO)
        marco_logo.pack(side=tk.LEFT, padx=20, pady=15)

        self.logo_imagen = self.cargar_logo()
        if self.logo_imagen:
            tk.Label(
                marco_logo,
                image=self.logo_imagen,
                bg=COLOR_PRIMARIO
            ).pack()
        else:
            lienzo_logo = tk.Canvas(
                marco_logo,
                width=50,
                height=50,
                bg=COLOR_SECUNDARIO,
                highlightthickness=0
            )
            lienzo_logo.create_oval(4, 4, 46, 46, fill=COLOR_PRIMARIO, outline="")
            lienzo_logo.create_text(25, 28, text="UE", font=("Segoe UI", 14, "bold"), fill=COLOR_SECUNDARIO)
            lienzo_logo.pack()

        marco_titulo = tk.Frame(marco_encabezado, bg=COLOR_PRIMARIO)
        marco_titulo.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=15)

        tk.Label(
            marco_titulo,
            text="Universidad de Envigado",
            font=("Segoe UI", 20, "bold"),
            bg=COLOR_PRIMARIO,
            fg="white"
        ).pack(anchor=tk.W)

        tk.Label(
            marco_titulo,
            text="Resolución de Sistemas Lineales con Gauss-Jordan",
            font=("Segoe UI", 12),
            bg=COLOR_PRIMARIO,
            fg="white"
        ).pack(anchor=tk.W, pady=(5, 0))
        
        # contenedor principal
        contenedor_principal = tk.Frame(self.ventana, bg=COLOR_FONDO_CLARO)
        contenedor_principal.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # panel de entrada a la izquierda
        panel_entrada = tk.LabelFrame(
            contenedor_principal,
            text=" 📝 Entrada de Datos ",
            font=("Segoe UI", 11, "bold"),
            bg=COLOR_FONDO_PANEL,
            fg=COLOR_TEXTO_OSCURO,
            padx=15,
            pady=15,
            bd=0,
            highlightthickness=1,
            highlightbackground=COLOR_BORDE
        )
        panel_entrada.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Instrucciones
        tk.Label(
            panel_entrada,
            text="INSTRUCCIONES:\nIngrese los coeficientes que forman la matriz aumentada [A|b]:\nUsa la calculadora unicamente con numeros racionales\n(Use espacios entre números, Enter para nueva fila)",
            font=("Segoe UI", 9),
            bg=COLOR_FONDO_CLARO,
            fg=COLOR_TEXTO_OSCURO,
            justify=tk.LEFT
        ).pack(anchor=tk.W)
        
        # Área de texto para entrada
        self.texto_entrada = tk.Text(
            panel_entrada,
            height=10,
            width=45,
            font=("Consolas", 11),
            bg=COLOR_FONDO_ENTRADA,
            relief=tk.SOLID,
            borderwidth=1,
            padx=10,
            pady=10
        )
        self.texto_entrada.pack(pady=10, fill=tk.BOTH, expand=True)
        self.texto_entrada.insert(tk.END, EJEMPLOS["Sistema 3x3 (Solución única)"])
        
        # Menú de ejemplos
        marco_ejemplos = tk.Frame(panel_entrada, bg=COLOR_FONDO_PANEL)
        marco_ejemplos.pack(fill=tk.X, pady=(5, 10))
        
        tk.Label(
            marco_ejemplos,
            text="Ejemplos:",
            font=("Segoe UI", 9, "bold"),
            bg=COLOR_FONDO_CLARO
        ).pack(side=tk.LEFT, padx=(0, 5))
        
        self.combo_ejemplos = ttk.Combobox(
            marco_ejemplos,
            values=list(EJEMPLOS.keys()),
            state="readonly",
            width=30,
            font=("Segoe UI", 9),
            style="Custom.TCombobox"
        )
        self.combo_ejemplos.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.combo_ejemplos.bind("<<ComboboxSelected>>", self.cargar_ejemplo)
        
        # Botones de acción
        marco_botones = tk.Frame(panel_entrada, bg=COLOR_FONDO_PANEL)
        marco_botones.pack(fill=tk.X, pady=10)
        
        tk.Button(
            marco_botones,
            text="🚀 RESOLVER SISTEMA",
            command=self.resolver_sistema,
            bg=COLOR_EXITO,
            fg="white",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=20,
            pady=10
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))
        
        tk.Button(
            marco_botones,
            text="🗑️ LIMPIAR",
            command=self.limpiar_todo,
            bg=COLOR_PELIGRO,
            fg="white",
            font=("Segoe UI", 11, "bold"),
            relief=tk.FLAT,
            cursor="hand2",
            padx=20,
            pady=10
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(5, 0))
        
        # panel de resultados a la derecha
        panel_resultados = tk.LabelFrame(
            contenedor_principal,
            text=" 📊 Proceso de Resolución ",
            font=("Segoe UI", 11, "bold"),
            bg=COLOR_FONDO_PANEL,
            fg=COLOR_TEXTO_OSCURO,
            padx=15,
            pady=15,
            bd=0,
            highlightthickness=1,
            highlightbackground=COLOR_BORDE
        )
        panel_resultados.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        # Área de resultados con scroll
        self.area_resultados = scrolledtext.ScrolledText(
            panel_resultados,
            height=30,
            width=55,
            font=("Consolas", 10),
            bg=COLOR_FONDO_ENTRADA,
            relief=tk.SOLID,
            borderwidth=1,
            padx=15,
            pady=15,
            wrap=tk.WORD
        )
        self.area_resultados.pack(fill=tk.BOTH, expand=True)
        
        # Configurar colores
        self.area_resultados.tag_config("titulo", foreground=COLOR_PRIMARIO, font=("Consolas", 10, "bold"))
        self.area_resultados.tag_config("exito", foreground=COLOR_EXITO, font=("Consolas", 10, "bold"))
        self.area_resultados.tag_config("error", foreground=COLOR_PELIGRO, font=("Consolas", 10, "bold"))
        self.area_resultados.tag_config("info", foreground=COLOR_SECUNDARIO, font=("Consolas", 10, "bold"))
    
    def cargar_ejemplo(self, event=None):
        ejemplo_seleccionado = self.combo_ejemplos.get()
        if ejemplo_seleccionado:
            self.texto_entrada.delete("1.0", tk.END)
            self.texto_entrada.insert(tk.END, EJEMPLOS[ejemplo_seleccionado])
    
    def escribir_resultado(self, texto, tag=None):
        if tag:
            self.area_resultados.insert(tk.END, texto, tag)
        else:
            self.area_resultados.insert(tk.END, texto)
    
    def resolver_sistema(self):
        self.area_resultados.delete("1.0", tk.END)
        self.pasos_resolucion = []
        
        # Obtener y validar entrada
        contenido = self.texto_entrada.get("1.0", tk.END).strip()
        
        if not contenido:
            messagebox.showwarning("Entrada vacía", "Por favor, ingrese una matriz para resolver.")
            return
        
        try:
            # Parsear matriz
            filas = []
            for linea in contenido.split('\n'):
                linea = linea.strip()
                if linea:
                    elementos = linea.split()        
                    for elemento in elementos:       
                        try:                         
                            float(elemento)            
                        except ValueError:            
                            raise ValueError(         
                                f"'{elemento}' no es un número válido.\n"
                                "Solo se permiten números (enteros o decimales).\n"
                                "Ejemplo válido: 1 2 -3 4.5"
                            )
                    fila = list(map(float, linea.split()))
                    filas.append(fila)
            
            if not filas:
                raise ValueError("No se encontraron datos válidos")
            
            # Validar consistencia
            longitud_primera_fila = len(filas[0])
            for i, fila in enumerate(filas):
                if len(fila) != longitud_primera_fila:
                    raise ValueError(f"Fila {i+1} tiene {len(fila)} elementos, se esperaban {longitud_primera_fila}")
            
            matriz_aumentada = np.array(filas, dtype=float)
            n_filas, n_columnas = matriz_aumentada.shape
            
            # Mostrar matriz inicial
            self.escribir_resultado("═" * 70 + "\n", "titulo")
            self.escribir_resultado("MATRIZ AUMENTADA INICIAL [A|b]\n", "titulo")
            self.escribir_resultado("═" * 70 + "\n\n", "titulo")
            self.escribir_resultado(convertir_a_fracciones(matriz_aumentada) + "\n\n")
            self.escribir_resultado(f"Sistema: {n_filas} ecuaciones, {n_columnas-1} variables\n\n", "info")
            self.escribir_resultado("─" * 70 + "\n\n")
            
            # Resolver con seguimiento de pasos
            def callback_paso(descripcion, matriz_paso):
                self.escribir_resultado(f"{descripcion}\n", "info")
                self.escribir_resultado(convertir_a_fracciones(matriz_paso) + "\n\n")
            
            self.escribir_resultado("APLICANDO MÉTODO GAUSS-JORDAN\n\n", "titulo")
            
            matriz_reducida = gauss_jordan_paso_a_paso(
                matriz_aumentada,
                callback_paso=callback_paso
            )
            
            # Análisis final
            self.escribir_resultado("═" * 70 + "\n", "titulo")
            self.escribir_resultado("FORMA ESCALONADA REDUCIDA (RREF)\n", "titulo")
            self.escribir_resultado("═" * 70 + "\n\n", "titulo")
            self.escribir_resultado(convertir_a_fracciones(matriz_reducida) + "\n\n")
            
            resultado = analizar_solucion(matriz_reducida)
            
            self.escribir_resultado("─" * 70 + "\n\n")
            self.escribir_resultado(f"{resultado['mensaje']}\n", "exito" if resultado['tipo'] == 'unica' else "info")
            self.escribir_resultado(f"{resultado['detalle']}\n\n", "info")
            
            if resultado['tipo'] == 'unica':
                self.escribir_resultado("Solución del sistema:\n\n", "titulo")
                for variable, valor in resultado['soluciones'].items():
                    self.escribir_resultado(f"  {variable} = {valor}\n", "exito")

            elif resultado['tipo'] == 'infinitas':
                self.escribir_resultado("Parametrización de la solución:\n\n", "titulo")
                for linea in resultado['parametrizacion']:
                    self.escribir_resultado(f"{linea}\n", "exito")
            
            self.escribir_resultado("\n" + "═" * 70 + "\n")
            
        except ValueError as e:
            messagebox.showerror(
                "Error de formato",
                f"Error al procesar la matriz:\n{str(e)}\n\n"
                "Asegúrese de que:\n"
                "• Todos los números estén separados por espacios\n"
                "• Todas las filas tengan la misma cantidad de elementos\n"
                "• Use punto (.) para decimales"
            )
        except Exception as e:
            messagebox.showerror(
                "Error inesperado",
                f"Ocurrió un error:\n{str(e)}"
            )
    
    def limpiar_todo(self):
        """Limpia todas las áreas de texto."""
        self.texto_entrada.delete("1.0", tk.END)
        self.area_resultados.delete("1.0", tk.END)

# programa principal

def main():
    ventana = tk.Tk()
    
    # Intentar cargar ícono si existe
    ruta_icono = os.path.join(os.path.dirname(__file__), "escudo_universidad.ico")
    if os.path.exists(ruta_icono):
        try:
            ventana.iconbitmap(ruta_icono)
        except Exception:
            pass  # Si falla, continuar sin ícono
    
    app = AplicacionGaussJordan(ventana)
    ventana.mainloop()


if __name__ == "__main__":
    main()

