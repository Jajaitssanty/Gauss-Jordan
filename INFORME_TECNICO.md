# INFORME TÉCNICO: ANÁLISIS DETALLADO DEL PROGRAMA GAUSS-JORDAN

---

## 📋 TABLA DE CONTENIDOS
1. [Epsilon (ε)](#epsilon)
2. [NumPy - Operaciones Complejas](#numpy)
3. [Algoritmo Gauss-Jordan](#algoritmo)
4. [Análisis de Soluciones](#analisis)
5. [Interfaz Gráfica](#interfaz)

---

## <a id="epsilon"></a>1. EPSILON (ε) - LA TOLERANCIA NUMÉRICA

### ¿Qué es EPSILON?
```python
EPSILON = 1e-10
```

**EPSILON es un valor de tolerancia numérica muy pequeño (0.0000000001) usado para comparaciones con números flotantes.**

### ¿Por qué es necesario?

En las computadoras, los números no se representan de manera perfecta. Por ejemplo:
- `0.1 + 0.2` no siempre es exactamente `0.3`
- Después de muchas operaciones matemáticas, se acumulan pequeños errores

### Dónde se utiliza en el código:

#### 1. **Detección de pivotes nulos** (Línea ~74)
```python
if np.abs(AB[indice_max_pivote, columna]) < EPSILON:
    continue
```
- Si el valor del pivote es menor que EPSILON, se considera como "cero"
- Si fuera exactamente cero sin EPSILON, podría causar divisiones problemáticas

#### 2. **Detección de pivotes en la matriz reducida** (Línea ~125)
```python
if abs(fila[j] - 1) < EPSILON:
    es_pivote = all(
        abs(matriz_reducida[k, j]) < EPSILON
        for k in range(len(matriz_reducida)) if k != i
    )
```
- Verifica si un elemento es aproximadamente 1 (pivote normalizado)
- Verifica que todos los demás elementos en esa columna sean aproximadamente 0

#### 3. **Detección de contradicciones** (Línea ~110)
```python
if np.all(np.abs(coeficientes) < EPSILON) and np.abs(termino) > EPSILON:
```
- Si todos los coeficientes son ~0 pero el término independiente no
- Esto significa: `0 = número diferente de cero` ❌ (CONTRADICCIÓN)

#### 4. **Detección de variables libres** (Línea ~142)
```python
if abs(float(coef)) > EPSILON:
```
- Comprueba si un coeficiente es "realmente diferente de cero"
- Para incluirlo en la parametrización

### Impacto en la precisión:
- **Sin EPSILON**: El programa sería inestable con números muy pequeños
- **Con EPSILON = 1e-10**: Se ignoran errores menores a 0.0000000001
- **Alternativas**: Usar valores más grandes como 1e-6 para menor precisión o 1e-15 para mayor precisión

---

## <a id="numpy"></a>2. NUMPY - OPERACIONES CON MATRICES

### ¿Qué es NumPy?
NumPy es una biblioteca especializada en cálculos numéricos. Es esencial para este programa.

```python
import numpy as np
```

### Operaciones principales utilizadas:

#### 1. **np.array() - Crear matrices**
```python
# Convertir lista a matriz NumPy (estructura que permite indexación matricial)
matriz = np.array([[1, 2, 3], [4, 5, 6]])
```
- Permite operaciones eficientes en matrices
- Acceso rápido a elementos

#### 2. **np.copy() - Copiar matrices**
```python
AB = matriz_aumentada.copy()
```
- **¿Por qué?** No queremos modificar la matriz original
- Sin .copy(), cualquier cambio en AB modificaría matriz_aumentada
- Essential para mantener la integridad de datos

#### 3. **np.argmax() - Encontrar el máximo valor (Pivoteo Parcial)**
```python
indice_max_pivote = np.argmax(np.abs(AB[fila_pivote_actual:, columna])) + fila_pivote_actual
```
- **¿Qué hace?** Busca el elemento con mayor valor absoluto en una columna
- **¿Por qué?** Usar el pivote más grande mejora la estabilidad numérica
- **Ejemplo**: Si tienes [0.001, 0.5, 0.1], elige 0.5

#### 4. **np.abs() - Valor absoluto**
```python
if np.abs(AB[indice_max_pivote, columna]) < EPSILON:
```
- Devuelve el valor sin signo
- Necesario para comparar magnitudes sin importar si es positivo/negativo

#### 5. **Indexación y asignación vectorial**
```python
AB[[fila_pivote_actual, indice_max_pivote]] = AB[[indice_max_pivote, fila_pivote_actual]]
```
- Intercambia dos filas en una sola operación
- Mucho más rápida que hacerlo manualmente
- **Equivalente a**: temp = fila_a; fila_a = fila_b; fila_b = temp

#### 6. **Operaciones aritméticas vectoriales**
```python
AB[fila_pivote_actual] = AB[fila_pivote_actual] / factor_normalizacion
```
- Divide TODA una fila por un número
- NumPy hace esto elemento a elemento automáticamente
- Sin NumPy, necesitarías un bucle for

```python
AB[fila] = AB[fila] - factor_eliminacion * AB[fila_pivote_actual]
```
- Multiplicación de una fila y resta de otra
- NumPy lo hace en una sola línea, muy eficiente

#### 7. **np.linalg.matrix_rank() - Calcular rango de matriz**
```python
rango_A = np.linalg.matrix_rank(A)
rango_Ab = np.linalg.matrix_rank(matriz_reducida)
```
- **¿Qué es el rango?** El número de filas/columnas linealmente independientes
- **¿Por qué importa?**
  - Rango A < Rango [A|b] → Sistema INCONSISTENTE (sin solución)
  - Rango A < n_variables → Sistema INDETERMINADO (infinitas soluciones)
  - Rango A = n_variables → Sistema determinado (solución única)

#### 8. **np.all() - Comprobar si todos los elementos cumplen condición**
```python
if np.all(np.abs(coeficientes) < EPSILON):
```
- Retorna True si TODOS los elementos son menores que EPSILON
- False si al menos uno no cumple la condición

---

## <a id="algoritmo"></a>3. ALGORITMO GAUSS-JORDAN - DETALLES COMPLEJOS

### Flujo del algoritmo:

```
┌─ Para cada columna
│  ├─ Búsqueda del mejor pivote (Pivoteo Parcial)
│  ├─ Intercambiar filas si es necesario
│  ├─ Normalizar pivote a 1
│  └─ Eliminar arriba y abajo del pivote
└─ Retornar matriz en forma escalonada reducida (RREF)
```

### Paso 1: PIVOTEO PARCIAL (Mejora Numérica)

```python
indice_max_pivote = np.argmax(np.abs(AB[fila_pivote_actual:, columna])) + fila_pivote_actual

if np.abs(AB[indice_max_pivote, columna]) < EPSILON:
    continue
```

**¿Por qué pivoteo?**
- Minimiza errores numéricos en computadora
- Si usamos un pivote muy pequeño, la división amplifica errores
- Ejemplo numérico:
  ```
  ✓ CORRECTO: Dividir por 0.95 → resultado confiable
  ✗ INCORRECTO: Dividir por 0.0001 → amplifica errores
  ```

**¿Qué es "parcial"?**
- Solo busca en las filas desde la actual hacia abajo
- Una búsqueda completa (pivoteo total) buscaría en filas y columnas

### Paso 2: INTERCAMBIO DE FILAS

```python
if indice_max_pivote != fila_pivote_actual:
    AB[[fila_pivote_actual, indice_max_pivote]] = AB[[indice_max_pivote, fila_pivote_actual]]
```

- Coloca la fila con mejor pivote en posición actual
- Esencial para que el algoritmo funcione correctamente

### Paso 3: NORMALIZAR PIVOTE A 1

```python
factor_normalizacion = AB[fila_pivote_actual, columna]
AB[fila_pivote_actual] = AB[fila_pivote_actual] / factor_normalizacion
```

**¿Por qué?**
- Convierte el pivote a 1 exactamente
- Facilita eliminación de otros elementos en la columna
- Ejemplo:
  ```
  ANTES: [0.5  2  3]  DESPUÉS: [1  4  6]  (dividido por 0.5)
  ```

### Paso 4: ELIMINACIÓN GAUSSIANA (Arriba y Abajo)

```python
for fila in range(n_filas):
    if fila != fila_pivote_actual:
        factor_eliminacion = AB[fila, columna]
        AB[fila] = AB[fila] - factor_eliminacion * AB[fila_pivote_actual]
```

**¿Qué hace?**
- Para CADA fila (excepto la del pivote):
  1. Calcula qué hay en la columna del pivote
  2. Multiplica la fila del pivote por ese valor
  3. Lo resta a la fila actual
  4. Resultado: todos los elementos en esa columna pasan a ser ~0

**Ejemplo numérico:**
```
Matriz ANTES:        Columna 1 tiene pivote 1
[1  0  2]
[0  1  3]
[0  0  0]

Queremos hacer ceros en la columna 1:
Fila 1: [1  0  2] - 0×[pivote] = [1  0  2]  (ya es 0)
Fila 2: [0  1  3] - 0×[pivote] = [0  1  3]  (ya es 0)
Fila 3: [0  0  0] - 0×[pivote] = [0  0  0]  (ya es 0)

Resultado: Forma escalonada reducida (RREF)
```

### Callbacks (Mostrar Progreso)

```python
if callback_paso:
    callback_paso(f"✓ Pivote normalizado...", AB.copy())
```

- Permite mostrar cada paso del algoritmo en tiempo real
- Educativo: El estudiante ve cómo se transforma la matriz
- AB.copy() es importante: sin copy(), todas las referencias apuntarían al mismo objeto

---

## <a id="analisis"></a>4. ANÁLISIS DE SOLUCIONES - CASOS COMPLEJOS

### Decisión: ¿Qué tipo de solución tiene el sistema?

#### CASO 1: SISTEMA INCONSISTENTE (Sin solución)
```python
if rango_A < rango_Ab:
```

**¿Qué significa?**
- Rango de A (coeficientes) < Rango de [A|b] (con término independiente)
- Es una contradicción matemática

**Ejemplo físico:**
```
1x + 1y = 2
2x + 2y = 3
```
- La segunda ecuación es imposible (el doble de variables no puede ser 3 si es 2)
- La computadora lo detecta buscando filas como: [0 0 0 | 5] → 0 = 5 ❌

**Detección en código:**
```python
if np.all(np.abs(coeficientes) < EPSILON) and np.abs(termino) > EPSILON:
```
- Si todos los coeficientes son ~0 pero el término no
- Entonces tenemos: 0 = (número ≠ 0) → CONTRADICCIÓN

#### CASO 2: INFINITAS SOLUCIONES (Indeterminado)
```python
elif rango_A < n_variables:
```

**¿Qué significa?**
- Hay más variables que ecuaciones independientes
- Variables libres = n_variables - rango_A

**Ejemplo:**
```
1x + 1y + 1z = 5
2x - 1y + 4z = 10
```
- 3 variables, solo 2 ecuaciones independientes
- 1 variable es libre (parámetro)

**Detección de pivotes:**
```python
columnas_pivote = []
for i, fila in enumerate(matriz_reducida):
    for j in range(n_variables):
        if abs(fila[j] - 1) < EPSILON:
            es_pivote = all(
                abs(matriz_reducida[k, j]) < EPSILON
                for k in range(len(matriz_reducida)) if k != i
            )
            if es_pivote and j not in columnas_pivote:
                columnas_pivote.append(j)
```

- Busca columnas con un 1 exacto y ceros en los demás
- Esas son columnas pivote (variables dependientes)

**Variables libres:**
```python
columnas_libres = [j for j in range(n_variables) if j not in columnas_pivote]
```

- Las demás variables son libres (parámetros)

**Construcción de parametrización:**
```python
for j in range(n_variables):
    if j in columnas_libres:
        # Esta variable es libre: x_j = t (parámetro)
        parametrizacion.append(f"  x{j+1} = {param}")
    else:
        # Esta variable es dependiente
        # Extrae los coeficientes de la fila correspondiente
        i_fila = fila_de_pivote[j]
        fila = matriz_reducida[i_fila]
        
        # Construye: x_j = término_independiente - (suma de coeficientes × parámetros)
        expr = f"{termino_ind}"
        for col_libre in columnas_libres:
            coef = fila[col_libre]
            # Ajusta signo y formato
            if coef_neg > 0:
                expr += f" + {coef_neg}{param}"
            else:
                expr += f" - {abs(coef_neg)}{param}"
```

**Ejemplo de resultado:**
```
Sistema: x + 2y + 3z = 5
Parametrización:
  x1 = 5 - 2t - 3s
  x2 = t (variable libre)
  x3 = s (variable libre)
```

#### CASO 3: SOLUCIÓN ÚNICA

```python
else:
    soluciones = {}
    for i in range(n_variables):
        valor = Fraction(matriz_reducida[i, -1]).limit_denominator(DENOMINADOR_PRECISION)
        soluciones[f'x{i+1}'] = valor
```

- El último elemento de cada fila es la solución
- Porque la matriz está en forma [1 0 0 | x₁]
-                                    [0 1 0 | x₂]
-                                    [0 0 1 | x₃]

---

## <a id="interfaz"></a>5. INTERFAZ GRÁFICA - COMPONENTES COMPLEJOS

### Cargar Logo

```python
def cargar_logo(self):
    posibles_nombres = ["escudo_universidad.png", "escudo_universidad.jpg", ...]
    
    for nombre in posibles_nombres:
        ruta_logo = os.path.join(os.path.dirname(__file__), nombre)
        if not os.path.exists(ruta_logo):
            continue
        
        try:
            if Image and ImageTk:  # Si PIL está disponible
                imagen_pil = Image.open(ruta_logo)
                # Redimensionar si es muy grande
                proporcion = min(90 / ancho, 90 / alto)
                imagen_pil = imagen_pil.resize((nuevo_ancho, nuevo_alto))
                return ImageTk.PhotoImage(imagen_pil)
```

**Funcionalidades:**
- Busca múltiples formatos de imagen (.png, .jpg, .jpeg)
- Verifica si el archivo existe (evita crashes)
- Redimensiona automáticamente si es muy grande
- Si PIL no está disponible, crea un círculo decorativo

### Creación de Interfaz

```python
estilo = ttk.Style()
estilo.configure("Custom.TCombobox", ...)
```

- Personaliza apariencia de widgets ttk
- Colores consistentes con tema IUE

---

## 🎯 RESUMEN DE CONCEPTOS AVANZADOS

| Concepto | Ubicación | Propósito |
|----------|-----------|----------|
| **EPSILON** | Líneas 18, 74, 110, 125, 142 | Tolerancia para comparaciones numéricas |
| **Pivoteo Parcial** | Línea 74 | Mejora estabilidad numérica del algoritmo |
| **Rango de Matriz** | Línea 108 | Clasificar tipo de solución (único/infinito/nulo) |
| **Parametrización** | Línea 135-155 | Expresar infinitas soluciones en términos de parámetros |
| **Callbacks** | Línea 80, 95 | Mostrar progreso paso a paso |
| **Fraction** | Línea 111, 149, 160 | Mostrar resultados exactos (no decimales) |
| **try-except** | Línea 223 | Manejo robusto de errores de archivo |

---

## 📚 REFERENCIAS MATEMÁTICAS

### Forma Escalonada Reducida (RREF)
```
[1  0  0 | x]
[0  1  0 | y]
[0  0  1 | z]
```

### Rango de una Matriz
- Número de filas/columnas linealmente independientes
- Máximo = min(filas, columnas)

### Determinante vs Rango
- Si determinante ≠ 0 → Rango = n → Solución única
- Si determinante = 0 → Rango < n → Infinitas o sin solución

---

**Documento generado automáticamente como referencia técnica**
**Fecha: 2026-05-05**
