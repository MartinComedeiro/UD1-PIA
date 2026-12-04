import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import numpy as np



@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Perceptron

    Un perceptron é un modelo básico de neurona, que implementa un clasificador binario. A unha entrada x asigna un valor de saida f(x) que será 0 ou 1.
    $$
    y = \begin{cases}
        \ 0 & \quad \text{si } w \cdot x + b \leq 0 \\
        \ 1 & \quad \text{si } w \cdot x + b > 0 \\
        \end{cases}
    $$

    Na páxina da wikipedia tedes máis información: https://es.wikipedia.org/wiki/Perceptr%C3%B3n

    - w é un vector que ten o mesmo número de elementos que a entrada
    - x é o vector de entrada
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Entrenamento
    Para entrenar se debe dispoñer:

    - Dun conxunto de entrenamento, que consistirá nunha lista de vectores de entrada coa sua saída esperada (0 ou 1)
    - A tasa de aprendizaxe, que indica a velocidade coa que cambian os pesos no proceso de aprendizaxe.
    - Uns valores iniciais para os pesos, normalmente 0 ou valores aleaorios pequenos.
    """)
    return


@app.cell
def _():
    umbral = 0.5
    tasa_de_aprendizaje = 0.1
    pesos = [0, 0, 0]
    conjunto_de_entrenamiento = [((1, 0, 0), 1), ((1, 0, 1), 1), ((1, 1, 0), 1), ((1, 1, 1), 0)]
    return conjunto_de_entrenamiento, pesos, tasa_de_aprendizaje, umbral


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    1. Presentase un vector de entrada
    1. calculase a saída usando a formula anterior
    1. Calculamos o erro saida desexada - a saida obtida
    1. Se hai erro actualizamos os pesos

    $$
    \displaystyle w_{i}(t+1)=w_{i}(t)\;{\boldsymbol {+}}\;r\cdot (d_{j}-y_{j}(t))x_{j,i}
    $$
    Onde $$w_{i}(t)$$ é o valor do peso actual, $$r$$ é a tase de aprendizaxe $$d_{j}$$ é a saida desexada $$y_{j}(t)$$ é a saída obtida e $$x_{j,i}$$ é a entrada
    """)
    return


@app.cell
def _(conjunto_de_entrenamiento, pesos, tasa_de_aprendizaje, umbral):
    def producto_punto(valores, pesos):
        return sum(valor * peso for valor, peso in zip(valores, pesos))

    while True:
        mo.output.append('-' * 60)
        contador_de_errores = 0
        for vector_de_entrada, salida_deseada in conjunto_de_entrenamiento:
            mo.output.append(pesos)
            resultado = producto_punto(vector_de_entrada, pesos) > umbral
            error = salida_deseada - resultado
            if error != 0:
                contador_de_errores += 1
                for indice, valor in enumerate(vector_de_entrada):
                    pesos[indice] += tasa_de_aprendizaje * error * valor
        if contador_de_errores == 0:
            break
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Implementacion en numpy

    Define o vector de entrada e saída desexada
    """)
    return


@app.cell
def _():
    umbral2 = 0.5
    tasa_de_aprendizaje2 = 0.1
    pesos2 = np.array([0.0, 0.0, 0.0])
    #conjunto_de_entrenamiento = np.array([((1, 0, 0), 1), 
    #                                      ((1, 0, 1), 1), 
    #                                      ((1, 1, 0), 1), 
    #                                      ((1, 1, 1), 0)])

    entrada2 = np.array([[1, 0, 1], [1, 0, 1], [1, 1, 0], [1, 1, 1]])
    salida2 = np.array([1, 1, 1, 0])



    while True:
        mo.output.append('-' * 60)
        contador_de_errores2 = 0
        for i in range(4):
            mo.output.append(pesos2)
            resultado2 = (entrada2[i]*pesos2).sum() > umbral2
            error2 = salida2[i] - resultado2
            if error2 != 0:
                contador_de_errores2 += 1
                pesos2 +=  entrada2[i] * tasa_de_aprendizaje2 * error2
        if contador_de_errores2 == 0:
            break

    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
