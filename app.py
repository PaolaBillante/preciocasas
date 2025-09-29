# app.py



import streamlit as st
import joblib
import numpy as np

st.title("Calculadora de precio de vivienda")
st.write("Introduce los datos para estimar el precio de la casa.")


# Entradas
habitaciones = st.number_input("Número de habitaciones", min_value=1, max_value=10, value=3)
situacion = st.selectbox("Situación de la casa", ("Centro", "Periferia", "Rural"))
pais = st.text_input("País donde se sitúa la vivienda", "España")
pueblo = st.text_input("Pueblo o ciudad", "Madrid")

# Cargar modelo entrenado
@st.cache_resource
def cargar_modelo():
	return joblib.load("mejor_modelo.pkl")
modelo = cargar_modelo()


# Codificación simple (ajusta si tu modelo usa otra)
mapa_situacion = {"Centro": 0, "Periferia": 1, "Rural": 2}
# Codificar país y pueblo como hash simple (solo para ejemplo, ajusta según tu modelo real)
def codificar_texto(texto):
	return abs(hash(texto)) % 1000

entrada = np.array([[habitaciones, mapa_situacion[situacion], codificar_texto(pais), codificar_texto(pueblo)]])

if st.button("Calcular precio estimado"):
	pred = modelo.predict(entrada)[0]
	st.success(f"Precio estimado: € {pred:,.0f}")
