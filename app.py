import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
from prophet import Prophet
import streamlit as st
import plotly.express as px
from datetime import datetime

# Título do dashboard
st.title("📊 Projeção de Preços da Soja - Não-Me-Toque/RS")

# Função para raspar dados do CEPEA
def obter_dados_cepea():
    url = "https://www.cepea.org.br/br/indicador/soja.aspx"
    resp = requests.get(url)
    soup = BeautifulSoup(resp.content, 'html.parser')
    tabela = soup.find('table')

    if not tabela:
        st.error("❌ Não foi possível localizar a tabela de preços no site do CEPEA. A estrutura pode ter mudado.")
        return pd.DataFrame({'ds': [], 'y': []})

    linhas = tabela.find_all('tr')[1:]  # Ignora o cabeçalho
    datas, precos = [], []
    for linha in linhas:
        colunas = linha.find_all('td')
        if len(colunas) >= 2:
            data_str = colunas[0].text.strip()
            preco_str = colunas[1].text.strip().replace(',', '.').replace('R$', '')
            try:
                data = pd.to_datetime(data_str, dayfirst=True)
                preco = float(preco_str)
                datas.append(data)
                precos.append(preco)
            except:
                continue

    return pd.DataFrame({'ds': datas, 'y': precos}).sort_values('ds')

# Coleta de dados reais do CEPEA
data = obter_dados_cepea()

# Exibe gráfico histórico
st.subheader("Histórico de Preços Reais - Soja (60kg)")
fig_hist = px.line(data, x='ds', y='y', labels={'ds': 'Data', 'y': 'Preço (R$/saca)'})
st.plotly_chart(fig_hist)

# Modelagem preditiva com Prophet
model = Prophet()
model.fit(data)
futuro = model.make_future_dataframe(periods=12, freq='MS')
previsao = model.predict(futuro)

# Exibe projeção
st.subheader("Projeção para os próximos 12 meses")
fig_forecast = px.line(previsao, x='ds', y='yhat', labels={'ds': 'Data', 'yhat': 'Preço Projetado (R$/saca)'})
st.plotly_chart(fig_forecast)

# Tabela final
st.subheader("Tabela de Projeção")
st.dataframe(previsao[['ds', 'yhat']].tail(12).rename(columns={"ds": "Mês", "yhat": "Preço Projetado (R$/saca)"}))

st.markdown("Desenvolvido com ❤️ para Não-Me-Toque/RS. Explore mais soluções inteligentes em [https://gptonline.ai/](https://gptonline.ai/)")
