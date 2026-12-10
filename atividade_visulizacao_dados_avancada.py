import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import gaussian_kde
from dash import Dash, dcc, html, Input, Output

df = pd.read_csv('ecommerce_estatistica.csv')

# Opções para o filtro interativo de Gênero
opcoes_genero = [{'label': 'Todos os Gêneros', 'value': 'Todos'}] + [
    {'label': genero, 'value': genero} for genero in sorted(df['Gênero'].unique())
]

def cria_graficos(genero_selecionado='Todos'):
    # Filtra o DataFrame caso um gênero específico seja escolhido
    if genero_selecionado and genero_selecionado != 'Todos':
        df_filtrado = df[df['Gênero'] == genero_selecionado]
    else:
        df_filtrado = df

    # Histograma de Nota
    fig_hist = px.histogram(
        df_filtrado,
        x='Nota',
        nbins=20,
        title='Histograma de Notas dos Produtos',
        labels={'Nota': 'Nota'},
        color_discrete_sequence=['#4C72B0']
    )
    fig_hist.update_layout(yaxis_title='Quantidade', bargap=0.05)

    # Dispersão: Preço vs Desconto
    fig_disp = px.scatter(
        df_filtrado,
        x='Preço',
        y='Desconto',
        hover_data=['Título', 'Marca'],
        title='Relação entre Preço e Percentual de Desconto dos Produtos',
        labels={'Preço': 'Preço (R$)', 'Desconto': 'Desconto (%)'},
        color_discrete_sequence=['#4C72B0'],
        opacity=0.75
    )

    # Mapa de Calor da Correlação
    colunas_corr = [
        'Nota', 'N_Avaliações', 'Desconto', 'Preço',
        'Qtd_Vendidos_Cod', 'Marca_Freq', 'Material_Freq'
    ]
    df_corr = df_filtrado[colunas_corr].corr().round(2)
    fig_heatmap = px.imshow(
        df_corr,
        text_auto=True,
        aspect='auto',
        color_continuous_scale='RdBu_r',
        zmin=-1,
        zmax=1,
        title='Mapa de Calor da Correlação entre Variáveis'
    )

    # Barras: Top 10 Materiais Mais Frequentes
    top_materiais = df_filtrado['Material'].value_counts().head(10).reset_index()
    top_materiais.columns = ['Material', 'Quantidade']
    fig_barras = px.bar(
        top_materiais,
        x='Material',
        y='Quantidade',
        title='Top 10 Materiais Mais Frequentes nos Produtos',
        labels={'Material': 'Material', 'Quantidade': 'Quantidade de Produtos'},
        color_discrete_sequence=['#4C72B0']
    )

    # Pizza: Proporção de Produtos por Temporada (agrupando < 10 em 'Outros')
    contagem_temp = df_filtrado['Temporada'].value_counts()
    principais_temp = contagem_temp[contagem_temp >= 10].copy()
    outros_soma = contagem_temp[contagem_temp < 10].sum()
    if outros_soma > 0:
        principais_temp['Outros'] = outros_soma

    df_pizza = principais_temp.reset_index()
    df_pizza.columns = ['Temporada', 'Quantidade']
    fig_pizza = px.pie(
        df_pizza,
        names='Temporada',
        values='Quantidade',
        title='Proporção de Produtos por Temporada'
    )

    # Densidade de Distribuição dos Preços
    fig_densidade = go.Figure()
    if len(df_filtrado) >= 2 and df_filtrado['Preço'].nunique() > 1:
        kde = gaussian_kde(df_filtrado['Preço'])
        x_vals = np.linspace(df_filtrado['Preço'].min(), df_filtrado['Preço'].max(), 200)
        y_vals = kde(x_vals)
        fig_densidade.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                fill='tozeroy',
                mode='lines',
                line=dict(color='#4C72B0'),
                name='Densidade'
            )
        )
    fig_densidade.update_layout(
        title='Densidade de Distribuição dos Preços',
        xaxis_title='Preço (R$)',
        yaxis_title='Densidade'
    )

    # Regressão: Número de Avaliações x Quantidade Vendida
    fig_regressao = go.Figure()
    fig_regressao.add_trace(
        go.Scatter(
            x=df_filtrado['N_Avaliações'],
            y=df_filtrado['Qtd_Vendidos_Cod'],
            mode='markers',
            name='Produtos',
            marker=dict(color='#4C72B0', opacity=0.6)
        )
    )
    if len(df_filtrado) >= 2 and df_filtrado['N_Avaliações'].nunique() > 1:
        coef_angular, intercepto = np.polyfit(
            df_filtrado['N_Avaliações'], df_filtrado['Qtd_Vendidos_Cod'], 1
        )
        x_reg = np.linspace(
            df_filtrado['N_Avaliações'].min(), df_filtrado['N_Avaliações'].max(), 100
        )
        y_reg = coef_angular * x_reg + intercepto
        fig_regressao.add_trace(
            go.Scatter(
                x=x_reg,
                y=y_reg,
                mode='lines',
                name='Linha de Regressão',
                line=dict(color='red', width=2.5)
            )
        )
    fig_regressao.update_layout(
        title='Número de Avaliações x Quantidade Vendida',
        xaxis_title='Número de Avaliações',
        yaxis_title='Quantidade Vendida'
    )

    return (
        fig_hist,
        fig_disp,
        fig_heatmap,
        fig_barras,
        fig_pizza,
        fig_densidade,
        fig_regressao
    )


# Criação da Aplicação Dash
def cria_app():
    app = Dash(__name__)

    app.layout = html.Div(
        style={'maxWidth': '1100px', 'margin': '0 auto', 'padding': '20px', 'fontFamily': 'Arial, sans-serif'},
        children=[
            html.H1('Dashboard Estatístico de E-commerce', style={'textAlign': 'center'}),
            html.P(
                'Análise interativa de notas, preços, descontos, materiais, temporadas e vendas.',
                style={'textAlign': 'center', 'color': '#555'}
            ),
            html.Hr(),

            # Filtro interativo
            html.Div(
                style={'marginBottom': '20px'},
                children=[
                    html.Label('Filtrar por Gênero:', style={'fontWeight': 'bold'}),
                    dcc.Dropdown(
                        id='filtro-genero',
                        options=opcoes_genero,
                        value='Todos',
                        clearable=False
                    )
                ]
            ),

            # Graficos do modulo anterior
            dcc.Graph(id='grafico-histograma'),
            dcc.Graph(id='grafico-dispersao'),
            dcc.Graph(id='grafico-heatmap'),
            dcc.Graph(id='grafico-barras'),
            dcc.Graph(id='grafico-pizza'),
            dcc.Graph(id='grafico-densidade'),
            dcc.Graph(id='grafico-regressao')
        ]
    )

    @app.callback(
        [
            Output('grafico-histograma', 'figure'),
            Output('grafico-dispersao', 'figure'),
            Output('grafico-heatmap', 'figure'),
            Output('grafico-barras', 'figure'),
            Output('grafico-pizza', 'figure'),
            Output('grafico-densidade', 'figure'),
            Output('grafico-regressao', 'figure')
        ],
        [Input('filtro-genero', 'value')]
    )
    def atualiza_dashboard(genero_selecionado):
        return cria_graficos(genero_selecionado)

    return app


if __name__ == '__main__':
    app = cria_app()
    app.run(debug=True, port=8050)