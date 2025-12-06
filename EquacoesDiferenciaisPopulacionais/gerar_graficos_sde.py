
import numpy as np
import equacoes_estocasticas as es
from visualizacao import VisualizadorPopulacional
import os
import pandas as pd

def salvar_resultados(resultado, nome_base):
    """Salva resultados numéricos em CSV."""
    os.makedirs('resultados', exist_ok=True)
    
    # DataFrame com estatísticas
    df_stats = pd.DataFrame({
        'tempo': resultado.tempo,
        'media': resultado.media,
        'variancia': resultado.variancia,
        'percentil_5': resultado.percentis[5],
        'percentil_95': resultado.percentis[95]
    })
    
    caminho_stats = os.path.join('resultados', f"{nome_base}_estatisticas.csv")
    df_stats.to_csv(caminho_stats, index=False)
    print(f"  Resultados salvos em: {caminho_stats}")

def gerar_graficos():
    print("=== Gerando Gráficos para SDEs ===")
    
    # Configuração
    viz = VisualizadorPopulacional(diretorio_saida='graficos_sde')
    n_simulacoes = 200
    tempo_final = 20.0
    dt = 0.05
    
    # 1. SDE Browniano (Logístico)
    print("\n[1/4] Simulando SDE Browniano...")
    model_brown = es.SDEPopulacionalBrowniano(
        taxa_crescimento=0.1,
        capacidade_suporte=1000.0,
        volatilidade=0.05,
        populacao_inicial=100.0
    )
    sim_brown = es.SimuladorSDE(model_brown, metodo='euler_maruyama', semente=42)
    res_brown = sim_brown.simular(tempo_final, dt, n_simulacoes)
    
    viz.criar_painel_resumo(
        res_brown.tempo, 
        res_brown.trajetorias,
        titulo="Crescimento Logístico com Ruído Browniano",
        nome_arquivo="sde_browniano_painel"
    )
    salvar_resultados(res_brown, "sde_browniano")
    
    # 2. Ornstein-Uhlenbeck
    print("\n[2/4] Simulando Ornstein-Uhlenbeck...")
    model_ou = es.ProcessoOrnsteinUhlenbeck(
        taxa_reversao=0.5,
        media_longo_prazo=500.0,
        volatilidade=50.0,
        populacao_inicial=200.0
    )
    sim_ou = es.SimuladorSDE(model_ou, metodo='euler_maruyama', semente=42)
    res_ou = sim_ou.simular(tempo_final, dt, n_simulacoes)
    
    viz.criar_painel_resumo(
        res_ou.tempo, 
        res_ou.trajetorias,
        titulo="Processo de Ornstein-Uhlenbeck",
        nome_arquivo="sde_ou_painel"
    )
    salvar_resultados(res_ou, "sde_ou")

    # 3. Jump-Diffusion (Merton)
    print("\n[3/4] Simulando Jump-Diffusion...")
    model_jump = es.SDEComSaltosPoisson(
        taxa_crescimento=0.05,
        capacidade_suporte=1000.0,
        volatilidade=0.05,
        intensidade_saltos=0.5,
        media_salto=-0.1,  # Saltos negativos (catástrofes)
        desvio_salto=0.05,
        populacao_inicial=500.0
    )
    sim_jump = es.SimuladorSDE(model_jump, metodo='euler_maruyama', semente=42)
    res_jump = sim_jump.simular(tempo_final, dt, n_simulacoes)
    
    viz.criar_painel_resumo(
        res_jump.tempo, 
        res_jump.trajetorias,
        titulo="Crescimento com Saltos (Jump-Diffusion)",
        nome_arquivo="sde_jump_painel"
    )
    salvar_resultados(res_jump, "sde_jump")
    
    # 4. Ruído Colorido
    print("\n[4/4] Simulando Ruído Colorido...")
    model_color = es.SDERuidoColorido(
        taxa_crescimento=0.1,
        capacidade_suporte=1000.0,
        intensidade_ruido=0.08,
        tempo_correlacao=2.0,
        populacao_inicial=100.0
    )
    sim_color = es.SimuladorSDE(model_color, metodo='euler_maruyama', semente=42)
    res_color = sim_color.simular(tempo_final, dt, n_simulacoes)
    
    viz.criar_painel_resumo(
        res_color.tempo, 
        res_color.trajetorias,
        titulo="Crescimento com Ruído Colorido (Ornstein-Uhlenbeck Noise)",
        nome_arquivo="sde_colorido_painel"
    )
    salvar_resultados(res_color, "sde_colorido")

    # Comparação de Médias
    print("\nGerando gráfico comparativo...")
    viz.plotar_comparacao_modelos(
        res_brown.tempo,
        {
            'Browniano': res_brown.media,
            'Ornstein-Uhlenbeck': res_ou.media,
            'Jump-Diffusion': res_jump.media,
            'Ruído Colorido': res_color.media
        },
        titulo="Comparação das Médias Populacionais",
        nome_arquivo="comparacao_modelos_sde"
    )

    print("\n=== Gráficos gerados em 'graficos_sde' e dados em 'resultados' ===")

if __name__ == "__main__":
    gerar_graficos()
