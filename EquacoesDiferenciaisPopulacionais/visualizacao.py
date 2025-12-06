"""
Módulo de Visualização Gráfica
===============================

Geração de gráficos avançados para análise de modelos populacionais:
- Trajetórias temporais
- Diagramas de fase
- Distribuições de probabilidade
- Análise de sensibilidade
- Comparação de modelos

Autor: Luiz Tiago Wilcke
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from typing import List, Tuple, Optional, Dict
import os


# Configuração de estilo global
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 11
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11


# Paleta de cores personalizada
CORES_WILCKE = [
    '#2E86AB',  # Azul royal
    '#A23B72',  # Rosa magenta
    '#F18F01',  # Laranja dourado
    '#C73E1D',  # Vermelho terracota
    '#3B1F2B',  # Marrom escuro
    '#45B69C',  # Verde água
    '#7768AE',  # Roxo lavanda
    '#EDB88B',  # Pêssego
    '#587291',  # Azul acinzentado
    '#2D3047',  # Azul noite
]


class VisualizadorPopulacional:
    """
    Classe principal para visualização de modelos populacionais.
    """
    
    def __init__(
        self,
        diretorio_saida: str = 'graficos',
        formato: str = 'png',
        dpi: int = 150
    ):
        """
        Inicializa o visualizador.
        
        Args:
            diretorio_saida: Diretório para salvar gráficos
            formato: Formato de saída ('png', 'pdf', 'svg')
            dpi: Resolução em pontos por polegada
        """
        self.diretorio = diretorio_saida
        self.formato = formato
        self.dpi = dpi
        
        # Criar diretório se não existir
        os.makedirs(diretorio_saida, exist_ok=True)
    
    def plotar_trajetoria_temporal(
        self,
        tempo: np.ndarray,
        populacao: np.ndarray,
        titulo: str = "Crescimento Populacional",
        xlabel: str = "Tempo (t)",
        ylabel: str = "População P(t)",
        label: str = None,
        cor: str = None,
        salvar: bool = True,
        nome_arquivo: str = "trajetoria_temporal"
    ) -> plt.Figure:
        """
        Plota trajetória temporal de população.
        """
        fig, ax = plt.subplots(figsize=(12, 7))
        
        cor = cor or CORES_WILCKE[0]
        ax.plot(tempo, populacao, color=cor, linewidth=2.5, label=label)
        
        ax.set_xlabel(xlabel, fontweight='bold')
        ax.set_ylabel(ylabel, fontweight='bold')
        ax.set_title(titulo, fontsize=18, fontweight='bold', pad=20)
        
        if label:
            ax.legend(loc='best', framealpha=0.9)
        
        ax.grid(True, alpha=0.3)
        ax.set_xlim(tempo[0], tempo[-1])
        
        # Formatação científica se necessário
        ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 4))
        
        plt.tight_layout()
        
        if salvar:
            caminho = os.path.join(self.diretorio, f"{nome_arquivo}.{self.formato}")
            fig.savefig(caminho, dpi=self.dpi, bbox_inches='tight')
            print(f"Gráfico salvo em: {caminho}")
        
        return fig
    
    def plotar_multiplas_trajetorias(
        self,
        tempo: np.ndarray,
        trajetorias: np.ndarray,
        titulo: str = "Simulações Monte Carlo",
        n_mostrar: int = 50,
        mostrar_estatisticas: bool = True,
        salvar: bool = True,
        nome_arquivo: str = "monte_carlo_trajetorias"
    ) -> plt.Figure:
        """
        Plota múltiplas trajetórias de simulação Monte Carlo.
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        
        n_sim = min(n_mostrar, trajetorias.shape[0])
        
        # Plotar trajetórias individuais
        for i in range(n_sim):
            ax.plot(tempo, trajetorias[i, :], 
                   color=CORES_WILCKE[0], alpha=0.15, linewidth=0.8)
        
        if mostrar_estatisticas:
            media = np.mean(trajetorias, axis=0)
            std = np.std(trajetorias, axis=0)
            p5 = np.percentile(trajetorias, 5, axis=0)
            p95 = np.percentile(trajetorias, 95, axis=0)
            
            # Banda de confiança
            ax.fill_between(tempo, p5, p95, alpha=0.3, 
                           color=CORES_WILCKE[1], label='IC 90%')
            ax.fill_between(tempo, media - std, media + std, alpha=0.4,
                           color=CORES_WILCKE[2], label='±1σ')
            
            # Média
            ax.plot(tempo, media, color=CORES_WILCKE[3], 
                   linewidth=3, label='Média', linestyle='--')
        
        ax.set_xlabel("Tempo (t)", fontweight='bold')
        ax.set_ylabel("População P(t)", fontweight='bold')
        ax.set_title(titulo, fontsize=18, fontweight='bold', pad=20)
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if salvar:
            caminho = os.path.join(self.diretorio, f"{nome_arquivo}.{self.formato}")
            fig.savefig(caminho, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plotar_comparacao_modelos(
        self,
        tempo: np.ndarray,
        solucoes: Dict[str, np.ndarray],
        titulo: str = "Comparação de Modelos Populacionais",
        salvar: bool = True,
        nome_arquivo: str = "comparacao_modelos"
    ) -> plt.Figure:
        """
        Compara diferentes modelos no mesmo gráfico.
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        
        for i, (nome, sol) in enumerate(solucoes.items()):
            cor = CORES_WILCKE[i % len(CORES_WILCKE)]
            ax.plot(tempo, sol, color=cor, linewidth=2.5, label=nome)
        
        ax.set_xlabel("Tempo (t)", fontweight='bold')
        ax.set_ylabel("População P(t)", fontweight='bold')
        ax.set_title(titulo, fontsize=18, fontweight='bold', pad=20)
        ax.legend(loc='best', framealpha=0.9, ncol=2)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if salvar:
            caminho = os.path.join(self.diretorio, f"{nome_arquivo}.{self.formato}")
            fig.savefig(caminho, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plotar_diagrama_fase(
        self,
        P: np.ndarray,
        dP_dt: np.ndarray,
        titulo: str = "Diagrama de Fase",
        pontos_equilibrio: List[float] = None,
        salvar: bool = True,
        nome_arquivo: str = "diagrama_fase"
    ) -> plt.Figure:
        """
        Plota diagrama de fase (P vs dP/dt).
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        ax.plot(P, dP_dt, color=CORES_WILCKE[0], linewidth=2.5)
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=1)
        
        # Marcar pontos de equilíbrio
        if pontos_equilibrio:
            for eq in pontos_equilibrio:
                ax.axvline(x=eq, color=CORES_WILCKE[3], 
                          linestyle=':', linewidth=2, alpha=0.7)
                ax.plot(eq, 0, 'o', color=CORES_WILCKE[3], 
                       markersize=12, markeredgecolor='black')
        
        ax.set_xlabel("População P", fontweight='bold')
        ax.set_ylabel("dP/dt", fontweight='bold')
        ax.set_title(titulo, fontsize=18, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if salvar:
            caminho = os.path.join(self.diretorio, f"{nome_arquivo}.{self.formato}")
            fig.savefig(caminho, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plotar_campo_vetorial(
        self,
        intervalo_P: Tuple[float, float],
        intervalo_Q: Tuple[float, float],
        campo: callable,
        n_pontos: int = 20,
        titulo: str = "Campo Vetorial",
        trajetoria: Tuple[np.ndarray, np.ndarray] = None,
        salvar: bool = True,
        nome_arquivo: str = "campo_vetorial"
    ) -> plt.Figure:
        """
        Plota campo vetorial para sistema 2D (ex: Lotka-Volterra).
        """
        fig, ax = plt.subplots(figsize=(12, 10))
        
        P = np.linspace(intervalo_P[0], intervalo_P[1], n_pontos)
        Q = np.linspace(intervalo_Q[0], intervalo_Q[1], n_pontos)
        PP, QQ = np.meshgrid(P, Q)
        
        # Calcular campo vetorial
        dP = np.zeros_like(PP)
        dQ = np.zeros_like(QQ)
        
        for i in range(n_pontos):
            for j in range(n_pontos):
                resultado = campo(0, [PP[i, j], QQ[i, j]])
                dP[i, j] = resultado[0]
                dQ[i, j] = resultado[1]
        
        # Normalizar para visualização
        magnitude = np.sqrt(dP**2 + dQ**2)
        dP_norm = dP / (magnitude + 1e-10)
        dQ_norm = dQ / (magnitude + 1e-10)
        
        # Plotar campo
        ax.quiver(PP, QQ, dP_norm, dQ_norm, magnitude, 
                 cmap='viridis', alpha=0.8)
        
        # Plotar trajetória se fornecida
        if trajetoria is not None:
            P_traj, Q_traj = trajetoria
            ax.plot(P_traj, Q_traj, color=CORES_WILCKE[3], 
                   linewidth=2.5, label='Trajetória')
            ax.plot(P_traj[0], Q_traj[0], 'go', markersize=10, label='Início')
            ax.plot(P_traj[-1], Q_traj[-1], 'rs', markersize=10, label='Fim')
            ax.legend()
        
        ax.set_xlabel("Presas P", fontweight='bold')
        ax.set_ylabel("Predadores Q", fontweight='bold')
        ax.set_title(titulo, fontsize=18, fontweight='bold', pad=20)
        
        plt.colorbar(ax.collections[0], ax=ax, label='Magnitude')
        plt.tight_layout()
        
        if salvar:
            caminho = os.path.join(self.diretorio, f"{nome_arquivo}.{self.formato}")
            fig.savefig(caminho, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plotar_distribuicao(
        self,
        valores: np.ndarray,
        titulo: str = "Distribuição de Probabilidade",
        xlabel: str = "Valor",
        mostrar_kde: bool = True,
        mostrar_hist: bool = True,
        salvar: bool = True,
        nome_arquivo: str = "distribuicao"
    ) -> plt.Figure:
        """
        Plota histograma e/ou KDE de uma distribuição.
        """
        from scipy import stats
        
        fig, ax = plt.subplots(figsize=(12, 7))
        
        if mostrar_hist:
            ax.hist(valores, bins=50, density=True, alpha=0.6,
                   color=CORES_WILCKE[0], edgecolor='white', label='Histograma')
        
        if mostrar_kde:
            kde = stats.gaussian_kde(valores)
            x = np.linspace(valores.min(), valores.max(), 200)
            ax.plot(x, kde(x), color=CORES_WILCKE[3], 
                   linewidth=2.5, label='KDE')
            ax.fill_between(x, kde(x), alpha=0.2, color=CORES_WILCKE[3])
        
        # Estatísticas
        media = np.mean(valores)
        mediana = np.median(valores)
        
        ax.axvline(media, color=CORES_WILCKE[1], linestyle='--', 
                  linewidth=2, label=f'Média = {media:.4f}')
        ax.axvline(mediana, color=CORES_WILCKE[2], linestyle=':',
                  linewidth=2, label=f'Mediana = {mediana:.4f}')
        
        ax.set_xlabel(xlabel, fontweight='bold')
        ax.set_ylabel("Densidade", fontweight='bold')
        ax.set_title(titulo, fontsize=18, fontweight='bold', pad=20)
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if salvar:
            caminho = os.path.join(self.diretorio, f"{nome_arquivo}.{self.formato}")
            fig.savefig(caminho, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plotar_sensibilidade_sobol(
        self,
        indices_S1: Dict[str, float],
        indices_ST: Dict[str, float],
        titulo: str = "Análise de Sensibilidade de Sobol",
        salvar: bool = True,
        nome_arquivo: str = "sensibilidade_sobol"
    ) -> plt.Figure:
        """
        Plota índices de sensibilidade de Sobol.
        """
        fig, ax = plt.subplots(figsize=(12, 7))
        
        nomes = list(indices_S1.keys())
        n = len(nomes)
        x = np.arange(n)
        largura = 0.35
        
        s1_vals = [indices_S1[nome] for nome in nomes]
        st_vals = [indices_ST[nome] for nome in nomes]
        
        ax.bar(x - largura/2, s1_vals, largura, label='S₁ (Primeira Ordem)',
               color=CORES_WILCKE[0], edgecolor='white')
        ax.bar(x + largura/2, st_vals, largura, label='Sₜ (Total)',
               color=CORES_WILCKE[1], edgecolor='white')
        
        ax.set_xlabel("Parâmetros", fontweight='bold')
        ax.set_ylabel("Índice de Sensibilidade", fontweight='bold')
        ax.set_title(titulo, fontsize=18, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(nomes)
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if salvar:
            caminho = os.path.join(self.diretorio, f"{nome_arquivo}.{self.formato}")
            fig.savefig(caminho, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plotar_superficie_3d(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray,
        titulo: str = "Superfície de Resposta",
        xlabel: str = "Parâmetro 1",
        ylabel: str = "Parâmetro 2",
        zlabel: str = "Resposta",
        salvar: bool = True,
        nome_arquivo: str = "superficie_3d"
    ) -> plt.Figure:
        """
        Plota superfície 3D.
        """
        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        surf = ax.plot_surface(X, Y, Z, cmap='viridis', 
                               edgecolor='none', alpha=0.9)
        
        ax.set_xlabel(xlabel, fontweight='bold', labelpad=10)
        ax.set_ylabel(ylabel, fontweight='bold', labelpad=10)
        ax.set_zlabel(zlabel, fontweight='bold', labelpad=10)
        ax.set_title(titulo, fontsize=18, fontweight='bold', pad=20)
        
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label=zlabel)
        
        if salvar:
            caminho = os.path.join(self.diretorio, f"{nome_arquivo}.{self.formato}")
            fig.savefig(caminho, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plotar_heatmap_espacial(
        self,
        x: np.ndarray,
        tempo: np.ndarray,
        P: np.ndarray,
        titulo: str = "Evolução Espacial-Temporal",
        salvar: bool = True,
        nome_arquivo: str = "heatmap_espacial"
    ) -> plt.Figure:
        """
        Plota heatmap de evolução espacial-temporal.
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        
        im = ax.imshow(P, aspect='auto', origin='lower',
                       extent=[x[0], x[-1], tempo[0], tempo[-1]],
                       cmap='plasma')
        
        ax.set_xlabel("Posição x", fontweight='bold')
        ax.set_ylabel("Tempo t", fontweight='bold')
        ax.set_title(titulo, fontsize=18, fontweight='bold', pad=20)
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("População P(x,t)", fontweight='bold')
        
        plt.tight_layout()
        
        if salvar:
            caminho = os.path.join(self.diretorio, f"{nome_arquivo}.{self.formato}")
            fig.savefig(caminho, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def criar_painel_resumo(
        self,
        tempo: np.ndarray,
        trajetorias: np.ndarray,
        titulo: str = "Painel de Análise Populacional",
        salvar: bool = True,
        nome_arquivo: str = "painel_resumo"
    ) -> plt.Figure:
        """
        Cria painel com múltiplos gráficos de resumo.
        """
        from scipy import stats
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Trajetórias
        ax1 = axes[0, 0]
        n_mostrar = min(30, trajetorias.shape[0])
        for i in range(n_mostrar):
            ax1.plot(tempo, trajetorias[i, :], color=CORES_WILCKE[0], 
                    alpha=0.2, linewidth=0.8)
        media = np.mean(trajetorias, axis=0)
        ax1.plot(tempo, media, color=CORES_WILCKE[3], linewidth=3, label='Média')
        ax1.set_xlabel("Tempo")
        ax1.set_ylabel("População")
        ax1.set_title("Trajetórias Estocásticas", fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Distribuição final
        ax2 = axes[0, 1]
        valores_finais = trajetorias[:, -1]
        ax2.hist(valores_finais, bins=40, density=True, alpha=0.7,
                color=CORES_WILCKE[1], edgecolor='white')
        kde = stats.gaussian_kde(valores_finais)
        x = np.linspace(valores_finais.min(), valores_finais.max(), 100)
        ax2.plot(x, kde(x), color=CORES_WILCKE[3], linewidth=2.5)
        ax2.set_xlabel("População Final")
        ax2.set_ylabel("Densidade")
        ax2.set_title("Distribuição no Tempo Final", fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # 3. Evolução da média e desvio
        ax3 = axes[1, 0]
        desvio = np.std(trajetorias, axis=0)
        ax3.fill_between(tempo, media - 2*desvio, media + 2*desvio,
                        alpha=0.3, color=CORES_WILCKE[2], label='±2σ')
        ax3.fill_between(tempo, media - desvio, media + desvio,
                        alpha=0.5, color=CORES_WILCKE[1], label='±1σ')
        ax3.plot(tempo, media, color=CORES_WILCKE[0], linewidth=2.5, label='Média')
        ax3.set_xlabel("Tempo")
        ax3.set_ylabel("População")
        ax3.set_title("Média ± Desvio Padrão", fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Coeficiente de variação
        ax4 = axes[1, 1]
        cv = desvio / (media + 1e-10)
        ax4.plot(tempo, cv, color=CORES_WILCKE[4], linewidth=2.5)
        ax4.set_xlabel("Tempo")
        ax4.set_ylabel("CV = σ/μ")
        ax4.set_title("Coeficiente de Variação", fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        fig.suptitle(titulo, fontsize=20, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if salvar:
            caminho = os.path.join(self.diretorio, f"{nome_arquivo}.{self.formato}")
            fig.savefig(caminho, dpi=self.dpi, bbox_inches='tight')
        
        return fig


# =============================================================================
# FUNÇÕES DE CONVENIÊNCIA
# =============================================================================

def plotar_rapido(
    tempo: np.ndarray,
    populacao: np.ndarray,
    titulo: str = "Crescimento Populacional",
    salvar_como: str = None
):
    """
    Função rápida para plotar trajetória.
    """
    visualizador = VisualizadorPopulacional()
    fig = visualizador.plotar_trajetoria_temporal(
        tempo, populacao, titulo, 
        salvar=salvar_como is not None,
        nome_arquivo=salvar_como or "temp"
    )
    plt.show()
    return fig
