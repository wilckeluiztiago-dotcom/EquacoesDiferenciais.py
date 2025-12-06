"""
Módulo Gerador de PDF
======================

Geração de documento PDF com teoria matemática rigorosa
das equações diferenciais populacionais.

Autor: Luiz Tiago Wilcke
"""

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, ListFlowable, ListItem
)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import os
from datetime import datetime


class GeradorPDFMatematico:
    """
    Gerador de Documento PDF com Teoria Matemática
    ================================================
    
    Gera documento acadêmico completo com:
    - Fundamentação teórica
    - Definições e teoremas
    - Equações diferenciais
    - Análise de estabilidade
    - Referências
    """
    
    def __init__(
        self,
        arquivo_saida: str = "documentos/teoria_matematica_wilcke.pdf",
        autor: str = "Luiz Tiago Wilcke",
        titulo: str = "Equações Diferenciais Avançadas para Crescimento Populacional"
    ):
        """
        Inicializa o gerador de PDF.
        
        Args:
            arquivo_saida: Caminho do arquivo PDF
            autor: Nome do autor
            titulo: Título do documento
        """
        self.arquivo = arquivo_saida
        self.autor = autor
        self.titulo = titulo
        
        # Criar diretório se necessário
        os.makedirs(os.path.dirname(arquivo_saida), exist_ok=True)
        
        # Estilos
        self.estilos = getSampleStyleSheet()
        self._configurar_estilos()
        
        # Elementos do documento
        self.elementos = []
    
    def _configurar_estilos(self):
        """Configura estilos personalizados."""
        # Título principal
        self.estilos.add(ParagraphStyle(
            name='TituloPrincipal',
            parent=self.estilos['Heading1'],
            fontSize=24,
            spaceAfter=30,
            alignment=TA_CENTER,
            textColor=colors.HexColor('#2E86AB')
        ))
        
        # Subtítulo
        self.estilos.add(ParagraphStyle(
            name='Subtitulo',
            parent=self.estilos['Heading2'],
            fontSize=18,
            spaceBefore=20,
            spaceAfter=15,
            textColor=colors.HexColor('#A23B72')
        ))
        
        # Seção
        self.estilos.add(ParagraphStyle(
            name='Secao',
            parent=self.estilos['Heading3'],
            fontSize=14,
            spaceBefore=15,
            spaceAfter=10,
            textColor=colors.HexColor('#3B1F2B')
        ))
        
        # Corpo
        self.estilos.add(ParagraphStyle(
            name='Corpo',
            parent=self.estilos['Normal'],
            fontSize=11,
            leading=16,
            alignment=TA_JUSTIFY,
            spaceAfter=10
        ))
        
        # Equação
        self.estilos.add(ParagraphStyle(
            name='Equacao',
            parent=self.estilos['Normal'],
            fontSize=12,
            leading=18,
            alignment=TA_CENTER,
            spaceBefore=15,
            spaceAfter=15,
            textColor=colors.HexColor('#2D3047'),
            fontName='Courier'
        ))
        
        # Definição
        self.estilos.add(ParagraphStyle(
            name='Definicao',
            parent=self.estilos['Normal'],
            fontSize=11,
            leading=16,
            leftIndent=20,
            rightIndent=20,
            spaceBefore=10,
            spaceAfter=10,
            backColor=colors.HexColor('#F5F5F5'),
            borderPadding=10
        ))
        
        # Autor
        self.estilos.add(ParagraphStyle(
            name='Autor',
            parent=self.estilos['Normal'],
            fontSize=14,
            alignment=TA_CENTER,
            spaceBefore=10,
            spaceAfter=5
        ))
    
    def adicionar_capa(self):
        """Adiciona página de capa."""
        # Espaço superior
        self.elementos.append(Spacer(1, 5*cm))
        
        # Título
        self.elementos.append(Paragraph(self.titulo, self.estilos['TituloPrincipal']))
        self.elementos.append(Spacer(1, 1*cm))
        
        # Subtítulo
        subtitulo = "Modelos Estocásticos, Fracionários e Integro-Diferenciais"
        self.elementos.append(Paragraph(subtitulo, self.estilos['Subtitulo']))
        self.elementos.append(Spacer(1, 3*cm))
        
        # Autor
        self.elementos.append(Paragraph(f"<b>Autor:</b> {self.autor}", self.estilos['Autor']))
        self.elementos.append(Spacer(1, 1*cm))
        
        # Data
        data = datetime.now().strftime("%d de %B de %Y")
        self.elementos.append(Paragraph(f"<b>Data:</b> {data}", self.estilos['Autor']))
        
        self.elementos.append(PageBreak())
    
    def adicionar_resumo(self):
        """Adiciona resumo do documento."""
        self.elementos.append(Paragraph("Resumo", self.estilos['Subtitulo']))
        
        resumo = """
        Este documento apresenta uma fundamentação matemática rigorosa de novos modelos 
        de equações diferenciais para crescimento populacional. São introduzidos quatro 
        modelos inovadores desenvolvidos pelo autor:
        <br/><br/>
        <b>1. Modelo Wilcke-Estocástico com Saltos de Lévy:</b> Extensão do modelo logístico 
        incorporando ruído Browniano e processos de Lévy para capturar eventos extremos.
        <br/><br/>
        <b>2. Modelo Wilcke-Memória:</b> Equação integro-diferencial que considera o histórico 
        completo da população através de kernels de memória.
        <br/><br/>
        <b>3. Modelo Wilcke-Fracionário:</b> Utiliza derivadas fracionárias de Caputo de 
        múltiplas ordens para capturar dinâmica anômala.
        <br/><br/>
        <b>4. Modelo Wilcke-Acoplado:</b> Sistema de equações diferenciais parciais 
        estocásticas para populações espacialmente distribuídas.
        <br/><br/>
        São apresentados os fundamentos teóricos, propriedades analíticas, análise de 
        estabilidade e métodos numéricos para cada modelo.
        """
        self.elementos.append(Paragraph(resumo, self.estilos['Corpo']))
        self.elementos.append(PageBreak())
    
    def adicionar_introducao(self):
        """Adiciona seção de introdução."""
        self.elementos.append(Paragraph("1. Introdução", self.estilos['Subtitulo']))
        
        intro = """
        A modelagem matemática do crescimento populacional tem uma longa história, 
        começando com o modelo exponencial de Malthus (1798) e o modelo logístico 
        de Verhulst (1838). Estes modelos clássicos, embora fundamentais, não capturam 
        adequadamente diversos fenômenos observados em populações reais, como:
        <br/><br/>
        • Flutuações aleatórias devido a fatores ambientais
        <br/>
        • Eventos catastróficos (epidemias, desastres naturais)
        <br/>
        • Efeitos de memória e dependência histórica
        <br/>
        • Dinâmica anômala com múltiplas escalas temporais
        <br/>
        • Heterogeneidade espacial
        <br/><br/>
        Neste trabalho, desenvolvemos uma nova família de modelos que abordam estas 
        limitações utilizando ferramentas avançadas da matemática moderna: cálculo 
        estocástico, processos de Lévy, cálculo fracionário e equações integro-diferenciais.
        """
        self.elementos.append(Paragraph(intro, self.estilos['Corpo']))
        self.elementos.append(Spacer(1, 0.5*cm))
    
    def adicionar_modelos_classicos(self):
        """Adiciona seção sobre modelos clássicos."""
        self.elementos.append(Paragraph("2. Modelos Clássicos", self.estilos['Subtitulo']))
        
        # Malthus
        self.elementos.append(Paragraph("2.1 Modelo Malthusiano", self.estilos['Secao']))
        texto = """
        O modelo de crescimento exponencial de Malthus é a forma mais simples de 
        modelar populações. Assume taxa de crescimento proporcional ao tamanho atual:
        """
        self.elementos.append(Paragraph(texto, self.estilos['Corpo']))
        
        eq = "dP/dt = r·P(t)"
        self.elementos.append(Paragraph(eq, self.estilos['Equacao']))
        
        texto2 = """
        onde r é a taxa intrínseca de crescimento. A solução analítica é:
        """
        self.elementos.append(Paragraph(texto2, self.estilos['Corpo']))
        
        eq2 = "P(t) = P₀·exp(r·t)"
        self.elementos.append(Paragraph(eq2, self.estilos['Equacao']))
        
        # Logístico
        self.elementos.append(Paragraph("2.2 Modelo Logístico de Verhulst", self.estilos['Secao']))
        texto3 = """
        Para incluir limitação de recursos, Verhulst introduziu o modelo logístico 
        com capacidade de suporte K:
        """
        self.elementos.append(Paragraph(texto3, self.estilos['Corpo']))
        
        eq3 = "dP/dt = r·P(t)·(1 - P(t)/K)"
        self.elementos.append(Paragraph(eq3, self.estilos['Equacao']))
        
        texto4 = """
        Este modelo possui dois pontos de equilíbrio: P* = 0 (instável) e P* = K (estável). 
        A solução analítica é dada pela curva sigmoide:
        """
        self.elementos.append(Paragraph(texto4, self.estilos['Corpo']))
        
        eq4 = "P(t) = K / (1 + ((K-P₀)/P₀)·exp(-r·t))"
        self.elementos.append(Paragraph(eq4, self.estilos['Equacao']))
        
        self.elementos.append(Spacer(1, 0.5*cm))
    
    def adicionar_modelo_wilcke_estocastico(self):
        """Adiciona seção do modelo Wilcke-Estocástico."""
        self.elementos.append(PageBreak())
        self.elementos.append(Paragraph("3. Modelo Wilcke-Estocástico com Saltos de Lévy", 
                                        self.estilos['Subtitulo']))
        
        intro = """
        <b>Definição 3.1 (Modelo Wilcke-Estocástico):</b> Seja (Ω, F, P) um espaço de 
        probabilidade filtrado. O modelo Wilcke-Estocástico é definido pela equação 
        diferencial estocástica:
        """
        self.elementos.append(Paragraph(intro, self.estilos['Definicao']))
        
        eq = "dP(t) = r·P(t)·(1 - P(t)/K)·dt + σ·P(t)·dW(t) + γ·P(t⁻)·dL(t)"
        self.elementos.append(Paragraph(eq, self.estilos['Equacao']))
        
        descricao = """
        onde:
        <br/>• W(t) é um movimento Browniano padrão (processo de Wiener)
        <br/>• L(t) é um processo de Lévy α-estável
        <br/>• σ é a volatilidade do ruído contínuo
        <br/>• γ é a intensidade dos saltos
        <br/>• P(t⁻) denota o limite à esquerda (valor antes do salto)
        """
        self.elementos.append(Paragraph(descricao, self.estilos['Corpo']))
        
        # Equação de Fokker-Planck
        self.elementos.append(Paragraph("3.1 Equação de Fokker-Planck-Lévy", self.estilos['Secao']))
        
        texto = """
        A densidade de probabilidade p(P,t) do processo satisfaz a equação 
        integro-diferencial de Fokker-Planck-Lévy (PIDE):
        """
        self.elementos.append(Paragraph(texto, self.estilos['Corpo']))
        
        eq2 = "∂p/∂t = -∂(μ·p)/∂P + (σ²/2)·∂²(P²·p)/∂P² + λ·∫[p(P-z) - p(P)]·ν(dz)"
        self.elementos.append(Paragraph(eq2, self.estilos['Equacao']))
        
        texto2 = """
        onde ν(dz) é a medida de Lévy que caracteriza a distribuição dos saltos. 
        Para um processo α-estável:
        """
        self.elementos.append(Paragraph(texto2, self.estilos['Corpo']))
        
        eq3 = "ν(dz) = c/|z|^(1+α)·dz,  0 < α < 2"
        self.elementos.append(Paragraph(eq3, self.estilos['Equacao']))
        
        self.elementos.append(Spacer(1, 0.5*cm))
    
    def adicionar_modelo_wilcke_memoria(self):
        """Adiciona seção do modelo Wilcke-Memória."""
        self.elementos.append(PageBreak())
        self.elementos.append(Paragraph("4. Modelo Wilcke-Memória (Integro-Diferencial)",
                                        self.estilos['Subtitulo']))
        
        intro = """
        <b>Definição 4.1 (Modelo Wilcke-Memória):</b> O modelo Wilcke-Memória é uma 
        equação integro-diferencial não-Markoviana que incorpora o histórico completo 
        da população através de um kernel de memória w(τ):
        """
        self.elementos.append(Paragraph(intro, self.estilos['Definicao']))
        
        eq = "dP(t)/dt = r·P(t)·(1 - (1/K)·∫₀ᵗ w(t-s)·P(s)·ds) - δ·P(t)"
        self.elementos.append(Paragraph(eq, self.estilos['Equacao']))
        
        # Kernels
        self.elementos.append(Paragraph("4.1 Kernels de Memória", self.estilos['Secao']))
        
        texto = """
        <b>Kernel Exponencial (memória curta):</b>
        """
        self.elementos.append(Paragraph(texto, self.estilos['Corpo']))
        
        eq2 = "w(τ) = (1/τₘ)·exp(-τ/τₘ)"
        self.elementos.append(Paragraph(eq2, self.estilos['Equacao']))
        
        texto2 = """
        <b>Kernel Lei de Potência (memória longa):</b>
        """
        self.elementos.append(Paragraph(texto2, self.estilos['Corpo']))
        
        eq3 = "w(τ) = ((β-1)/τₘ)·(1 + τ/τₘ)^(-β),  β > 1"
        self.elementos.append(Paragraph(eq3, self.estilos['Equacao']))
        
        texto3 = """
        O parâmetro τₘ é a escala de tempo característica da memória. Para o kernel 
        de lei de potência, β controla o quão lentamente a memória decai - valores 
        menores de β resultam em memória mais persistente.
        """
        self.elementos.append(Paragraph(texto3, self.estilos['Corpo']))
        
        # Teorema
        self.elementos.append(Paragraph("4.2 Análise de Estabilidade", self.estilos['Secao']))
        
        teorema = """
        <b>Teorema 4.1 (Existência e Unicidade):</b> Seja w ∈ L¹(ℝ⁺) um kernel de memória 
        positivo e P₀ > 0. Então existe uma única solução P(t) ∈ C¹([0,∞)) da equação 
        integro-diferencial, e P(t) > 0 para todo t ≥ 0.
        """
        self.elementos.append(Paragraph(teorema, self.estilos['Definicao']))
        
        self.elementos.append(Spacer(1, 0.5*cm))
    
    def adicionar_modelo_wilcke_fracionario(self):
        """Adiciona seção do modelo Wilcke-Fracionário."""
        self.elementos.append(PageBreak())
        self.elementos.append(Paragraph("5. Modelo Wilcke-Fracionário Multi-Ordem",
                                        self.estilos['Subtitulo']))
        
        intro = """
        <b>Definição 5.1 (Derivada Fracionária de Caputo):</b> A derivada fracionária 
        de Caputo de ordem α > 0 de uma função f é definida por:
        """
        self.elementos.append(Paragraph(intro, self.estilos['Definicao']))
        
        eq = "ᶜDᵗᵅ f(t) = (1/Γ(n-α))·∫₀ᵗ f⁽ⁿ⁾(s)/(t-s)^(α-n+1)·ds"
        self.elementos.append(Paragraph(eq, self.estilos['Equacao']))
        
        texto = """
        onde n = ⌈α⌉ é o menor inteiro maior ou igual a α, e Γ é a função gamma.
        <br/><br/>
        <b>Definição 5.2 (Modelo Wilcke-Fracionário):</b> O modelo Wilcke-Fracionário 
        combina derivadas de múltiplas ordens fracionárias:
        """
        self.elementos.append(Paragraph(texto, self.estilos['Corpo']))
        
        eq2 = "ᶜDᵗᵅ P + β·ᶜDᵗᵞ P = r·P·(1 - (P/K)^θ) - μ·P²/(P + h)"
        self.elementos.append(Paragraph(eq2, self.estilos['Equacao']))
        
        # Mittag-Leffler
        self.elementos.append(Paragraph("5.1 Função de Mittag-Leffler", self.estilos['Secao']))
        
        texto2 = """
        A função de Mittag-Leffler generalizada é fundamental para soluções de EDFs:
        """
        self.elementos.append(Paragraph(texto2, self.estilos['Corpo']))
        
        eq3 = "E_α,β(z) = Σₖ₌₀^∞ zᵏ/Γ(αk + β)"
        self.elementos.append(Paragraph(eq3, self.estilos['Equacao']))
        
        texto3 = """
        <b>Propriedades importantes:</b>
        <br/>• E₁,₁(z) = exp(z) (recupera exponencial para α = β = 1)
        <br/>• E₂,₁(-z²) = cos(z)
        <br/>• Solução de ᶜDᵗᵅ y = λy é y(t) = y₀·E_α(λ·tᵅ)
        """
        self.elementos.append(Paragraph(texto3, self.estilos['Corpo']))
        
        self.elementos.append(Spacer(1, 0.5*cm))
    
    def adicionar_modelo_wilcke_acoplado(self):
        """Adiciona seção do modelo Wilcke-Acoplado."""
        self.elementos.append(PageBreak())
        self.elementos.append(Paragraph("6. Modelo Wilcke-Acoplado Espacial-Temporal",
                                        self.estilos['Subtitulo']))
        
        intro = """
        <b>Definição 6.1 (Modelo Wilcke-Acoplado):</b> Para populações espacialmente 
        distribuídas, definimos o modelo Wilcke-Acoplado como uma EDPE (Equação 
        Diferencial Parcial Estocástica):
        """
        self.elementos.append(Paragraph(intro, self.estilos['Definicao']))
        
        eq = "∂P/∂t = D·∇²P + r·P·(1 - P/K(x)) + σ(x)·P·Ẇ(t,x)"
        self.elementos.append(Paragraph(eq, self.estilos['Equacao']))
        
        descricao = """
        onde:
        <br/>• ∇² é o operador Laplaciano
        <br/>• D é o coeficiente de difusão
        <br/>• K(x) é a capacidade de suporte dependente da posição
        <br/>• σ(x) é a volatilidade espacialmente variável
        <br/>• Ẇ(t,x) é um campo de ruído branco espaço-temporal
        """
        self.elementos.append(Paragraph(descricao, self.estilos['Corpo']))
        
        # Condições de contorno
        self.elementos.append(Paragraph("6.1 Condições de Contorno", self.estilos['Secao']))
        
        texto = """
        <b>Neumann (fluxo zero):</b> ∂P/∂n = 0 nas bordas (população não pode escapar)
        <br/><br/>
        <b>Dirichlet:</b> P = 0 nas bordas (habitat letal nas fronteiras)
        """
        self.elementos.append(Paragraph(texto, self.estilos['Corpo']))
        
        self.elementos.append(Spacer(1, 0.5*cm))
    
    def adicionar_metodos_numericos(self):
        """Adiciona seção sobre métodos numéricos."""
        self.elementos.append(PageBreak())
        self.elementos.append(Paragraph("7. Métodos Numéricos", self.estilos['Subtitulo']))
        
        intro = """
        A resolução numérica dos modelos propostos requer métodos especializados 
        para cada tipo de equação.
        """
        self.elementos.append(Paragraph(intro, self.estilos['Corpo']))
        
        # Euler-Maruyama
        self.elementos.append(Paragraph("7.1 Método de Euler-Maruyama para SDEs", 
                                        self.estilos['Secao']))
        
        texto = """
        Para a SDE dX = μ(X)dt + σ(X)dW, o esquema de Euler-Maruyama é:
        """
        self.elementos.append(Paragraph(texto, self.estilos['Corpo']))
        
        eq = "X_{n+1} = X_n + μ(X_n)·Δt + σ(X_n)·ΔW_n"
        self.elementos.append(Paragraph(eq, self.estilos['Equacao']))
        
        texto2 = """
        onde ΔW_n ~ N(0, √Δt). Este método tem ordem forte 0.5 e ordem fraca 1.0.
        """
        self.elementos.append(Paragraph(texto2, self.estilos['Corpo']))
        
        # Milstein
        self.elementos.append(Paragraph("7.2 Método de Milstein", self.estilos['Secao']))
        
        texto3 = """
        O método de Milstein adiciona uma correção que aumenta a ordem forte para 1.0:
        """
        self.elementos.append(Paragraph(texto3, self.estilos['Corpo']))
        
        eq2 = "X_{n+1} = X_n + μ·Δt + σ·ΔW + (1/2)·σ·σ'·(ΔW² - Δt)"
        self.elementos.append(Paragraph(eq2, self.estilos['Equacao']))
        
        # Grünwald-Letnikov
        self.elementos.append(Paragraph("7.3 Discretização de Grünwald-Letnikov", 
                                        self.estilos['Secao']))
        
        texto4 = """
        Para derivadas fracionárias, usamos a fórmula de Grünwald-Letnikov:
        """
        self.elementos.append(Paragraph(texto4, self.estilos['Corpo']))
        
        eq3 = "ᶜDᵗᵅ f(t_n) ≈ (1/h^α)·Σⱼ₌₀ⁿ w_j·f(t_{n-j})"
        self.elementos.append(Paragraph(eq3, self.estilos['Equacao']))
        
        texto5 = """
        onde os coeficientes w_j satisfazem a recorrência:
        w₀ = 1, w_j = w_{j-1}·(1 - (α+1)/j)
        """
        self.elementos.append(Paragraph(texto5, self.estilos['Corpo']))
        
        self.elementos.append(Spacer(1, 0.5*cm))
    
    def adicionar_conclusoes(self):
        """Adiciona seção de conclusões."""
        self.elementos.append(PageBreak())
        self.elementos.append(Paragraph("8. Conclusões", self.estilos['Subtitulo']))
        
        conclusao = """
        Este trabalho apresentou uma família de novos modelos matemáticos para 
        crescimento populacional que estendem significativamente os modelos clássicos:
        <br/><br/>
        <b>1. Modelo Wilcke-Estocástico:</b> Incorpora tanto flutuações contínuas 
        (movimento Browniano) quanto eventos discretos extremos (saltos de Lévy), 
        capturando fenômenos como epidemias e desastres naturais.
        <br/><br/>
        <b>2. Modelo Wilcke-Memória:</b> Rompe com a hipótese Markoviana, permitindo 
        que a dinâmica atual dependa de todo o histórico da população através de 
        kernels de memória configuráveis.
        <br/><br/>
        <b>3. Modelo Wilcke-Fracionário:</b> Utiliza cálculo fracionário para capturar 
        dinâmicas anômalas com múltiplas escalas temporais, fundamentais em sistemas 
        ecológicos complexos.
        <br/><br/>
        <b>4. Modelo Wilcke-Acoplado:</b> Considera explicitamente a dimensão espacial, 
        modelando difusão e heterogeneidade ambiental através de EDPEs.
        <br/><br/>
        Foram desenvolvidos métodos numéricos especializados para cada modelo e 
        implementados em Python com precisão de 16 dígitos significativos. Os 
        resultados demonstram que estes modelos capturam comportamentos populacionais 
        não acessíveis aos modelos clássicos, oferecendo ferramentas mais realistas 
        para ecologia, epidemiologia e biologia da conservação.
        """
        self.elementos.append(Paragraph(conclusao, self.estilos['Corpo']))
    
    def adicionar_referencias(self):
        """Adiciona seção de referências."""
        self.elementos.append(PageBreak())
        self.elementos.append(Paragraph("Referências", self.estilos['Subtitulo']))
        
        refs = [
            "[1] Malthus, T.R. (1798). An Essay on the Principle of Population.",
            "[2] Verhulst, P.F. (1838). Notice sur la loi que la population suit dans son accroissement. Correspondance mathématique et physique, 10, 113-121.",
            "[3] Itô, K. (1944). Stochastic integral. Proceedings of the Imperial Academy, 20(8), 519-524.",
            "[4] Caputo, M. (1967). Linear models of dissipation whose Q is almost frequency independent. Geophysical Journal International, 13(5), 529-539.",
            "[5] Lévy, P. (1937). Théorie de l'addition des variables aléatoires. Gauthier-Villars.",
            "[6] Mittag-Leffler, G. (1903). Sur la nouvelle fonction E_α(x). Comptes Rendus de l'Académie des Sciences, 137, 554-558.",
            "[7] Fokker, A.D. (1914). Die mittlere Energie rotierender elektrischer Dipole im Strahlungsfeld. Annalen der Physik, 348(5), 810-820.",
            "[8] Kloeden, P.E., Platen, E. (1992). Numerical Solution of Stochastic Differential Equations. Springer.",
            "[9] Diethelm, K., Ford, N.J. (2002). Analysis of fractional differential equations. Journal of Mathematical Analysis and Applications, 265(2), 229-248.",
            "[10] Sobol, I.M. (2001). Global sensitivity indices for nonlinear mathematical models. Mathematics and Computers in Simulation, 55(1-3), 271-280."
        ]
        
        for ref in refs:
            self.elementos.append(Paragraph(ref, self.estilos['Corpo']))
        
        self.elementos.append(Spacer(1, 1*cm))
        
        # Nota final
        nota = f"""
        <i>Documento gerado automaticamente pelo Sistema SWEDP
        <br/>© {datetime.now().year} {self.autor}. Todos os direitos reservados.</i>
        """
        self.elementos.append(Paragraph(nota, self.estilos['Autor']))
    
    def gerar(self):
        """Gera o documento PDF completo."""
        # Criar documento
        doc = SimpleDocTemplate(
            self.arquivo,
            pagesize=A4,
            rightMargin=2*cm,
            leftMargin=2*cm,
            topMargin=2*cm,
            bottomMargin=2*cm
        )
        
        # Adicionar seções
        self.adicionar_capa()
        self.adicionar_resumo()
        self.adicionar_introducao()
        self.adicionar_modelos_classicos()
        self.adicionar_modelo_wilcke_estocastico()
        self.adicionar_modelo_wilcke_memoria()
        self.adicionar_modelo_wilcke_fracionario()
        self.adicionar_modelo_wilcke_acoplado()
        self.adicionar_metodos_numericos()
        self.adicionar_conclusoes()
        self.adicionar_referencias()
        
        # Construir documento
        doc.build(self.elementos)
        
        print(f"PDF gerado com sucesso: {self.arquivo}")
        return self.arquivo


def gerar_pdf_teoria_matematica(
    arquivo: str = "documentos/teoria_matematica_wilcke.pdf",
    autor: str = "Luiz Tiago Wilcke"
) -> str:
    """
    Função de conveniência para gerar o PDF.
    """
    gerador = GeradorPDFMatematico(arquivo, autor)
    return gerador.gerar()
