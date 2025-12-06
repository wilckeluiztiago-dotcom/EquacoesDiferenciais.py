
import sys
import os
import numpy as np
import equacoes_estocasticas as es

def run_tests():
    print("=== Iniciando Verificação de SDEs ===")
    
    # 1. Teste SDE Browniano
    print("\n[1/5] Testando SDE Browniano...")
    try:
        model = es.SDEPopulacionalBrowniano()
        sim = es.SimuladorSDE(model, metodo='euler_maruyama', semente=123)
        result = sim.simular(tempo_final=10.0, dt=0.1, n_simulacoes=5)
        print(f"  Status: OK. Média final: {result.media[-1]:.2f}")
    except Exception as e:
        print(f"  Status: FALHA. Erro: {e}")

    # 2. Teste Ornstein-Uhlenbeck (Euler)
    print("\n[2/5] Testando Ornstein-Uhlenbeck (Euler)...")
    try:
        ou_model = es.ProcessoOrnsteinUhlenbeck()
        sim_ou = es.SimuladorSDE(ou_model, metodo='euler_maruyama', semente=123)
        result_ou = sim_ou.simular(tempo_final=10.0, dt=0.1, n_simulacoes=5)
        print(f"  Status: OK. Média final: {result_ou.media[-1]:.2f}")
    except Exception as e:
        print(f"  Status: FALHA. Erro: {e}")

    # 3. Teste Ornstein-Uhlenbeck (Exato)
    print("\n[3/5] Testando Ornstein-Uhlenbeck (Exato)...")
    try:
        # Testando o fallback automático ou chamada direta se implementarmos 'exato' como metodo
        # O código atual usa 'exato' se metodo='exato' OU fallback se metodo desconhecido e simular_exato existe
        sim_ou_exato = es.SimuladorSDE(ou_model, metodo='exato', semente=123)
        result_ou_exato = sim_ou_exato.simular(tempo_final=10.0, dt=0.1, n_simulacoes=5)
        print(f"  Status: OK. Média final: {result_ou_exato.media[-1]:.2f}")
    except Exception as e:
        print(f"  Status: FALHA. Erro: {e}")

    # 4. Teste Ruído Colorido
    print("\n[4/5] Testando Ruído Colorido...")
    try:
        color_model = es.SDERuidoColorido()
        sim_color = es.SimuladorSDE(color_model, metodo='euler_maruyama', semente=123)
        result_color = sim_color.simular(tempo_final=10.0, dt=0.1, n_simulacoes=5)
        print(f"  Status: OK. Média final: {result_color.media[-1]:.2f}")
    except Exception as e:
        print(f"  Status: FALHA. Erro: {e}")

    # 5. Teste Saltos de Poisson
    print("\n[5/5] Testando Saltos de Poisson...")
    try:
        jump_model = es.SDEComSaltosPoisson()
        sim_jump = es.SimuladorSDE(jump_model, metodo='euler_maruyama', semente=123)
        result_jump = sim_jump.simular(tempo_final=10.0, dt=0.1, n_simulacoes=5)
        print(f"  Status: OK. Média final: {result_jump.media[-1]:.2f}")
    except Exception as e:
        print(f"  Status: FALHA. Erro: {e}")

    print("\n=== Verificação Concluída ===")

if __name__ == "__main__":
    run_tests()
