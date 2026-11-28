# VidaSegura IA

Monitoramento inteligente de **postura**, **rotina** e **possíveis quedas** de pessoas idosas,
usando a câmera do computador ou do celular, visão computacional e aprendizado de máquina.
Tudo roda **no navegador**: nenhuma imagem é gravada ou enviada.

> **Protótipo acadêmico experimental.** Não é dispositivo médico, não tem validação clínica e
> nunca confirma uma queda — fala sempre em “possível queda”. Não substitui cuidadores,
> botões de emergência ou atendimento profissional.

## O que o sistema faz

| Funcionalidade | Como |
|---|---|
| Detecta a pessoa e desenha o esqueleto | MoveNet (TensorFlow.js) encontra 17 pontos do corpo por quadro |
| Classifica a postura (em pé, sentada, deitada, outra) | Regra geométrica + **Random Forest** treinada pela equipe; funciona com o corpo parcialmente visível |
| Sinaliza possíveis quedas | Máquina de estados: descida rápida + mudança do tronco/postura + permanência em posição baixa |
| Níveis de gravidade 0–3 | Nível 1 imediato (sem som); nível 2 após 5 s no chão; nível 3 após 15 s ou 6 s imóvel. Quem se levanta logo não gera alarme |
| Estima a atividade da rotina | Refeição, TV, leitura, descanso na poltrona, sono, caminhada — pela postura, gestos e horário |
| Registra o dia | Linha do dia de 24 h, histórico de posições e de eventos |
| Várias pessoas (experimental) | MoveNet MultiPose com rastreamento: até 6 pessoas, cada uma com análise de queda própria |
| Demonstrações | “Simular queda” e “Simular um dia” (cozinha, sala, quarto), sem câmera |

## Como rodar

Requisitos: Python 3 (qualquer versão recente) e um navegador moderno (Chrome, Edge, Firefox).

```powershell
python serve.py
```

Abra **http://localhost:8765** e clique em **Iniciar câmera**. A câmera só funciona em
`localhost` ou HTTPS. O `serve.py` desativa o cache; se a página parecer antiga, aperte
**Ctrl+F5** e confira se aparece “JS atualizado” abaixo do cartão de quedas.

Dicas para testar com a câmera: corpo inteiro visível, 2–3 m de distância, boa iluminação.
Para quedas, use um colchonete e fique de lado ou na diagonal para a câmera.

## Estrutura

```
index.html, css/, js/      Aplicação (JavaScript puro, módulos ES)
  js/pose.js               Câmera → MoveNet (uma ou várias pessoas)
  js/posture*.js           Regra geométrica + Random Forest no navegador
  js/motion-analysis.js    Centro do corpo, velocidade e ângulo do tronco
  js/fall-detection.js     Máquina de estados da possível queda
  js/fall-severity.js      Níveis de gravidade e alertas
  js/activity.js           Atividades da rotina e linha do dia
  js/multi-person.js       Modo várias pessoas
  js/fall-demo.js, js/routine-sim.js   Demonstrações simuladas
models/posture-forest.json Modelo Random Forest exportado (60 árvores, 1,3 MB)
ml/                        Laboratório de Machine Learning em Python (ver ml/README.md)
tests/, ml/tests/          Testes automatizados
serve.py                   Servidor local sem cache
```

## Machine Learning

- **Dados:** 2.107 posturas do [MPII Human Pose](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/software-and-datasets/mpii-human-pose-dataset)
  (anotações sob licença BSD; imagens não usadas) + 52 amostras coletadas pela equipe com a ferramenta `ml/tools/pose-capture.html`.
- **Atributos:** 118 por amostra (12 articulações × 4 + 14 ligações × 5), normalizados pelo corpo; pontos ausentes viram máscara 0.
- **Corpo parcialmente visível:** oclusão simulada no treino (lado oculto, pernas, braços, 25%/50% dos pontos, pouca luz).
- **Validação:** validação cruzada por grupos (a mesma pessoa/vídeo nunca está no treino e no teste) + teste externo nas amostras da câmera.

| Teste externo (52 amostras da câmera) | Macro F1 | ROC-AUC macro |
|---|---|---|
| Regra geométrica anterior | 0,58 | — |
| Random Forest, corpo inteiro | 1,00 | 1,000 |
| Random Forest, um lado oculto | 0,93–0,96 | 0,998–0,999 |
| Random Forest, 50% dos pontos ocultos | 0,65 | 0,932 |

Validação cruzada (dados públicos): macro F1 0,981 e ROC-AUC 0,999. Os resultados na câmera
vêm de **um único participante** e são apenas indicativos.

Treinar de novo (com o ambiente `ml/.venv` ativo):

```powershell
python ml\scripts\import_mpii.py <caminho do .mat do MPII> --saida ml\data\public\mpii_posturas.jsonl
```
```powershell
python ml\scripts\train_public.py --publico ml\data\public\mpii_posturas.jsonl --camera ml\data\raw\*.jsonl --exportar-navegador models\posture-forest.json
```

Detalhes em [ml/README.md](ml/README.md).

## Testes

```powershell
node --test tests/
```
```powershell
ml\.venv\Scripts\python.exe -m unittest discover -s ml/tests -p "test_*.py"
```

São 107 testes em JavaScript e 36 em Python. Eles cobrem postura, quedas a 25 quadros/s, sentar e deitar devagar,
tremor dos pontos, pessoa distante ou fora do quadro, várias pessoas, atividades e um dia simulado
completo sem nenhum alarme falso.

## Privacidade e limitações

- A imagem é processada só no aparelho; nada de vídeo é gravado ou enviado (LGPD).
- Dados de participantes e dados brutos ficam fora do repositório (`.gitignore`).
- Limiares de queda e de atividades são **provisórios**; não houve teste com quedas reais.
- O alerta aparece só na própria tela (ainda não avisa cuidadores à distância).
- O modo várias pessoas é experimental: o MultiPose é um pouco menos preciso que o SinglePose.

## Créditos

MoveNet e TensorFlow.js (Google, Apache 2.0) · scikit-learn · MPII Human Pose Dataset
(Andriluka et al., CVPR 2014).
