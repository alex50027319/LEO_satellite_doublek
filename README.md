# LEO Satellite Communication Optimization using Reinforcement Learning

저궤도 위성통신 최적화를 위한 강화학습 시스템

## 프로젝트 개요

이 프로젝트는 저궤도 위성(LEO) 통신 시스템의 최적화를 위해 강화학습을 활용한 시스템입니다. 위성의 궤도 역학, 지상국과의 통신 품질, 전력 할당 등을 고려하여 통신 성능을 최적화합니다.

## 주요 기능

### 1. 위성 환경 모델링
- 저궤도 위성 궤도 역학 시뮬레이션
- 지상국과의 통신 채널 모델링
- 실시간 궤도 전파 및 가시성 계산

### 2. 강화학습 에이전트
- **PPO (Proximal Policy Optimization)**: 연속 행동 공간에 적합
- **DQN (Deep Q-Network)**: 이산 행동 공간에 적합
- 위성 통신 최적화에 특화된 신경망 구조

### 3. 통신 최적화 목적함수
- 처리량 최대화
- 전력 효율성 향상
- 커버리지 영역 확대
- 지연시간 최소화
- 다목적 최적화

### 4. 시각화 및 분석 도구
- 3D 궤도 시각화
- 지상 궤적 표시
- 통신 품질 모니터링
- 학습 곡선 분석

## 설치 방법

```bash
# 저장소 클론
git clone <repository-url>
cd satellite-rl-optimization

# 가상환경 생성 (권장)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 또는
venv\Scripts\activate  # Windows

# 필수 패키지 설치
pip install -r requirements.txt
```

## 사용 방법

### 1. 학습 실행
```bash
# PPO 에이전트로 학습
python main.py train --agent PPO --episodes 1000

# DQN 에이전트로 학습
python main.py train --agent DQN --episodes 1000
```

### 2. 궤도 시뮬레이션
```bash
python main.py simulate
```

### 3. 시각화 생성
```bash
python main.py visualize
```

### 4. 성능 분석
```bash
python main.py analyze
```

## 프로젝트 구조

```
satellite-rl-optimization/
├── src/
│   ├── agents/           # 강화학습 에이전트
│   │   ├── ppo_agent.py
│   │   └── dqn_agent.py
│   ├── environment/     # 위성 환경
│   │   └── satellite_env.py
│   ├── models/           # 최적화 모델
│   │   └── optimization_objectives.py
│   ├── simulation/       # 궤도 시뮬레이션
│   │   └── orbital_mechanics.py
│   ├── experiments/      # 실험 파이프라인
│   │   └── training_pipeline.py
│   └── utils/           # 유틸리티
│       └── visualization.py
├── data/                # 데이터 저장소
├── experiments/         # 실험 결과
├── notebooks/           # Jupyter 노트북
├── tests/              # 테스트 코드
├── main.py             # 메인 스크립트
├── requirements.txt    # 필수 패키지
└── README.md          # 프로젝트 설명
```

## 주요 클래스 및 함수

### 환경 (Environment)
- `LEOSatelliteEnv`: 저궤도 위성 통신 환경
- `SatelliteConfig`: 위성 설정 파라미터
- `GroundStation`: 지상국 정보

### 에이전트 (Agents)
- `SatellitePPOAgent`: PPO 기반 에이전트
- `SatelliteDQNAgent`: DQN 기반 에이전트

### 시뮬레이션 (Simulation)
- `OrbitalMechanics`: 궤도 역학 시뮬레이터
- `OrbitalElements`: 궤도 요소
- `SatelliteState`: 위성 상태

### 최적화 (Optimization)
- `CommunicationOptimizer`: 통신 최적화 도구
- `CommunicationMetrics`: 통신 성능 지표
- `OptimizationObjective`: 최적화 목적

## 설정 파라미터

### 위성 설정
- 고도: 550km
- 궤도 주기: 95분
- 최대 전력: 100W
- 안테나 이득: 20dBi
- 주파수: 2.4GHz
- 대역폭: 20MHz

### 지상국 위치
- 서울 (37.5665°N, 126.9780°E)
- 도쿄 (35.6762°N, 139.6503°E)
- 뉴욕 (40.7128°N, 74.0060°W)
- 런던 (51.5074°N, 0.1278°W)
- 시드니 (-33.8688°S, 151.2093°E)

## 실험 결과

학습 완료 후 다음 결과를 확인할 수 있습니다:

1. **학습 곡선**: 에피소드별 보상, 통신 품질, 전력 효율성
2. **궤도 시각화**: 3D 궤도 및 지상 궤적
3. **통신 성능**: SNR, 처리량, 지연시간 분석
4. **최적화 보고서**: 성능 지표 및 권장사항

## 개발자 정보

이 프로젝트는 저궤도 위성통신 최적화를 위한 연구 목적으로 개발되었습니다.

## 라이선스

MIT License

## 참고 문헌

1. Sutton, R. S., & Barto, A. G. (2018). Reinforcement learning: An introduction.
2. Schulman, J., et al. (2017). Proximal policy optimization algorithms.
3. Mnih, V., et al. (2015). Human-level control through deep reinforcement learning.
4. Vallado, D. A. (2013). Fundamentals of astrodynamics and applications.
