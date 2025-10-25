"""
Main script for LEO Satellite Communication Optimization
저궤도 위성통신 최적화 메인 스크립트
"""

import argparse
import sys
import numpy as np
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
sys.path.append(str(Path(__file__).parent))

from src.experiments.training_pipeline import TrainingPipeline, TrainingConfig
from src.utils.visualization import SatelliteVisualizer, InteractiveVisualizer, AnalysisTools
from src.environment.satellite_env import LEOSatelliteEnv, SatelliteConfig, GroundStation
from src.simulation.orbital_mechanics import OrbitalMechanics, OrbitalElements, SatelliteState


def run_training(args):
    """학습 실행"""
    print("Starting LEO Satellite Communication Optimization Training...")
    
    # 학습 설정
    config = TrainingConfig(
        max_episodes=args.episodes,
        agent_type=args.agent,
        learning_rate=args.lr,
        save_interval=args.save_interval,
        eval_interval=args.eval_interval
    )
    
    # 학습 파이프라인 실행
    pipeline = TrainingPipeline(config)
    pipeline.train()
    
    print("Training completed!")


def run_simulation(args):
    """시뮬레이션 실행"""
    print("Running LEO Satellite Orbit Simulation...")
    
    # 궤도 역학 시뮬레이터 초기화
    orbital_mech = OrbitalMechanics()
    
    # 궤도 요소 설정
    elements = OrbitalElements(
        semi_major_axis=6.371e6 + 550e3,  # 550km 고도
        eccentricity=0.0,  # 원형 궤도
        inclination=51.6,    # ISS와 비슷한 경사각
        right_ascension=0.0,
        argument_of_perigee=0.0,
        mean_anomaly=0.0
    )
    
    # 초기 상태
    initial_position, initial_velocity = orbital_mech.orbital_elements_to_cartesian(elements)
    initial_state = SatelliteState(
        position=initial_position,
        velocity=initial_velocity,
        time=0.0
    )
    
    # 궤도 전파 (1일간)
    states = orbital_mech.propagate_orbit(
        initial_state, 
        time_step=60.0,  # 1분 간격
        duration=86400.0,  # 1일
        perturbations=True
    )
    
    # 지상국 설정
    ground_stations = [
        {'latitude': 37.5665, 'longitude': 126.9780, 'name': 'Seoul'},
        {'latitude': 35.6762, 'longitude': 139.6503, 'name': 'Tokyo'},
        {'latitude': 40.7128, 'longitude': -74.0060, 'name': 'New York'},
        {'latitude': 51.5074, 'longitude': -0.1278, 'name': 'London'},
        {'latitude': -33.8688, 'longitude': 151.2093, 'name': 'Sydney'}
    ]
    
    # 궤도 시각화
    positions = np.array([state.position for state in states])
    orbital_mech.plot_orbit(states, ground_stations)
    
    print("Simulation completed!")


def run_visualization(args):
    """시각화 실행"""
    print("Generating visualizations...")
    
    # 시각화 도구 초기화
    visualizer = SatelliteVisualizer()
    
    # 예제 데이터 생성
    import numpy as np
    
    # 궤도 데이터
    times = np.linspace(0, 1440, 100)  # 24시간
    positions = np.random.randn(100, 3) * 7e6
    
    # 통신 품질 데이터
    qualities = np.random.uniform(0.5, 1.0, 100)
    snr_values = np.random.uniform(10, 30, 100)
    
    # 지상국 데이터
    ground_stations = [
        {'latitude': 37.5665, 'longitude': 126.9780},
        {'latitude': 35.6762, 'longitude': 139.6503},
        {'latitude': 40.7128, 'longitude': -74.0060}
    ]
    
    # 3D 궤도 시각화
    fig1 = visualizer.plot_satellite_orbit_3d(positions, ground_stations)
    fig1.savefig('satellite_orbit_3d.png', dpi=300, bbox_inches='tight')
    
    # 지상 궤적 시각화
    lats = np.random.uniform(-60, 60, 100)
    lons = np.random.uniform(-180, 180, 100)
    fig2 = visualizer.plot_ground_track(lats, lons, ground_stations)
    fig2.savefig('ground_track.png', dpi=300, bbox_inches='tight')
    
    # 통신 품질 시각화
    fig3 = visualizer.plot_communication_quality(times, qualities, snr_values)
    fig3.savefig('communication_quality.png', dpi=300, bbox_inches='tight')
    
    print("Visualizations saved!")


def run_analysis(args):
    """분석 실행"""
    print("Running analysis...")
    
    # 분석 도구 초기화
    analyzer = AnalysisTools()
    
    # 예제 메트릭 데이터
    metrics = {
        'throughput': [1e6, 1.2e6, 0.8e6, 1.5e6, 1.1e6],
        'snr': [20, 25, 18, 30, 22],
        'latency': [50, 45, 60, 40, 55],
        'power_consumption': [80, 90, 70, 100, 85]
    }
    
    # 성능 분석
    analysis_results = analyzer.analyze_communication_performance(metrics)
    
    # 보고서 생성
    report = analyzer.generate_report(analysis_results, 'analysis_report.md')
    print("Analysis report generated: analysis_report.md")


def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description='LEO Satellite Communication Optimization')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # 학습 명령
    train_parser = subparsers.add_parser('train', help='Train RL agent')
    train_parser.add_argument('--episodes', type=int, default=500, help='Number of episodes')
    train_parser.add_argument('--agent', choices=['PPO', 'DQN'], default='PPO', help='Agent type')
    train_parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    train_parser.add_argument('--save-interval', type=int, default=50, help='Save interval')
    train_parser.add_argument('--eval-interval', type=int, default=25, help='Evaluation interval')
    
    # 시뮬레이션 명령
    sim_parser = subparsers.add_parser('simulate', help='Run orbital simulation')
    
    # 시각화 명령
    viz_parser = subparsers.add_parser('visualize', help='Generate visualizations')
    
    # 분석 명령
    analysis_parser = subparsers.add_parser('analyze', help='Run analysis')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        run_training(args)
    elif args.command == 'simulate':
        run_simulation(args)
    elif args.command == 'visualize':
        run_visualization(args)
    elif args.command == 'analyze':
        run_analysis(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
