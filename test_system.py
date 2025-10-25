"""
System Test Script for LEO Satellite Communication Optimization
저궤도 위성통신 최적화 시스템 테스트
"""

import sys
import numpy as np
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
sys.path.append(str(Path(__file__).parent))

def test_environment():
    """환경 테스트"""
    print("Testing Satellite Environment...")
    
    try:
        from src.environment.satellite_env import LEOSatelliteEnv, SatelliteConfig, GroundStation
        
        # 환경 초기화
        config = SatelliteConfig()
        ground_stations = [
            GroundStation(latitude=37.5665, longitude=126.9780),
            GroundStation(latitude=35.6762, longitude=139.6503)
        ]
        
        env = LEOSatelliteEnv(config, ground_stations)
        
        # 환경 리셋
        state = env.reset()
        print(f"✓ Environment initialized successfully")
        print(f"  State keys: {list(state.keys())}")
        
        # 간단한 행동 테스트
        action = {
            'ground_station_selection': 0,
            'power_allocation': np.array([0.5, 0.5, 0.0, 0.0, 0.0]),
            'antenna_azimuth': np.array([0.0]),
            'antenna_elevation': np.array([45.0])
        }
        
        next_state, reward, done, info = env.step(action)
        print(f"✓ Environment step successful")
        print(f"  Reward: {reward:.4f}")
        print(f"  Done: {done}")
        
        return True
        
    except Exception as e:
        print(f"✗ Environment test failed: {e}")
        return False

def test_orbital_mechanics():
    """궤도 역학 테스트"""
    print("\nTesting Orbital Mechanics...")
    
    try:
        from src.simulation.orbital_mechanics import OrbitalMechanics, OrbitalElements, SatelliteState
        
        # 궤도 역학 시뮬레이터 초기화
        orbital_mech = OrbitalMechanics()
        
        # 궤도 요소 설정
        elements = OrbitalElements(
            semi_major_axis=6.371e6 + 550e3,  # 550km 고도
            eccentricity=0.0,
            inclination=51.6,
            right_ascension=0.0,
            argument_of_perigee=0.0,
            mean_anomaly=0.0
        )
        
        # 직교 좌표 변환
        position, velocity = orbital_mech.orbital_elements_to_cartesian(elements)
        print(f"✓ Orbital elements to cartesian conversion successful")
        print(f"  Position: {position}")
        print(f"  Velocity: {velocity}")
        
        # 궤도 주기 계산
        period = orbital_mech.calculate_orbital_period(elements.semi_major_axis)
        print(f"✓ Orbital period: {period/60:.2f} minutes")
        
        return True
        
    except Exception as e:
        print(f"✗ Orbital mechanics test failed: {e}")
        return False

def test_optimization():
    """최적화 테스트"""
    print("\nTesting Optimization Objectives...")
    
    try:
        from src.models.optimization_objectives import CommunicationOptimizer, CommunicationMetrics, OptimizationObjective
        
        # 최적화 도구 초기화
        optimizer = CommunicationOptimizer()
        
        # 통신 메트릭 생성
        metrics = CommunicationMetrics(
            throughput=1e6,  # 1 Mbps
            snr=20.0,        # 20 dB
            ber=1e-6,        # 1e-6
            latency=50.0,    # 50 ms
            power_consumption=80.0,  # 80 W
            coverage_area=1e6,       # 1M km²
            energy_efficiency=12500.0  # 12.5k bps/W
        )
        
        # 목적함수 평가
        throughput_score = optimizer.evaluate_objective(metrics, OptimizationObjective.MAXIMIZE_THROUGHPUT)
        efficiency_score = optimizer.evaluate_objective(metrics, OptimizationObjective.MAXIMIZE_ENERGY_EFFICIENCY)
        
        print(f"✓ Optimization objectives calculated successfully")
        print(f"  Throughput score: {throughput_score:.2f}")
        print(f"  Efficiency score: {efficiency_score:.2f}")
        
        # 제약조건 확인
        constraints_satisfied, violations = optimizer.check_constraints(metrics)
        print(f"✓ Constraints check: {constraints_satisfied}")
        if violations:
            print(f"  Violations: {violations}")
        
        return True
        
    except Exception as e:
        print(f"✗ Optimization test failed: {e}")
        return False

def test_visualization():
    """시각화 테스트"""
    print("\nTesting Visualization...")
    
    try:
        from src.utils.visualization import SatelliteVisualizer
        
        # 시각화 도구 초기화
        visualizer = SatelliteVisualizer()
        
        # 예제 데이터 생성
        positions = np.random.randn(10, 3) * 7e6
        ground_stations = [
            {'latitude': 37.5665, 'longitude': 126.9780},
            {'latitude': 35.6762, 'longitude': 139.6503}
        ]
        
        # 3D 궤도 플롯 생성 (실제로는 표시하지 않음)
        fig = visualizer.plot_satellite_orbit_3d(positions, ground_stations)
        print(f"✓ 3D orbit visualization created successfully")
        
        # 지상 궤적 플롯 생성
        lats = np.random.uniform(-60, 60, 10)
        lons = np.random.uniform(-180, 180, 10)
        fig2 = visualizer.plot_ground_track(lats, lons, ground_stations)
        print(f"✓ Ground track visualization created successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ Visualization test failed: {e}")
        return False

def main():
    """메인 테스트 함수"""
    print("=" * 60)
    print("LEO Satellite Communication Optimization System Test")
    print("=" * 60)
    
    tests = [
        test_environment,
        test_orbital_mechanics,
        test_optimization,
        test_visualization
    ]
    
    passed = 0
    total = len(tests)
    
    for test_func in tests:
        if test_func():
            passed += 1
        print()
    
    print("=" * 60)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✓ All tests passed! System is ready to use.")
        print("\nYou can now run:")
        print("  python main.py train --agent PPO --episodes 100")
        print("  python main.py simulate")
        print("  python main.py visualize")
    else:
        print("✗ Some tests failed. Please check the error messages above.")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
