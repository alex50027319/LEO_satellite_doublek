"""
Communication Optimization Objectives for LEO Satellite Systems
저궤도 위성통신 최적화 목적함수 정의
"""

import numpy as np
import math
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from enum import Enum


class OptimizationObjective(Enum):
    """최적화 목적"""
    MAXIMIZE_THROUGHPUT = "maximize_throughput"
    MINIMIZE_POWER = "minimize_power"
    MAXIMIZE_COVERAGE = "maximize_coverage"
    MINIMIZE_LATENCY = "minimize_latency"
    MAXIMIZE_ENERGY_EFFICIENCY = "maximize_energy_efficiency"
    MULTI_OBJECTIVE = "multi_objective"


@dataclass
class CommunicationMetrics:
    """통신 성능 지표"""
    throughput: float          # 처리량 (bps)
    snr: float                 # 신호 대 잡음비 (dB)
    ber: float                 # 비트 오류율
    latency: float             # 지연시간 (ms)
    power_consumption: float   # 전력 소비 (W)
    coverage_area: float       # 커버리지 영역 (km²)
    energy_efficiency: float   # 에너지 효율성 (bps/W)


@dataclass
class OptimizationConstraints:
    """최적화 제약조건"""
    max_power: float = 100.0           # 최대 전력 (W)
    min_elevation_angle: float = 5.0   # 최소 고도각 (도)
    max_latency: float = 100.0         # 최대 지연시간 (ms)
    min_snr: float = 10.0              # 최소 SNR (dB)
    max_ber: float = 1e-6              # 최대 BER
    power_budget: float = 1000.0       # 전력 예산 (Wh)


class CommunicationOptimizer:
    """통신 최적화 클래스"""
    
    def __init__(self, constraints: OptimizationConstraints = None):
        self.constraints = constraints or OptimizationConstraints()
        
        # 물리 상수
        self.boltzmann_constant = 1.38e-23  # 볼츠만 상수 (J/K)
        self.speed_of_light = 3e8           # 빛의 속도 (m/s)
        
    def calculate_throughput(self, bandwidth: float, snr: float, 
                           modulation_order: int = 4) -> float:
        """처리량 계산 (Shannon 용량)"""
        # Shannon 용량 공식
        capacity = bandwidth * math.log2(1 + 10**(snr/10))
        
        # 변조 방식에 따른 실제 처리량
        efficiency = min(1.0, math.log2(modulation_order) / capacity * bandwidth)
        throughput = bandwidth * efficiency
        
        return throughput
    
    def calculate_snr(self, tx_power: float, tx_gain: float, rx_gain: float,
                    path_loss: float, noise_power: float) -> float:
        """SNR 계산"""
        received_power = tx_power + tx_gain + rx_gain - path_loss
        snr = received_power - noise_power
        return snr
    
    def calculate_path_loss(self, distance: float, frequency: float) -> float:
        """자유 공간 경로 손실 계산"""
        wavelength = self.speed_of_light / frequency
        path_loss = 20 * math.log10(distance) + 20 * math.log10(4 * math.pi / wavelength)
        return path_loss
    
    def calculate_ber(self, snr: float, modulation: str = "QPSK") -> float:
        """비트 오류율 계산"""
        if modulation == "BPSK":
            ber = 0.5 * math.erfc(math.sqrt(10**(snr/10)))
        elif modulation == "QPSK":
            ber = 0.5 * math.erfc(math.sqrt(10**(snr/10)))
        elif modulation == "16QAM":
            # 16QAM의 근사 BER
            ber = 1.5 * math.erfc(math.sqrt(0.4 * 10**(snr/10)))
        else:
            ber = 0.5 * math.erfc(math.sqrt(10**(snr/10)))
        
        return ber
    
    def calculate_latency(self, distance: float, processing_delay: float = 0.001) -> float:
        """지연시간 계산"""
        propagation_delay = distance / self.speed_of_light * 1000  # ms
        total_latency = propagation_delay + processing_delay * 1000
        return total_latency
    
    def calculate_coverage_area(self, altitude: float, elevation_angle: float) -> float:
        """커버리지 영역 계산"""
        earth_radius = 6.371e6  # 지구 반지름 (m)
        
        # 커버리지 반경
        coverage_radius = earth_radius * math.sin(math.radians(90 - elevation_angle)) / \
                         math.sin(math.radians(elevation_angle))
        
        # 커버리지 영역 (km²)
        coverage_area = math.pi * (coverage_radius / 1000) ** 2
        
        return coverage_area
    
    def calculate_energy_efficiency(self, throughput: float, power_consumption: float) -> float:
        """에너지 효율성 계산 (bps/W)"""
        if power_consumption <= 0:
            return 0.0
        
        return throughput / power_consumption
    
    def evaluate_objective(self, metrics: CommunicationMetrics, 
                          objective: OptimizationObjective,
                          weights: Dict[str, float] = None) -> float:
        """목적함수 평가"""
        if weights is None:
            weights = {
                'throughput': 0.3,
                'energy_efficiency': 0.25,
                'coverage': 0.2,
                'latency': 0.15,
                'snr': 0.1
            }
        
        if objective == OptimizationObjective.MAXIMIZE_THROUGHPUT:
            return metrics.throughput
        
        elif objective == OptimizationObjective.MINIMIZE_POWER:
            return -metrics.power_consumption
        
        elif objective == OptimizationObjective.MAXIMIZE_COVERAGE:
            return metrics.coverage_area
        
        elif objective == OptimizationObjective.MINIMIZE_LATENCY:
            return -metrics.latency
        
        elif objective == OptimizationObjective.MAXIMIZE_ENERGY_EFFICIENCY:
            return metrics.energy_efficiency
        
        elif objective == OptimizationObjective.MULTI_OBJECTIVE:
            # 정규화된 다목적 함수
            normalized_throughput = min(1.0, metrics.throughput / 1e6)  # 1Mbps 기준
            normalized_efficiency = min(1.0, metrics.energy_efficiency / 1e3)  # 1k bps/W 기준
            normalized_coverage = min(1.0, metrics.coverage_area / 1e6)  # 1M km² 기준
            normalized_latency = max(0.0, 1.0 - metrics.latency / 100.0)  # 100ms 기준
            normalized_snr = min(1.0, metrics.snr / 30.0)  # 30dB 기준
            
            score = (weights['throughput'] * normalized_throughput +
                    weights['energy_efficiency'] * normalized_efficiency +
                    weights['coverage'] * normalized_coverage +
                    weights['latency'] * normalized_latency +
                    weights['snr'] * normalized_snr)
            
            return score
        
        else:
            return 0.0
    
    def check_constraints(self, metrics: CommunicationMetrics) -> Tuple[bool, List[str]]:
        """제약조건 확인"""
        violations = []
        
        if metrics.power_consumption > self.constraints.max_power:
            violations.append(f"Power consumption {metrics.power_consumption:.2f}W exceeds limit {self.constraints.max_power}W")
        
        if metrics.latency > self.constraints.max_latency:
            violations.append(f"Latency {metrics.latency:.2f}ms exceeds limit {self.constraints.max_latency}ms")
        
        if metrics.snr < self.constraints.min_snr:
            violations.append(f"SNR {metrics.snr:.2f}dB below minimum {self.constraints.min_snr}dB")
        
        if metrics.ber > self.constraints.max_ber:
            violations.append(f"BER {metrics.ber:.6f} exceeds maximum {self.constraints.max_ber}")
        
        return len(violations) == 0, violations
    
    def optimize_power_allocation(self, ground_stations: List[Dict], 
                                 satellite_position: np.ndarray,
                                 total_power: float) -> np.ndarray:
        """전력 할당 최적화"""
        n_stations = len(ground_stations)
        
        # 각 지상국에 대한 거리와 채널 상태 계산
        distances = []
        channel_gains = []
        
        for gs in ground_stations:
            distance = self._calculate_distance(satellite_position, gs)
            distances.append(distance)
            
            # 채널 이득 (거리 역비례)
            channel_gain = 1.0 / (distance / 1e6) ** 2  # 1km 기준 정규화
            channel_gains.append(channel_gain)
        
        # 가중치 계산 (채널 이득 기반)
        weights = np.array(channel_gains)
        weights = weights / np.sum(weights)  # 정규화
        
        # 전력 할당
        power_allocation = weights * total_power
        
        return power_allocation
    
    def optimize_antenna_direction(self, satellite_position: np.ndarray,
                                  target_ground_station: Dict) -> Tuple[float, float]:
        """안테나 방향 최적화"""
        # 지상국 위치 계산
        lat_rad = math.radians(target_ground_station['latitude'])
        lon_rad = math.radians(target_ground_station['longitude'])
        
        earth_radius = 6.371e6
        gs_x = earth_radius * math.cos(lat_rad) * math.cos(lon_rad)
        gs_y = earth_radius * math.cos(lat_rad) * math.sin(lon_rad)
        gs_z = earth_radius * math.sin(lat_rad)
        
        gs_position = np.array([gs_x, gs_y, gs_z])
        
        # 상대 벡터
        relative_vector = gs_position - satellite_position
        
        # 방위각 계산
        azimuth = math.degrees(math.atan2(relative_vector[1], relative_vector[0]))
        if azimuth < 0:
            azimuth += 360
        
        # 고도각 계산
        horizontal_distance = math.sqrt(relative_vector[0]**2 + relative_vector[1]**2)
        elevation = math.degrees(math.atan2(relative_vector[2], horizontal_distance))
        
        return azimuth, elevation
    
    def _calculate_distance(self, satellite_position: np.ndarray, 
                          ground_station: Dict) -> float:
        """위성과 지상국 간 거리 계산"""
        lat_rad = math.radians(ground_station['latitude'])
        lon_rad = math.radians(ground_station['longitude'])
        
        earth_radius = 6.371e6
        gs_x = earth_radius * math.cos(lat_rad) * math.cos(lon_rad)
        gs_y = earth_radius * math.cos(lat_rad) * math.sin(lon_rad)
        gs_z = earth_radius * math.sin(lat_rad)
        
        gs_position = np.array([gs_x, gs_y, gs_z])
        
        return np.linalg.norm(satellite_position - gs_position)
    
    def calculate_communication_quality_score(self, metrics: CommunicationMetrics) -> float:
        """통신 품질 점수 계산 (0-1 범위)"""
        # 각 지표를 0-1 범위로 정규화
        throughput_score = min(1.0, metrics.throughput / 1e6)  # 1Mbps 기준
        snr_score = min(1.0, metrics.snr / 30.0)  # 30dB 기준
        latency_score = max(0.0, 1.0 - metrics.latency / 100.0)  # 100ms 기준
        efficiency_score = min(1.0, metrics.energy_efficiency / 1e3)  # 1k bps/W 기준
        
        # BER 점수 (낮을수록 좋음)
        ber_score = max(0.0, 1.0 - metrics.ber / 1e-3)  # 1e-3 기준
        
        # 가중 평균
        weights = [0.3, 0.25, 0.2, 0.15, 0.1]
        scores = [throughput_score, snr_score, latency_score, efficiency_score, ber_score]
        
        quality_score = sum(w * s for w, s in zip(weights, scores))
        
        return quality_score
    
    def generate_optimization_report(self, metrics: CommunicationMetrics,
                                   constraints: OptimizationConstraints) -> Dict[str, Any]:
        """최적화 보고서 생성"""
        # 제약조건 확인
        constraints_satisfied, violations = self.check_constraints(metrics)
        
        # 목적함수 평가
        objectives = {}
        for obj in OptimizationObjective:
            if obj != OptimizationObjective.MULTI_OBJECTIVE:
                objectives[obj.value] = self.evaluate_objective(metrics, obj)
        
        # 다목적 함수 평가
        objectives['multi_objective'] = self.evaluate_objective(metrics, OptimizationObjective.MULTI_OBJECTIVE)
        
        # 통신 품질 점수
        quality_score = self.calculate_communication_quality_score(metrics)
        
        report = {
            'metrics': {
                'throughput': metrics.throughput,
                'snr': metrics.snr,
                'ber': metrics.ber,
                'latency': metrics.latency,
                'power_consumption': metrics.power_consumption,
                'coverage_area': metrics.coverage_area,
                'energy_efficiency': metrics.energy_efficiency
            },
            'objectives': objectives,
            'constraints_satisfied': constraints_satisfied,
            'constraint_violations': violations,
            'quality_score': quality_score,
            'recommendations': self._generate_recommendations(metrics, violations)
        }
        
        return report
    
    def _generate_recommendations(self, metrics: CommunicationMetrics, 
                                 violations: List[str]) -> List[str]:
        """최적화 권장사항 생성"""
        recommendations = []
        
        if metrics.throughput < 1e5:  # 100kbps 미만
            recommendations.append("Increase bandwidth or improve SNR to boost throughput")
        
        if metrics.snr < 15:  # 15dB 미만
            recommendations.append("Increase transmission power or improve antenna gain")
        
        if metrics.latency > 50:  # 50ms 초과
            recommendations.append("Consider lower altitude orbit or reduce processing delay")
        
        if metrics.energy_efficiency < 100:  # 100 bps/W 미만
            recommendations.append("Optimize power allocation and improve modulation efficiency")
        
        if metrics.ber > 1e-6:
            recommendations.append("Improve error correction coding or increase SNR")
        
        if not violations:
            recommendations.append("All constraints satisfied - system operating optimally")
        
        return recommendations
