"""
LEO Satellite Communication Environment for Reinforcement Learning
저궤도 위성통신 환경 구현
"""

import numpy as np
import gym
from gym import spaces
from typing import Dict, Tuple, Any, Optional
import math
from dataclasses import dataclass


@dataclass
class SatelliteConfig:
    """위성 설정 파라미터"""
    altitude: float = 550e3  # 고도 (m) - ISS와 비슷한 고도
    orbital_period: float = 95.0  # 궤도 주기 (분)
    max_power: float = 100.0  # 최대 전력 (W)
    antenna_gain: float = 20.0  # 안테나 이득 (dBi)
    frequency: float = 2.4e9  # 주파수 (Hz) - 2.4GHz
    bandwidth: float = 20e6  # 대역폭 (Hz) - 20MHz
    noise_temperature: float = 290.0  # 노이즈 온도 (K)


@dataclass
class GroundStation:
    """지상국 정보"""
    latitude: float
    longitude: float
    elevation: float = 0.0
    antenna_gain: float = 30.0  # 지상국 안테나 이득 (dBi)
    noise_temperature: float = 100.0  # 지상국 노이즈 온도 (K)


class LEOSatelliteEnv(gym.Env):
    """
    저궤도 위성통신 환경
    
    상태 공간:
    - 위성 위치 (x, y, z)
    - 위성 속도 (vx, vy, vz)
    - 현재 통신 중인 지상국 ID
    - 전력 할당 상태
    - 채널 상태
    
    행동 공간:
    - 지상국 선택 (이산)
    - 전력 할당 (연속)
    - 안테나 방향 조정 (연속)
    """
    
    def __init__(self, config: SatelliteConfig = None, ground_stations: list = None):
        super().__init__()
        
        self.config = config or SatelliteConfig()
        self.ground_stations = ground_stations or self._create_default_ground_stations()
        
        # 궤도 역학 파라미터
        self.earth_radius = 6.371e6  # 지구 반지름 (m)
        self.gravitational_parameter = 3.986e14  # 지구 중력 상수 (m³/s²)
        self.orbital_radius = self.earth_radius + self.config.altitude
        
        # 상태 공간 정의
        self.observation_space = spaces.Dict({
            'satellite_position': spaces.Box(
                low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
            ),
            'satellite_velocity': spaces.Box(
                low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
            ),
            'current_ground_station': spaces.Discrete(len(self.ground_stations)),
            'power_allocation': spaces.Box(
                low=0.0, high=1.0, shape=(len(self.ground_stations),), dtype=np.float32
            ),
            'channel_conditions': spaces.Box(
                low=0.0, high=1.0, shape=(len(self.ground_stations),), dtype=np.float32
            ),
            'time': spaces.Box(low=0.0, high=1440.0, shape=(1,), dtype=np.float32)  # 하루 중 시간 (분)
        })
        
        # 행동 공간 정의
        self.action_space = spaces.Dict({
            'ground_station_selection': spaces.Discrete(len(self.ground_stations)),
            'power_allocation': spaces.Box(
                low=0.0, high=1.0, shape=(len(self.ground_stations),), dtype=np.float32
            ),
            'antenna_azimuth': spaces.Box(low=0.0, high=360.0, shape=(1,), dtype=np.float32),
            'antenna_elevation': spaces.Box(low=0.0, high=90.0, shape=(1,), dtype=np.float32)
        })
        
        # 초기화
        self.current_time = 0.0
        self.satellite_position = np.array([self.orbital_radius, 0.0, 0.0], dtype=np.float32)
        self.satellite_velocity = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.current_ground_station = 0
        self.power_allocation = np.ones(len(self.ground_stations)) / len(self.ground_stations)
        self.channel_conditions = np.ones(len(self.ground_stations))
        
        # 궤도 속도 계산
        self.orbital_velocity = math.sqrt(self.gravitational_parameter / self.orbital_radius)
        self.satellite_velocity[1] = self.orbital_velocity
        
    def _create_default_ground_stations(self) -> list:
        """기본 지상국 설정"""
        return [
            GroundStation(latitude=37.5665, longitude=126.9780, elevation=0.0),  # 서울
            GroundStation(latitude=35.6762, longitude=139.6503, elevation=0.0),  # 도쿄
            GroundStation(latitude=40.7128, longitude=-74.0060, elevation=0.0),  # 뉴욕
            GroundStation(latitude=51.5074, longitude=-0.1278, elevation=0.0),   # 런던
            GroundStation(latitude=-33.8688, longitude=151.2093, elevation=0.0), # 시드니
        ]
    
    def reset(self) -> Dict[str, np.ndarray]:
        """환경 초기화"""
        self.current_time = 0.0
        self.satellite_position = np.array([self.orbital_radius, 0.0, 0.0], dtype=np.float32)
        self.satellite_velocity = np.array([0.0, self.orbital_velocity, 0.0], dtype=np.float32)
        self.current_ground_station = 0
        self.power_allocation = np.ones(len(self.ground_stations)) / len(self.ground_stations)
        self.channel_conditions = np.random.uniform(0.5, 1.0, len(self.ground_stations))
        
        return self._get_observation()
    
    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, np.ndarray], float, bool, Dict]:
        """환경 스텝 실행"""
        # 행동 적용
        self._apply_action(action)
        
        # 궤도 역학 업데이트
        self._update_orbital_dynamics()
        
        # 채널 상태 업데이트
        self._update_channel_conditions()
        
        # 보상 계산
        reward = self._calculate_reward()
        
        # 관측값 생성
        observation = self._get_observation()
        
        # 종료 조건 확인
        done = self.current_time >= 1440.0  # 하루 종료
        
        info = {
            'satellite_position': self.satellite_position.copy(),
            'current_ground_station': self.current_ground_station,
            'communication_quality': self._calculate_communication_quality()
        }
        
        return observation, reward, done, info
    
    def _apply_action(self, action: Dict[str, Any]):
        """행동 적용"""
        # 지상국 선택
        if 'ground_station_selection' in action:
            self.current_ground_station = action['ground_station_selection']
        
        # 전력 할당
        if 'power_allocation' in action:
            power_allocation = np.array(action['power_allocation'])
            # 전력 합이 1이 되도록 정규화
            if np.sum(power_allocation) > 0:
                self.power_allocation = power_allocation / np.sum(power_allocation)
    
    def _update_orbital_dynamics(self):
        """궤도 역학 업데이트"""
        dt = 1.0  # 1분 간격
        
        # 원형 궤도 가정
        angular_velocity = 2 * math.pi / (self.config.orbital_period * 60)  # rad/s
        
        # 궤도 위치 업데이트
        angle = angular_velocity * dt
        cos_angle = math.cos(angle)
        sin_angle = math.sin(angle)
        
        x = self.satellite_position[0]
        y = self.satellite_position[1]
        
        new_x = x * cos_angle - y * sin_angle
        new_y = x * sin_angle + y * cos_angle
        
        self.satellite_position[0] = new_x
        self.satellite_position[1] = new_y
        
        # 속도 업데이트
        self.satellite_velocity[0] = -self.orbital_velocity * sin_angle
        self.satellite_velocity[1] = self.orbital_velocity * cos_angle
        
        # 시간 업데이트
        self.current_time += dt
    
    def _update_channel_conditions(self):
        """채널 상태 업데이트 (간단한 랜덤 모델)"""
        # 실제로는 대기 상태, 간섭 등을 고려해야 함
        noise = np.random.normal(0, 0.05, len(self.ground_stations))
        self.channel_conditions = np.clip(
            self.channel_conditions + noise, 0.0, 1.0
        )
    
    def _calculate_reward(self) -> float:
        """보상 계산"""
        # 통신 품질 기반 보상
        communication_quality = self._calculate_communication_quality()
        
        # 전력 효율성 고려
        power_efficiency = 1.0 - np.sum(self.power_allocation ** 2)  # 전력 분산 보상
        
        # 지상국 가시성 고려
        visibility_reward = self._calculate_visibility_reward()
        
        # 총 보상
        reward = communication_quality * 0.5 + power_efficiency * 0.3 + visibility_reward * 0.2
        
        return reward
    
    def _calculate_communication_quality(self) -> float:
        """통신 품질 계산"""
        if self.current_ground_station >= len(self.ground_stations):
            return 0.0
        
        gs = self.ground_stations[self.current_ground_station]
        
        # 거리 계산
        distance = self._calculate_distance_to_ground_station(gs)
        
        # 자유 공간 경로 손실
        path_loss = self._calculate_path_loss(distance)
        
        # 수신 전력 계산
        received_power = self._calculate_received_power(path_loss)
        
        # SNR 계산
        snr = self._calculate_snr(received_power)
        
        # 채널 상태 반영
        channel_factor = self.channel_conditions[self.current_ground_station]
        
        # 통신 품질 (0-1 범위)
        quality = min(1.0, snr / 20.0) * channel_factor  # 20dB를 최고 품질로 가정
        
        return quality
    
    def _calculate_distance_to_ground_station(self, gs: GroundStation) -> float:
        """지상국까지의 거리 계산"""
        # 지상국 위치를 직교 좌표로 변환
        lat_rad = math.radians(gs.latitude)
        lon_rad = math.radians(gs.longitude)
        
        gs_x = self.earth_radius * math.cos(lat_rad) * math.cos(lon_rad)
        gs_y = self.earth_radius * math.cos(lat_rad) * math.sin(lon_rad)
        gs_z = self.earth_radius * math.sin(lat_rad)
        
        gs_position = np.array([gs_x, gs_y, gs_z])
        
        # 거리 계산
        distance = np.linalg.norm(self.satellite_position - gs_position)
        
        return distance
    
    def _calculate_path_loss(self, distance: float) -> float:
        """자유 공간 경로 손실 계산 (dB)"""
        wavelength = 3e8 / self.config.frequency  # 파장
        path_loss_db = 20 * math.log10(distance) + 20 * math.log10(4 * math.pi / wavelength)
        return path_loss_db
    
    def _calculate_received_power(self, path_loss_db: float) -> float:
        """수신 전력 계산 (dBm)"""
        # 송신 전력 (dBm)
        tx_power_db = 10 * math.log10(self.config.max_power * 1000)  # W to dBm
        
        # 안테나 이득
        tx_gain_db = self.config.antenna_gain
        rx_gain_db = self.ground_stations[self.current_ground_station].antenna_gain
        
        # 수신 전력
        rx_power_db = tx_power_db + tx_gain_db + rx_gain_db - path_loss_db
        
        return rx_power_db
    
    def _calculate_snr(self, received_power_db: float) -> float:
        """SNR 계산 (dB)"""
        # 노이즈 전력 계산
        noise_power_db = 10 * math.log10(
            self.ground_stations[self.current_ground_station].noise_temperature * 
            1.38e-23 * self.config.bandwidth
        ) + 30  # dBm
        
        # SNR
        snr_db = received_power_db - noise_power_db
        
        return snr_db
    
    def _calculate_visibility_reward(self) -> float:
        """지상국 가시성 보상"""
        if self.current_ground_station >= len(self.ground_stations):
            return 0.0
        
        gs = self.ground_stations[self.current_ground_station]
        distance = self._calculate_distance_to_ground_station(gs)
        
        # 최소 고도각 확인 (5도 이상)
        min_elevation_angle = 5.0
        elevation_angle = self._calculate_elevation_angle(gs)
        
        if elevation_angle < min_elevation_angle:
            return 0.0
        
        # 거리 기반 보상 (가까울수록 높은 보상)
        max_distance = 2000e3  # 최대 통신 거리
        distance_reward = max(0.0, 1.0 - distance / max_distance)
        
        return distance_reward
    
    def _calculate_elevation_angle(self, gs: GroundStation) -> float:
        """지상국에서 본 위성의 고도각 계산"""
        # 지상국 위치를 직교 좌표로 변환
        lat_rad = math.radians(gs.latitude)
        lon_rad = math.radians(gs.longitude)
        
        gs_x = self.earth_radius * math.cos(lat_rad) * math.cos(lon_rad)
        gs_y = self.earth_radius * math.cos(lat_rad) * math.sin(lon_rad)
        gs_z = self.earth_radius * math.sin(lat_rad)
        
        gs_position = np.array([gs_x, gs_y, gs_z])
        
        # 상대 벡터
        relative_vector = self.satellite_position - gs_position
        
        # 고도각 계산
        horizontal_distance = math.sqrt(relative_vector[0]**2 + relative_vector[1]**2)
        elevation_angle = math.degrees(math.atan2(relative_vector[2], horizontal_distance))
        
        return elevation_angle
    
    def _get_observation(self) -> Dict[str, np.ndarray]:
        """현재 관측값 반환"""
        return {
            'satellite_position': self.satellite_position.copy(),
            'satellite_velocity': self.satellite_velocity.copy(),
            'current_ground_station': np.array([self.current_ground_station], dtype=np.int32),
            'power_allocation': self.power_allocation.copy(),
            'channel_conditions': self.channel_conditions.copy(),
            'time': np.array([self.current_time], dtype=np.float32)
        }
    
    def render(self, mode='human'):
        """환경 시각화"""
        if mode == 'human':
            print(f"Time: {self.current_time:.1f} min")
            print(f"Position: {self.satellite_position}")
            print(f"Current GS: {self.current_ground_station}")
            print(f"Power Allocation: {self.power_allocation}")
            print(f"Channel Conditions: {self.channel_conditions}")
            print("-" * 50)
