"""
Orbital Mechanics Simulation for LEO Satellites
저궤도 위성 궤도 역학 시뮬레이션
"""

import numpy as np
import math
from typing import Tuple, List, Dict, Any
from dataclasses import dataclass
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


@dataclass
class OrbitalElements:
    """궤도 요소"""
    semi_major_axis: float  # 장반축 (m)
    eccentricity: float      # 이심률
    inclination: float       # 경사각 (도)
    right_ascension: float   # 적경 (도)
    argument_of_perigee: float  # 근지점 인수 (도)
    mean_anomaly: float      # 평균 근점 이각 (도)


@dataclass
class SatelliteState:
    """위성 상태"""
    position: np.ndarray     # 위치 벡터 (m)
    velocity: np.ndarray     # 속도 벡터 (m/s)
    time: float             # 시간 (초)


class OrbitalMechanics:
    """궤도 역학 시뮬레이션 클래스"""
    
    def __init__(self):
        # 물리 상수
        self.mu = 3.986004418e14  # 지구 중력 상수 (m³/s²)
        self.earth_radius = 6.371e6  # 지구 반지름 (m)
        self.j2 = 1.08263e-3  # J2 항 (지구 납작도)
        
    def kepler_equation(self, mean_anomaly: float, eccentricity: float, 
                       tolerance: float = 1e-8, max_iterations: int = 100) -> float:
        """케플러 방정식 해결 (Newton-Raphson 방법)"""
        if eccentricity < 1e-6:
            return mean_anomaly
        
        E = mean_anomaly  # 초기 추정값
        
        for _ in range(max_iterations):
            f = E - eccentricity * math.sin(E) - mean_anomaly
            f_prime = 1 - eccentricity * math.cos(E)
            
            if abs(f_prime) < 1e-12:
                break
                
            E_new = E - f / f_prime
            
            if abs(E_new - E) < tolerance:
                return E_new
                
            E = E_new
        
        return E
    
    def orbital_elements_to_cartesian(self, elements: OrbitalElements) -> Tuple[np.ndarray, np.ndarray]:
        """궤도 요소를 직교 좌표로 변환"""
        a = elements.semi_major_axis
        e = elements.eccentricity
        i = math.radians(elements.inclination)
        Omega = math.radians(elements.right_ascension)
        omega = math.radians(elements.argument_of_perigee)
        M = math.radians(elements.mean_anomaly)
        
        # 편심 이각 계산
        E = self.kepler_equation(M, e)
        
        # 진근점 이각
        nu = 2 * math.atan2(math.sqrt(1 + e) * math.sin(E/2), 
                           math.sqrt(1 - e) * math.cos(E/2))
        
        # 궤도면에서의 위치와 속도
        r_orbital = a * (1 - e**2) / (1 + e * math.cos(nu))
        
        x_orbital = r_orbital * math.cos(nu)
        y_orbital = r_orbital * math.sin(nu)
        z_orbital = 0
        
        # 궤도면에서의 속도
        p = a * (1 - e**2)
        h = math.sqrt(self.mu * p)
        
        vx_orbital = -self.mu / h * math.sin(nu)
        vy_orbital = self.mu / h * (e + math.cos(nu))
        vz_orbital = 0
        
        # 궤도면 좌표
        r_orb = np.array([x_orbital, y_orbital, z_orbital])
        v_orb = np.array([vx_orbital, vy_orbital, vz_orbital])
        
        # 회전 행렬 (궤도면 → 지구 중심 좌표계)
        R1 = self._rotation_matrix_x(-omega)
        R2 = self._rotation_matrix_z(-Omega)
        R3 = self._rotation_matrix_x(-i)
        
        R = R3 @ R2 @ R1
        
        # 지구 중심 좌표계로 변환
        r_earth = R @ r_orb
        v_earth = R @ v_orb
        
        return r_earth, v_earth
    
    def cartesian_to_orbital_elements(self, position: np.ndarray, velocity: np.ndarray) -> OrbitalElements:
        """직교 좌표를 궤도 요소로 변환"""
        r = np.linalg.norm(position)
        v = np.linalg.norm(velocity)
        
        # 각운동량 벡터
        h = np.cross(position, velocity)
        h_magnitude = np.linalg.norm(h)
        
        # 궤도면 법선 벡터
        n = np.cross([0, 0, 1], h)
        n_magnitude = np.linalg.norm(n)
        
        # 에너지
        energy = v**2 / 2 - self.mu / r
        
        # 장반축
        a = -self.mu / (2 * energy)
        
        # 이심률
        e_vector = (1 / self.mu) * ((v**2 - self.mu / r) * position - np.dot(position, velocity) * velocity)
        e = np.linalg.norm(e_vector)
        
        # 경사각
        i = math.acos(h[2] / h_magnitude)
        
        # 적경
        if n_magnitude == 0:
            Omega = 0
        else:
            Omega = math.acos(n[0] / n_magnitude)
            if n[1] < 0:
                Omega = 2 * math.pi - Omega
        
        # 근지점 인수
        if n_magnitude == 0 or e < 1e-6:
            omega = 0
        else:
            omega = math.acos(np.dot(n, e_vector) / (n_magnitude * e))
            if e_vector[2] < 0:
                omega = 2 * math.pi - omega
        
        # 진근점 이각
        if e < 1e-6:
            nu = math.acos(position[0] / r)
            if position[1] < 0:
                nu = 2 * math.pi - nu
        else:
            nu = math.acos(np.dot(e_vector, position) / (e * r))
            if np.dot(position, velocity) < 0:
                nu = 2 * math.pi - nu
        
        # 평균 근점 이각
        E = 2 * math.atan2(math.sqrt(1 - e) * math.sin(nu/2), 
                          math.sqrt(1 + e) * math.cos(nu/2))
        M = E - e * math.sin(E)
        
        return OrbitalElements(
            semi_major_axis=a,
            eccentricity=e,
            inclination=math.degrees(i),
            right_ascension=math.degrees(Omega),
            argument_of_perigee=math.degrees(omega),
            mean_anomaly=math.degrees(M)
        )
    
    def propagate_orbit(self, initial_state: SatelliteState, time_step: float, 
                      duration: float, perturbations: bool = True) -> List[SatelliteState]:
        """궤도 전파"""
        states = [initial_state]
        current_time = initial_state.time
        
        while current_time < initial_state.time + duration:
            # 현재 상태에서 궤도 요소 계산
            elements = self.cartesian_to_orbital_elements(
                initial_state.position, initial_state.velocity
            )
            
            # 평균 근점 이각 업데이트
            n = math.sqrt(self.mu / elements.semi_major_axis**3)  # 평균 운동
            delta_M = n * time_step
            elements.mean_anomaly += math.degrees(delta_M)
            
            # 새로운 위치와 속도 계산
            new_position, new_velocity = self.orbital_elements_to_cartesian(elements)
            
            # 섭동 적용
            if perturbations:
                new_position, new_velocity = self._apply_perturbations(
                    new_position, new_velocity, current_time + time_step
                )
            
            # 새로운 상태 생성
            new_state = SatelliteState(
                position=new_position,
                velocity=new_velocity,
                time=current_time + time_step
            )
            
            states.append(new_state)
            current_time += time_step
        
        return states
    
    def _apply_perturbations(self, position: np.ndarray, velocity: np.ndarray, 
                           time: float) -> Tuple[np.ndarray, np.ndarray]:
        """궤도 섭동 적용 (J2 항)"""
        r = np.linalg.norm(position)
        x, y, z = position
        
        # J2 섭동 가속도
        factor = 3 * self.mu * self.j2 * self.earth_radius**2 / (2 * r**5)
        
        ax = factor * x * (5 * z**2 / r**2 - 1)
        ay = factor * y * (5 * z**2 / r**2 - 1)
        az = factor * z * (5 * z**2 / r**2 - 3)
        
        perturbation_acceleration = np.array([ax, ay, az])
        
        # 속도 업데이트 (간단한 오일러 방법)
        dt = 1.0  # 1초
        new_velocity = velocity + perturbation_acceleration * dt
        
        # 위치 업데이트
        new_position = position + new_velocity * dt
        
        return new_position, new_velocity
    
    def _rotation_matrix_x(self, angle: float) -> np.ndarray:
        """X축 회전 행렬"""
        c, s = math.cos(angle), math.sin(angle)
        return np.array([
            [1, 0, 0],
            [0, c, -s],
            [0, s, c]
        ])
    
    def _rotation_matrix_z(self, angle: float) -> np.ndarray:
        """Z축 회전 행렬"""
        c, s = math.cos(angle), math.sin(angle)
        return np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ])
    
    def calculate_ground_track(self, states: List[SatelliteState]) -> List[Tuple[float, float]]:
        """지상 궤적 계산"""
        ground_track = []
        
        for state in states:
            # 위성의 지구 중심 좌표를 지리 좌표로 변환
            lat, lon = self._cartesian_to_latlon(state.position)
            ground_track.append((lat, lon))
        
        return ground_track
    
    def _cartesian_to_latlon(self, position: np.ndarray) -> Tuple[float, float]:
        """직교 좌표를 위도/경도로 변환"""
        x, y, z = position
        
        # 위도
        lat = math.degrees(math.asin(z / np.linalg.norm(position)))
        
        # 경도
        lon = math.degrees(math.atan2(y, x))
        
        return lat, lon
    
    def calculate_visibility(self, satellite_position: np.ndarray, 
                           ground_station_lat: float, ground_station_lon: float,
                           min_elevation: float = 5.0) -> Tuple[bool, float, float]:
        """지상국 가시성 계산"""
        # 지상국 위치를 직교 좌표로 변환
        lat_rad = math.radians(ground_station_lat)
        lon_rad = math.radians(ground_station_lon)
        
        gs_x = self.earth_radius * math.cos(lat_rad) * math.cos(lon_rad)
        gs_y = self.earth_radius * math.cos(lat_rad) * math.sin(lon_rad)
        gs_z = self.earth_radius * math.sin(lat_rad)
        
        gs_position = np.array([gs_x, gs_y, gs_z])
        
        # 상대 벡터
        relative_vector = satellite_position - gs_position
        distance = np.linalg.norm(relative_vector)
        
        # 고도각 계산
        horizontal_distance = math.sqrt(relative_vector[0]**2 + relative_vector[1]**2)
        elevation_angle = math.degrees(math.atan2(relative_vector[2], horizontal_distance))
        
        # 방위각 계산
        azimuth_angle = math.degrees(math.atan2(relative_vector[1], relative_vector[0]))
        if azimuth_angle < 0:
            azimuth_angle += 360
        
        # 가시성 확인
        visible = elevation_angle >= min_elevation
        
        return visible, elevation_angle, azimuth_angle
    
    def plot_orbit(self, states: List[SatelliteState], ground_stations: List[Dict] = None):
        """궤도 시각화"""
        fig = plt.figure(figsize=(12, 8))
        
        # 3D 궤도 플롯
        ax1 = fig.add_subplot(121, projection='3d')
        
        # 지구 그리기
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x_earth = self.earth_radius * np.outer(np.cos(u), np.sin(v))
        y_earth = self.earth_radius * np.outer(np.sin(u), np.sin(v))
        z_earth = self.earth_radius * np.outer(np.ones(np.size(u)), np.cos(v))
        
        ax1.plot_surface(x_earth, y_earth, z_earth, alpha=0.3, color='blue')
        
        # 궤도 그리기
        positions = np.array([state.position for state in states])
        ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'r-', linewidth=2)
        ax1.scatter(positions[0, 0], positions[0, 1], positions[0, 1], 
                   color='green', s=100, label='Start')
        ax1.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], 
                   color='red', s=100, label='End')
        
        # 지상국 표시
        if ground_stations:
            for gs in ground_stations:
                lat_rad = math.radians(gs['latitude'])
                lon_rad = math.radians(gs['longitude'])
                
                gs_x = self.earth_radius * math.cos(lat_rad) * math.cos(lon_rad)
                gs_y = self.earth_radius * math.cos(lat_rad) * math.sin(lon_rad)
                gs_z = self.earth_radius * math.sin(lat_rad)
                
                ax1.scatter(gs_x, gs_y, gs_z, color='orange', s=50, marker='^')
        
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title('Satellite Orbit')
        ax1.legend()
        
        # 지상 궤적 플롯
        ax2 = fig.add_subplot(122)
        
        ground_track = self.calculate_ground_track(states)
        lats, lons = zip(*ground_track)
        
        ax2.plot(lons, lats, 'b-', linewidth=2)
        ax2.scatter(lons[0], lats[0], color='green', s=100, label='Start')
        ax2.scatter(lons[-1], lats[-1], color='red', s=100, label='End')
        
        # 지상국 표시
        if ground_stations:
            for gs in ground_stations:
                ax2.scatter(gs['longitude'], gs['latitude'], 
                           color='orange', s=50, marker='^')
        
        ax2.set_xlabel('Longitude (degrees)')
        ax2.set_ylabel('Latitude (degrees)')
        ax2.set_title('Ground Track')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def calculate_orbital_period(self, semi_major_axis: float) -> float:
        """궤도 주기 계산"""
        return 2 * math.pi * math.sqrt(semi_major_axis**3 / self.mu)
    
    def calculate_orbital_velocity(self, semi_major_axis: float, 
                                 eccentricity: float, true_anomaly: float) -> float:
        """궤도 속도 계산"""
        a = semi_major_axis
        e = eccentricity
        nu = math.radians(true_anomaly)
        
        v = math.sqrt(self.mu * (2 / (a * (1 - e**2)) - 1 / a))
        return v
