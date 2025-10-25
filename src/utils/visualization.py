"""
Visualization and Analysis Tools for LEO Satellite Communication Optimization
저궤도 위성통신 최적화 시각화 및 분석 도구
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import json
from pathlib import Path


class SatelliteVisualizer:
    """위성통신 시각화 클래스"""
    
    def __init__(self, style: str = "seaborn-v0_8"):
        plt.style.use(style)
        sns.set_palette("husl")
        
    def plot_satellite_orbit_3d(self, positions: np.ndarray, 
                               ground_stations: List[Dict] = None,
                               title: str = "Satellite Orbit"):
        """3D 궤도 시각화"""
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # 지구 그리기
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        earth_radius = 6.371e6
        
        x_earth = earth_radius * np.outer(np.cos(u), np.sin(v))
        y_earth = earth_radius * np.outer(np.sin(u), np.sin(v))
        z_earth = earth_radius * np.outer(np.ones(np.size(u)), np.cos(v))
        
        ax.plot_surface(x_earth, y_earth, z_earth, alpha=0.3, color='blue', label='Earth')
        
        # 궤도 그리기
        if len(positions.shape) == 2:
            ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 
                   'r-', linewidth=2, label='Satellite Orbit')
            ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2], 
                      color='green', s=100, label='Start')
            ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2], 
                      color='red', s=100, label='End')
        
        # 지상국 표시
        if ground_stations:
            for i, gs in enumerate(ground_stations):
                lat_rad = np.radians(gs['latitude'])
                lon_rad = np.radians(gs['longitude'])
                
                gs_x = earth_radius * np.cos(lat_rad) * np.cos(lon_rad)
                gs_y = earth_radius * np.cos(lat_rad) * np.sin(lon_rad)
                gs_z = earth_radius * np.sin(lat_rad)
                
                ax.scatter(gs_x, gs_y, gs_z, color='orange', s=50, marker='^',
                          label=f'GS {i+1}' if i < 3 else "")
        
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(title)
        ax.legend()
        
        plt.tight_layout()
        return fig
    
    def plot_ground_track(self, lats: List[float], lons: List[float],
                          ground_stations: List[Dict] = None,
                          title: str = "Ground Track"):
        """지상 궤적 시각화"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # 지상 궤적 그리기
        ax.plot(lons, lats, 'b-', linewidth=2, label='Ground Track')
        ax.scatter(lons[0], lats[0], color='green', s=100, label='Start')
        ax.scatter(lons[-1], lats[-1], color='red', s=100, label='End')
        
        # 지상국 표시
        if ground_stations:
            for i, gs in enumerate(ground_stations):
                ax.scatter(gs['longitude'], gs['latitude'], 
                          color='orange', s=50, marker='^',
                          label=f'GS {i+1}' if i < 3 else "")
        
        ax.set_xlabel('Longitude (degrees)')
        ax.set_ylabel('Latitude (degrees)')
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
        
        plt.tight_layout()
        return fig
    
    def plot_communication_quality(self, times: List[float], qualities: List[float],
                                  snr_values: List[float] = None,
                                  title: str = "Communication Quality"):
        """통신 품질 시각화"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # 통신 품질
        axes[0].plot(times, qualities, 'b-', linewidth=2)
        axes[0].set_ylabel('Quality Score')
        axes[0].set_title('Communication Quality Over Time')
        axes[0].grid(True)
        
        # SNR
        if snr_values is not None and len(snr_values) > 0:
            axes[1].plot(times, snr_values, 'r-', linewidth=2)
            axes[1].set_xlabel('Time (minutes)')
            axes[1].set_ylabel('SNR (dB)')
            axes[1].set_title('Signal-to-Noise Ratio Over Time')
            axes[1].grid(True)
        
        plt.tight_layout()
        return fig
    
    def plot_power_allocation(self, times: List[float], power_data: Dict[str, List[float]],
                             title: str = "Power Allocation"):
        """전력 할당 시각화"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # 누적 영역 그래프
        bottom = np.zeros(len(times))
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        
        for i, (station, powers) in enumerate(power_data.items()):
            ax.fill_between(times, bottom, bottom + powers, 
                          label=f'Station {station}', color=colors[i % len(colors)], alpha=0.7)
            bottom += powers
        
        ax.set_xlabel('Time (minutes)')
        ax.set_ylabel('Power Allocation')
        ax.set_title(title)
        ax.legend()
        ax.grid(True)
        
        plt.tight_layout()
        return fig
    
    def plot_training_metrics(self, metrics_file: str, save_path: str = None):
        """학습 메트릭 시각화"""
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 에피소드 보상
        if 'episode_rewards' in metrics:
            axes[0, 0].plot(metrics['episode_rewards'])
            axes[0, 0].set_title('Episode Rewards')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Reward')
            axes[0, 0].grid(True)
            
            # 이동 평균
            window = 50
            if len(metrics['episode_rewards']) >= window:
                moving_avg = np.convolve(metrics['episode_rewards'], 
                                       np.ones(window)/window, mode='valid')
                axes[0, 0].plot(range(window-1, len(metrics['episode_rewards'])), 
                               moving_avg, 'r-', linewidth=2, label=f'Moving Avg (window={window})')
                axes[0, 0].legend()
        
        # 에피소드 길이
        if 'episode_lengths' in metrics:
            axes[0, 1].plot(metrics['episode_lengths'])
            axes[0, 1].set_title('Episode Lengths')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Length')
            axes[0, 1].grid(True)
        
        # 통신 품질
        if 'communication_quality' in metrics:
            axes[1, 0].plot(metrics['communication_quality'])
            axes[1, 0].set_title('Communication Quality')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Quality Score')
            axes[1, 0].grid(True)
        
        # 전력 효율성
        if 'power_efficiency' in metrics:
            axes[1, 1].plot(metrics['power_efficiency'])
            axes[1, 1].set_title('Power Efficiency')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Efficiency Score')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_heatmap(self, data: np.ndarray, x_labels: List[str], y_labels: List[str],
                    title: str = "Heatmap", cmap: str = "viridis"):
        """히트맵 시각화"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(data, cmap=cmap, aspect='auto')
        
        # 축 레이블 설정
        ax.set_xticks(range(len(x_labels)))
        ax.set_yticks(range(len(y_labels)))
        ax.set_xticklabels(x_labels)
        ax.set_yticklabels(y_labels)
        
        # 컬러바 추가
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Value')
        
        ax.set_title(title)
        
        # 값 표시
        for i in range(len(y_labels)):
            for j in range(len(x_labels)):
                text = ax.text(j, i, f'{data[i, j]:.2f}',
                             ha="center", va="center", color="white")
        
        plt.tight_layout()
        return fig
    
    def plot_optimization_comparison(self, results: Dict[str, Dict[str, float]],
                                   title: str = "Optimization Comparison"):
        """최적화 결과 비교"""
        methods = list(results.keys())
        metrics = list(results[methods[0]].keys())
        
        x = np.arange(len(metrics))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for i, method in enumerate(methods):
            values = [results[method][metric] for metric in metrics]
            ax.bar(x + i * width, values, width, label=method)
        
        ax.set_xlabel('Metrics')
        ax.set_ylabel('Values')
        ax.set_title(title)
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


class InteractiveVisualizer:
    """인터랙티브 시각화 클래스 (Plotly 사용)"""
    
    def __init__(self):
        pass
    
    def create_3d_orbit_plot(self, positions: np.ndarray, 
                            ground_stations: List[Dict] = None,
                            title: str = "Interactive Satellite Orbit"):
        """인터랙티브 3D 궤도 플롯"""
        fig = go.Figure()
        
        # 지구 추가
        earth_radius = 6.371e6
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        
        x_earth = earth_radius * np.outer(np.cos(u), np.sin(v))
        y_earth = earth_radius * np.outer(np.sin(u), np.sin(v))
        z_earth = earth_radius * np.outer(np.ones(np.size(u)), np.cos(v))
        
        fig.add_trace(go.Surface(
            x=x_earth, y=y_earth, z=z_earth,
            colorscale='Blues',
            opacity=0.3,
            name='Earth'
        ))
        
        # 궤도 추가
        if len(positions.shape) == 2:
            fig.add_trace(go.Scatter3d(
                x=positions[:, 0],
                y=positions[:, 1],
                z=positions[:, 2],
                mode='lines',
                line=dict(color='red', width=5),
                name='Satellite Orbit'
            ))
            
            # 시작점과 끝점
            fig.add_trace(go.Scatter3d(
                x=[positions[0, 0]],
                y=[positions[0, 1]],
                z=[positions[0, 2]],
                mode='markers',
                marker=dict(color='green', size=10),
                name='Start'
            ))
            
            fig.add_trace(go.Scatter3d(
                x=[positions[-1, 0]],
                y=[positions[-1, 1]],
                z=[positions[-1, 2]],
                mode='markers',
                marker=dict(color='red', size=10),
                name='End'
            ))
        
        # 지상국 추가
        if ground_stations:
            for i, gs in enumerate(ground_stations):
                lat_rad = np.radians(gs['latitude'])
                lon_rad = np.radians(gs['longitude'])
                
                gs_x = earth_radius * np.cos(lat_rad) * np.cos(lon_rad)
                gs_y = earth_radius * np.cos(lat_rad) * np.sin(lon_rad)
                gs_z = earth_radius * np.sin(lat_rad)
                
                fig.add_trace(go.Scatter3d(
                    x=[gs_x],
                    y=[gs_y],
                    z=[gs_z],
                    mode='markers',
                    marker=dict(color='orange', size=8, symbol='triangle-up'),
                    name=f'Ground Station {i+1}'
                ))
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='X (m)',
                yaxis_title='Y (m)',
                zaxis_title='Z (m)'
            )
        )
        
        return fig
    
    def create_communication_dashboard(self, data: Dict[str, List[float]]):
        """통신 대시보드 생성"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Throughput', 'SNR', 'Latency', 'Power Consumption'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # 처리량
        if 'throughput' in data:
            fig.add_trace(
                go.Scatter(y=data['throughput'], name='Throughput', line=dict(color='blue')),
                row=1, col=1
            )
        
        # SNR
        if 'snr' in data:
            fig.add_trace(
                go.Scatter(y=data['snr'], name='SNR', line=dict(color='red')),
                row=1, col=2
            )
        
        # 지연시간
        if 'latency' in data:
            fig.add_trace(
                go.Scatter(y=data['latency'], name='Latency', line=dict(color='green')),
                row=2, col=1
            )
        
        # 전력 소비
        if 'power' in data:
            fig.add_trace(
                go.Scatter(y=data['power'], name='Power', line=dict(color='orange')),
                row=2, col=2
            )
        
        fig.update_layout(height=600, showlegend=True, title_text="Communication Dashboard")
        return fig


class AnalysisTools:
    """분석 도구 클래스"""
    
    def __init__(self):
        pass
    
    def calculate_statistics(self, data: List[float]) -> Dict[str, float]:
        """통계 계산"""
        return {
            'mean': np.mean(data),
            'std': np.std(data),
            'min': np.min(data),
            'max': np.max(data),
            'median': np.median(data),
            'q25': np.percentile(data, 25),
            'q75': np.percentile(data, 75)
        }
    
    def analyze_communication_performance(self, metrics: Dict[str, List[float]]) -> Dict[str, Any]:
        """통신 성능 분석"""
        analysis = {}
        
        for metric_name, values in metrics.items():
            if values:
                analysis[metric_name] = self.calculate_statistics(values)
        
        return analysis
    
    def compare_algorithms(self, results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """알고리즘 비교"""
        df = pd.DataFrame(results).T
        return df
    
    def generate_report(self, analysis_results: Dict[str, Any], 
                       save_path: str = None) -> str:
        """분석 보고서 생성"""
        report = "# LEO Satellite Communication Optimization Analysis Report\n\n"
        
        for section, data in analysis_results.items():
            report += f"## {section}\n\n"
            
            if isinstance(data, dict):
                for key, value in data.items():
                    if isinstance(value, (int, float)):
                        report += f"- **{key}**: {value:.4f}\n"
                    else:
                        report += f"- **{key}**: {value}\n"
            else:
                report += f"{data}\n"
            
            report += "\n"
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report)
        
        return report


def main():
    """시각화 예제"""
    # 예제 데이터 생성
    times = np.linspace(0, 1440, 100)
    positions = np.random.randn(100, 3) * 7e6  # 위성 위치
    qualities = np.random.uniform(0.5, 1.0, 100)  # 통신 품질
    
    # 지상국 데이터
    ground_stations = [
        {'latitude': 37.5665, 'longitude': 126.9780},
        {'latitude': 35.6762, 'longitude': 139.6503},
        {'latitude': 40.7128, 'longitude': -74.0060}
    ]
    
    # 시각화 도구 초기화
    visualizer = SatelliteVisualizer()
    
    # 3D 궤도 시각화
    fig1 = visualizer.plot_satellite_orbit_3d(positions, ground_stations)
    plt.show()
    
    # 지상 궤적 시각화
    lats = np.random.uniform(-60, 60, 100)
    lons = np.random.uniform(-180, 180, 100)
    fig2 = visualizer.plot_ground_track(lats, lons, ground_stations)
    plt.show()
    
    # 통신 품질 시각화
    snr_values = np.random.uniform(10, 30, 100)
    fig3 = visualizer.plot_communication_quality(times, qualities, snr_values)
    plt.show()


if __name__ == "__main__":
    main()
