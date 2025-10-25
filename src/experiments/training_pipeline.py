"""
Training Pipeline for LEO Satellite Communication Optimization
저궤도 위성통신 최적화 학습 파이프라인
"""

import os
import json
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, asdict
import logging
from pathlib import Path

# 프로젝트 내부 모듈
from src.environment.satellite_env import LEOSatelliteEnv, SatelliteConfig, GroundStation
from src.agents.ppo_agent import SatellitePPOAgent
from src.agents.dqn_agent import SatelliteDQNAgent
from src.models.optimization_objectives import CommunicationOptimizer, CommunicationMetrics, OptimizationObjective


@dataclass
class TrainingConfig:
    """학습 설정"""
    # 환경 설정
    episode_length: int = 1440  # 에피소드 길이 (분)
    max_episodes: int = 1000    # 최대 에피소드 수
    
    # 에이전트 설정
    agent_type: str = "PPO"    # "PPO" 또는 "DQN"
    learning_rate: float = 3e-4
    gamma: float = 0.99
    
    # PPO 설정
    ppo_epochs: int = 4
    ppo_clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    
    # DQN 설정
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.995
    target_update: int = 100
    memory_size: int = 10000
    batch_size: int = 32
    
    # 학습 설정
    save_interval: int = 100    # 모델 저장 간격
    eval_interval: int = 50     # 평가 간격
    log_interval: int = 10      # 로그 출력 간격
    
    # 디렉토리 설정
    save_dir: str = "experiments/results"
    model_dir: str = "experiments/models"
    log_dir: str = "experiments/logs"


class TrainingPipeline:
    """학습 파이프라인 클래스"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.setup_logging()
        self.setup_directories()
        
        # 환경 초기화
        self.setup_environment()
        
        # 에이전트 초기화
        self.setup_agent()
        
        # 최적화 도구 초기화
        self.optimizer = CommunicationOptimizer()
        
        # 학습 메트릭
        self.training_metrics = {
            'episode_rewards': [],
            'episode_lengths': [],
            'communication_quality': [],
            'power_efficiency': [],
            'losses': []
        }
        
    def setup_logging(self):
        """로깅 설정"""
        log_dir = Path(self.config.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / 'training.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
    def setup_directories(self):
        """디렉토리 설정"""
        for dir_path in [self.config.save_dir, self.config.model_dir, self.config.log_dir]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    def setup_environment(self):
        """환경 설정"""
        # 위성 설정
        satellite_config = SatelliteConfig(
            altitude=550e3,  # 550km 고도
            orbital_period=95.0,  # 95분 주기
            max_power=100.0,
            antenna_gain=20.0,
            frequency=2.4e9,
            bandwidth=20e6
        )
        
        # 지상국 설정
        ground_stations = [
            GroundStation(latitude=37.5665, longitude=126.9780, elevation=0.0),  # 서울
            GroundStation(latitude=35.6762, longitude=139.6503, elevation=0.0),  # 도쿄
            GroundStation(latitude=40.7128, longitude=-74.0060, elevation=0.0),  # 뉴욕
            GroundStation(latitude=51.5074, longitude=-0.1278, elevation=0.0),   # 런던
            GroundStation(latitude=-33.8688, longitude=151.2093, elevation=0.0), # 시드니
        ]
        
        self.env = LEOSatelliteEnv(satellite_config, ground_stations)
        
    def setup_agent(self):
        """에이전트 설정"""
        # 상태 차원 계산
        state_dim = (3 + 3 + 1 + 5 + 5 + 1)  # position + velocity + current_gs + power + channel + time
        
        if self.config.agent_type == "PPO":
            self.agent = SatellitePPOAgent(
                state_dim=state_dim,
                action_dim=8,  # 지상국 선택 + 전력 할당 + 안테나 방향
                lr=self.config.learning_rate,
                gamma=self.config.gamma,
                eps_clip=self.config.ppo_clip,
                value_coef=self.config.value_coef,
                entropy_coef=self.config.entropy_coef
            )
        elif self.config.agent_type == "DQN":
            self.agent = SatelliteDQNAgent(
                state_dim=state_dim,
                action_dim=60,  # 5*3*4 = 60 (지상국*전력패턴*안테나방향)
                lr=self.config.learning_rate,
                gamma=self.config.gamma,
                epsilon=self.config.epsilon_start,
                epsilon_min=self.config.epsilon_end,
                epsilon_decay=self.config.epsilon_decay,
                target_update=self.config.target_update,
                memory_size=self.config.memory_size,
                batch_size=self.config.batch_size
            )
        else:
            raise ValueError(f"Unknown agent type: {self.config.agent_type}")
    
    def train(self):
        """학습 실행"""
        self.logger.info("Starting training...")
        self.logger.info(f"Agent type: {self.config.agent_type}")
        self.logger.info(f"Max episodes: {self.config.max_episodes}")
        
        start_time = time.time()
        
        for episode in range(self.config.max_episodes):
            episode_start_time = time.time()
            
            # 에피소드 실행
            episode_reward, episode_length, metrics = self.run_episode()
            
            # 메트릭 저장
            self.training_metrics['episode_rewards'].append(episode_reward)
            self.training_metrics['episode_lengths'].append(episode_length)
            self.training_metrics['communication_quality'].append(metrics.get('communication_quality', 0.0))
            self.training_metrics['power_efficiency'].append(metrics.get('power_efficiency', 0.0))
            
            # 에이전트 업데이트
            if self.config.agent_type == "PPO":
                if len(self.agent.memory) >= 64:  # 배치 크기
                    self.agent.update(batch_size=64, epochs=self.config.ppo_epochs)
            elif self.config.agent_type == "DQN":
                self.agent.update()
            
            # 로그 출력
            if episode % self.config.log_interval == 0:
                avg_reward = np.mean(self.training_metrics['episode_rewards'][-10:])
                avg_length = np.mean(self.training_metrics['episode_lengths'][-10:])
                avg_quality = np.mean(self.training_metrics['communication_quality'][-10:])
                
                episode_time = time.time() - episode_start_time
                
                self.logger.info(
                    f"Episode {episode:4d} | "
                    f"Reward: {episode_reward:8.2f} | "
                    f"Avg Reward: {avg_reward:8.2f} | "
                    f"Length: {episode_length:4d} | "
                    f"Quality: {avg_quality:.3f} | "
                    f"Time: {episode_time:.2f}s"
                )
            
            # 모델 저장
            if episode % self.config.save_interval == 0 and episode > 0:
                self.save_model(episode)
                self.save_metrics()
            
            # 평가
            if episode % self.config.eval_interval == 0 and episode > 0:
                self.evaluate(episode)
        
        total_time = time.time() - start_time
        self.logger.info(f"Training completed in {total_time:.2f} seconds")
        
        # 최종 모델 저장
        self.save_model("final")
        self.save_metrics()
        self.plot_training_curves()
    
    def run_episode(self) -> Tuple[float, int, Dict[str, float]]:
        """에피소드 실행"""
        state = self.env.reset()
        total_reward = 0.0
        episode_length = 0
        metrics = {}
        
        for step in range(self.config.episode_length):
            # 행동 선택
            if self.config.agent_type == "PPO":
                action, log_prob, value = self.agent.get_action(state, deterministic=False)
            else:
                action = self.agent.get_action(state, training=True)
                log_prob = None
                value = None
            
            # 환경 스텝
            next_state, reward, done, info = self.env.step(action)
            
            # 전환 저장
            if self.config.agent_type == "PPO":
                self.agent.store_transition(
                    state, action, reward, next_state, done, log_prob, value
                )
            else:
                self.agent.store_transition(
                    state, action, reward, next_state, done
                )
            
            # 메트릭 업데이트
            total_reward += reward
            episode_length += 1
            
            # 통신 품질 계산
            if step % 10 == 0:  # 10분마다 계산
                quality = self.calculate_communication_quality(state, action)
                metrics['communication_quality'] = quality
            
            # 전력 효율성 계산
            if step % 10 == 0:
                efficiency = self.calculate_power_efficiency(action)
                metrics['power_efficiency'] = efficiency
            
            state = next_state
            
            if done:
                break
        
        return total_reward, episode_length, metrics
    
    def calculate_communication_quality(self, state: Dict[str, np.ndarray], 
                                     action: Dict[str, Any]) -> float:
        """통신 품질 계산"""
        # 간단한 품질 지표 (실제로는 더 복잡한 계산 필요)
        snr = 20.0  # 기본 SNR
        throughput = 1e6  # 기본 처리량
        
        # 거리 기반 품질 조정
        satellite_pos = state['satellite_position']
        current_gs = int(state['current_ground_station'][0])
        
        # 지상국까지의 거리 계산
        gs = self.env.ground_stations[current_gs]
        distance = self.env._calculate_distance_to_ground_station(gs)
        
        # 거리가 가까울수록 높은 품질
        distance_factor = max(0.1, 1.0 - distance / 2000e3)
        
        quality = (snr / 30.0) * (throughput / 1e6) * distance_factor
        
        return min(1.0, quality)
    
    def calculate_power_efficiency(self, action: Dict[str, Any]) -> float:
        """전력 효율성 계산"""
        power_allocation = action.get('power_allocation', np.array([0.2, 0.2, 0.2, 0.2, 0.2]))
        
        # 전력 분산도 계산 (분산이 클수록 효율성 낮음)
        power_variance = np.var(power_allocation)
        efficiency = 1.0 - power_variance
        
        return max(0.0, efficiency)
    
    def evaluate(self, episode: int):
        """에이전트 평가"""
        self.logger.info(f"Evaluating at episode {episode}...")
        
        eval_episodes = 5
        eval_rewards = []
        eval_qualities = []
        
        for _ in range(eval_episodes):
            state = self.env.reset()
            total_reward = 0.0
            total_quality = 0.0
            steps = 0
            
            for step in range(self.config.episode_length):
                # 결정적 행동 선택
                if self.config.agent_type == "PPO":
                    action, _, _ = self.agent.get_action(state, deterministic=True)
                else:
                    action = self.agent.get_action(state, training=False)
                
                next_state, reward, done, _ = self.env.step(action)
                
                total_reward += reward
                total_quality += self.calculate_communication_quality(state, action)
                steps += 1
                
                state = next_state
                
                if done:
                    break
            
            eval_rewards.append(total_reward)
            eval_qualities.append(total_quality / steps if steps > 0 else 0.0)
        
        avg_reward = np.mean(eval_rewards)
        avg_quality = np.mean(eval_qualities)
        
        self.logger.info(f"Evaluation - Avg Reward: {avg_reward:.2f}, Avg Quality: {avg_quality:.3f}")
        
        # 평가 결과 저장
        eval_results = {
            'episode': episode,
            'avg_reward': avg_reward,
            'avg_quality': avg_quality,
            'rewards': eval_rewards,
            'qualities': eval_qualities
        }
        
        eval_file = Path(self.config.save_dir) / f"evaluation_episode_{episode}.json"
        with open(eval_file, 'w') as f:
            json.dump(eval_results, f, indent=2)
    
    def save_model(self, episode: str):
        """모델 저장"""
        model_path = Path(self.config.model_dir) / f"{self.config.agent_type}_episode_{episode}.pth"
        self.agent.save(str(model_path))
        self.logger.info(f"Model saved: {model_path}")
    
    def save_metrics(self):
        """메트릭 저장"""
        metrics_file = Path(self.config.save_dir) / "training_metrics.json"
        
        # numpy 배열을 리스트로 변환
        metrics_dict = {}
        for key, values in self.training_metrics.items():
            if isinstance(values, list) and len(values) > 0 and isinstance(values[0], np.ndarray):
                metrics_dict[key] = [v.tolist() if isinstance(v, np.ndarray) else v for v in values]
            else:
                metrics_dict[key] = values
        
        with open(metrics_file, 'w') as f:
            json.dump(metrics_dict, f, indent=2)
    
    def plot_training_curves(self):
        """학습 곡선 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 보상 곡선
        axes[0, 0].plot(self.training_metrics['episode_rewards'])
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True)
        
        # 이동 평균 보상
        window = 50
        if len(self.training_metrics['episode_rewards']) >= window:
            moving_avg = np.convolve(self.training_metrics['episode_rewards'], 
                                   np.ones(window)/window, mode='valid')
            axes[0, 1].plot(moving_avg)
            axes[0, 1].set_title(f'Moving Average Rewards (window={window})')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Average Reward')
            axes[0, 1].grid(True)
        
        # 통신 품질
        if self.training_metrics['communication_quality']:
            axes[1, 0].plot(self.training_metrics['communication_quality'])
            axes[1, 0].set_title('Communication Quality')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Quality Score')
            axes[1, 0].grid(True)
        
        # 전력 효율성
        if self.training_metrics['power_efficiency']:
            axes[1, 1].plot(self.training_metrics['power_efficiency'])
            axes[1, 1].set_title('Power Efficiency')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Efficiency Score')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        # 그래프 저장
        plot_path = Path(self.config.save_dir) / "training_curves.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        self.logger.info(f"Training curves saved: {plot_path}")


def main():
    """메인 함수"""
    # 학습 설정
    config = TrainingConfig(
        max_episodes=500,
        agent_type="PPO",  # 또는 "DQN"
        learning_rate=3e-4,
        save_interval=50,
        eval_interval=25
    )
    
    # 학습 파이프라인 실행
    pipeline = TrainingPipeline(config)
    pipeline.train()


if __name__ == "__main__":
    main()
