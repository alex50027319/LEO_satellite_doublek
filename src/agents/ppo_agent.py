"""
Proximal Policy Optimization (PPO) Agent for Satellite Communication Optimization
위성통신 최적화를 위한 PPO 에이전트
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Any
from collections import deque
import random


class SatellitePPONetwork(nn.Module):
    """위성통신 최적화를 위한 PPO 신경망"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        
        # 공통 특징 추출기
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Actor 네트워크 (정책)
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # Critic 네트워크 (가치 함수)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 행동 분포를 위한 파라미터
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """순전파"""
        features = self.feature_extractor(state)
        
        # Actor 출력
        action_mean = self.actor(features)
        action_std = torch.exp(self.log_std)
        
        # Critic 출력
        value = self.critic(features)
        
        return action_mean, action_std, value
    
    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """행동 선택"""
        action_mean, action_std, value = self.forward(state)
        
        if deterministic:
            return action_mean, value
        
        # 정규분포에서 샘플링
        dist = torch.distributions.Normal(action_mean, action_std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action, log_prob, value


class SatellitePPOAgent:
    """위성통신 최적화를 위한 PPO 에이전트"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        eps_clip: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        device: str = 'cpu'
    ):
        self.device = torch.device(device)
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        
        # 네트워크 초기화
        self.network = SatellitePPONetwork(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
        # 경험 버퍼
        self.memory = []
        
    def get_action(self, state: Dict[str, np.ndarray], deterministic: bool = False) -> Dict[str, Any]:
        """행동 선택"""
        # 상태를 텐서로 변환
        state_tensor = self._state_to_tensor(state)
        
        with torch.no_grad():
            if deterministic:
                action_mean, value = self.network.get_action(state_tensor, deterministic=True)
                action = action_mean
                log_prob = None
            else:
                action, log_prob, value = self.network.get_action(state_tensor, deterministic=False)
        
        # 행동을 딕셔너리 형태로 변환
        action_dict = self._tensor_to_action(action)
        
        return action_dict, log_prob, value
    
    def store_transition(
        self,
        state: Dict[str, np.ndarray],
        action: Dict[str, Any],
        reward: float,
        next_state: Dict[str, np.ndarray],
        done: bool,
        log_prob: torch.Tensor,
        value: torch.Tensor
    ):
        """전환 저장"""
        self.memory.append({
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'log_prob': log_prob,
            'value': value
        })
    
    def update(self, batch_size: int = 64, epochs: int = 4):
        """네트워크 업데이트"""
        if len(self.memory) < batch_size:
            return
        
        # 경험을 텐서로 변환
        states, actions, rewards, next_states, dones, old_log_probs, old_values = self._prepare_batch()
        
        # 어드밴티지 계산
        advantages = self._calculate_advantages(rewards, old_values, dones)
        returns = advantages + old_values
        
        # 정규화
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 배치 생성
        dataset_size = len(states)
        indices = np.arange(dataset_size)
        
        for _ in range(epochs):
            np.random.shuffle(indices)
            
            for start_idx in range(0, dataset_size, batch_size):
                end_idx = min(start_idx + batch_size, dataset_size)
                batch_indices = indices[start_idx:end_idx]
                
                # 배치 데이터
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # PPO 손실 계산
                loss = self._compute_ppo_loss(
                    batch_states, batch_actions, batch_old_log_probs,
                    batch_advantages, batch_returns
                )
                
                # 역전파
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()
        
        # 메모리 클리어
        self.memory.clear()
    
    def _state_to_tensor(self, state: Dict[str, np.ndarray]) -> torch.Tensor:
        """상태를 텐서로 변환"""
        # 모든 상태 정보를 하나의 벡터로 결합
        state_vector = np.concatenate([
            state['satellite_position'],
            state['satellite_velocity'],
            state['current_ground_station'].astype(np.float32),
            state['power_allocation'],
            state['channel_conditions'],
            state['time']
        ])
        
        return torch.FloatTensor(state_vector).unsqueeze(0).to(self.device)
    
    def _tensor_to_action(self, action_tensor: torch.Tensor) -> Dict[str, Any]:
        """텐서를 행동 딕셔너리로 변환"""
        action_np = action_tensor.cpu().numpy().flatten()
        
        # 행동 차원에 따라 분할 (예시)
        n_ground_stations = 5  # 지상국 수
        n_actions_per_station = len(action_np) // n_ground_stations
        
        # 지상국 선택 (이산)
        ground_station_selection = int(action_np[0] * n_ground_stations) % n_ground_stations
        
        # 전력 할당 (연속, 소프트맥스 적용)
        power_start = 1
        power_end = power_start + n_ground_stations
        power_raw = action_np[power_start:power_end]
        power_allocation = F.softmax(torch.FloatTensor(power_raw), dim=0).numpy()
        
        # 안테나 방향
        antenna_azimuth = float(action_np[power_end] * 360.0)
        antenna_elevation = float(action_np[power_end + 1] * 90.0)
        
        return {
            'ground_station_selection': ground_station_selection,
            'power_allocation': power_allocation,
            'antenna_azimuth': np.array([antenna_azimuth]),
            'antenna_elevation': np.array([antenna_elevation])
        }
    
    def _prepare_batch(self) -> Tuple[torch.Tensor, ...]:
        """배치 데이터 준비"""
        states = []
        actions = []
        rewards = []
        next_states = []
        dones = []
        log_probs = []
        values = []
        
        for transition in self.memory:
            states.append(self._state_to_tensor(transition['state']).squeeze(0))
            actions.append(self._action_to_tensor(transition['action']))
            rewards.append(transition['reward'])
            next_states.append(self._state_to_tensor(transition['next_state']).squeeze(0))
            dones.append(transition['done'])
            log_probs.append(transition['log_prob'])
            values.append(transition['value'])
        
        return (
            torch.stack(states),
            torch.stack(actions),
            torch.FloatTensor(rewards).to(self.device),
            torch.stack(next_states),
            torch.BoolTensor(dones).to(self.device),
            torch.stack(log_probs),
            torch.stack(values)
        )
    
    def _action_to_tensor(self, action: Dict[str, Any]) -> torch.Tensor:
        """행동을 텐서로 변환"""
        action_vector = np.concatenate([
            [action['ground_station_selection'] / 5.0],  # 정규화
            action['power_allocation'],
            action['antenna_azimuth'] / 360.0,  # 정규화
            action['antenna_elevation'] / 90.0  # 정규화
        ])
        
        return torch.FloatTensor(action_vector).to(self.device)
    
    def _calculate_advantages(self, rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        """어드밴티지 계산 (GAE)"""
        advantages = torch.zeros_like(rewards)
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0 if dones[t] else values[t]
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_value * (~dones[t]) - values[t]
            gae = delta + self.gamma * 0.95 * gae * (~dones[t])  # λ=0.95
            advantages[t] = gae
        
        return advantages
    
    def _compute_ppo_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor
    ) -> torch.Tensor:
        """PPO 손실 계산"""
        # 현재 정책으로 행동 평가
        action_means, action_stds, values = self.network(states)
        
        # 행동 분포
        dist = torch.distributions.Normal(action_means, action_stds)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        # 확률 비율
        ratio = torch.exp(log_probs - old_log_probs)
        
        # PPO 클리핑
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()
        
        # Critic 손실
        critic_loss = F.mse_loss(values.squeeze(), returns.squeeze())
        
        # 총 손실
        total_loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * entropy.mean()
        
        return total_loss
    
    def save(self, filepath: str):
        """모델 저장"""
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict()
        }, filepath)
    
    def load(self, filepath: str):
        """모델 로드"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
