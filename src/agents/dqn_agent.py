"""
Deep Q-Network (DQN) Agent for Satellite Communication Optimization
위성통신 최적화를 위한 DQN 에이전트
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Any
from collections import deque
import random


class SatelliteDQNNetwork(nn.Module):
    """위성통신 최적화를 위한 DQN 신경망"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """순전파"""
        return self.network(state)


class SatelliteDQNAgent:
    """위성통신 최적화를 위한 DQN 에이전트"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-4,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        memory_size: int = 10000,
        batch_size: int = 32,
        target_update: int = 100,
        device: str = 'cpu'
    ):
        self.device = torch.device(device)
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        
        # 네트워크 초기화
        self.q_network = SatelliteDQNNetwork(state_dim, action_dim).to(self.device)
        self.target_network = SatelliteDQNNetwork(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # 경험 리플레이
        self.memory = deque(maxlen=memory_size)
        
        # 행동 공간 정의 (이산화)
        self.action_space = self._create_action_space()
        self.action_dim = len(self.action_space)
        
        # 학습 카운터
        self.step_count = 0
        
    def _create_action_space(self) -> List[Dict[str, Any]]:
        """이산화된 행동 공간 생성"""
        actions = []
        
        # 지상국 선택 (5개)
        for gs_id in range(5):
            # 전력 할당 패턴 (3가지)
            for power_pattern in range(3):
                # 안테나 방향 (4가지)
                for antenna_dir in range(4):
                    action = {
                        'ground_station_selection': gs_id,
                        'power_allocation': self._get_power_pattern(power_pattern),
                        'antenna_azimuth': self._get_antenna_azimuth(antenna_dir),
                        'antenna_elevation': self._get_antenna_elevation(antenna_dir)
                    }
                    actions.append(action)
        
        return actions
    
    def _get_power_pattern(self, pattern_id: int) -> np.ndarray:
        """전력 할당 패턴"""
        patterns = [
            np.array([1.0, 0.0, 0.0, 0.0, 0.0]),  # 첫 번째 지상국에 집중
            np.array([0.2, 0.2, 0.2, 0.2, 0.2]),  # 균등 분배
            np.array([0.4, 0.3, 0.2, 0.1, 0.0])   # 가중치 분배
        ]
        return patterns[pattern_id]
    
    def _get_antenna_azimuth(self, dir_id: int) -> float:
        """안테나 방위각"""
        angles = [0.0, 90.0, 180.0, 270.0]
        return angles[dir_id]
    
    def _get_antenna_elevation(self, dir_id: int) -> float:
        """안테나 고도각"""
        angles = [30.0, 45.0, 60.0, 75.0]
        return angles[dir_id]
    
    def get_action(self, state: Dict[str, np.ndarray], training: bool = True) -> Dict[str, Any]:
        """행동 선택"""
        if training and np.random.random() <= self.epsilon:
            # 랜덤 행동
            action_idx = np.random.randint(0, self.action_dim)
        else:
            # Q-네트워크로 행동 선택
            state_tensor = self._state_to_tensor(state)
            with torch.no_grad():
                q_values = self.q_network(state_tensor)
                action_idx = q_values.argmax().item()
        
        return self.action_space[action_idx]
    
    def store_transition(
        self,
        state: Dict[str, np.ndarray],
        action: Dict[str, Any],
        reward: float,
        next_state: Dict[str, np.ndarray],
        done: bool
    ):
        """전환 저장"""
        action_idx = self._action_to_index(action)
        
        self.memory.append({
            'state': state,
            'action': action_idx,
            'reward': reward,
            'next_state': next_state,
            'done': done
        })
    
    def update(self):
        """네트워크 업데이트"""
        if len(self.memory) < self.batch_size:
            return
        
        # 배치 샘플링
        batch = random.sample(self.memory, self.batch_size)
        
        # 배치 데이터 준비
        states = torch.stack([self._state_to_tensor(transition['state']) for transition in batch])
        actions = torch.LongTensor([transition['action'] for transition in batch]).to(self.device)
        rewards = torch.FloatTensor([transition['reward'] for transition in batch]).to(self.device)
        next_states = torch.stack([self._state_to_tensor(transition['next_state']) for transition in batch])
        dones = torch.BoolTensor([transition['done'] for transition in batch]).to(self.device)
        
        # 현재 Q-값
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # 다음 상태의 최대 Q-값 (타겟 네트워크 사용)
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # 손실 계산
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # 역전파
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # 엡실론 감소
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        # 타겟 네트워크 업데이트
        self.step_count += 1
        if self.step_count % self.target_update == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
    
    def _state_to_tensor(self, state: Dict[str, np.ndarray]) -> torch.Tensor:
        """상태를 텐서로 변환"""
        state_vector = np.concatenate([
            state['satellite_position'],
            state['satellite_velocity'],
            state['current_ground_station'].astype(np.float32),
            state['power_allocation'],
            state['channel_conditions'],
            state['time']
        ])
        
        return torch.FloatTensor(state_vector).to(self.device)
    
    def _action_to_index(self, action: Dict[str, Any]) -> int:
        """행동을 인덱스로 변환"""
        for i, action_template in enumerate(self.action_space):
            if (action_template['ground_station_selection'] == action['ground_station_selection'] and
                np.allclose(action_template['power_allocation'], action['power_allocation']) and
                action_template['antenna_azimuth'] == action['antenna_azimuth'] and
                action_template['antenna_elevation'] == action['antenna_elevation']):
                return i
        
        # 정확히 일치하는 행동이 없으면 가장 유사한 행동 반환
        return 0
    
    def save(self, filepath: str):
        """모델 저장"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'step_count': self.step_count
        }, filepath)
    
    def load(self, filepath: str):
        """모델 로드"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.step_count = checkpoint['step_count']
