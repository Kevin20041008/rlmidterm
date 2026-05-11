"""
env.py - GridWorld MDP 环境
复现自：The Value-Improvement Path (VIP), Dabney et al. 2020 (arxiv 2006.02243)

论文使用的是 tabular MDP 来做理论验证实验。
这里实现一个简洁的 GridWorld 环境，
支持策略迭代、价值函数精确计算等功能，
用于复现图3中的"generalization error along the value-improvement path"实验。
"""

import numpy as np
from typing import Tuple, Optional


class GridWorldMDP:
    """
    N x N 格网世界 MDP（论文中 tabular/linear RL 实验基础环境）
    
    状态: 格子索引 0 ~ N*N-1
    动作: 0=上, 1=下, 2=左, 3=右
    奖励: 到达目标状态给 +1，其他 0
    终止: 到达目标状态后 episode 结束（用折扣因子建模）
    """
    
    ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}  # 上下左右
    
    def __init__(self, n: int = 5, gamma: float = 0.95, goal: Optional[int] = None,
                 slip_prob: float = 0.1, seed: int = 42):
        """
        Args:
            n: 格网边长
            gamma: 折扣因子
            goal: 目标状态索引（默认右下角）
            slip_prob: 滑动概率（随机转移噪声）
            seed: 随机种子
        """
        self.n = n
        self.n_states = n * n
        self.n_actions = 4
        self.gamma = gamma
        self.slip_prob = slip_prob
        self.goal = goal if goal is not None else (n * n - 1)
        self.rng = np.random.default_rng(seed)
        
        # 构建转移矩阵 P[s, a, s'] 和奖励矩阵 R[s, a]
        self.P, self.R = self._build_dynamics()
    
    def _idx(self, row: int, col: int) -> int:
        return row * self.n + col
    
    def _pos(self, idx: int) -> Tuple[int, int]:
        return divmod(idx, self.n)
    
    def _build_dynamics(self):
        """构建 P[s,a,s'] 转移概率矩阵和 R[s,a] 即时奖励矩阵"""
        n_s, n_a = self.n_states, self.n_actions
        P = np.zeros((n_s, n_a, n_s))
        R = np.zeros((n_s, n_a))
        
        for s in range(n_s):
            if s == self.goal:
                # 吸收态：所有动作保持在原地，无奖励
                for a in range(n_a):
                    P[s, a, s] = 1.0
                continue
            
            row, col = self._pos(s)
            
            for a in range(n_a):
                dr, dc = self.ACTIONS[a]
                # 预期动作
                intended_r = np.clip(row + dr, 0, self.n - 1)
                intended_c = np.clip(col + dc, 0, self.n - 1)
                intended_s = self._idx(intended_r, intended_c)
                
                # 滑动到随机方向（均匀分布在其他3个动作上）
                slip_each = self.slip_prob / (n_a - 1)
                
                for a2 in range(n_a):
                    dr2, dc2 = self.ACTIONS[a2]
                    slip_r = np.clip(row + dr2, 0, self.n - 1)
                    slip_c = np.clip(col + dc2, 0, self.n - 1)
                    slip_s = self._idx(slip_r, slip_c)
                    
                    if a2 == a:
                        P[s, a, intended_s] += (1.0 - self.slip_prob)
                    else:
                        P[s, a, slip_s] += slip_each
                
                # 奖励：到达目标状态
                # R[s,a] = sum_{s'} P[s,a,s'] * r(s,a,s')
                R[s, a] = P[s, a, self.goal]
        
        return P, R
    
    def policy_evaluation(self, policy: np.ndarray, tol: float = 1e-8) -> np.ndarray:
        """
        精确策略评估：解线性方程组 (I - γ P^π) Q^π = R^π
        
        Args:
            policy: shape (n_states, n_actions)，每行是该状态下各动作的概率
        Returns:
            Q: shape (n_states, n_actions)，动作价值函数
        """
        n_s, n_a = self.n_states, self.n_actions
        
        # P^π[s, s'] = sum_a π(a|s) * P[s,a,s']
        P_pi = np.einsum('sa,sat->st', policy, self.P)  # (n_s, n_s)
        # R^π[s] = sum_a π(a|s) * R[s,a]
        R_pi = np.einsum('sa,sa->s', policy, self.R)    # (n_s,)
        
        # V^π 满足: V = R_pi + γ P_pi V => (I - γ P_pi) V = R_pi
        A = np.eye(n_s) - self.gamma * P_pi
        V_pi = np.linalg.solve(A, R_pi)  # (n_s,)
        
        # Q^π(s,a) = R(s,a) + γ sum_{s'} P(s,a,s') V^π(s')
        Q_pi = self.R + self.gamma * np.einsum('sat,t->sa', self.P, V_pi)
        
        return Q_pi
    
    def policy_improvement(self, Q: np.ndarray) -> np.ndarray:
        """贪心策略提升，返回确定性策略（one-hot）"""
        n_s, n_a = self.n_states, self.n_actions
        policy = np.zeros((n_s, n_a))
        best_actions = np.argmax(Q, axis=1)
        policy[np.arange(n_s), best_actions] = 1.0
        return policy
    
    def policy_iteration(self, n_iter: int = 50) -> Tuple[list, list]:
        """
        执行策略迭代，记录 value-improvement path 上的所有 Q 函数和策略。
        
        Returns:
            policies: List of policy arrays (每次迭代后)
            Q_funcs: List of Q function arrays (每次迭代后)
        """
        n_s, n_a = self.n_states, self.n_actions
        # 初始随机均匀策略
        policy = np.ones((n_s, n_a)) / n_a
        
        policies = []
        Q_funcs = []
        
        for i in range(n_iter):
            Q = self.policy_evaluation(policy)
            Q_funcs.append(Q.copy())
            policies.append(policy.copy())
            
            new_policy = self.policy_improvement(Q)
            
            # 检查收敛
            if np.allclose(new_policy, policy):
                print(f"策略迭代在第 {i+1} 轮收敛")
                break
            policy = new_policy
        
        return policies, Q_funcs
    
    def random_policy(self) -> np.ndarray:
        """均匀随机策略"""
        return np.ones((self.n_states, self.n_actions)) / self.n_actions
    
    def reset(self) -> int:
        """重置 episode，随机选择非目标起始状态"""
        s = self.rng.integers(0, self.n_states - 1)
        self.state = s
        return s
    
    def step(self, action: int) -> Tuple[int, float, bool]:
        """
        执行动作，返回 (next_state, reward, done)
        """
        probs = self.P[self.state, action]
        next_state = self.rng.choice(self.n_states, p=probs)
        reward = self.R[self.state, action]
        done = (next_state == self.goal)
        self.state = next_state
        return next_state, reward, done


class RandomMDP:
    """
    随机生成的 tabular MDP（论文中用于补充实验的通用环境）
    
    支持精确策略评估与策略迭代，
    适合用来验证 value-improvement path 的几何性质。
    """
    
    def __init__(self, n_states: int = 20, n_actions: int = 4,
                 gamma: float = 0.95, seed: int = 42):
        self.n_states = n_states
        self.n_actions = n_actions
        self.gamma = gamma
        rng = np.random.default_rng(seed)
        
        # 随机转移：Dirichlet 分布保证各行和为1
        self.P = rng.dirichlet(np.ones(n_states), size=(n_states, n_actions))
        # 随机奖励 [0,1]
        self.R = rng.uniform(0, 1, size=(n_states, n_actions))
    
    def policy_evaluation(self, policy: np.ndarray) -> np.ndarray:
        """精确策略评估"""
        n_s = self.n_states
        P_pi = np.einsum('sa,sat->st', policy, self.P)
        R_pi = np.einsum('sa,sa->s', policy, self.R)
        A = np.eye(n_s) - self.gamma * P_pi
        V_pi = np.linalg.solve(A, R_pi)
        Q_pi = self.R + self.gamma * np.einsum('sat,t->sa', self.P, V_pi)
        return Q_pi
    
    def policy_improvement(self, Q: np.ndarray) -> np.ndarray:
        n_s, n_a = self.n_states, self.n_actions
        policy = np.zeros((n_s, n_a))
        best_actions = np.argmax(Q, axis=1)
        policy[np.arange(n_s), best_actions] = 1.0
        return policy
    
    def policy_iteration(self, n_iter: int = 100) -> Tuple[list, list]:
        n_s, n_a = self.n_states, self.n_actions
        policy = np.ones((n_s, n_a)) / n_a
        policies, Q_funcs = [], []
        
        for i in range(n_iter):
            Q = self.policy_evaluation(policy)
            Q_funcs.append(Q.copy())
            policies.append(policy.copy())
            new_policy = self.policy_improvement(Q)
            if np.allclose(new_policy, policy):
                print(f"策略迭代在第 {i+1} 轮收敛")
                break
            policy = new_policy
        
        return policies, Q_funcs
