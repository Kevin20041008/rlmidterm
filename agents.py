"""
agents.py - VIP 论文所有对比方法的实现
复现自：The Value-Improvement Path (VIP), Dabney et al. 2020 (arxiv 2006.02243)

实现了论文 Section 3 & 4 中讨论的所有辅助任务方法：
1. ValueOnly       - 仅拟合当前策略的 Q 函数，无辅助任务
2. ValueCumulant   - 随机 cumulant 辅助任务（覆盖全 polytope）
3. CumulantPolicy  - cumulant 诱导的策略作为辅助任务
4. PastPolicies    - 过去 k 个策略的 Q 函数作为辅助任务（论文新提出）
5. PastMixture     - 过去策略 Q 函数的混合（论文新提出）
6. VIP             - 分布式 RL 的分位数函数作为辅助任务（论文核心方法）

在 tabular/linear 设定下，每个 agent 维护一个特征矩阵 Φ（表示），
通过线性回归拟合目标 Q 函数，模拟深度网络中的表示学习过程。
"""

import numpy as np
from typing import List, Tuple, Optional
from collections import deque


class LinearRepresentation:
    """
    线性函数逼近表示：Q(s,a) ≈ Φ(s,a) w
    
    Φ 是特征矩阵（表示），w 是权重向量。
    在 tabular 设定下，Φ 通过多个辅助任务的 Q 函数拼接而成。
    """
    
    def __init__(self, n_states: int, n_actions: int, n_features: int):
        """
        Args:
            n_states: 状态数
            n_actions: 动作数
            n_features: 特征维度（辅助任务数量 x (s,a) 对展平后的维度）
        """
        self.n_states = n_states
        self.n_actions = n_actions
        self.n_features = n_features
        # Φ: (n_states * n_actions, n_features)
        self.Phi = np.zeros((n_states * n_actions, n_features))
    
    def update_from_Q_funcs(self, Q_list: List[np.ndarray]):
        """
        用多个 Q 函数矩阵构建特征矩阵 Φ
        每个 Q 函数 Q: (n_states, n_actions) 展平后作为 Φ 的一列
        
        Args:
            Q_list: List of Q arrays, each shape (n_states, n_actions)
        """
        cols = []
        for Q in Q_list:
            col = Q.flatten()  # (n_s * n_a,)
            # 归一化每列（避免数值问题）
            norm = np.linalg.norm(col)
            if norm > 1e-10:
                col = col / norm
            cols.append(col)
        if cols:
            self.Phi = np.column_stack(cols)  # (n_s*n_a, n_features)
        else:
            self.Phi = np.zeros((self.n_states * self.n_actions, 1))
    
    def linear_fit(self, target_Q: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        用当前表示 Φ 线性拟合目标 Q 函数，返回最小二乘解和 MSE
        
        Args:
            target_Q: shape (n_states, n_actions)
        Returns:
            Q_pred: 预测的 Q 函数 (n_states, n_actions)
            mse: 均方误差
        """
        y = target_Q.flatten()  # (n_s * n_a,)
        Phi = self.Phi
        
        if Phi.shape[1] == 0 or np.all(Phi == 0):
            mse = np.mean(y ** 2)
            return np.zeros_like(target_Q), mse
        
        # 最小二乘：w = (Φ^T Φ)^{-1} Φ^T y
        w, _, _, _ = np.linalg.lstsq(Phi, y, rcond=None)
        y_pred = Phi @ w
        mse = np.mean((y - y_pred) ** 2)
        Q_pred = y_pred.reshape(self.n_states, self.n_actions)
        return Q_pred, mse


# ============================================================
# 基础 Agent 类
# ============================================================

class BaseAgent:
    """所有 Agent 的基类"""
    
    def __init__(self, n_states: int, n_actions: int, gamma: float = 0.95):
        self.n_states = n_states
        self.n_actions = n_actions
        self.gamma = gamma
        self.name = "BaseAgent"
    
    def get_auxiliary_Q_funcs(self, current_Q: np.ndarray,
                               policy_history: List[np.ndarray],
                               Q_history: List[np.ndarray]) -> List[np.ndarray]:
        """
        返回用于构建表示 Φ 的辅助 Q 函数列表（子类实现）
        
        Args:
            current_Q: 当前策略的 Q 函数
            policy_history: 历史策略列表
            Q_history: 历史 Q 函数列表
        Returns:
            List of Q arrays 用于构成特征矩阵
        """
        raise NotImplementedError
    
    def compute_representation(self, current_Q: np.ndarray,
                                policy_history: List[np.ndarray],
                                Q_history: List[np.ndarray]) -> LinearRepresentation:
        """构建当前时刻的线性表示"""
        aux_Qs = self.get_auxiliary_Q_funcs(current_Q, policy_history, Q_history)
        rep = LinearRepresentation(self.n_states, self.n_actions, len(aux_Qs))
        rep.update_from_Q_funcs(aux_Qs)
        return rep


# ============================================================
# 方法 1: Value-Only（无辅助任务）
# ============================================================

class ValueOnlyAgent(BaseAgent):
    """
    仅使用当前策略的 Q 函数作为表示（无辅助任务）。
    论文中的基线方法，泛化性最差。
    
    表示: Φ = [Q^{π_t}]（单列）
    """
    
    def __init__(self, n_states, n_actions, gamma=0.95):
        super().__init__(n_states, n_actions, gamma)
        self.name = "Value-Only"
    
    def get_auxiliary_Q_funcs(self, current_Q, policy_history, Q_history):
        return [current_Q]


# ============================================================
# 方法 2: Value Cumulant（随机 cumulant 辅助任务）
# ============================================================

class ValueCumulantAgent(BaseAgent):
    """
    使用随机 cumulant（任意奖励函数）对应的 Q 函数作为辅助任务。
    理论上能覆盖 value polytope，但与 value-improvement path 对齐差。
    
    近似：用随机策略的 Q 函数（由随机奖励函数诱导）作为辅助任务。
    实现：为每个辅助任务随机生成一个奖励向量，计算对应的 V 函数。
    
    表示: Φ = [Q^{c_1}, Q^{c_2}, ..., Q^{c_k}]
    """
    
    def __init__(self, n_states, n_actions, gamma=0.95,
                 n_cumulants: int = 10, seed: int = 0):
        super().__init__(n_states, n_actions, gamma)
        self.name = "Value-Cumulant"
        self.n_cumulants = n_cumulants
        rng = np.random.default_rng(seed)
        # 预先生成随机 cumulant 向量（每列是一个 (n_s * n_a,) 向量）
        self._cumulant_Qs = [
            rng.standard_normal((n_states, n_actions))
            for _ in range(n_cumulants)
        ]
    
    def get_auxiliary_Q_funcs(self, current_Q, policy_history, Q_history):
        return self._cumulant_Qs + [current_Q]


# ============================================================
# 方法 3: Cumulant Policy（cumulant 诱导的策略辅助任务）
# ============================================================

class CumulantPolicyAgent(BaseAgent):
    """
    用任意 cumulant 诱导的策略的 Q 函数作为辅助任务。
    理论上是 Value Cumulant 的改进，包含策略改进信息。
    
    实现：对每个随机 cumulant Q，取其贪心策略下的 Q 函数（由真实奖励评估）。
    注意：这里需要配合真实 MDP 环境进行策略评估。
    
    表示: Φ = [Q^{π_{c_1}}, ..., Q^{π_{c_k}}]，其中 π_{c_i} 是 cumulant c_i 的贪心策略
    """
    
    def __init__(self, n_states, n_actions, gamma=0.95,
                 n_cumulants: int = 8, seed: int = 42):
        super().__init__(n_states, n_actions, gamma)
        self.name = "Cumulant-Policy"
        self.n_cumulants = n_cumulants
        rng = np.random.default_rng(seed)
        # 随机 cumulant Q 函数（用于生成多样策略）
        self._cumulant_Qs = [
            rng.standard_normal((n_states, n_actions))
            for _ in range(n_cumulants)
        ]
        self._policy_Qs = []  # 在 init_with_env 调用后填充
    
    def init_with_env(self, env):
        """
        用真实 MDP 环境评估每个 cumulant 策略下的真实 Q 函数
        """
        self._policy_Qs = []
        for cQ in self._cumulant_Qs:
            # 取 cumulant Q 的贪心策略
            best_a = np.argmax(cQ, axis=1)
            pi = np.zeros((self.n_states, self.n_actions))
            pi[np.arange(self.n_states), best_a] = 1.0
            # 用真实奖励评估该策略
            Q = env.policy_evaluation(pi)
            self._policy_Qs.append(Q)
    
    def get_auxiliary_Q_funcs(self, current_Q, policy_history, Q_history):
        if self._policy_Qs:
            return self._policy_Qs + [current_Q]
        else:
            return [current_Q]


# ============================================================
# 方法 4: Past Policies（过去策略辅助任务）—— 论文新提出
# ============================================================

class PastPoliciesAgent(BaseAgent):
    """
    使用过去 k 个策略的 Q 函数作为辅助任务。
    论文的新方法，关键洞察：过去的 Q 函数在 value-improvement path 上！
    
    表示: Φ = [Q^{π_{t-k}}, ..., Q^{π_{t-1}}, Q^{π_t}]
    """
    
    def __init__(self, n_states, n_actions, gamma=0.95, k: int = 10):
        super().__init__(n_states, n_actions, gamma)
        self.name = "Past-Policies"
        self.k = k
    
    def get_auxiliary_Q_funcs(self, current_Q, policy_history, Q_history):
        # 取最近 k 个历史 Q 函数（包括当前）
        past_Qs = Q_history[-(self.k):]  # 最多取 k 个
        result = list(past_Qs) + [current_Q]
        return result


# ============================================================
# 方法 5: Past Mixture（过去策略混合辅助任务）—— 论文新提出
# ============================================================

class PastMixtureAgent(BaseAgent):
    """
    使用过去策略 Q 函数的加权混合（指数权重衰减）作为辅助任务。
    论文新方法，是 Past Policies 的软化版本。
    
    实现：用不同学习率 α_i 的 EMA 来近似不同时间尺度上的混合
    论文实现细节：each auxiliary task uses different learning rate,
                  their average serves as bootstrap target.
    
    表示: Φ = [EMA_{α_1}(Q), EMA_{α_2}(Q), ..., EMA_{α_k}(Q)]，
           其中 α_1 < α_2 < ... < α_k
    """
    
    def __init__(self, n_states, n_actions, gamma=0.95,
                 n_mixtures: int = 8):
        super().__init__(n_states, n_actions, gamma)
        self.name = "Past-Mixture"
        self.n_mixtures = n_mixtures
        # 不同时间尺度的指数移动平均学习率
        self.alphas = np.logspace(-2, 0, n_mixtures)  # 从 0.01 到 1.0
        # 每个 α 对应的 EMA Q 估计（初始为 None）
        self._ema_Qs = [None] * n_mixtures
    
    def update_ema(self, current_Q: np.ndarray):
        """更新每个时间尺度的 EMA"""
        for i, alpha in enumerate(self.alphas):
            if self._ema_Qs[i] is None:
                self._ema_Qs[i] = current_Q.copy()
            else:
                self._ema_Qs[i] = (1 - alpha) * self._ema_Qs[i] + alpha * current_Q
    
    def get_auxiliary_Q_funcs(self, current_Q, policy_history, Q_history):
        self.update_ema(current_Q)
        valid_emas = [q for q in self._ema_Qs if q is not None]
        return valid_emas + [current_Q]


# ============================================================
# 方法 6: VIP（分布式RL分位数辅助任务）—— 论文核心方法
# ============================================================

class VIPAgent(BaseAgent):
    """
    Value-Improvement Path (VIP) Agent
    
    核心思想（论文 Section 4.2）：
    利用分布式 RL 的分位数函数 Z^π_τ 作为辅助任务。
    
    关键观察（Proposition 1 & 2 in paper）：
    - τ=0 时，Z^π_0 对所有策略 π 收敛到相同值（下界）
    - τ=1 时，Z^π_1 对所有策略 π 收敛到相同值（上界）  
    - τ≈0.5 时，Z^π_{0.5} ≈ Q^π（均值，变化最大）
    
    "divide and conquer" 策略：
    - Divide: 将 Q^π 分解为 n 个分位数估计问题
    - Conquer: 将 n 个分位数估计平均得到 Q^π
    
    由于极端分位数（τ接近0或1）跨策略变化小（transferable），
    可以作为良好的辅助任务！
    
    实现：
    对于 distributional RL，用指数加权历史目标近似（Proposition 2）：
    分位数 η_n(x,a) 的 N 个分位数恰好是过去 N 个目标的历史值。
    """
    
    def __init__(self, n_states, n_actions, gamma=0.95,
                 n_quantiles: int = 9, alpha: float = 0.1):
        """
        Args:
            n_quantiles: 分位数数量（对应 τ 的个数）
            alpha: distributional RL 的学习率（控制历史权重）
        """
        super().__init__(n_states, n_actions, gamma)
        self.name = "VIP"
        self.n_quantiles = n_quantiles
        self.alpha = alpha
        
        # 分位数位置：均匀分布在 (0,1)
        # 排除 0 和 1，参考 QR-DQN 的 τ_i = (2i-1)/(2N)
        self.taus = np.array([(2*i + 1) / (2 * n_quantiles)
                               for i in range(n_quantiles)])
        
        # 每个分位数的 EMA 估计（近似 distributional RL 的 Z_τ）
        # 根据 Proposition 2：η_n(x,a) 是过去目标的混合 Dirac
        # 近似：用指数移动平均模拟
        self._quantile_emas = [None] * n_quantiles
        
        # 额外维护：分别用不同 alpha 跟踪每个分位数
        # 极端分位数（接近0/1）需要更慢的更新（更多历史混合）
        # 中间分位数（接近0.5）需要更快的更新（接近当前均值）
        self._quantile_alphas = self._compute_quantile_alphas()
    
    def _compute_quantile_alphas(self) -> np.ndarray:
        """
        根据分位数位置 τ 计算自适应学习率。
        
        直觉：
        - τ 接近 0 或 1：对应极端分布尾部，跨策略变化小 → 低 alpha（慢更新，混合更多历史）
        - τ 接近 0.5：对应均值附近，跨策略变化大 → 高 alpha（快更新，接近当前值）
        
        这直接体现了论文的 "divide and conquer" 思想。
        """
        # 基于 |τ - 0.5| 的距离调整 alpha：越靠近极端越小
        distance_from_center = np.abs(self.taus - 0.5)  # [0, 0.5]
        # 线性映射到 [alpha/5, alpha]
        alphas = self.alpha * (1 - 0.8 * distance_from_center / 0.5)
        return alphas
    
    def update_quantile_estimates(self, current_Q: np.ndarray,
                                   Q_history: List[np.ndarray]):
        """
        更新分位数估计。
        
        根据 Proposition 2（论文第7页）：
        用 EMA 模拟 distributional RL 中的分位数估计。
        
        每个分位数 τ_i 对应一个不同时间尺度的历史混合：
        - τ 接近 0.5 → 接近当前 Q（短历史混合）
        - τ 接近 0 或 1 → 接近长期平均（长历史混合）
        
        此外利用历史 Q 函数按分位数排序来精细化估计：
        将历史 Q 函数的 α 加权分位数作为辅助目标。
        """
        n_tau = self.n_quantiles
        
        # 方法1：EMA 更新（基础实现）
        for i, (tau, alpha_i) in enumerate(zip(self.taus, self._quantile_alphas)):
            if self._quantile_emas[i] is None:
                self._quantile_emas[i] = current_Q.copy()
            else:
                self._quantile_emas[i] = (
                    (1 - alpha_i) * self._quantile_emas[i] + alpha_i * current_Q
                )
        
        # 方法2（Proposition 2 的精确实现）：
        # 若有足够历史，用历史 Q 函数的分位数来精化估计
        if len(Q_history) >= n_tau:
            # 收集历史 Q 函数
            hist = np.array(Q_history[-n_tau:])  # (n_tau, n_s, n_a)
            
            # 对每个 (s,a)，按历史 Q 值排序，取对应分位数
            # hist[:, s, a] 是历史上该 (s,a) 的 Q 值序列
            sorted_hist = np.sort(hist, axis=0)  # (n_tau, n_s, n_a)
            
            for i, tau in enumerate(self.taus):
                # 对应分位数索引
                idx = int(tau * n_tau)
                idx = np.clip(idx, 0, n_tau - 1)
                # 混合 EMA 和历史分位数估计
                hist_quantile = sorted_hist[idx]  # (n_s, n_a)
                self._quantile_emas[i] = (
                    0.7 * self._quantile_emas[i] + 0.3 * hist_quantile
                )
    
    def get_auxiliary_Q_funcs(self, current_Q, policy_history, Q_history):
        """
        返回所有分位数估计作为辅助 Q 函数列表。
        
        VIP 的关键：用不同 τ 的分位数函数拼成 Φ，
        这些分位数函数在 value-improvement path 上具有不同的"稳定性"，
        极端分位数（τ→0, τ→1）跨策略稳定，能提供 path 两端的信息；
        中间分位数（τ≈0.5）跟踪当前 Q，提供当前位置信息。
        """
        self.update_quantile_estimates(current_Q, Q_history)
        valid_qs = [q for q in self._quantile_emas if q is not None]
        return valid_qs + [current_Q]


# ============================================================
# 辅助工具：计算 generalization error（图3复现核心）
# ============================================================

def compute_generalization_error(
    representation: LinearRepresentation,
    Q_path: List[np.ndarray],
    current_t: int,
    window: int = 15
) -> Tuple[List[float], List[int]]:
    """
    计算表示 Φ_t 对 value-improvement path 上其他 Q 函数的泛化误差。
    
    复现论文图3（left）的核心计算：
    - 负值 offset：过去的 Q 函数（期望泛化好，因为这些是训练目标）
    - 正值 offset：未来的 Q 函数（期望泛化差，因为未见过）
    
    Args:
        representation: 当前时刻 t 的表示 Φ_t
        Q_path: 完整的 value-improvement path（所有时刻的 Q 函数）
        current_t: 当前时刻索引
        window: 前后各看多少步（论文 ±15）
    
    Returns:
        errors: MSE 列表
        offsets: 对应的 time offset 列表（负=过去，正=未来）
    """
    errors = []
    offsets = []
    
    total = len(Q_path)
    for offset in range(-window, window + 1):
        target_t = current_t + offset
        if 0 <= target_t < total:
            _, mse = representation.linear_fit(Q_path[target_t])
            errors.append(mse)
            offsets.append(offset)
    
    return errors, offsets


def run_all_agents_on_path(
    Q_path: List[np.ndarray],
    n_states: int,
    n_actions: int,
    gamma: float = 0.95,
    eval_window: int = 15,
    k_past: int = 10
) -> dict:
    """
    在给定的 value-improvement path 上运行所有 agent，
    收集每个时刻的泛化误差曲线（用于复现图3）。
    
    Args:
        Q_path: value-improvement path 上所有 Q 函数列表
        n_states, n_actions: MDP 维度
        gamma: 折扣因子
        eval_window: 泛化误差窗口大小（±window）
        k_past: PastPolicies 使用的历史长度
    
    Returns:
        results: dict，key 是 agent 名称，value 是
                 (mean_errors_per_offset, offsets) 的元组
    """
    # 初始化所有 agent
    agents = [
        ValueOnlyAgent(n_states, n_actions, gamma),
        ValueCumulantAgent(n_states, n_actions, gamma),
        PastPoliciesAgent(n_states, n_actions, gamma, k=k_past),
        PastMixtureAgent(n_states, n_actions, gamma),
        VIPAgent(n_states, n_actions, gamma),
    ]
    
    # 对每个 agent 收集所有时刻的泛化误差
    all_results = {agent.name: [] for agent in agents}
    
    policy_history = []
    Q_history = []
    
    T = len(Q_path)
    
    for t, current_Q in enumerate(Q_path):
        Q_history.append(current_Q)
        policy_history.append(None)  # tabular 设定下不需要真实策略
        
        for agent in agents:
            rep = agent.compute_representation(current_Q, policy_history[:-1], Q_history[:-1])
            errors, offsets = compute_generalization_error(
                rep, Q_path, t, window=eval_window
            )
            all_results[agent.name].append((errors, offsets))
    
    # 聚合：对所有时刻取平均泛化误差（按 offset 对齐）
    aggregated = {}
    for name, data in all_results.items():
        offset_to_errors = {}
        for errors, offsets in data:
            for e, o in zip(errors, offsets):
                if o not in offset_to_errors:
                    offset_to_errors[o] = []
                offset_to_errors[o].append(e)
        
        sorted_offsets = sorted(offset_to_errors.keys())
        mean_errors = [np.mean(offset_to_errors[o]) for o in sorted_offsets]
        aggregated[name] = (mean_errors, sorted_offsets)
    
    return aggregated
