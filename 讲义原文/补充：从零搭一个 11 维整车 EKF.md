

> 读完你应该能回答三个问题：
> 1. 一个 EKF 估计器到底由哪些数学模型组成？
> 2. 每个模型在工程里负责什么、缺了会怎样？
> 3. 一个 11 维整车 EKF 的最小闭环怎么写、怎么跑？

**本文统一使用 11 维状态：**

$$
\mathbf{x} =
\begin{bmatrix}
c_x & v_x & c_y & v_y & c_z & v_z & \theta & \omega & r & l & h
\end{bmatrix}^{\top}
$$

其中 `c` 是车体旋转中心，`v` 是速度，`θ` 是航向角，`ω` 是角速度，`r/l/h` 是车体装甲板几何参数。示例代码用 Python/NumPy 独立编写，不依赖任何仓库代码；迁移到 C++/Eigen 时矩阵结构完全一样。

---

# 目录

- [0. 先看全局：EKF 到底在做什么](#0-先看全局ekf-到底在做什么)
- [1. 状态空间模型：决定“估什么”](#1-状态空间模型决定估什么)
- [2. 运动模型 f/F：决定“没有观测时怎么推”](#2-运动模型-ff决定没有观测时怎么推)
- [3. 过程噪声 Q：决定“有多不相信运动模型”](#3-过程噪声-q决定有多不相信运动模型)
- [4. 观测模型 h(x)：决定“状态理论上会看到什么”](#4-观测模型-hx决定状态理论上会看到什么)
- [5. 观测雅可比 H：决定“状态变一点，观测会变多少”](#5-观测雅可比-h决定状态变一点观测会变多少)
- [6. 观测噪声 R：决定“传感器有多不准”](#6-观测噪声-r决定传感器有多不准)
- [7. 初始状态与 P0：决定“从哪里开始、开始有多不确定”](#7-初始状态与-p0决定从哪里开始开始有多不确定)
- [8. 数据关联与门控：决定“这一帧是哪块板”](#8-数据关联与门控决定这一帧是哪块板)
- [9. 滤波更新与数值稳定：决定“怎么把预测和观测合起来”](#9-滤波更新与数值稳定决定怎么把预测和观测合起来)
- [10. 收敛、发散、一致性与重置：决定“什么时候能信、什么时候重来”](#10-收敛发散一致性与重置决定什么时候能信什么时候重来)
- [11. 完整最小示例：可直接运行](#11-完整最小示例可直接运行)
- [12. 一页速查表](#12-一页速查表)

---

# 0. 先看全局：EKF 到底在做什么

## 0.1 一句话理解 EKF

**EKF = 带着不确定度做预测，再用观测按可信度修正。**

- 没有观测时，按运动规律把状态往前推：这是**预测（Predict）**。
- 有了观测时，比较“模型预测会看到什么”和“传感器实际看到什么”：这是**更新（Update）**。
- 预测和观测都不是 100% 可靠，于是用一个权重决定听谁的：这个权重就是**卡尔曼增益 K**。

## 0.2 先看一维版本，建立直觉

假设你只需要估计一个数 `x`：

- 你根据模型预测：`x⁻`，不确定度是 `P⁻`。
- 传感器测量：`z`，不确定度是 `R`。
- 融合结果：

$$
K = \frac{P^-}{P^- + R}
$$

$$
x^+ = x^- + K(z - x^-)
$$

$$
P^+ = (1-K)P^-
$$

三个结论：

1. `P⁻` 越大，`K` 越大：模型越不确定，越听观测的。
2. `R` 越大，`K` 越小：传感器越不准，越听预测的。
3. `K` 永远在 0 到 1 之间：更新之后，不确定度一定变小。

**11 维 EKF 只是把上面的数换成向量和矩阵：**`P`、`R` 变成协方差矩阵，`K` 变成增益矩阵，公式结构完全不变。

## 0.3 十个模型在流程里的位置

```mermaid
flowchart TD
    INIT["[1] 第一帧 PnP：初始化 x0, P0"] --> PRED["[2] 运动模型 f, F<br/>+ [3] 过程噪声 Q"]
    PRED --> PRIOR["先验：x⁻, P⁻"]
    PRIOR --> OBS["[4] 观测模型 h(x)<br/>+ [5] 观测雅可比 H<br/>+ [6] 观测噪声 R"]
    OBS --> ASSOC["[8] 数据关联：选装甲板 id<br/>算马氏距离，做门控"]
    ASSOC --> GATE{"通过门控？"}
    GATE -->|否| KEEP["只保留先验"]
    GATE -->|是| UPDATE["[9] 更新 K, x⁺, P⁺"]
    KEEP --> CHECK["[10] 收敛 / 发散 / NIS / 重置"]
    UPDATE --> CHECK
    CHECK --> OUT["输出给规划 / 射击"]
    OUT -->|下一帧图像或时间戳| PRED
```

**注意：如果这一帧没有检测到目标、PnP 失败、或者观测被门控拒绝，正确做法是只做预测，不做更新。** 不是把观测当成 0，也不是跳过预测。

## 0.4 符号表

| 符号 | 含义 | 维度 | 在本文中的例子 |
|---|---|---:|---|
| `x` | 状态向量 | 11×1 | `[cx,vx,cy,vy,cz,vz,θ,ω,r,l,h]` |
| `P` | 状态协方差，表示“有多不确定” | 11×11 | 对角线是各状态方差 |
| `f(x)` | 非线性状态转移函数 | 11×1 | 匀速 + 匀速转动 |
| `F` | `f` 的雅可比（这里就是线性转移矩阵） | 11×11 | 四组 `[[1,dt],[0,1]]` |
| `Q` | 过程噪声协方差 | 11×11 | 加速度/角加速度随机扰动 |
| `z` | 观测向量 | 4×1 | `[yaw,pitch,distance,armor_yaw]` |
| `h(x)` | 观测函数：由状态算理论观测 | 4×1 | 装甲板几何 + 球坐标 |
| `H` | `h` 的雅可比 | 4×11 | 链式法则求导 |
| `R` | 观测噪声协方差 | 4×4 | PnP 误差、距离/视角相关噪声 |
| `ν` | 新息/残差 `z - h(x⁻)` | 4×1 | 角度分量要做 `wrap` |
| `S` | 新息协方差 `H P⁻ Hᵀ + R` | 4×4 | 门控、NIS 用 |
| `K` | 卡尔曼增益 | 11×4 | 决定信预测还是信观测 |
| `NIS` | 归一化新息平方 `νᵀ S⁻¹ ν` | 标量 | 一致性检验 |
| `NEES` | 归一化估计误差平方 | 标量 | 离线/仿真有真值才能算 |

## 0.5 读矩阵代码的三个习惯

1. **状态顺序必须先背下来。** 本文固定为：`cx, vx, cy, vy, cz, vz, θ, ω, r, l, h`。
2. **`P` 不是“误差”，是“不确定度”。** `P[0,0]` 是 `cx` 的方差，`P[0,1]` 是 `cx` 和 `vx` 的协方差。
3. **角度不是普通实数。** `θ` 在 `(-π, π]` 上循环，差值要 `wrap`，否则从 `179°` 到 `-179°` 会被算成 `358°` 的巨误差。

---

# 1. 状态空间模型：决定“估什么”

## 1.1 为什么不是直接估“装甲板位置”？

因为传感器每一帧可能看到不同的装甲板；如果直接估“某块板的位置”，板切换时状态就跳了。工程上更稳的做法是：

> **估整车的运动状态 + 车体几何，再用几何模型算出每一块板的位置。**

这样即使当前看到的是不同板，它们仍然由同一组车体状态生成。

## 1.2 11 维状态逐项解释

| 下标 | 符号 | 含义 | 单位 | 初始值大概怎么给 |
|---:|---|---|---|---|
| 0 | `cx` | 车体旋转中心 x | m | 由第一帧板位置反推 |
| 1 | `vx` | 车体 x 方向速度 | m/s | 0（但方差要给大） |
| 2 | `cy` | 车体旋转中心 y | m | 由第一帧板位置反推 |
| 3 | `vy` | 车体 y 方向速度 | m/s | 0（方差大） |
| 4 | `cz` | 车体旋转中心 z | m | 第一帧板高度，或基准高度 |
| 5 | `vz` | 车体 z 方向速度 | m/s | 0（方差大） |
| 6 | `θ` | 车体航向角 / 基准板法向 yaw | rad | 第一帧 `armor_yaw` 反推 |
| 7 | `ω` | 车体绕 z 轴角速度 | rad/s | 0（方差大） |
| 8 | `r` | 基准半径（短轴/基准板半径） | m | 已知先验，如 0.24 m |
| 9 | `l` | 长轴相对短轴的半径增量 | m | 0（未知，方差要给） |
| 10 | `h` | 长轴板相对基准板的高度差 | m | 0（未知，方差要给） |

为什么几何参数也要放进状态里？因为不同车型的 `r/l/h` 不完全一样，传感器也没法一眼看准；把它们作为状态，滤波器可以在看到多块板后慢慢修正。但要记住：`l` 和 `h` 不是一上来就可观测的，后面会讲。

## 1.3 本文的整车几何约定

取四块板 `id = 0, 1, 2, 3`，相邻板相差 `90°`：

$$
\phi_i = \operatorname{wrap}\left(\theta + i\frac{\pi}{2}\right)
$$

定义：

- `i = 0, 2` 是基准对：半径 `r`，高度 `cz`
- `i = 1, 3` 是长轴对：半径 `r + l`，高度 `cz + h`

令：

$$
\eta_i =
\begin{cases}
1, & i \in \{1,3\} \\
0, & i \in \{0,2\}
\end{cases}
$$

则第 `i` 块板的中心位置为：

$$
R_i = r + \eta_i l
$$

$$
\mathbf{p}_i =
\begin{bmatrix}
c_x + R_i \cos \phi_i \\
c_y + R_i \sin \phi_i \\
c_z + \eta_i h
\end{bmatrix}
$$

板法向的 yaw 角就是 `φ_i`。

> 工程提醒：有些代码写成 `center - R_i [cos, sin]`，那是另一种符号约定。**初始状态、`h(x)`、`H`、数据关联必须使用同一套约定**，不能一半加一半减。

## 1.4 一个数值例子

假设：

```text
x = [2.0, 0.0, 1.0, 0.0, 0.3, 0.0, 0.2, 0.0, 0.25, 0.05, 0.04]
```

对于 `id = 1`：

```text
φ1 = 0.2 + π/2 ≈ 1.7708 rad
R1 = r + l = 0.25 + 0.05 = 0.30 m
p1 = [2.0 + 0.30 cos(1.7708), 1.0 + 0.30 sin(1.7708), 0.3 + 0.04]
   ≈ [1.940, 1.294, 0.340] m
```

## 1.5 作用与常见坑

- **作用**：定义“估计对象”，后面所有模型都围绕它展开。
- **坑 1**：坐标系不统一。本文假设世界系原点就是观测原点，`z` 轴向上；真实工程里 PnP 结果要先从相机系转到世界/云台系。
- **坑 2**：角度不 wrap。`θ` 和任何角度差都要折回 `(-π, π]`。
- **坑 3**：状态顺序改变后，矩阵索引没改。每加一个状态，`F/Q/H/P` 都要同步改维度。

---

# 2. 运动模型 f/F：决定“没有观测时怎么推”

## 2.1 人话

“如果这一帧没有观测，我按什么物理规律认为目标会怎么动？”

本文先用最常用的**匀速 + 匀速转动 + 形状不变**模型：

- `x/y/z` 方向：位置 += 速度 × `dt`，速度不变
- `θ`：角度 += 角速度 × `dt`，角速度不变
- `r/l/h`：认为不变

## 2.2 状态方程

$$
\mathbf{x}_{k+1} = f(\mathbf{x}_k) + \mathbf{w}_k
$$

其中：

$$
\begin{aligned}
c_x^- &= c_x + v_x \Delta t & v_x^- &= v_x \\
c_y^- &= c_y + v_y \Delta t & v_y^- &= v_y \\
c_z^- &= c_z + v_z \Delta t & v_z^- &= v_z \\
\theta^- &= \operatorname{wrap}(\theta + \omega \Delta t) & \omega^- &= \omega \\
r^- &= r,\quad l^- = l,\quad h^- = h
\end{aligned}
$$

## 2.3 状态转移矩阵 F

把 11 个状态按顺序排好，`F` 是块对角矩阵：

```text
F = block_diag(
    [[1, dt], [0, 1]],   # cx, vx
    [[1, dt], [0, 1]],   # cy, vy
    [[1, dt], [0, 1]],   # cz, vz
    [[1, dt], [0, 1]],   # θ, ω
    1, 1, 1              # r, l, h
)
```

把 11 个状态按 `(cx, vx)`、`(cy, vy)`、`(cz, vz)`、`(θ, ω)`、`(r, l, h)` 分成 5 组，`F` 可以压缩成下面的 5×5 块矩阵（`P_pv = [[1, dt], [0, 1]]`，`I3 = diag(1, 1, 1)`，非对角块全为 `0`）：

```mermaid
block-beta
    columns 5
    F11["P_pv<br/>cx, vx"] F12["0"] F13["0"] F14["0"] F15["0"]
    F21["0"] F22["P_pv<br/>cy, vy"] F23["0"] F24["0"] F25["0"]
    F31["0"] F32["0"] F33["P_pv<br/>cz, vz"] F34["0"] F35["0"]
    F41["0"] F42["0"] F43["0"] F44["P_pv<br/>θ, ω"] F45["0"]
    F51["0"] F52["0"] F53["0"] F54["0"] F55["I3<br/>r, l, h"]
    style F11 fill:#dbeafe,stroke:#2563eb,color:#111;
    style F22 fill:#dbeafe,stroke:#2563eb,color:#111;
    style F33 fill:#dbeafe,stroke:#2563eb,color:#111;
    style F44 fill:#dbeafe,stroke:#2563eb,color:#111;
    style F55 fill:#dbeafe,stroke:#2563eb,color:#111;
```

对协方差做预测：

$$
P^- = F P F^{\top} + Q
$$

这里的 `F` 是**状态转移的线性化矩阵**；在本模型中它本身就是线性的，只有 `θ` 的 wrap 是非线性细节。

## 2.4 最简代码

```python
def transition(x, dt):
    xp = x.copy()
    xp[0] += x[1] * dt      # cx += vx * dt
    xp[2] += x[3] * dt      # cy += vy * dt
    xp[4] += x[5] * dt      # cz += vz * dt
    xp[6] = wrap(x[6] + x[7] * dt)  # θ += ω * dt，并折回 (-π, π]
    return xp

def transition_matrix(dt):
    F = np.eye(11)
    for i in (0, 2, 4, 6):
        F[i, i + 1] = dt
    return F
```

## 2.5 工程注意

- 这个模型假设“目标没有明显加速、没有急转弯”。如果目标机动很强，要么把加速度也放进状态（例如 11 维之外再加状态，或换 CA/CTRV 模型），要么把 `Q` 调大。
- `dt` 必须来自**真实时间戳差**，不能用固定帧率假设。若相机丢帧，`dt` 会变大，`Q` 也要按公式跟着变。
- 如果 `dt <= 0`、`dt` 异常大（例如重连后几秒），要保护：丢弃、重置或扩大 `Q`。

---

# 3. 过程噪声 Q：决定“有多不相信运动模型”

## 3.1 人话

运动模型永远不可能 100% 正确。目标可能加速、转向、被碰撞，车体几何参数也可能有模型误差。`Q` 就是告诉滤波器：

> “预测这一步，请把不确定度放大一点。”

`Q` 太小：滤波器会过度相信模型，目标一加速就跟不上，甚至“自信地错”。
`Q` 太大：滤波结果会很抖，观测里的噪声被大量放进来。

## 3.2 分段白噪声模型

对一维 `(位置 p, 速度 v)`，假设在 `dt` 内有一个随机的恒定加速度 `a`，且：

$$
a \sim \mathcal{N}(0, \sigma_a^2)
$$

那么：

$$
p_{k+1} = p_k + v_k \Delta t + \frac{1}{2}a\Delta t^2
$$

$$
v_{k+1} = v_k + a\Delta t
$$

对应的过程噪声协方差为：

$$
Q_{pv} =
\sigma_a^2
\begin{bmatrix}
\frac{\Delta t^4}{4} & \frac{\Delta t^3}{2} \\
\frac{\Delta t^3}{2} & \Delta t^2
\end{bmatrix}
$$

对 `θ, ω` 把 `a` 换成角加速度，把 `σ_a²` 换成 `σ_α²` 即可。

## 3.3 11 维 Q 的块结构

```text
Q = block_diag(
    Q_pv(σ_ax),     # cx, vx
    Q_pv(σ_ay),     # cy, vy
    Q_pv(σ_az),     # cz, vz
    Q_pv(σ_alpha),  # θ, ω
    q_r * dt,       # r 的随机游走
    q_l * dt,       # l 的随机游走
    q_h * dt        # h 的随机游走
)
```

同样按这 5 组状态压缩，`Q` 的 5×5 块矩阵如下（`Q_pv(σ)` 是 3.2 节的 2×2 块，`diag(q_r·dt, q_l·dt, q_h·dt)` 是 `r/l/h` 的 3×3 对角块；非对角块全为 `0`）：

```mermaid
block-beta
    columns 5
    Q11["Q_pv(σ_ax)<br/>cx, vx"] Q12["0"] Q13["0"] Q14["0"] Q15["0"]
    Q21["0"] Q22["Q_pv(σ_ay)<br/>cy, vy"] Q23["0"] Q24["0"] Q25["0"]
    Q31["0"] Q32["0"] Q33["Q_pv(σ_az)<br/>cz, vz"] Q34["0"] Q35["0"]
    Q41["0"] Q42["0"] Q43["0"] Q44["Q_pv(σ_alpha)<br/>θ, ω"] Q45["0"]
    Q51["0"] Q52["0"] Q53["0"] Q54["0"] Q55["diag(q_r·dt, q_l·dt, q_h·dt)<br/>r, l, h"]
    style Q11 fill:#dbeafe,stroke:#2563eb,color:#111;
    style Q22 fill:#dbeafe,stroke:#2563eb,color:#111;
    style Q33 fill:#dbeafe,stroke:#2563eb,color:#111;
    style Q44 fill:#dbeafe,stroke:#2563eb,color:#111;
    style Q55 fill:#dbeafe,stroke:#2563eb,color:#111;
```

几何参数 `r/l/h` 建议给**很小但非零**的过程噪声。为什么不能直接给 0？如果给 0，它们就被当成绝对不变的常量；一旦初值或模型有偏差，协方差只会单向缩小，滤波器会越来越“自信地错”。给很小的 `q` 可以让它们慢慢修正，但不会乱跳。

## 3.4 一组可用的示例参数

| 参数 | 含义 | 示例值 |
|---|---|---:|
| `σ_ax, σ_ay, σ_az` | 目标可能加速度的标准差 | `2.0 m/s²` |
| `σ_alpha` | 目标可能角加速度的标准差 | `2.0 rad/s²` |
| `q_r, q_l, q_h` | 几何参数随机游走速率 | `1e-5 m²/s` |
| `dt` | 帧间隔 | `0.05 s` |

实际工程中不要死背这组数：先用它们跑通，再用 `NIS` 和回放数据调。

## 3.5 最简代码

```python
def axis_noise(dt, sigma_acc2):
    return sigma_acc2 * np.array([
        [dt**4 / 4.0, dt**3 / 2.0],
        [dt**3 / 2.0, dt**2],
    ])

def process_noise(dt, sigma_acc=2.0, sigma_alpha=2.0, q_shape=1e-5):
    Q = np.zeros((11, 11))
    Q[0:2, 0:2] = axis_noise(dt, sigma_acc**2)    # cx, vx
    Q[2:4, 2:4] = axis_noise(dt, sigma_acc**2)    # cy, vy
    Q[4:6, 4:6] = axis_noise(dt, sigma_acc**2)    # cz, vz
    Q[6:8, 6:8] = axis_noise(dt, sigma_alpha**2)  # θ, ω
    Q[8, 8] = Q[9, 9] = Q[10, 10] = q_shape * dt
    return Q
```

---

# 4. 观测模型 h(x)：决定“状态理论上会看到什么”

## 4.1 人话

状态 `x` 描述的是“车”，观测 `z` 描述的是“传感器看到的那块板”。要把两者联系起来，需要写一个函数：

> `h(x, id)`：如果车状态是 `x`，第 `id` 块板在传感器眼里应该是什么样？

## 4.2 观测向量 z

本文采用 4 维观测：

$$
\mathbf{z} =
\begin{bmatrix}
\text{yaw} \\
\text{pitch} \\
\text{distance} \\
\text{armor\_yaw}
\end{bmatrix}
$$

- `yaw`：从观测原点到装甲板中心的水平方位角，`atan2(p_y, p_x)`
- `pitch`：俯仰角，`atan2(p_z, sqrt(p_x²+p_y²))`
- `distance`：到装甲板中心的欧氏距离
- `armor_yaw`：装甲板自身法向/朝向的 yaw 角

这些量来自图像 → PnP → 坐标变换。真实工程里，PnP 通常先给相机系下的三维位置和姿态，再转到世界/云台系；**进入 EKF 的 `z` 必须和状态 `x` 在同一个坐标系里。**

## 4.3 完整观测方程

已知状态 `x` 和板 `id`：

1. 由第 1 节的几何公式算出板中心：

$$
\mathbf{p}_i =
\begin{bmatrix}
c_x + R_i \cos \phi_i \\
c_y + R_i \sin \phi_i \\
c_z + \eta_i h
\end{bmatrix},
\quad
\phi_i = \operatorname{wrap}\left(\theta + i\frac{\pi}{2}\right)
$$

2. 转球坐标：

$$
\text{yaw} = \operatorname{atan2}(p_y, p_x)
$$

$$
\text{pitch} = \operatorname{atan2}\left(p_z, \sqrt{p_x^2 + p_y^2}\right)
$$

$$
\text{distance} = \sqrt{p_x^2 + p_y^2 + p_z^2}
$$

3. 板朝向角：

$$
\text{armor\_yaw} = \phi_i
$$

所以：

$$
h(\mathbf{x}, i) =
\begin{bmatrix}
\operatorname{atan2}(p_y, p_x) \\
\operatorname{atan2}(p_z, \sqrt{p_x^2+p_y^2}) \\
\sqrt{p_x^2+p_y^2+p_z^2} \\
\phi_i
\end{bmatrix}
$$

**为什么叫非线性？** 因为里面有 `cos/sin`、`atan2`、`sqrt`。普通卡尔曼滤波假设 `z = Hx + v`，这里显然不能直接等。EKF 的做法是：在当前状态点附近把 `h(x)` 用切线近似——这条切线的矩阵就是下一节的雅可比 `H`。

## 4.4 最简代码

```python
N_PLATES = 4
LONG_IDS = {1, 3}

def plate_xyz(x, plate_id):
    cx, vx, cy, vy, cz, vz, theta, omega, r, l, h = x
    phi = wrap(theta + plate_id * 2.0 * np.pi / N_PLATES)
    is_long = plate_id in LONG_IDS
    radius = r + (l if is_long else 0.0)
    pz = cz + (h if is_long else 0.0)
    return np.array([
        cx + radius * np.cos(phi),
        cy + radius * np.sin(phi),
        pz,
    ])

def observe(x, plate_id):
    px, py, pz = plate_xyz(x, plate_id)
    yaw = np.arctan2(py, px)
    pitch = np.arctan2(pz, np.hypot(px, py))
    dist = np.sqrt(px*px + py*py + pz*pz)
    armor_yaw = wrap(x[6] + plate_id * 2.0 * np.pi / N_PLATES)
    return np.array([yaw, pitch, dist, armor_yaw])
```

## 4.5 观测模型里哪些状态有影响？

- 位置 `cx, cy, cz`：直接影响板位置。
- 航向 `θ`：通过 `φ_i` 同时影响板位置和板朝向。
- 几何 `r, l, h`：影响板位置；但 `l/h` 只在特定 `id` 上生效。
- 速度 `vx, vy, vz` 和角速度 `ω`：**不直接出现在 `h(x)` 中**，只能靠时间传播和多帧观测间接估计。

这就是为什么“速度不能靠单帧观测出来，必须连续跟踪”。

---

# 5. 观测雅可比 H：决定“状态变一点，观测会变多少”

## 5.1 人话

`H` 是 `h(x)` 对状态 `x` 的导数矩阵，也叫雅可比矩阵。它回答：

> “当前估计附近，某个状态稍微变一点，预测的观测会变多少？”

EKF 用 `H` 把非线性问题**局部线性化**：

$$
h(\mathbf{x}) \approx h(\hat{\mathbf{x}}) + H(\mathbf{x} - \hat{\mathbf{x}})
$$

因此 `H` 是在当前预测状态 `x⁻` 处计算的，**不是**在观测 `z` 处计算的。

## 5.2 链式法则

`h(x)` 分两步：

1. 状态 `x` → 板中心 `(X, Y, Z)` 和板角度 `φ`
2. `(X, Y, Z)` → 球坐标 `(yaw, pitch, distance)`；`φ` → `armor_yaw`

所以：

$$
H_{4\times 11} =
\underbrace{\frac{\partial(\text{yaw},\text{pitch},d,\text{armor\_yaw})}
{\partial(X,Y,Z,\phi)}}_{J_{ypda}\ 4\times 4}
\cdot
\underbrace{\frac{\partial(X,Y,Z,\phi)}{\partial \mathbf{x}_{11}}}_{G\ 4\times 11}
$$

## 5.3 球坐标雅可比

记：

$$
\rho^2 = X^2 + Y^2,\quad \rho = \sqrt{\rho^2},\quad
D^2 = \rho^2 + Z^2,\quad D = \sqrt{D^2}
$$

则：

$$
J_{ypd} =
\begin{bmatrix}
-\dfrac{Y}{\rho^2} & \dfrac{X}{\rho^2} & 0 \\[8pt]
-\dfrac{XZ}{\rho D^2} & -\dfrac{YZ}{\rho D^2} & \dfrac{\rho}{D^2} \\[8pt]
\dfrac{X}{D} & \dfrac{Y}{D} & \dfrac{Z}{D}
\end{bmatrix}
$$

$$
J_{ypda} =
\begin{bmatrix}
J_{ypd} & 0_{3\times1} \\
0 & 0 & 0 & 1
\end{bmatrix}
$$

## 5.4 几何雅可比 G

记：

- `φ = wrap(θ + i·π/2)`
- `s = sin φ`, `c = cos φ`
- `R_i = r + η_i l`
- `η_i = 1` 当 `i ∈ {1,3}`，否则 0

状态顺序为 `[cx, vx, cy, vy, cz, vz, θ, ω, r, l, h]`，则：

$$
G =
\begin{bmatrix}
1 & 0 & 0 & 0 & 0 & 0 & -R_i s & 0 & c & \eta_i c & 0 \\
0 & 0 & 1 & 0 & 0 & 0 & R_i c & 0 & s & \eta_i s & 0 \\
0 & 0 & 0 & 0 & 1 & 0 & 0 & 0 & 0 & 0 & \eta_i \\
0 & 0 & 0 & 0 & 0 & 0 & 1 & 0 & 0 & 0 & 0
\end{bmatrix}
$$

最终：

$$
H = J_{ypda} \cdot G
$$

## 5.5 从 H 读出可观测性

看 `G` 的每一列：

- 速度列 `vx, vy, vz, ω` 全部是 0：**单帧观测看不到速度**。
- `l` 和 `h` 只有在 `η_i = 1`（即 `id = 1 或 3`）时才非零：**只看 0/2 板时，`l` 和 `h` 完全不可观测**。
- `θ` 同时出现在板位置和板朝向项中：航向对多块板的 yaw 和位置都有影响。

这解释了为什么：
- 目标必须被连续跟踪，速度才会慢慢收敛；
- 只看到一块板、或者车不转时，不要声称 `l/h` 已经收敛；
- 观测模型里板 `id` 不能搞错，否则等于拿错了几何约束。

## 5.6 最简代码结构

```python
def jacobian(x, plate_id):
    # 1. 用当前 x 算 phi, R_i, p_i
    # 2. 算 J_ypd（3x3）
    # 3. 组装 G（4x11）
    # 4. 组装 J_ypda（4x4）
    return J_ypda @ G
```

完整展开版在第 11 节示例里。工程开发时建议再写一个数值差分检查：

```python
# 对每个状态维度 j 做中心差分：
# (h(x + eps*e_j) - h(x - eps*e_j)) / (2*eps) 应该约等于 H[:, j]
```

## 5.7 数值奇点

当板中心和观测原点几乎重合时，`ρ = sqrt(X²+Y²) ≈ 0`，`atan2` 对 x/y 的导数会爆炸。工程代码应：

- 对 `ρ²` 设最小保护值，例如 `max(ρ², 1e-6)`；
- 距离太近时直接拒绝该帧观测或切换观测表示（比如直接用 xyz）。

---

# 6. 观测噪声 R：决定“传感器有多不准”

## 6.1 人话

`z` 是传感器算出来的，不是真值。`R` 是观测的协方差矩阵：

> “这四个观测分量各自有多不确定？”

如果 `R` 给得太小，滤波器会把 PnP 抖动当成真实运动；如果给得太大，滤波器会不相信观测、跟踪迟钝。

## 6.2 最简单的 R：对角阵

本文假设四个观测分量互不相关：

$$
R =
\operatorname{diag}\left(
\sigma_{yaw}^2,\ 
\sigma_{pitch}^2,\ 
\sigma_{dist}^2,\ 
\sigma_{armor\_yaw}^2
\right)
$$

对应的 4×4 矩阵如下（为了让行列含义更清楚，把表头也画进矩阵里；非对角元素全为 `0`）：

```mermaid
block-beta
    columns 5
    RH0["R"] RH1["yaw"] RH2["pitch"] RH3["distance"] RH4["armor_yaw"]
    RR1["yaw"] R11["σ_yaw²"] R12["0"] R13["0"] R14["0"]
    RR2["pitch"] R21["0"] R22["σ_pitch²"] R23["0"] R24["0"]
    RR3["distance"] R31["0"] R32["0"] R33["σ_dist²"] R34["0"]
    RR4["armor_yaw"] R41["0"] R42["0"] R43["0"] R44["σ_armor_yaw²"]
    style R11 fill:#dbeafe,stroke:#2563eb,color:#111;
    style R22 fill:#dbeafe,stroke:#2563eb,color:#111;
    style R33 fill:#dbeafe,stroke:#2563eb,color:#111;
    style R44 fill:#dbeafe,stroke:#2563eb,color:#111;
```

注意 `R` 里放的是**方差**，不是标准差。比如角度标准差 `0.02 rad`，对应方差 `0.0004 rad²`。

## 6.3 一组更贴近工程的示例

距离越远，PnP 距离误差越大；板越侧对相机，板朝向估计越差。可以用简单的经验函数：

```text
σ_yaw   = 0.02 rad
σ_pitch = 0.02 rad
σ_dist  = 0.05 + 0.01 * distance        # m
facing  = wrap(armor_yaw - line_of_sight_yaw - π)
σ_angle = 0.05 + 0.35 * |sin(facing)|   # rad
```

其中 `facing ≈ 0` 表示板正对传感器，`|facing| ≈ π/2` 表示板侧对传感器。

| 观测维度 | 示例标准差 | 示例方差 | 说明 |
|---|---:|---:|---|
| `yaw` | `0.02 rad` | `4e-4 rad²` | 固定角度噪声 |
| `pitch` | `0.02 rad` | `4e-4 rad²` | 固定角度噪声 |
| `distance` | `0.05 + 0.01d` m | 平方 | 距离越远越不准 |
| `armor_yaw` | `0.05~0.40 rad` | 平方 | 视角越斜越不准 |

## 6.4 最简代码

```python
def make_R(z_obs):
    yaw, pitch, dist, armor_yaw = z_obs
    sig_yaw = 0.02
    sig_pitch = 0.02
    sig_dist = 0.05 + 0.01 * dist
    facing = wrap(armor_yaw - yaw - np.pi)
    sig_angle = 0.05 + 0.35 * abs(np.sin(facing))
    return np.diag([
        sig_yaw**2,
        sig_pitch**2,
        sig_dist**2,
        sig_angle**2,
    ])
```

## 6.5 工程注意

- **单位要统一**：角度用弧度，距离用米；不要把“度”和“弧度”混在同一个矩阵里。
- **不要随便把 `R_armor_yaw` 调得巨大**：`armor_yaw` 是唯一直接携带车体朝向信息的观测之一，给它过大方差会让 `θ/ω` 几乎学不到东西。
- 如果 PnP 能给出完整的 `4×4` 观测协方差，应该直接传播它，而不是只用对角线。
- `R` 是调参重点，但**先保证流程和单位正确，再调数值**；可以用 `NIS` 来判断 `R` 是否合理。

---

# 7. 初始状态与 P0：决定“从哪里开始、开始有多不确定”

## 7.1 人话

滤波器不能从“什么都不知道”开始，它需要：

1. 一个初始猜测 `x0`；
2. 对这个猜测的不确定度 `P0`。

`P0` 给得太小：滤波器一开始就过度自信，后面很难纠正。
`P0` 给得太大：收敛慢，前几帧容易被噪声带跑，甚至线性化误差变大。

## 7.2 从第一帧观测初始化

第一帧 PnP 给出：

- 装甲板 `id0`（假设已知是哪块板）
- 观测 `z0 = [yaw, pitch, distance, armor_yaw]`

先把球坐标转回笛卡尔坐标：

$$
\mathbf{p}_{obs} =
\begin{bmatrix}
d\cos(\text{pitch})\cos(\text{yaw}) \\
d\cos(\text{pitch})\sin(\text{yaw}) \\
d\sin(\text{pitch})
\end{bmatrix}
$$

因为 `armor_yaw = φ_i = θ + i·π/2`，所以：

$$
\theta_0 = \operatorname{wrap}\left(\text{armor\_yaw} - i_0\frac{\pi}{2}\right)
$$

再由 `p_i = center + R_i u(φ_i)` 反推车中心：

$$
\mathbf{c}_0 = \mathbf{p}_{obs} - r_0
\begin{bmatrix}
\cos(\text{armor\_yaw}) \\
\sin(\text{armor\_yaw}) \\
0
\end{bmatrix}
$$

这里先令 `l0 = 0, h0 = 0`，用已知先验半径 `r0` 近似。长轴板的 `l` 误差交给 `P0` 的不确定度去覆盖。

初始状态：

$$
\mathbf{x}_0 =
\begin{bmatrix}
c_{x0} & 0 & c_{y0} & 0 & c_{z0} & 0 & \theta_0 & 0 & r_0 & 0 & 0
\end{bmatrix}^{\top}
$$

## 7.3 一组可用的 P0

| 状态组 | 方差初值 | 标准差含义 | 为什么这样给 |
|---|---:|---|---|
| `cx, cy, cz` | `0.25 m²` | `0.5 m` | 第一帧 PnP 位置有误差，中心反推也有误差 |
| `vx, vy, vz` | `25 (m/s)²` | `5 m/s` | 完全不知道目标速度，必须给大 |
| `θ` | `0.12 rad²` | `0.35 rad ≈ 20°` | PnP 朝向有噪声，`armor_yaw` 也不一定准 |
| `ω` | `9 (rad/s)²` | `3 rad/s` | 完全不知道目标转速 |
| `r` | `0.01 m²` | `0.1 m` | 半径大致知道，但允许修正 |
| `l` | `0.04 m²` | `0.2 m` | 第一帧看不到长短轴差 |
| `h` | `0.04 m²` | `0.2 m` | 第一帧也看不到高度差 |

按同样的 5 组状态压缩，`P0` 的 5×5 块矩阵示意如下（每个对角块内部仍是对角阵，非对角块全为 `0`）：

```mermaid
block-beta
    columns 5
    P11["diag(0.25, 25)<br/>cx, vx"] P12["0"] P13["0"] P14["0"] P15["0"]
    P21["0"] P22["diag(0.25, 25)<br/>cy, vy"] P23["0"] P24["0"] P25["0"]
    P31["0"] P32["0"] P33["diag(0.25, 25)<br/>cz, vz"] P34["0"] P35["0"]
    P41["0"] P42["0"] P43["0"] P44["diag(0.12, 9)<br/>θ, ω"] P45["0"]
    P51["0"] P52["0"] P53["0"] P54["0"] P55["diag(0.01, 0.04, 0.04)<br/>r, l, h"]
    style P11 fill:#dbeafe,stroke:#2563eb,color:#111;
    style P22 fill:#dbeafe,stroke:#2563eb,color:#111;
    style P33 fill:#dbeafe,stroke:#2563eb,color:#111;
    style P44 fill:#dbeafe,stroke:#2563eb,color:#111;
    style P55 fill:#dbeafe,stroke:#2563eb,color:#111;
```

## 7.4 最简代码

```python
def sph2xyz(yaw, pitch, dist):
    return np.array([
        dist * np.cos(pitch) * np.cos(yaw),
        dist * np.cos(pitch) * np.sin(yaw),
        dist * np.sin(pitch),
    ])

def initial_filter(z_obs, plate_id, r_prior=0.24):
    yaw, pitch, dist, armor_yaw = z_obs
    p_obs = sph2xyz(yaw, pitch, dist)
    theta0 = wrap(armor_yaw - plate_id * 2.0 * np.pi / N_PLATES)
    center = p_obs - r_prior * np.array([
        np.cos(armor_yaw), np.sin(armor_yaw), 0.0
    ])

    x0 = np.zeros(11)
    x0[0], x0[2], x0[4] = center
    x0[6], x0[8] = theta0, r_prior

    P0 = np.diag([
        0.25, 25.0,   # cx, vx
        0.25, 25.0,   # cy, vy
        0.25, 25.0,   # cz, vz
        0.12, 9.0,    # θ, ω
        0.01, 0.04, 0.04  # r, l, h
    ])
    return x0, P0
```

## 7.5 工程注意

- 第一帧必须**先确认 PnP 成功且观测合理**，否则初始化一个错误状态，后面很难拉回来。
- 如果第一次看到的是 `id = 1/3` 长轴板，而 `l0 = 0`，车中心会偏 `l` 左右，这在 `P0` 的 `l` 方差里已经预留了纠正空间。
- `P0` 不是越大越好。速度/角速度可以大，几何参数和 `θ` 不应无限大，否则线性化会失真。

---

# 8. 数据关联与门控：决定“这一帧是哪块板”

## 8.1 人话

EKF 的更新公式默认“我知道这个 `z` 对应哪块装甲板”。但实际画面里可能同时看到多块板，或者只看到一块，或者检测错了。所以更新之前必须做两件事：

1. **数据关联（Association）**：猜当前观测属于哪个 `id`。
2. **门控（Gating）**：判断这个观测是不是合理；不合理就拒绝更新。

**关联错了比没有观测更可怕**：等于把错误几何约束塞进滤波器，会直接把状态拉歪。

## 8.2 用马氏距离做关联

对每个候选 `id = 0,1,2,3`：

1. 用当前先验 `x⁻` 预测观测：`z_pred = h(x⁻, id)`
2. 算角度归一化后的新息：

$$
\mathbf{\nu}_i = \mathbf{z}_{obs} \ominus h(\mathbf{x}^-, i)
$$

其中 `yaw, pitch, armor_yaw` 三个角度分量都要 `wrap`，`distance` 不 wrap。

3. 算新息协方差：

$$
S_i = H_i P^- H_i^T + R
$$

4. 算马氏距离平方：

$$
d_i^2 = \nu_i^T S_i^{-1} \nu_i
$$

5. 选择 `d²` 最小的 `id`，但要满足门控：

$$
d^2 < \chi^2_4(0.95) \approx 9.488
$$

这里自由度是 4，因为观测是 4 维。

## 8.3 为什么用马氏距离，而不是欧氏距离？

`yaw` 的单位是弧度，`distance` 的单位是米，不能直接相加。马氏距离通过 `S⁻¹` 自动按不确定度归一化：

- 某个维度本来就很准，它的大误差会被重罚；
- 某个维度噪声很大，它的误差会被轻罚；
- 同时它还考虑了 `P` 和 `R` 的相对大小。

## 8.4 门控与丢帧策略

- 如果最小 `d² < 9.488`：接受该 `id`，正常更新。
- 如果所有候选都超门控：**跳过这一帧更新，保留预测状态**；连续多帧失败则进入丢失/重置流程。
- 如果两个 `id` 分数很接近：给当前 `last_id` 一个小加成（迟滞），避免 `id` 来回跳。
- 角度粗差、遮挡、PnP 跳变：优先拒绝，不要强行更新。

## 8.5 最简代码

```python
def associate(x_pred, P_pred, z_obs, last_id=None, gate=9.488):
    best = None
    for plate_id in range(N_PLATES):
        z_pred = observe(x_pred, plate_id)
        H = jacobian(x_pred, plate_id)
        nu = z_obs - z_pred
        nu[0] = wrap(nu[0])
        nu[1] = wrap(nu[1])
        nu[3] = wrap(nu[3])

        R = make_R(z_obs)
        S = H @ P_pred @ H.T + R
        S = 0.5 * (S + S.T)
        d2 = float(nu @ np.linalg.solve(S, nu))

        # 迟滞：当前 id 稍微加分
        score = d2 - (0.05 if plate_id == last_id else 0.0)
        if best is None or score < best["score"]:
            best = {
                "id": plate_id,
                "H": H, "R": R, "S": S, "nu": nu,
                "d2": d2, "score": score,
            }

    if best is None or best["d2"] > gate:
        return None
    return best
```

## 8.6 工程注意

- `S` 必须正定；实际工程中如果数值接近奇异，加一个很小的对角平滑（jitter）或用 Cholesky 分解。
- 这里的门控阈值 `9.488` 是 `χ²(4)` 的 95% 分位；如果系统对漏检非常敏感，可以适当放宽到 13~16，但要配合一致性检查。
- 单板模式下不要试图靠一帧观测区分所有 `id`，应结合 `last_id`、可见性、历史观测和运动连续性。

---

# 9. 滤波更新与数值稳定：决定“怎么把预测和观测合起来”

## 9.1 完整递推公式

**预测（Predict）**（每一帧都做）：

$$
\mathbf{x}^- = f(\mathbf{x})
$$

$$
P^- = F P F^T + Q
$$

**更新（Update）**（只有观测通过门控才做）：

$$
\mathbf{\nu} = \mathbf{z}_{obs} \ominus h(\mathbf{x}^-)
$$

$$
S = H P^- H^T + R
$$

$$
K = P^- H^T S^{-1}
$$

$$
\mathbf{x}^+ = \mathbf{x}^- \oplus K\mathbf{\nu}
$$

$$
P^+ = (I-KH)P^-(I-KH)^T + K R K^T
$$

其中：

- `⊖` 表示残差，角度分量要 `wrap`；
- `⊕` 表示状态修正，修正后 `θ` 要再次 `wrap`；
- 协方差更新写成 Joseph 形式 `(I-KH)P(I-KH)^T + KRK^T`，比 ` (I-KH)P ` 数值上更稳定，更能保持正定和对称。

## 9.2 K 到底在干什么？

`K` 是一个 11×4 的矩阵。直观地说：

- 当 `R` 很小（观测准）或 `P⁻` 很大（预测不准）时，`K` 大，更新更听观测的；
- 当 `R` 很大（观测脏）或 `P⁻` 很小（预测很准）时，`K` 小，更新更听预测的；
- 不同状态分量共享同一个观测，所以 `K` 不是对角阵，它会把一个 `yaw` 残差同时分给 `cx, θ` 等状态。

## 9.3 最简代码

```python
def ekf_predict(x, P, dt):
    F = transition_matrix(dt)
    Q = process_noise(dt)
    x_pred = transition(x, dt)
    P_pred = F @ P @ F.T + Q
    P_pred = 0.5 * (P_pred + P_pred.T)
    return x_pred, P_pred

def ekf_update(x_pred, P_pred, match):
    H = match["H"]
    R = match["R"]
    S = match["S"]
    nu = match["nu"]

    # K = P H^T S^-1，用 solve 避免显式求逆
    K = np.linalg.solve(S, H @ P_pred).T

    x_post = x_pred + K @ nu
    x_post[6] = wrap(x_post[6])   # θ 折回 (-π, π]

    I = np.eye(11)
    A = I - K @ H
    P_post = A @ P_pred @ A.T + K @ R @ K.T  # Joseph 形式
    P_post = 0.5 * (P_post + P_post.T)       # 强制对称

    nis = float(nu @ np.linalg.solve(S, nu))
    return x_post, P_post, nis
```

## 9.4 数值稳定 checklist

- 用 `solve`（或 Cholesky/LDLT）代替 `inv`；
- 每次都 `P = 0.5 * (P + P.T)`，防止对称性被浮点误差破坏；
- 检查 `np.isfinite`，出现 `NaN/Inf` 立刻判发散；
- `S` 要正定；必要时加微小对角 `+ eps*I`；
- 状态修正后检查物理约束，例如 `r`、`r+l` 是否在合理范围；
- 没有观测时**不要做更新**，只做预测；预测会让 `P` 自然变大，这是正确行为。

## 9.5 时间同步与 `dt`

- `dt` 要用相邻两帧的**真实时间戳差**，不是“假设 50 Hz 所以固定 0.02 s”。
- 如果观测有固定延迟（曝光、传输、PnP），要么先按时间戳对齐状态，要么把延迟建模成状态；入门阶段至少要做时间戳预测到观测时刻。
- 如果 `dt` 异常大，预测协方差会暴涨，此时观测权重会变大，容易拉偏；工程上应设置 `dt` 上限或直接重置。

---

# 10. 收敛、发散、一致性与重置：决定“什么时候能信、什么时候重来”

## 10.1 为什么不能只看“有没有输出”？

EKF 永远会输出一个数，即使它已经错了。工程上必须额外设计监督模型：

1. 参数是否在物理合理范围内？
2. 协方差是否收敛？关键参数是否真的可观测？
3. 残差是否符合噪声统计（NIS）？
4. 出问题后怎么重置？

## 10.2 第一层：参数合理性（Sanity Check）

例如本文模型可以检查：

```text
0.05 < r < 0.5          # 半径合理
0.05 < r + l < 0.5      # 长轴半径合理
|l| < 0.2               # 长短轴差不能太夸张
|h| < 0.25              # 高度差不能太夸张
所有状态和 P 都是有限数，没有 NaN/Inf
```

不满足就标记 `DIVERGED`，不能把结果交给下游。

## 10.3 第二层：协方差收敛与可观测性

收敛不能只看 `P` 小，还要看**有没有观测支撑**：

- 位置方差 `P[cx,cx]`、`P[cy,cy]`、`P[cz,cz]` 足够小；
- 速度方差也要小，但速度只能靠多帧运动估计；
- `r/l/h` 的方差小，并且 `l/h` 至少在多块板（`id = 1/3`）被看到过之后才可信；
- 如果只看到一块板，`l/h` 不可观测，即使 `P` 因为数值原因变小，也不能声称几何收敛。

## 10.4 第三层：NIS 一致性检验

NIS 用**先验**残差和**先验**协方差计算：

$$
\text{NIS} = \nu^T S^{-1} \nu,\quad
\nu = z_{obs} - h(x^-),\quad
S = H P^- H^T + R
$$

如果模型和噪声统计正确，`NIS` 近似服从自由度 4 的卡方分布：

| 置信水平 | `χ²(4)` 阈值 |
|---|---:|
| 90% | 7.779 |
| 95% | 9.488 |
| 99% | 13.277 |

工程用法：

- 维护最近 N 帧（例如 30 帧）的 NIS 窗口；
- 单帧超过 9.488 不一定要重置，可能只是野值；
- 如果窗口内超标比例很高（如 > 20%），说明 `Q/R` 不匹配、关联经常错、或模型发散；
- **注意**：NIS 必须用更新前的 `ν` 和 `S`，不能用更新后的残差和更新后的 `P`；后者会被“钝化”，看起来永远正常。

## 10.5 第四层：NEES

NEES 是归一化估计误差平方：

$$
\text{NEES} = (x - x_{true})^T P^{-1}(x - x_{true})
$$

它需要真值，**只能离线仿真或回放标注使用**，在线通常没有真值。不要在没有真值的情况下假装算 NEES。

## 10.6 状态机与重置策略

建议把目标跟踪设计成简单状态机：

```mermaid
stateDiagram-v2
    state "INIT：等待第一帧" as INIT
    state "TRACKING：正常跟踪" as TRACKING
    state "TEMP_LOST：只预测，不更新" as TEMP_LOST
    state "LOST：删除 / 重建" as LOST
    state "RESET：重新初始化" as RESET

    [*] --> INIT
    INIT --> TRACKING: 第一帧 PnP 成功
    TRACKING --> TEMP_LOST: 无检测 / PnP 失败
    TEMP_LOST --> TRACKING: 短时间重新捕获
    TEMP_LOST --> LOST: 超过超时阈值
    TRACKING --> RESET: r/l/h 越界 / NaN / 持续 NIS 失败
    RESET --> INIT: 重新初始化
    LOST --> [*]
```

重置原则：

- 单帧坏观测：拒绝更新，不重置；
- 连续 3~5 帧坏观测：暂时 `TEMP_LOST`，只预测；
- 持续超时或 `r/l/h` 越界：删除目标，下一帧重新初始化；
- `converged` 不要永久锁存：目标静止/遮挡后状态可能退化，应周期性检查。

## 10.7 最简代码

```python
def sanity_ok(x, P):
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(P))):
        return False
    r, l, h = x[8], x[9], x[10]
    return (
        0.05 < r < 0.5
        and 0.05 < r + l < 0.5
        and abs(l) < 0.2
        and abs(h) < 0.25
    )

def is_converged(x, P, updates, observed_ids, nis_window):
    if updates < 10 or len(observed_ids) < 2:
        return False
    if not sanity_ok(x, P):
        return False
    pos_ok = max(P[0,0], P[2,2], P[4,4]) < 0.25
    vel_ok = max(P[1,1], P[3,3], P[5,5]) < 4.0
    shape_ok = max(P[8,8], P[9,9], P[10,10]) < 0.01
    nis_ok = len(nis_window) == 0 or np.mean(
        np.asarray(nis_window) > 9.488
    ) < 0.2
    return pos_ok and vel_ok and shape_ok and nis_ok
```

---
# 11. 完整最小示例：可直接运行

下面是一个**从零实现的 11 维 EKF 闭环**，覆盖前面 10 个模型：

- 四块装甲板几何 + 11 维状态；
- 匀速/匀速转动 + 分段白噪声 `Q`；
- 观测 `z`、观测函数 `h(x)`、雅可比 `H`、观测噪声 `R`；
- 第一帧初始化 `x0/P0`；
- 马氏距离关联 + 卡方门控；
- 预测 + Joseph 形式更新 + 角度 wrap；
- NIS、合理性检查、收敛判据；
- 一个合成的旋转运动目标，用来验证整条链路。

运行环境：Python 3 + NumPy。保存为 `ekf_demo.py` 后执行 `python ekf_demo.py`。

```python
import numpy as np

N_PLATES = 4
LONG_IDS = {1, 3}
CHI2_4_95 = 9.488


def wrap(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def plate_xyz(x, plate_id):
    cx, vx, cy, vy, cz, vz, theta, omega, r, l, h = x
    phi = wrap(theta + plate_id * 2.0 * np.pi / N_PLATES)
    is_long = plate_id in LONG_IDS
    radius = r + (l if is_long else 0.0)
    pz = cz + (h if is_long else 0.0)
    return np.array([
        cx + radius * np.cos(phi),
        cy + radius * np.sin(phi),
        pz,
    ])


def plate_yaw(x, plate_id):
    return wrap(x[6] + plate_id * 2.0 * np.pi / N_PLATES)


def observe(x, plate_id):
    px, py, pz = plate_xyz(x, plate_id)
    yaw = np.arctan2(py, px)
    pitch = np.arctan2(pz, np.hypot(px, py))
    dist = np.sqrt(px * px + py * py + pz * pz)
    return np.array([yaw, pitch, dist, plate_yaw(x, plate_id)])


def jacobian(x, plate_id):
    cx, vx, cy, vy, cz, vz, theta, omega, r, l, h = x
    phi = wrap(theta + plate_id * 2.0 * np.pi / N_PLATES)
    s, c = np.sin(phi), np.cos(phi)
    is_long = 1.0 if plate_id in LONG_IDS else 0.0
    radius = r + is_long * l

    px = cx + radius * c
    py = cy + radius * s
    pz = cz + is_long * h

    rho2 = max(px * px + py * py, 1e-6)
    rho = np.sqrt(rho2)
    d2 = max(rho2 + pz * pz, 1e-6)
    d = np.sqrt(d2)

    j_ypd = np.array([
        [-py / rho2, px / rho2, 0.0],
        [-px * pz / (rho * d2), -py * pz / (rho * d2), rho / d2],
        [px / d, py / d, pz / d],
    ])

    g = np.zeros((4, 11))
    g[0, 0] = 1.0
    g[0, 6] = -radius * s
    g[0, 8] = c
    g[0, 9] = is_long * c

    g[1, 2] = 1.0
    g[1, 6] = radius * c
    g[1, 8] = s
    g[1, 9] = is_long * s

    g[2, 4] = 1.0
    g[2, 10] = is_long

    g[3, 6] = 1.0

    j_ypda = np.zeros((4, 4))
    j_ypda[:3, :3] = j_ypd
    j_ypda[3, 3] = 1.0
    return j_ypda @ g


def make_R(z_obs):
    yaw, pitch, dist, armor_yaw = z_obs
    sig_yaw = 0.02
    sig_pitch = 0.02
    sig_dist = 0.05 + 0.01 * dist
    facing = wrap(armor_yaw - yaw - np.pi)
    sig_angle = 0.05 + 0.35 * abs(np.sin(facing))
    return np.diag([
        sig_yaw ** 2,
        sig_pitch ** 2,
        sig_dist ** 2,
        sig_angle ** 2,
    ])


def transition(x, dt):
    xp = x.copy()
    xp[0] += x[1] * dt
    xp[2] += x[3] * dt
    xp[4] += x[5] * dt
    xp[6] = wrap(x[6] + x[7] * dt)
    return xp


def transition_matrix(dt):
    f = np.eye(11)
    for i in (0, 2, 4, 6):
        f[i, i + 1] = dt
    return f


def axis_noise(dt, sigma_acc2):
    return sigma_acc2 * np.array([
        [dt ** 4 / 4.0, dt ** 3 / 2.0],
        [dt ** 3 / 2.0, dt ** 2],
    ])


def process_noise(dt, sigma_acc=2.0, sigma_alpha=2.0, q_shape=1e-5):
    q = np.zeros((11, 11))
    q[0:2, 0:2] = axis_noise(dt, sigma_acc ** 2)
    q[2:4, 2:4] = axis_noise(dt, sigma_acc ** 2)
    q[4:6, 4:6] = axis_noise(dt, sigma_acc ** 2)
    q[6:8, 6:8] = axis_noise(dt, sigma_alpha ** 2)
    q[8, 8] = q_shape * dt
    q[9, 9] = q_shape * dt
    q[10, 10] = q_shape * dt
    return q


def sph2xyz(yaw, pitch, dist):
    return np.array([
        dist * np.cos(pitch) * np.cos(yaw),
        dist * np.cos(pitch) * np.sin(yaw),
        dist * np.sin(pitch),
    ])


def initial_filter(z_obs, plate_id, r_prior=0.24):
    yaw, pitch, dist, armor_yaw = z_obs
    p_obs = sph2xyz(yaw, pitch, dist)
    theta0 = wrap(armor_yaw - plate_id * 2.0 * np.pi / N_PLATES)
    center = p_obs - r_prior * np.array([np.cos(armor_yaw), np.sin(armor_yaw), 0.0])

    x0 = np.zeros(11)
    x0[0], x0[2], x0[4] = center
    x0[6], x0[8] = theta0, r_prior

    p0_diag = np.array([
        0.25, 25.0,
        0.25, 25.0,
        0.25, 25.0,
        0.12, 9.0,
        0.01, 0.04, 0.04,
    ])
    return x0, np.diag(p0_diag)


def residual(z_obs, z_pred):
    nu = z_obs - z_pred
    nu[0] = wrap(nu[0])
    nu[1] = wrap(nu[1])
    nu[3] = wrap(nu[3])
    return nu


def associate(x, p, z_obs, last_id=None, gate=CHI2_4_95):
    best = None
    for plate_id in range(N_PLATES):
        z_pred = observe(x, plate_id)
        h = jacobian(x, plate_id)
        nu = residual(z_obs, z_pred)
        r_mat = make_R(z_obs)
        s_mat = h @ p @ h.T + r_mat
        s_mat = 0.5 * (s_mat + s_mat.T)
        try:
            d2 = float(nu @ np.linalg.solve(s_mat, nu))
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(d2):
            continue
        score = d2 - (0.05 if plate_id == last_id else 0.0)
        if best is None or score < best["score"]:
            best = {
                "id": plate_id,
                "z_pred": z_pred,
                "H": h,
                "nu": nu,
                "S": s_mat,
                "R": r_mat,
                "d2": d2,
                "score": score,
            }
    if best is None or best["d2"] > gate:
        return None
    return best


def ekf_predict(x, p, dt):
    f = transition_matrix(dt)
    q = process_noise(dt)
    x_pred = transition(x, dt)
    p_pred = f @ p @ f.T + q
    p_pred = 0.5 * (p_pred + p_pred.T)
    return x_pred, p_pred


def ekf_update(x_pred, p_pred, match):
    h = match["H"]
    r_mat = match["R"]
    s_mat = match["S"]
    nu = match["nu"]

    k = np.linalg.solve(s_mat, h @ p_pred).T
    x_post = x_pred + k @ nu
    x_post[6] = wrap(x_post[6])

    i_mat = np.eye(11)
    a_mat = i_mat - k @ h
    p_post = a_mat @ p_pred @ a_mat.T + k @ r_mat @ k.T
    p_post = 0.5 * (p_post + p_post.T)

    nis = float(nu @ np.linalg.solve(s_mat, nu))
    return x_post, p_post, nis


def sanity_ok(x, p):
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(p))):
        return False
    r, l, h = x[8], x[9], x[10]
    return (
        0.05 < r < 0.5
        and 0.05 < r + l < 0.5
        and abs(l) < 0.2
        and abs(h) < 0.25
    )


def is_converged(x, p, updates, observed_ids, nis_window):
    if updates < 10 or len(observed_ids) < 2:
        return False
    if not sanity_ok(x, p):
        return False

    pos_ok = max(p[0, 0], p[2, 2], p[4, 4]) < 0.25
    vel_ok = max(p[1, 1], p[3, 3], p[5, 5]) < 4.0
    shape_ok = max(p[8, 8], p[9, 9], p[10, 10]) < 0.01
    nis_ok = len(nis_window) == 0 or np.mean(
        np.asarray(nis_window) > CHI2_4_95
    ) < 0.2
    return pos_ok and vel_ok and shape_ok and nis_ok


def choose_visible_plate(x):
    best_id, best_score = 0, -1e9
    for plate_id in range(N_PLATES):
        plate = plate_xyz(x, plate_id)
        phi = wrap(x[6] + plate_id * 2.0 * np.pi / N_PLATES)
        normal = np.array([np.cos(phi), np.sin(phi)])
        los = -plate[:2] / max(np.linalg.norm(plate[:2]), 1e-9)
        score = float(normal @ los)
        if score > best_score:
            best_score, best_id = score, plate_id
    return best_id


def demo():
    rng = np.random.default_rng(7)
    dt = 0.05
    x_true = np.array([
        4.0, -0.3,
        0.5, 0.1,
        0.4, 0.0,
        0.3, 0.9,
        0.25, 0.05, 0.04,
    ])

    first_id = choose_visible_plate(x_true)
    z0 = observe(x_true, first_id)
    z0[0] = wrap(z0[0] + rng.normal(0.0, 0.02))
    z0[1] += rng.normal(0.0, 0.02)
    z0[2] += rng.normal(0.0, 0.03)
    z0[3] = wrap(z0[3] + rng.normal(0.0, 0.05))

    x_est, p_est = initial_filter(z0, first_id, r_prior=0.24)
    last_id = first_id
    observed_ids = {first_id}
    nis_window = []
    updates = 0

    for step in range(200):
        x_true = transition(x_true, dt)

        visible_id = choose_visible_plate(x_true)
        z_obs = observe(x_true, visible_id)
        sig = np.sqrt(np.diag(make_R(z_obs)))
        z_obs[0] = wrap(z_obs[0] + rng.normal(0.0, sig[0]))
        z_obs[1] += rng.normal(0.0, sig[1])
        z_obs[2] += rng.normal(0.0, sig[2])
        z_obs[3] = wrap(z_obs[3] + rng.normal(0.0, sig[3]))

        x_pred, p_pred = ekf_predict(x_est, p_est, dt)
        match = associate(x_pred, p_pred, z_obs, last_id)

        if match is not None:
            x_est, p_est, nis = ekf_update(x_pred, p_pred, match)
            last_id = match["id"]
            observed_ids.add(last_id)
            nis_window.append(nis)
            nis_window = nis_window[-30:]
            updates += 1
            status = "UPDATE"
        else:
            x_est, p_est = x_pred, p_pred
            status = "SKIP"

        if step % 40 == 0:
            print(
                f"step={step:03d} vis={visible_id} used={last_id} {status} "
                f"center=({x_est[0]:.2f},{x_est[2]:.2f}) "
                f"theta={x_est[6]:.2f} omega={x_est[7]:.2f} "
                f"r={x_est[8]:.3f} l={x_est[9]:.3f} h={x_est[10]:.3f}"
            )

    print("sanity_ok:", sanity_ok(x_est, p_est))
    print("converged:", is_converged(x_est, p_est, updates, observed_ids, nis_window))


if __name__ == "__main__":
    demo()
```

一次参考运行输出（因随机种子固定，结果可复现）：

```text
step=000 vis=2 used=2 UPDATE center=(3.99,0.50) theta=0.47 omega=0.66 r=0.240 l=0.000 h=0.000
step=040 vis=1 used=1 UPDATE center=(3.39,0.62) theta=1.98 omega=0.48 r=0.255 l=0.018 h=-0.044
step=080 vis=0 used=0 UPDATE center=(2.85,0.89) theta=-2.38 omega=0.75 r=0.295 l=-0.022 h=0.019
step=120 vis=3 used=3 UPDATE center=(2.20,1.06) theta=-0.78 omega=0.58 r=0.263 l=0.007 h=0.057
step=160 vis=2 used=2 UPDATE center=(1.64,1.30) theta=1.03 omega=0.47 r=0.265 l=-0.002 h=0.042
sanity_ok: True
converged: True
```

先不要急着调参，先对照输出理解几件事：

1. `vis` 是仿真中当前可见的板，`used` 是关联器选出来的板；大部分时候二者一致，说明关联模型在工作。
2. 前几帧 `l/h` 变化很大，是因为它们一开始没有被充分观测；随着 `vis` 在不同 `id` 之间切换，`r/l/h` 才慢慢被约束。
3. `theta` 会显示成负数，因为角度被折回 `(-π, π]`；`-2.38` 和 `+3.90` 是同一个方向。
4. 最后 `converged: True` 只是说明当前协方差、观测次数、观测到的板数和 NIS 都满足判据，不代表目标永远不会丢；实际工程要持续检查。

---

# 12. 一页速查表

| 编号 | 模型 | 一句话作用 | 关键量 / 公式 | 典型错误 |
|---:|---|---|---|---|
| 1 | 状态空间模型 | 定义“估什么”、坐标系、状态顺序 | `x = [cx,vx,cy,vy,cz,vz,θ,ω,r,l,h]` | 坐标系/符号/单位不一致 |
| 2 | 运动模型 `f/F` | 没有观测时把状态推到下一时刻 | `x⁻ = f(x)`，`P⁻ = FPFᵀ+Q` | 固定 `dt`、角度不 wrap |
| 3 | 过程噪声 `Q` | 表示“运动模型有多不可信” | 分段白噪声块 `σ_a²[[dt⁴/4,dt³/2],[dt³/2,dt²]]` | 几何参数 `Q=0`、调得过大/过小 |
| 4 | 观测模型 `h(x)` | 由状态算“理论上应该看到什么” | 板中心 → `yaw,pitch,distance,armor_yaw` | 忘记坐标变换、忘记选 `id` |
| 5 | 观测雅可比 `H` | 把非线性观测在当前点线性化 | `H = J_ypda · G`，`H = ∂h/∂x` | 在错误点求导、漏项、奇点 |
| 6 | 观测噪声 `R` | 表示“传感器有多不准” | `R = diag(σ_yaw², σ_pitch², σ_dist², σ_angle²)` | 混淆标准差与方差、单位错误 |
| 7 | 初始化 `x0/P0` | 给滤波器起点和初始不确定度 | 第一帧反推中心；速度/角速度大方差 | `P0` 太小导致过度自信 |
| 8 | 数据关联与门控 | 选对板、拒绝坏观测 | `d²=νᵀS⁻¹ν`，`d²<9.488`（4 维 95%） | 只看最近距离、不 wrap 角度 |
| 9 | 更新与数值稳定 | 按可信度融合预测和观测 | `K=P⁻HᵀS⁻¹`，Joseph 形式 | 用 `inv`、不强制对称、用后验算 NIS |
| 10 | 收敛/一致性/重置 | 判断能不能信、何时重来 | 参数范围、`P` 阈值、NIS/NEES、状态机 | `converged` 永久锁存、发散还继续输出 |

## 12.1 搭 EKF 的实际顺序

1. **定状态**：先确定状态量、坐标系、符号约定、单位。
2. **定运动模型**：写 `f(x)` 和 `F`，确定 `dt` 来源。
3. **定观测模型**：写 `z`、几何正向 `h(x)`、链式法则 `H`。
4. **定噪声模型**：先给 `Q/R/P0` 一组有物理意义的初值。
5. **写闭环**：预测 → 关联/门控 → 更新 → 约束/重置。
6. **验证**：用仿真真值看误差和 NEES；用真实回放看残差和 NIS；再调 `Q/R/P0`。

## 12.2 迁移到 C++/Eigen 的核心骨架

Python 示例里的矩阵在 Eigen 中几乎一一对应：

```cpp
// 状态、协方差
Eigen::VectorXd x(11);
Eigen::MatrixXd P(11, 11);
Eigen::MatrixXd F(11, 11), Q(11, 11);

// 预测
x = f(x, dt);
P = F * P * F.transpose() + Q;

// 观测
Eigen::VectorXd z(4);
Eigen::MatrixXd H = jacobian(x, plate_id);   // 4 x 11
Eigen::MatrixXd R = make_R(z);               // 4 x 4
Eigen::VectorXd nu = wrap_residual(z - h(x, plate_id));

// S = H P H^T + R; K = P H^T S^-1
Eigen::MatrixXd S = H * P * H.transpose() + R;
Eigen::MatrixXd K = S.ldlt().solve(H * P).transpose();

x = x + K * nu;
x[6] = wrap(x[6]);

Eigen::MatrixXd I = Eigen::MatrixXd::Identity(11, 11);
Eigen::MatrixXd A = I - K * H;
P = A * P * A.transpose() + K * R * K.transpose();
P = 0.5 * (P + P.transpose());
```

## 12.3 最后

1. **EKF 的核心不是 `K` 公式，而是 `f/F/Q` 和 `h/H/R` 这四个模型。**
2. **角度、坐标系、单位、时间戳不统一，公式写得再漂亮也会发散。**
3. **能跑通只是开始；能通过 NIS/NEES、可观测性和异常重置的检验，才算工程可用。**
