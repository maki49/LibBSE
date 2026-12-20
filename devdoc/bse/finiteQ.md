# 有限 $Q$ 的静态 BSE、ELPA 和密度响应

## 当前实现与输入

在 `libbse.in` 中加入以下各行。每个激子动量使用独立的输出目录。

~~~text
bse_q 1/3 0 0
bse_tda tda
bse_memory_optimized true
bse_ri_batch_blocks 64
out_bse_eigenvectors true
output_dir bse_q_100_over_3
~~~

`bse_q` 是激子晶体动量 $Q$ 的倒格矢分数坐标，允许分数或小数。默认是零。`src/bse/exciton_momentum.h` 在完整、等距、可平移的 BSE 网格上构造 $k\mapsto k\pm Q$ 两个互逆置换，允许网格移位和乱序。每个方向都要满足 $N_d Q_d\in\mathbb Z$。给 $Q$ 加倒格矢不改变能量。`exciton_momentum.dat` 保存规范化的 $Q$ 以及从零开始的空穴和电子网格下标。

目前批量 `MolecularLri` 接口提供有限 $Q$ 的四个核。独立程序用已有 ELPA 求静态 TDA 激发能和振幅，也支持独立粒子能量。有限 $Q$ 下省略 `bse_tda` 会选中 `tda`。独立程序拒绝 `full`、`both`、有效动力学屏蔽和垂直光谱重启。下面的完整 BSE 求解与密度谱部分给出扩展设计。$Q=0$ 的原有求解和速度规范光谱保留。

## 在内存中扫描多个动量

同一组 KS 轨道、带窗口、RI 系数、$V(R)$ 和 $W(R)$ 可以共用一个 `MolecularLri`。在所有进程上按相同顺序调用以下接口。

~~~cpp
using LRI = libbse::MolecularLri;
LRI lri(dataset, options, bands, LRI::MomentumScope::all);
lri.initialize(cs, vs, ws);
for (const auto &q : momenta) {
    lri.set_momentum(q);
    std::vector<libbse::Complex> direct(desc.lld() * desc.n_loc());
    lri.add_screened_a(direct, desc, 0.5);  // Ha
    // 根据自旋和 TDA 选项继续累加其他核
}
~~~

`MomentumScope::all` 使用批量收缩。每个拥有空穴对的进程为本地原子准备整个细网格的波函数和 AO 到 MO 的变换结果，因为固定 $k$ 时遍历所有 $Q$ 会覆盖整个 $k+Q$ 网格。原子、空穴对和 BLACS 矩阵的分配不变。只算一个动量时可使用默认的 `MomentumScope::single` 节省内存。

`initialize` 消耗传入的三个张量映射。后续的 `set_momentum` 只更新核收缩使用的两个电子置换和 $Q$，非法动量保留前一次有效设置。调用者按当前动量重算准粒子对角项并清零输出矩阵。`options`、`bands`、`dataset` 必须在对象存活期间保持有效。粗网格的周期和长程修正仍在初始化前设置。$W(q)$ 继续按转移动量逐块产生，扫描不会保留各个动量的稠密核。

## 空穴标记与四个核

以 $p=(k,v,c)$ 为行标，$p'=(l,v',c')$ 为列标，$c$ 变化最快。记 $a=k+Q$、$b=l+Q$、$d=l-Q$，所有波矢均按倒格矢折回。共振基为 $a^\dagger_{c,a}a_{v,k}|0\rangle$，负频基对应 $-Q$ 的退激发。准粒子对角元及该动量下的连续谱边缘是

$$
\Delta_p^Q=E_{c,a}^{\rm QP}-E_{v,k}^{\rm QP},\qquad
E_{\rm gap}(Q)=\min_p\Delta_p^Q,\qquad E_b(Q)=E_{\rm gap}(Q)-\Omega_{1,Q}.
$$

`src/io/bse_files.cpp` 计算三个带隙，分别对应直接带隙、间接带隙和指定 $Q$ 的跃迁阈值。`src/bse/bse_calculation.cpp` 中 `add_qp_diagonal` 和 `solve_ipa_tda` 共用 `transition_ry`。

令 $P_{mn}(k,l)$ 为乘积 $\psi_{mk}^*\psi_{nl}$ 在实辅助基上的系数列向量。采用 $U(q)=\sum_R e^{2\pi i q\cdot R}U(R)$，$U$ 为裸库仑 $V$ 或静态屏蔽 $W$。以下表达式的能量单位与 $V,W$ 一致，网格等权。记 $p_Q=P_{vc}(k,a)$、$p'_Q=P_{v'c'}(l,b)$、$p'_{-Q}=P_{v'c'}(l,d)$。

$$
\begin{aligned}
X_A(p,p')&=p_Q^\dagger V(Q)p'_Q/N_k,\\
X_B(p,p')&=p_Q^\dagger V(Q)(p'_{-Q})^*/N_k,\\
D_A(p,p')&=P_{vv'}(k,l)^\dagger W(l-k)P_{cc'}(a,b)/N_k,\\
D_B(p,p')&=P_{v'c}(l,a)^\dagger W(a-l)P_{vc'}(k,d)^*/N_k,\\
A_Q&=\operatorname{diag}(\Delta^Q)+s X_A-D_A,\qquad B_Q=s X_B-D_B .
\end{aligned}
$$

闭壳层单重态取 $s=2$，三重态取 $s=0$。`MolecularLri::add_hartree_a/b` 对应电子空穴交换项，`add_screened_a/b` 对应屏蔽直接项。LibBSE 从 Ha 转到 Ry 时另乘 2。上式的 $D_B$ 按辅助基转置，并用 $W(q)^T=W(-q)$，就得到 `add_batched_screened` 中的 $q=l-k-Q$。该等式用到静态、实空间互易的相互作用。把所有 $W$ 都取在 $Q$ 会破坏动量守恒。

线程和进程仍按空穴对 $(k,l)$ 分块。各进程扩展本地 AO 到 MO 的变换列表，覆盖所需的 $k+Q,l+Q,l-Q$，保持 BLACS 矩阵的行列分配。TDA 使用 $A_Q=A_Q^\dagger$，可沿用 `check_hermitian` 和 `solve_tda_elpa`。耦合块满足 $B_Q=B_{-Q}^T$，一般不能对单个 $B_Q$ 调用 `check_symmetric`。

## 粗网格屏蔽与有限动量

$Q$ 选定电子空穴扇区，$q$ 是收缩所需的库仑动量。两者独立。可以对多个 $Q$ 共用一份粗网格 $W(q,0)$，先做逆变换

$$
W^{\rm coarse}_{IJ}(R)=\frac1{N_q}\sum_{q\in{\cal G}_c}e^{-2\pi i q\cdot R}W_{IJ}(q,0).
$$

$R$ 对每个原子对按粗网格的 Born–von Kármán 周期选最近像。若上游只给 $W_c=W-V$，按同一截断、同一辅助基和同一归一化补回 $V$。最低非零虚频点提供近似静态值，应记录频率并检查收敛。

1. 在 `MolecularLri::initialize` 之前调用 `set_screened_period`。`bse_w_boundary_average` 对偶数粗网格的 $R_d=\pm N_d/2$ 边界将相位换成 $\cos(2\pi q_dR_d)$，边和角逐轴相乘。粗网格原始采样不变。
2. 若要校正长程奇异项，先用 `prepare_2d_lr` 或 `prepare_3d_lr` 在粗网格减去解析模型，再在目标点加回。即 $W_f(q)=\mathcal I_c[W_c^{\rm full}-W_{{\rm LR},c}](q)+W_{{\rm LR},f}(q)$，这里 $W_c^{\rm full}$ 表示粗网格上的完整相互作用。二维模型需要面内极化率及头部归一化，显式传 `bse_2d_head_scale` 可避免读取侧文件。三维模型需要匹配的 $V$、$W$ 头部和首壳层，允许显式指定 `bse_3d_eps_inf`。
3. `build_dense_interaction_q` 在傅里叶求和与矩阵乘之间调用 LibBSE 自己的修正。仅在旧的非批量路径启用修正时才需要 LibRI 的 `screened_q_correction`。若输入已在目标网格上完成相同修正，要避免重复施加。

插值 $W$ 并不会生成细网格的波函数或准粒子能量。细网格上仍需这些输入、RI 三中心系数和与交换项约定一致的 $V(Q)$。

## 完整 BSE 的 ELPA 扩展方案

### 现有实矩阵算法的条件

`src/bse/elpa_solver.cpp` 的 `solve_full_elpa` 利用 $A=A^\dagger$ 与 $B=B^T$，先构造实对称矩阵和辛矩阵

$$
M_{\rm R}=\begin{pmatrix}
\operatorname{Re}(A+B)&\operatorname{Im}(A-B)\\
-\operatorname{Im}(A+B)&\operatorname{Re}(A-B)
\end{pmatrix},\qquad
J_{\rm R}=\begin{pmatrix}0&I\\-I&0\end{pmatrix}.
$$

在稳定条件下 $M_{\rm R}=U^TU$。代码将 $UJ_{\rm R}U^T$ 送给 `elpa_skew_eigenvectors`，再恢复 $X,Y$。若 $2Q$ 是倒格矢，两个扇区在同一周期规范下重合，核对置换、相位和对称性后可以复用。对一般 $Q$，对称化 $B_Q$ 会改变耦合，实矩阵构造的前提不成立。

### 推荐路径与归一化

设 $N=N_k N_v N_c$。将 $Q$ 的 $X$ 和 $-Q$ 的 $Y$ 组合为 $z=(X_Q,Y_{-Q})^T$，定义

$$
M_Q=\begin{pmatrix}
A_Q & B_Q\\
B_Q^\dagger & A_{-Q}^*
\end{pmatrix},\qquad
J=\begin{pmatrix}I&0\\0&-I\end{pmatrix},\qquad
H_Q=JM_Q.
$$

若 $M_Q$ 正定，取复 Cholesky 分解 $M_Q=U^\dagger U$。相似变换 $UH_QU^{-1}=UJU^\dagger$ 给出 Hermitian 问题

$$
UJU^\dagger u_s=\omega_s u_s,\qquad
u_s^\dagger u_t=\delta_{st},\qquad
z_s=\sqrt{\omega_s}\,U^{-1}u_s\quad(\omega_s>0).
$$

因为 $z_s^\dagger M_Qz_t=\omega_t z_s^\dagger Jz_t$，上式保证 $X^\dagger X-Y^\dagger Y=I$。正根属于 $Q$，负根的绝对值属于 $-Q$。两侧各有 $N$ 根，同一个 $Q$ 内无需假设正负根逐对等大。具体实施顺序如下。

1. 在 `run_bse` 为每个自旋通道构造 $A_Q,A_{-Q},B_Q$。复用同一组 $W$ 和 AO 到 MO 变换，扩充本进程需要的 $\pm Q$ 电子态集合。调试时独立构造 $B_{-Q}$，对分布式矩阵检查 $B_Q-B_{-Q}^T$。保留对两个 $A$ 的 Hermitian 检查。
2. 增加 `solve_full_finite_q_elpa`，采用 $2N$ 阶 BLACS 块循环描述符。用子块复制、共轭和分布式共轭转置组装 $M_Q$。留意右下块是逐元共轭，左下块是共轭转置。用复 Cholesky 得到上三角 $U$，清零未使用的下三角。若分解失败，报告稳定性问题并停止该解法。
3. 按全局列号将 $U$ 的后 $N$ 列变号形成 $UJ$，以复 GEMM 乘 $U^\dagger$，保留原始三角因子。用 ELPA 复 Hermitian 本征求解器。若接口只求最低的 `nev` 个本征矢，想取前 $n$ 个正根应设 `nev=N+n`，按升序跳过负根。检查符号与零模，避免误取负频态。
4. 用复三角求解恢复 $z$，无需计算逆矩阵。复用 `distributed_amplitudes.cpp` 的分发，分别记录 $X$、$Y$ 对应的电子下标、$Q$、规范和单位。回归检查 $\|H_Qz-z\Omega\|$、$\|z^\dagger Jz-I\|$、$Q\leftrightarrow -Q$ 和 $Q=0$ 的旧解。
5. 另一种交叉检验可令 $\widetilde A=\operatorname{diag}(A_Q,A_{-Q})$、$\widetilde B=\left(\begin{smallmatrix}0&B_Q\\B_{-Q}&0\end{smallmatrix}\right)$。此时 $\widetilde B$ 对称，可将合并后的问题交给原有 $4N$ 阶实算法。简并的正频本征矢可能混合两种动量，需要在简并子空间内对动量投影算符再对角化。

## 从速度规范光谱到有限动量响应

### 算符与规范

`src/bse/spectrum.cpp` 中 `prepare_fine_velocity_mo` 及 `write_velocity_gauge_outputs` 使用同一个 $k$ 上的速度矩阵。即使将速度插到更密的 $k$ 网格，也得不到跨 $k$ 的密度矩阵元。纵向探测给定物理动量 $\mathbf K=\mathbf Q+\mathbf G$。这里粗体表示含 $2\pi$ 的物理倒空间矢量。令

$$
F_p^G(Q)=\langle v,k|e^{-i(\mathbf Q+\mathbf G)\cdot\mathbf r}|c,k+Q\rangle .
$$

可以从实空间 Bloch 函数作网格积分，也可以先在 AO 基中计算跨动量的平面波矩阵元，再左右乘 $C_v^\dagger(k)$ 与 $C_c(k+Q)$。若使用周期部分，需包含 $k+Q$ 折回第一布里渊区时的倒格矢相位。若把 $Q$ 改写成 $Q+G_0$，$G$ 必须改成 $G-G_0$ 才表示同一散射实验。

若轨道相位变为 $p_n(k)$，则 $F_p^G(Q)$ 乘 $p_v(k)^*p_c(k+Q)$。读入外部算符时在 `apply_wavefunction_gauge` 之后按两个端点转换。简并子空间的一般酉旋转要同时施加到算符和振幅。对于闭壳层、无自旋轨道耦合的单重态，采用每原胞归一化和上述 $Y$ 的符号约定，

$$
D_{S}^{G}(Q)=\sqrt{\frac{2}{N_k}}\sum_p
\left[F_p^G(Q)X_{pS}(Q)+F_p^{-G}(-Q)^*Y_{pS}(-Q)\right].
$$

TDA 取 $Y=0$。自旋无关密度算符的三重态矩阵元为零。$-Q$ 在这里用未折叠的相反动量表示，若折叠需同步调整 $-G$。这个算符描述纵向电荷响应。若研究有限波矢的横向光场，另需构造相应电流算符及非局域势贡献。

### 响应、输出和测试

取 $\hbar=1$，原胞体积为 $\mathcal V$，$\eta>0$。采用上述 $D$ 的归一化时，不再额外除以 $N_k$。含正负频两支的推迟响应为

$$
\chi_{GG'}(Q,\omega)=\frac1{\mathcal V}\sum_S
\left[
\frac{D_S^G(Q)D_S^{G'}(Q)^*}{\omega-\Omega_{S,Q}+i\eta}
-\frac{D_S^{-G}(-Q)^*D_S^{-G'}(-Q)}{\omega+\Omega_{S,-Q}+i\eta}
\right].
$$

先明确核中是否保留宏观库仑头。对于包含完整纵向 Hartree 项的可约响应，$\epsilon^{-1}=I+v\chi$，常用损失函数为 $-\operatorname{Im}\epsilon^{-1}_{00}$，宏观介电函数为 $1/\epsilon^{-1}_{00}$。去掉宏观头得到的修正极化率需按相应 Dyson 方程恢复。截断库仑、二维归一化与真正的三维体材料极限需分别标明。$Q=0,G=0$ 的密度算符给出正交重叠，光学极限需要先取小 $Q$ 的领先阶，再结合相应的库仑因子。

- 新增独立的密度算符输入，标明 $Q,G$、网格、轨道规范、归一化和带窗口。在本地跃迁区间计算复振幅，再按同一激子和 $G$ 做 MPI 归约，最后才取模平方。支持保存振幅的路径和直接使用块循环本征矢的路径。
- 对 `spectrum_only` 重启核对元数据，避免误读垂直速度文件。单独输出跃迁密度、动态结构因子或损失函数，注明 $\eta$ 和单位。屏蔽计算自身若启用解析头翼，仍可能需要 SCF 速度输入。
- 先验证关闭相互作用时的独立粒子谱，再验证相位不变性、简并子空间总强度、实空间积分与 AO 收缩一致性，以及适用时的时间反演和小 $Q$ 极限。用显式超胞折叠对照所有动量扇区的能量和跃迁密度。

## 可运行的回归

~~~sh
ctest --test-dir build -R 'finite_q|LibBSE_parameter|LibBSE_bse_files' --output-on-failure
~~~

`test_finite_q.cpp` 在乱序、移位的四点网格上用独立复数轨道乘积逐元素核对四个矩阵，包含 $Q=0,\pm1/4,1/2,5/4$ 和两点到四点的边界插值，覆盖 1、2、4 个 MPI 进程。`LibBSE_real_Si222_finite_q` 在无光学速度文件时检查 $Q=(1/2,0,0)$ 的单重态、三重态和 IPA，比较分布式矩阵、ELPA 与直接对角化，并验证未生成垂直光谱。
