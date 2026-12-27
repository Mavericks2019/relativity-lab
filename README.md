# 过去光锥与运动三角网格

[研究报告与选刊建议（PDF）](output/pdf/lightcone-study.pdf) · [论文提纲与复现说明](research.md) · [Related Works LaTeX draft](related_works.tex) · [旋转实验汇总](rotation-summary.csv) · [独立 CPU 验证](rotation-validation.csv)

[六点推导 LaTeX](six_point_derivation.tex) · [已编译 PDF](output/pdf/six_point_derivation.pdf) · [六点动画](paper_figures/six_point_explainer.gif)

**在同一接收时刻，逐点求发光事件再取最近的可见面，与主光线追踪有相同的几何目标。** 只算三个顶点再画直边三角形，边界和内部插值通常都会偏离真值。这个实验用五种运动模型比较原顶点、硬件细分、曲边求交和 BVH 主光线追踪。所有主要几何计算在 GLSL 着色器中完成。

[1080p 对比](motion-benchmark.csv) · [4K 对比](motion-benchmark-4k.csv) · [多时刻对比](motion-sweep.csv) · [整窗播放帧率](motion-fps.txt) · [加速和旋转推导](motion-notes.md)

![平移加旋转下的同帧对比。左边是曲边光栅，中间是光追，右边为计时与几何误差。](motion-viewer.png)

## 交互实验

[打开项目主页](https://mavericks2019.github.io/relativity-lab/) · [直接进入匀加速](https://mavericks2019.github.io/relativity-lab/#coordinate) · [桌面版同帧对比](figures/coordinate_hull.png)

也可以直接打开本地 `index.html`。五个标签对应匀速平移、直线匀加速、恒定固有加速、定轴旋转和平移加旋转。网页用内置三角形逐点求发光事件，绘出采样网格，支持拖动、缩放和导出 PNG。屏幕投影以 480 × 480 画面为坐标基准。三维时空视图保留 $x,y,t$，省略深度 $z$，可拖动旋转。网页显示的面积比例按完整几何投影计算，未加像素余量。逐像素求交、深度测试和 GPU 计时在桌面版运行。

在「匀加速」中，点图层可以分别查看两张快照、实际曲边和候选区域。默认直接求三角形到观察者的最近点和最远顶点与过去光锥的接触时刻，再用两张极限快照的六点凸包做候选区域。网页中的「包围球对照」和桌面版的「包围球 · 六点」保留作保守回退与消融基线，「原包围矩形」用于比较候选面积。切到三维时空图可以查看两种发光时段和顶点世界线。滑块表示相对接收时刻，图中快照与发光事件的时间以所选接收事件为零点。

### 当前默认候选区：直接三角形收紧

现在匀加速模式默认采用「直接三角形 · 六点凸包」。它先对每个三角面直接求两个光程根，而不是用包围球半径代替三角形的几何范围。设从接收事件回溯的光程为 `s`，同一 `s` 时刻的三角形为 `Δ(s)`，定义

$$
d_{\min}(s)=\min_{p\in\Delta(s)}\|p\|,\qquad
d_{\max}(s)=\max_{p\in\Delta(s)}\|p\|.
$$

三角形与过去光锥相交当且仅当

$$
d_{\min}(s)\le s\le d_{\max}(s).
$$

程序在 GPU 上对 `d_min(s)=s` 和 `d_max(s)=s` 做二分。最近点按标准三角形 Voronoi 区域判断，可能位于顶点、边或面内部。最远点一定是三个顶点之一。得到的进入和退出时刻继续生成六点候选凸包，片元阶段仍用原来的解析曲边求交和面内测试。因此候选区更紧，最终几何判定没有改成直边近似。

「包围球 · 六点」和「包围球 · 矩形」仍保留，分别作为较宽的历史基线和最快的候选区对照。它们可以在界面按钮或 `H` 键循环切换。直接三角形收紧目前只对恒定坐标加速提供正式保证。旋转、平移加旋转的轨迹会弯曲，需要时间分段或额外弧矢余量，不能直接套用两个端点三角形的保证。

桌面版可以这样启动默认方案并同帧比较三种候选区：

```powershell
.\\.venv\\Scripts\\python.exe viewer.py dense --motion coordinate --bounds triangle --compare
```

批量测量可以运行：

```powershell
.\\.venv\\Scripts\\python.exe benchmark.py --motions coordinate --include-bounds --scenes triangle cube sphere knot dense --levels 4 --output output/triangle-window-benchmark.csv
```

RTX 4070 的一次 1920 × 1080 测量见 [直接三角形窗口基准](output/triangle-window-benchmark.csv)。在这组样本中，三角形、立方体、球面、三叶结和高密度结的直接方案分别为 0.1516、0.5420、0.8632、1.0596 和 2.1286 ms，均与 BVH 光追覆盖一致。数值会随显卡、驱动、分辨率和网格改变。

五种运动模式的完整对比见 [all-motion-benchmark-summary.md](output/all-motion-benchmark-summary.md) 和 [原始 CSV](output/all-motion-benchmark-full.csv)。它覆盖匀速平移、恒定坐标加速、恒定固有加速、定轴旋转和平移加旋转，并同时记录原顶点、4 段硬件细分、解析曲边和 BVH 光追。直接三角形和包围球六点只在恒定坐标加速中启用。

### 通用线性插值误差界

新增的「插值误差界」路径适用于所有动态模式。对一个共同的发光时间窗 $[u_0,u_1]$，它取两个端点快照，并使用

$$
\varepsilon=\frac{M(u_1-u_0)^2}{8},
\qquad
M\ge\max\left\|\frac{\partial^2\mathbf p}{\partial u^2}\right\|
$$

作为线性插值误差上界。每个端点顶点周围的立方体包含这个误差球，投影后形成保守候选矩形，片元阶段仍然使用解析曲边求交。恒定坐标加速取 $M=|a|$，旋转取 $M=\omega^2r_{\perp,\max}$，固有加速使用整个面片的加速度上界，平移加旋转额外使用保守的 boost 放大因子。这个方法覆盖范围通用，候选矩形通常比专门的六点或旋转圆弧包围更宽，因此速度主要取决于运动模式和网格。

桌面版中可以点击「插值误差界」或按 `I` 切换。示例截图见 [插值误差界界面](output/interp-bound.png)。完整测量见 [插值误差界基准汇总](output/interpolation-bound-summary.md) 和 [原始 CSV](output/interpolation-bound-benchmark.csv)。在五个网格的中位数上，匀速、恒定坐标加速、恒定固有加速、定轴旋转和平移加旋转分别为 0.0604、0.9536、1.4840、0.2970 和 0.3628 ms。所有测试帧的覆盖 XOR 均为 0。

这里的实现用轴对齐误差立方体生成投影矩形，属于保守工程实现。平移加旋转中的 boost 使用 $\gamma^2$ 余量，已在测试样本中验证覆盖，但尚未给出一般透视投影下的严格 Lipschitz 证明。任意变形体还需要增加固定时刻面内插值误差的上界。

重新测量可以运行：

```powershell
.\\.venv\\Scripts\\python.exe benchmark.py --motions all --include-bounds --include-interp --scenes triangle cube sphere knot dense --levels 4 --samples 21 --batch 4 --output output/interpolation-bound-benchmark.csv
```

[为什么要填满两个三角形之间的区域](figures/acceleration_six_points.png) · [两个相邻像素的内外判断](figures/acceleration_inside_test.png)

## 三维时空图

[可旋转的三维图](past_light_cone_3d.html)、[高清静态图](figures/past_light_cone_3d.png) 和 [矢量图](figures/past_light_cone_3d.pdf) 展示了过去光锥、三条顶点世界线、$t=0$ 的测量三角形、$T^-$ 直边三角形、$T^+$ 切平面支撑三角形，以及真实的曲面交线。

图中保留 $x,z,t$ 三个坐标并压缩 $y$ 坐标。示例三角形位于 $y=0$ 平面，所以这个示例中的压缩不会改变绘制的几何关系。拖动 HTML 图可以旋转视角，滚轮可以缩放，右上角相机按钮可以保存截图。重新生成图件可以运行

```powershell
.\.venv\Scripts\python.exe visualize_past_light_cone_3d.py
```

### 直线加速的物理图

[可旋转的直线加速时空图](coordinate_acceleration_spacetime.html)、[高清静态图](figures/coordinate_acceleration_spacetime.png) 和 [矢量图](figures/coordinate_acceleration_spacetime.pdf) 使用同一个原始三角形，展示 $t=0$、$t=-2$、$t=-4$ 的同步物理快照、三个顶点的抛物线世界线、过去光锥，以及逐点求交得到的真实曲边。

图中采用恒定坐标加速度模型

$$
\mathbf p(\lambda,t)=\mathbf B(\lambda)+\tfrac12 a t^2\mathbf e_x,
\qquad a=0.12,
$$

并选择 $t=0$ 时观察者接收光线。每个材料点的发光时刻由

$$
\left\|\mathbf B(\lambda)+\tfrac12 a t^2\mathbf e_x\right\|=-t
$$

求得。这个模型适合有限的亚光速时间段，长时间外推会使速度超过光速。重新生成图件可以运行

```powershell
python visualize_coordinate_acceleration.py
```

## 直边包围盒的具体反例

[交互式反例网页](curved_edge_counterexample.html)、[高清图](figures/curved_edge_outside_bbox.png) 和 [矢量图](figures/curved_edge_outside_bbox.pdf) 展示了真实曲边越过 $T^-$ 直边三角形的轴对齐包围盒。

取 $\boldsymbol\beta=(0.8,0,0)$，并令 $B_1=(0.8,-25/36,1)$、$B_2=(0.8,25/36,1)$、$B_3=(0,0,1)$。这个材料三角形接近等腰形状。$B_1B_2$ 的两个端点投影都满足 $u=P_x/P_z=-5/27$，中点的真实光锥交点却满足 $u=0$。因此直边三角形包围盒的右边界是 $u=-5/27$，真实曲边向外越过 $5/27$。在焦距 162 像素时，这个越界正好是 30 像素。

```powershell
.\.venv\Scripts\python.exe curved_edge_counterexample.py
```

## 运行

Windows 双击 `run.bat`。需要 Python 3.11 和支持 OpenGL 4.5 的显卡驱动。启动器优先使用本目录的 `.venv`，缺少环境或依赖时会在这里创建和安装。无需启动项目的 Web 服务。

**快速体验**　选立方体，按 `7`，再依次按 `1`、`2`、`3`。留意左图的弯边和面内网格变化。按 `B` 可在同一帧查看所有算法的耗时和误差。选「高密度结」能看到面数如何改变性能排序。

| 键 | 运动 | 默认参数 | 物理含义 |
|---|---|---|---|
| `4` | 匀速平移 `linear` | $\beta=0.85$ | 沿运动方向做洛伦兹长度收缩。可选横向和从 $+X$ 向 $+Z$ 偏转 ±30°。 |
| `5` | 恒定坐标加速 `coordinate` | $a=0.15$ | 有限亚光速时段内各点沿 X 轴同加速度平移。相机系形状不变，通常不满足 Born 刚性。 |
| `6` | 恒定固有加速 `proper` | $a=0.40$ | 中心的固有加速度恒定。不同位置的固有加速度为 $a/(1+a q_x)$，保持无旋转 Born 刚性。 |
| `7` | 定轴匀速旋转 `spin` | $\omega=0.50$ | 默认为绕 Y 轴匀速转动，也可选 X、Z。假定已处于稳态，无起转过程。 |
| `8` | 平移加旋转 `combined` | $\beta_x=0.60,\ \omega=0.50$ | 在与转轴一起平移的惯性系定义旋转，用洛伦兹变换与相机系联系。 |

- 用鼠标点选运动模型，拖动滑块或按左右键改变有符号参数。`0` 归零主参数。组合模式里它只停转，`Shift + ←/→` 调平移速度，`Shift + 0` 停平移。参数上限随网格和转轴变化。变更参数会切换到相应的新轨迹。
- 空格播放或暂停，`[` 和 `]` 或模型选择旁的 ±0.1 按钮调整接收时刻，`R` 暂停在 $t=0$。两种加速默认从 $t=0.60$ 开始，其余从 $t=0$ 开始。纯旋转可连续转过整圈，其余在 $[-2.5,2.5]$ 循环。`G` 切换表面网格，Esc 退出。
- 左侧 `1` 为原顶点、`2` 为硬件细分、`3` 为曲边求交。按 `−` 或 `+` 调细分，面数越多，可选上限越低。中间始终为同一帧的 GPU 光追。右侧误差图中粉色代表仅光栅覆盖，青色代表仅光追覆盖。两者都命中时，深蓝到黄色表示材料坐标偏差由 $10^{-5}$ 增至 $10^{-1}$，采用对数刻度。
- 按 `5` 选择恒定坐标加速。非零加速度下，曲边求交默认使用「直接三角形 · 六点凸包」。它用实际三角形的最近距离和最远顶点距离确定发光时间窗，再取窗内位移的两个极限三角形。按 `H` 或点击按钮可以切换「包围球 · 六点」和「包围球 · 矩形」作为对照。按 `B` 同帧测量时会同时列出三条路径。加速度为零时两张快照重合，程序复用静止路径。
- `T` 切换左、中两栏的 GPU 计时。播放时每隔约半秒采三帧取中位数。`B` 暂停并在右栏测量各算法，预热后每种取 7 批，每批 3 次。表中覆盖差为两个命中掩码的异或像素数，位置差是共同命中点的材料坐标距离的第 99 百分位。调整参数后重测，再按 `B` 返回误差图。播放时窗口标题显示整窗 FPS。
- 也可以把 OBJ 拖到 `run.bat`。支持三角面、凸多边形扇形拆分和负索引，忽略材质，包围盒居中并等比缩放最长边到 2.8。

## 五种运动的实测对比

![立方体在五种运动下的逐顶点近似和曲边求交，像素差异按 1920×1080 完整图计算](motion-comparison.png)

下表为原矩形候选算法的历史数据，使用高密度三叶结（49,152 面）与各模式的默认参数。硬件为 RTX 4070、驱动 610.88、OpenGL 4.5。前四列为单独一幅 1920×1080 画面的 GPU 几何耗时（毫秒），最后一列为同时播放曲边光栅、BVH 光追和误差图的整窗实测帧率。

| 运动 | 原顶点 | 细分 4 段 | 曲边求交 | BVH 光追 | 整窗 FPS |
|---|---:|---:|---:|---:|---:|
| 匀速平移 | 0.0371 | 0.1098 | 0.1114 | 0.6019 | 120.0 |
| 恒定坐标加速 | 0.0428 | 0.1149 | 3.1140 | 3.3541 | 119.4 |
| 恒定固有加速 | 0.0433 | 0.1144 | 4.6607 | 4.6784 | 93.3 |
| 定轴匀速旋转 | 0.0433 | 0.1160 | 0.4101 | 2.0096 | 120.0 |
| 平移加旋转 | 0.0379 | 0.1101 | 0.6316 | 1.6522 | 120.0 |

几何计时使用 `GL_TIME_ELAPSED`，含清屏和几何缓冲写入，不含建树、读回、配色和窗口。各方法轮换顺序，预热 5 批，1080p 测 21 批 × 4 次，4K 测 9 批 × 3 次，报告每批平均耗时的中位数。光追用 GLSL 遍历 BVH，未用 RT Core。整窗测试为 3456×1998、每栏 1080×1080，预热 1 秒后播放 5 秒，含 GPU 同步、交换缓冲和 120 FPS 限帧。整窗帧率与单个几何耗时不能直接互换。

- **速度取决于网格和分辨率。** 1080p 高密度结默认帧的纯旋转和组合模式下，光追分别耗费曲边法的 4.90 倍和 2.62 倍。两种加速的耗时接近。换成 12 面立方体的恒定固有加速，光追为 0.5655 ms，曲边为 1.0993 ms。4K 高密度结的两种加速也都是光追更快。
- **精度取决于轮廓和面内位置。** 1080p 的四个模型 × 五种运动中，曲边与光追的覆盖差全为零，共同命中位置差 P99 最高约 $3.15\times10^{-6}$，个别像素的最大偏差约 0.00025。4K 的十组里每幅最多相差 2 个覆盖像素。另测 960×540 下两个模型、五种运动各五个时刻，50 幅的覆盖均一致。这些结果仅适用于所测样本。
- **细分有时是实用的近似。** 1080p 旋转立方体的原顶点、每边 8 段、每边 32 段、曲边求交分别与光追相差 122,003、2,797、152、0 个覆盖像素。对本身已经很密的三叶结，旋转时每边 4 段只差 2 个覆盖像素，仍可能有少量像素选错遮挡层。

## 旋转专项实验

[固定几何形状、仅改变三角面数的对照](research.md)包含 7 档立方体和 2 档三叶结，每档 9 个角度。按同一角度的 BVH 耗时除以曲边耗时，再跨角度取中位数，12 面立方体为 0.96 倍，49,152 面立方体为 2.90 倍，同面数三叶结为 5.08 倍。删除逐面光程区间收紧步骤后，192 面立方体的候选样本数中位倍率为 4.20，几何耗时中位倍率为 5.08。后者是同一算法的消融实验，与三叶结的光追对比是两项独立测量。

当前版本保留极值点处函数值的符号，按局部导数换算容差，减少近切触的误报和相邻根合并。13 项单元测试和独立的三组低分辨率 CPU 穷举验证通过。原始数据见 [81 帧实测](rotation-study.csv) 和 [CPU 复核](rotation-validation.csv)。

## 加速与旋转的实现

采用针孔相机，瞬时曝光，光速 $c=1$。相机静止在原点，朝 $+Z$，上方为 $+Y$。单个不透明双面网格，无变形、阴影、反射、多普勒变色或亮度变换。网格线和面色仅帮助观察几何。

界面显示相对接收时刻 $t$，实际接收时刻 $T=D+t$，$D=4.6$。沿单位视线 $\mathbf d$ 回溯光程 $s$，发光时刻为 $u=T-s$，位置为 $s\mathbf d$。$u=0$ 时模型中心在 $(0,0,D)$，两种加速模式在这一刻瞬时静止。设 $\mathbf q$ 为原始材料坐标。

1. [顶点与细分](shaders/motion.glsl)把材料点沿世界线推进，求 $|\mathbf p(\mathbf q,T-s)|=s$。坐标加速沿 X 位移为 $a u^2/2$，Born 模型的 X 坐标为 $(\sqrt{(1+a q_x)^2+(au)^2}-1)/a$，旋转使用 $R(\omega u)\mathbf q$。在亚光速区间，固定材料点的解唯一。固有加速使用解析式，另两种使用带二分保护的牛顿迭代。
2. [曲边光栅](shaders/dynamic.geom)在恒定坐标加速下直接计算三角形到观察者的最近距离和最远顶点距离，用二分求出进入与离开过去光锥的两个接触时刻，再把两张极限快照的六个顶点投影成候选凸包。包围球时间窗和原矩形仍可选作保守回退与基线。固有加速沿用扫过的包围盒，旋转用圆弧两端与切线交点，投影为保守矩形。长弧分段只用于包围，不改变原始网格。组合模式先把接收事件和视线变到平移共动系，投影时还要对逆变换里的光程做上下界估计。
3. [逐片元求交](shaders/intersect.glsl)反求视线上的材料点，代回原三角形平面方程。两种加速都能化为至多二次的方程，关键步骤用双精度，并检验平方前的分支。旋转属于超越方程，使用导数界、区间排除和带保护的数值求根。固定像素可能有多个交点，取通过面内测试且最近的解，写入深度。
4. [BVH 主光线追踪](shaders/dynamic_ray.frag)在静态材料坐标树里遍历弯曲的逆向光路。加速用二次函数的极值剔除节点，旋转用分段弦及其偏差上界。两条动态路径的候选筛选和最近点选择不同，共用单三角形求交代码。它们的吻合不能单独证明物理模型正确。[独立测试](test_dynamic.py)另外用双精度重建发光事件、验证定深平面像素掩码、零速极限与侧对相机的共面退化情形。

旋转求解使用单精度和有限迭代。极近的重根、切触、共享边和深度几乎相等的重叠面存在数值敏感性。整条光线与面始终共面的连续交集按无离散命中处理。稳态旋转不模拟材料应力或从静止加速到旋转的过程。

### 恒定坐标加速的两张快照

直接方法先在同一光程 $s$ 上计算当前三角形的最近距离 $d_{\min}(s)$ 和最远顶点距离 $d_{\max}(s)$。三角形与过去光锥相交的充要条件是 $d_{\min}(s)\le s\le d_{\max}(s)$。二分得到两个接触光程后，把它们换算为发光时间区间。沿 X 轴的位移 $a u^2/2$ 在这个区间内的极值只出现在区间端点或 $u=0$，所以同一个材料点的所有中间位置都在线段的两个极限位置之间，整片扫过的区域落在两张快照的六点凸包内。每个快照的三个顶点处于同一时刻，但两张快照不一定取自发光时间区间的两个端点。这个保证针对空间位置和正深度透视投影，不适用于把时间当作坐标的三维时空凸包。包围球时间窗仍作为更宽的回退和基线。

几何着色器利用沿 X 轴平移保持投影纵坐标不变这一点，按纵坐标排序三段水平线，在中间一行补上两端连线的范围，再把外侧边界各放宽四分之一像素。穿过近裁剪面或纵向跨度为零时回退到原矩形路径。两条路径使用相同的逐像素求交和面内判断。运行以下命令可对照同一帧，也可以用 Node.js 验证网页几何。

```powershell
.\.venv\Scripts\python.exe viewer.py dense --motion coordinate --bounds triangle --compare
.\.venv\Scripts\python.exe benchmark.py --motions coordinate --include-bounds --scenes triangle dense --levels 4 --output output/triangle-window.csv
node --test web/physics.test.js
```

## 匀速平移的推导

[12 秒匀速对照](motion.mp4) · [原始 1080p 数据](benchmark.csv) · [原始 4K 数据](benchmark_4k.csv)

![立方体横移的 GPU 渲染与误差](comparison.png)

下面单独讨论匀速情形。用接收事件作为时空原点，沿用初版记号 $T$ 表示界面上的相对接收时刻。

设 $\boldsymbol\beta=\mathbf v/c$，$k=1-|\boldsymbol\beta|^2>0$。输入顶点 $\mathbf q$ 位于物体固有系，轴方向已对齐。先将它换算到相机系接收时刻的同时位置 $\mathbf B$，其中 $\mathbf C$ 是该时刻物体中心。

$$
L=I-\frac{\boldsymbol\beta\boldsymbol\beta^\mathsf T}{1+\sqrt{k}},\qquad
\mathbf B=\mathbf C+L\mathbf q.
$$

这个变换仅把沿运动方向的长度缩短为原来的 $\sqrt{k}$。如果网格本来就是相机系同时位置，应跳过这一步。为了让各速度下的物体在测试帧都居中，程序设 $\mathbf C(T)=(0,0,D)+\boldsymbol\beta(D+T)$，$D=4.6$。因此 $T=0$ 收到的中心光子来自 $(0,0,D)$。固定的是发光位置，各速度下接收时刻的中心位置不同。

### 从网格到光锥

回溯 $s\ge 0$ 个时间单位，发光点 $\mathbf P$ 应满足

$$
\mathbf P=\mathbf B-\boldsymbol\beta s,\qquad |\mathbf P|=s .
$$

记 $h=\boldsymbol\beta\cdot\mathbf B$，$F=\sqrt{h^2+k|\mathbf B|^2}$，则

$$
s=\frac{F-h}{k}.
$$

当 $h\ge 0$ 且 $\mathbf B\ne0$ 时用等价式 $|\mathbf B|^2/(F+h)$ 避免浮点相消。每个材料点对应一个过去光锥事件 $(-s,\mathbf P)$，但 $s$ 对 $\mathbf B$ 通常不是线性的。

**反例**　取 $\boldsymbol\beta=(0.8,0,0)$，同时位置为 $(0.8,y,1)$ 的一条边，端点 $y=\pm25/36$。两端的投影 $P_x/P_z$ 都是 $-5/27$，中点却是 $0$。焦距 162 像素时，连接两端会偏离中点 30 像素。`test_render.py` 用渲染结果验证了这一点。

- [原顶点](shaders/vertex.vert)直接计算 $\mathbf P$，交给硬件做投影、直边光栅和深度测试。
- [硬件细分](shaders/tess.tese)在固有系先插值 $\mathbf q$，然后每个新顶点独立求 $\mathbf P$。若先求出三个 $\mathbf P$ 再做线性细分，原来的弯曲误差会保留下来。

### 从像素到网格

单位视线为 $\mathbf d$ 时有 $\mathbf P=s\mathbf d$。代回上式可得

$$
\mathbf B=s(\mathbf d+\boldsymbol\beta),\qquad
\mathbf q=-L^{-1}\mathbf C+sL^{-1}(\mathbf d+\boldsymbol\beta).
$$

由此得到 [GPU 光追基准](shaders/ray.frag)。对每个像素，在固有系沿上式的直线遍历静态 BVH，取最近的双面三角形命中。方向不归一化，以使参数 $s$ 仍为相机系光程。最近的 $s$ 也就是该像素最近的 $P_z=s d_z$。这是 GLSL 软件 BVH 主光线实现，未使用 RT Core。

### 按三角形做解析曲边光栅

这一版先按面画出保守矩形，再在矩形内逐片元算真实曲边。它保留了逐三角形提交和硬件深度测试，同时在候选像素上执行解析求交。

1. [顶点着色器](shaders/curved.vert)计算三个发光点。在同时位置的三角形重心 $M$ 处取 $g=\nabla s(M)=P(M)/F(M)$。$s$ 是一个范数减去线性函数后除以正数，因而凸且正齐次。对 $B=\sum_i\lambda_i B_i$，有 $g\cdot B\le s(B)\le\sum_i\lambda_i s(B_i)$。于是实际曲面落在六点 $B_i-\boldsymbol\beta s(B_i)$ 和 $B_i-\boldsymbol\beta(g\cdot B_i)$ 的凸包内。用这六点投影取包围盒。跨过近裁剪面时退回全屏候选范围，以防漏画。
2. [片元着色器](shaders/curved.frag)用固有系观察点和每条边定义三个平面，测试 $L^{-1}(\mathbf d+\boldsymbol\beta)$ 是否落在三个内侧半空间。由于单位视线随像素坐标非线性变化，这里的边界可以弯曲。通过后解析求平面交点，写入固有位置、面号和发光深度。它无需遍历 BVH，也无需生成大量小三角形。

## 初版匀速平移实测

平台为 i5-14600KF、RTX 4070、驱动 610.88、OpenGL 4.5。下表是 1920×1080、横向 0.85c、竖直视场角 48°、每像素中心单采样的立方体。覆盖差异是命中掩码异或像素数，位置差是共同命中处固有系坐标欧氏距离的第 99 百分位。立方体边长为 2.1。

| 方法 | GPU 中位耗时 (ms) | 覆盖差异 (像素) | 位置差 P99 |
|---|---:|---:|---:|
| 仅原顶点 | 0.0232 | 24,576 | 0.242 |
| 每边 8 段 | 0.0271 | 396 | 0.00560 |
| 每边 32 段 | 0.0370 | 31 | 0.000357 |
| 每边 64 段 | 0.0445 | 5 | 0.0000971 |
| 解析曲边 | 0.0614 | 0 | 0.00000238 |
| 光追基准 | 0.1356 | — | — |

同一帧下，1080p 的五种网格在曲边光栅与光追之间都没有覆盖差异。4K 下立方体、三叶结、高密度结各有 1、2、2 个覆盖像素不同。三叶结另有一个共同命中像素选中了不同的遮挡层，固有位置差约 1.0。以相机系双精度重算这六个像素，三处支持光追，三处支持曲边，包括该遮挡层像素。浮点边界判定和深度精度使两条路径无法保证逐位相同。

GPU 时间用 `GL_TIME_ELAPSED` 测量，包括清屏、求交或变换、可见性和几何缓冲写入。每方法预热 5 批后交错测 31 批，每批连续绘制 8 次，取批均值的中位数。不含建 BVH、读回、配色、窗口和显示。当前场景中曲边光栅快于这个光追实现。大量重叠的包围盒、穿过近裁剪面的面片或硬件加速光追都可能改变结果。

完整窗口另测。3456×1831 窗口内三个 1080×1080 面板同步显示高密度结（49,152 面）的曲边光栅、光追和误差。预热 1 秒后播放 10 秒，含交换缓冲、逐帧 GPU 同步和限帧等待，平均 **120.0 FPS**，帧间隔 P95 为 **8.73 ms**，限帧等待前的处理时间 P95 为 **3.39 ms**。120 是设置的上限。计时衡量应用完成帧的速度，不测量显示器实际扫描输出。场景切换时的一次性网格和 BVH 构建不计入播放。

## 复测

在本目录打开 PowerShell，首次运行可先双击 `run.bat` 准备环境。

```powershell
.\.venv\Scripts\python.exe viewer.py --motion combined --compare
.\.venv\Scripts\python.exe viewer.py cube --motion spin --axis y --value -0.5 --play
.\.venv\Scripts\python.exe benchmark.py --motions all --scenes cube sphere knot dense --levels 4 8 32 --samples 21 --batch 4 --output motion-benchmark.csv
.\.venv\Scripts\python.exe benchmark.py --motions all --width 3840 --height 2160 --scenes cube dense --levels 4 --samples 9 --batch 3 --output motion-benchmark-4k.csv
.\.venv\Scripts\python.exe benchmark.py --motions all --width 960 --height 540 --scenes cube dense --levels 4 --times -2.5 -1.25 0 1.25 2.5 --samples 5 --batch 2 --output motion-sweep.csv
foreach ($mode in 'linear','coordinate','proper','spin','combined') {
    .\.venv\Scripts\python.exe viewer.py dense --motion $mode --play --panel 1080 --measure 5
}
.\.venv\Scripts\python.exe figure.py --motions
```

以下命令运行全套单元测试并复现初版匀速实验。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe benchmark.py
.\.venv\Scripts\python.exe benchmark.py --width 3840 --height 2160 --scenes cube knot dense --output benchmark_4k.csv
.\.venv\Scripts\python.exe viewer.py dense --play --panel 1080 --measure 10
.\.venv\Scripts\python.exe figure.py
```

窗口会根据显示器尺寸缩小。可加 `--fps 0` 取消帧率上限。`benchmark.py` 也接受 `--scenes model.obj`、`--speed -0.9` 和 `--angle 30`。测试覆盖静止、弯边、细分收敛、遮挡、近裁剪、多轴高速和独立的 NumPy 双精度光追校验。要重新编码可选的无声视频，先在本地环境安装 `imageio-ffmpeg`，再运行 `movie.py`。视频中的覆盖差异按每个 480×480 面板逐帧计算，与 1080p 截图的分辨率不同。

