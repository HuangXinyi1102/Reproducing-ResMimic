# 办公室服务器续训 carry

在本机普通终端执行以下命令。只补传本目录的少量脚本，复用已上传的项目，不再同步本地 squat：

```bash
bash /home/ys/桌面/ResMimic/operations/carry_resume_20261130/deploy_and_start.sh
```

如果提示已有环境准备任务运行，先只读检查现有进程和安装进度：

```bash
bash /home/ys/桌面/ResMimic/operations/carry_resume_20261130/deploy_and_start.sh --status
```

状态模式不上传文件、不安装依赖、不启动或停止训练；会列出锁占用、相关进程、已安装包版本及现有日志。锁会随所有持有该锁的进程退出而释放，不能只根据锁文件是否存在判断安装是否结束。

发现相关进程时，状态模式会观察 8 秒内的 CPU 和读写增量。一次没有增量不能证明卡住，也可能处于网络等待。新版环境准备脚本会将全部安装输出和阶段标记追加到 `operations/carry_office_state/prepare.log`，在下次启动该准备脚本时生效；已经运行的旧进程不会自动补出此前的日志。

脚本会连接 `oneg-server-001@192.168.112.240:22`。如果项目尚在先前的 `ResMimic.incoming-local.1QCvyHzB`，会启用该目录；如果已重命名，则直接使用 `/home/oneg-server-001/projects/ResMimic`。

然后使用服务器已有的 uv 单独创建 `thirdparty/office-rl-motion`，安装 Python 3.8.20、PyTorch 2.4.1/cu121 和 Isaac Gym 及训练依赖。需要服务器能访问 Python 和 PyTorch 下载源。与本地版本不同的 OpenCV 固定为兼容 NumPy 1.x 的 4.11.0.86；OpenCV 不参与策略或优化器状态。

从 `carry_box_gpu3_20261125/model_39000.pt` 恢复模型、优化器、优化器学习率、观测归一化器和训练计数。该文件内部记录下一轮为 39001，目标为原监控页中的 50000，因此继续 10999 轮，最终文件为 `model_49999.pt`。输出到新的 `carry_office_resume_*` 目录，原检查点不覆盖。

先在 CPU 校验网络和检查点，再做 32 个环境、3 轮 PPO 的 GPU 检查；成功后从原始 39000 检查点启动 4096 个环境的正式训练，不把短程检查产生的参数带入正式训练。后台进程使用独立会话及锁，退出 SSH 后继续运行。

续训使用当前项目的训练默认参数，仅将场景切换为已验证的 carry 参考动作、box 和支撑板（3 个 actor）。不会沿用回放脚本放宽的终止条件。原始完整实验配置没有保存在检查点中，无法从文件验证所有历史超参数完全一致；本次实际配置保存为新实验目录中的 `resume_config.json`。随机数状态和物理仿真状态未包含在原检查点内，也无法恢复为中断前的同一条轨迹。

专用 runner 在此入口内恢复 checkpoint 内部计数和自适应学习率，正确记录后续检查点的实际轮次。没有修改共享 runner 或默认任务配置。

资产校验会核对 box URDF、box OBJ 及两个 carry 参考文件的 SHA-256，并检查 URDF 的视觉/碰撞网格都引用 `box.obj`。创建仿真时还会检查已加载物体资产的刚体名为 `box_link`、有碰撞形状且无关节；创建 actor 后检查真实物体质量为 4 kg，场景有机器人、box、支撑板且支撑板上表面高为 0.5123 m。任何一项不符都中止，检查结果写入每次新实验的 `asset_audit.json`。正式训练和短程检查都执行这些校验，只有 CPU 检查不能证明仿真资产已正确加载。

服务器上查看日志：

```bash
tail -f /home/oneg-server-001/projects/ResMimic/operations/carry_office_state/training.log
```

看到 `RESUMED next_iteration=39001` 和 `CARRY_TRAINING_START next_iteration=39001 target=50000` 后，才表示正式续训已进入训练循环。仅打印后台 PID 不能证明已进入训练。

部署命令会等待首轮 PPO 更新，观察到后打印 `CARRY_OFFICE_RUNNING`。如果初始化超过两分钟，会明确报告仍在启动，不把后台 PID 当作训练成功。

安装命令参考：[uv Python 管理](https://docs.astral.sh/uv/concepts/python-versions/)、[PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/)。

## 下载最终模型并在本地回放

办公室最终实验为 `carry_office_resume_20261130_165738`。在本机普通桌面终端执行：

```bash
bash /home/ys/桌面/ResMimic/operations/carry_resume_20261130/download_and_play.sh
```

只下载 `model_49999.pt`、`resume_config.json`、`asset_audit.json`，逐文件与服务器 SHA-256 比对，再在本地相同实验名目录中保留。遇到内容不同的本地同名文件时停止，不覆盖。下载和回放也可以分开：先用 `--download-only`，之后使用 `--play-only`。

回放读取已下载的训练配置，在内存中把办公室绝对路径映射到本机目录。沿用最终训练的未来帧 masking 和终止条件；为了稳定观察，关闭噪声、随机物理参数和外部推力。只创建 1 个环境，以推理模式使用 GMT 基座策略加残差策略，不执行优化器更新。物体仍为经过文件哈希及原生刚体校验的 4 kg box，加支撑板。该回放用于观察动作，不能替代多次随机化条件下的成功率评估。

`Esc` 关闭窗口，`F` 切换自由相机，`V` 切换帧同步。脚本不停止其他训练；GPU 0 剩余显存少于 1536 MiB 时，只保留下载结果，不启动窗口。这个检查不能保证运行过程中一定不会显存不足。

本地回放固定使用 `cuda:0`，启动脚本将 `rl-motion/bin` 加入 PATH，确保能找到环境内已有的 ninja。下载配置中的 `gravity_rand_interval`、`push_interval` 和 `push_end_effector_interval` 是仿真初始化生成的控制步计数；恢复时保留对应的秒数参数，由本地仿真重新计算这些派生值。

单环境回放会把 PhysX 最大 GPU 接触对容量上限设为 `2**18`，缓冲容量倍率上限设为 1，GPU 子场景配置使用默认值 `num_subscenes=0`。在本机，强制设置 `num_subscenes=1` 会使 Isaac Gym 在 `prepare_sim` 阶段崩溃。积分步长、求解器迭代数、接触偏置及 box 资产沿用训练配置。启动日志会打印实际缓冲设置和创建 PhysX 前的剩余显存。

本地策略默认配置可能与训练时版本不同。回放直接读取下载的 `train_cfg.policy` 字典构建网络，不要求本地配置类预先声明其中每个字段，也不创建 PPO 优化器或 teacher。按该检查点的训练布局，先对完整 1764 维观测归一化，再移除历史之后的 7 维物体位姿，将 1757 维输入送给残差 actor；GMT 接收同样移除物体位姿的原始观测。通过严格检查检查点全部网络参数键和尺寸后，才创建物理场景。该适配保持此检查点训练时的输入顺序，避免本地当前版本忽略该字段时把未来帧读错位置。
