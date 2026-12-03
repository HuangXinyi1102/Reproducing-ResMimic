# 本地项目迁移

本地来源：`/home/ys/桌面/ResMimic`

目标：`oneg-server-001@192.168.112.240:22` 的 `/home/oneg-server-001/projects/ResMimic`。

在本机普通终端执行：

```bash
bash /home/ys/桌面/ResMimic/operations/migrate_20261130/transfer.sh
```

脚本复制当前工作目录中的实际代码（包括未提交的修改）、Git 历史、机器人和物体资源、参考动作、基座策略、全部本地训练输出，以及 `thirdparty/isaacgym`。约需 6 GiB，准确大小可运行同一命令加 `--dry-run` 查看；该预览只检查本地。

Python 环境、安装缓存及本机的环境完成标记不随项目复制。服务器需要单独建立环境，不能直接使用本地环境的绝对路径。`local_environment.txt` 仅记录本地版本，不是经过验证的服务器安装方案；本地为 Python 3.8.20、PyTorch 2.4.1+cu121、CUDA runtime 12.1。

脚本在独立临时目录传输，使用校验和逐文件核对后才重命名为目标目录；目标已存在时停止。训练目录中的绝对符号链接会复制其实际内容，避免在服务器上指回旧的本地路径。不会覆盖已有项目、安装依赖或启动训练。传输失败时，服务器的临时目录保留以便排查。

已发现的主要本地训练成果：

| 任务 | 实验目录 | 最大 checkpoint 文件编号 |
| --- | --- | ---: |
| suitcase | `resmimic_suitcase/suitcase_gpu5_optimized_20261120` | 43500 |
| carry | `resmimic_carry/carry_box_gpu3_20261125` | 39000 |
| squat | `resmimic_squat/squat_4080_resume_20261129_154636` | 34999 |

这些编号来自文件名，并不代表成功率或模型质量。`inventory.json` 记录了全部本地实验的检查点数量和文件大小，`local_changes.patch` 保存了准备迁移时已跟踪文件的修改。复制不会修改这些训练文件。

当前执行环境的 SSH 连接返回 `socket: Operation not permitted`，尚未向服务器传输。实验室另一份项目的独有训练结果尚未核对或补充；复制本地项目不能替代这一核对。
