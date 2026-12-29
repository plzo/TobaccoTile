# 项目协作说明

## 范围与目录约定
- 本项目根目录为当前 TobaccoTile 目录；修改前阅读本文件及适用的子目录说明。
- 保留已有工作区修改，不自动提交、推送或覆盖未核实的文件。
- 正式源码、必要测试、软件资源和用户文档纳入版本管理；与当前桌面工具无关的实验代码及配置不放在正式工程中。构建缓存、历史产物和发布包统一放在 `local-only/`。
- 代理临时测试、实验与中间记录放在根目录 `.agent-artifacts/`，并由 Git 忽略。

## 发布要求
- 提供无需目标电脑预装 Python 的 Windows 便携版及向导安装版，两类各有独立一键打包脚本。
- 默认安装路径为 `D:\yang.xie\software`；安装版创建快捷方式；便携分发也应支持再次运行新版本分发程序、沿用原安装目录升级。
- 清理未知或历史文件前先核实用途；优先移入 `local-only/` 归档，避免丢失用户数据。
- README 和说明面向软件使用者，构建维护细节保留在本文件；验证结论区分源码检查、自动测试、打包成功和真实运行。

## 项目边界与入口
- 本工程仅交付 CropTobacco 桌面图像裁剪、杂质粘贴和标注工具，不包含独立的素材选样、训练工程生成、训练或评估流程。判断文件是否应保留，以桌面运行／正式测试／资源／打包所需为准，而非“曾属于该仓库”。
- `run.py` 是源码及 PyInstaller 的唯一桌面入口，将 `src/` 加入导入路径，启动 `src/crop_gui.py` → `src/crop_engine.py`。`src/app_info.py` 为名称及版本的唯一来源；`src/label_pb2.py` 是 `.aqlabel` 读写必需的协议定义，不是可删除的实验文件。
- 输入和输出数据目录在界面选择；不依赖 `configs/`、固定实验路径、训练 JSON 模板或 Conda。不要重新引入个人机器的 Python／数据目录作为运行前提；用户指定的默认安装路径与可修改的安装器工具定位不属于固定业务数据依赖。
- GUI 的 Tk 控件只在主线程访问；工作线程通过队列回传日志和结果，用 Event 请求取消。引擎当前顺序处理，不保留无实际效果的线程数参数。
- `assets/app.ico` 为正式原创图标，`scripts/create_icon.py` 是其生成源。`tests/test_engine.py` 使用自建样本与临时目录，不依赖客户数据。
- 已移出的旧批处理及其配置、模板、选样脚本、Conda 和本机编辑器配置只在 `local-only/archive/` 备份；不属于正式版本、运行路径或测试数据，不能因归档仍在磁盘上就重新纳入工程。

## 开发、测试与打包
- Windows x64，Python 3.12（含 Tk），依赖见 `requirements.txt` 和 `requirements-build.txt`；旧式 `src/label_pb2.py` 需要 protobuf 3.20.3，未重新生成协议前不要无约束升级。
- 推荐 `python -m venv local-only/venv`，再用该环境 `python -m pip install -r requirements-build.txt`。编译安装包另外需要 NSIS 3（`makensis.exe`）；脚本查找 PATH 和标准安装路径，也支持 `NSIS_EXE`。
- 源码启动：`python run.py`。测试：`python -m unittest discover -s tests -v`。离线冻结包自检：`CropTobacco.exe --self-test <新建结果目录>`，自检只使用合成图像；失败时非零退出。
- `build_portable.bat` 与 `build_installer.bat` 为独立一键打包入口，均调用 `scripts/build_release.py`，不要求先打另一类包。可用 `PYTHON_EXE` 指定构建解释器；默认优先 `local-only/venv/Scripts/python.exe`，否则 PATH 的 Python。
- 桌面工程没有 YAML 读取需求，不安装 PyYAML；PyInstaller 显式排除 `yaml`，防止开发机的其他依赖使其被间接收集。新增排除项后必须重新运行冻结 EXE 自检，不能仅凭源码 import 列表认定可安全移除。
- 构建中间产物：`local-only/build/<portable|installer>/`；发布产物：`local-only/releases/<版本>/`。便携流程同时输出 ZIP 和 Portable-Setup.exe；安装流程输出 Setup.exe；SHA256SUMS.txt 覆盖该版本全部 EXE/ZIP。
- `packaging/windows.nsi` 共享安装规则：按当前用户安装，不要求管理员；默认 `D:\yang.xie\software\CropTobacco`。安装版通过 HKCU Software/CropTobacco 记忆目录；便携部署通过 `%LOCALAPPDATA%/CropTobacco/portable-location.txt` 记忆目录，不建卸载项或快捷方式。不要将两种方式部署到同一目录。
- 升级覆盖程序文件但不递归清空安装目录；卸载仅清理自身 EXE、`_internal/`、随包文档及快捷方式。用户数据应位于程序目录外。
- 构建依赖与发布程序分开：目标电脑无需 Python/Conda/NSIS。当前包未签名，不声称通过干净机器测试；每次发布单独记录真实验证范围，不能沿用旧发布报告的结论。
