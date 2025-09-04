# **CropTobacco**

一个用于裁剪、拼接和评估图像的 Python 工具，支持标注数据的处理和可视化，适用于烟草相关项目。

---

## **功能简介**

- **图像裁剪与拼接**
  - 根据大图及裁剪配置，将小图拼接成原始图像。
  - 支持根据裁剪的行（`start_row`）信息，重建原始大图。

- **标注数据解析**
  - 支持从标注文件中读取多边形标注信息。
  - 将标注数据映射回原始图像。

- **检测结果评估**
  - 对比 Ground Truth 和预测结果，判断是否正常检出、漏检或过检。
  - 支持结果统计，并将统计信息存储到日志文件中。

- **可视化**
  - 支持在图像上绘制 GT 和预测结果（GT 为绿色，预测为蓝色）。
  - 提供全图和局部裁剪图像的可视化输出。

---

## **环境配置**

cd E:\miniconda3\Scripts
conda create -n yanco python=3.12.3
conda init cmd.exe
重启cmd
conda activate yancao
conda env update -f environment.yml --prune