# Feature detector
Intergration of some simple sparse feature detect method.

# Components
- [x] Feature point detector
    - [x] Harris.
    - [x] Shi-Tomas.
    - [x] Fast.
- [x] Feature descriptor
    - [x] Brief.
- [x] Feature line detector
    - [x] Line Segment Detector(LSD).
- [x] NN feature point detector
    - [x] SuperPoint heatmap.
    - [x] DISK heatmap.
    - [x] [XFeat](https://github.com/verlab/accelerated_features) heatmap.

# Dependence

### 项目仓库依赖（源码在 repo 中）
- Slam_Utility
- Image_Painter
- Visualizor2D

### 第三方仓库依赖
- Eigen3 (>= 3.3.7)（`sudo apt install libeigen3-dev`）
- onnxruntime（NN feature 需要，需下载后放至指定目录，官网：https://github.com/microsoft/onnxruntime）

# Compile and Run
- 第三方仓库的话需要自行 apt-get install 安装
- 拉取 Dependence 中的源码，在当前 repo 中创建 build 文件夹，执行标准 cmake 过程即可
```bash
mkdir build
cmake ..
make -j
```
- 编译成功的可执行文件就在 build 中，具体有哪些可执行文件可参考 run.sh 中的列举。可以直接运行 run.sh 来依次执行所有可执行文件

```bash
sh run.sh
```

# Tips
- 欢迎一起交流学习，不同意商用；
- 仅出于学习目的，参考《视觉SLAM十四讲》和opencv4.7.0源码进行的复现；
