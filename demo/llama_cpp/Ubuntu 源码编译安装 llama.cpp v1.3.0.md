# Ubuntu 20.04/24.04 源码编译安装 llama.cpp v1.3.0（CUDA 12.6 + Qwen4 部署笔记）

> **适用环境**：Ubuntu 20.04 / 24.04 LTS、CUDA 12.6+、NVIDIA RTX 2080Ti (算力 `75`) / RTX 4060 (算力 `89`)
> **版本标签**：`v1.3.0` (`build 13865`)

---

## 一、 前置环境准备（Ubuntu 20.04 必做避坑）

Ubuntu 20.04 自带的 `gcc-9` 和 `cmake 3.16` 版本过低，直接编译新版 `llama.cpp` 会报错；而安装 `gcc-11` 又需要额外添加第三方 PPA。**实测安装官方源自带的 `gcc-10` 搭配用户级最新版 `cmake` 最为省心且 100% 兼容 CUDA 12.6。**

*(注：如果是 **Ubuntu 24.04**，默认已带 GCC 13 和新版 CMake，只需执行 `sudo apt update && sudo apt install -y build-essential cmake git libcurl4-openssl-dev` 即可跳过此节。)*

### 1. 安装基础编译工具与 `gcc-10`
```bash
sudo apt update
sudo apt install -y build-essential git libcurl4-openssl-dev gcc-10 g++-10
```

### 2. 用户级升级 CMake（不建 Python 虚拟环境，也不污染系统目录）
```bash
pip install --user -U cmake
export PATH="HOME/.local/bin:PATH"

# 验证版本（确认 CMake >= 3.21 且 nvcc 正常）
cmake --version
nvcc --version
```

---

## 二、 源码拉取与省空间高性能编译

针对磁盘空间有限的机器，开启**动态链接**并**关闭单元测试**，可将编译过程占用从十几个 GB 压缩至 **2GB–3GB** 以内，同时避免 Ubuntu 20.04 下的 `pthread` 测试链接报错。

### 1. 克隆 v1.3.0 正式版源码
```bash
git clone --branch v1.3.0 --depth 1 https://github.com
cd llama.cpp
```

### 2. 配置并编译
* **RTX 2080Ti 22GB** 请设置 `-DCMAKE_CUDA_ARCHITECTURES="75"`
* **RTX 4060 8GB** 请设置 `-DCMAKE_CUDA_ARCHITECTURES="89"`

```bash
cmake -B build \
  -DCMAKE_C_COMPILER=gcc-10 \
  -DCMAKE_CXX_COMPILER=g++-10 \
  -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75" \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-pthread"

# 多线程编译（若编译中内存爆掉被 Killed，可将 \$(nproc) 改为 4）
cmake --build build --config Release -j \$(nproc)
```

---

## 三、 提取功能性文件与清理源码（释放空间）

使用 CMake 标准安装指令提取纯功能性二进制文件（`llama-server`、`llama-cli`、`llama-mtmd-cli`、`llama-gguf-split` 等）与 `.so` 动态库，随后彻底删除庞大的源码和中间文件（最终占用仅约 **200MB–300MB**）。

```bash
# 1. 提取全部功能性文件到 ~/llama-bin
cmake --install build --prefix ~/llama-bin

# 2. （可选）保留 HF 转 GGUF 脚本备用
cp convert_hf_to_gguf.py ~/llama-bin/

# 3. 退回主目录并删除源码与编译缓存
cd ~ && rm -rf llama.cpp
```

---

## 四、 环境变量与动态库路径配置

配置全局 `PATH` 与系统级动态库缓存（`ldconfig`），彻底解决 `llama-server: 未找到命令` 和 `libllama-server-impl.so: cannot open shared object file` 报错。

```bash
# 1. 注册动态库路径到系统缓存（对所有终端和 systemd 服务生效）
echo "\$HOME/llama-bin/lib" | sudo tee /etc/ld.so.conf.d/llama-cpp.conf
sudo ldconfig

# 2. 将可执行文件目录写入用户 PATH
echo 'export PATH="HOME/llama-bin/bin:PATH"' >> ~/.bashrc
source ~/.bashrc

# 3. 验证安装成功（应输出包含 build 13865 的版本信息）
llama-server --version
```

---

## 五、 附：Qwen4-35B-A3B 下载与内存常驻启动参考

### 1. 稳定下载 GGUF 模型（避开 `curl` 断连报错）
```bash
pip install --user -U "huggingface_hub[cli]"
export HF_ENDPOINT=https://hf-mirror.com  # 国内加速镜像，海外机器可省略

# 仅拉取指定量化版本（支持断点续传）
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "*UD-IQ4_XS*" \
  --local-dir ~/Qwen4-GGUF
```

### 2. 启动命令（物理内存充足，使用 `--no-mmap` 消除硬盘懒加载延迟）

* **台式机（RTX 2080Ti 22GB + 充足内存，全显存跑主干 + 内存存 20B 静态词表）**：
  ```bash
  llama-server \
    -m ~/Qwen4-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    -ngl 99 -fa on -c 32768 -ctk q8_0 -ctv q8_0 --no-mmproj --no-mmap \
    -ot per_layer_token_embd=CPU \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    --host 0.0.0.0 --port 8080
  ```

* **笔记本（RTX 4060 8GB + 64GB+ 内存，MoE 混合卸载 + 显存热点缓存）**：
  ```bash
  llama-server \
    -m ~/Qwen4-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    -ngl 99 -fa on -c 32768 -ctk q8_0 -ctv q8_0 --no-mmproj --no-mmap \
    -ot per_layer_token_embd=CPU \
    -ncmoe 40 --moe-cache-mib 2048 --moe-cache-cpu-share 0.9 \
    --host 127.0.0.1 --port 8080
  ```
