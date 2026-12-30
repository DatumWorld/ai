# Home Assistant 全屋智能家电集成与运维手册

> **运行环境**：Ubuntu Server + Docker Compose (`network_mode: host`) + Home Assistant `2026.11+`（内置 Marketplace）

---

## 一、 小米加湿器 3 Pro 接入 HA 并与绿米温湿度计联动

### 1. 安装小米官方集成 (`ha_xiaomi_home`)
由于部分网络环境下 Marketplace 下载可能解析异常，推荐直接通过容器终端执行官方脚本安装：

```bash
# 1. 进入 HA 容器
docker exec -it homeassistant bash

# 2. 拉取官方仓库并安装（如 GitHub 慢可在网址前加 https://ghfast.top）
cd /config
git clone https://github.com/XiaoMi/ha_xiaomi_home
cd ha_xiaomi_home
./install.sh /config

# 3. 清理临时文件并退出
cd /config
rm -rf ha_xiaomi_home
exit

# 4. 重启容器
docker restart homeassistant
```

### 2. 登录账号并导入设备
1. 前往 **设置 -> 设备与服务 -> 添加集成**，搜索 **`Xiaomi Home`**。
2. 服务器选择 **`中国大陆`（China Mainland）**，点击登录小米账号。
3. **回调地址修复**：若登录跳转后浏览器提示 `homeassistant.local` 无法访问，手动将地址栏中的 `homeassistant.local` 替换为 **Ubuntu 的局域网 IP**（如 `192.168.x.x`）并回车即可完成授权。
4. 勾选 **米家无雾加湿器 3 Pro** 完成导入，获得核心实体 `humidifier.xiaomi_cn_xxxx_airmx`。

### 3. 核心避坑与底层模式参数
在 **设置 -> 开发者工具 -> 状态** 中查询 `airmx`，可获取真实模式列表（`available_modes`）：
* `auto`（自动/恒湿）、`boost`（强力）、`sleep`（睡眠）、`风干`、`清洁`、`除垢`。
* **避坑要点**：加湿器在 `auto` 模式下会优先读取自身传感器（因靠近水汽导致读数偏高而停机）。**日常联动必须将加湿器设为 `boost` 或 `sleep` 手动挡**，把开关控制权完全交给 HA。

### 4. 创建“模板开关”并绑定绿米温湿度计
因为 HA 网页端“通用恒湿器”仅识别 `switch.` 类型实体，需先用虚拟开关包装 `humidifier.` 实体：

1. **创建模板开关**：
   * 进入 **设置 -> 设备与服务 -> 辅助元素（Helpers） -> 创建辅助元素 -> 模板（Template） -> 创建一个模板开关**。
   * **名称**：`加湿器主开关`
   * **值模板（Value template）**：
     ```jinja2
     {{ is_state('humidifier.xiaomi_cn_xxxx_airmx', 'on') }}
     ```
   * **开启动作**：选择 **`加湿器: 打开`（`humidifier.turn_on`）** -> 选小米加湿器实体。
   * **关闭动作**：选择 **`加湿器: 关闭`（`humidifier.turn_off`）** -> 选小米加湿器实体。

2. **创建通用恒湿器（Generic Hygrostat）**：
   * 进入 **辅助元素 -> 创建辅助元素 -> 通用恒湿器**。
   * **加湿器**：选择刚创建的 `加湿器主开关`。
   * **目标传感器**：选择 **绿米（Aqara）温湿度计的湿度实体**。
   * **目标湿度**：例如 `50%`；**干燥容差 / 潮湿容差**：各填 `2%`（实现低于 48% 自动开机，高于 52% 自动关机）。

3. **（可选）昼夜自动切挡自动化**：
   * 23:00 触发动作 **`加湿器: 设置模式`（`humidifier.set_mode`）**，模式填 `sleep`。
   * 08:00 触发动作 **`加湿器: 设置模式`（`humidifier.set_mode`）**，模式填 `boost`。

---

## 二、 大家电集成方案汇总（格力 / 美的 / 海尔 / 万家乐）

### 1. 格力空调（局域网本地直连）
新款格力空调采用新版 **GCM 加密协议**，需使用社区增强版插件 **`Gree A/C`**（`hass-gree/gree-climate`）：
* **安装方法**（终端下载最新 `5.x` Release 压缩包，勿克隆 master 分支）：
  ```bash
  docker exec -it homeassistant bash
  cd /config/custom_components
  wget -O gree.zip https://github.com/hass-gree/gree-climate
  unzip gree.zip
  cp -r gree-climate-5.0.12/custom_components/gree_custom ./
  rm -rf gree.zip gree-climate-5.0.12
  exit
  docker restart homeassistant
  ```
* **添加配置**：**设置 -> 设备与服务 -> 添加集成 -> 搜索 `Gree A/C`**，选择 **本地网络 + 格力云账号（Local network + Gree Cloud）** 混合模式，自动拉取设备名称与加密 Key 后转本地控制。
* *(注：格力取暖器因协议字段不同不被该插件支持，如需联动建议搭配大功率智能计量插座。)*

### 2. 美的冰箱 / 洗衣机（局域网本地直连）
* **推荐插件**：`Midea AC LAN`（仓库：`https://github.com/georgezhao2010/midea_ac_lan `），支持美的全品类家电。
* **前置准备**：在手机 **“美的美居” App -> 我的 -> 设置 -> 账号与安全** 中，为手机号设置一个**纯字母+数字登录密码**。
* **添加配置**：在 Marketplace 下载插件并重启后，添加 **`Midea AC LAN`** 集成，输入**手机号 + 密码**（或直接填写设备局域网 IP）即可获取本地密钥并接入（主要用于监控洗衣机剩余时间、状态及冰箱温度）。

### 3. 海尔 / 卡萨帝（智家云端接入）
* **推荐插件**：`Haier`（仓库：`https://github.com/banto6/haier ` 或 `haier_smart_home`）。
* **添加配置**：通过 Marketplace 添加自定义库下载安装并重启，前往 **设备与服务 -> 添加集成** 搜索 **`Haier`**，使用 **海尔智家 App 账号密码** 登录即可同步冰箱（温度/开门状态）与洗衣机（洗涤阶段/剩余时间）实体。

### 4. 万家乐 R6 壁挂炉（地暖系统精细化控制）
* **基础状态**：目前通过外置干接点温控器已实现基础本地通断控制（推荐保留作为最稳定的底层执行器）。
* **云端集成（可选）**：开源插件 `Wanjiale_Control`（`https://github.com/april00x/Wanjiale_Control` ），通过万家乐云端接口读写状态与目标水温。
* **地暖进阶气候补偿算法（未来可选）**：
  * **方案 A（动态调节出水温度）**：通过 `Wanjiale_Control`（或主板的 OpenTherm 协议硬件网关），每小时根据室外天气与绿米室温动态计算地暖出水温度（安全区间限制在 `35℃ ~ 50℃`）：
    ```jinja2
    {% set target_room = 22.0 %}
    {% set current_room = states('sensor.你的绿米温度实体') | float(22.0) %}
    {% set outdoor_temp = state_attr('weather.forecast_home', 'temperature') | float(5.0) %}
    {% set base_water = 44 - (outdoor_temp * 0.6) %}
    {% set room_offset = (target_room - current_room) * 2.5 %}
    {% set final_water = [35, [50, (base_water + room_offset) | round(0)] | min] | max %}
    {{ final_water }}
    ```
  * **方案 B（纯软件 PID 防过冲）**：壁挂炉面板水温固定在 `42℃~45℃`，使用 **`Smart Thermostat PID`** 集成接管外置温控器，利用地暖大滞后特性提前关火、靠地面余热滑行至目标温度（推荐参考参数：`kp: 15~25`、`ki: 0.002~0.005`、`kd: 1500~3000`、`pwm: 00:30:00`）。

---

## 三、 Docker Compose 版 Home Assistant 升级指南

### 1. 确保 `docker-compose.yml` 配置规范
* 镜像标签使用 `:stable`（避免写死旧版本号）。
* 网络模式保持 `network_mode: host`（确保局域网 UDP 广播设备正常发现）。

### 2. 标准升级命令
在 Ubuntu 终端进入 `docker-compose.yml` 所在目录执行：

```bash
# 1. 拉取最新官方稳定版镜像
docker compose pull

# 2. 重建并启动容器（/config 映射目录内的所有插件与配置均会自动保留）
docker compose up -d

# 3. （可选）清理旧版本悬空镜像以释放磁盘空间
docker image prune -f
```

### 3. 升级后注意事项
* **数据库迁移等待**：跨大版本升级后，首次启动需 1～3 分钟进行后台数据库结构升级，待网页恢复访问后按 **`Ctrl + F5`** 强制刷新浏览器缓存。
* **Marketplace 入口**：自 `2026.11` 版本起，原第三方 HACS 已正式合并内置为系统级 **Marketplace（应用市场）**，可直接在系统内管理自定义插件，无需再手动执行旧版 HACS 安装脚本。
