# Ubuntu WireGuard 服务端新增 Windows 客户端标准操作手册（SOP）

> **适用场景**：Ubuntu 服务器已部署 WireGuard 服务端并承担流量中转代理，需在不中断现有在线客户端的前提下，新增一台 Windows 客户端接入。

---

## 一、 核心原则（避坑必读）

1. **严禁重新生成服务端密钥**：切勿在已有客户端的服务器上执行生成 `server.key` 的命令，否则会导致所有现有客户端全部掉线。
2. **禁止使用 `wg-quick save` 直接覆盖**：该命令会将客户端动态连接时的临时 `Endpoint`（公网/内网 IP 及随机端口）写入配置文件，影响后续重连，且可能破坏原有的 `PostUp`/`PostDown` 路由脚本。
3. **保持内核转发开启**：由于服务器承担中转代理职能，必须保持 `net.ipv4.ip_forward = 1`。

---

## 二、 服务端操作步骤（Ubuntu）

### 1. 检查内核转发状态（确保中转正常）
```bash
# 返回 1 为正常开启，0 为关闭
cat /proc/sys/net/ipv4/ip_forward
```
* 若为 `0`，需立即开启并持久化：
  ```bash
  echo 'net.ipv4.ip_forward=1' | sudo tee /etc/sysctl.d/99-wireguard.conf
  sudo sysctl -w net.ipv4.ip_forward=1
  ```

### 2. 提取现有服务端公钥与端口信息
直接从运行中的 WireGuard 接口读取，无需查找本地 `.pub` 文件：
```bash
# 查看接口名称、监听端口、服务端公钥及已占用的内网 IP
sudo wg show
```
* 记录下 **`public key`**（服务端公钥，填给 Windows 端）。
* 记录下 **`listening port`**（服务端端口，如 `51820`）。
* 检查已分配的 **`allowed ips`**，挑选一个**未被占用**的新内网 IP（本例以 `10.8.0.10/32` 为例）。

### 3. 为 Windows 客户端生成独立密钥对
进入 `/etc/wireguard` 目录，生成独立的私钥、公钥和预共享密钥（PSK）：
```bash
sudo bash -c 'cd /etc/wireguard && umask 077 && wg genkey | tee win.key | wg pubkey > win.pub && wg genpsk > win.psk'

# 打印生成的密钥备用
sudo head -n 1 /etc/wireguard/win.*
```

### 4. 配置持久化与无感热加载（不断线）

1. **写入磁盘配置文件（保证重启不丢失）**：
   编辑实际生效的配置文件（如 `/etc/wireguard/wg0.conf`），在文件末尾手动追加以下内容（**注意：服务端 `[Peer]` 下不要写 `Endpoint`**）：
   ```ini
   [Peer]
   PublicKey = <填入 win.pub 的内容>
   PresharedKey = <填入 win.psk 的内容>
   AllowedIPs = 10.8.0.10/32
   ```

2. **动态注入内存（立即生效且不断开现有连接）**：
   ```bash
   # 将 wg0 替换为实际接口名
   sudo wg set wg0 peer <填入 win.pub 的内容> preshared-key /etc/wireguard/win.psk allowed-ips 10.8.0.10/32
   ```

3. **验证加载结果**：
   ```bash
   sudo wg show
   ```
   确认列表中已出现新增的 `peer` 及对应的 `allowed ips`。

---

## 三、 客户端配置（Windows）

在 Windows 官方 WireGuard 客户端中新建隧道，填入以下配置并点击 **Activate**：

```ini
[Interface]
PrivateKey = <填入 win.key 的内容>
Address = 10.8.0.10/32
DNS = 9.9.9.9

[Peer]
PublicKey = <填入第二步查出的服务端 public key>
PresharedKey = <填入 win.psk 的内容>
Endpoint = <Ubuntu服务器公网IP或域名>:<服务端监听端口>
AllowedIPs = 0.0.0.0/0
PersistentKeepalive = 25
```

> **分流提示**：若仅需访问内网或特定网段而不走全局代理，可将 `AllowedIPs` 修改为目标网段（如 `10.8.0.0/24, 192.168.1.0/24`）。

---

## 四、 常见故障排查速查表

| 现象 | 常见原因 | 排查与解决方法 |
| :--- | :--- | :--- |
| **客户端显示 `接收 0 B`**（只有发送流量） | 1. 密钥或 `PresharedKey` 不匹配（服务端静默丢包）<br>2. 新增节点未加载进内存<br>3. 云安全组/防火墙未放行 UDP 端口 | 1. 核对两端 `PublicKey` 与 `PresharedKey` 是否完全一致<br>2. 服务端执行 `sudo wg show` 确认存在该 `peer`<br>3. 服务端执行 `sudo tcpdump -ni any udp port <端口>` 抓包确认流量是否到达 |
| **握手成功（有接收流量），但无法上网** | 1. 服务端 `ip_forward` 未开启<br>2. 防火墙（UFW/iptables）未配置 NAT 转发规则 | 1. 检查 `cat /proc/sys/net/ipv4/ip_forward` 是否为 `1`<br>2. 检查 `ufw route` 或 `iptables -t nat -L` 转发规则及外网网卡名称 |
| **服务器重启后 Windows 无法连接** | 仅执行了 `wg set`，未写入 `.conf` 配置文件 | 检查 `/etc/wireguard/wg0.conf` 末尾是否已永久保存该 `[Peer]` 段落 |
| **配置文件莫名多出 `Endpoint` 行** | 曾执行过 `wg-quick save` | 手动编辑 `.conf` 删除 `[Peer]` 下的 `Endpoint` 行，避免动态 IP 变更导致重连异常 |
