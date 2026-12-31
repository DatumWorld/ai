# Ubuntu WireGuard 服务端新增客户端标准操作手册（SOP）

> **适用场景**：Ubuntu 服务器已部署 WireGuard 服务端并承担流量中转代理，需在不中断现有在线客户端的前提下，新增客户端接入。

---

## 一、 核心原理与避坑原则

1. **配置不会自动重载（需手动执行“类 Nginx Reload”）**：修改 `/etc/wireguard/wg0.conf` 后，内核中的 WireGuard 不会自动感知变更。直接 `systemctl restart` 会导致所有在线客户端掉线；必须使用 `wg syncconf` 进行**无感热重载**，才能在不中断现有连接的情况下让新成员生效。
2. **严禁重新生成服务端密钥**：切勿在已有客户端的服务器上重新生成 `server.key`，否则所有现有客户端将全部失效。
3. **禁止使用 `wg-quick save` 覆盖配置**：该命令会把客户端连接时的临时动态 `Endpoint` 写入配置文件，影响后续重连，且可能破坏原有的 `PostUp`/`PostDown` 路由脚本。
4. **保持内核转发开启**：由于服务器承担中转代理职能，必须保持 `net.ipv4.ip_forward = 1`。

---

## 二、 服务端标准操作步骤（手动）

### 1. 确认内核转发状态
```bash
# 返回 1 为正常开启，0 为关闭
cat /proc/sys/net/ipv4/ip_forward
```
* 若为 `0`，执行以下命令开启并持久化：
  ```bash
  echo 'net.ipv4.ip_forward=1' | sudo tee /etc/sysctl.d/99-wireguard.conf
  sudo sysctl -w net.ipv4.ip_forward=1
  ```

### 2. 提取服务端参数与可用 IP
```bash
sudo wg show
```
* 记录下 **`public key`**（服务端公钥）与 **`listening port`**（监听端口）。
* 核对已占用的 **`allowed ips`**，挑选一个未被占用的新内网 IP（如 `10.8.0.10/32`）。

### 3. 为新客户端生成独立密钥对
```bash
# 以客户端命名 win 为例，按需替换名称
sudo bash -c 'cd /etc/wireguard && umask 077 && wg genkey | tee win.key | wg pubkey > win.pub && wg genpsk > win.psk'
sudo head -n 1 /etc/wireguard/win.*
```

### 4. 写入配置并执行无感热重载（Reload）

1. **写入磁盘配置文件（保证重启不丢失）**：
   编辑 `/etc/wireguard/wg0.conf`，在末尾追加（**注意：服务端 `[Peer]` 下不要写 `Endpoint`**）：
   ```ini
   [Peer]
   PublicKey = <填入 win.pub 的内容>
   PresharedKey = <填入 win.psk 的内容>
   AllowedIPs = 10.8.0.10/32
   ```

2. **执行无感热重载（等效于 `nginx -s reload`）**：
   ```bash
   sudo bash -c 'wg syncconf wg0 <(wg-quick strip wg0)'
   ```
   > **说明**：必须使用 `sudo bash -c '...'` 包裹整条命令，避免普通用户 Shell 因无权读取 `/etc/wireguard/` 目录而报 `fopen: No such file or directory`。


3. **验证生效**：
   ```bash
   sudo wg show
   ```
   确认输出列表中已出现新加的 `peer` 记录。

---

## 三、 客户端配置模板（Windows / Mac / 手机通用）

将以下内容保存为 `.conf` 文件导入客户端（或直接在客户端新建隧道粘贴）：

```ini
[Interface]
PrivateKey = <填入客户端 .key 私钥内容>
Address = 10.8.0.10/32
DNS = 9.9.9.9

[Peer]
PublicKey = <填入服务端 public key>
PresharedKey = <填入客户端 .psk 预共享密钥内容>
Endpoint = <Ubuntu服务器公网IP或域名>:<服务端监听端口>
AllowedIPs = 0.0.0.0/0
PersistentKeepalive = 25
```

> **分流说明**：
> * **全局代理**：`AllowedIPs = 0.0.0.0/0`
> * **仅访问内网/指定网段**：`AllowedIPs = 10.8.0.0/24, 192.168.1.0/24`（按需修改目标网段）

---

## 四、 进阶：一键新增客户端自动化脚本

可将以下脚本保存为 `/etc/wireguard/add-peer.sh`，每次新增设备时只需运行一行命令，即可自动完成**生成密钥、写入配置、无感 Reload 并生成可直接发给客户端的 `.conf` 文件**。

### 1. 创建脚本
```bash
sudo tee /etc/wireguard/add-peer.sh > /dev/null << 'EOF'
#!/bin/bash
set -e

if [ \$# -lt 2 ]; then
    echo "用法: sudo bash \$0 <客户端名称> <分配的内网IP，如 10.8.0.11> [服务端公网IP或域名]"
    exit 1
fi

CLIENT_NAME="\$1"
CLIENT_IP="\$2"
SERVER_ENDPOINT="\$3"
WG_IF="wg0"
WG_DIR="/etc/wireguard"
WG_CONF="\({WG_DIR}/\){WG_IF}.conf"

if [ ! -f "\$WG_CONF" ]; then
    echo "错误: 找不到配置文件 \$WG_CONF"
    exit 1
fi

if grep -q "\({CLIENT_IP}/32" "\)WG_CONF"; then
    echo "错误: IP \${CLIENT_IP}/32 已被占用，请更换其他 IP。"
    exit 1
fi

# 自动获取服务端公钥与端口
SERVER_PUB=\$(wg show "\$WG_IF" public-key)
SERVER_PORT=\$(wg show "\$WG_IF" listen-port)

if [ -z "\$SERVER_ENDPOINT" ]; then
    SERVER_ENDPOINT=\$(curl -s4 ifconfig.me || echo "<请手动填写服务器公网IP>")
fi

# 生成客户端密钥
umask 077
CLIENT_PRIV=\$(wg genkey)
CLIENT_PUB=(echo "CLIENT_PRIV" | wg pubkey)
CLIENT_PSK=\$(wg genpsk)

# 追加写入服务端配置
cat >> "\$WG_CONF" << EOL

# Client: \${CLIENT_NAME}
[Peer]
PublicKey = \${CLIENT_PUB}
PresharedKey = \${CLIENT_PSK}
AllowedIPs = \${CLIENT_IP}/32
EOL

# 无感热重载 (类 nginx reload)
wg syncconf "\$WG_IF" <(wg-quick strip "\$WG_IF")

# 生成客户端配置文件
CLIENT_CONF="\({WG_DIR}/client_\){CLIENT_NAME}.conf"
cat > "\$CLIENT_CONF" << EOL
[Interface]
PrivateKey = \${CLIENT_PRIV}
Address = \${CLIENT_IP}/32
DNS = 9.9.9.9

[Peer]
PublicKey = \${SERVER_PUB}
PresharedKey = \${CLIENT_PSK}
Endpoint = \({SERVER_ENDPOINT}:\){SERVER_PORT}
AllowedIPs = 0.0.0.0/0
PersistentKeepalive = 25
EOL

echo "=========================================="
echo "✅ 客户端 [\${CLIENT_NAME}] 添加成功并已热重载！"
echo "📄 客户端配置文件已保存至: \${CLIENT_CONF}"
echo "=========================================="
cat "\$CLIENT_CONF"
EOF

sudo chmod 700 /etc/wireguard/add-peer.sh
```

### 2. 使用示例
```bash
# 语法：sudo bash /etc/wireguard/add-peer.sh <设备名> <新内网IP> <服务器公网IP或域名>
sudo bash /etc/wireguard/add-peer.sh win-laptop 10.8.0.11 https://domain.com
```
执行后终端会直接打印出完整的客户端配置内容，复制发给新设备导入即可使用。

---

## 五、 常见故障排查速查表

| 现象 | 常见原因 | 排查与解决方法 |
| :--- | :--- | :--- |
| **客户端显示 `接收 0 B`**（只有发送流量） | 1. 修改配置后未执行热重载，新节点未进内存<br>2. 密钥或 `PresharedKey` 不匹配（服务端静默丢包）<br>3. 防火墙/安全组未放行 UDP 端口 | 1. 服务端执行 `sudo wg syncconf wg0 <(sudo wg-quick strip wg0)` 并用 `sudo wg show` 确认存在该 `peer`<br>2. 核对两端 `PublicKey` 与 `PresharedKey`<br>3. 服务端用 `sudo tcpdump -ni any udp port <端口>` 抓包确认流量是否到达 |
| **握手成功（有接收流量），但无法上网** | 1. 服务端 `ip_forward` 未开启<br>2. 防火墙 NAT 转发规则缺失 | 1. 检查 `cat /proc/sys/net/ipv4/ip_forward` 是否为 `1`<br>2. 检查 `ufw route` 或 `iptables -t nat -L` 转发规则 |
| **服务器重启后客户端无法连接** | 仅用 `wg set` 注入内存，未写入 `.conf` 文件 | 检查 `/etc/wireguard/wg0.conf` 末尾是否已保存该 `[Peer]` |
| **配置文件莫名多出 `Endpoint` 行** | 曾执行过 `wg-quick save` | 手动编辑 `.conf` 删除 `[Peer]` 下的 `Endpoint` 行 |
