# Ubuntu NAS 挂载 NTFS 分区配置多用户 Samba 共享及排错指南

本文记录了在 Ubuntu 系统中创建 NAS 专用账号，并将挂载的 **NTFS 格式硬盘**通过 Samba（SMB）共享给多用户（含 macOS / iOS 设备）读写浏览的完整配置与常见报错排错方案。

---

## 一、 创建 NAS 专用账号与权限组

1. **创建不开放 SSH 登录的专用账号**（降低安全风险）：
   ```bash
   sudo useradd -M -s /usr/sbin/nologin nasuser
   ```
   * `-M`：不创建家目录
   * `-s /usr/sbin/nologin`：禁止交互式登录

2. **多用户共用 NTFS 权限组**（若已有老账号占用该硬盘）：
   * 查看 NTFS 挂载目录当前的属主与属组（假设为 `olduser`）：
     ```bash
     ls -ld /mnt/storage_ntfs
     ```
   * 将新账号加入原有用户的组中：
     ```bash
     sudo usermod -aG olduser nasuser
     ```

3. **设置 Samba 登录密码**：
   ```bash
   sudo smbpasswd -a nasuser
   ```

---

## 二、 配置 NTFS 分区自动挂载（`/etc/fstab`）

> **注意**：NTFS 分区在 Linux 下不支持直接通过 `chown` 或 `setfacl` 单独控制子目录权限，必须在挂载时通过 `uid`/`gid` 和掩码统一分配。

1. **查看目标用户的 UID 和 GID**：
   ```bash
   id olduser
   # 假设输出 uid=1000(olduser) gid=1000(olduser)
   ```

2. **修改 `/etc/fstab`**：
   ```bash
   sudo nano /etc/fstab
   ```
   添加或修改挂载行（重点确保 `dmask=002` 与 `fmask=113`，使同组用户拥有读写权限）：
   ```text
   UUID=你的硬盘UUID  /mnt/storage_ntfs  ntfs-3g  defaults,uid=1000,gid=1000,dmask=002,fmask=113,nofail  0  0
   ```

3. **卸载并重新挂载使配置生效**：
   ```bash
   sudo systemctl stop smbd nmbd
   sudo umount /mnt/storage_ntfs
   sudo mount -a
   sudo systemctl start smbd nmbd
   ```

---

## 三、 配置 Samba 共享（兼容 macOS 与 iOS）

编辑 `/etc/samba/smb.conf`：
```bash
sudo nano /etc/samba/smb.conf
```

### 1. 全局配置（开启苹果设备兼容性与关闭 DOS 只读拦截）
在 `[global]` 区块中添加：
```ini
[global]
   # 苹果设备（macOS / iOS）兼容性支持
   vfs objects = fruit streams_xattr
   fruit:metadata = netatalk
   fruit:model = MacSamba
   fruit:posix_rename = yes
   fruit:veto_appledouble = no
   fruit:nfs_aces = no
   fruit:wipe_intentionally_left_blank_rfork = yes
   fruit:delete_empty_adfiles = yes

   # 防止 NTFS/DOS 只读属性及扩展属性拦截写入
   map read only = no
   store dos attributes = no
```

### 2. 共享目录配置
在文件末尾添加共享段落（使用 `force user` 强制以 NTFS 硬盘属主身份写入，彻底绕过 NTFS 单属主限制）：
```ini
[media]
   path = /mnt/storage_ntfs/指定文件夹
   browseable = yes
   read only = no
   valid users = olduser nasuser
   write list = olduser nasuser
   force user = olduser
   force group = olduser
```

### 3. 检查语法并重启服务
```bash
sudo testparm
sudo systemctl restart smbd nmbd
```

---

## 四、 iPhone 挂载 NAS 与传输文件指南

无需安装第三方 App，直接使用系统自带的 **“文件（Files）”** App 即可挂载和传输：

### 1. iPhone 挂载 NAS 共享目录
1. 确保 iPhone 与 Ubuntu NAS 处于同一局域网下（或已通过 VPN 连入内网）。
2. 打开 iPhone 自带的 **“文件”** App，点击底部菜单栏的 **“浏览”**。
3. 点击右上角的 **“更多（`...`）”** 图标，选择 **“连接服务器”**。
4. 在服务器地址栏输入：`smb://Ubuntu的局域网IP`（例如 `smb://192.168.1.100`），点击 **“连接”**。
5. 连接身份选择 **“注册用户”**，输入前面设置的 Samba 账号（`nasuser`）和密码，点击 **“下一步”**。
6. 连接成功后，左侧/列表的 **“已共享”** 栏目下会永久保留该服务器快捷入口，点击即可浏览共享文件夹。

### 2. 从 iPhone 传文件/照片到 NAS
* **方式 A：传输相册照片 / 视频（最常用）**
  1. 打开 iPhone **“照片”** App，勾选需要备份的照片或视频。
  2. 点击左下角的 **“分享”** 按钮（方框带向上箭头）。
  3. 向下滑动菜单，选择 **“存储到‘文件’”**。
  4. 点击左上角退回到 **“浏览”** 页面 -> 选择已连接的 **NAS 服务器** -> 进入目标子目录 -> 点击右上角 **“存储”** 即可开始上传。
* **方式 B：传输微信/其他 App 收到的文档**
  1. 在聊天窗口或预览界面打开文件，点击右上角 `...` -> **“用其他应用打开”**（或系统分享按钮）。
  2. 选择 **“存储到‘文件’”** -> 选定 NAS 中的目标子目录 -> 点击 **“存储”**。
* **方式 C：直接管理文件（复制/移动/新建文件夹）**
  1. 在 **“文件”** App 中长按任意本地文件（如“我的 iPhone”下载目录里的文件），选择 **“拷贝”** 或 **“移动”**。
  2. 切换到 NAS 共享目录中，长按空白处选择 **“粘贴”**（或点击右上角 `...` 选择 **“新建文件夹”**）。

---

## 五、 常见问题与排错记录

### 问题 1：`umount` 时提示 `target is busy`
* **原因**：当前终端停留在挂载目录内，或 Samba / Docker 等服务正在占用。
* **解决**：
  ```bash
  cd ~
  sudo fuser -vm /mnt/storage_ntfs     # 查看占用进程
  sudo systemctl stop smbd nmbd       # 停止 Samba 服务
  sudo umount -l /mnt/storage_ntfs    # 若仍有后台索引占用，使用懒卸载 (-l)
  sudo mount -a
  ```

### 问题 2：macOS 访达（Finder）写入报错 `OSStatus 错误 -61`
* **原因**：macOS 写入文件时会附带扩展属性（`xattr`）和资源分支，NTFS 默认不支持该方式写入导致权限被拒。
* **解决**：
  1. 服务端确认已在 `smb.conf` 中配置 `vfs objects = fruit streams_xattr` 及 `force user`。
  2. Mac 端在访达侧边栏点击 **推出（⏏）** 断开连接，`Command + Option + Esc` 重启 **访达（Finder）** 清除缓存后重连。

### 问题 3：iPhone“文件”App 传输报错 `-5000`（根目录可写，子目录不可写）
* **原因**：
  1. 硬盘因 Windows 快速启动或非正常拔出，被 Ubuntu 自动保护性挂载为只读（`ro`）。
  2. 旧子目录残留 Windows 的“只读”属性，或 NTFS 子目录拒绝创建苹果元数据流（`stream`）。
* **解决**：
  1. **清除子目录 Windows 只读位**：
     ```bash
     sudo chmod -R u+w,g+w /mnt/storage_ntfs/指定文件夹
     ```
  2. **修改元数据模式**：在 `smb.conf` 中将 `fruit:metadata = stream` 改为 `fruit:metadata = netatalk`，并添加 `map read only = no` 与 `store dos attributes = no`。
  3. **检查硬盘是否变只读（若 `mount | grep ntfs` 显示 `ro`）**：
     ```bash
     sudo systemctl stop smbd nmbd
     sudo umount -l /mnt/storage_ntfs
     sudo ntfsfix /dev/你的硬盘分区名   # 例如 /dev/sdb1
     sudo mount -a
     sudo systemctl start smbd nmbd
     ```
  4. **刷新 iOS 连接缓存**：在 iPhone“文件”App 的“浏览”页面中长按服务器选择 **“推出”**，上划杀掉 App 后台进程后重新连接服务器。
