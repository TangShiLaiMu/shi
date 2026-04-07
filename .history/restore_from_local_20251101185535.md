# 从本地恢复旧版本到远程服务器

## 方法1: 使用 VSCode/Cursor 的同步功能

1. **在 Cursor 中连接到远程服务器**
2. **选择要恢复的文件**（从本地工作目录）
3. **右键 → 上传到远程**

## 方法2: 使用 rsync（命令行）

在本地 PowerShell 中执行：

```powershell
# 同步 utils 目录
rsync -avz --progress C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\utils\ root@<server-ip>:/root/autodl-tmp/ultralytics-main/ultralytics/utils/

# 同步 nn 目录
rsync -avz --progress C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\nn\ root@<server-ip>:/root/autodl-tmp/ultralytics-main/ultralytics/nn/
```

## 方法3: 压缩上传（推荐）

### 在本地（PowerShell）:

```powershell
# 压缩 ultralytics 目录
cd C:\Users\Administrator\Desktop\ultralytics-main
Compress-Archive -Path ultralytics -DestinationPath ultralytics_backup.zip
```

### 上传到远程:

使用 VSCode/Cursor 拖拽上传 `ultralytics_backup.zip`

### 在远程服务器:

```bash
cd /root/autodl-tmp/ultralytics-main

# 备份当前版本（可选）
mv ultralytics ultralytics_broken

# 解压
unzip ultralytics_backup.zip

# 清理缓存
rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache

# 测试
python test_import.py
```

## 方法4: 使用 SCP（单个文件）

在本地 PowerShell 中：

```powershell
# 上传关键文件
scp C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\utils\tal.py root@<server-ip>:/root/autodl-tmp/ultralytics-main/ultralytics/utils/

scp C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\utils\loss.py root@<server-ip>:/root/autodl-tmp/ultralytics-main/ultralytics/utils/

scp C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\nn\modules\head.py root@<server-ip>:/root/autodl-tmp/ultralytics-main/ultralytics/nn/modules/

scp C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\nn\tasks.py root@<server-ip>:/root/autodl-tmp/ultralytics-main/ultralytics/nn/
```

## 推荐顺序

1. ✅ **先试** `python rollback_to_old_version.py`（使用备份）
2. ✅ **再试** `git checkout -- .`（如果有 git）
3. ✅ **最后** 使用方法3（压缩上传完整目录）


## 方法1: 使用 VSCode/Cursor 的同步功能

1. **在 Cursor 中连接到远程服务器**
2. **选择要恢复的文件**（从本地工作目录）
3. **右键 → 上传到远程**

## 方法2: 使用 rsync（命令行）

在本地 PowerShell 中执行：

```powershell
# 同步 utils 目录
rsync -avz --progress C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\utils\ root@<server-ip>:/root/autodl-tmp/ultralytics-main/ultralytics/utils/

# 同步 nn 目录
rsync -avz --progress C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\nn\ root@<server-ip>:/root/autodl-tmp/ultralytics-main/ultralytics/nn/
```

## 方法3: 压缩上传（推荐）

### 在本地（PowerShell）:

```powershell
# 压缩 ultralytics 目录
cd C:\Users\Administrator\Desktop\ultralytics-main
Compress-Archive -Path ultralytics -DestinationPath ultralytics_backup.zip
```

### 上传到远程:

使用 VSCode/Cursor 拖拽上传 `ultralytics_backup.zip`

### 在远程服务器:

```bash
cd /root/autodl-tmp/ultralytics-main

# 备份当前版本（可选）
mv ultralytics ultralytics_broken

# 解压
unzip ultralytics_backup.zip

# 清理缓存
rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache

# 测试
python test_import.py
```

## 方法4: 使用 SCP（单个文件）

在本地 PowerShell 中：

```powershell
# 上传关键文件
scp C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\utils\tal.py root@<server-ip>:/root/autodl-tmp/ultralytics-main/ultralytics/utils/

scp C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\utils\loss.py root@<server-ip>:/root/autodl-tmp/ultralytics-main/ultralytics/utils/

scp C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\nn\modules\head.py root@<server-ip>:/root/autodl-tmp/ultralytics-main/ultralytics/nn/modules/

scp C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\nn\tasks.py root@<server-ip>:/root/autodl-tmp/ultralytics-main/ultralytics/nn/
```

## 推荐顺序

1. ✅ **先试** `python rollback_to_old_version.py`（使用备份）
2. ✅ **再试** `git checkout -- .`（如果有 git）
3. ✅ **最后** 使用方法3（压缩上传完整目录）

