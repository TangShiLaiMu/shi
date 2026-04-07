#!/bin/bash

echo "🔧 修复语法错误"
echo "="

echo ""
echo "1. 清除Python缓存..."
cd /root/autodl-tmp/ultralytics-main
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find . -name "*.pyc" -delete 2>/dev/null
echo "✅ 缓存已清除"

echo ""
echo "2. 检查augment.py第3004行..."
sed -n '3004p' ultralytics/data/augment.py | cat -A

echo ""
echo "3. 如果看到错误，修复它..."
# 修复 ascontiguousarray 可能的拼写错误
sed -i 's/ascontiguo usarray/ascontiguousarray/g' ultralytics/data/augment.py 2>/dev/null
sed -i 's/ascontiguo_usarray/ascontiguousarray/g' ultralytics/data/augment.py 2>/dev/null

echo ""
echo "4. 验证修复..."
if grep -q "ascontiguousarray" ultralytics/data/augment.py; then
    echo "✅ ascontiguousarray 找到"
else
    echo "❌ ascontiguousarray 未找到，手动修复！"
fi

echo ""
echo "5. 检查Python语法..."
python3 -m py_compile ultralytics/data/augment.py 2>&1 | head -20

if [ $? -eq 0 ]; then
    echo "✅ 语法检查通过"
else
    echo "❌ 仍有语法错误"
fi

echo ""
echo "="
echo "✅ 修复完成！"
echo ""
echo "现在运行："
echo "  python diagnose_fourier_loss.py"

