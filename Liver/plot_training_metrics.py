import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# 读取训练日志
log_path = 'results/training_log.csv'
df = pd.read_csv(log_path)

# 创建带有两个y轴的子图
fig = make_subplots(rows=2, cols=1, 
                    subplot_titles=("损失值曲线", "评估指标曲线"),
                    vertical_spacing=0.15,
                    shared_xaxes=True)

# 添加训练损失和验证损失曲线到第一个子图
fig.add_trace(
    go.Scatter(x=df['epoch'], y=df['train_loss'], mode='lines+markers', name='训练损失'),
    row=1, col=1
)

fig.add_trace(
    go.Scatter(x=df['epoch'], y=df['val_loss'], mode='lines+markers', name='验证损失'),
    row=1, col=1
)

# 添加Dice系数和IoU曲线到第二个子图
fig.add_trace(
    go.Scatter(x=df['epoch'], y=df['val_dice'], mode='lines+markers', name='Dice系数'),
    row=2, col=1
)

fig.add_trace(
    go.Scatter(x=df['epoch'], y=df['val_miou'], mode='lines+markers', name='平均IoU'),
    row=2, col=1
)

# 更新布局
fig.update_layout(
    title='scSE_UNet2D 肝脏分割模型训练指标',
    height=800,
    width=1000,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    template='plotly_white'
)

# 更新x轴和y轴标签
fig.update_xaxes(title_text="训练轮次 (Epoch)", row=2, col=1)
fig.update_yaxes(title_text="损失值", row=1, col=1)
fig.update_yaxes(title_text="评估指标值", row=2, col=1)

# 保存为HTML文件以便交互使用
html_path = 'results/training_metrics.html'
fig.write_html(html_path)

print(f"交互式图表已保存至: {os.path.abspath(html_path)}")

# 显示图表（如果在支持的环境中运行）
fig.show()
