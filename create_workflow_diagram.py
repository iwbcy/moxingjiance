import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import matplotlib

# 设置中文字体支持
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def create_liver_segmentation_workflow():
    # 创建画布
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # 设置标题
    plt.title('肝脏肿瘤分割项目优化流程图', fontsize=18, fontweight='bold')
    
    # 定义颜色
    colors = ['#5DA5DA', '#FAA43A', '#60BD68', '#F17CB0', '#B2912F']
    
    # 定义阶段和每个阶段的内容
    stages = ['数据预处理', '网络架构优化', '训练策略优化', '评估与可视化', '部署与应用']
    
    stage_contents = [
        ['2.5D切片格式', '数据增强与标准化', 'NPY高效存储', '智能切片采样'],
        ['轻量级UNet++', '深度可分离卷积', '减少网络深度', '降低特征通道数'],
        ['BCEWithLogitsLoss', '增大batch size', '优化数据加载', '自动检查点恢复'],
        ['Dice系数', 'IoU评估', 'Hausdorff距离', '分割结果可视化'],
        ['临床工作流集成', '轻量级部署', '性能监控', '多指标评估']
    ]
    
    # 绘制流程图
    box_width = 2.0
    box_height = 3.0
    gap = 0.5
    
    for i, (stage, content) in enumerate(zip(stages, stage_contents)):
        # 绘制主要阶段框
        x = i * (box_width + gap)
        rect = patches.Rectangle((x, 0), box_width, 1.0, 
                                linewidth=2, edgecolor='black', facecolor=colors[i], alpha=0.7)
        ax.add_patch(rect)
        ax.text(x + box_width/2, 0.5, stage, ha='center', va='center', fontsize=12, fontweight='bold')
        
        # 绘制内容框
        for j, item in enumerate(content):
            y = -1.5 - j * 0.8
            item_rect = patches.Rectangle((x, y), box_width, 0.6, 
                                        linewidth=1, edgecolor='black', facecolor=colors[i], alpha=0.5)
            ax.add_patch(item_rect)
            ax.text(x + box_width/2, y + 0.3, item, ha='center', va='center', fontsize=10)
        
        # 绘制连接线
        if i < len(stages) - 1:
            arrow = patches.FancyArrowPatch((x + box_width, 0.5), (x + box_width + gap, 0.5),
                                          mutation_scale=15, linewidth=1, arrowstyle='->', color='black')
            ax.add_patch(arrow)
    
    # 设置坐标轴范围和隐藏坐标轴
    ax.set_xlim(-0.5, len(stages) * (box_width + gap) - 0.5)
    ax.set_ylim(-6, 1.5)
    ax.axis('off')
    
    # 添加底部说明
    ax.text(len(stages) * (box_width + gap) / 2, -5.5, 
            '优化重点：轻量级模型设计 + 高效数据处理 + 训练加速', 
            ha='center', fontsize=12, fontweight='bold', bbox=dict(facecolor='white', alpha=0.5))
    
    # 保存图片
    plt.tight_layout()
    plt.savefig('liver_segmentation_workflow.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("流程图已保存为 'liver_segmentation_workflow.png'")


def create_technical_roadmap():
    # 创建画布
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # 设置标题
    plt.title('肝脏肿瘤分割项目技术路线图', fontsize=18, fontweight='bold')
    
    # 定义颜色
    colors = ['#5DA5DA', '#60BD68', '#F17CB0', '#B2912F', '#B276B2']
    
    # 定义技术领域和对应的技术点
    domains = ['数据预处理', '网络架构', '损失函数', '训练优化', '评估与应用']
    
    techniques = [
        ['2.5D切片格式', 'NPY高效存储', '多样化数据增强', '智能切片采样', 'NIFTI格式处理'],
        ['轻量级UNet++', '深度可分离卷积', '特征通道减半', '减少网络深度', '1x1卷积降维'],
        ['BCEWithLogitsLoss', '内置Sigmoid函数', 'Dice Loss', 'Focal Loss', '组合损失函数'],
        ['增大batch size', '增加工作线程数', 'persistent_workers', 'prefetch_factor=2', '自动检查点恢复'],
        ['多指标评估', '分割结果可视化', '性能监控', '训练速度对比', '轻量级部署']
    ]
    
    # 绘制技术路线图
    column_width = 2.0
    row_height = 6.0
    
    for i, (domain, techs) in enumerate(zip(domains, techniques)):
        # 绘制领域列
        x = i * column_width
        rect = patches.Rectangle((x, 0), column_width, row_height, 
                                linewidth=2, edgecolor='black', facecolor=colors[i], alpha=0.2)
        ax.add_patch(rect)
        ax.text(x + column_width/2, row_height + 0.3, domain, ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        # 绘制技术点
        for j, tech in enumerate(techs):
            y = row_height - (j + 1) * (row_height / (len(techs) + 1))
            circle = plt.Circle((x + column_width/2, y), 0.15, color=colors[i])
            ax.add_patch(circle)
            ax.text(x + column_width/2 + 0.25, y, tech, ha='left', va='center', fontsize=10)
            
            # 只在中间位置绘制一个曲线连接线
            if i > 0 and j == 2:  # 只在中间位置绘制箭头
                # 计算中间位置
                mid_y = row_height / 2
                arrow = patches.FancyArrowPatch((x - column_width/2, mid_y), (x + column_width/2, mid_y),
                                             connectionstyle="arc3,rad=0.2", 
                                             mutation_scale=15, linewidth=2, arrowstyle='->', color='black')
                ax.add_patch(arrow)
    
    # 设置坐标轴范围和隐藏坐标轴
    ax.set_xlim(-0.5, len(domains) * column_width + 0.5)
    ax.set_ylim(-0.5, row_height + 1)
    ax.axis('off')
    
    # 添加底部标签
    ax.text(len(domains) * column_width / 2, -0.3, 
            '优化方向：计算效率 ← → 分割精度', 
            ha='center', fontsize=12, fontweight='bold', bbox=dict(facecolor='white', alpha=0.5))
    
    # 保存图片
    plt.tight_layout()
    plt.savefig('liver_segmentation_roadmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("技术路线图已保存为 'liver_segmentation_roadmap.png'")


if __name__ == "__main__":
    create_liver_segmentation_workflow()
    create_technical_roadmap()
    print("两张流程图已成功生成！")
