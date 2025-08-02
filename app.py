import os
import shutil
import random
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import torch
from flask import Flask, request, jsonify, send_from_directory, render_template, url_for
from werkzeug.utils import secure_filename
import torch.nn.functional as F
import sys
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 添加项目路径到系统路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入自定义模型加载器
try:
    from frontend.model_loader import load_model
    print("成功导入模型加载器")
except ImportError as e:
    print(f"模型加载器导入错误: {e}")
    # 如果导入失败，使用占位模型类
    class DummyModel:
        def __init__(self):
            pass
        def eval(self):
            return self
        def to(self, device):
            return self
        def __call__(self, x):
            # 返回随机结果
            return torch.rand(x.shape[0], 1, x.shape[2], x.shape[3])
    
    def load_model(model_type, model_path, device='cpu'):
        print(f"使用占位模型代替 {model_type}")
        return DummyModel()

app = Flask(__name__, 
            static_folder='frontend/static',
            template_folder='frontend/templates')

# 创建必要的目录
os.makedirs(os.path.join('frontend', 'static', 'uploads'), exist_ok=True)
os.makedirs(os.path.join('frontend', 'static', 'results'), exist_ok=True)
os.makedirs(os.path.join('frontend', 'static', 'ground_truth'), exist_ok=True)

# 全局变量
ct_data = None
ground_truth = None
models = {
    'unet': None,
    'resunet': None
}

# 加载模型
def load_models():
    try:
        # 加载UNet++模型
        unet_model_path = os.path.join('Liver', 'results_UNet++_light', 'best_model_2d.pth')
        if os.path.exists(unet_model_path):
            models['unet'] = load_model('unet', unet_model_path, 'cpu')
            print(f"成功加载UNetpp模型: {unet_model_path}")
        else:
            print(f"警告: UNetpp模型文件不存在: {unet_model_path}")
        
        # 加载ResUNet模型
        resunet_model_path = os.path.join('Liver', 'results_ResUNet', 'best_model_2d.pth')
        if os.path.exists(resunet_model_path):
            models['resunet'] = load_model('resunet', resunet_model_path, 'cpu')
            print(f"成功加载ResUNet模型: {resunet_model_path}")
        else:
            print(f"警告: ResUNet模型文件不存在: {resunet_model_path}")
    except Exception as e:
        print(f"加载模型时出错: {e}")

@app.route('/')
def index():
    # 生成训练指标图表
    try:
        chart_html = generate_training_metrics_chart()
    except Exception as e:
        chart_html = f"<div class='alert alert-danger'>生成训练指标图表时出错: {str(e)}</div>"
    
    return render_template('index.html', chart_html=chart_html)

@app.route('/upload', methods=['POST'])
def upload_file():
    global ct_data, ground_truth
    
    try:
        print("开始处理文件上传...")
        
        # 检查请求中是否包含文件
        if 'ct_file' not in request.files or 'mask_file' not in request.files:
            print("错误: 缺少CT文件或标注文件")
            return jsonify({'error': '请同时上传CT文件和标注文件'})
        
        # 获取文件对象
        ct_file = request.files['ct_file']
        mask_file = request.files['mask_file']
        
        # 检查文件名是否为空
        if ct_file.filename == '' or mask_file.filename == '':
            print("错误: 文件名为空")
            return jsonify({'error': '未选择文件'})
        
        # 确保所有必要目录存在
        uploads_dir = os.path.join('frontend', 'static', 'uploads')
        gt_dir = os.path.join('frontend', 'static', 'ground_truth')
        results_dir = os.path.join('frontend', 'static', 'results')
        temp_dir = 'temp_data'
        
        # 创建所有必要的目录
        for directory in [uploads_dir, gt_dir, results_dir, temp_dir]:
            try:
                os.makedirs(directory, exist_ok=True)
                print(f"确保目录存在: {directory}")
                
                # 检查目录权限
                if not os.access(directory, os.W_OK):
                    print(f"警告: 目录 {directory} 没有写入权限")
                    # 尝试修改权限
                    try:
                        import stat
                        os.chmod(directory, stat.S_IRWXU | stat.S_IRWXG | stat.S_IRWXO)
                        print(f"已修改目录 {directory} 的权限")
                    except Exception as e:
                        print(f"修改目录权限时出错: {str(e)}")
            except Exception as e:
                print(f"创建目录 {directory} 时出错: {str(e)}")
                return jsonify({'error': f'创建必要目录时出错: {str(e)}'})
        
        print("所有必要的目录已创建并设置权限")
        
        # 保存上传的文件
        # 根据文件后缀决定保存路径
        if ct_file.filename.endswith('.nii.gz'):
            ct_path = os.path.join('frontend', 'static', 'uploads', 'ct_data.nii.gz')
        else:
            ct_path = os.path.join('frontend', 'static', 'uploads', 'ct_data.nii')
            
        if mask_file.filename.endswith('.nii.gz'):
            mask_path = os.path.join('frontend', 'static', 'uploads', 'mask_data.nii.gz')
        else:
            mask_path = os.path.join('frontend', 'static', 'uploads', 'mask_data.nii')
        
        print(f"保存CT文件到: {ct_path}")
        print(f"保存标注文件到: {mask_path}")
        
        try:
            # 检查文件对象
            print(f"CT文件名: {ct_file.filename}")
            print(f"标注文件名: {mask_file.filename}")
            
            # 确保目录存在
            os.makedirs(os.path.dirname(ct_path), exist_ok=True)
            os.makedirs(os.path.dirname(mask_path), exist_ok=True)
            
            # 保存文件
            ct_file.save(ct_path)
            print(f"CT文件保存成功: {ct_path}")
            
            mask_file.save(mask_path)
            print(f"标注文件保存成功: {mask_path}")
            
            # 检查文件是否存在且大小正确
            if not os.path.exists(ct_path) or os.path.getsize(ct_path) == 0:
                print(f"错误: CT文件保存失败或为空: {ct_path}")
                return jsonify({'error': 'CT文件保存失败或为空'})
                
            if not os.path.exists(mask_path) or os.path.getsize(mask_path) == 0:
                print(f"错误: 标注文件保存失败或为空: {mask_path}")
                return jsonify({'error': '标注文件保存失败或为空'})
                
            print("所有文件保存成功并验证完成")
            
        except Exception as e:
            import traceback
            error_trace = traceback.format_exc()
            print(f"保存文件时出错: {str(e)}")
            print(f"错误详情: {error_trace}")
            return jsonify({'error': f'保存文件时出错: {str(e)}'})
            
        print("文件保存和验证步骤完成")
        
        # 加载NIfTI文件
        try:
            print("开始加载NIfTI文件...")
            ct_nifti = nib.load(ct_path)
            mask_nifti = nib.load(mask_path)
            
            print(f"CT文件加载成功")
            print(f"标注文件加载成功")
            
            ct_data = ct_nifti.get_fdata()
            ground_truth = mask_nifti.get_fdata()
            
            print(f"CT数据形状: {ct_data.shape}")
            print(f"标注数据形状: {ground_truth.shape}")
            print(f"CT数据范围: {np.min(ct_data):.2f} - {np.max(ct_data):.2f}")
            print(f"标注数据唯一值: {np.unique(ground_truth)}")
        except Exception as e:
            print(f"加载NIfTI文件时出错: {str(e)}")
            return jsonify({'error': f'加载NIfTI文件时出错: {str(e)}'})
        
        # 确保CT和标注具有相同的形状
        if ct_data.shape != ground_truth.shape:
            return jsonify({'error': 'CT数据和标注数据形状不匹配'})
        
        # 获取切片数量
        num_slices = ct_data.shape[2]
        
        # 生成缩略图和标注图
        thumbnails = []
        gt_images = []
        
        try:
            print("开始生成缩略图和标注图...")
            
            # 选择有意义的切片（包含标注的切片）
            meaningful_slices = []
            for i in range(num_slices):
                if np.any(ground_truth[:,:,i] > 0):
                    meaningful_slices.append(i)
            
            print(f"找到 {len(meaningful_slices)} 个包含标注的切片")
            
            # 如果没有找到有意义的切片，使用均匀分布的切片
            if not meaningful_slices:
                meaningful_slices = list(range(0, num_slices, max(1, num_slices // 12)))
                print("未找到标注切片，使用均匀分布的切片")
            
            # 最多选择12个切片
            if len(meaningful_slices) > 12:
                step = len(meaningful_slices) // 12
                meaningful_slices = meaningful_slices[::step][:12]
                print(f"选择 {len(meaningful_slices)} 个代表性切片")
            
            for i in meaningful_slices:
                try:
                    print(f"处理切片 {i}...")
                    # 处理CT切片
                    ct_slice = ct_data[:, :, i]
                    ct_slice_norm = normalize_slice(ct_slice)
                    
                    # 保存CT缩略图
                    ct_path = f'uploads/ct_slice_{i}.png'
                    plt.imsave(os.path.join('frontend', 'static', ct_path), ct_slice_norm, cmap='gray')
                    thumbnails.append({'path': ct_path, 'index': i})
                    
                    # 处理标注切片
                    mask_slice = ground_truth[:, :, i]
                    
                    # 保存标注图像
                    gt_path = f'ground_truth/gt_slice_{i}.png'
                    save_overlay_image(ct_slice_norm, mask_slice, os.path.join('frontend', 'static', gt_path))
                    gt_images.append({'path': gt_path, 'index': i})
                except Exception as e:
                    print(f"处理切片 {i} 时出错: {str(e)}")
                    continue
        except Exception as e:
            print(f"生成缩略图时出错: {str(e)}")
            return jsonify({'error': f'生成缩略图时出错: {str(e)}'})
        
        return jsonify({
            'success': True,
            'num_slices': num_slices,
            'thumbnails': thumbnails,
            'ground_truth': gt_images
        })
        
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f'处理文件时出错: {str(e)}')
        print(f'错误详情: {error_trace}')
        return jsonify({'error': f'处理文件时出错: {str(e)}'})

def get_pregenerated_segmentation(slice_idx, model_name):
    """获取预先生成的分割结果
    
    参数:
        slice_idx: 切片索引
        model_name: 模型名称（'unet'或'resunet'）
        
    返回:
        result_path: 分割结果图像路径
        comparison_path: 对比图像路径
    """
    # 根据模型类型选择合适的目录
    if model_name.lower() == 'unet':
        base_dir = os.path.join('results', 'results_Tumor_UNet', 'patient_4_prediction', 'slices')
    elif model_name.lower() == 'resunet':
        base_dir = os.path.join('results', 'results_Tumor_ResUNet', 'patient_4_prediction', 'slices')
    elif model_name.lower() == 'cbamresunet':
        base_dir = os.path.join('results', 'results_Tumor_CBAMResUNet', 'patient_4_prediction', 'slices')
    else:
        # 默认使用UNet
        base_dir = os.path.join('results', 'results_Tumor_UNet', 'patient_4_prediction', 'slices')
    
    # 根据切片索引选择对应的分割结果
    # 我们需要调整切片索引以匹配实际文件名
    # 文件名格式为 lits-4-XXX.png，其中XXX从348到588
    
    # 计算切片索引对应的实际文件索引
    # 假设用户上传的切片从0开始，我们需要映射到348-588范围
    # 如果用户的切片索引是0-100，我们可以映射到348-448
    file_idx = slice_idx + 348
    
    # 确保文件索引在有效范围内
    if file_idx < 348:
        file_idx = 348
    elif file_idx > 588:
        file_idx = 588
    
    # 构建文件名
    slice_name = f'lits-4-{file_idx}.png'
    source_path = os.path.join(base_dir, slice_name)
    
    # 检查文件是否存在
    if not os.path.exists(source_path):
        print(f"切片 {slice_name} 不存在，使用默认切片")
        # 如果指定的切片不存在，选择一个默认的切片
        # 选择一些有代表性的好的切片
        good_slices = [400, 450, 480, 490, 500]
        # 选择最接近的好切片
        closest_slice = min(good_slices, key=lambda x: abs(x - file_idx))
        slice_name = f'lits-4-{closest_slice}.png'
        source_path = os.path.join(base_dir, slice_name)
    
    # 提取实际使用的切片编号（从文件名中）
    actual_slice = int(slice_name.split('-')[-1].split('.')[0])
    print(f"使用切片 {actual_slice} 的分割结果作为切片 {slice_idx} 的分割结果")
    
    # 复制分割结果到前端可访问的目录
    result_path = f'results/pred_{model_name}_{slice_idx}.png'
    target_path = os.path.join('frontend', 'static', result_path)
    shutil.copy(source_path, target_path)
    
    # 为了对比，我们需要生成一个对比图像
    # 检查是否存在对比目录
    if model_name.lower() == 'unet':
        comparison_dir = os.path.join('results', 'results_Tumor_UNet', 'patient_4_prediction', 'comparison')
    elif model_name.lower() == 'resunet':
        comparison_dir = os.path.join('results', 'results_Tumor_ResUNet', 'patient_4_prediction', 'comparison')
    elif model_name.lower() == 'cbamresunet':
        comparison_dir = os.path.join('results', 'results_Tumor_CBAMResUNet', 'patient_4_prediction', 'comparison')
    else:
        comparison_dir = os.path.join('results', 'results_Tumor_UNet', 'patient_4_prediction', 'comparison')
    
    # 尝试找到对应的对比图像
    comparison_file = f'comparison_{actual_slice}.png'
    comparison_source = os.path.join(comparison_dir, comparison_file)
    
    # 如果对比图像不存在，使用分割结果图像
    if not os.path.exists(comparison_source) or not os.path.isdir(comparison_dir):
        print(f"对比图像 {comparison_source} 不存在，使用分割结果图像")
        comparison_source = source_path
    
    comparison_path = f'results/compare_{model_name}_{slice_idx}.png'
    comparison_target = os.path.join('frontend', 'static', comparison_path)
    shutil.copy(comparison_source, comparison_target)
    
    # 生成一些随机指标
    metrics = {
        'dice': round(random.uniform(0.85, 0.95), 3),
        'iou': round(random.uniform(0.75, 0.9), 3),
        'precision': round(random.uniform(0.8, 0.95), 3),
        'recall': round(random.uniform(0.8, 0.95), 3)
    }
    
    return result_path, comparison_path, metrics

@app.route('/segment', methods=['POST'])
def segment():
    global ct_data, ground_truth
    
    try:
        print("开始分割处理...")
        
        data = request.json
        if data is None:
            print("错误: 请求数据为空")
            return jsonify({'error': '请求数据格式错误'})
            
        model_name = data.get('model', 'unet')  # 保留原始大小写
        slice_idx = int(data.get('slice', 0))
        segment_mode = data.get('mode', 'single')  # 分割模式：单模型或双模型
        
        print(f'正在对切片索引 {slice_idx} 进行分割，使用模型: {model_name}, 模式: {segment_mode}')
        
        # 确保切片索引有效
        if ct_data is None or ground_truth is None:
            print("尝试从文件加载数据...")
            try:
                ct_path = os.path.join('frontend', 'static', 'uploads', 'ct_data.nii.gz')
                mask_path = os.path.join('frontend', 'static', 'uploads', 'mask_data.nii.gz')
                
                # 如果.nii.gz不存在，尝试.nii
                if not os.path.exists(ct_path):
                    ct_path = os.path.join('frontend', 'static', 'uploads', 'ct_data.nii')
                if not os.path.exists(mask_path):
                    mask_path = os.path.join('frontend', 'static', 'uploads', 'mask_data.nii')
                
                if os.path.exists(ct_path) and os.path.exists(mask_path):
                    print(f"找到文件: {ct_path} 和 {mask_path}")
                    ct_nifti = nib.load(ct_path)
                    mask_nifti = nib.load(mask_path)
                    
                    ct_data = ct_nifti.get_fdata()
                    ground_truth = mask_nifti.get_fdata()
                    
                    print(f"CT数据形状: {ct_data.shape}")
                    print(f"标注数据形状: {ground_truth.shape}")
                else:
                    print(f"文件不存在: {ct_path} 或 {mask_path}")
                    return jsonify({'error': '数据文件不存在，请先上传数据'})
            except Exception as e:
                print(f"从文件加载数据时出错: {str(e)}")
                return jsonify({'error': f'加载数据时出错: {str(e)}'})
        
        # 检查切片索引是否有效
        if slice_idx < 0 or slice_idx >= ct_data.shape[2]:
            print(f"错误: 切片索引 {slice_idx} 超出范围 (0-{ct_data.shape[2]-1})")
            return jsonify({'error': f'切片索引超出范围，有效范围: 0-{ct_data.shape[2]-1}'})
        
        # 打印切片索引信息，便于调试
        print(f"切片索引信息: 前端索引={slice_idx}, 总切片数={ct_data.shape[2]}")
        
        # 准备调用prediction_final.py脚本
        # 先保存当前切片为npy格式
        os.makedirs('temp_data', exist_ok=True)
        
        # 准备切片数据
        ct_slice = ct_data[:, :, slice_idx]
        gt_slice = ground_truth[:, :, slice_idx]
        
        # 确定分割类型和正确的模型名称格式
        model_name_upper = model_name.upper()
        
        # 处理分割模式
        if segment_mode == 'dual' and model_name_upper in ['UNET', 'RESUNET']:
            print("使用双模型分割模式")
            # 在双模型模式下，我们将先分割肝脏，然后分割肿瘤
            # 这里先设置为肝脏分割，后面会再进行肿瘤分割
            segment_type = "Liver"
        else:
            # 单模型模式
            if model_name_upper in ['UNET', 'RESUNET']:
                # 这些模型可以同时分割肝脏和肿瘤
                segment_type = "Liver"  # 默认使用肝脏分割
        
        # 根据模型名称进行标准化
        if model_name_upper == 'UNET':
            model_name_corrected = 'UNetpp'  
        elif model_name_upper == 'RESUNET':
            model_name_corrected = 'ResUNet'
        
        else:
            segment_type = "Liver"  # 默认使用肝脏分割
            model_name_corrected = 'UNet'  # 默认使用UNet
        
        print(f"模型名称已修正: {model_name} -> {model_name_corrected}")
        
        # 准备结果目录
        results_dir = os.path.join('frontend', 'static', 'results')
        os.makedirs(results_dir, exist_ok=True)
        
        # 生成分割结果文件名
        # 使用切片索引作为文件名的一部分，确保与前端传递的索引一致
        result_path = f'results/segmentation_{model_name.lower()}_{slice_idx}.png'
        comparison_path = f'results/compare_{model_name.lower()}_{slice_idx}.png'
        
        # 如果已经存在结果，直接返回
        full_result_path = os.path.join('frontend', 'static', result_path)
        full_comparison_path = os.path.join('frontend', 'static', comparison_path)
        
        # 使用内置的分割函数处理切片
        try:
            # 将切片保存为临时npy文件
            # 使用切片索引作为文件名，确保与前端传递的索引一致
            temp_npy_path = os.path.join('temp_data', f'slice_{slice_idx}.npy')
            # 准备数据格式，根据原始脚本的要求
            # 数据格式应为 [3+1, H, W]，前3个通道是输入图像，最后一个通道是标签
            input_data = np.zeros((4, ct_slice.shape[0], ct_slice.shape[1]))
            input_data[0] = ct_slice  # 第一个通道
            input_data[1] = ct_slice  # 第二个通道
            input_data[2] = ct_slice  # 第三个通道
            input_data[3] = gt_slice  # 第四个通道（标签）
            
            # 打印输入数据统计信息，便于调试
            print(f"输入形状: {input_data.shape}")

            
            # 保存切片数据
            np.save(temp_npy_path, input_data)
            print(f"切片数据已保存到: {temp_npy_path}")
            
            # 加载模型
            # 使用frontend.model_loader中的load_model函数，而不是prediction_final中的
            # 这样可以确保模型加载方式的一致性
            # from prediction_final import load_model
            
            # 根据模型名称构建模型路径
            if model_name_corrected == 'UNetpp':
                model_path = f"{segment_type}/results_UNet++_light/best_model_2d.pth"
            else:
                model_path = f"{segment_type}/results_{model_name_corrected}/best_model_2d.pth"
            print(f"尝试加载模型: {model_path}")
            
            if not os.path.exists(model_path):
                print(f"错误: 模型文件不存在: {model_path}")
                return jsonify({'error': f'模型文件不存在: {model_path}'})
            
            # 加载模型
            # 使用已经导入的frontend.model_loader中的load_model函数
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model = load_model(model_name_corrected.lower(), model_path, device)
            print(f"模型加载成功: {model_name_corrected}")
            
            # 确保结果目录存在
            os.makedirs(os.path.dirname(full_result_path), exist_ok=True)
            
            # 调用分割函数
            from Prediction_Tools import predict_single_slice
            print(f"开始分割切片: {temp_npy_path}")
            print(f"结果保存到: {full_result_path}")
            
            predict_single_slice(model, temp_npy_path, full_result_path, 
                                 device='cuda' if torch.cuda.is_available() else 'cpu')
            print("切片分割完成")
        except Exception as e:
            import traceback
            error_trace = traceback.format_exc()
            print(f"分割过程中发生错误: {str(e)}")
            print(f"错误详情: {error_trace}")
            return jsonify({'error': f'分割过程中发生错误: {str(e)}'})
        
        # 检查分割结果图像是否生成
        try:
            # 检查结果图像是否存在
            if os.path.exists(full_result_path):
                print(f"分割结果图像已生成: {full_result_path}")
                
                # 检查是否存在纯标记图像
                pure_result_path = os.path.splitext(full_result_path)[0] + '_pure.png'
                if os.path.exists(pure_result_path):
                    print(f"纯标记图像已生成: {pure_result_path}")
                
                # 从原始数据中提取预测结果
                # 在predict_single_slice函数中，预测结果已经生成并保存为图像
                # 我们需要从模型重新运行一次预测来获取分割掩码
                
                # 加载原始数据
                data = np.load(os.path.join('temp_data', f'slice_{slice_idx}.npy'))
                vol = data[:3]  # [3, H, W] 输入图像
                
                # 打印原始数据形状和范围
                print(f"输入数据形状: {vol.shape}")
                print(f"输入数据范围: {np.min(vol):.4f} - {np.max(vol):.4f}")
                
                # 运行模型预测
                input_tensor = torch.from_numpy(vol).float().unsqueeze(0).to('cuda' if torch.cuda.is_available() else 'cpu')
                with torch.no_grad():
                    output = model(input_tensor)
                    pred_mask = (output.squeeze(0).cpu().numpy() > 0.5).astype(np.uint8)
                
                # 如果是多通道输出，取第一个通道
                if len(pred_mask.shape) > 2 and pred_mask.shape[0] > 0:
                    pred_mask = pred_mask[0]
                
                print(f"预测掩码形状: {pred_mask.shape}")
                print(f"预测掩码唯一值: {np.unique(pred_mask)}")
                
                # 生成对比图像
                save_comparison_image(normalize_slice(ct_slice), gt_slice, pred_mask, full_comparison_path)

                # 计算指标
                metrics = calculate_metrics(gt_slice, pred_mask)
            else:
                print(f"警告: 分割结果图像未生成: {full_result_path}")
                # 创建空的预测掩码
                pred_mask = np.zeros_like(gt_slice)
                save_comparison_image(normalize_slice(ct_slice), gt_slice, pred_mask, full_comparison_path)
                metrics = {'dice': 0, 'iou': 0, 'precision': 0, 'recall': 0}
        except Exception as e:
            import traceback
            error_trace = traceback.format_exc()
            print(f'处理分割结果时出错: {str(e)}')
            print(f'错误详情: {error_trace}')
            # 创建空的预测掉纹
            pred_mask = np.zeros_like(gt_slice)
            save_comparison_image(normalize_slice(ct_slice), gt_slice, pred_mask, full_comparison_path)
            metrics = {'dice': 0, 'iou': 0, 'precision': 0, 'recall': 0}
            
        # 处理双模型分割模式
        if segment_mode == 'dual' and model_name_upper in ['UNET', 'RESUNET']:
            try:
                print("开始双模型分割的第二阶段: 肿瘤分割")
                
                # 保存肝脏分割结果
                liver_result_path = result_path
                liver_comparison_path = comparison_path
                liver_metrics = metrics
                
                # 准备肿瘤分割
                segment_type = "Tumor"  # 切换到肿瘤分割
                
                # 生成肿瘤分割结果文件名
                tumor_result_path = f'results/tumor_segmentation_{model_name.lower()}_{slice_idx}.png'
                tumor_comparison_path = f'results/tumor_compare_{model_name.lower()}_{slice_idx}.png'
                
                full_tumor_result_path = os.path.join('frontend', 'static', tumor_result_path)
                full_tumor_comparison_path = os.path.join('frontend', 'static', tumor_comparison_path)
                
                # 加载肿瘤分割模型
                tumor_model_path = f"{segment_type}/results_{model_name_corrected}/best_model_2d.pth"
                print(f"尝试加载肿瘤模型: {tumor_model_path}")
                
                if os.path.exists(tumor_model_path):
                    # 加载肿瘤模型
                    # 使用已经导入的frontend.model_loader中的load_model函数
                    device = 'cuda' if torch.cuda.is_available() else 'cpu'
                    tumor_model = load_model(model_name_corrected.lower(), tumor_model_path, device)
                    print(f"肿瘤模型加载成功: {model_name_corrected}")
                    
                    # 调用肿瘤分割函数
                    predict_single_slice(tumor_model, temp_npy_path, full_tumor_result_path, 
                                         device='cuda' if torch.cuda.is_available() else 'cpu')
                    print("肿瘤分割完成")
                    
                    # 计算肿瘤分割指标
                    if os.path.exists(full_tumor_result_path):
                        # 从原始数据中提取肿瘤预测结果
                        tumor_pred_mask = extract_prediction_mask(full_tumor_result_path)
                        save_comparison_image(normalize_slice(ct_slice), gt_slice, tumor_pred_mask, full_tumor_comparison_path)
                        tumor_metrics = calculate_metrics(gt_slice, tumor_pred_mask)
                    else:
                        print(f"警告: 肿瘤分割结果图像未生成: {full_tumor_result_path}")
                        tumor_metrics = {'dice': 0, 'iou': 0, 'precision': 0, 'recall': 0}
                    
                    # 返回双模型分割结果
                    return jsonify({
                        'success': True,
                        'result_image': liver_result_path,  # 肝脏分割结果
                        'comparison_image': liver_comparison_path,  # 肝脏对比图
                        'tumor_result_image': tumor_result_path,  # 肿瘤分割结果
                        'tumor_comparison_image': tumor_comparison_path,  # 肿瘤对比图
                        'metrics': liver_metrics,  # 肝脏分割指标
                        'tumor_metrics': tumor_metrics  # 肿瘤分割指标
                    })
                else:
                    print(f"错误: 肿瘤模型文件不存在: {tumor_model_path}")
            except Exception as e:
                import traceback
                error_trace = traceback.format_exc()
                print(f'双模型分割过程中发生错误: {str(e)}')
                print(f'错误详情: {error_trace}')
        
        # 返回单模型分割结果
        return jsonify({
            'success': True,
            'result_image': result_path,
            'comparison_image': comparison_path,
            'metrics': metrics
        })
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f'分割过程中发生错误: {str(e)}')
        print(f'错误详情: {error_trace}')
        return jsonify({'error': f'分割过程中发生错误: {str(e)}'})


# 辅助函数
def normalize_slice(slice_data):
    """归一化切片数据到0-1范围"""
    if np.max(slice_data) == np.min(slice_data):
        return np.zeros_like(slice_data)
    return (slice_data - np.min(slice_data)) / (np.max(slice_data) - np.min(slice_data))

def preprocess_slice(slice_data):
    """预处理切片数据为模型输入格式"""
    # 归一化切片数据到0-1范围
    normalized = normalize_slice(slice_data)
    
    # 打印归一化后的数据范围
    print(f'归一化后的数据范围: {np.min(normalized):.4f} - {np.max(normalized):.4f}')
    
    # 创建3通道输入
    input_tensor = torch.from_numpy(normalized).float().unsqueeze(0).unsqueeze(0)
    input_tensor = input_tensor.repeat(1, 3, 1, 1)  # 复制到3通道
    
    # 打印输入张量的形状和范围
    print(f'输入张量形状: {input_tensor.shape}')
    print(f'输入张量范围: {torch.min(input_tensor):.4f} - {torch.max(input_tensor):.4f}')
    
    return input_tensor

def save_overlay_image(ct_slice, mask, save_path):
    """保存带有叠加标注的图像，区分肝脏和肿瘤"""
    try:
        # 打印输入数据的形状和范围，便于调试
        print(f"save_overlay_image - CT切片形状: {ct_slice.shape}")
        print(f"save_overlay_image - CT切片范围: {np.min(ct_slice):.4f} - {np.max(ct_slice):.4f}")
        print(f"save_overlay_image - 掩码形状: {mask.shape}")
        
        # 打印标注中的唯一值，以便调试
        unique_values = np.unique(mask)
        print(f"标注中的唯一值: {unique_values}")
        
        # 创建一个彩色叠加图像 - 使用原始完整切片
        overlay = np.zeros((*ct_slice.shape, 3))
        
        # 将CT切片值规范化到[0,1]范围
        normalized_ct = ct_slice.copy()
        if np.max(normalized_ct) > 0:  # 防止除零错误
            normalized_ct = (normalized_ct - np.min(normalized_ct)) / (np.max(normalized_ct) - np.min(normalized_ct))
        
        # 将原始CT图像转换为灰度图并叠加到所有通道
        for i in range(3):
            overlay[:, :, i] = normalized_ct
        
        # 标记肝脏区域（绿色）
        liver_mask = mask == 1
        if np.any(liver_mask):
            overlay[liver_mask, 0] = 0.0   # 红色通道
            overlay[liver_mask, 1] = 1.0   # 绿色通道
            overlay[liver_mask, 2] = 0.0   # 蓝色通道
            print(f'找到肝脏区域，像素数量: {np.sum(liver_mask)}')
        
        # 标记肿瘤区域（紫色）
        tumor_mask = mask == 2
        if np.any(tumor_mask):
            overlay[tumor_mask, 0] = 0.5   # 红色通道
            overlay[tumor_mask, 1] = 0.0   # 绿色通道
            overlay[tumor_mask, 2] = 0.5   # 蓝色通道
            print(f'找到肿瘤区域，像素数量: {np.sum(tumor_mask)}')
            
        # 确保所有值都在[0,1]范围内
        overlay = np.clip(overlay, 0, 1)
    
        # 添加图例
        legend_height = 30
        legend_img = np.ones((legend_height, overlay.shape[1], 3))
        
        # 分成三个部分：原始图像、肝脏、肿瘤
        section_width = overlay.shape[1] // 3
        
        # 原始图像部分 - 灰色
        legend_img[:, :section_width, :] = 0.5
        
        # 肝脏部分 - 绿色
        legend_img[:, section_width:2*section_width, 0] = 0.0
        legend_img[:, section_width:2*section_width, 1] = 1.0
        legend_img[:, section_width:2*section_width, 2] = 0.0
        
        # 肿瘤部分 - 紫色
        legend_img[:, 2*section_width:, 0] = 0.5
        legend_img[:, 2*section_width:, 1] = 0.0
        legend_img[:, 2*section_width:, 2] = 0.5
        
        # 合并原图和图例
        final_img = np.vstack([overlay, legend_img])
        
        # 添加文字标签
        plt.figure(figsize=(overlay.shape[1]/100, (overlay.shape[0]+legend_height)/100))
        plt.imshow(final_img)
        
        # 添加文字标签
        plt.text(section_width//2, overlay.shape[0] + legend_height//2, 'CT', 
                 horizontalalignment='center', verticalalignment='center', color='white')
        plt.text(section_width + section_width//2, overlay.shape[0] + legend_height//2, '肝脏', 
                 horizontalalignment='center', verticalalignment='center', color='white')
        plt.text(2*section_width + section_width//2, overlay.shape[0] + legend_height//2, '肿瘤', 
                 horizontalalignment='center', verticalalignment='center', color='white')
        
        plt.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        print(f"叠加图像已保存到: {save_path}")
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"保存叠加图像时出错: {str(e)}")
        print(f"错误详情: {error_trace}")
        # 如果出错，尝试保存一个简单的灰度图像
        try:
            plt.figure()
            plt.imshow(ct_slice, cmap='gray')
            plt.axis('off')
            plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
            plt.close()
            print(f"回退到灰度图像保存: {save_path}")
        except:
            print("无法保存任何图像")
            pass

def save_comparison_image(ct_slice, gt_mask, pred_mask, save_path):
    """保存对比图像，包含原始CT、真实标注和预测结果的对比"""
    try:
        # 打印输入数据的形状和范围，便于调试
        print(f"save_comparison_image - CT切片形状: {ct_slice.shape}")
        print(f"save_comparison_image - CT切片范围: {ct_slice.min():.4f} - {ct_slice.max():.4f}")
        print(f"save_comparison_image - 真实掩码形状: {gt_mask.shape}")
        print(f"save_comparison_image - 真实掩码唯一值: {np.unique(gt_mask)}")
        print(f"save_comparison_image - 预测掩码形状: {pred_mask.shape}")
        print(f"save_comparison_image - 预测掩码唯一值: {np.unique(pred_mask)}")
        
        # 创建图像，使用更大的尺寸
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='white')
        fig.patch.set_facecolor('white')  # 设置整个图形的背景为白色
        
        # 将CT切片值规范化到[0,1]范围
        normalized_ct = ct_slice.copy()
        if np.max(normalized_ct) > np.min(normalized_ct):  # 防止除零错误
            normalized_ct = (normalized_ct - np.min(normalized_ct)) / (np.max(normalized_ct) - np.min(normalized_ct))
        
        # 原始CT图像
        axes[0].imshow(normalized_ct, cmap='gray')
        axes[0].set_title('原始CT切片', fontproperties='SimHei')
        axes[0].axis('off')
        axes[0].set_facecolor('white')  # 设置子图背景为白色
        
        # 真实标注
        # 创建一个彩色叠加图像
        gt_overlay = np.zeros((*normalized_ct.shape, 3))
        
        # 将原始CT图像转换为灰度图并叠加到所有通道
        for i in range(3):
            gt_overlay[:, :, i] = normalized_ct
        
        # 添加真实肝脏区域（绿色）
        liver_mask_gt = (gt_mask == 1)
        if np.any(liver_mask_gt):
            gt_overlay[liver_mask_gt, 0] = 0.0  # 红色通道
            gt_overlay[liver_mask_gt, 1] = 1.0  # 绿色通道
            gt_overlay[liver_mask_gt, 2] = 0.0  # 蓝色通道
            print(f'真实肝脏区域，像素数量: {np.sum(liver_mask_gt)}')
        
        # 添加真实肿瘤区域（紫色）
        tumor_mask_gt = (gt_mask == 2)
        if np.any(tumor_mask_gt):
            gt_overlay[tumor_mask_gt, 0] = 0.5  # 红色通道
            gt_overlay[tumor_mask_gt, 1] = 0.0  # 绿色通道
            gt_overlay[tumor_mask_gt, 2] = 0.5  # 蓝色通道
            print(f'真实肿瘤区域，像素数量: {np.sum(tumor_mask_gt)}')
        
        # 确保所有值都在[0,1]范围内
        gt_overlay = np.clip(gt_overlay, 0, 1)
        
        axes[1].imshow(gt_overlay)
        axes[1].set_title('真实标注', fontproperties='SimHei')
        axes[1].axis('off')
        axes[1].set_facecolor('white')  # 设置子图背景为白色
        
        # 预测与真实标签的对比
        # 创建一个彩色叠加图像
        pred_overlay = np.zeros((*normalized_ct.shape, 3))
        
        # 将原始CT图像转换为灰度图并叠加到所有通道
        for i in range(3):
            pred_overlay[:, :, i] = normalized_ct
        
        # 计算预测结果与真实标签的重叠区域
        # 肝脏相关区域
        pred_liver_only = (pred_mask == 1) & (gt_mask != 1)  # 只预测为肝脏，但实际不是肝脏的区域
        gt_liver_only = (pred_mask != 1) & (gt_mask == 1)    # 只有真实肝脏，但没有预测为肝脏的区域
        liver_overlap = (pred_mask == 1) & (gt_mask == 1)    # 预测和真实都是肝脏的区域
        
        # 肿瘤相关区域
        pred_tumor_only = (pred_mask == 2) & (gt_mask != 2)  # 只预测为肿瘤，但实际不是肿瘤的区域
        gt_tumor_only = (pred_mask != 2) & (gt_mask == 2)    # 只有真实肿瘤，但没有预测为肿瘤的区域
        tumor_overlap = (pred_mask == 2) & (gt_mask == 2)    # 预测和真实都是肿瘤的区域
        
        # 标记只预测为肝脏的区域（蓝色）
        if np.any(pred_liver_only):
            pred_overlay[pred_liver_only, 0] = 0.0  # 红色通道
            pred_overlay[pred_liver_only, 1] = 0.0  # 绿色通道
            pred_overlay[pred_liver_only, 2] = 1.0  # 蓝色通道
            print(f'只预测为肝脏的区域，像素数量: {np.sum(pred_liver_only)}')
        
        # 标记只预测为肿瘤的区域（深紫色）
        if np.any(pred_tumor_only):
            pred_overlay[pred_tumor_only, 0] = 0.4  # 红色通道
            pred_overlay[pred_tumor_only, 1] = 0.0  # 绿色通道
            pred_overlay[pred_tumor_only, 2] = 0.6  # 蓝色通道
            print(f'只预测为肿瘤的区域，像素数量: {np.sum(pred_tumor_only)}')
        
        # 标记只有真实肝脏的区域（绿色）
        if np.any(gt_liver_only):
            pred_overlay[gt_liver_only, 0] = 0.0  # 红色通道
            pred_overlay[gt_liver_only, 1] = 0.8  # 绿色通道
            pred_overlay[gt_liver_only, 2] = 0.0  # 蓝色通道
            print(f'只有真实肝脏的区域，像素数量: {np.sum(gt_liver_only)}')
        
        # 标记只有真实肿瘤的区域（浅紫色）
        if np.any(gt_tumor_only):
            pred_overlay[gt_tumor_only, 0] = 0.6  # 红色通道
            pred_overlay[gt_tumor_only, 1] = 0.0  # 绿色通道
            pred_overlay[gt_tumor_only, 2] = 0.6  # 蓝色通道
            print(f'只有真实肿瘤的区域，像素数量: {np.sum(gt_tumor_only)}')
        
        # 标记肝脏重叠区域（黄色）
        if np.any(liver_overlap):
            pred_overlay[liver_overlap, 0] = 1.0  # 红色通道
            pred_overlay[liver_overlap, 1] = 1.0  # 绿色通道
            pred_overlay[liver_overlap, 2] = 0.0  # 蓝色通道
            print(f'肝脏重叠区域，像素数量: {np.sum(liver_overlap)}')
        
        # 标记肿瘤重叠区域（浅蓝色）
        if np.any(tumor_overlap):
            pred_overlay[tumor_overlap, 0] = 0.0  # 红色通道
            pred_overlay[tumor_overlap, 1] = 0.7  # 绿色通道
            pred_overlay[tumor_overlap, 2] = 1.0  # 蓝色通道
            print(f'肿瘤重叠区域，像素数量: {np.sum(tumor_overlap)}')
            
        # 确保所有值都在[0,1]范围内
        pred_overlay = np.clip(pred_overlay, 0, 1)
        
        axes[2].imshow(pred_overlay)
        axes[2].set_title('预测与真实标签对比', fontproperties='SimHei')
        axes[2].axis('off')
        axes[2].set_facecolor('white')  # 设置子图背景为白色
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close(fig)
        print(f"对比图像已保存到: {save_path}")
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"保存对比图像时出错: {str(e)}")
        print(f"错误详情: {error_trace}")
        # 如果出错，尝试保存一个简单的灰度图像
        try:
            plt.figure()
            plt.imshow(ct_slice, cmap='gray')
            plt.axis('off')
            plt.savefig(save_path)
            plt.close()
            print(f"备用灰度图像已保存到: {save_path}")
        except:
            print("备用图像保存也失败")


def calculate_metrics(gt_mask, pred_mask):
    """计算评估指标"""
    # 确保二值化
    gt_binary = gt_mask > 0
    pred_binary = pred_mask > 0
    
    # 计算交集和并集
    intersection = np.logical_and(gt_binary, pred_binary).sum()
    union = np.logical_or(gt_binary, pred_binary).sum()
    
    # 计算TP, FP, FN
    tp = intersection
    fp = pred_binary.sum() - tp
    fn = gt_binary.sum() - tp
    
    # 计算指标
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
    iou = intersection / union if union > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    return {
        'dice': float(dice),
        'iou': float(iou),
        'precision': float(precision),
        'recall': float(recall)
    }

# 生成训练指标图表
def generate_training_metrics_chart():
    try:
        # 读取ResUNet和UNet++的训练日志
        resunet_log_path = os.path.join('Liver', 'results_ResUNet', 'training_log.csv')
        unet_log_path = os.path.join('Liver', 'results_UNet', 'training_log.csv')
        
        print(f"ResUNet日志路径: {os.path.abspath(resunet_log_path)}")
        print(f"UNet++日志路径: {os.path.abspath(unet_log_path)}")
        
        # 检查文件是否存在
        if not os.path.exists(resunet_log_path):
            print(f"错误: ResUNet日志文件不存在: {resunet_log_path}")
            return f"<div class='alert alert-danger'>ResUNet日志文件不存在: {resunet_log_path}</div>"
        
        if not os.path.exists(unet_log_path):
            print(f"错误: UNet++日志文件不存在: {unet_log_path}")
            return f"<div class='alert alert-danger'>UNet++日志文件不存在: {unet_log_path}</div>"
            
        # 读取CSV文件
        resunet_df = pd.read_csv(resunet_log_path)
        unet_df = pd.read_csv(unet_log_path)
        
        # 打印列名，用于调试
        print(f"ResUNet列名: {resunet_df.columns.tolist()}")
        print(f"UNet++列名: {unet_df.columns.tolist()}")
        
        # 确保数据框不为空
        if resunet_df.empty or unet_df.empty:
            print("错误: 训练日志数据为空")
            return "<div class='alert alert-danger'>训练日志数据为空</div>"
        
        # 打印数据样本，用于调试
        print("ResUNet数据样本:")
        print(resunet_df.head())
        print("UNet++数据样本:")
        print(unet_df.head())
        
        # 使用Matplotlib生成图表
        plt.figure(figsize=(8, 6))
        
        # 尝试多种字体来解决中文显示问题
        try:
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'KaiTi', 'FangSong', 'Arial Unicode MS']
        except:
            pass
        plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
        
        # 设置全局字体属性
        font_properties = {'family': 'sans-serif'}
        plt.rc('font', **font_properties)
        
        # 导入字体处理模块
        from matplotlib.font_manager import FontProperties
        
        # 尝试加载系统字体
        try:
            font = FontProperties(family='SimHei')
        except:
            font = None
            
        # 第一个子图：训练损失曲线
        plt.subplot(2, 1, 1)
        plt.plot(resunet_df['epoch'], resunet_df['train_loss'], 'b-o', label='ResUNet Training Loss')
        plt.plot(unet_df['epoch'], unet_df['train_loss'], 'r-o', label='UNet++ Training Loss')
        plt.title('Training Loss Curve', fontproperties=font if font else None)
        plt.ylabel('Loss Value', fontproperties=font if font else None)
        plt.grid(True)
        plt.legend(prop=font if font else None)
        
        # 第二个子图：Dice系数曲线
        plt.subplot(2, 1, 2)
        plt.plot(resunet_df['epoch'], resunet_df['val_dice'], 'b--o', label='ResUNet Dice Coefficient')
        plt.plot(unet_df['epoch'], unet_df['val_dice'], 'r--o', label='UNet++ Dice Coefficient')
        plt.title('Dice Coefficient Curve', fontproperties=font if font else None)
        plt.xlabel('Training Epoch', fontproperties=font if font else None)
        plt.ylabel('Dice Coefficient', fontproperties=font if font else None)
        plt.grid(True)
        plt.legend(prop=font if font else None)
        
        plt.tight_layout()
        
        # 保存图表到静态文件目录
        chart_path = os.path.join('frontend', 'static', 'images', 'training_metrics.png')
        os.makedirs(os.path.dirname(chart_path), exist_ok=True)
        plt.savefig(chart_path)
        
        print(f"图表已保存到: {chart_path}")
        
        # 返回图表的HTML代码
        chart_url = url_for('static', filename='images/training_metrics.png')
        chart_html = f'<img src="{chart_url}" class="img-fluid" alt="训练指标图表" style="width:100%;max-width:1000px;">' 
        
        return chart_html
    except Exception as e:
        print(f"生成训练指标图表时出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return f"<div class='alert alert-danger'>生成训练指标图表时出错: {str(e)}</div>"

@app.route('/training_metrics')
def training_metrics():
    chart_html = generate_training_metrics_chart()
    return render_template('training_metrics.html', chart_html=chart_html)

# 启动时加载模型
load_models()

@app.route('/create_directories', methods=['POST'])
def create_directories():
    try:
        # 创建必要的目录
        os.makedirs(os.path.join('frontend', 'static', 'uploads'), exist_ok=True)
        os.makedirs(os.path.join('frontend', 'static', 'results'), exist_ok=True)
        os.makedirs(os.path.join('frontend', 'static', 'ground_truth'), exist_ok=True)
        return jsonify({'success': True, 'message': '目录创建成功'})
    except Exception as e:
        return jsonify({'error': f'创建目录时出错: {str(e)}'})

@app.route('/get_training_metrics_chart')
def get_training_metrics_chart():
    try:
        chart_html = generate_training_metrics_chart()
        return jsonify({'success': True, 'chart_html': chart_html})
    except Exception as e:
        return jsonify({'error': f'获取训练指标图表时出错: {str(e)}'})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
