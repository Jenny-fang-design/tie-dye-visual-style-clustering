import os
import pickle
import csv
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import umap
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from skimage.feature import hog
from skimage.color import rgb2gray
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_image_paths(folder_path):
    valid_paths = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            valid_paths.append(os.path.join(folder_path, filename))
    return valid_paths

def extract_color_hist(img_path, target_size=(256, 256)):
    try:
        with Image.open(img_path).convert('RGB') as img:
            img_array = np.array(img.resize(target_size))
            hist_features = []
            for i in range(3):
                hist, _ = np.histogram(img_array[:, :, i], bins=16, range=(0, 256))
                hist_features.extend(hist / hist.sum())
            return np.concatenate([hist_features, np.mean(img_array, axis=(0, 1)), np.std(img_array, axis=(0, 1))])
    except Exception:
        return None

def extract_color_moments(img_path, target_size=(256, 256)):
    try:
        with Image.open(img_path).convert('RGB') as img:
            img_array = np.array(img.resize(target_size)).astype(np.float32) / 255.0
            moments = []
            for i in range(3):
                channel = img_array[:, :, i]
                mean = np.mean(channel)
                std = np.std(channel)
                skew = np.mean((channel - mean) ** 3) / (std ** 3 + 1e-8)
                moments.extend([mean, std, skew])
            return np.array(moments)
    except Exception:
        return None

def extract_hog_features(img_path, target_size=(128, 128)):
    try:
        with Image.open(img_path).convert('RGB') as img:
            gray_img = rgb2gray(np.array(img.resize(target_size)))
            return hog(gray_img, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(1, 1), visualize=False)
    except Exception:
        return None

def get_cnn_model(model_type='resnet50'):
    """获取CNN模型，支持ResNet18和ResNet50"""
    if model_type == 'resnet18':
        model = models.resnet18(pretrained=True)
    elif model_type == 'resnet50':
        model = models.resnet50(pretrained=True)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    model.fc = nn.Identity()
    model.eval().to(device)
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return model, transform

def extract_all_features(image_paths):
    """提取所有特征，包括ResNet18和ResNet50"""
    resnet18, transform18 = get_cnn_model('resnet18')
    resnet50, transform50 = get_cnn_model('resnet50')
    
    # 调整顺序：传统方法在前，深度学习方法在后
    features_dict = {'Color_Hist': [], 'Color_Moments': [], 'HOG': [], 'ResNet18': [], 'ResNet50': []}
    valid_paths = []
    
    with torch.no_grad():
        for i, path in enumerate(image_paths):
            if (i+1) % 20 == 0:
                print(f"Processing: {i+1}/{len(image_paths)}")
            
            feat_color = extract_color_hist(path)
            feat_hog = extract_hog_features(path)
            feat_moments = extract_color_moments(path)
            if feat_color is None or feat_hog is None or feat_moments is None:
                continue
                
            try:
                img = Image.open(path).convert('RGB')
                
                # ResNet18特征提取
                tensor_img18 = transform18(img).unsqueeze(0).to(device)
                feat_resnet18 = resnet18(tensor_img18).squeeze().cpu().numpy()
                
                # ResNet50特征提取
                tensor_img50 = transform50(img).unsqueeze(0).to(device)
                feat_resnet50 = resnet50(tensor_img50).squeeze().cpu().numpy()
            except Exception:
                continue
                
            features_dict['Color_Hist'].append(feat_color)
            features_dict['HOG'].append(feat_hog)
            features_dict['Color_Moments'].append(feat_moments)
            features_dict['ResNet18'].append(feat_resnet18)
            features_dict['ResNet50'].append(feat_resnet50)
            valid_paths.append(path)
            
    for key in features_dict:
        features_dict[key] = np.array(features_dict[key])
    return features_dict, valid_paths

def find_elbow_k(sse_list, k_range):
    """手肘法确定最佳K值 - 严格按照手肘点计算"""
    points = np.array(list(zip(k_range, sse_list)))
    p1, p2 = points[0], points[-1]
    distances = []
    for p in points:
        num = abs((p2[1] - p1[1]) * p[0] - (p2[0] - p1[0]) * p[1] + p2[0] * p1[1] - p2[1] * p1[0])
        den = np.sqrt((p2[1] - p1[1])**2 + (p2[0] - p1[0])**2)
        distances.append(num / den)
    elbow_k = k_range[np.argmax(distances)]
    return elbow_k

def process_and_cluster(features, method_name, k_range=range(2, 8), fixed_k=None):
    if 'ResNet' in method_name:  # ResNet18和ResNet50都使用L2归一化
        processed_features = normalize(features, norm='l2')
    else:
        processed_features = StandardScaler().fit_transform(features)
    
    # PCA降维 - 保留99%累计方差贡献率
    from sklearn.decomposition import PCA
    pca = PCA(n_components=0.99, random_state=1)
    pca_features = pca.fit_transform(processed_features)
    
    n_components = pca.n_components_
    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    print(f"  Original dim: {processed_features.shape[1]} -> PCA dim: {n_components} (99% variance)")
        
    sse_list = []
    models_dict = {}
    
    # 使用PCA降维后的特征进行聚类
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=1, n_init=20).fit(pca_features)
        sse_list.append(kmeans.inertia_)
        models_dict[k] = kmeans
        
    # 使用固定K值或手肘法确定最佳K,这里是为了增加程序的鲁棒性
    # 业务逻辑：
    #  1. 先计算 k_range（比如 3-7）下的 SSE 并求手肘点 elbow_k（试探最优）
    #  2. 如果传入 fixed_k（例如 main 中固定为 5），则强制使用固定 K（用于方法间公平对比）
    #  3. 如果 fixed_k 为空，则使用自动求得的 elbow_k
    # 这样可以批量跑完后先参考 elbow_k，再用固定 K=5 做一致性结果比较和报表输出。
    elbow_k = find_elbow_k(sse_list, list(k_range))
    if fixed_k is not None:
        best_k = fixed_k
    else:
        best_k = elbow_k
    best_kmeans = models_dict[best_k]
    labels = best_kmeans.labels_
    
    # t-SNE降维 - 使用PCA后的特征
    perplexity = 30
    tsne_2d = TSNE(n_components=2, perplexity=perplexity, random_state=1, 
                   learning_rate=200, max_iter=1000).fit_transform(pca_features)
    
    # UMAP降维 - 使用PCA后的特征
    n_neighbors = min(30, pca_features.shape[0] - 1)
    umap_2d = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.01, random_state=1, 
                       spread=0.5).fit_transform(pca_features)
    
    # 评估指标 - 在PCA后的特征上计算
    sil = silhouette_score(pca_features, labels)
    ch = calinski_harabasz_score(pca_features, labels)
    db = davies_bouldin_score(pca_features, labels)
    
    return pca_features, best_k, labels, best_kmeans, tsne_2d, umap_2d, sse_list, sil, ch, db, pca, n_components, explained_variance_ratio, cumulative_variance, elbow_k

def plot_elbow_curve(method_name, k_range, sse_list, elbow_k, output_dir, fixed_k=5):
    """绘制手肘图，同时标记手肘法最佳K值和固定K值"""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # SSE曲线
    ax.plot(k_range, sse_list, 'o-', linewidth=2.5, markersize=9, color='#2E86AB')
    
    # 标记手肘法最佳K值
    ax.axvline(x=elbow_k, color='#A23B72', linestyle='--', linewidth=2.5, alpha=0.8)
    ax.scatter([elbow_k], [sse_list[list(k_range).index(elbow_k)]], 
                color='#A23B72', s=250, zorder=5, edgecolors='white', linewidth=2.5)
    ax.text(elbow_k, sse_list[list(k_range).index(elbow_k)], f'  Elbow K={elbow_k}', 
             fontsize=12, va='center', ha='left', fontweight='bold',
             fontfamily='Times New Roman', color='#A23B72')
    
    # 标记固定K值（5）
    if fixed_k in k_range:
        ax.axvline(x=fixed_k, color='#06D6A0', linestyle='--', linewidth=2.5, alpha=0.8)
        ax.scatter([fixed_k], [sse_list[list(k_range).index(fixed_k)]], 
                    color='#06D6A0', s=250, zorder=5, edgecolors='white', linewidth=2.5)
        ax.text(fixed_k, sse_list[list(k_range).index(fixed_k)], f'  Fixed K={fixed_k}', 
                 fontsize=12, va='center', ha='left', fontweight='bold',
                 fontfamily='Times New Roman', color='#06D6A0')
    
    ax.set_xlabel('Number of Clusters (K)', fontsize=12, fontfamily='Times New Roman')
    ax.set_ylabel('Sum of Squared Errors', fontsize=12, fontfamily='Times New Roman')
    ax.set_title(f'Elbow Method - {method_name} (Using K={fixed_k})', fontsize=13, pad=12, 
                 fontfamily='Times New Roman', fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle=':', linewidth=0.8)
    ax.set_xticks(k_range)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'elbow_{method_name}.png'), dpi=300, bbox_inches='tight')
    plt.close()

def save_elbow_data(method_name, k_range, sse_list, elbow_k, output_dir):
    """保存手肘图的K值和SSE数据到CSV"""
    csv_path = os.path.join(output_dir, f"elbow_data_{method_name}.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['K', 'SSE', 'Is_Elbow_Point'])
        for i, k in enumerate(k_range):
            is_elbow = 'Yes' if k == elbow_k else 'No'
            writer.writerow([k, sse_list[i], is_elbow])
    print(f"  Elbow data saved to: {csv_path}")

def plot_pca_analysis(method_name, n_components, explained_variance_ratio, cumulative_variance, output_dir):
    """绘制PCA分析图：方差贡献率和累计方差"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    n_show = min(20, n_components)  # 最多显示前20个主成分
    
    # 左图：各主成分方差贡献率
    ax1.bar(range(1, n_show + 1), explained_variance_ratio[:n_show] * 100, 
           color='#2E86AB', edgecolor='black', linewidth=0.8, alpha=0.8)
    ax1.set_xlabel('Principal Component', fontsize=12, fontfamily='Times New Roman')
    ax1.set_ylabel('Variance Explained (%)', fontsize=12, fontfamily='Times New Roman')
    ax1.set_title(f'PCA Variance Contribution - {method_name}', fontsize=13, pad=12,
                 fontfamily='Times New Roman', fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle=':', linewidth=0.8)
    
    # 右图：累计方差贡献率
    ax2.plot(range(1, n_components + 1), cumulative_variance * 100, 
            'o-', linewidth=2, markersize=5, color='#F18F01')
    ax2.axhline(y=99, color='#A23B72', linestyle='--', linewidth=2, alpha=0.8)
    ax2.text(n_components * 0.5, 99, '  99% threshold', fontsize=11, va='bottom',
            fontfamily='Times New Roman', fontweight='bold')
    ax2.set_xlabel('Number of Components', fontsize=12, fontfamily='Times New Roman')
    ax2.set_ylabel('Cumulative Variance Explained (%)', fontsize=12, fontfamily='Times New Roman')
    ax2.set_title(f'Cumulative Variance - {method_name}', fontsize=13, pad=12,
                 fontfamily='Times New Roman', fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle=':', linewidth=0.8)
    ax2.set_ylim([0, 105])
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'pca_analysis_{method_name}.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_pca_clusters(method_name, pca_features, labels, best_k, output_dir):
    """绘制前两个主成分的聚类结果"""
    if pca_features.shape[1] < 2:
        return
    
    fig, ax = plt.subplots(figsize=(9, 7))
    
    colors = ['#E63946', '#F77F00', '#06D6A0', '#118AB2', '#073B4C', '#9D4EDD', 
              '#FF006E', '#8338EC', '#3A86FF', '#FB5607']
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'H']
    
    for cluster_id in range(best_k):
        idx = (labels == cluster_id)
        points = pca_features[idx, :2]  # 取前两个主成分
        ax.scatter(points[:, 0], points[:, 1], 
                  c=colors[cluster_id],
                  marker=markers[cluster_id],
                  s=50, alpha=0.75, 
                  edgecolors='white', linewidth=0.5,
                  label=f'Cluster {cluster_id}')
    
    ax.set_xlabel('First Principal Component', fontsize=12, fontfamily='Times New Roman')
    ax.set_ylabel('Second Principal Component', fontsize=12, fontfamily='Times New Roman')
    ax.set_title(f'PCA Clustering Result - {method_name} (K={best_k})', 
                fontsize=13, pad=12, fontfamily='Times New Roman', fontweight='bold')
    
    legend = ax.legend(loc='best', ncol=1, frameon=True, fontsize=9.5, 
                      handletextpad=0.3, columnspacing=0.8,
                      edgecolor='gray', fancybox=False, shadow=False,
                      framealpha=0.97)
    legend.get_frame().set_linewidth(0.8)
    ax.grid(True, alpha=0.25, linestyle=':', linewidth=0.8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'pca_clusters_{method_name}.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_tsne_umap(method_name, best_k, tsne_2d, umap_2d, labels, output_dir):
    """绘制t-SNE和UMAP可视化，使用不同形状避免遮挡"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # 精心挑选的配色方案
    colors = ['#E63946', '#F77F00', '#06D6A0', '#118AB2', '#073B4C', '#9D4EDD', 
              '#FF006E', '#8338EC', '#3A86FF', '#FB5607']
    
    # 不同的标记形状
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'H']
    
    # t-SNE可视化
    for cluster_id in range(best_k):
        idx = (labels == cluster_id)
        points = tsne_2d[idx]
        ax1.scatter(points[:, 0], points[:, 1], 
                   c=colors[cluster_id], 
                   marker=markers[cluster_id],
                   s=50, alpha=0.75, 
                   edgecolors='white', linewidth=0.5,
                   label=f'Cluster {cluster_id}')
    
    ax1.set_xlabel('t-SNE Dimension 1', fontsize=12, fontfamily='Times New Roman')
    ax1.set_ylabel('t-SNE Dimension 2', fontsize=12, fontfamily='Times New Roman')
    ax1.set_title(f't-SNE Projection ({method_name}, K={best_k})', 
                 fontsize=13, pad=10, fontfamily='Times New Roman', fontweight='bold')
    
    # 智能放置图例 - 找到数据稀疏区域
    legend = ax1.legend(loc='best', ncol=1, frameon=True, fontsize=9.5, 
                       handletextpad=0.3, columnspacing=0.8,
                       edgecolor='gray', fancybox=False, shadow=False,
                       framealpha=0.97)
    legend.get_frame().set_linewidth(0.8)
    ax1.grid(True, alpha=0.25, linestyle=':', linewidth=0.8)
    
    # UMAP可视化
    for cluster_id in range(best_k):
        idx = (labels == cluster_id)
        points = umap_2d[idx]
        ax2.scatter(points[:, 0], points[:, 1], 
                   c=colors[cluster_id],
                   marker=markers[cluster_id],
                   s=50, alpha=0.75, 
                   edgecolors='white', linewidth=0.5,
                   label=f'Cluster {cluster_id}')
    
    ax2.set_xlabel('UMAP Dimension 1', fontsize=12, fontfamily='Times New Roman')
    ax2.set_ylabel('UMAP Dimension 2', fontsize=12, fontfamily='Times New Roman')
    ax2.set_title(f'UMAP Projection ({method_name}, K={best_k})', 
                 fontsize=13, pad=10, fontfamily='Times New Roman', fontweight='bold')
    
    legend2 = ax2.legend(loc='best', ncol=1, frameon=True, fontsize=9.5,
                        handletextpad=0.3, columnspacing=0.8,
                        edgecolor='gray', fancybox=False, shadow=False,
                        framealpha=0.97)
    legend2.get_frame().set_linewidth(0.8)
    ax2.grid(True, alpha=0.25, linestyle=':', linewidth=0.8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'projection_{method_name}.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_cluster_samples(method_name, best_k, labels, features, kmeans_model, valid_paths, output_dir, n_per_cluster=12):
    """每类显示一行原始图片"""
    centers = kmeans_model.cluster_centers_
    
    fig = plt.figure(figsize=(n_per_cluster * 1.5, best_k * 1.5))
    gs = GridSpec(best_k, n_per_cluster, figure=fig, hspace=0.15, wspace=0.05)
    
    for cluster_id in range(best_k):
        cluster_indices = np.where(labels == cluster_id)[0]
        if len(cluster_indices) == 0:
            continue
        
        distances = np.linalg.norm(features[cluster_indices] - centers[cluster_id], axis=1)
        closest_indices = cluster_indices[np.argsort(distances)[:n_per_cluster]]
        
        for col_idx in range(n_per_cluster):
            ax = fig.add_subplot(gs[cluster_id, col_idx])
            if col_idx < len(closest_indices):
                try:
                    with Image.open(valid_paths[closest_indices[col_idx]]).convert('RGB') as img:
                        ax.imshow(img)
                except Exception:
                    pass
            ax.axis('off')
            
            if col_idx == 0:
                ax.text(-0.1, 0.5, f'C{cluster_id}', transform=ax.transAxes,
                       fontsize=13, fontweight='bold', va='center', ha='right')
    
    plt.savefig(os.path.join(output_dir, f'samples_{method_name}.png'), dpi=250, bbox_inches='tight')
    plt.close()

def plot_color_style_analysis(method_name, best_k, labels, valid_paths, output_dir):
    """色彩风格聚类展示 - 提取每簇主色调"""
    fig, axes = plt.subplots(2, best_k, figsize=(best_k * 2, 4.5))
    if best_k == 1:
        axes = axes.reshape(-1, 1)
    
    # 用于保存所有聚类的色彩信息
    all_cluster_colors = []
    
    for cluster_id in range(best_k):
        cluster_indices = np.where(labels == cluster_id)[0]
        if len(cluster_indices) == 0:
            continue
        
        # 提取该簇的色彩分布
        all_colors = []
        for idx in cluster_indices:
            try:
                with Image.open(valid_paths[idx]).convert('RGB') as img:
                    img_small = img.resize((50, 50))
                    pixels = np.array(img_small).reshape(-1, 3)
                    all_colors.append(pixels)
            except Exception:
                continue
        
        if all_colors:
            all_colors = np.vstack(all_colors)
            # 提取主色调
            from sklearn.cluster import KMeans
            color_kmeans = KMeans(n_clusters=5, random_state=1, n_init=10).fit(all_colors)
            dominant_colors = color_kmeans.cluster_centers_.astype(int)
            
            # 保存该聚类的色彩信息
            cluster_color_info = {
                'cluster_id': cluster_id,
                'colors': []
            }
            for i, color in enumerate(dominant_colors):
                r, g, b = int(color[0]), int(color[1]), int(color[2])
                hex_color = '#{:02X}{:02X}{:02X}'.format(r, g, b)
                cluster_color_info['colors'].append({
                    'color_index': i,
                    'R': r,
                    'G': g,
                    'B': b,
                    'HEX': hex_color
                })
            all_cluster_colors.append(cluster_color_info)
            
            # 上方显示主色调色板
            color_bar = np.zeros((50, 100, 3), dtype=np.uint8)
            for i, color in enumerate(dominant_colors):
                color_bar[:, i*20:(i+1)*20] = color
            axes[0, cluster_id].imshow(color_bar)
            axes[0, cluster_id].set_title(f'Cluster {cluster_id}', fontsize=11, pad=5)
            axes[0, cluster_id].axis('off')
            
            # 下方显示一张代表图
            try:
                with Image.open(valid_paths[cluster_indices[0]]).convert('RGB') as img:
                    axes[1, cluster_id].imshow(img)
            except Exception:
                pass
            axes[1, cluster_id].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'color_style_{method_name}.png'), dpi=250, bbox_inches='tight')
    plt.close()
    
    # 保存色彩信息到CSV
    save_cluster_colors_csv(method_name, all_cluster_colors, output_dir)

def save_cluster_colors_csv(method_name, all_cluster_colors, output_dir):
    """保存每个聚类的主色调RGB和十六进制值到CSV"""
    csv_path = os.path.join(output_dir, f"cluster_colors_{method_name}.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Cluster_ID', 'Color_Index', 'R', 'G', 'B', 'HEX'])
        
        for cluster_info in all_cluster_colors:
            cluster_id = cluster_info['cluster_id']
            for color_data in cluster_info['colors']:
                writer.writerow([
                    cluster_id,
                    color_data['color_index'],
                    color_data['R'],
                    color_data['G'],
                    color_data['B'],
                    color_data['HEX']
                ])
    
    print(f"  Cluster colors saved to: {csv_path}")

def save_cluster_colors_json(method_name, all_cluster_colors, output_dir):
    """保存色彩信息到JSON格式（可选，更结构化）"""
    import json
    json_path = os.path.join(output_dir, f"cluster_colors_{method_name}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_cluster_colors, f, indent=2, ensure_ascii=False)
    print(f"  Cluster colors (JSON) saved to: {json_path}")

def calculate_comprehensive_score(sil, ch, db, best_k):
    """综合评分系统：多指标加权"""
    # 归一化各指标到0-1
    sil_norm = (sil + 1) / 2  # Silhouette范围[-1, 1]
    ch_norm = min(ch / 100, 1)  # CH越大越好，上限100
    db_norm = 1 / (1 + db)  # DB越小越好
    
    # 加权求和
    weights = {'sil': 0.4, 'ch': 0.3, 'db': 0.3}
    score = weights['sil'] * sil_norm + weights['ch'] * ch_norm + weights['db'] * db_norm
    return score * 100  # 转为百分制

def print_comparison_table(results, output_dir):
    """打印综合对比表格，展示各方法最佳K值和PCA降维信息"""
    print("\n" + "="*125)
    print("Clustering Performance Comparison")
    print("="*125)
    header = f"{'Method':<16} | {'Orig':<5} | {'PCA':<5} | {'K':<3} | {'Silhouette':<11} | {'CH':<10} | {'DB':<8} | {'Score':<8}"
    print(header)
    print("-"*125)
    
    for res in results:
        print(f"{res['method']:<16} | {res['dim']:<5} | {res['pca_dim']:<5} | {res['best_k']:<3} | "
              f"{res['sil']:<11.4f} | {res['ch']:<10.2f} | {res['db']:<8.4f} | {res['score']:<8.2f}")
    
    print("="*125)
    print("Note: Orig=Original dimension, PCA=PCA dimension (99% variance)")
    print("      Metrics are calculated at each method's optimal K.")
    print("      Direct comparison is valid only when K values are identical.")
    
    # 保存CSV
    csv_path = os.path.join(output_dir, "comparison.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Method', 'Original_Dim', 'PCA_Dim', 'Best_K', 'Silhouette', 'CH_Index', 'DB_Index', 'Comprehensive_Score'])
        for res in results:
            writer.writerow([res['method'], res['dim'], res['pca_dim'], res['best_k'], 
                           res['sil'], res['ch'], res['db'], res['score']])
    
    # 绘制K值对比图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    methods = [r['method'] for r in results]
    k_values = [r['best_k'] for r in results]
    scores = [r['score'] for r in results]
    
    # 左图：K值对比
    colors_k = ['#2E86AB', '#F18F01', '#06D6A0', '#118AB2', '#A23B72']
    bars_k = ax1.bar(methods, k_values, color=colors_k[:len(methods)], edgecolor='black', linewidth=1.2)
    ax1.set_ylabel('Optimal K', fontsize=12, fontfamily='Times New Roman')
    ax1.set_ylim(0, max(k_values) + 2)
    ax1.set_title('Optimal Number of Clusters', fontsize=13, pad=15, 
                 fontfamily='Times New Roman', fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle=':', linewidth=0.8)
    
    for label in ax1.get_xticklabels():
        label.set_fontfamily('Times New Roman')
        label.set_rotation(15)
    
    for i, (bar, k) in enumerate(zip(bars_k, k_values)):
        ax1.text(bar.get_x() + bar.get_width()/2, k + 0.2, f'{k}', 
                ha='center', va='bottom', fontsize=11, fontweight='bold',
                fontfamily='Times New Roman')
    
    # 右图：综合评分
    colors_score = ['#E63946', '#F77F00', '#06D6A0', '#118AB2', '#9D4EDD']
    bars_score = ax2.barh(methods, scores, color=colors_score[:len(methods)], edgecolor='black', linewidth=1.2)
    
    ax2.set_xlabel('Comprehensive Score', fontsize=12, fontfamily='Times New Roman')
    ax2.set_xlim(0, 100)
    ax2.set_title('Overall Performance Ranking', fontsize=13, pad=15, 
                fontfamily='Times New Roman', fontweight='bold')
    ax2.grid(axis='x', alpha=0.3, linestyle=':', linewidth=0.8)
    
    for label in ax2.get_yticklabels():
        label.set_fontfamily('Times New Roman')
    
    for i, (bar, score) in enumerate(zip(bars_score, scores)):
        ax2.text(score + 2, i, f'{score:.1f}', va='center', fontsize=11, 
               fontweight='bold', fontfamily='Times New Roman')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparison_chart.png"), dpi=300, bbox_inches='tight')
    plt.close()

def save_coordinates_csv(method_name, valid_paths, tsne_2d, umap_2d, labels, output_dir):
    csv_path = os.path.join(output_dir, f"coords_{method_name}.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Filename', 'Cluster', 'tSNE_X', 'tSNE_Y', 'UMAP_X', 'UMAP_Y'])
        for i in range(len(valid_paths)):
            filename = os.path.basename(valid_paths[i])
            writer.writerow([filename, labels[i], tsne_2d[i, 0], tsne_2d[i, 1], 
                           umap_2d[i, 0], umap_2d[i, 1]])

def save_pca_info(method_name, n_components, explained_variance_ratio, cumulative_variance, output_dir):
    """保存PCA主成分信息"""
    csv_path = os.path.join(output_dir, f"pca_info_{method_name}.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Component', 'Variance_Ratio', 'Cumulative_Variance'])
        for i in range(n_components):
            writer.writerow([i + 1, explained_variance_ratio[i], cumulative_variance[i]])

def save_cluster_centers(method_name, kmeans_model, output_dir):
    """保存聚类中心坐标"""
    centers = kmeans_model.cluster_centers_
    csv_path = os.path.join(output_dir, f"cluster_centers_{method_name}.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        header = ['Cluster_ID'] + [f'PC_{i+1}' for i in range(centers.shape[1])]
        writer.writerow(header)
        for cluster_id in range(centers.shape[0]):
            row = [cluster_id] + list(centers[cluster_id])
            writer.writerow(row)

def main():
    folder_path = r"c:\Users\dzx_leanron\Desktop\闲鱼整理文件夹\Python程序\色彩风格聚类\扎染数据集"
    feature_cache = "features_cache.pkl"
    
    print(f"Device: {device}")
    
    image_paths = get_image_paths(folder_path)
    if not image_paths:
        print("No images found.")
        return
        
    if os.path.exists(feature_cache):
        print(f"Loading features from cache...")
        with open(feature_cache, 'rb') as f:
            features_dict, valid_paths = pickle.load(f)
    else:
        print("Extracting features...")
        features_dict, valid_paths = extract_all_features(image_paths)
        with open(feature_cache, 'wb') as f:
            pickle.dump((features_dict, valid_paths), f)
            
    output_root = "results"
    os.makedirs(output_root, exist_ok=True)
    
    comparison_results = []
    k_range = range(3, 8)
    
    # 运行所有方法（包括ResNet18和ResNet50）
    run_methods = ['Color_Hist', 'Color_Moments', 'HOG', 'ResNet18', 'ResNet50']
    
    for method_name in run_methods:
        if method_name not in features_dict:
            continue
            
        features = features_dict[method_name]
        print(f"\n[{method_name}] Dim={features.shape[1]}")
        
        method_dir = os.path.join(output_root, method_name)
        os.makedirs(method_dir, exist_ok=True)
        
        processed_feat, best_k, labels, kmeans_model, tsne_2d, umap_2d, sse_list, sil, ch, db, pca, n_components, explained_variance_ratio, cumulative_variance, elbow_k = \
            process_and_cluster(features, method_name, k_range, fixed_k=5)
        
        score = calculate_comprehensive_score(sil, ch, db, best_k)
        
        comparison_results.append({
            'method': method_name,
            'dim': features.shape[1],
            'pca_dim': n_components,
            'best_k': best_k,
            'sil': sil,
            'ch': ch,
            'db': db,
            'score': score
        })
        
        # 生成所有图表
        plot_elbow_curve(method_name, k_range, sse_list, elbow_k, method_dir, fixed_k=5)
        save_elbow_data(method_name, list(k_range), sse_list, elbow_k, method_dir)  # 新增：保存手肘图数据
        plot_pca_analysis(method_name, n_components, explained_variance_ratio, cumulative_variance, method_dir)
        plot_pca_clusters(method_name, processed_feat, labels, best_k, method_dir)
        plot_tsne_umap(method_name, best_k, tsne_2d, umap_2d, labels, method_dir)
        plot_cluster_samples(method_name, best_k, labels, processed_feat, kmeans_model, valid_paths, method_dir, n_per_cluster=12)
        plot_color_style_analysis(method_name, best_k, labels, valid_paths, method_dir)
        save_coordinates_csv(method_name, valid_paths, tsne_2d, umap_2d, labels, method_dir)
        save_pca_info(method_name, n_components, explained_variance_ratio, cumulative_variance, method_dir)
        save_cluster_centers(method_name, kmeans_model, method_dir)
        
        print(f"  K={best_k}, Sil={sil:.4f}, CH={ch:.2f}, DB={db:.4f}, Score={score:.2f}")
    
    print_comparison_table(comparison_results, output_root)
    print(f"\nResults saved in: {output_root}")

if __name__ == "__main__":
    main()
