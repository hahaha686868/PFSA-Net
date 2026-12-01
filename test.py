import torch
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from tqdm import tqdm
import os
from best_model import ReconstructorNet

def calculate_metrics(y_true, y_pred):
    if len(y_true) < 2:
        return np.nan, np.nan, np.nan

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, r2


def main():
    data_path = 'best.pt'  # 测试数据文件
    model_path = 'best.pth'  # 模型权重文件
    patch_size = 40

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"正在使用设备: {device}")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"找不到数据文件 {data_path}，请检查路径。")

    print(f"加载测试数据 {data_path} ...")
    data_dict = torch.load(data_path, map_location='cpu')

    test_data_list = data_dict['test_data']
    label_min = data_dict['label_min']
    label_max = data_dict['label_max']
    depths = data_dict['depth']
    n_phy_channels = data_dict['n_phy_channels']

    target_depth = len(depths)
    print(f"加载成功！目标深度层数: {target_depth}, 物理通道数: {n_phy_channels}")
    print(f"标签反归一化范围: {label_min:.2f}°C 到 {label_max:.2f}°C")
    print(f"初始化 ReconstructorNet 并加载权重 {model_path} ...")
    model = ReconstructorNet(
        dropout_rate=0,
        target_depth=target_depth,
        patch_size=patch_size,
        n_phy_channels=n_phy_channels,
        time_embed_dim=3,
        deep_supervision=True
    ).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    all_preds = []
    all_targets = []

    layer_preds = {i: [] for i in range(target_depth)}
    layer_targets = {i: [] for i in range(target_depth)}
    with torch.no_grad():
        for batch in tqdm(test_data_list, desc="Testing"):
            sats, phys, time_embeds, ctx_pos, ctx_vals, ctx_mask, tgt_pos, tgt_vals, tgt_mask, cy, cx = batch

            sats = sats.to(device)
            phys = phys.to(device)
            time_embeds = time_embeds.to(device)
            ctx_pos = ctx_pos.to(device)
            ctx_vals = ctx_vals.to(device)
            ctx_mask = ctx_mask.to(device)
            tgt_pos = tgt_pos.to(device)
            tgt_vals = tgt_vals.to(device)
            tgt_mask = tgt_mask.to(device)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == 'cuda')):
                output_3d = model(sats, phys, ctx_pos, ctx_vals, time_embeds, argo_mask=ctx_mask)

            if tgt_mask.sum() == 0:
                continue
            B = output_3d.size(0)
            batch_idx_tensor = torch.arange(B, device=device).unsqueeze(1).expand_as(tgt_pos[:, :, 0])
            d_idx, y_idx, x_idx = tgt_pos[:, :, 0], tgt_pos[:, :, 1], tgt_pos[:, :, 2]

            valid_mask = tgt_mask & (d_idx < output_3d.shape[2]) & (y_idx < output_3d.shape[3]) & (
                        x_idx < output_3d.shape[4])

            if valid_mask.sum() > 0:
                preds_norm = output_3d[
                    batch_idx_tensor[valid_mask], 0, d_idx[valid_mask], y_idx[valid_mask], x_idx[valid_mask]]
                targets_norm = tgt_vals[valid_mask]

                # 反归一化为真实的物理温度
                preds_denorm = preds_norm.cpu().numpy() * (label_max - label_min) + label_min
                targets_denorm = targets_norm.cpu().numpy() * (label_max - label_min) + label_min

                # 获取有效点的深度索引
                valid_depth_indices = d_idx[valid_mask].cpu().numpy()
                all_preds.extend(preds_denorm)
                all_targets.extend(targets_denorm)
                for p, t, d in zip(preds_denorm, targets_denorm, valid_depth_indices):
                    layer_preds[d].append(p)
                    layer_targets[d].append(t)
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    if len(all_targets) > 0:
        g_rmse, g_mae, g_r2 = calculate_metrics(all_targets, all_preds)
        print(f"总测试样本数: {len(all_targets)}")
        print(f"Overall R²: {g_r2:.4f}")
        print(f"Overall RMSE: {g_rmse:.4f} °C")
        print(f"Overall MAE: {g_mae:.4f} °C")
    else:
        print("未找到有效的测试目标点！")
        return
    print("逐层评估")
    print(f"{'深度(m)':<10} | {'样本数':<10} | {'R²':<10} | {'RMSE(°C)':<10} | {'MAE(°C)':<10}")
    results_list = []
    for d_idx in range(target_depth):
        t_layer = np.array(layer_targets[d_idx])
        p_layer = np.array(layer_preds[d_idx])
        num_samples = len(t_layer)

        depth_val = depths[d_idx]

        if num_samples > 1:
            l_rmse, l_mae, l_r2 = calculate_metrics(t_layer, p_layer)

            r2_str = f"{l_r2:.4f}" if not np.isnan(l_r2) else "N/A"
            print(f"{depth_val:<10} | {num_samples:<10} | {r2_str:<10} | {l_rmse:<10.4f} | {l_mae:<10.4f}")

            results_list.append({
                'Depth_m': depth_val,
                'Samples': num_samples,
                'R2': l_r2,
                'RMSE': l_rmse,
                'MAE': l_mae
            })
        else:
            print(f"{depth_val:<10} | {num_samples:<10} | {'N/A':<10} | {'N/A':<10} | {'N/A':<10}")

    df_results = pd.DataFrame(results_list)
    csv_filename = "../../model/test/layer_metrics.csv"
    df_results.to_csv(csv_filename, index=False)
    print("\n" + "=" * 50)
    print(f"逐层评估结果已成功导出至: {csv_filename}")

if __name__ == "__main__":
    main()