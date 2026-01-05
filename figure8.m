clc, clear, close all;

% 记录总开始时间
total_start_time = tic;

%% 参数设置
n = 83;                      % 振荡器数量
r = 2;                       % 耦合范围
sigma_values = 0:0.2:3;      % 成对耦合强度范围
sigma_delta_values = 0:0.02:5;  % 三元耦合强度取值范围（固定0到5）

% ========== 频率异质性设置 ==========
omega_mean = -0.28;
omega_std = 0.2;              % 固定使用 0.2
% ===================================

% 重复实验设置
num_repeats = 100;
num_samples_per_repeat = 1600;
total_samples = num_repeats * num_samples_per_repeat;

% 模拟参数
dt_sim = 0.01;

% 有序度阈值
order_threshold = 0.99;
threshold_fraction = 0.99;  % 边界阈值（有序态占比）

%% 开始模拟
fprintf('========================================\n');
fprintf('相图边界分析（带频率异质性）\n');
fprintf('========================================\n');
fprintf('振荡器数量: %d\n', n);
fprintf('耦合范围: %d\n', r);
fprintf('频率异质性: ω_mean = %.2f, ω_std = %.2f\n', omega_mean, omega_std);
fprintf('成对耦合强度: %.2f:%.2f:%.2f\n', sigma_values(1), ...
    sigma_values(2)-sigma_values(1), sigma_values(end));
fprintf('三元耦合强度: %.2f:%.2f:%.2f\n', sigma_delta_values(1), ...
    sigma_delta_values(2)-sigma_delta_values(1), sigma_delta_values(end));
fprintf('重复次数: %d × %d = %d samples\n', num_repeats, num_samples_per_repeat, total_samples);
fprintf('========================================\n\n');

% 生成固有频率（所有模拟共用）
omega = omega_mean + omega_std * randn(n, 1);
fprintf('频率范围: [%.4f, %.4f]\n', min(omega), max(omega));
fprintf('实际标准差: %.4f\n\n', std(omega));

% 初始化并行环境
if isempty(gcp('nocreate'))
    parpool('local');
end

% 初始化结果数组
ordered_fraction_mean = nan(length(sigma_values), length(sigma_delta_values));
ordered_fraction_std = nan(length(sigma_values), length(sigma_delta_values));

%% 对每个(σ, σ_Δ)点进行计算
for sigma_idx = 1:length(sigma_values)
    sigma = sigma_values(sigma_idx);
    
    fprintf('\n===== 开始计算 σ = %.2f [%d/%d] =====\n', sigma, sigma_idx, length(sigma_values));
    
    % 对每个sigma_delta值进行模拟
    for delta_idx = 1:length(sigma_delta_values)
        sigma_delta = sigma_delta_values(delta_idx);
        
        % 根据sigma_delta动态设置积分时间
        if sigma_delta < 1.0
            T_sim = 1000;
        else
            T_sim = 300;
        end
        sim_steps = T_sim / dt_sim;
        
        fprintf('  模拟 σ_Δ = %.2f [%d/%d], T = %.0f...\n', ...
            sigma_delta, delta_idx, length(sigma_delta_values), T_sim);
        
        sim_start_time = tic;
        
        % 存储每次重复的结果
        repeat_results = zeros(num_repeats, 1);
        
        % 重复实验
        for rep = 1:num_repeats
            ordered_count = 0;
            
            % 批处理并行计算
            batch_size = 1000;
            num_batches = ceil(num_samples_per_repeat / batch_size);
            
            for batch = 1:num_batches
                current_batch_size = min(batch_size, num_samples_per_repeat - (batch-1)*batch_size);
                batch_ordered = zeros(current_batch_size, 1);
                
                parfor i = 1:current_batch_size
                    % 随机初始相位
                    theta = 2*pi*rand(n, 1) - pi;
                    
                    % ========== 加入频率异质性的模拟 ==========
                    for t = 1:sim_steps
                        dtheta = omega + compute_interactions(theta, n, r, sigma, sigma_delta);
                        theta = theta + dtheta * dt_sim;
                        theta = mod(theta + pi, 2*pi) - pi;
                    end
                    % =========================================
                    
                    % 计算最终状态的有序度
                    final_order = calculate_order(theta, r);
                    
                    if final_order >= order_threshold
                        batch_ordered(i) = 1;
                    end
                end
                
                ordered_count = ordered_count + sum(batch_ordered);
            end
            
            repeat_results(rep) = ordered_count / num_samples_per_repeat;
        end
        
        % 计算均值和标准差
        ordered_fraction_mean(sigma_idx, delta_idx) = mean(repeat_results);
        ordered_fraction_std(sigma_idx, delta_idx) = std(repeat_results);
        
        sim_time = toc(sim_start_time);
        fprintf('  完成 (σ=%.2f, σ_Δ=%.2f): %.4f ± %.4f, 用时 %.2f秒\n', ...
            sigma, sigma_delta, ordered_fraction_mean(sigma_idx, delta_idx), ...
            ordered_fraction_std(sigma_idx, delta_idx), sim_time);
    end
end

total_time = toc(total_start_time);
fprintf('\n所有模拟完成，总运行时间: %.2f秒 (%.2f分钟)\n', total_time, total_time/60);

%% ========== 找到两条边界线：下边界和上边界 ==========
fprintf('\n开始提取边界...\n');

lower_boundary_sigma = [];
lower_boundary_sigma_delta = [];
upper_boundary_sigma = [];
upper_boundary_sigma_delta = [];

for sigma_idx = 1:length(sigma_values)
    sigma = sigma_values(sigma_idx);
    
    % 获取当前σ的所有有效数据点
    valid_data = ~isnan(ordered_fraction_mean(sigma_idx, :));
    
    if ~any(valid_data)
        continue;
    end
    
    fractions = ordered_fraction_mean(sigma_idx, valid_data);
    delta_vals = sigma_delta_values(valid_data);
    
    % 找到下边界：从 σ_Δ=0 开始，第一个 >= threshold_fraction 的点
    above_threshold = find(fractions >= threshold_fraction, 1, 'first');
    if ~isempty(above_threshold)
        lower_boundary_sigma = [lower_boundary_sigma; sigma];
        lower_boundary_sigma_delta = [lower_boundary_sigma_delta; delta_vals(above_threshold)];
    end
    
    % 找到上边界：从大到小，最后一个 >= threshold_fraction 的点
    above_threshold_all = find(fractions >= threshold_fraction);
    if ~isempty(above_threshold_all)
        last_above = above_threshold_all(end);
        upper_boundary_sigma = [upper_boundary_sigma; sigma];
        upper_boundary_sigma_delta = [upper_boundary_sigma_delta; delta_vals(last_above)];
    end
end

fprintf('下边界点数: %d\n', length(lower_boundary_sigma));
fprintf('上边界点数: %d\n', length(upper_boundary_sigma));

%% ========== 绘制相图 ==========
figure('Position', [100, 100, 1400, 900], 'Color', 'white');

% 创建网格数据用于contourf
[Sigma_grid, SigmaDelta_grid] = meshgrid(sigma_values, sigma_delta_values);
Ordered_grid = ordered_fraction_mean';  % 转置以匹配网格

% ========== 使用柔和的蓝色配色 ==========
% 绘制填充等高线图（热图）- 不显示边界线
contourf(Sigma_grid, SigmaDelta_grid, Ordered_grid, 50, 'LineColor', 'none');
hold on;

% ========== 完全删除黑色等高线 ==========
% contour(...) 这一行已完全删除

% ========== 柔和的蓝白配色 ==========
% 创建自定义配色：从深蓝到浅蓝到白色
n_colors = 256;
deep_blue = [0.1, 0.2, 0.5];
mid_blue = [0.3, 0.5, 0.8];
light_blue = [0.7, 0.85, 0.95];
white = [1, 1, 1];

% 创建渐变
colors_part1 = [linspace(deep_blue(1), mid_blue(1), n_colors/3)', ...
                linspace(deep_blue(2), mid_blue(2), n_colors/3)', ...
                linspace(deep_blue(3), mid_blue(3), n_colors/3)'];
colors_part2 = [linspace(mid_blue(1), light_blue(1), n_colors/3)', ...
                linspace(mid_blue(2), light_blue(2), n_colors/3)', ...
                linspace(mid_blue(3), light_blue(3), n_colors/3)'];
colors_part3 = [linspace(light_blue(1), white(1), n_colors/3)', ...
                linspace(light_blue(2), white(2), n_colors/3)', ...
                linspace(light_blue(3), white(3), n_colors/3)'];

custom_colormap = [colors_part1; colors_part2; colors_part3];
colormap(custom_colormap);

c = colorbar;
c.Label.String = 'Ordered Fraction';
c.Label.FontSize = 18;
c.Label.FontWeight = 'bold';
caxis([0, 1]);

% 绘制下边界（深蓝色粗线）
if ~isempty(lower_boundary_sigma)
    % 平滑拟合
    if length(lower_boundary_sigma) >= 3
        fit_sigma = linspace(min(lower_boundary_sigma), max(lower_boundary_sigma), 200);
        fit_lower = interp1(lower_boundary_sigma, lower_boundary_sigma_delta, fit_sigma, 'pchip');
        
        plot(fit_sigma, fit_lower, '-', 'Color', [0.0, 0.2, 0.6], 'LineWidth', 5, ...
            'DisplayName', 'Lower Boundary');
    end
    
    % 原始数据点（不显示在图例中）
    plot(lower_boundary_sigma, lower_boundary_sigma_delta, 'o', ...
        'MarkerSize', 12, 'MarkerFaceColor', [0.3, 0.6, 0.9], ...
        'MarkerEdgeColor', [0.0, 0.2, 0.6], 'LineWidth', 2.5, ...
        'HandleVisibility', 'off');
end

% 绘制上边界（橙红色粗线）
if ~isempty(upper_boundary_sigma)
    % 平滑拟合
    if length(upper_boundary_sigma) >= 3
        fit_sigma = linspace(min(upper_boundary_sigma), max(upper_boundary_sigma), 200);
        fit_upper = interp1(upper_boundary_sigma, upper_boundary_sigma_delta, fit_sigma, 'pchip');
        
        plot(fit_sigma, fit_upper, '-', 'Color', [0.9, 0.3, 0.1], 'LineWidth', 5, ...
            'DisplayName', 'Upper Boundary');
    end
    
    % 原始数据点（不显示在图例中）
    plot(upper_boundary_sigma, upper_boundary_sigma_delta, 'o', ...
        'MarkerSize', 12, 'MarkerFaceColor', [1.0, 0.6, 0.4], ...
        'MarkerEdgeColor', [0.9, 0.3, 0.1], 'LineWidth', 2.5, ...
        'HandleVisibility', 'off');
end

hold off;

% 坐标轴设置
xlabel('Pairwise Coupling Strength (σ)', 'FontSize', 22, 'FontWeight', 'bold');
ylabel('Triadic Coupling Strength (σ_Δ)', 'FontSize', 22, 'FontWeight', 'bold');
title(sprintf('Phase Diagram with Frequency Heterogeneity (ω_{std}=%.1f)', omega_std), ...
    'FontSize', 24, 'FontWeight', 'bold');

xlim([0, max(sigma_values)]);
ylim([0, max(sigma_delta_values)]);

% 美化
set(gca, 'FontSize', 18, 'FontWeight', 'bold', ...
    'LineWidth', 2.0, 'Box', 'on', 'Layer', 'top');

grid on;
set(gca, 'GridColor', [0.6, 0.6, 0.6], 'GridAlpha', 0.3);

% ========== 图例：只显示两条边界线 ==========
leg = legend('Location', 'northwest', 'FontSize', 18, 'FontWeight', 'bold');
leg.Box = 'on';
leg.EdgeColor = [0.3, 0.3, 0.3];
leg.LineWidth = 2;
try
    leg.Color = [1, 1, 1, 0.95];  % 半透明白色背景
catch
end

% 添加区域标注
if ~isempty(lower_boundary_sigma) && ~isempty(upper_boundary_sigma)
    % Moderate regime 标注
    moderate_x = 0.6 * max(sigma_values);
    moderate_y = 0.4 * max(sigma_delta_values);
    
    text(moderate_x, moderate_y, 'Moderate Regime', ...
        'FontSize', 24, 'FontWeight', 'bold', ...
        'Color', [0.2, 0.3, 0.6], ...
        'HorizontalAlignment', 'center', ...
        'BackgroundColor', [1, 1, 1, 0.8], ...
        'EdgeColor', [0.2, 0.3, 0.6], 'LineWidth', 2);
    
    % Strong regime 标注
    strong_x = 0.7 * max(sigma_values);
    strong_y = 0.75 * max(sigma_delta_values);
    
    text(strong_x, strong_y, 'Strong Regime', ...
        'FontSize', 24, 'FontWeight', 'bold', ...
        'Color', [0.7, 0.2, 0.1], ...
        'HorizontalAlignment', 'center', ...
        'BackgroundColor', [1, 1, 1, 0.8], ...
        'EdgeColor', [0.7, 0.2, 0.1], 'LineWidth', 2);
end

%% ========== 边界拟合分析 ==========
figure('Position', [100, 100, 1400, 500], 'Color', 'white');

% 子图1：下边界拟合
subplot(1,2,1)
if ~isempty(lower_boundary_sigma)
    plot(lower_boundary_sigma, lower_boundary_sigma_delta, 'o', ...
        'MarkerSize', 14, 'MarkerFaceColor', [0.3, 0.6, 0.9], ...
        'MarkerEdgeColor', [0.0, 0.2, 0.6], 'LineWidth', 2.5);
    hold on;
    
    % 多项式拟合
    p_lower = polyfit(lower_boundary_sigma, lower_boundary_sigma_delta, 2);
    fit_sigma = linspace(min(lower_boundary_sigma), max(lower_boundary_sigma), 200);
    fit_lower = polyval(p_lower, fit_sigma);
    
    plot(fit_sigma, fit_lower, '-', 'Color', [0.0, 0.2, 0.6], 'LineWidth', 4);
    
    % 显示拟合方程
    equation_str = sprintf('σ_Δ = %.4f×σ² + %.4f×σ + %.4f', ...
        p_lower(1), p_lower(2), p_lower(3));
    text(0.5, 0.15, equation_str, 'Units', 'normalized', ...
        'FontSize', 14, 'FontWeight', 'bold', ...
        'Color', [0.0, 0.2, 0.6], ...
        'HorizontalAlignment', 'center', ...
        'BackgroundColor', [1, 1, 1, 0.9], ...
        'EdgeColor', [0.0, 0.2, 0.6], 'LineWidth', 1.5);
    
    hold off;
    
    xlabel('σ', 'FontSize', 18, 'FontWeight', 'bold');
    ylabel('σ_Δ (Lower Boundary)', 'FontSize', 18, 'FontWeight', 'bold');
    title('Lower Boundary Fit', 'FontSize', 20, 'FontWeight', 'bold');
    grid on;
    set(gca, 'FontSize', 16, 'FontWeight', 'bold', 'LineWidth', 2);
    xlim([0, max(sigma_values)]);
    ylim([0, max(sigma_delta_values)]);
end

% 子图2：上边界拟合
subplot(1,2,2)
if ~isempty(upper_boundary_sigma)
    plot(upper_boundary_sigma, upper_boundary_sigma_delta, 'o', ...
        'MarkerSize', 14, 'MarkerFaceColor', [1.0, 0.6, 0.4], ...
        'MarkerEdgeColor', [0.9, 0.3, 0.1], 'LineWidth', 2.5);
    hold on;
    
    % 多项式拟合
    p_upper = polyfit(upper_boundary_sigma, upper_boundary_sigma_delta, 2);
    fit_sigma = linspace(min(upper_boundary_sigma), max(upper_boundary_sigma), 200);
    fit_upper = polyval(p_upper, fit_sigma);
    
    plot(fit_sigma, fit_upper, '-', 'Color', [0.9, 0.3, 0.1], 'LineWidth', 4);
    
    % 显示拟合方程
    equation_str = sprintf('σ_Δ = %.4f×σ² + %.4f×σ + %.4f', ...
        p_upper(1), p_upper(2), p_upper(3));
    text(0.5, 0.15, equation_str, 'Units', 'normalized', ...
        'FontSize', 14, 'FontWeight', 'bold', ...
        'Color', [0.9, 0.3, 0.1], ...
        'HorizontalAlignment', 'center', ...
        'BackgroundColor', [1, 1, 1, 0.9], ...
        'EdgeColor', [0.9, 0.3, 0.1], 'LineWidth', 1.5);
    
    hold off;
    
    xlabel('σ', 'FontSize', 18, 'FontWeight', 'bold');
    ylabel('σ_Δ (Upper Boundary)', 'FontSize', 18, 'FontWeight', 'bold');
    title('Upper Boundary Fit', 'FontSize', 20, 'FontWeight', 'bold');
    grid on;
    set(gca, 'FontSize', 16, 'FontWeight', 'bold', 'LineWidth', 2);
    xlim([0, max(sigma_values)]);
    ylim([0, max(sigma_delta_values)]);
end

%% ========== 保存数据 ==========
save('phase_diagram_full_region.mat', ...
    'omega_mean', 'omega_std', 'omega', ...
    'sigma_values', 'sigma_delta_values', ...
    'ordered_fraction_mean', 'ordered_fraction_std', ...
    'lower_boundary_sigma', 'lower_boundary_sigma_delta', ...
    'upper_boundary_sigma', 'upper_boundary_sigma_delta', ...
    'n', 'r');

fprintf('\n数据已保存到: phase_diagram_full_region.mat\n');

%% ========== 输出边界数据表格 ==========
fprintf('\n========== 下边界数据 ==========\n');
fprintf('σ\t\tσ_Δ (Lower)\n');
fprintf(repmat('-', 1, 40));
fprintf('\n');
for i = 1:length(lower_boundary_sigma)
    fprintf('%.2f\t\t%.4f\n', lower_boundary_sigma(i), lower_boundary_sigma_delta(i));
end

fprintf('\n========== 上边界数据 ==========\n');
fprintf('σ\t\tσ_Δ (Upper)\n');
fprintf(repmat('-', 1, 40));
fprintf('\n');
for i = 1:length(upper_boundary_sigma)
    fprintf('%.2f\t\t%.4f\n', upper_boundary_sigma(i), upper_boundary_sigma_delta(i));
end

% 计算Moderate regime的面积
if ~isempty(lower_boundary_sigma) && ~isempty(upper_boundary_sigma)
    % 确保两个边界有相同的σ采样点
    common_sigma = intersect(lower_boundary_sigma, upper_boundary_sigma);
    if length(common_sigma) > 1
        idx_lower = ismember(lower_boundary_sigma, common_sigma);
        idx_upper = ismember(upper_boundary_sigma, common_sigma);
        
        area = trapz(common_sigma, upper_boundary_sigma_delta(idx_upper) - ...
                                   lower_boundary_sigma_delta(idx_lower));
        
        fprintf('\nModerate Regime Area: %.4f\n', area);
    end
end

%% 辅助函数
function dtheta = compute_interactions(theta, n, r, sigma, sigma_delta)
    dtheta = zeros(n, 1);
    
    for i = 1:n
        pair_interaction = 0;
        for j = i-r:i+r
            j_idx = mod(j-1, n) + 1;
            if j_idx ~= i
                pair_interaction = pair_interaction + sin(theta(j_idx) - theta(i));
            end
        end
        pair_interaction = sigma * pair_interaction / (2*r);
        
        triad_interaction = 0;
        for j = i-r:i+r
            for k = i-r:i+r
                j_idx = mod(j-1, n) + 1;
                k_idx = mod(k-1, n) + 1;
                if j_idx ~= i && k_idx ~= i && j_idx ~= k_idx
                    triad_interaction = triad_interaction + ...
                        sin(theta(j_idx) + theta(k_idx) - 2*theta(i));
                end
            end
        end
        triad_interaction = sigma_delta * triad_interaction / (2*r*(2*r-1));
        
        dtheta(i) = pair_interaction + triad_interaction;
    end
end

function p_order = calculate_order(theta, r)
    n = length(theta);
    local_order = zeros(n, 1);
    
    for j = 1:n
        local_sum = 0;
        for k = j-r:j+r
            k_idx = mod(k-1, n) + 1;
            local_sum = local_sum + exp(1i*theta(k_idx));
        end
        local_order(j) = abs(local_sum/(2*r+1));
    end
    
    disordered_count = sum(local_order < 0.85);
    p_order = 1 - disordered_count/n;
end