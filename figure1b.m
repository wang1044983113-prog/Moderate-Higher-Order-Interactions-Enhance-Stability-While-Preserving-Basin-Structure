clc, clear, close all;

% 记录总开始时间
total_start_time = tic;

%% 参数设置
n = 83;                      % 振荡器数量
r =2;                       % 耦合范围
sigma_values = 0:0.2:3;      % 成对耦合强度范围
sigma_delta_values = 0:0.02:6;  % 三元耦合强度取值范围

% 重复实验设置
num_repeats = 100;                    % 重复次数
num_samples_per_repeat = 1600;      % 每次重复的样本数
total_samples = num_repeats * num_samples_per_repeat;  % 总样本数 = 160000

% 无噪声模拟参数
T_sim = 1000;                % 总模拟时间
dt_sim = 0.01;               % 时间步长
sim_steps = T_sim/dt_sim;   % 总步数

% 有序度阈值
order_threshold = 0.99;
threshold_fraction = 0.99;  % 临界占比阈值

%% 开始模拟
fprintf('参数设置:\n');
fprintf('振荡器数量: %d\n', n);
fprintf('耦合范围: %d\n', r);
fprintf('成对耦合强度范围: %.1f:%.1f:%.1f\n', sigma_values(1), sigma_values(2)-sigma_values(1), sigma_values(end));
fprintf('三元耦合强度范围: %.1f:%.1f:%.1f\n', sigma_delta_values(1), sigma_delta_values(2)-sigma_delta_values(1), sigma_delta_values(end));
fprintf('重复次数: %d\n', num_repeats);
fprintf('每次样本数: %d\n', num_samples_per_repeat);
fprintf('总样本数: %d\n', total_samples);
fprintf('模拟时间: %.1f秒\n', T_sim);

% 初始化并行环境
if isempty(gcp('nocreate'))
    parpool('local');
end

% 初始化结果数组
ordered_fraction_mean = nan(length(sigma_values), length(sigma_delta_values));
ordered_fraction_std = nan(length(sigma_values), length(sigma_delta_values));

% 对每个sigma值进行模拟
for sigma_idx = 1:length(sigma_values)
    sigma = sigma_values(sigma_idx);
    fprintf('\n===== 开始计算 σ = %.1f [%d/%d] =====\n', sigma, sigma_idx, length(sigma_values));
    
    % 对每个sigma_delta值进行模拟
    for delta_idx = 1:length(sigma_delta_values)
        sigma_delta = sigma_delta_values(delta_idx);
        fprintf('  模拟 σ_Δ = %.1f [%d/%d]...\n', sigma_delta, delta_idx, length(sigma_delta_values));
        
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
                    
                    % 无噪声模拟
                    for t = 1:sim_steps
                        dtheta = compute_interactions(theta, n, r, sigma, sigma_delta);
                        theta = theta + dtheta * dt_sim;
                        theta = mod(theta + pi, 2*pi) - pi;
                    end
                    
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
        fprintf('  完成 (σ=%.1f, σ_Δ=%.1f): %.4f ± %.4f, 用时 %.2f秒\n', ...
            sigma, sigma_delta, ordered_fraction_mean(sigma_idx, delta_idx), ...
            ordered_fraction_std(sigma_idx, delta_idx), sim_time);
        
        % 早停：如果有序态占比 < 0.99，跳到下一个sigma
        if ordered_fraction_mean(sigma_idx, delta_idx) < 0.99
            fprintf('  >>> 有序态占比 < 0.99，跳到下一个 σ 值\n');
            break;
        end
    end
end

total_time = toc(total_start_time);
fprintf('\n所有模拟完成，总运行时间: %.2f秒 (%.2f分钟)\n', total_time, total_time/60);

%% 找到临界sigma_delta
critical_sigma_delta = zeros(length(sigma_values), 1);
critical_sigma_delta_std = zeros(length(sigma_values), 1);

for sigma_idx = 1:length(sigma_values)
    valid_data = ~isnan(ordered_fraction_mean(sigma_idx, :));
    below_threshold = find(ordered_fraction_mean(sigma_idx, :) < threshold_fraction & valid_data, 1, 'first');
    
    if ~isempty(below_threshold)
        critical_sigma_delta(sigma_idx) = sigma_delta_values(below_threshold);
        % 使用该点的标准差作为临界值的不确定性
        critical_sigma_delta_std(sigma_idx) = ordered_fraction_std(sigma_idx, below_threshold) * ...
            (sigma_delta_values(2) - sigma_delta_values(1));  % 转换为sigma_delta的误差
    else
        critical_sigma_delta(sigma_idx) = NaN;
        critical_sigma_delta_std(sigma_idx) = NaN;
    end
end

%% 绘制相图边界（带误差棒）
figure('Position', [100, 100, 1000, 800], 'Color', 'white');

valid_idx = ~isnan(critical_sigma_delta);
sigma_valid = sigma_values(valid_idx);
critical_valid = critical_sigma_delta(valid_idx);
critical_std_valid = critical_sigma_delta_std(valid_idx);

if sum(valid_idx) > 0
    hold on;
    
    % 定义配色
    main_color = [0.0, 0.5, 0.6];
    light_color = [0.4, 0.75, 0.82];
    dark_color = [0.0, 0.3, 0.4];
    
    % 绘制平滑曲线
    if length(sigma_valid) >= 3
        finer_sigma = linspace(min(sigma_valid), max(sigma_valid), 200);
        finer_critical = interp1(sigma_valid, critical_valid, finer_sigma, 'pchip');
        
        h_line = plot(finer_sigma, finer_critical, '-', ...
            'Color', main_color, ...
            'LineWidth', 4, ...
            'DisplayName', 'Moderate Regime Boundary');
    else
        h_line = plot(sigma_valid, critical_valid, '-', ...
            'Color', main_color, ...
            'LineWidth', 4, ...
            'DisplayName', 'Moderate Regime Boundary');
    end
    
    % 绘制误差棒
    errorbar(sigma_valid, critical_valid, critical_std_valid, ...
        'LineStyle', 'none', ...
        'Color', dark_color, ...
        'LineWidth', 2, ...
        'CapSize', 8, ...
        'HandleVisibility', 'off');
    
    % 绘制数据点
    plot(sigma_valid, critical_valid, 'o', ...
        'MarkerSize', 10, ...
        'MarkerFaceColor', light_color, ...
        'MarkerEdgeColor', dark_color, ...
        'LineWidth', 2.5, ...
        'HandleVisibility', 'off');
    
    % 填充区域
    max_sigma = max(sigma_valid);
    max_critical = max(critical_valid);
    
    x_fill = [0, sigma_valid(:)', max_sigma, 0];
    y_fill = [0, critical_valid(:)', 0, 0];
    
    fill(x_fill, y_fill, light_color, ...
        'FaceAlpha', 0.15, ...
        'EdgeColor', 'none', ...
        'HandleVisibility', 'off');
    
    % 文字标注
    text(max_sigma * 0.4, max_critical * 0.3, 'Moderate Regime', ...
        'FontSize', 22, 'FontWeight', 'bold', ...
        'Color', main_color, 'HorizontalAlignment', 'center');
    
    text(max_sigma * 0.7, max_critical * 0.75, 'Strong Regime', ...
        'FontSize', 22, 'FontWeight', 'bold', ...
        'Color', [0.7, 0.2, 0.2], 'HorizontalAlignment', 'center');
    
    hold off;
    
    xlim([0, max(sigma_values) + 0.2]);
    ylim([0, max(sigma_delta_values) + 0.2]);
end

% 设置标签
xlabel('Pairwise Coupling Strength (\sigma)', 'FontSize', 20, 'FontWeight', 'bold');
ylabel('Triadic Coupling Strength (\sigma_{\Delta})', 'FontSize', 20, 'FontWeight', 'bold');
title('Phase Diagram: Boundary of Moderate HOI Regime', ...
    'FontSize', 22, 'FontWeight', 'bold');

subtitle(sprintf('n = %d, r = %d, %d repeats × %d samples', ...
    n, r, num_repeats, num_samples_per_repeat), 'FontSize', 14);

% 美化坐标轴
set(gca, 'FontSize', 18, 'FontWeight', 'bold', ...
    'LineWidth', 2.0, 'Box', 'on', 'TickDir', 'out', 'Layer', 'top');

grid on;
set(gca, 'GridLineStyle', '-', 'GridAlpha', 0.2);
set(gca, 'MinorGridLineStyle', ':', 'MinorGridAlpha', 0.1);
set(gca, 'XMinorTick', 'on', 'YMinorTick', 'on');

if sum(valid_idx) > 0
    leg = legend('Location', 'northwest', 'FontSize', 18, 'FontWeight', 'bold');
    leg.Box = 'on';
    leg.EdgeColor = [0.3, 0.3, 0.3];
    leg.LineWidth = 1.5;
    try
        leg.BoxFace.Alpha = 0.95;
    catch
    end
end

set(gca, 'Position', [0.12, 0.12, 0.80, 0.78]);
set(gcf, 'Renderer', 'painters');

% 保存数据
save('phase_diagram_with_error.mat', 'sigma_values', 'sigma_delta_values', ...
    'ordered_fraction_mean', 'ordered_fraction_std', ...
    'critical_sigma_delta', 'critical_sigma_delta_std', ...
    'num_repeats', 'num_samples_per_repeat');

%% 输出表格
fprintf('\n临界σ_Δ值 ± 标准差:\n');
fprintf('σ\t\tCritical σ_Δ ± Std\n');
fprintf(repmat('-', 1, 50));
fprintf('\n');
for sigma_idx = 1:length(sigma_values)
    if ~isnan(critical_sigma_delta(sigma_idx))
        fprintf('%.1f\t\t%.2f ± %.3f\n', sigma_values(sigma_idx), ...
            critical_sigma_delta(sigma_idx), critical_sigma_delta_std(sigma_idx));
    else
        fprintf('%.1f\t\tN/A\n', sigma_values(sigma_idx));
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
        count = 0;
        for j = i-r:i+r
            for k = i-r:i+r
                j_idx = mod(j-1, n) + 1;
                k_idx = mod(k-1, n) + 1;
                if j_idx ~= i && k_idx ~= i && j_idx ~= k_idx
                    triad_interaction = triad_interaction + sin(theta(j_idx) + theta(k_idx) - 2*theta(i));
                    count = count + 1;
                end
            end
        end
        if count > 0
            triad_interaction = sigma_delta * triad_interaction / (2*r*(2*r-1));
        end
        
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