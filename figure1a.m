clc, clear, close all;

% 记录总开始时间
total_start_time = tic;

%% 参数设置
n = 83;                      % 振荡器数量
r = 2;                       % 耦合范围
sigma_values = [0.5, 1, 1.5, 2, 3];  % 成对耦合强度（五条线）
sigma_delta_values = 0:0.375:9.6;      % 三元耦合强度取值范围

% 重复实验设置（用于计算采样误差）
num_repeats = 100;                    % 重复次数
num_samples_per_repeat = 1600;      % 每次重复的样本数
total_samples = num_repeats * num_samples_per_repeat;  % 总样本数 = 160000

% 无噪声模拟参数
T_sim = 1000;                % 总模拟时间
dt_sim = 0.01;               % 时间步长
sim_steps = T_sim/dt_sim;   % 总步数

% 有序度阈值
order_threshold = 0.99;       % 有序度阈值，大于等于此值视为有序态

%% 开始模拟
fprintf('参数设置:\n');
fprintf('振荡器数量: %d\n', n);
fprintf('耦合范围: %d\n', r);
fprintf('成对耦合强度范围: [%.1f, %.1f, %.1f, %.1f, %.1f]\n', sigma_values);
fprintf('三元耦合强度范围: %.1f:0.6:%.1f\n', sigma_delta_values(1), sigma_delta_values(end));
fprintf('重复次数: %d\n', num_repeats);
fprintf('每次样本数: %d\n', num_samples_per_repeat);
fprintf('总样本数: %d\n', total_samples);
fprintf('模拟时间: %.1f秒\n', T_sim);
fprintf('有序度阈值: %.2f\n', order_threshold);

% 初始化并行环境
if isempty(gcp('nocreate'))
    parpool('local');
end

% 初始化结果数组 - 存储每个sigma和sigma_delta组合的有序态占比
ordered_fraction_mean = zeros(length(sigma_values), length(sigma_delta_values));
ordered_fraction_std = zeros(length(sigma_values), length(sigma_delta_values));

% 对每个sigma值进行模拟
for sigma_idx = 1:length(sigma_values)
    sigma = sigma_values(sigma_idx);
    fprintf('\n===== 开始计算 σ = %.1f [%d/%d] =====\n', sigma, sigma_idx, length(sigma_values));
    
    % 对每个sigma_delta值进行模拟
    for delta_idx = 1:length(sigma_delta_values)
        sigma_delta = sigma_delta_values(delta_idx);
        fprintf('  模拟 σ_Δ = %.1f [%d/%d]...\n', sigma_delta, delta_idx, length(sigma_delta_values));
        
        % 记录开始时间
        sim_start_time = tic;
        
        % 存储每次重复的结果
        repeat_results = zeros(num_repeats, 1);
        
        % 重复实验
        for rep = 1:num_repeats
            fprintf('    重复实验 %d/%d...\n', rep, num_repeats);
            
            ordered_count = 0;
            
            % 批处理并行计算
            batch_size = 1000;
            num_batches = ceil(num_samples_per_repeat / batch_size);
            
            for batch = 1:num_batches
                current_batch_size = min(batch_size, num_samples_per_repeat - (batch-1)*batch_size);
                batch_ordered = zeros(current_batch_size, 1);
                
                parfor i = 1:current_batch_size
                    % 随机初始相位（每次都是新的随机样本）
                    theta = 2*pi*rand(n, 1) - pi;
                    
                    % 无噪声模拟
                    for t = 1:sim_steps
                        dtheta = compute_interactions(theta, n, r, sigma, sigma_delta);
                        theta = theta + dtheta * dt_sim;
                        theta = mod(theta + pi, 2*pi) - pi;
                    end
                    
                    % 计算最终状态的有序度
                    final_order = calculate_order(theta, r);
                    
                    % 判断是否为有序态
                    if final_order >= order_threshold
                        batch_ordered(i) = 1;
                    end
                end
                
                ordered_count = ordered_count + sum(batch_ordered);
            end
            
            % 记录本次重复的结果
            repeat_results(rep) = ordered_count / num_samples_per_repeat;
        end
        
        % 计算均值和标准差
        ordered_fraction_mean(sigma_idx, delta_idx) = mean(repeat_results);
        ordered_fraction_std(sigma_idx, delta_idx) = std(repeat_results);
        
        sim_time = toc(sim_start_time);
        fprintf('  完成 (σ=%.1f, σ_Δ=%.1f): 有序态占比 = %.4f ± %.4f, 用时 %.2f秒\n', ...
            sigma, sigma_delta, ordered_fraction_mean(sigma_idx, delta_idx), ...
            ordered_fraction_std(sigma_idx, delta_idx), sim_time);
    end
end

% 计算总运行时间
total_time = toc(total_start_time);
fprintf('\n所有模拟完成，总运行时间: %.2f秒 (%.2f分钟)\n', total_time, total_time/60);

%% 绘制结果（美化版，带误差棒）
figure('Position', [100, 100, 1200, 800], 'Color', 'white');

% 定义颜色方案 - 主色调
main_colors = [
    0.8500, 0.3250, 0.0980;  % 红橙色
    0.0, 0.4470, 0.7410;     % 蓝色
    0.4660, 0.6740, 0.1880;  % 绿色
    0.9290, 0.6940, 0.1250;  % 黄色
    0.4940, 0.1840, 0.5560;  % 紫色
];

% 生成标记内部的较淡填充色（向白色混合50%）
light_colors = main_colors + 0.5 * (1 - main_colors);

% 定义标记样式
marker_styles = {'o', 's', '^', 'd', 'v'};
marker_sizes = [12, 12, 12, 12, 12];

hold on;

% 先绘制所有的平滑曲线
h_lines = zeros(length(sigma_values), 1);
for sigma_idx = 1:length(sigma_values)
    if length(sigma_delta_values) >= 3
        finer_x = linspace(min(sigma_delta_values), max(sigma_delta_values), 200);
        finer_y = interp1(sigma_delta_values, ordered_fraction_mean(sigma_idx, :), finer_x, 'pchip');
        h_lines(sigma_idx) = plot(finer_x, finer_y, '-', ...
            'Color', main_colors(sigma_idx, :), ...
            'LineWidth', 3.5, ...
            'DisplayName', sprintf('\\sigma = %.1f', sigma_values(sigma_idx)));
    else
        h_lines(sigma_idx) = plot(sigma_delta_values, ordered_fraction_mean(sigma_idx, :), '-', ...
            'Color', main_colors(sigma_idx, :), ...
            'LineWidth', 3.5, ...
            'DisplayName', sprintf('\\sigma = %.1f', sigma_values(sigma_idx)));
    end
end

% 绘制误差棒和数据点
for sigma_idx = 1:length(sigma_values)
    % 绘制误差棒
    errorbar(sigma_delta_values, ordered_fraction_mean(sigma_idx, :), ...
        ordered_fraction_std(sigma_idx, :), ...
        'LineStyle', 'none', ...
        'Color', main_colors(sigma_idx, :), ...
        'LineWidth', 1.5, ...
        'CapSize', 6, ...
        'HandleVisibility', 'off');
    
    % 绘制数据点
    plot(sigma_delta_values, ordered_fraction_mean(sigma_idx, :), marker_styles{sigma_idx}, ...
        'MarkerSize', marker_sizes(sigma_idx), ...
        'MarkerFaceColor', light_colors(sigma_idx, :), ...
        'MarkerEdgeColor', main_colors(sigma_idx, :), ...
        'LineWidth', 2.5, ...
        'HandleVisibility', 'off');
end

hold off;

% 设置坐标轴和标签
xlabel('Three-Body Coupling Strength (\sigma_{\Delta})', 'FontSize', 20, 'FontWeight', 'bold');
ylabel('Fraction of Ordered States', 'FontSize', 20, 'FontWeight', 'bold');
title('Ordered State Fraction vs. Three-Body Coupling Strength', ...
    'FontSize', 22, 'FontWeight', 'bold');

% 添加副标题
subtitle(sprintf('n = %d, r = %d, t = %.0f s, %d repeats × %d samples', ...
    n, r, T_sim, num_repeats, num_samples_per_repeat), 'FontSize', 14);

% 设置美化的图例
leg = legend(h_lines, 'Location', 'best', 'FontSize', 18, 'FontWeight', 'bold');
leg.Box = 'on';
leg.EdgeColor = [0.3, 0.3, 0.3];
leg.LineWidth = 1.5;

% 尝试设置图例背景透明度
try
    leg.BoxFace.Alpha = 0.95;
catch
end

% 设置坐标轴范围
xlim([min(sigma_delta_values) - 0.2, max(sigma_delta_values) + 0.2]);
ylim([0, 1.05]);

% 美化坐标轴
set(gca, 'FontSize', 18, 'FontWeight', 'bold', ...
    'LineWidth', 2.0, ...
    'Box', 'on', ...
    'TickDir', 'out');

% 添加网格
grid on;
set(gca, 'GridLineStyle', '-', 'GridAlpha', 0.25);
set(gca, 'MinorGridLineStyle', ':', 'MinorGridAlpha', 0.15);
set(gca, 'XMinorTick', 'on', 'YMinorTick', 'on');

% 调整图表边距
set(gca, 'Position', [0.10, 0.12, 0.82, 0.78]);

% 优化渲染
set(gcf, 'Renderer', 'painters');

% 保存数据
save('ordered_fraction_with_error.mat', 'sigma_values', 'sigma_delta_values', ...
    'ordered_fraction_mean', 'ordered_fraction_std', 'num_repeats', 'num_samples_per_repeat');

% 输出结果表格
fprintf('\n结果摘要（有序态占比 ± 标准差）:\n');
fprintf('σ\\σ_Δ\t');
for delta_idx = 1:length(sigma_delta_values)
    fprintf('%.1f\t\t', sigma_delta_values(delta_idx));
end
fprintf('\n');
fprintf(repmat('-', 1, 150));
fprintf('\n');
for sigma_idx = 1:length(sigma_values)
    fprintf('%.1f\t', sigma_values(sigma_idx));
    for delta_idx = 1:length(sigma_delta_values)
        fprintf('%.3f±%.3f\t', ordered_fraction_mean(sigma_idx, delta_idx), ...
            ordered_fraction_std(sigma_idx, delta_idx));
    end
    fprintf('\n');
end

%% 辅助函数
function dtheta = compute_interactions(theta, n, r, sigma, sigma_delta)
    dtheta = zeros(n, 1);
    
    for i = 1:n
        % 成对相互作用
        pair_interaction = 0;
        for j = i-r:i+r
            j_idx = mod(j-1, n) + 1;
            if j_idx ~= i
                pair_interaction = pair_interaction + sin(theta(j_idx) - theta(i));
            end
        end
        pair_interaction = sigma * pair_interaction / (2*r);
        
        % 三元相互作用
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